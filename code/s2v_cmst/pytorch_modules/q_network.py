import torch
import torch.nn as nn
from typing import Optional
from pytorch_modules.structure2vec import Structure2Vec

class QNetwork(nn.Module):
    """
    CMST任务专用Q网络（基于《机器学习.pdf》Section 4.2 Q函数参数化设计，优化版）
    核心改进：融入边权重、全局图嵌入、严格过滤Padding节点，适配7维节点特征
    功能：输入节点特征、边索引、边权重，输出每条边的Q值（评估边选择价值）
    """
    def __init__(
        self,
        input_dim: int = 5,         # 节点特征维度（CMST固定7维：度、需求、覆盖状态等）
        s2v_hidden: int = 64,       # S2V嵌入维度（《机器学习.pdf》附录D.4推荐64）
        q_hidden: int = 128,        # Q网络全连接层维度（适配复杂CMST场景）
        s2v_num_iter: int = 4,      # S2V消息传递迭代次数（原论文推荐4轮）
        dropout_p: float = 0.1      # Dropout概率（与项目配置一致）
    ):
        super().__init__()
        self.input_dim = input_dim
        self.s2v_hidden = s2v_hidden
        self.q_hidden = q_hidden
        self.s2v_num_iter = s2v_num_iter

        # 1. 图嵌入模块（Structure2Vec，传入边权重）
        self.s2v = Structure2Vec(
            input_dim=input_dim,
            hidden_dim=s2v_hidden,
            num_iter=s2v_num_iter
        )

        # 2. Q值计算模块（融合边嵌入+全局嵌入，LayerNorm适配图数据）
        self.ln1 = nn.LayerNorm(q_hidden)
        self.ln2 = nn.LayerNorm(q_hidden)
        self.fc1 = nn.Linear(s2v_hidden * 3, q_hidden)  # 输入：2*节点嵌入 + 1*全局嵌入
        self.fc2 = nn.Linear(q_hidden, q_hidden)
        self.fc3 = nn.Linear(q_hidden, 1)
        self.dropout = nn.Dropout(p=dropout_p)
        self.activation = nn.ReLU()

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weights: torch.Tensor,
        real_node_count: Optional[int] = None
    ) -> torch.Tensor:
        """
        前向传播（兼容单图/Batch输入，严格处理Padding）
        参数说明：
            node_features: 节点特征 [num_nodes,7]（单图）/ [batch_size,num_nodes,7]（Batch）
            edge_index: 边索引 [2, num_edges]
            edge_weights: 边权重 [num_edges]（CMST边成本，必需）
            real_node_count: 真实节点数（排除Padding，默认=总节点数）
        返回：
            q_values: Q值 [num_edges,]（单图）/ [batch_size, num_edges]（Batch）
        """
        # 1. 输入维度适配与校验
        is_single_graph = node_features.dim() == 2
        if is_single_graph:
            node_features = node_features.unsqueeze(0)  # 单图补Batch维
        elif node_features.dim() != 3:
            raise ValueError(f"节点特征需为2维（单图）或3维（Batch），当前维度：{node_features.dim()}")
        
        batch_size, total_nodes, input_dim = node_features.size()
        if input_dim != self.input_dim:
            raise ValueError(f"节点特征需为{self.input_dim}维，当前维度：{input_dim}")
        
        real_node_count = real_node_count or total_nodes
        if real_node_count <= 0 or real_node_count > total_nodes:
            raise ValueError(f"真实节点数需满足0 < real_node_count ≤ {total_nodes}，当前值：{real_node_count}")

        # 2. 过滤无效边（排除Padding节点间的边）
        valid_mask = (edge_index[0] < real_node_count) & (edge_index[1] < real_node_count)
        edge_index_valid = edge_index[:, valid_mask]
        edge_weights_valid = edge_weights[valid_mask]
        
        # 无有效边时返回空Tensor
        if edge_index_valid.size(1) == 0:
            output_shape = (0,) if is_single_graph else (batch_size, 0)
            return torch.empty(output_shape, device=node_features.device)

        # 3. 计算节点嵌入（调用优化后S2V，传入边权重）
        try:
            node_emb = self.s2v(
                x=node_features,
                edge_index=edge_index_valid,
                edge_weights=edge_weights_valid,
                real_node_count=real_node_count
            )  # [batch_size, num_nodes, s2v_hidden]
        except Exception as e:
            raise RuntimeError(f"S2V嵌入计算失败：{str(e)}") from e
        
        # 关键修复：确保node_emb是3维张量（batch_size, num_nodes, s2v_hidden）
        if node_emb.dim() == 2:
            # 增加batch维度
            node_emb = node_emb.unsqueeze(0)
            # 如果是单图输入但S2V返回了不含batch维度的结果，需要调整batch_size
            if batch_size == 1 and node_emb.size(0) != batch_size:
                batch_size = node_emb.size(0)

        # 4. 计算全局图嵌入（真实节点嵌入的均值，《机器学习.pdf》Section 3.2）
        global_emb = node_emb[:, :real_node_count, :].mean(dim=1, keepdim=True)  # [batch_size, 1, s2v_hidden]
        global_emb = global_emb.expand(-1, edge_index_valid.size(1), -1)  # 扩展到边维度
        
        # 5. 构造边嵌入（端点嵌入+全局嵌入）
        try:
            edge_emb = torch.cat([
                node_emb[:, edge_index_valid[0]],  # 边起点嵌入
                node_emb[:, edge_index_valid[1]],  # 边终点嵌入
                global_emb                       # 全局图嵌入
            ], dim=2)  # [batch_size, num_edges, 3*s2v_hidden]
        except IndexError as e:
            raise IndexError(
                f"边索引越界：edge_index={edge_index_valid}，真实节点数={real_node_count}"
            ) from e

        # 6. 计算Q值（带正则化，避免过拟合）
        x = self.fc1(edge_emb)
        x = self.ln1(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        x = self.ln2(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        q_values = self.fc3(x).squeeze(2)  # 挤压最后一维，得到[batch_size, num_edges]

        # 7. 适配单图输出格式
        if is_single_graph:
            q_values = q_values.squeeze(0)

        return q_values