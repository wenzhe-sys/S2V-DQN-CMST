import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops


class Structure2Vec(MessagePassing):
    """
    Structure2Vec 图嵌入模块（适配CMST任务，严格遵循《机器学习.pdf》Section 3.1-3.2 架构）
    核心改进：融入边权重、严格屏蔽Padding节点、适配7维节点特征
    功能：通过多轮消息传递生成节点嵌入，捕捉图拓扑+节点特征+边成本的全局交互
    """
    def __init__(self, input_dim=7, hidden_dim=64, num_iter=4):
        """
        初始化参数（对齐论文与CMST任务需求）
        :param input_dim: 节点特征维度（CMST固定7维：度、需求、覆盖状态、子树需求、子树数量、与中心距离、剩余容量）
        :param hidden_dim: 嵌入维度（《机器学习.pdf》附录D.4推荐64）
        :param num_iter: 消息传递迭代次数（原论文推荐4轮，HEA论文Section 2.6验证有效）
        """
        super().__init__(aggr='mean')  # 聚合方式：mean（对齐《机器学习.pdf》Section 3.2原实现）
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_iter = num_iter

        # 节点度特征缩放参数（增强度特征区分度，《机器学习.pdf》Section 3.2特征工程）
        self.degree_scale = nn.Parameter(torch.tensor(1.2, dtype=torch.float32))

        # 线性层（严格对齐论文输入输出维度）
        self.W1 = nn.Linear(input_dim, hidden_dim)  # 节点特征→隐藏层（7维→64维）
        self.W2 = nn.Linear(hidden_dim, hidden_dim)  # 邻居聚合结果→隐藏层（64维→64维）
        self.activation = nn.ReLU()  # 激活函数（《机器学习.pdf》Section 3.2明确指定ReLU）

        # 权重初始化（论文附录D.4推荐Xavier均匀初始化，适配ReLU激活）
        nn.init.xavier_uniform_(self.W1.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_uniform_(self.W2.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.zeros_(self.W1.bias)  # 偏置置零（避免初始偏移影响训练）
        nn.init.zeros_(self.W2.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weights: torch.Tensor,
        real_node_count: int
    ) -> torch.Tensor:
        """
        前向传播（支持单图/Batch输入，仅真实节点参与消息传递）
        :param x: 节点特征，格式：单图[num_nodes, 7] / Batch[batch_size, num_nodes, 7]
        :param edge_index: 边索引，格式[2, E]（E为边数量）
        :param edge_weights: 边权重，格式[E]（CMST中为边成本，核心优化信息）
        :param real_node_count: 单图真实节点数（必填，排除Padding虚拟节点，CMST中为41）
        :return: 节点嵌入，格式：单图[num_nodes, 64] / Batch[batch_size, num_nodes, 64]
        """
        # 1. 处理单图无Batch维度的情况（适配Q网络调用习惯）
        if x.dim() == 2:
            x = x.unsqueeze(0)  # 单图→[1, num_nodes, 7]
        batch_size, total_nodes, _ = x.size()

        # 2. 真实节点掩码生成（严格屏蔽Padding节点，《机器学习.pdf》Section 3.2虚拟节点处理）
        if real_node_count <= 0 or real_node_count > total_nodes:
            raise ValueError(f"真实节点数需满足0 < real_node_count ≤ {total_nodes}，当前值：{real_node_count}")
        
        real_mask = torch.zeros((batch_size, total_nodes), device=x.device)
        for b_idx in range(batch_size):
            real_mask[b_idx, :real_node_count] = 1.0  # 真实节点→1，Padding节点→0
        real_mask = real_mask.unsqueeze(-1)  # 扩展维度：[batch_size, num_nodes, 1]（便于广播）

        # 3. 节点度特征缩放（仅处理真实节点，避免Padding节点污染）
        if x.size(2) >= 1:  # 确保度特征（第一列）存在
            # 真实节点度特征缩放
            real_degree = x[:, :real_node_count, 0] * self.degree_scale
            # Padding节点度特征保持0（不参与聚合）
            virtual_degree = torch.zeros(
                (batch_size, total_nodes - real_node_count), 
                device=x.device
            )
            # 重组度特征+其他特征
            scaled_degree = torch.cat([real_degree, virtual_degree], dim=1).unsqueeze(-1)
            x = torch.cat([scaled_degree, x[:, :, 1:]], dim=2)  # [batch_size, num_nodes, 7]

        # 4. 添加自环（保留节点自身信息，《机器学习.pdf》Section 3.2关键优化）
        edge_index, _ = add_self_loops(edge_index, num_nodes=total_nodes)
        # 自环边权重设为1.0（不干扰原有边成本，避免自环权重过高）
        self_loop_weights = torch.ones(
            edge_index.size(1) - len(edge_weights), 
            device=x.device
        )
        edge_weights = torch.cat([edge_weights, self_loop_weights], dim=0)  # 合并原有权重+自环权重

        # 5. 初始嵌入计算（节点特征→隐藏维度）
        mu = self.W1(x)  # [batch_size, num_nodes, 64]

        # 6. 边权重归一化（避免数值过大导致梯度爆炸，范围缩至[0,1]）
        if edge_weights is not None:
            edge_weights = edge_weights / (edge_weights.max() + 1e-6)  # +1e-6避免除零

        # 7. 多轮消息传递（《机器学习.pdf》公式2：迭代更新嵌入）
        for _ in range(self.num_iter):
            # 邻居聚合（融入边权重，低成本边的邻居信息更受重视）
            neighbor_agg = self.propagate(
                edge_index=edge_index,
                x=mu,
                edge_weights=edge_weights
            )  # [batch_size, num_nodes, 64]
            # 嵌入更新（仅真实节点更新，Padding节点保持初始值）
            mu = self.activation(mu * real_mask + self.W2(neighbor_agg) * real_mask)

        # 8. 异常值处理（防止NaN/Inf污染后续Q网络计算）
        mu = torch.nan_to_num(mu, nan=0.0, posinf=1e5, neginf=-1e5)

        # 9. 适配单图输出格式（移除多余的Batch维度）
        if batch_size == 1:
            mu = mu.squeeze(0)  # 单图嵌入→[num_nodes, 64]

        return mu

    def message(self, x_j: torch.Tensor, edge_weights: torch.Tensor) -> torch.Tensor:
        """
        消息函数（定义邻居节点传递的信息，核心：边权重加权邻居嵌入）
        :param x_j: 邻居节点嵌入，格式[E, 64]（MessagePassing自动生成）
        :param edge_weights: 边权重，格式[E]（与邻居嵌入一一对应）
        :return: 加权后的邻居消息，格式[E, 64]
        """
        # 边权重扩展维度（匹配x_j的[E, 64]，避免广播错误）
        if edge_weights is not None:
            return x_j * edge_weights.unsqueeze(-1)
        return x_j  # 极端情况（无权重）下返回原始邻居嵌入