import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops

class Structure2Vec(MessagePassing):
    def __init__(self, input_dim=2, hidden_dim=256, num_iter=4):
        super().__init__(aggr='mean')  # 严格对齐原项目的mean聚合方式
        self.num_iter = num_iter  # 消息传递迭代次数（原项目默认4）
        self.hidden_dim = hidden_dim
        
        # 新增的节点度缩放参数（带默认值，方便加载旧模型）
        self.degree_scale = nn.Parameter(torch.tensor(1.2, dtype=torch.float32))
        
        # 原项目的线性层命名和维度（严格对齐C++的weight矩阵）
        self.W1 = nn.Linear(input_dim, hidden_dim)  # 输入特征→隐藏层
        self.W2 = nn.Linear(hidden_dim, hidden_dim)  # 邻居聚合→隐藏层
        self.activation = nn.ReLU()  # 原项目使用ReLU激活
        
        # 初始化权重（模仿C++的Xavier初始化）
        nn.init.xavier_uniform_(self.W1.weight)
        nn.init.xavier_uniform_(self.W2.weight)
        nn.init.zeros_(self.W1.bias)
        nn.init.zeros_(self.W2.bias)

    def forward(self, x, edge_index):
        """
        x: 节点特征 [N, 2]，其中x[:,0]是节点度，x[:,1]是是否被选中（0/1）
        edge_index: 边索引 [2, E]
        """
        # 1. 增加自环（原C++代码默认会添加自环，必须保留）
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        
        # 2. 增强节点度特征（新增逻辑）
        x_degree = x[:, 0] * self.degree_scale  # 缩放节点度
        x = torch.stack([x_degree, x[:, 1]], dim=1)  # 重组特征
        
        # 3. 初始嵌入计算
        mu = self.W1(x)  # [N, hidden_dim]
        
        # 4. 多轮消息传递（原项目核心逻辑）
        for _ in range(self.num_iter):
            # 聚合邻居嵌入（message+aggregate）
            neighbor_agg = self.propagate(edge_index, x=mu)  # [N, hidden_dim]
            # 更新当前节点嵌入（残差连接）
            mu = self.activation(mu + self.W2(neighbor_agg))
        
        return mu

    def message(self, x_j):
        """定义邻居消息：直接使用邻居的嵌入（原项目逻辑）"""
        return x_j  # x_j是邻居节点的嵌入 [E, hidden_dim]
