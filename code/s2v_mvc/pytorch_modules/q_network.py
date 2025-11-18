# pytorch_modules/q_network.py
import torch
import torch.nn as nn
from pytorch_modules.structure2vec import Structure2Vec  # 导入你的Structure2Vec

class QNetwork(nn.Module):
    def __init__(self, input_dim=2, s2v_hidden=128, q_hidden=64, s2v_num_iter=4):
        """
        Q网络：整合Structure2Vec图嵌入与全连接层计算Q值
        参数说明：
            input_dim: 节点特征维度（默认2：[节点度, 是否选中]）
            s2v_hidden: Structure2Vec的隐藏层维度
            q_hidden: Q值计算全连接层的隐藏维度
            s2v_num_iter: Structure2Vec的消息传递迭代次数（新增，传递给Structure2Vec）
        """
        super().__init__()
        # 1. 初始化Structure2Vec，传递迭代次数
        self.s2v = Structure2Vec(input_dim=input_dim, hidden_dim=s2v_hidden, num_iter=s2v_num_iter)
        # 2. Q值计算的全连接层（整合节点嵌入与全局信息）
        self.fc1 = nn.Linear(s2v_hidden, q_hidden)
        self.fc2 = nn.Linear(q_hidden, q_hidden)
        # 核心修改：给输出层加L2正则化（通过weight_decay参数，在优化器中生效）
        self.fc3 = nn.Linear(q_hidden, 1)
        self.activation = nn.ReLU()

    def forward(self, x, edge_index):
        """
        前向传播：输入节点特征和边索引，输出每个节点的Q值
        x: 节点特征 [N, input_dim]
        edge_index: 边索引 [2, E]
        """
        # 1. 通过Structure2Vec获取节点嵌入
        node_embedding = self.s2v(x, edge_index)  # [N, s2v_hidden]
        # 2. 计算每个节点的Q值
        q = self.activation(self.fc1(node_embedding))
        q = self.activation(self.fc2(q))  # 新增层的激活
        q = self.fc3(q).squeeze(-1)

        return q