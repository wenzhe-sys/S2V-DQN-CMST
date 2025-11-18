import torch
from torch_geometric.data import Data
from structure2vec import Structure2Vec

# 1. 创建测试图（3节点链图：0-1-2，带自环验证）
num_nodes = 3
edges = [(0,1), (1,2)]  # 原始边
node_degree = [[1], [2], [1]]  # 节点度特征

# 转换为PyG格式（不手动加自环，由S2V内部处理）
edge_index = []
for u, v in edges:
    edge_index.append([u, v])
    edge_index.append([v, u])  # 无向边
edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
x = torch.tensor(node_degree, dtype=torch.float32)
graph = Data(x=x, edge_index=edge_index)

# 2. 初始化S2V（输入维度1，隐藏维度16，3轮迭代）
s2v = Structure2Vec(input_dim=1, hidden_dim=16, num_iter=3)

# 3. 计算嵌入
node_emb = s2v(graph.x, graph.edge_index)

# 4. 验证结果
print(f"输入节点特征形状: {graph.x.shape} → 预期 (3, 1)")
print(f"S2V输出嵌入形状: {node_emb.shape} → 预期 (3, 16)")
print(f"嵌入是否非全零: {not torch.allclose(node_emb, torch.zeros_like(node_emb))} → 预期 True")

# 5. 验证自环是否生效（嵌入应包含节点自身信息）
print(f"节点0嵌入的前3个值: {node_emb[0, :3]} → 预期非全零")
