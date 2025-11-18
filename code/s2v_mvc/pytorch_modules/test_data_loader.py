import pickle
import torch
from torch_geometric.data import Data

# 1. 配置数据路径（使用绝对路径，确保正确）
data_path = "/home/wenzhe/graph_comb_opt-master/data/mvc/gtype-barabasi_albert-nrange-10-10-n_graph-5-p-0.00-m-4.pkl"

# 2. 加载.pkl数据
with open(data_path, 'rb') as f:
    graphs = pickle.load(f)  # graphs是图字典的列表

# 3. 选择第一个图进行转换测试
sample_graph = graphs[0]
print(f"测试图的基本信息：节点数={sample_graph['num_nodes']}，边数={len(sample_graph['edges'])}")

# 4. 转换边列表为PyG的edge_index格式（无向图需双向存储）
edges = sample_graph['edges']
edge_index = []
for u, v in edges:
    edge_index.append([u, v])  # 正向边
    edge_index.append([v, u])  # 反向边（无向图必须添加）
# 转换为tensor并调整形状为[2, num_edges]
edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

# 5. 转换节点特征为tensor（节点度特征）
node_features = sample_graph['node_features']  # 格式：[[度], [度], ...]
x = torch.tensor(node_features, dtype=torch.float32)  # 形状：[num_nodes, 1]

# 6. 创建PyG的Data对象
pyg_graph = Data(x=x, edge_index=edge_index)

# 7. 验证转换结果
print("\n=== PyG格式转换验证 ===")
print(f"节点特征形状: {pyg_graph.x.shape} （预期：[10, 1]）")
print(f"边索引形状: {pyg_graph.edge_index.shape} （预期：[2, {2*len(edges)}]）")  # 双向边数量翻倍
print(f"节点数: {pyg_graph.num_nodes} （预期：10）")
print(f"边数（无向图去重后）: {pyg_graph.num_edges // 2} （预期：{len(edges)}）")

def load_graph_data(data_path):
    """加载.pkl数据并转换为PyG图列表"""
    with open(data_path, 'rb') as f:
        graphs_dict = pickle.load(f)  # 原始图字典列表
    
    pyg_graphs = []
    for graph in graphs_dict:
        edges = graph['edges']
        edge_index = []
        for u, v in edges:
            edge_index.append([u, v])
            edge_index.append([v, u])
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        x = torch.tensor(graph['node_features'], dtype=torch.float32)
        pyg_graphs.append(Data(x=x, edge_index=edge_index))
    return pyg_graphs
def load_graph_data(data_path):
    """加载.pkl数据并转换为PyG图列表"""
    with open(data_path, 'rb') as f:
        graphs_dict = pickle.load(f)  # 原始图字典列表
    
    pyg_graphs = []
    for graph in graphs_dict:
        edges = graph['edges']
        edge_index = []
        for u, v in edges:
            edge_index.append([u, v])
            edge_index.append([v, u])
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        x = torch.tensor(graph['node_features'], dtype=torch.float32)
        pyg_graphs.append(Data(x=x, edge_index=edge_index))
    return pyg_graphs
