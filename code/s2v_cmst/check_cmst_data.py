import pickle

# 读取生成的CMST数据
data_path = "C:/GNN/data/cmst/gtype-barabasi_albert-nrange-20-30-Q-20-n_graph-150-m-4.pkl"
with open(data_path, 'rb') as f:
    graphs = pickle.load(f)

print(f"数据包含 {len(graphs)} 个CMST图")
if graphs:
    first_graph = graphs[0]
    print(f"\n第一个图的关键字段：")
    print(f"总节点数: {first_graph['num_nodes']}（含中心节点0）")
    print(f"容量约束Q: {first_graph['capacity_Q']}")
    print(f"中心节点: {first_graph['center_node']}")
    print(f"前5条边: {first_graph['edges'][:5]}")
    print(f"前5个节点的特征（度+需求）: {first_graph['node_features'][:5]}")
    print(f"非中心节点需求范围: {first_graph['demand_range']}")
    print(f"前5条边的权重: {first_graph['edge_weights'][:5]}") 