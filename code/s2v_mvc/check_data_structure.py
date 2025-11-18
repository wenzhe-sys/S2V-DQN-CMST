import pickle

# 绝对路径指向新生成的数据文件
data_path = "/home/wenzhe/graph_comb_opt-master/data/mvc/gtype-barabasi_albert-nrange-10-10-n_graph-5-p-0.00-m-4.pkl"

with open(data_path, 'rb') as f:
    graphs = pickle.load(f)

print(f"数据包含 {len(graphs)} 个图")
if graphs:
    first_graph = graphs[0]
    print(f"\n第一个图的所有字段名：{first_graph.keys()}")
    print("\n=== 字段内容示例 ===")
    print(f"节点数: {first_graph['num_nodes']}")
    print(f"前5条边: {first_graph['edges'][:5]}")
    print(f"前5个节点的度特征: {first_graph['node_features'][:5]}")
