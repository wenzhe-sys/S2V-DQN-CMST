import os
import sys
import pickle
import random
import numpy as np
import networkx as nx

def graph_to_dict(g):
    """转换networkx图为标准字典格式"""
    num_nodes = g.number_of_nodes()
    edges = list(g.edges())
    node_degree = [[g.degree(node)] for node in range(num_nodes)]
    return {
        "num_nodes": num_nodes,
        "edges": edges,
        "node_features": node_degree
    }

if __name__ == '__main__':
    # 初始化参数（修改默认路径为C:\GNN\下）
    save_dir = "C:/GNN/data/mvc"
    max_n = 20  # 默认上限（可通过命令行修改）
    min_n = 30   # 默认下限（可通过命令行修改）
    num_graph = 100  # 默认图数量
    p = 0.00    # ER/Powerlaw图的概率参数（默认0.00，BA图不依赖）
    graph_type = "barabasi_albert"  # 默认图类型
    m = 4       # BA/Powerlaw图的边参数（默认4）
    isConnected = 0  # 是否强制连通（默认不强制）

    # 解析命令行参数（覆盖默认值）
    for i in range(1, len(sys.argv), 2):
        if sys.argv[i] == '-save_dir':
            save_dir = sys.argv[i + 1]
        elif sys.argv[i] == '-max_n':
            max_n = int(sys.argv[i + 1])
        elif sys.argv[i] == '-min_n':
            min_n = int(sys.argv[i + 1])
        elif sys.argv[i] == '-num_graph':
            num_graph = int(sys.argv[i + 1])
        elif sys.argv[i] == '-p':
            p = float(sys.argv[i + 1])
        elif sys.argv[i] == '-graph_type':
            graph_type = sys.argv[i + 1]
        elif sys.argv[i] == '-m':
            m = int(sys.argv[i + 1])
        elif sys.argv[i] == '-connected':
            isConnected = int(sys.argv[i + 1])

    # 确保保存目录存在
    os.makedirs(save_dir, exist_ok=True)

    # 固定随机种子
    np.random.seed(123)
    random.seed(123)

    # 输出路径
    output_path = f"{save_dir}/gtype-{graph_type}-nrange-{min_n}-{max_n}-n_graph-{num_graph}-p-{p:.2f}-m-{m}.pkl"
    print(f"输出路径: {output_path}")

    all_graphs = []
    num_generated = 0
    i = 0

    while num_generated < num_graph:
        # 打印进度
        print(f"生成中: {num_generated}/{num_graph}", end='\r')

        # 生成节点数
        cur_n = np.random.randint(max_n - min_n + 1) + min_n

        # 生成图
        try:
            if graph_type == 'barabasi_albert':
                g = nx.barabasi_albert_graph(n=cur_n, m=m, seed=123 + i)
            elif graph_type == 'erdos_renyi':
                g = nx.erdos_renyi_graph(n=cur_n, p=p, seed=123 + i)
            elif graph_type == 'powerlaw':
                g = nx.powerlaw_cluster_graph(n=cur_n, m=m, p=p, seed=123 + i)
            else:
                raise ValueError(f"不支持的图类型: {graph_type}")
        except Exception as e:
            print(f"\n生成图时出错: {e}")
            i += 1
            continue

        # 处理连通性
        if isConnected and not nx.is_connected(g):
            largest_cc = max(nx.connected_components(g), key=len)
            g = g.subgraph(largest_cc).copy()
            g = nx.convert_node_labels_to_integers(g)
            if not (min_n <= g.number_of_nodes() <= max_n):
                i += 1
                continue

        # 转换并添加到列表
        try:
            graph_dict = graph_to_dict(g)
            all_graphs.append(graph_dict)
            num_generated += 1
        except Exception as e:
            print(f"\n转换图时出错: {e}")

        i += 1

    # 保存数据
    try:
        with open(output_path, 'wb') as f:
            pickle.dump(all_graphs, f)
        print(f"\n成功生成 {len(all_graphs)} 个图，保存至 {output_path}")
    except Exception as e:
        print(f"\n保存数据失败: {e}")