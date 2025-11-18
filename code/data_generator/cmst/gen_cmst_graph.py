import os
import sys
import pickle
import random
import numpy as np
import networkx as nx

def graph_to_cmst_dict(g, center_node=0, demand_range=(1, 5), weight_range=(1.0, 10.0)):  # 新增权重范围参数
    """转换NetworkX图为CMST专属字典格式（含需求、中心节点、边权重）"""
    num_nodes = g.number_of_nodes()
    edges = list(g.edges())
    
    # 新增：生成边权重（随机在[1.0, 10.0]之间）
    edge_weights = []
    for _ in edges:
        weight = round(random.uniform(weight_range[0], weight_range[1]), 2)
        edge_weights.append(weight)
    
    # 生成节点需求（不变）
    node_demands = []
    for node in range(num_nodes):
        if node == center_node:
            node_demands.append([0.0])
        else:
            node_demands.append([float(random.randint(demand_range[0], demand_range[1]))])
    
    # 计算节点度（不变）
    node_degree = [[g.degree(node)] for node in range(num_nodes)]
    
    return {
        "num_nodes": num_nodes,
        "edges": edges,
        "edge_weights": edge_weights,  # 新增：存储边权重
        "node_features": np.hstack([node_degree, node_demands]),
        "center_node": center_node,
        "demand_range": demand_range,
        "weight_range": weight_range  # 记录权重范围
    }


if __name__ == '__main__':
    # 初始化参数（新增容量Q、需求范围）
    save_dir = "C:/GNN/data/cmst"  # CMST数据存储目录
    max_n = 30  # 非中心节点数上限（总节点数=max_n+1，含中心节点0）
    min_n = 20  # 非中心节点数下限
    num_graph = 10  # 默认生成10个图（需被命令行参数覆盖）
    p = 0.00  # BA图无需概率参数
    graph_type = "barabasi_albert"  # 图类型（BA/ER）
    m = 4  # BA图边参数
    capacity_Q = 20  # 容量约束（可通过命令行修改）
    demand_range = (1, 5)  # 非中心节点需求范围
    
    # 解析命令行参数（新增-num_graph的处理）
    for i in range(1, len(sys.argv), 2):
        if sys.argv[i] == '-save_dir':
            save_dir = sys.argv[i + 1]
        elif sys.argv[i] == '-max_n':
            max_n = int(sys.argv[i + 1])
        elif sys.argv[i] == '-min_n':
            min_n = int(sys.argv[i + 1])
        elif sys.argv[i] == '-num_graph':  # 新增：解析-num_graph参数
            num_graph = int(sys.argv[i + 1])
        elif sys.argv[i] == '-graph_type':
            graph_type = sys.argv[i + 1]
        elif sys.argv[i] == '-m':
            m = int(sys.argv[i + 1])
        elif sys.argv[i] == '-Q':
            capacity_Q = int(sys.argv[i + 1])
        elif sys.argv[i] == '-demand':
            demand_range = tuple(map(int, sys.argv[i + 1].split(',')))
        elif sys.argv[i] == '-weight':
            weight_range = tuple(map(float, sys.argv[i + 1].split(',')))
    
    # 确保数据目录存在
    os.makedirs(save_dir, exist_ok=True)
    # 输出路径（包含容量Q信息）
    output_path = f"{save_dir}/gtype-{graph_type}-nrange-{min_n}-{max_n}-Q-{capacity_Q}-n_graph-{num_graph}-m-{m}.pkl"
    
    all_graphs = []
    num_generated = 0
    i = 0
    while num_generated < num_graph:
        # 生成总节点数（含中心节点0）
        cur_non_center_n = np.random.randint(max_n - min_n + 1) + min_n
        cur_total_n = cur_non_center_n + 1  # 总节点数=非中心节点数+1
        
        # 生成图（中心节点0已包含）
        try:
            if graph_type == 'barabasi_albert':
                g = nx.barabasi_albert_graph(n=cur_total_n, m=m, seed=123 + i)
            elif graph_type == 'erdos_renyi':
                g = nx.erdos_renyi_graph(n=cur_total_n, p=p, seed=123 + i)
            else:
                raise ValueError(f"不支持的图类型: {graph_type}")
        except Exception as e:
            print(f"\n生成图时出错: {e}")
            i += 1
            continue
        
        # 转换为CMST格式并添加容量信息
        cmst_graph = graph_to_cmst_dict(g, center_node=0, demand_range=demand_range)
        cmst_graph["capacity_Q"] = capacity_Q  # 记录容量约束
        all_graphs.append(cmst_graph)
        num_generated += 1
        i += 1
    
    # 保存数据
    with open(output_path, 'wb') as f:
        pickle.dump(all_graphs, f)
    print(f"成功生成 {len(all_graphs)} 个CMST图，保存至 {output_path}")