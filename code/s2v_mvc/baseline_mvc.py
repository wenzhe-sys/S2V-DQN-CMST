import torch
import numpy as np
from pytorch_modules.test_data_loader import load_graph_data

def mvc_approx_greedy(graph, verbose=False):
    """
    传统贪心基线算法：每次选择能覆盖最多未覆盖边的节点
    Args:
        graph: PyTorch Geometric的Data对象，包含edge_index等图信息
        verbose: 是否打印每步选择的节点（用于调试）
    Returns:
        覆盖集大小、选择顺序列表
    """
    edge_index = graph.edge_index.T.numpy()  # 转换为边列表 [(u, v), ...]
    num_nodes = graph.num_nodes
    selected = torch.zeros(num_nodes, dtype=torch.bool)  # 记录选中的节点
    select_order = []  # 记录选择顺序 [(节点索引, 覆盖边数), ...]
    
    # 初始化未覆盖边（用frozenset避免重复存储无向边）
    uncovered_edges = set(frozenset((u, v)) for u, v in edge_index)
    
    while uncovered_edges:
        # 计算每个未选节点能覆盖的未覆盖边数
        node_cover_count = torch.zeros(num_nodes)
        for u, v in uncovered_edges:
            if not selected[u]:
                node_cover_count[u] += 1
            if not selected[v]:
                node_cover_count[v] += 1
        
        # 选择覆盖边数最多的节点（若有多个最大值，选索引最小的）
        max_cover = node_cover_count.max().item()
        best_node = torch.where(node_cover_count == max_cover)[0][0].item()
        selected[best_node] = True
        select_order.append((best_node, int(max_cover)))
        
        # 标记该节点覆盖的边并从“未覆盖”中移除
        edges_to_remove = set()
        for edge in uncovered_edges:
            if best_node in edge:
                edges_to_remove.add(edge)
        uncovered_edges -= edges_to_remove
        
        # 打印每步选择（调试用）
        if verbose:
            print(f"选择节点 {best_node}，覆盖 {max_cover} 条边，剩余未覆盖边: {len(uncovered_edges)}")
    
    return selected.sum().item(), select_order

def calculate_baseline_sizes(
    graph_type="barabasi_albert",
    min_n=8, max_n=15,
    num_graph=10,  # 与测试集数量一致（你生成的测试图是10个）
    p=0.00, m=4
):
    """
    计算指定类型/规模测试图的贪心基线覆盖集
    Args:
        graph_type: 图类型（barabasi_albert/erdos_renyi/powerlaw）
        min_n: 节点数下限
        max_n: 节点数上限
        num_graph: 测试图数量
        p: ER/Powerlaw图的概率参数（BA图用0.00）
        m: BA/Powerlaw图的边参数
    Returns:
        贪心覆盖集大小列表
    """
    # 1. 构造测试图路径（与gen_graph_only.py输出格式完全一致）
    data_path = f"C:/GNN/data/mvc/gtype-{graph_type}-nrange-{min_n}-{max_n}-n_graph-{num_graph}-p-{p:.2f}-m-{m}.pkl"
    # 2. 加载测试图
    graphs = load_graph_data(data_path)
    if not graphs:
        raise ValueError(f"未加载到测试图，请检查路径：{data_path}")
    if len(graphs) != num_graph:
        raise ValueError(f"测试图数量不符，需{num_graph}个，实际加载{len(graphs)}个")
    
    # 3. 计算每个图的贪心覆盖集
    baseline_cover_sizes = []
    print(f"=== 开始计算 {graph_type}图（{min_n}-{max_n}节点，共{num_graph}个）的贪心基线 ===")
    for i, graph in enumerate(graphs, 1):
        cover_size, _ = mvc_approx_greedy(graph, verbose=False)
        baseline_cover_sizes.append(cover_size)
        print(f"图{i}/{num_graph} | 节点数={graph.num_nodes} | 贪心覆盖集大小={cover_size}")
    
    # 4. 输出结果（用于后续evaluate.py配置）
    print(f"\n=== {graph_type}图（{min_n}-{max_n}节点）贪心基线总结 ===")
    print(f"贪心覆盖集列表：{baseline_cover_sizes}")
    print(f"平均贪心覆盖集大小：{np.mean(baseline_cover_sizes):.2f}")
    print(f"数据路径：{data_path}")
    return baseline_cover_sizes

# 主函数：计算8-15节点BA图的贪心基线（与你生成的测试图完全匹配）
if __name__ == "__main__":
    # 调用参数：与run_generate_test.py生成的测试图一致
    calculate_baseline_sizes(
        graph_type="barabasi_albert",  # 图类型：BA图
        min_n=20, max_n=30,             # 节点范围：8-15
        num_graph=10,                  # 测试图数量：10个
        p=0.00,                        # BA图无需p参数，固定0.00
        m=4                            # BA图边参数，与生成时一致
    )