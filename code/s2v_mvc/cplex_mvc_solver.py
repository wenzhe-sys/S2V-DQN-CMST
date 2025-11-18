# cplex_mvc_solver.py（使用 OR-Tools 替代 CPLEX）
from ortools.linear_solver import pywraplp
from pytorch_modules.test_data_loader import load_graph_data
import numpy as np

def solve_mvc_cplex(graph):
    """用 OR-Tools 求解 MVC 最优覆盖集大小（替代 CPLEX）"""
    num_nodes = graph.num_nodes
    edges = graph.edge_index.cpu().T.numpy()  # 确保是 numpy 数组

    # 创建求解器实例（使用 CBC 求解器）
    solver = pywraplp.Solver('SolveMVC', pywraplp.Solver.CBC_MIXED_INTEGER_PROGRAMMING)

    # 变量：x[v] ∈ {0, 1}，表示是否选择节点 v
    x = {}
    for v in range(num_nodes):
        x[v] = solver.BoolVar(f'x_{v}')

    # 目标函数：最小化选中的节点数
    solver.Minimize(solver.Sum([x[v] for v in range(num_nodes)]))

    # 约束：每条边 (u, v) 至少有一个端点被选中
    for idx, (u, v) in enumerate(edges):
        if u != v:  # 排除自环
            solver.Add(x[u] + x[v] >= 1)

    # 设置时间限制（3600 秒）
    solver.SetTimeLimit(3600 * 1000)  # 单位是毫秒

    # 求解
    status = solver.Solve()

    if status == pywraplp.Solver.OPTIMAL or status == pywraplp.Solver.FEASIBLE:
        return int(solver.Objective().Value())  # 返回最优（或可行）解的目标值
    else:
        print("未找到最优解或可行解")
        return -1  # 表示求解失败
    
def calculate_opt_sizes(
    graph_type="barabasi_albert",
    min_n=20, max_n=30,
    num_graph=10,  # 测试集图数量（与run_generate_test.py一致）
    p=0.00, m=4
):
    # 1. 构造数据路径（与gen_graph_only.py的输出路径格式完全一致）
    data_path = f"C:/GNN/data/mvc/gtype-{graph_type}-nrange-{min_n}-{max_n}-n_graph-{num_graph}-p-{p:.2f}-m-{m}.pkl"
    # 2. 加载测试图（与原逻辑一致）
    graphs = load_graph_data(data_path)
    if not graphs:
        raise ValueError(f"未加载到图数据，请检查路径：{data_path}")
    # 3. 计算每个图的最优解（原逻辑不变）
    opt_sizes = [solve_mvc_cplex(g) for g in graphs]
    print(f"=== {graph_type}图（{min_n}-{max_n}节点）的最优解列表 ===")
    print(f"最优解：{opt_sizes}")
    print(f"数据路径：{data_path}")
    return opt_sizes, data_path
# 加载测试图并求解


# 调用示例：计算20-50节点ER图的最优解（10个图）
if __name__ == "__main__":
    calculate_opt_sizes(
        #graph_type="erdos_renyi"
    graph_type="barabasi_albert",  # 正确：实际生成的图类型
        min_n=20, max_n=30,           # 正确：实际节点范围
        num_graph=10,                 # 正确：实际图数量（13个）
        p=0.00,                       # 正确：BA图p=0.00（无意义但需与生成时一致）
        m=4                           # 正确：与生成时的m=4一致
    )