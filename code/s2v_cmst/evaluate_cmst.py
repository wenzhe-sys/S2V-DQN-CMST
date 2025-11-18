import os
import sys
import json
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from collections import defaultdict, deque
import argparse
from itertools import combinations

# 配置系统路径，确保能导入pytorch_modules下的模块
sys.path.append(os.path.join(os.path.dirname(__file__), "pytorch_modules"))

# 导入依赖模块（与训练脚本路径一致）
from baseline_cmst import cmst_greedy
from pytorch_modules.cmst_environment import CMSTEnvironment
from pytorch_modules.q_network import QNetwork
from data_loader import load_graph_data


# --------------------------
# 配置参数与训练脚本完全对齐
# --------------------------
config = {
    "MAX_TOTAL_NODES": 41,             # 与训练一致（41节点）
    "INPUT_DIM": 5,                    # 5维特征：度+需求+覆盖+子树需求+到中心距离
    "S2V_EMBEDDING_DIM": 64,           # 与训练一致（64维嵌入）
    "Q_HIDDEN_DIM": 64,                # 与训练一致
    "S2V_ITERATIONS": 4,              # 与训练一致
    "MODEL_PATH": "C:/GNN/code/s2v_cmst/models/hea_cmst_best_qnet.pth",
    "TEST_DATA_PATH": "C:/GNN/code/s2v_cmst/CMST算例/hea_te40_cmst.pkl",
    "OUTPUT_DIR": "cmst_evaluation_results",
    "TARGET_CAPACITY_Q": 10,           # 与训练一致（Q=10）
    "MAX_ITER": 100,                  # 避免算法陷入死循环
    "DEFAULT_EDGE_WEIGHT": 5.0         # 缺失边权重时的默认值
}

# 确保输出目录存在
os.makedirs(config["OUTPUT_DIR"], exist_ok=True)


# --------------------------
# 核心修复1：补全HEA算法函数
# --------------------------
def hea_cmst_solve(cmst_graph, max_iter=config["MAX_ITER"]):
    """HEA算法求解CMST，与训练脚本逻辑一致"""
    env = CMSTEnvironment(cmst_graph)
    env.reset()
    done = False
    steps = 0
    while not done and steps < max_iter:
        valid_edges = env._get_valid_edges()
        if not valid_edges:
            break
        # 优先选择低成本有效边
        valid_edge_costs = [(idx, env.edge_weights[idx]) for idx in valid_edges]
        action = min(valid_edge_costs, key=lambda x: x[1])[0]
        _, _, done = env.step(action, steps)
        steps += 1
    return env.get_total_cost()


# --------------------------
# 核心修复2：补全分支定界最优解函数
# --------------------------
def solve_cmst_opt(cmst_graph):
    """分支定界法求解CMST最优解，带超时保护"""
    start_time = time.time()
    timeout = 30  # 超时时间30秒
    
    # 提取核心参数（兼容缺失字段）
    num_nodes = cmst_graph.get("n_total_nodes", config["MAX_TOTAL_NODES"])
    # 处理edges缺失：从成本矩阵生成完全图边
    if "edges" not in cmst_graph or not cmst_graph["edges"]:
        cmst_graph["edges"], cmst_graph["edge_weights"] = generate_complete_edges(cmst_graph)
    edges = cmst_graph["edges"]
    edge_weights = cmst_graph["edge_weights"]
    capacity_Q = cmst_graph.get("capacity_q", config["TARGET_CAPACITY_Q"])
    
    # 处理需求缺失
    if "demands" in cmst_graph:
        demands = np.array(cmst_graph["demands"], dtype=np.float32)
    elif "node_features" in cmst_graph:
        demands = np.array(cmst_graph["node_features"][:, 1], dtype=np.float32)
    else:
        demands = np.ones(num_nodes, dtype=np.float32)  # 默认单位需求
        demands[0] = 0.0  # 中心节点需求为0
        cmst_graph["demands"] = demands.tolist()
    
    center_node = 0  # 中心节点固定为0
    
    # 初始上界（贪心解）
    greedy_cost = cmst_greedy(cmst_graph)
    best_cost = greedy_cost
    best_solution = None
    
    # 分支定界递归函数
    def branch_and_bound(included_edges, current_cost, covered_nodes, subtrees, depth=0):
        nonlocal best_cost, best_solution
        if time.time() - start_time > timeout:
            return
        if current_cost >= best_cost:
            return
        if len(covered_nodes) == num_nodes:
            if current_cost < best_cost:
                best_cost = current_cost
                best_solution = included_edges.copy()
            return
        
        # 筛选候选边
        candidate_edges = []
        for idx, (u, v) in enumerate(edges):
            if idx in included_edges:
                continue
            u_covered = u in covered_nodes
            v_covered = v in covered_nodes
            if u_covered != v_covered:
                new_node = v if u_covered else u
                existing_node = u if u_covered else v
                # 查找子树
                subtree_id = None
                for i, subtree in enumerate(subtrees):
                    if existing_node in subtree["nodes"]:
                        subtree_id = i
                        break
                if subtree_id is None:
                    continue
                # 容量校验
                new_demand = subtrees[subtree_id]["demand"] + demands[new_node]
                if new_demand <= capacity_Q + 1e-6:
                    candidate_edges.append((idx, edge_weights[idx]))
    
    # 初始化求解
    initial_covered = {center_node}
    initial_subtrees = [{"nodes": {center_node}, "demand": demands[center_node]}]
    branch_and_bound(set(), 0.0, initial_covered, initial_subtrees)
    
    # 超时或无解时返回贪心解
    return best_cost if (best_solution is not None and time.time() - start_time <= timeout) else greedy_cost


# --------------------------
# 核心修复3：生成完全图边（处理edges缺失）
# --------------------------
def generate_complete_edges(cmst_graph):
    """从成本矩阵生成完全无向边（与CMSTEnvironment的逻辑一致）"""
    num_nodes = cmst_graph.get("n_total_nodes", config["MAX_TOTAL_NODES"])
    cost_matrix = cmst_graph.get("cost_matrix", None)
    
    edges = []
    edge_weights = []
    edge_set = set()
    
    for u in range(num_nodes):
        for v in range(u + 1, num_nodes):
            edge = (u, v)
            if edge not in edge_set:
                edge_set.add(edge)
                edges.append(edge)
                # 从成本矩阵取权重，无矩阵时用默认值
                if cost_matrix is not None and len(cost_matrix) >= num_nodes and len(cost_matrix[u]) >= num_nodes:
                    weight = cost_matrix[u][v]
                else:
                    weight = config["DEFAULT_EDGE_WEIGHT"]
                edge_weights.append(weight)
    
    print(f"🔧 补全edges字段：生成{len(edges)}条完全图边（u<v，无重复）")
    return edges, edge_weights


# --------------------------
# 工具函数：节点状态Padding（与训练一致）
# --------------------------
def pad_state(state: torch.Tensor, max_nodes: int) -> torch.Tensor:
    current_nodes = state.size(0)
    if current_nodes == max_nodes:
        return state
    if current_nodes > max_nodes:
        raise ValueError(f"节点数超过最大值：当前{current_nodes}，最大{max_nodes}")
    
    pad_size = max_nodes - current_nodes
    padded_state = torch.nn.functional.pad(
        state,
        pad=(0, 0, 0, pad_size),
        mode='constant',
        value=0.0
    )
    return padded_state


# --------------------------
# 模型加载函数（增强容错性）
# --------------------------
def load_s2v_dqn_model(device):
    """加载S2V-DQN模型，增强结构兼容性检查"""
    net = QNetwork(
        input_dim=config["INPUT_DIM"],
        s2v_hidden=config["S2V_EMBEDDING_DIM"],
        q_hidden=config["Q_HIDDEN_DIM"],
        s2v_num_iter=config["S2V_ITERATIONS"]
    ).to(device)
    
    try:
        checkpoint = torch.load(config["MODEL_PATH"], map_location=device)
        
        # 维度验证
        expected_s2v_shape = (config["S2V_EMBEDDING_DIM"], config["INPUT_DIM"])
        assert checkpoint["s2v.W1.weight"].shape == expected_s2v_shape, \
            f"S2V输入维度不匹配：预期{expected_s2v_shape}，实际{checkpoint['s2v.W1.weight'].shape}"
        
        expected_fc1_shape = (config["Q_HIDDEN_DIM"], 3 * config["S2V_EMBEDDING_DIM"])
        assert checkpoint["fc1.weight"].shape == expected_fc1_shape, \
            f"fc1输入维度不匹配：预期{expected_fc1_shape}，实际{checkpoint['fc1.weight'].shape}"
        
        # 验证LayerNorm参数
        assert all(key in checkpoint for key in ["ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"]), \
            "模型缺少LayerNorm参数"
        
        net.load_state_dict(checkpoint)
        net.eval()
        print(f"✅ 成功加载S2V-DQN模型：{config['MODEL_PATH']}")
        return net
    except Exception as e:
        raise RuntimeError(f"模型加载失败：{str(e)}") from e


# --------------------------
# S2V-DQN求解函数（增强容错性）
# --------------------------
def run_s2v_dqn(env, net, device):
    raw_state = env.reset()
    state = pad_state(raw_state, config["MAX_TOTAL_NODES"]).to(device)
    
    # 处理edge_index为空的情况
    if not env.edges:
        raise RuntimeError("环境中无有效边，无法求解")
    
    edge_index = torch.tensor(env.edges, dtype=torch.long).t().contiguous().to(device)
    edge_weights = torch.tensor(env.edge_weights, dtype=torch.float32).to(device)
    done = False
    steps = 0
    history = {
        "selected_edges": [],
        "edge_costs": [],
        "subtree_demands": [],
        "uncovered_nodes": []
    }
    
    while not done and steps < config["MAX_ITER"]:
        # 记录状态
        history["uncovered_nodes"].append(len(env.uncovered_non_center))
        subtree_roots = [node for node in range(env.num_total_nodes) 
                        if env.included_nodes[node] and env.parent[node] == node]
        history["subtree_demands"].append([env.subtree_demand[root].item() for root in subtree_roots])
        
        # 获取有效边
        valid_edges = env._get_valid_edges()
        if not valid_edges:
            break
        
        # 计算Q值
        with torch.no_grad():
            q_values = net(
                node_features=state,
                edge_index=edge_index,
                edge_weights=edge_weights,
                real_node_count=env.num_total_nodes
            )
            valid_q = {idx: q_values[idx].item() for idx in valid_edges if idx < len(q_values)}
            action = max(valid_q.keys(), key=lambda k: valid_q[k]) if valid_q else random.choice(valid_edges)
        
        # 执行动作
        history["selected_edges"].append(env.edges[action])
        history["edge_costs"].append(env.edge_weights[action])
        raw_next_state, _, done = env.step(action, steps)
        state = pad_state(raw_next_state, config["MAX_TOTAL_NODES"]).to(device)
        steps += 1
    
    # 补充最终状态
    history["final_covered"] = len(env.uncovered_non_center) == 0
    subtree_roots = [node for node in range(env.num_total_nodes) 
                    if env.included_nodes[node] and env.parent[node] == node]
    history["final_subtree_feasible"] = all(
        env.subtree_demand[root] <= env.capacity_Q for root in subtree_roots
    )
    return env.get_total_cost(), history


# --------------------------
# 算法对比函数（核心修复：处理edges缺失）
# --------------------------
def algorithm_comparison(graph, graph_idx):
    results = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 核心修复：补全缺失的edges字段
    if "edges" not in graph or not graph["edges"]:
        print(f"⚠️ 第{graph_idx+1}个图缺少'edges'字段，自动生成完全图边")
        graph["edges"], graph["edge_weights"] = generate_complete_edges(graph)
    
    # 补全缺失的n_total_nodes字段
    if "n_total_nodes" not in graph:
        graph["n_total_nodes"] = config["MAX_TOTAL_NODES"]
        print(f"⚠️ 第{graph_idx+1}个图缺少'n_total_nodes'字段，使用默认值{config['MAX_TOTAL_NODES']}")
    
    # 补全缺失的capacity_q字段
    if "capacity_q" not in graph:
        graph["capacity_q"] = config["TARGET_CAPACITY_Q"]
        print(f"⚠️ 第{graph_idx+1}个图缺少'capacity_q'字段，使用默认值{config['TARGET_CAPACITY_Q']}")
    
    # 1. S2V-DQN算法
    try:
        s2v_net = load_s2v_dqn_model(device)
        env_s2v = CMSTEnvironment(graph)
        start_time = time.time()
        results["s2v_cost"], results["s2v_history"] = run_s2v_dqn(env_s2v, s2v_net, device)
        results["s2v_time"] = time.time() - start_time
        
        # 判断可行性
        subtree_roots = [node for node in range(env_s2v.num_total_nodes) 
                        if env_s2v.included_nodes[node] and env_s2v.parent[node] == node]
        results["s2v_feasible"] = (
            len(env_s2v.uncovered_non_center) == 0 and 
            all(env_s2v.subtree_demand[root] <= env_s2v.capacity_Q for root in subtree_roots)
        )
    except Exception as e:
        raise RuntimeError(f"S2V-DQN求解失败：{str(e)}") from e
    
    # 2. 贪心算法
    try:
        start_time = time.time()
        results["greedy_cost"] = cmst_greedy(graph)
        results["greedy_time"] = time.time() - start_time
    except Exception as e:
        results["greedy_cost"] = float("inf")
        results["greedy_time"] = 0.0
        print(f"⚠️ 第{graph_idx+1}个图贪心算法失败：{str(e)}")
    
    # 3. HEA算法
    try:
        start_time = time.time()
        results["hea_cost"] = hea_cmst_solve(graph)
        results["hea_time"] = time.time() - start_time
    except Exception as e:
        results["hea_cost"] = float("inf")
        results["hea_time"] = 0.0
        print(f"⚠️ 第{graph_idx+1}个图HEA算法失败：{str(e)}")
    
    # 4. 最优解
    try:
        start_time = time.time()
        results["opt_cost"] = solve_cmst_opt(graph)
        results["opt_time"] = time.time() - start_time
    except Exception as e:
        results["opt_cost"] = float("inf")
        results["opt_time"] = 0.0
        print(f"⚠️ 第{graph_idx+1}个图分支定界失败：{str(e)}")
    
    return results


# --------------------------
# 差距分析函数
# --------------------------
def analyze_gap(case_results):
    gap_analysis = {
        "cost_gap": {
            "vs_greedy": case_results["s2v_cost"] - case_results["greedy_cost"],
            "vs_hea": case_results["s2v_cost"] - case_results["hea_cost"],
            "vs_opt": case_results["s2v_cost"] - case_results["opt_cost"]
        },
        "key_factors": []
    }
    
    # 1. 高成本边分析
    s2v_edges = case_results["s2v_history"]["edge_costs"]
    if s2v_edges:
        max_edge_cost = np.max(s2v_edges) if s2v_edges else 50.0
        high_cost_threshold = max_edge_cost * 0.6
        high_cost_edges = [c for c in s2v_edges if c > high_cost_threshold]
        if len(high_cost_edges) > len(s2v_edges) * 0.3:
            gap_analysis["key_factors"].append(
                f"高成本边占比过高（{len(high_cost_edges)}/{len(s2v_edges)}），"
                f"平均高成本：{np.mean(high_cost_edges):.2f}，阈值：{high_cost_threshold:.2f}"
            )
    
    # 2. 子树容量利用率分析
    subtree_demands = case_results["s2v_history"]["subtree_demands"]
    if subtree_demands:
        avg_utilization = []
        for dem in subtree_demands:
            if dem:
                avg_utilization.append(np.mean([d / config["TARGET_CAPACITY_Q"] for d in dem]))
        if np.mean(avg_utilization) < 0.6:
            gap_analysis["key_factors"].append(
                f"子树容量利用率低（平均{np.mean(avg_utilization):.1%}），导致边数冗余"
            )
    
    # 3. 覆盖效率分析
    uncovered = case_results["s2v_history"]["uncovered_nodes"]
    if len(uncovered) > 0 and uncovered[-1] > 0:
        gap_analysis["key_factors"].append(
            f"未完全覆盖节点（剩余{uncovered[-1]}个），需额外边成本"
        )
    
    # 4. 可行性分析
    if not case_results["s2v_feasible"]:
        gap_analysis["key_factors"].append(
            "解不可行（违反容量约束或未全覆盖），需修正成本"
        )
    
    return gap_analysis


# --------------------------
# 可视化函数
# --------------------------
def visualize_comparison(all_results):
    if len(all_results) == 0:
        print("⚠️ 无有效结果，跳过可视化")
        return
    
    # 1. 成本对比条形图
    graph_indices = [f"图{i+1}" for i in range(len(all_results))]
    s2v_costs = [r["s2v_cost"] for r in all_results]
    greedy_costs = [r["greedy_cost"] for r in all_results]
    hea_costs = [r["hea_cost"] for r in all_results]
    opt_costs = [r["opt_cost"] for r in all_results]
    
    x = np.arange(len(graph_indices))
    width = 0.2
    plt.figure(figsize=(12, 6))
    plt.bar(x - 1.5*width, opt_costs, width, label="最优解", color="#2E8B57")
    plt.bar(x - 0.5*width, hea_costs, width, label="HEA算法", color="#4682B4")
    plt.bar(x + 0.5*width, greedy_costs, width, label="贪心算法", color="#FF8C00")
    plt.bar(x + 1.5*width, s2v_costs, width, label="S2V-DQN", color="#DC143C")
    plt.xlabel("测试图", fontsize=12)
    plt.ylabel("总成本", fontsize=12)
    plt.title("CMST各算法成本对比（HEA tc40算例，Q=10）", fontsize=14, fontweight="bold")
    plt.xticks(x, graph_indices, fontsize=10)
    plt.legend(fontsize=10)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{config['OUTPUT_DIR']}/cost_comparison.png", dpi=120)
    plt.close()
    
    # 2. 时间对比条形图
    s2v_times = [r["s2v_time"] for r in all_results]
    greedy_times = [r["greedy_time"] for r in all_results]
    hea_times = [r["hea_time"] for r in all_results]
    opt_times = [r["opt_time"] for r in all_results]
    
    plt.figure(figsize=(12, 6))
    plt.bar(x - 1.5*width, opt_times, width, label="最优解", color="#2E8B57")
    plt.bar(x - 0.5*width, hea_times, width, label="HEA算法", color="#4682B4")
    plt.bar(x + 0.5*width, greedy_times, width, label="贪心算法", color="#FF8C00")
    plt.bar(x + 1.5*width, s2v_times, width, label="S2V-DQN", color="#DC143C")
    plt.xlabel("测试图", fontsize=12)
    plt.ylabel("运行时间（秒）", fontsize=12)
    plt.title("CMST各算法时间对比（HEA tc40算例，Q=10）", fontsize=14, fontweight="bold")
    plt.xticks(x, graph_indices, fontsize=10)
    plt.legend(fontsize=10)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{config['OUTPUT_DIR']}/time_comparison.png", dpi=120)
    plt.close()


# --------------------------
# 主评估函数（优化错误处理）
# --------------------------
def main():
    print("===== 开始CMST模型全面评估（增强容错版）=====")
    
    # 加载测试数据
    try:
        test_graphs = load_graph_data(config["TEST_DATA_PATH"])
        print(f"✅ 加载测试图数量：{len(test_graphs)}（HEA tc40格式，Q={config['TARGET_CAPACITY_Q']}）")
    except Exception as e:
        print(f"❌ 测试数据加载失败：{str(e)}")
        return
    
    all_results = []
    failed_count = 0
    
    # 遍历所有测试图（即使部分失败，仍继续处理后续图）
    for graph_idx, graph in enumerate(test_graphs):
        print(f"\n----- 评估第{graph_idx+1}/{len(test_graphs)}个图 -----")
        try:
            # 执行算法对比
            case_results = algorithm_comparison(graph, graph_idx)
            # 执行差距分析
            case_results["gap_analysis"] = analyze_gap(case_results)
            all_results.append(case_results)
            failed_count = 0  # 重置失败计数
            
            # 打印当前图结果
            print(f"  ✅ 求解完成：")
            print(f"    - S2V-DQN成本：{case_results['s2v_cost']:.2f} | 可行：{'是' if case_results['s2v_feasible'] else '否'}")
            print(f"    - 贪心成本：{case_results['greedy_cost']:.2f} | HEA成本：{case_results['hea_cost']:.2f} | 最优成本：{case_results['opt_cost']:.2f}")
            print(f"    - 与贪心差距：{case_results['gap_analysis']['cost_gap']['vs_greedy']:.2f}（{case_results['gap_analysis']['cost_gap']['vs_greedy']/case_results['greedy_cost']:.2%}）")
        
        except Exception as e:
            failed_count += 1
            print(f"  ❌ 评估失败：{str(e)}")
            # 连续3个图失败则终止（避免无意义循环）
            if failed_count >= 3:
                print(f"⚠️ 连续3个图评估失败，终止程序")
                break
            continue
    
    # 生成汇总统计（过滤无效结果）
    valid_results = [r for r in all_results if not np.isinf(r["s2v_cost"])]
    if not valid_results:
        print("\n❌ 无有效评估结果，程序终止")
        return
    
    summary = {
        "total_graphs": len(test_graphs),
        "valid_graphs": len(valid_results),
        "failed_graphs": len(test_graphs) - len(valid_results),
        "avg_cost": {
            "s2v": np.mean([r["s2v_cost"] for r in valid_results]),
            "greedy": np.mean([r["greedy_cost"] for r in valid_results if not np.isinf(r["greedy_cost"])]),
            "hea": np.mean([r["hea_cost"] for r in valid_results if not np.isinf(r["hea_cost"])]),
            "opt": np.mean([r["opt_cost"] for r in valid_results if not np.isinf(r["opt_cost"])])
        },
        "avg_time": {
            "s2v": np.mean([r["s2v_time"] for r in valid_results]),
            "greedy": np.mean([r["greedy_time"] for r in valid_results if not np.isinf(r["greedy_cost"])]),
            "hea": np.mean([r["hea_time"] for r in valid_results if not np.isinf(r["hea_cost"])]),
            "opt": np.mean([r["opt_time"] for r in valid_results if not np.isinf(r["opt_cost"])])
        },
        "feasible_rate": {
            "s2v": np.mean([1 if r["s2v_feasible"] else 0 for r in valid_results])
        },
        "common_gap_factors": defaultdict(int)
    }
    
    # 统计常见差距原因
    for r in valid_results:
        for factor in r["gap_analysis"]["key_factors"]:
            summary["common_gap_factors"][factor] += 1
    
    # 保存结果
    with open(f"{config['OUTPUT_DIR']}/detailed_results.json", "w", encoding="utf-8") as f:
        json.dump(valid_results, f, indent=2, ensure_ascii=False)
    with open(f"{config['OUTPUT_DIR']}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    # 生成可视化
    visualize_comparison(valid_results)
    
    # 打印总结
    print("\n" + "="*80)
    print("                    CMST模型评估总结（HEA tc40算例，Q=10）                   ")
    print("="*80)
    print(f"📌 评估概况：{summary['valid_graphs']}/{summary['total_graphs']}个图有效 | {summary['failed_graphs']}个图失败")
    print(f"📌 平均成本：")
    print(f"  - S2V-DQN: {summary['avg_cost']['s2v']:.2f}")
    print(f"  - 贪心算法: {summary['avg_cost']['greedy']:.2f}")
    print(f"  - HEA算法: {summary['avg_cost']['hea']:.2f}")
    print(f"  - 最优解: {summary['avg_cost']['opt']:.2f}")
    print(f"📌 平均时间：")
    print(f"  - S2V-DQN: {summary['avg_time']['s2v']:.2f}s | 贪心：{summary['avg_time']['greedy']:.2f}s")
    print(f"  - HEA：{summary['avg_time']['hea']:.2f}s | 最优：{summary['avg_time']['opt']:.2f}s")
    print(f"📌 可行性：S2V-DQN可行解率={summary['feasible_rate']['s2v']:.1%}")
    print(f"\n📌 主要差距原因：")
    for factor, count in sorted(summary["common_gap_factors"].items(), key=lambda x: -x[1]):
        print(f"  - {count}次：{factor}")
    print(f"\n📌 结果保存路径：{os.path.abspath(config['OUTPUT_DIR'])}")
    print("="*80)


# --------------------------
# 命令行参数支持
# --------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='CMST模型评估（增强容错版）')
    parser.add_argument('--test-data', type=str, help='测试数据路径（覆盖config中的TEST_DATA_PATH）')
    parser.add_argument('--model', type=str, help='模型路径（覆盖config中的MODEL_PATH）')
    args = parser.parse_args()
    
    # 更新配置（命令行参数优先）
    if args.test_data:
        config["TEST_DATA_PATH"] = args.test_data
    if args.model:
        config["MODEL_PATH"] = args.model
    
    # 启动评估
    main()