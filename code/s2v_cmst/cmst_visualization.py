import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os
import matplotlib
import matplotlib.font_manager as fm
# 中文字体配置（Windows系统）
font_path = "C:/Windows/Fonts/simhei.ttf"
font_prop = fm.FontProperties(fname=font_path)
matplotlib.rcParams["font.family"] = font_prop.get_name()

# --------------------------
# 关键修复1：确保正确导入train_cmst中的函数
# （必须放在所有依赖这两个函数的代码之前）
# --------------------------
try:
    from train_cmst import load_hea_cmst_data, pad_state
    print("✅ 成功从train_cmst导入load_hea_cmst_data和pad_state函数")
except ImportError as e:
    raise ImportError(
        f"❌ 导入train_cmst模块失败：{str(e)}\n"
        "请检查：1. train_cmst.py是否在同一目录（c:/GNN/code/s2v_cmst/）\n"
        "       2. train_cmst.py中是否正确定义了load_hea_cmst_data和pad_state函数\n"
        "       3. train_cmst.py中无自导入语句（如from train_cmst import ...）"
    ) from e

# 导入其他依赖模块
from pytorch_modules.cmst_environment import CMSTEnvironment
from pytorch_modules.q_network import QNetwork  # 确保QNetwork定义正确接收edge_weights
from baseline_cmst import cmst_greedy


# --------------------------
# 1. 配置参数（移除硬编码节点数，匹配QNetwork定义）
# --------------------------
config = {
    "HEA_PKL_PATH": "C:/GNN/code/s2v_cmst/CMST算例/hea_tc80_cmst.pkl",  # 可切换为tc40/tc80
    "TARGET_CAPACITY_Q": 10,          
    "MAX_TOTAL_NODES": None,  # 动态从算例获取，不再硬编码
    "INPUT_DIM": 5,  # 严格匹配：度+需求+覆盖+子树需求+到中心距离（5维）
    "S2V_EMBEDDING_DIM": 64,         
    "S2V_ITERATIONS": 6,  # 与train_cmst.py一致
    "Q_HIDDEN_DIM": 64,              
    "EPS": 0.05,                     
    "GREEDY_COLOR": "#FF5722",
    "MAX_STEPS": 200  # 动态适配多节点算例，避免步数不足
}


# --------------------------
# 2. 模型初始化（动态获取节点数+修复维度验证）
# --------------------------
def init_visualization_env():
    # 关键修复2：调用导入的load_hea_cmst_data函数加载算例
    try:
        hea_graphs = load_hea_cmst_data(config["HEA_PKL_PATH"], config["TARGET_CAPACITY_Q"])
    except Exception as e:
        raise RuntimeError(f"❌ 加载HEA算例失败：{str(e)}") from e
    
    if not hea_graphs:
        raise ValueError(f"❌ 从{config['HEA_PKL_PATH']}未加载到任何算例")
    cmst_graph = hea_graphs[0]
    
    # 关键修复3：动态获取算例节点数，更新config
    config["MAX_TOTAL_NODES"] = cmst_graph["n_total_nodes"]
    print(f"✅ 从算例动态获取配置：总节点数={config['MAX_TOTAL_NODES']} | 非中心节点数={config['MAX_TOTAL_NODES']-1}")
    
    # 计算贪心成本（为环境初始化提供必要参数）
    greedy_cost = cmst_greedy(cmst_graph)
    
    # 初始化CMST环境（生成5维节点特征）
    env = CMSTEnvironment(cmst_graph, greedy_cost)
    raw_state = env.reset()  # 输出维度应为 [MAX_TOTAL_NODES, 5]
    print(f"✅ 环境reset后state维度：{raw_state.shape}（需为[{config['MAX_TOTAL_NODES']},5]）")
    if raw_state.shape[1] != config["INPUT_DIM"]:
        raise RuntimeError(f"❌ 环境返回state特征维度错误：实际{raw_state.shape[1]}维，需{config['INPUT_DIM']}维")
    
    # 关键修复4：使用动态节点数进行Padding
    try:
        state = pad_state(raw_state, config["MAX_TOTAL_NODES"]).to("cpu")
        print(f"✅ Padding后state维度：{state.shape}（需为[{config['MAX_TOTAL_NODES']},5]）")
    except Exception as e:
        raise RuntimeError(f"❌ 状态Padding失败：{str(e)}") from e
    
    # 初始化QNetwork（严格匹配train_cmst的模型结构）
    policy_net = QNetwork(
        input_dim=config["INPUT_DIM"],
        s2v_hidden=config["S2V_EMBEDDING_DIM"],
        q_hidden=config["Q_HIDDEN_DIM"],
        s2v_num_iter=config["S2V_ITERATIONS"]
    ).to("cpu")
    
    # 加载训练模型（增强维度验证）
    best_model_path = "C:/GNN/code/s2v_cmst/models/hea_cmst_best_qnet.pth"
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location="cpu")
        
        # 验证1：S2V输入维度（W1.weight应为 [S2V_EMBEDDING_DIM, INPUT_DIM] = [64,5]）
        expected_s2v_input = (config["S2V_EMBEDDING_DIM"], config["INPUT_DIM"])
        assert checkpoint["s2v.W1.weight"].shape == expected_s2v_input, \
            f"S2V输入维度不匹配：需{expected_s2v_input}，实际{checkpoint['s2v.W1.weight'].shape}\n" \
            "请确认train_cmst和cmst_visualization的INPUT_DIM均为5"
        
        # 验证2：fc1输入维度（3*S2V_EMBEDDING_DIM = 192，故fc1.weight应为[64,192]）
        expected_fc1_input = (config["Q_HIDDEN_DIM"], 3 * config["S2V_EMBEDDING_DIM"])
        assert checkpoint["fc1.weight"].shape == expected_fc1_input, \
            f"fc1输入维度不匹配：需{expected_fc1_input}，实际{checkpoint['fc1.weight'].shape}\n" \
            "请确认QNetwork定义中fc1输入为3*s2v_hidden"
        
        policy_net.load_state_dict(checkpoint)
        policy_net.eval()
        print(f"✅ 加载最优模型：{best_model_path}")
        print(f"  - S2V配置：{config['S2V_EMBEDDING_DIM']}维嵌入，{config['S2V_ITERATIONS']}次消息传递")
    else:
        print("⚠️ 未找到预训练模型，使用随机初始化模型演示（可能仍有维度问题）")
    
    # 运行贪心算法获取对比结果
    greedy_result = run_greedy_algorithm(cmst_graph)
    print(f"✅ 贪心算法求解完成：成本={greedy_result['total_cost']:.2f}，边数={len(greedy_result['edges'])}")
    
    return env, state, policy_net, cmst_graph, greedy_result


# --------------------------
# 3. 单步求解（适配动态节点数+调整最大步数）
# --------------------------
def run_single_step(env, state, policy_net, step, greedy_edges):
    real_node_count = env.num_total_nodes
    edge_idx = torch.tensor(env.edges, dtype=torch.long).t().contiguous().to("cpu")
    edge_weights = torch.tensor(env.edge_weights, dtype=torch.float32).to("cpu")
    uncovered_count = len(env.uncovered_non_center)
    
    # 极端场景补边
    if uncovered_count == 1:
        edge_idx, valid_edges, edge_weights = force_add_center_edge(env, "cpu")
        print(f"🔧 补边后：edge_idx维度{edge_idx.shape}，edge_weights维度{edge_weights.shape}")
    else:
        valid_edges = env._get_valid_edges()
    
    if not valid_edges:
        done = True
        return build_empty_vis_data(env, step, uncovered_count, greedy_edges), state, done
    
    # ε-贪婪动作选择
    if np.random.random() < config["EPS"]:
        action = np.random.choice(valid_edges)
        action_type = "探索（随机）"
    else:
        with torch.no_grad():
            q_all = policy_net(
                node_features=state, 
                edge_index=edge_idx, 
                edge_weights=edge_weights, 
                real_node_count=real_node_count
            )
            valid_q = {idx: q_all[idx].item() for idx in valid_edges if idx < len(q_all)}
            action = max(valid_q.keys(), key=lambda k: valid_q[k]) if valid_q else np.random.choice(valid_edges)
            action_type = "利用（Q值最大）"
    
    # 执行动作
    selected_edge = env.edges[action]
    selected_cost = env.edge_weights[action]
    raw_next_state, reward, done = env.step(action, step)
    if raw_next_state.shape[1] != config["INPUT_DIM"]:
        print(f"⚠️ step后state维度异常：{raw_next_state.shape}（需为[{config['MAX_TOTAL_NODES']},5]）")
    next_state = pad_state(raw_next_state, config["MAX_TOTAL_NODES"]).to("cpu")
    
    # 记录R-subtree结构
    subtree_dict = {}
    for node in range(env.num_total_nodes):
        if env.included_nodes[node]:
            root = env._find_root(node)
            if root not in subtree_dict:
                subtree_dict[root] = []
            subtree_dict[root].append(node)
    
    # 整理可视化数据
    is_greedy_edge = selected_edge in greedy_edges or (selected_edge[1], selected_edge[0]) in greedy_edges
    
    vis_data = {
        "step": step,
        "nodes": {
            "center": env.center_node,
            "covered": [n for n in range(env.num_total_nodes) if env.included_nodes[n] and n != env.center_node],
            "uncovered": list(env.uncovered_non_center)
        },
        "edges": {
            "all": env.edges,
            "valid": [env.edges[idx] for idx in valid_edges],
            "selected": selected_edge,
            "subtree_edges": get_subtree_edges(subtree_dict, env.edges),
            "greedy": greedy_edges,
            "is_greedy_edge": is_greedy_edge
        },
        "subtree_info": {
            "dict": subtree_dict,
            "count": len(subtree_dict) - 1 if env.center_node in subtree_dict else len(subtree_dict),
            "demands": {root: env.subtree_demand[root].item() for root in subtree_dict}
        },
        "info": {
            "uncovered_count": uncovered_count,
            "selected_cost": selected_cost,
            "reward": reward,
            "action_type": action_type,
            "done": done,
            "total_cost": env.get_total_cost(),
            "greedy_cost": env.greedy_cost
        },
        "next_state": next_state
    }
    return vis_data, next_state, done


# --------------------------
# 4. 辅助工具函数（适配动态节点数）
# --------------------------
def force_add_center_edge(env, device):
    uncovered_nodes = list(env.uncovered_non_center)
    if len(uncovered_nodes) != 1:
        edge_idx = torch.tensor(env.edges, dtype=torch.long).t().contiguous().to(device)
        edge_weights = torch.tensor(env.edge_weights, dtype=torch.float32).to(device)
        return edge_idx, env._get_valid_edges(), edge_weights
    
    last_node = uncovered_nodes[0]
    center_node = env.center_node
    new_edge = tuple(sorted((center_node, last_node)))
    
    if new_edge not in env.edge_set:
        new_weight = np.mean(env.edge_weights) if env.edge_weights else 5.0
        env.edges.append(new_edge)
        env.edge_set.add(new_edge)
        env.edge_weights.append(new_weight)
        env.adj_list[center_node].append(last_node)
        env.adj_list[last_node].append(center_node)
        env.num_edges += 1
        print(f"🔧 补边：中心{center_node}→未覆盖节点{last_node}（权重{new_weight:.2f}）")
    
    env.uncovered_non_center.discard(last_node)
    valid_edges = env._get_valid_edges()
    env.uncovered_non_center.add(last_node)
    edge_idx = torch.tensor(env.edges, dtype=torch.long).t().contiguous().to(device)
    edge_weights = torch.tensor(env.edge_weights, dtype=torch.float32).to(device)
    return edge_idx, valid_edges, edge_weights

def get_subtree_edges(subtree_dict, all_edges):
    subtree_edges = []
    edge_set = set(all_edges)
    for root, nodes in subtree_dict.items():
        for i in range(len(nodes)):
            for j in range(i+1, len(nodes)):
                edge = tuple(sorted((nodes[i], nodes[j])))
                if edge in edge_set:
                    subtree_edges.append(edge)
    return subtree_edges

def build_empty_vis_data(env, step, uncovered_count, greedy_edges):
    return {
        "step": step,
        "nodes": {"center": env.center_node, "covered": [], "uncovered": list(env.uncovered_non_center)},
        "edges": {
            "all": env.edges, 
            "valid": [], 
            "selected": None, 
            "subtree_edges": [],
            "greedy": greedy_edges,
            "is_greedy_edge": False
        },
        "subtree_info": {"dict": {}, "count": 0, "demands": {}},
        "info": {
            "uncovered_count": uncovered_count,
            "selected_cost": 0.0,
            "reward": 0.0,
            "action_type": "无有效边",
            "done": True,
            "total_cost": env.get_total_cost(),
            "greedy_cost": env.greedy_cost
        },
        "next_state": env.state
    }

def run_greedy_algorithm(cmst_graph):
    temp_greedy_cost = cmst_greedy(cmst_graph)
    temp_env = CMSTEnvironment(cmst_graph, temp_greedy_cost)
    temp_env.reset()
    done = False
    steps = 0
    
    while not done and steps < config["MAX_STEPS"]:
        valid_edges = temp_env._get_valid_edges()
        if not valid_edges:
            break
            
        # 贪心选择：成本最低的有效边
        edge_costs = [(idx, temp_env.edge_weights[idx]) for idx in valid_edges]
        action = min(edge_costs, key=lambda x: x[1])[0]
        
        _, _, done = temp_env.step(action, steps)
        steps += 1
    
    return {
        "edges": temp_env.selected_edges,
        "total_cost": temp_env.get_total_cost()
    }


# --------------------------
# 5. 可视化绘制（适配多节点显示）
# --------------------------
def init_plot():
    fig, (ax, ax_info) = plt.subplots(1, 2, figsize=(20, 10))  # 扩大画布，适配多节点
    # 动态设置标题，显示当前算例
    fig.suptitle(f"S2V-DQN求解CMST过程可视化（HEA {os.path.basename(config['HEA_PKL_PATH']).split('_')[1]}算例，Q=10）", 
                 fontsize=16, fontweight="bold")
    
    # 左图：图结构可视化（动态调整显示范围，适配多节点）
    max_radius = 60 if config["MAX_TOTAL_NODES"] <= 41 else 80  # tc40→60，tc80→80
    ax.set_xlim(-max_radius, 2*max_radius)
    ax.set_ylim(-max_radius, 2*max_radius)
    ax.set_aspect("equal")
    ax.set_title(f"""CMST解构造
    红色*=中心节点 | 彩色=已覆盖节点（按子树区分） | 紫色=未覆盖节点
    橙色粗线=选中边 | 蓝色虚线=有效边 | 彩色线=子树内部边
    棕色虚线=贪心算法选择的边
    算例配置：{config['MAX_TOTAL_NODES']}节点 | 子树容量Q={config['TARGET_CAPACITY_Q']}""", fontsize=12)
    
    # 右图：信息面板
    ax_info.axis("off")
    ax_info.set_title("实时状态信息", fontsize=14)
    
    # 初始化绘图元素（动态生成node_labels，适配节点数）
    plot_elements = {
        "center_node": ax.scatter([], [], c="#D32F2F", s=300, marker="*", label="中心节点（0）"),
        "covered_nodes": [],  # 不同子树的节点
        "uncovered_nodes": ax.scatter([], [], c="#7B1FA2", s=150, alpha=0.7, label="未覆盖节点"),
        "all_edges": ax.plot([], [], c="#E0E0E0", alpha=0.3, label="所有边")[0],
        "valid_edges": ax.plot([], [], c="#1976D2", linestyle="--", linewidth=2, alpha=0.8, label="有效边")[0],
        "subtree_edges": [],  # 不同子树的边
        "selected_edge": ax.plot([], [], c="#FF8F00", linewidth=4, alpha=0.9, label="选中边")[0],
        "greedy_edges": ax.plot([], [], c=config["GREEDY_COLOR"], linewidth=2, alpha=0.6, linestyle="-.", label="贪心算法边")[0],
        # 动态生成节点标签，避免硬编码数量
        "node_labels": [ax.text(0, 0, "", fontsize=10, fontweight="bold") for _ in range(config["MAX_TOTAL_NODES"])],
        "subtree_labels": [],
        "info_text": ax_info.text(0.05, 0.95, "", transform=ax_info.transAxes, fontsize=12,
                                 verticalalignment="top", bbox=dict(boxstyle="round", facecolor="#FFF9C4", alpha=0.9))
    }
    
    ax.legend(loc="upper right", fontsize=10)
    return fig, ax, ax_info, plot_elements

def get_subtree_colors(num_subtrees):
    if num_subtrees <= 1:
        return ["#388E3C"]
    
    colors = [
        "#388E3C", "#0288D1", "#7B1FA2", "#F57C00", "#E64A19",
        "#00796B", "#303F9F", "#689F38", "#C2185B", "#FFA000",
        "#5D4037", "#40C4FF", "#64DD17", "#FFEA00", "#FF4081"
    ]
    
    return [colors[i % len(colors)] for i in range(num_subtrees)]

def update_plot(frame, plot_elements, all_vis_data, node_positions, greedy_total_cost):
    vis_data = all_vis_data[frame]
    nodes = vis_data["nodes"]
    edges = vis_data["edges"]
    subtree_info = vis_data["subtree_info"]
    info = vis_data["info"]
    subtree_dict = subtree_info["dict"]
    
    # 1. 准备子树颜色
    subtree_roots = list(subtree_dict.keys())
    subtree_colors = get_subtree_colors(len(subtree_roots))
    root_color_map = {root: subtree_colors[i] for i, root in enumerate(subtree_roots)}
    
    # 2. 更新节点（按子树着色）
    # 中心节点
    cx, cy = node_positions[nodes["center"]]
    plot_elements["center_node"].set_offsets([[cx, cy]])
    
    # 清除之前的子树节点和边
    for artist in plot_elements["covered_nodes"]:
        artist.remove()
    plot_elements["covered_nodes"].clear()
    
    for artist in plot_elements["subtree_edges"]:
        artist.remove()
    plot_elements["subtree_edges"].clear()
    
    for artist in plot_elements["subtree_labels"]:
        artist.remove()
    plot_elements["subtree_labels"].clear()
    
    # 按子树绘制节点和边
    for i, (root, nodes_in_subtree) in enumerate(subtree_dict.items()):
        if root == nodes["center"]:
            continue
            
        color = root_color_map[root]
        
        # 子树节点
        subtree_node_pos = [node_positions[n] for n in nodes_in_subtree if n != nodes["center"]]
        if subtree_node_pos:
            scatter = plot_elements["ax"].scatter(
                *zip(*subtree_node_pos), 
                c=color, 
                s=120 if config["MAX_TOTAL_NODES"] <= 41 else 80,  # 多节点时缩小节点大小
                alpha=0.9,
                label=f"子树 {root}" if frame == 0 else ""
            )
            plot_elements["covered_nodes"].append(scatter)
        
        # 子树边
        subtree_edge_x, subtree_edge_y = [], []
        for u, v in edges["subtree_edges"]:
            if u in nodes_in_subtree and v in nodes_in_subtree:
                subtree_edge_x.extend([node_positions[u][0], node_positions[v][0], None])
                subtree_edge_y.extend([node_positions[u][1], node_positions[v][1], None])
        
        if subtree_edge_x:
            line, = plot_elements["ax"].plot(
                subtree_edge_x, 
                subtree_edge_y, 
                c=color, 
                linewidth=2.5, 
                alpha=0.9
            )
            plot_elements["subtree_edges"].append(line)
        
        # 子树标签
        root_x, root_y = node_positions[root]
        label = plot_elements["ax"].text(
            root_x+5, root_y+5, 
            f"子树 {root}\n需求: {subtree_info['demands'][root]:.1f}", 
            fontsize=9, 
            bbox=dict(boxstyle="round", facecolor=color, alpha=0.3)
        )
        plot_elements["subtree_labels"].append(label)
    
    # 未覆盖节点
    uncovered_pos = [node_positions[n] for n in nodes["uncovered"]]
    plot_elements["uncovered_nodes"].set_offsets(np.array(uncovered_pos) if uncovered_pos else np.empty((0, 2)))
    
    # 3. 更新边
    # 所有边
    all_x, all_y = [], []
    for u, v in edges["all"]:
        all_x.extend([node_positions[u][0], node_positions[v][0], None])
        all_y.extend([node_positions[u][1], node_positions[v][1], None])
    plot_elements["all_edges"].set_data(all_x, all_y)
    
    # 有效边
    valid_x, valid_y = [], []
    for u, v in edges["valid"]:
        valid_x.extend([node_positions[u][0], node_positions[v][0], None])
        valid_y.extend([node_positions[u][1], node_positions[v][1], None])
    plot_elements["valid_edges"].set_data(valid_x, valid_y)
    
    # 选中边
    if edges["selected"]:
        u, v = edges["selected"]
        if edges["is_greedy_edge"]:
            plot_elements["selected_edge"].set_color("#FFEB3B")
            plot_elements["selected_edge"].set_linewidth(5)
        else:
            plot_elements["selected_edge"].set_color("#FF8F00")
            plot_elements["selected_edge"].set_linewidth(4)
        plot_elements["selected_edge"].set_data(
            [node_positions[u][0], node_positions[v][0]], 
            [node_positions[u][1], node_positions[v][1]]
        )
    else:
        plot_elements["selected_edge"].set_data([], [])
    
    # 贪心算法的边
    greedy_x, greedy_y = [], []
    for u, v in edges["greedy"]:
        greedy_x.extend([node_positions[u][0], node_positions[v][0], None])
        greedy_y.extend([node_positions[u][1], node_positions[v][1], None])
    plot_elements["greedy_edges"].set_data(greedy_x, greedy_y)
    
    # 4. 更新节点标签
    for i in range(config["MAX_TOTAL_NODES"]):
        if i in node_positions:
            x, y = node_positions[i]
            plot_elements["node_labels"][i].set_position((x+2, y+2))
            plot_elements["node_labels"][i].set_text(str(i))
    
    # 5. 更新信息面板
    cumulative_reward = sum([d["info"]["reward"] for d in all_vis_data[:frame+1]])
    cost_diff = info["total_cost"] - info["greedy_cost"]
    cost_diff_pct = (cost_diff / info["greedy_cost"]) * 100 if info["greedy_cost"] > 0 else 0
    
    info_text = f"""
    1. 求解进度
    步数：{vis_data['step']} / {len(all_vis_data)-1}
    未覆盖节点数：{info['uncovered_count']} / {config['MAX_TOTAL_NODES']-1}
    子树数量：{subtree_info['count']}（Q={config['TARGET_CAPACITY_Q']}约束）
    
    2. 成本对比
    当前总造价：{info['total_cost']:.2f}
    贪心算法造价：{info['greedy_cost']:.2f}
    差异：{cost_diff:.2f} ({cost_diff_pct:+.1f}%)
    
    3. 本步信息
    选中边：{edges['selected']}（成本：{info['selected_cost']:.2f}）
    动作类型：{info['action_type']}
    本步奖励：{info['reward']:.2f}
    累计奖励：{cumulative_reward:.2f}
    
    4. 解状态
    终止状态：{'是' if info['done'] else '否'}
    子树合规性：所有子树需求≤{config['TARGET_CAPACITY_Q']}
    """
    plot_elements["info_text"].set_text(info_text)
    
    # 返回所有Artist对象
    artists = [
        plot_elements["center_node"], 
        plot_elements["uncovered_nodes"],
        plot_elements["all_edges"], 
        plot_elements["valid_edges"], 
        plot_elements["selected_edge"],
        plot_elements["greedy_edges"],
        plot_elements["info_text"]
    ]
    artists.extend(plot_elements["covered_nodes"])
    artists.extend(plot_elements["subtree_edges"])
    artists.extend(plot_elements["node_labels"])
    artists.extend(plot_elements["subtree_labels"])
    
    return artists


# --------------------------
# 6. 节点布局（适配多节点，三层分布避免拥挤）
# --------------------------
def generate_node_positions(num_nodes):
    positions = {}
    positions[0] = (50, 50)  # 中心节点
    
    if num_nodes <= 1:
        return positions
        
    # 三层分布：适配81节点，避免拥挤（tc40→2层，tc80→3层）
    if num_nodes <= 41:
        outer_radius = 45
        inner_radius = 25
        inner_nodes = int((num_nodes - 1) * 0.4)
        outer_nodes = (num_nodes - 1) - inner_nodes
        radii = [inner_radius, outer_radius]
        node_counts = [inner_nodes, outer_nodes]
    else:
        outer_radius = 70
        middle_radius = 45
        inner_radius = 20
        inner_nodes = int((num_nodes - 1) * 0.3)
        middle_nodes = int((num_nodes - 1) * 0.4)
        outer_nodes = (num_nodes - 1) - inner_nodes - middle_nodes
        radii = [inner_radius, middle_radius, outer_radius]
        node_counts = [inner_nodes, middle_nodes, outer_nodes]
    
    current_node_idx = 1
    for radius, count in zip(radii, node_counts):
        if count <= 0:
            continue
        angles = np.linspace(0, 2*np.pi, count, endpoint=False)
        for angle in angles:
            x = 50 + radius * np.cos(angle)
            y = 50 + radius * np.sin(angle)
            positions[current_node_idx] = (x, y)
            current_node_idx += 1
    
    return positions


# --------------------------
# 7. 主函数（适配动态节点数，通用所有算例）
# --------------------------
def main():
    # 1. 初始化环境与模型
    try:
        env, state, policy_net, cmst_graph, greedy_result = init_visualization_env()
    except Exception as e:
        print(f"❌ 环境初始化失败：{str(e)}")
        return
    
    num_nodes = env.num_total_nodes
    node_positions = generate_node_positions(num_nodes)
    greedy_edges = greedy_result["edges"]
    greedy_total_cost = greedy_result["total_cost"]
    
    # 2. 运行求解，记录可视化数据
    all_vis_data = []
    step = 0
    done = False
    print(f"\n📊 开始求解并记录可视化数据（HEA {os.path.basename(config['HEA_PKL_PATH']).split('_')[1]}算例，Q=10）...")
    while not done and step < config["MAX_STEPS"]:
        vis_data, state, done = run_single_step(env, state, policy_net, step, greedy_edges)
        all_vis_data.append(vis_data)
        # 打印关键日志
        print(f" Step {step:2d} | 未覆盖：{vis_data['info']['uncovered_count']} | "
              f"子树：{vis_data['subtree_info']['count']} | "
              f"选中边：{vis_data['edges']['selected']}（成本：{vis_data['info']['selected_cost']:.2f}） | "
              f"总成本：{vis_data['info']['total_cost']:.2f} | "
              f"与贪心差异：{vis_data['info']['total_cost'] - vis_data['info']['greedy_cost']:.2f} | "
              f"奖励：{vis_data['info']['reward']:.2f}")
        step += 1
    
    # 3. 生成动态GIF
    if not all_vis_data:
        print("❌ 未记录到可视化数据（检查环境初始化或模型加载）")
        return
    
    print("\n🎬 生成动态可视化GIF...")
    fig, ax, ax_info, plot_elements = init_plot()
    plot_elements["ax"] = ax  # 存储ax引用供update_plot使用
    
    # 动画参数（多节点时延长帧间隔，便于观察）
    interval = 2000 if config["MAX_TOTAL_NODES"] <= 41 else 1500
    anim = FuncAnimation(
        fig,
        update_plot,
        frames=len(all_vis_data),
        fargs=(plot_elements, all_vis_data, node_positions, greedy_total_cost),
        interval=interval,
        blit=True,
        repeat=False
    )
    
    # 保存GIF（动态命名，区分算例）
    save_filename = f"cmst_solving_process_hea_{os.path.basename(config['HEA_PKL_PATH']).split('_')[1]}_enhanced.gif"
    save_path = os.path.join("C:/GNN/code/s2v_cmst", save_filename)
    try:
        anim.save(save_path, writer="pillow", dpi=120)
        print(f"✅ 动态图保存完成：{save_path}")
        print(f"💡 可视化说明：不同颜色表示不同子树，棕色虚线为贪心算法选择的边，黄色粗线为两者共同选择的边")
    except Exception as e:
        print(f"❌ 保存GIF失败：{str(e)}（请执行`pip install pillow`安装依赖）")
    finally:
        plt.close(fig)

if __name__ == "__main__":
    main()