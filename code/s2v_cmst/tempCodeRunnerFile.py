import torch
import random
import numpy as np
import os
import pickle
from collections import deque
import math
# 新增：导入TensorBoard工具
from torch.utils.tensorboard import SummaryWriter
import time
# 导入模块（确保与现有路径/类定义一致）
from pytorch_modules.cmst_environment import CMSTEnvironment  # 适配HEA算例输入
from pytorch_modules.q_network import QNetwork                # 匹配S2V参数
from baseline_cmst import cmst_greedy                        # 支持HEA算例贪心解
import matplotlib.pyplot as plt
import numpy as np

# --------------------------
# 关键：Matplotlib 显示配置（修复参数错误）
# --------------------------
plt.rcParams.update({
    # 1. 字体配置（优先适配 Windows，其他系统见下方补充）
    'font.sans-serif': [
        'Microsoft YaHei',  # Windows 优先：微软雅黑
        'SimHei',          # 备选：黑体
        'WenQuanYi Zen Hei', # Linux 备选
        'Heiti TC',        # Mac 备选
        'DejaVu Sans'      # 最终 fallback：避免无字体时崩溃
    ],
    # 2. 解决负号（-）显示为方块的问题
    'axes.unicode_minus': False,
    # 3. 特殊符号（如 ε、β、%）渲染支持（可选：启用 LaTeX 渲染，需系统安装 LaTeX）
    'text.usetex': False,  # 若系统无 LaTeX，设为 False；有则设为 True（符号更美观）
    'text.latex.preamble': r'\usepackage{amsmath}',  # 启用 LaTeX 公式支持
    # 4. 字体大小（修复：将 title.fontsize 改为 axes.titlesize）
    'font.size': 10,
    'axes.labelsize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'axes.titlesize': 12  # 正确参数：子图标题字体大小
})

# --------------------------
# 超参数配置（优化后）
# --------------------------
config = {
    # 1. HEA算例专属参数
    "GRAPH_TYPE": "hea_cmst",          
    "N_NON_CENTER": 80,                
    "MAX_TOTAL_NODES": 81,             
    "HEA_PKL_PATH": "C:/GNN/code/s2v_cmst/CMST算例/hea_tc80_cmst.pkl",
    "TARGET_CAPACITY_Q": 10,           
    "DEMAND_TYPE": "UD",               
    
    # 2. S2V核心参数
    "S2V_EMBEDDING_DIM": 64,           
    "S2V_ITERATIONS": 6,               
    "S2V_USE_RELU": True,              
    
    # 3. DQN训练参数（优化探索策略）
    "BATCH_SIZE": 32,                  
    "EPISODES": 1000,                   # 可根据需求调整为3000轮
    "MAX_STEPS_PER_EPISODE": 45,       
    "LEARNING_RATE": 5e-4,             
    "GAMMA": 1.0,                      
    "INIT_EPS": 0.9,                   
    "FINAL_EPS": 0.15,                  # 提高最终探索率，延长探索期
    "EPS_DECAY_RATE": 0.997,            # 减缓衰减速度（原0.995）
    "REPLAY_BUFFER_CAP": 20000,        
    "PRIORITY_ALPHA": 0.6,             
    "PRIORITY_BETA": 0.4,               
    "PRIORITY_BETA_INC": 0.001,         
    "SOFT_UPDATE_TAU": 0.01,            
    "TARGET_UPDATE_INTERVAL": 6,        
    
    # 4. 模型结构参数
    "INPUT_DIM": 5,                    
    "Q_HIDDEN_DIM": 64,                
    "PRETRAINED_MODEL_PATH": "",       
    
    # 5. 模型保存/日志
    "MODEL_DIR": "C:/GNN/code/s2v_cmst/models",
    "FINAL_MODEL_NAME": "hea_cmst_final_qnet.pth",
    "BEST_MODEL_NAME": "hea_cmst_best_qnet.pth",
    "LOG_INTERVAL": 50                 
}

# --------------------------
# 优先经验回放缓冲区
# --------------------------
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = []
        self.pos = 0

    def push(self, experience, error=None):
        """添加经验，若未指定误差则用最大误差初始化"""
        max_prio = max(self.priorities) if self.buffer else 1.0
        if error is None:
            prio = max_prio
        else:
            prio = (abs(error) + 1e-6) ** self.alpha  # 避免零优先级
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
            self.priorities.append(prio)
        else:
            self.buffer[self.pos] = experience
            self.priorities[self.pos] = prio
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size, beta=0.4):
        """采样批次经验并计算重要性权重"""
        priorities = np.array(self.priorities)
        probs = priorities / priorities.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        experiences = [self.buffer[idx] for idx in indices]
        
        # 计算重要性权重
        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-beta)
        weights /= weights.max()  # 归一化
        weights = torch.tensor(weights, dtype=torch.float32)
        
        return experiences, indices, weights

    def update_priorities(self, indices, errors):
        """更新采样经验的优先级"""
        for idx, error in zip(indices, errors):
            self.priorities[idx] = (abs(error) + 1e-6) ** self.alpha

    def __len__(self):
        return len(self.buffer)

# --------------------------
# 工具函数1：HEA算例加载
# --------------------------
def load_hea_cmst_data(pkl_path: str, target_q: int) -> list:
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"HEA算例不存在：{pkl_path}")
    
    with open(pkl_path, 'rb') as f:
        hea_graphs = pickle.load(f)
    
    target_graphs = [g for g in hea_graphs if g["capacity_q"] == target_q]
    if len(target_graphs) == 0:
        raise ValueError(f"无容量Q={target_q}的实例，可选Q：{[g['capacity_q'] for g in hea_graphs]}")
    
    for g in target_graphs:
        assert g["n_total_nodes"] == config["MAX_TOTAL_NODES"], \
            f"算例总节点数错误：预期{config['MAX_TOTAL_NODES']}，实际{g['n_total_nodes']}"
        assert g["cost_matrix"].shape == (config["MAX_TOTAL_NODES"], config["MAX_TOTAL_NODES"]), \
            "成本矩阵非41×41（HEA论文tc40标准）"
        assert np.allclose(g["cost_matrix"], g["cost_matrix"].T, atol=1e-6), \
            "成本矩阵非对称（违反《机器学习.pdf》Section 3.1无向图要求）"
    
    print(f"✅ 加载HEA算例：{len(target_graphs)}个实例（Q={target_q}，41节点，UD需求）")
    return target_graphs

# --------------------------
# 工具函数2：节点状态Padding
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
# 工具函数3：强制补边
# --------------------------
def force_add_center_edge(env: CMSTEnvironment, device: torch.device) -> tuple:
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

# --------------------------
# 工具函数4：精细化奖励计算（强化成本激励）
# --------------------------
def calculate_reward(env, action, steps, current_edge_weight, max_edge_cost, greedy_cost):
    """增强奖励函数：强化成本惩罚/激励 + 子树策略优化 + 目标对齐"""
    # 通过env.step获取基础奖励
    raw_next_state, base_reward, done = env.step(action, steps)
    
    # 1. 强化成本惩罚与低成本激励
    mean_edge_cost = np.mean(env.edge_weights) if env.edge_weights else 50.0
    cost_reward = base_reward  # 基于基础奖励扩展
    
    # 高成本边惩罚（提升惩罚力度）
    if current_edge_weight > max_edge_cost * 0.8:
        cost_reward -= 30.0  # 原惩罚基础上增加
    elif current_edge_weight > max_edge_cost * 0.6:
        cost_reward -= 15.0
    
    # 低成本边激励
    if current_edge_weight < mean_edge_cost * 0.5:
        cost_reward += 20.0  # 极低成本边额外奖励
    elif current_edge_weight < mean_edge_cost * 0.7:
        cost_reward += 10.0  # 低成本边奖励
    
    # 2. 优化子树策略（抑制新创建，鼓励扩展）
    u, v = env.edges[action]
    affected_root = env.get_subtree_root(u) if env.included_nodes[u] else env.get_subtree_root(v)
    subtree_demand = env.subtree_demand[affected_root]
    capacity_ratio = subtree_demand / config["TARGET_CAPACITY_Q"]
    current_r_subtree_count = len([n for n in range(env.num_total_nodes) if env.parent[n] == n and n != env.center_node])
    
    # 加重新子树惩罚
    if env.is_new_subtree:  # 假设env有此属性标识是否创建了新子树
        cost_reward -= 10.0 + 3.0 * current_r_subtree_count  # 提升惩罚系数
    
    # 提升扩展子树奖励（高利用率优先）
    if not env.is_new_subtree:
        utilization = subtree_demand / config["TARGET_CAPACITY_Q"]
        if 0.5 <= utilization < 1.0:  # 合理利用率区间
            cost_reward += 8.0 + 8.0 * utilization  # 提高奖励上限
    
    # 子树容量违规惩罚强化
    if capacity_ratio >= 1.0:
        cost_reward -= 30.0  # 超容量严重惩罚（提升）
    elif 0.8 <= capacity_ratio < 1.0:
        cost_reward -= 8.0  # 接近容量警告（提升）
    
    # 3. 覆盖进度奖励（加速覆盖）
    coverage_progress = (config["N_NON_CENTER"] - len(env.uncovered_non_center)) / config["N_NON_CENTER"]
    progress_reward = 10.0 * coverage_progress if coverage_progress > 0 else 0.0
    
    # 4. 最终目标对齐（强化成本关联）
    final_reward = 0.0
    if done:
        total_cost = env.get_total_cost()
        # 强化总成本与奖励的直接关联
        final_reward = 100.0 / (total_cost / 100 + 1e-6)  # 提升成本权重
        
        # 增加"接近贪心成本"的额外奖励
        if total_cost < greedy_cost * 1.2:  # 低于贪心成本120%
            final_reward += 50.0
        if total_cost < greedy_cost:  # 优于贪心解
            final_reward += 100.0
    
    # 总奖励计算
    total_reward = cost_reward + progress_reward + final_reward
    return raw_next_state, total_reward, done

# --------------------------
# 主训练函数（优化后：集成TensorBoard + 成本跟踪）
# --------------------------
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n===== 启动S2V-DQN-CMST训练（设备：{device}）=====")
    
    # 新增：初始化TensorBoard日志器（带时间戳，避免日志覆盖）
    log_dir = f"runs/cmst_s2v_dqn_{time.strftime('%Y%m%d_%H%M%S')}"
    writer = SummaryWriter(log_dir=log_dir)
    print(f"✅ TensorBoard日志已开启，存储路径：{log_dir}")
    
    # 初始化网络
    policy_net = QNetwork(
        input_dim=config["INPUT_DIM"],
        s2v_hidden=config["S2V_EMBEDDING_DIM"],
        q_hidden=config["Q_HIDDEN_DIM"],
        s2v_num_iter=config["S2V_ITERATIONS"]
    ).to(device)
    
    target_net = QNetwork(
        input_dim=config["INPUT_DIM"],
        s2v_hidden=config["S2V_EMBEDDING_DIM"],
        q_hidden=config["Q_HIDDEN_DIM"],
        s2v_num_iter=config["S2V_ITERATIONS"]
    ).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()
    
    optimizer = torch.optim.Adam(policy_net.parameters(), lr=config["LEARNING_RATE"])
    criterion = torch.nn.MSELoss(reduction='none')  # 为优先回放保留逐样本损失
    
    # 使用优先经验回放
    replay_buffer = PrioritizedReplayBuffer(
        capacity=config["REPLAY_BUFFER_CAP"],
        alpha=config["PRIORITY_ALPHA"]
    )
    
    # 加载数据
    hea_graphs = load_hea_cmst_data(config["HEA_PKL_PATH"], config["TARGET_CAPACITY_Q"])
    graph_greedy_map = {id(g): cmst_greedy(g) for g in hea_graphs}
    
    # 训练指标（新增成本跟踪）
    best_avg_reward = -float('inf')
    total_steps = 0
    feasible_count = 0
    total_episodes = config["EPISODES"]
    episode_eps = config["INIT_EPS"]
    current_beta = config["PRIORITY_BETA"]
    
    # 原有指标
    episode_costs = []  # 模型成本
    episode_greedy_costs = []  # 贪心成本
    # 新增指标
    cost_gaps = []  # 模型成本 - 贪心成本（正值表示模型更差）
    cost_gap_ratios = []  # 差距百分比（(模型成本-贪心成本)/贪心成本）
    episode_rewards = []  # 每轮总奖励
    optimal_costs = []  # 最优解成本（若数据中提供）
    
    # 新增跟踪指标
    subtree_violations = []
    avg_subtree_demand = []
    
    for episode in range(total_episodes):
        cmst_graph = random.choice(hea_graphs)
        # 关键修复：获取当前图的贪心成本并传入环境初始化
        greedy_cost = graph_greedy_map[id(cmst_graph)]
        env = CMSTEnvironment(cmst_graph, greedy_cost)
        raw_state = env.reset()
        state = pad_state(raw_state, config["MAX_TOTAL_NODES"]).to(device)
        edge_idx = torch.tensor(env.edges, dtype=torch.long).t().contiguous().to(device)
        edge_weights = torch.tensor(env.edge_weights, dtype=torch.float32).to(device)
        
        episode_reward = 0.0
        done = False
        steps = 0
        episode_eps = max(config["FINAL_EPS"], episode_eps * config["EPS_DECAY_RATE"])
        current_beta = min(1.0, current_beta + config["PRIORITY_BETA_INC"])
        
        # 模仿学习：训练初期（前20%轮次）提高模仿贪心策略的概率
        imitate_greedy = (episode < total_episodes * 0.2) and (random.random() < 0.5)
        
        while not done and steps < config["MAX_STEPS_PER_EPISODE"]:
            total_steps += 1
            steps += 1
            real_node_count = env.num_total_nodes
            
            # 极端场景补边
            uncovered_count = len(env.uncovered_non_center)
            if uncovered_count == 1:
                edge_idx, valid_edges, edge_weights = force_add_center_edge(env, device)
            else:
                valid_edges = env._get_valid_edges()
                edge_weights = torch.tensor(env.edge_weights, dtype=torch.float32).to(device)
            
            if not valid_edges:
                if uncovered_count == 1:
                    done = True
                    print(f"⚠️  补边后仍无有效边，终止轮次（未覆盖节点：{uncovered_count}）")
                else:
                    done = True
                    print(f"❌ 死胡同：未覆盖节点{uncovered_count}，无有效边")
                break
            
            # 动作选择（含模仿学习）
            if imitate_greedy:
                # 模仿贪心策略：优先选择低成本边
                valid_weights = [env.edge_weights[idx] for idx in valid_edges]
                action = valid_edges[np.argmin(valid_weights)]
            elif random.random() < episode_eps:
                # 混合探索策略：70%成本加权 + 30%纯随机
                if random.random() < 0.7:
                    valid_weights = [env.edge_weights[idx] for idx in valid_edges]
                    weights = 1.0 / (np.array(valid_weights) + 1e-6)
                    weights = weights / weights.sum()
                    action = np.random.choice(valid_edges, p=weights)
                else:
                    action = random.choice(valid_edges)
            else:
                with torch.no_grad():
                    q_all = policy_net(state, edge_idx, edge_weights, real_node_count=real_node_count)
                    valid_q = {idx: q_all[idx].item() for idx in valid_edges if idx < len(q_all)}
                    action = max(valid_q.keys(), key=lambda k: valid_q[k]) if valid_q else random.choice(valid_edges)
            
            # 精细化奖励计算（传入贪心成本用于最终奖励）
            current_edge_weight = env.edge_weights[action]
            max_edge_cost = np.max(np.array(env.edge_weights)) if env.edge_weights else 50.0
            raw_next_state, reward, done = calculate_reward(
                env, action, steps, current_edge_weight, max_edge_cost, greedy_cost
            )
            episode_reward += reward
            
            # 记录子树指标与成本 + TensorBoard单轮指标
            if done:
                # 记录当前轮次成本
                current_cost = env.get_total_cost() if done else float('inf')
                episode_costs.append(current_cost)
                episode_greedy_costs.append(greedy_cost)
                episode_rewards.append(episode_reward)  # 记录每轮总奖励
                
                # 计算成本差距
                if greedy_cost > 0:
                    gap = current_cost - greedy_cost
                    gap_ratio = gap / greedy_cost
                    cost_gaps.append(gap)
                    cost_gap_ratios.append(gap_ratio)
                else:
                    cost_gaps.append(float('inf'))
                    cost_gap_ratios.append(float('inf'))
                
                # 记录最优解（若环境中包含最优解）
                if hasattr(env, 'optimal_cost'):
                    optimal_costs.append(env.optimal_cost)
                else:
                    optimal_costs.append(float('inf'))
                
                # 统计子树违规
                all_covered = len(env.uncovered_non_center) == 0
                subtree_roots = [node for node in range(env.num_total_nodes) 
                                 if env.included_nodes[node] and env.parent[node] == node]
                subtree_feasible = all(env.subtree_demand[root] <= config["TARGET_CAPACITY_Q"] for root in subtree_roots)
                if all_covered and subtree_feasible:
                    feasible_count += 1
                violations = sum(1 for root in subtree_roots if env.subtree_demand[root] > config["TARGET_CAPACITY_Q"])
                subtree_violations.append(violations)
                avg_subtree_demand.append(np.mean([env.subtree_demand[root] for root in subtree_roots]) if subtree_roots else 0)
                
                # 新增：TensorBoard单轮指标记录（global_step=episode+1，与轮次对应）
                writer.add_scalar('SingleEpisode/TotalReward', episode_reward, global_step=episode+1)
                writer.add_scalar('SingleEpisode/ModelCost', current_cost, global_step=episode+1)
                writer.add_scalar('SingleEpisode/GreedyCost', greedy_cost, global_step=episode+1)
                writer.add_scalar('SingleEpisode/CostGap', cost_gaps[-1], global_step=episode+1)
                writer.add_scalar('SingleEpisode/CostGapRatio', cost_gap_ratios[-1], global_step=episode+1)
                writer.add_scalar('SingleEpisode/SubtreeViolations', violations, global_step=episode+1)
            
            # 状态更新与经验存储
            next_state = pad_state(raw_next_state, config["MAX_TOTAL_NODES"]).to(device)
            next_edge_weights = torch.tensor(env.edge_weights, dtype=torch.float32).to(device)
            
            # 计算TD误差用于优先回放
            with torch.no_grad():
                q_pred = policy_net(state, edge_idx, edge_weights, real_node_count=real_node_count)[action]
                if done:
                    q_target = torch.tensor(reward, device=device)
                else:
                    next_q_max = target_net(next_state, edge_idx, next_edge_weights, real_node_count=real_node_count).max()
                    q_target = torch.tensor(reward, device=device) + config["GAMMA"] * next_q_max
                td_error = (q_pred - q_target).item()
            
            replay_buffer.push((
                state.clone(),
                torch.tensor([action], dtype=torch.long).to(device),
                torch.tensor([reward], dtype=torch.float32).to(device),
                next_state.clone(),
                torch.tensor([done], dtype=torch.bool).to(device),
                edge_idx.clone(),
                edge_weights.clone(),
                env.selected_edges.copy(),
                real_node_count
            ), error=td_error)
            
            state = next_state
            edge_weights = next_edge_weights
        
        # 经验回放更新（优先回放版）+ TensorBoard训练指标
        loss = None  # 初始化loss，避免日志打印时未定义
        if len(replay_buffer) >= config["BATCH_SIZE"]:
            batch, indices, weights = replay_buffer.sample(config["BATCH_SIZE"], beta=current_beta)
            weights = weights.to(device)
            
            state_batch = torch.stack([exp[0] for exp in batch]).to(device)
            action_batch = torch.cat([exp[1] for exp in batch]).to(device)
            reward_batch = torch.cat([exp[2] for exp in batch]).to(device)
            next_state_batch = torch.stack([exp[3] for exp in batch]).to(device)
            done_batch = torch.cat([exp[4] for exp in batch]).to(device)
            edge_idx_batch = [exp[5].to(device) for exp in batch]
            edge_weights_batch = [exp[6].to(device) for exp in batch]
            real_node_counts = [exp[8] for exp in batch]
        
            # 计算预测Q值
            q_pred_list = []
            for i in range(config["BATCH_SIZE"]):
                q_all = policy_net(
                    state_batch[i], 
                    edge_idx_batch[i], 
                    edge_weights_batch[i],
                    real_node_count=real_node_counts[i]
                )
                action_i = action_batch[i]
                if action_i < len(q_all):
                    q_pred = q_all[action_i]
                else:
                    q_pred = q_all.mean() if len(q_all) > 0 else torch.tensor(0.0, device=device)
                q_pred_list.append(q_pred.unsqueeze(0))
            q_pred = torch.cat(q_pred_list).to(device)
        
            # 计算目标Q值
            q_target_list = []
            with torch.no_grad():
                for i in range(config["BATCH_SIZE"]):
                    if done_batch[i]:
                        q_target = reward_batch[i]
                    else:
                        next_q_all = target_net(
                            next_state_batch[i], 
                            edge_idx_batch[i], 
                            edge_weights_batch[i],
                            real_node_count=real_node_counts[i]
                        )
                        next_q_max = next_q_all.max() if len(next_q_all) > 0 else torch.tensor(0.0, device=device)
                        next_q_max = torch.clamp(next_q_max, -50.0, 200.0)
                        q_target = reward_batch[i] + config["GAMMA"] * next_q_max
                    q_target_list.append(q_target.unsqueeze(0))
            q_target = torch.cat(q_target_list).to(device)
        
            # 带权重的损失计算
            elementwise_loss = criterion(q_pred, q_target)
            loss = (elementwise_loss * weights).mean()
            
            # 更新优先级
            td_errors = elementwise_loss.detach().cpu().numpy()
            replay_buffer.update_priorities(indices, td_errors)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=0.5)
            optimizer.step()
            
            # 软更新目标网络
            for target_param, policy_param in zip(target_net.parameters(), policy_net.parameters()):
                target_param.data.copy_(
                    target_param.data * (1.0 - config["SOFT_UPDATE_TAU"]) + 
                    policy_param.data * config["SOFT_UPDATE_TAU"]
                )
            
            # 新增：TensorBoard训练过程指标（global_step=total_steps，与训练步数对应）
            writer.add_scalar('Training/Loss', loss.item(), global_step=total_steps)
            writer.add_scalar('Training/Epsilon', episode_eps, global_step=total_steps)
            writer.add_scalar('Training/Beta', current_beta, global_step=total_steps)
        
        # 定期硬更新目标网络
        if (episode + 1) % config["TARGET_UPDATE_INTERVAL"] == 0:
            target_net.load_state_dict(policy_net.state_dict())
            print(f"🔄 第{episode+1}轮：硬更新目标网络参数")
        
        # 日志打印（包含当前轮成本）+ TensorBoard定期平均指标
        if (episode + 1) % config["LOG_INTERVAL"] == 0 or (episode + 1) == total_episodes:
            avg_reward = episode_reward / steps if steps > 0 else 0.0
            feasible_rate = feasible_count / (episode + 1) * 100
            current_cost = env.get_total_cost() if done else float('inf')
            relative_advantage = (greedy_cost - current_cost) / greedy_cost if greedy_cost > 0 else 0.0
            
            # 新增指标计算
            avg_violations = np.mean(subtree_violations) if subtree_violations else 0
            avg_demand = np.mean(avg_subtree_demand) if avg_subtree_demand else 0
            avg_historical_cost = np.mean(episode_costs) if episode_costs else float('inf')
            avg_historical_reward = np.mean(episode_rewards) if episode_rewards else 0.0
            
            # 新增：TensorBoard定期平均指标（global_step=episode+1）
            writer.add_scalar('Average/TotalReward', avg_historical_reward, global_step=episode+1)
            writer.add_scalar('Average/ModelCost', avg_historical_cost, global_step=episode+1)
            writer.add_scalar('Average/FeasibleRate', feasible_rate, global_step=episode+1)
            writer.add_scalar('Average/SubtreeViolations', avg_violations, global_step=episode+1)
            
            # 原有日志打印
            print(f"\n📊  Episode {episode+1:4d}/{total_episodes} | "
                  f"ε: {episode_eps:.3f} | β: {current_beta:.3f} | "
                  f"步数: {steps:2d} | 总奖励: {episode_reward:.2f} | "
                  f"平均奖励: {avg_reward:.2f} | 可行解率: {feasible_rate:.1f}% | "
                  f"经验池: {len(replay_buffer)}/{config['REPLAY_BUFFER_CAP']} | "
                  f"当前成本: {current_cost:.2f} | 贪心成本: {greedy_cost:.2f} | "
                  f"成本差距: {cost_gaps[-1]:.2f}（{cost_gap_ratios[-1]:.2%}） | "
                  f"本轮奖励: {episode_reward:.2f} | "
                  f"历史平均奖励: {avg_historical_reward:.2f} | "
                  f"最优解成本: {optimal_costs[-1]:.2f} | "
                  f"历史平均成本: {avg_historical_cost:.2f} | "
                  f"贪心优势: {relative_advantage:.2%} | "
                  f"子树违规: {avg_violations:.1f} | 平均子树需求: {avg_demand:.2f} | "
                  f"损失: {loss.item():.4f}" if loss is not None else "损失: --")
            
            # 保存最优模型
            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                os.makedirs(config["MODEL_DIR"], exist_ok=True)
                best_model_path = os.path.join(config["MODEL_DIR"], config["BEST_MODEL_NAME"])
                torch.save(policy_net.state_dict(), best_model_path)
                print(f"🏆 保存最优模型（平均奖励：{best_avg_reward:.2f}）→ {best_model_path}")
    
    # 训练总结（基于全量历史成本）
    os.makedirs(config["MODEL_DIR"], exist_ok=True)
    final_model_path = os.path.join(config["MODEL_DIR"], config["FINAL_MODEL_NAME"])
    torch.save(policy_net.state_dict(), final_model_path)
    
    # 关闭TensorBoard日志器
    writer.close()
    print(f"\n✅ TensorBoard日志已保存至：{log_dir}（可通过`tensorboard --logdir={log_dir}`查看）")
    
    # 计算总结指标
    final_feasible_rate = feasible_count / total_episodes * 100
    avg_final_cost = np.mean(episode_costs) if episode_costs else float('inf')
    avg_greedy_cost = np.mean(episode_greedy_costs) if episode_greedy_costs else float('inf')
    final_advantage = (avg_greedy_cost - avg_final_cost) / avg_greedy_cost if avg_greedy_cost > 0 else 0.0
    final_avg_violations = np.mean(subtree_violations) if subtree_violations else 0
    
    # 增强训练总结
    print("\n" + "="*80)
    print("                    成本对比总结                   ")
    print("="*80)
    print(f"平均模型成本: {np.mean(episode_costs):.2f}")
    print(f"平均贪心成本: {np.mean(episode_greedy_costs):.2f}")
    print(f"平均成本差距: {np.mean(cost_gaps):.2f}（{np.mean(cost_gap_ratios):.2%}）")
    print(f"最大差距: {np.max(cost_gaps):.2f} | 最小差距: {np.min(cost_gaps):.2f}")
    print(f"平均每轮奖励: {np.mean(episode_rewards):.2f}")
    print(f"平均最优解成本: {np.mean(optimal_costs):.2f}（模型与最优差距: {np.mean(episode_costs) - np.mean(optimal_costs):.2f}）")
    print("="*80)
    print("                    S2V-DQN-CMST训练完成总结                   ")
    print("="*80)
    print(f"📌 训练配置：HEA算例（tc40，Q={config['TARGET_CAPACITY_Q']}） | {total_episodes}轮 | {device}")
    print(f"📌 核心指标：可行解率={final_feasible_rate:.1f}% | 最佳平均奖励={best_avg_reward:.2f}")
    print(f"📌 解质量：平均最终成本={avg_final_cost:.2f} | 平均贪心成本={avg_greedy_cost:.2f} | 相对优势={final_advantage:.2%}")
    print(f"📌 子树性能：平均违规次数={final_avg_violations:.1f}")
    print(f"📌 模型路径：")
    print(f"    - 最优模型：{best_model_path if 'best_model_path' in locals() else '未保存'}")
    print(f"    - 最终模型：{final_model_path}")
    print("="*80)

if __name__ == "__main__":
    main()