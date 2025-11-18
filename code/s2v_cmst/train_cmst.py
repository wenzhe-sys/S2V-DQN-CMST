import torch
import random
import numpy as np
import os
import pickle
from collections import deque
import math
from torch.utils.tensorboard import SummaryWriter
import time
from pytorch_modules.cmst_environment import CMSTEnvironment
from pytorch_modules.q_network import QNetwork
from baseline_cmst import cmst_greedy
import matplotlib.pyplot as plt

# --------------------------
# 基础配置（修复字体+兼容多算例）
# --------------------------
plt.rcParams.update({
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'text.usetex': False,
    'font.size': 10,
    'axes.labelsize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'axes.titlesize': 12
})

# --------------------------
# 超参数配置（灵活适配多算例）
# --------------------------
config = {
    # 1. 算例配置（支持动态适配，无需硬编码节点数）
    "GRAPH_TYPE": "hea_cmst",          
    "HEA_PKL_PATH": "C:/GNN/code/s2v_cmst/CMST算例/hea_tc40_cmst.pkl",  # 可切换为hea_tc80_cmst.pkl
    "TARGET_CAPACITY_Q": 10,           
    "DEMAND_TYPE": "UD",               
    # 动态参数（加载算例后自动更新，无需手动修改）
    "N_NON_CENTER": None,              # 非中心节点数（从算例获取）
    "MAX_TOTAL_NODES": None,           # 总节点数（从算例获取）
    
    # 2. S2V核心参数（不变）
    "S2V_EMBEDDING_DIM": 64,           
    "S2V_ITERATIONS": 6,               
    "S2V_USE_RELU": True,              
    "INPUT_DIM": 5,                    
    "Q_HIDDEN_DIM": 64,                
    
    # 3. DQN训练参数（优化终止逻辑+适配多算例）
    "BATCH_SIZE": 32,                  
    "EPISODES": 1000,                   # 可根据算例复杂度调整
    "MAX_STEPS_PER_EPISODE": 100,       # 动态适配（非中心节点数×1.5，避免步数不足）
    "LEARNING_RATE": 5e-4,             
    "GAMMA": 1.0,                      
    "INIT_EPS": 0.9,                   
    "FINAL_EPS": 0.15,                 
    "EPS_DECAY_RATE": 0.997,            
    "REPLAY_BUFFER_CAP": 20000,        
    "PRIORITY_ALPHA": 0.6,             
    "PRIORITY_BETA": 0.4,               
    "PRIORITY_BETA_INC": 0.001,         
    "SOFT_UPDATE_TAU": 0.01,            
    "TARGET_UPDATE_INTERVAL": 6,        
    
    # 4. 模型保存/日志（不变）
    "MODEL_DIR": "C:/GNN/code/s2v_cmst/models",
    "FINAL_MODEL_NAME": "hea_cmst_final_qnet.pth",
    "BEST_MODEL_NAME": "hea_cmst_best_qnet.pth",
    "LOG_INTERVAL": 50                 
}

# --------------------------
# 优先经验回放缓冲区（不变）
# --------------------------
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = []
        self.pos = 0

    def push(self, experience, error=None):
        max_prio = max(self.priorities) if self.buffer else 1.0
        if error is None:
            prio = max_prio
        else:
            prio = (abs(error) + 1e-6) ** self.alpha
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
            self.priorities.append(prio)
        else:
            self.buffer[self.pos] = experience
            self.priorities[self.pos] = prio
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size, beta=0.4):
        priorities = np.array(self.priorities)
        probs = priorities / priorities.sum()
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        experiences = [self.buffer[idx] for idx in indices]
        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-beta)
        weights /= weights.max()
        return experiences, indices, torch.tensor(weights, dtype=torch.float32)

    def update_priorities(self, indices, errors):
        for idx, error in zip(indices, errors):
            self.priorities[idx] = (abs(error) + 1e-6) ** self.alpha

    def __len__(self):
        return len(self.buffer)

# --------------------------
# 工具函数1：加载算例（动态适配节点数）
# --------------------------
def load_hea_cmst_data(pkl_path: str, target_q: int) -> list:
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"HEA算例不存在：{pkl_path}")
    
    with open(pkl_path, 'rb') as f:
        hea_graphs = pickle.load(f)
    
    # 筛选目标Q的算例
    target_graphs = [g for g in hea_graphs if g["capacity_q"] == target_q]
    if len(target_graphs) == 0:
        raise ValueError(f"无容量Q={target_q}的实例，可选Q：{[g['capacity_q'] for g in hea_graphs]}")
    
    # 动态获取节点数，更新config（适配tc40/tc80）
    sample_graph = target_graphs[0]
    config["MAX_TOTAL_NODES"] = sample_graph["n_total_nodes"]
    config["N_NON_CENTER"] = sample_graph["n_total_nodes"] - 1  # 非中心节点数=总节点数-1（中心节点固定为0）
    config["MAX_STEPS_PER_EPISODE"] = int(config["N_NON_CENTER"] * 1.5)  # 动态设置最大步数（避免覆盖不完）
    
    # 校验算例合法性
    for g in target_graphs:
        assert g["n_total_nodes"] == config["MAX_TOTAL_NODES"], \
            f"算例节点数不一致：预期{config['MAX_TOTAL_NODES']}，实际{g['n_total_nodes']}"
        assert g["cost_matrix"].shape == (config["MAX_TOTAL_NODES"], config["MAX_TOTAL_NODES"]), \
            f"成本矩阵形状错误：预期{config['MAX_TOTAL_NODES']}×{config['MAX_TOTAL_NODES']}"
        assert np.allclose(g["cost_matrix"], g["cost_matrix"].T, atol=1e-6), \
            "成本矩阵非对称（违反无向图要求）"
    
    print(f"✅ 加载HEA算例：{len(target_graphs)}个实例（Q={target_q}）")
    print(f"✅ 算例配置：总节点数={config['MAX_TOTAL_NODES']} | 非中心节点数={config['N_NON_CENTER']} | 最大步数={config['MAX_STEPS_PER_EPISODE']}")
    return target_graphs

# --------------------------
# 工具函数2：节点状态Padding（动态适配节点数）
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
# 工具函数3：强制补边（适配动态非中心节点数）
# --------------------------
def force_add_center_edge(env: CMSTEnvironment, device: torch.device) -> tuple:
    uncovered_nodes = list(env.uncovered_non_center)
    if len(uncovered_nodes) != 1:
        edge_idx = torch.tensor(env.edges, dtype=torch.long).t().contiguous().to(device)
        edge_weights = torch.tensor(env.edge_weights, dtype=torch.float32).to(device)
        return edge_idx, env._get_valid_edges(), edge_weights
    
    # 强制连接最后一个未覆盖节点到中心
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
    
    # 重新计算有效边（确保覆盖）
    env.uncovered_non_center.discard(last_node)
    valid_edges = env._get_valid_edges()
    env.uncovered_non_center.add(last_node)
    
    edge_idx = torch.tensor(env.edges, dtype=torch.long).t().contiguous().to(device)
    edge_weights = torch.tensor(env.edge_weights, dtype=torch.float32).to(device)
    return edge_idx, valid_edges, edge_weights

# --------------------------
# 工具函数4：奖励函数（修复覆盖统计+适配多算例）
# --------------------------
def calculate_reward(env, action, steps, current_edge_weight, max_edge_cost, greedy_cost):
    """增强奖励函数：修复覆盖统计异常 + 适配动态非中心节点数"""
    # 执行动作，获取基础状态
    raw_next_state, base_reward, done = env.step(action, steps)
    
    # 1. 成本惩罚与激励（不变）
    mean_edge_cost = np.mean(env.edge_weights) if env.edge_weights else 50.0
    cost_reward = base_reward
    # 高成本惩罚
    if current_edge_weight > max_edge_cost * 0.8:
        cost_reward -= 30.0
    elif current_edge_weight > max_edge_cost * 0.6:
        cost_reward -= 15.0
    # 低成本激励
    if current_edge_weight < mean_edge_cost * 0.5:
        cost_reward += 20.0
    elif current_edge_weight < mean_edge_cost * 0.7:
        cost_reward += 10.0
    
    # 2. 子树策略优化（不变）
    u, v = env.edges[action]
    affected_root = env.get_subtree_root(u) if env.included_nodes[u] else env.get_subtree_root(v)
    subtree_demand = env.subtree_demand[affected_root]
    capacity_ratio = subtree_demand / config["TARGET_CAPACITY_Q"]
    current_r_subtree_count = len([n for n in range(env.num_total_nodes) if env.parent[n] == n and n != env.center_node])
    
    if env.is_new_subtree:
        cost_reward -= 10.0 + 3.0 * current_r_subtree_count
    else:
        utilization = subtree_demand / config["TARGET_CAPACITY_Q"]
        if 0.5 <= utilization < 1.0:
            cost_reward += 8.0 + 8.0 * utilization
    
    if capacity_ratio >= 1.0:
        cost_reward -= 30.0
    elif 0.8 <= capacity_ratio < 1.0:
        cost_reward -= 8.0
    
    # 3. 覆盖进度奖励（修复统计异常：基于当前算例的非中心节点数）
    total_non_center = config["N_NON_CENTER"]
    covered_non_center = total_non_center - len(env.uncovered_non_center)
    coverage_progress = covered_non_center / total_non_center if total_non_center > 0 else 0.0
    progress_reward = 10.0 * coverage_progress if coverage_progress > 0 else 0.0
    
    # 4. 最终目标对齐（修复done判定：必须覆盖完所有非中心节点）
    final_reward = 0.0
    if done:
        total_cost = env.get_total_cost()
        final_reward = 100.0 / (total_cost / 100 + 1e-6)
        
        # 覆盖完所有节点的额外奖励
        if len(env.uncovered_non_center) == 0:
            final_reward += 50.0
        else:
            final_reward -= 100.0  # 未覆盖完惩罚
        
        if total_cost < greedy_cost * 1.2:
            final_reward += 50.0
        if total_cost < greedy_cost:
            final_reward += 100.0
    
    total_reward = cost_reward + progress_reward + final_reward
    return raw_next_state, total_reward, done

# --------------------------
# 主训练函数（核心优化：适配多算例+修复提前终止）
# --------------------------
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n===== 启动S2V-DQN-CMST训练（设备：{device}）=====")
    
    # 初始化TensorBoard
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
    criterion = torch.nn.MSELoss(reduction='none')
    replay_buffer = PrioritizedReplayBuffer(
        capacity=config["REPLAY_BUFFER_CAP"],
        alpha=config["PRIORITY_ALPHA"]
    )
    
    # 加载算例（动态适配节点数）
    hea_graphs = load_hea_cmst_data(config["HEA_PKL_PATH"], config["TARGET_CAPACITY_Q"])
    graph_greedy_map = {id(g): cmst_greedy(g) for g in hea_graphs}
    total_non_center = config["N_NON_CENTER"]  # 动态获取当前算例的非中心节点数
    
    # 训练指标（适配动态节点数）
    best_avg_reward = -float('inf')
    total_steps = 0
    feasible_count = 0
    total_episodes = config["EPISODES"]
    episode_eps = config["INIT_EPS"]
    current_beta = config["PRIORITY_BETA"]
    
    # 指标跟踪
    episode_costs = []
    episode_greedy_costs = []
    cost_gaps = []
    cost_gap_ratios = []
    episode_rewards = []
    optimal_costs = []
    subtree_violations = []
    avg_subtree_demand = []
    
    for episode in range(total_episodes):
        # 随机选择算例
        cmst_graph = random.choice(hea_graphs)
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
        
        # 模仿学习（不变）
        imitate_greedy = (episode < total_episodes * 0.2) and (random.random() < 0.5)
        
        while not done and steps < config["MAX_STEPS_PER_EPISODE"]:
            total_steps += 1
            steps += 1
            real_node_count = env.num_total_nodes
            uncovered_count = len(env.uncovered_non_center)
            
            # 强制补边（确保最后一个节点被覆盖）
            if uncovered_count == 1:
                edge_idx, valid_edges, edge_weights = force_add_center_edge(env, device)
            else:
                valid_edges = env._get_valid_edges()
                edge_weights = torch.tensor(env.edge_weights, dtype=torch.float32).to(device)
            
            # 无有效边处理（避免提前终止）
            if not valid_edges:
                if uncovered_count == 0:
                    done = True
                    print(f"✅ 轮次{episode+1}：所有节点覆盖完成，正常终止")
                else:
                    done = True
                    print(f"⚠️  轮次{episode+1}：无有效边，未覆盖节点{uncovered_count}（强制终止）")
                break
            
            # 动作选择（不变）
            if imitate_greedy:
                valid_weights = [env.edge_weights[idx] for idx in valid_edges]
                action = valid_edges[np.argmin(valid_weights)]
            elif random.random() < episode_eps:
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
            
            # 计算奖励（适配动态节点数）
            current_edge_weight = env.edge_weights[action]
            max_edge_cost = np.max(np.array(env.edge_weights)) if env.edge_weights else 50.0
            raw_next_state, reward, done = calculate_reward(
                env, action, steps, current_edge_weight, max_edge_cost, greedy_cost
            )
            episode_reward += reward
            
            # 自定义终止判定：覆盖完所有节点或达到最大步数
            if len(env.uncovered_non_center) == 0:
                done = True
                print(f"✅ 轮次{episode+1}：第{steps}步覆盖完所有{total_non_center}个非中心节点")
            elif steps >= config["MAX_STEPS_PER_EPISODE"]:
                done = True
                print(f"⚠️  轮次{episode+1}：达到最大步数{config['MAX_STEPS_PER_EPISODE']}，未覆盖节点{uncovered_count}")
            
            # 记录指标（修复覆盖数统计）
            if done:
                current_cost = env.get_total_cost() if done else float('inf')
                episode_costs.append(current_cost)
                episode_greedy_costs.append(greedy_cost)
                episode_rewards.append(episode_reward)
                
                # 计算成本差距
                if greedy_cost > 0:
                    gap = current_cost - greedy_cost
                    gap_ratio = gap / greedy_cost
                    cost_gaps.append(gap)
                    cost_gap_ratios.append(gap_ratio)
                else:
                    cost_gaps.append(float('inf'))
                    cost_gap_ratios.append(float('inf'))
                
                # 记录最优解
                if hasattr(env, 'optimal_cost'):
                    optimal_costs.append(env.optimal_cost)
                else:
                    optimal_costs.append(float('inf'))
                
                # 统计子树合规性
                all_covered = len(env.uncovered_non_center) == 0
                subtree_roots = [node for node in range(env.num_total_nodes) 
                                 if env.included_nodes[node] and env.parent[node] == node]
                subtree_feasible = all(env.subtree_demand[root] <= config["TARGET_CAPACITY_Q"] for root in subtree_roots)
                if all_covered and subtree_feasible:
                    feasible_count += 1
                violations = sum(1 for root in subtree_roots if env.subtree_demand[root] > config["TARGET_CAPACITY_Q"])
                subtree_violations.append(violations)
                avg_subtree_demand.append(np.mean([env.subtree_demand[root] for root in subtree_roots]) if subtree_roots else 0)
                
                # TensorBoard记录（适配动态节点数）
                writer.add_scalar('SingleEpisode/TotalReward', episode_reward, global_step=episode+1)
                writer.add_scalar('SingleEpisode/ModelCost', current_cost, global_step=episode+1)
                writer.add_scalar('SingleEpisode/GreedyCost', greedy_cost, global_step=episode+1)
                writer.add_scalar('SingleEpisode/CostGap', cost_gaps[-1], global_step=episode+1)
                writer.add_scalar('SingleEpisode/CostGapRatio', cost_gap_ratios[-1], global_step=episode+1)
                writer.add_scalar('SingleEpisode/UncoveredNodes', len(env.uncovered_non_center), global_step=episode+1)
                writer.add_scalar('SingleEpisode/SubtreeViolations', violations, global_step=episode+1)
            
            # 状态更新与经验存储（修复警告：用detach().clone()替代torch.tensor）
            next_state = pad_state(raw_next_state, config["MAX_TOTAL_NODES"]).to(device)
            next_edge_weights = torch.tensor(env.edge_weights, dtype=torch.float32).to(device)
            
            with torch.no_grad():
                q_pred = policy_net(state, edge_idx, edge_weights, real_node_count=real_node_count)[action]
                if done:
                    # 修复UserWarning：避免直接用tensor构造
                    q_target = reward.detach().clone() if isinstance(reward, torch.Tensor) else torch.tensor(reward, device=device)
                else:
                    next_q_max = target_net(next_state, edge_idx, next_edge_weights, real_node_count=real_node_count).max()
                    q_target = (reward.detach().clone() if isinstance(reward, torch.Tensor) else torch.tensor(reward, device=device)) + config["GAMMA"] * next_q_max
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
        
        # 经验回放更新（不变）
        loss = None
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
        
            # 损失计算与反向传播
            elementwise_loss = criterion(q_pred, q_target)
            loss = (elementwise_loss * weights).mean()
            
            replay_buffer.update_priorities(indices, elementwise_loss.detach().cpu().numpy())
            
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
            
            # TensorBoard训练指标
            writer.add_scalar('Training/Loss', loss.item(), global_step=total_steps)
            writer.add_scalar('Training/Epsilon', episode_eps, global_step=total_steps)
            writer.add_scalar('Training/Beta', current_beta, global_step=total_steps)
        
        # 定期硬更新目标网络
        if (episode + 1) % config["TARGET_UPDATE_INTERVAL"] == 0:
            target_net.load_state_dict(policy_net.state_dict())
            print(f"🔄 第{episode+1}轮：硬更新目标网络参数")
        
        # 日志打印（适配动态节点数）
        if (episode + 1) % config["LOG_INTERVAL"] == 0 or (episode + 1) == total_episodes:
            avg_reward = episode_reward / steps if steps > 0 else 0.0
            feasible_rate = feasible_count / (episode + 1) * 100
            current_cost = env.get_total_cost() if done else float('inf')
            relative_advantage = (greedy_cost - current_cost) / greedy_cost if greedy_cost > 0 else 0.0
            
            # 指标计算
            avg_violations = np.mean(subtree_violations) if subtree_violations else 0
            avg_demand = np.mean(avg_subtree_demand) if avg_subtree_demand else 0
            avg_historical_cost = np.mean(episode_costs) if episode_costs else float('inf')
            avg_historical_reward = np.mean(episode_rewards) if episode_rewards else 0.0
            avg_uncovered = np.mean([len(env.uncovered_non_center) for _ in range(episode+1)]) if episode+1 > 0 else 0.0
            
            # TensorBoard定期指标
            writer.add_scalar('Average/TotalReward', avg_historical_reward, global_step=episode+1)
            writer.add_scalar('Average/ModelCost', avg_historical_cost, global_step=episode+1)
            writer.add_scalar('Average/FeasibleRate', feasible_rate, global_step=episode+1)
            writer.add_scalar('Average/UncoveredNodes', avg_uncovered, global_step=episode+1)
            writer.add_scalar('Average/SubtreeViolations', avg_violations, global_step=episode+1)
            
            # 日志输出（适配动态节点数）
            print(f"\n📊  Episode {episode+1:4d}/{total_episodes} | "
                  f"ε: {episode_eps:.3f} | β: {current_beta:.3f} | "
                  f"步数: {steps:2d}/{config['MAX_STEPS_PER_EPISODE']} | 总奖励: {episode_reward:.2f} | "
                  f"平均奖励: {avg_reward:.2f} | 可行解率: {feasible_rate:.1f}% | "
                  f"经验池: {len(replay_buffer)}/{config['REPLAY_BUFFER_CAP']} | "
                  f"当前成本: {current_cost:.2f} | 贪心成本: {greedy_cost:.2f} | "
                  f"成本差距: {cost_gaps[-1]:.2f}（{cost_gap_ratios[-1]:.2%}） | "
                  f"未覆盖节点: {len(env.uncovered_non_center)}/{total_non_center} | "
                  f"子树违规: {avg_violations:.1f} | 平均子树需求: {avg_demand:.2f} | "
                  f"损失: {loss.item():.4f}" if loss is not None else "损失: --")
            
            # 保存最优模型
            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                os.makedirs(config["MODEL_DIR"], exist_ok=True)
                best_model_path = os.path.join(config["MODEL_DIR"], config["BEST_MODEL_NAME"])
                torch.save(policy_net.state_dict(), best_model_path)
                print(f"🏆 保存最优模型（平均奖励：{best_avg_reward:.2f}）→ {best_model_path}")
    
    # 训练总结（适配多算例）
    os.makedirs(config["MODEL_DIR"], exist_ok=True)
    final_model_path = os.path.join(config["MODEL_DIR"], config["FINAL_MODEL_NAME"])
    torch.save(policy_net.state_dict(), final_model_path)
    
    writer.close()
    print(f"\n✅ TensorBoard日志已保存至：{log_dir}（可通过`tensorboard --logdir={log_dir}`查看）")
    
    # 总结指标
    final_feasible_rate = feasible_count / total_episodes * 100
    avg_final_cost = np.mean(episode_costs) if episode_costs else float('inf')
    avg_greedy_cost = np.mean(episode_greedy_costs) if episode_greedy_costs else float('inf')
    final_advantage = (avg_greedy_cost - avg_final_cost) / avg_greedy_cost if avg_greedy_cost > 0 else 0.0
    final_avg_violations = np.mean(subtree_violations) if subtree_violations else 0
    final_avg_uncovered = np.mean([len(env.uncovered_non_center) for _ in range(total_episodes)]) if total_episodes > 0 else 0.0
    
    # 增强总结
    print("\n" + "="*80)
    print("                    成本对比总结                   ")
    print("="*80)
    print(f"算例配置：{config['MAX_TOTAL_NODES']}节点（{total_non_center}个非中心）| Q={config['TARGET_CAPACITY_Q']}")
    print(f"平均模型成本: {np.mean(episode_costs):.2f}")
    print(f"平均贪心成本: {np.mean(episode_greedy_costs):.2f}")
    print(f"平均成本差距: {np.mean(cost_gaps):.2f}（{np.mean(cost_gap_ratios):.2%}）")
    print(f"最大差距: {np.max(cost_gaps):.2f} | 最小差距: {np.min(cost_gaps):.2f}")
    print(f"平均每轮奖励: {np.mean(episode_rewards):.2f}")
    print(f"平均未覆盖节点: {final_avg_uncovered:.2f}")
    print(f"平均最优解成本: {np.mean(optimal_costs):.2f}（模型与最优差距: {np.mean(episode_costs) - np.mean(optimal_costs):.2f}）")
    print("="*80)
    print("                    S2V-DQN-CMST训练完成总结                   ")
    print("="*80)
    print(f"📌 训练配置：HEA算例（{os.path.basename(config['HEA_PKL_PATH'])}） | {total_episodes}轮 | {device}")
    print(f"📌 核心指标：可行解率={final_feasible_rate:.1f}% | 最佳平均奖励={best_avg_reward:.2f}")
    print(f"📌 解质量：平均最终成本={avg_final_cost:.2f} | 平均贪心成本={avg_greedy_cost:.2f} | 相对优势={final_advantage:.2%}")
    print(f"📌 子树性能：平均违规次数={final_avg_violations:.1f}")
    print(f"📌 模型路径：")
    print(f"    - 最优模型：{best_model_path if 'best_model_path' in locals() else '未保存'}")
    print(f"    - 最终模型：{final_model_path}")
    print("="*80)

if __name__ == "__main__":
    main()