import torch
import torch.optim as optim
import numpy as np
import random
import os
from collections import deque, namedtuple
from pytorch_modules.mvc_environment import MVCEvironment
from pytorch_modules.q_network import QNetwork
from pytorch_modules.test_data_loader import load_graph_data

# --------------------------
# 超参数配置（针对“覆盖集偏大”优化）
# --------------------------
config = {
    # 新增：图相关参数（与数据生成一致）
    "GRAPH_TYPE": "barabasi_albert",  # 训练图类型
    "MIN_N": 20,                       # 训练图节点下限
    "MAX_N": 30,                      # 训练图节点上限
    "TRAIN_NUM_GRAPH": 100,           # 训练图数量
    "P": 0.00,                        # ER/Powerlaw的概率参数
    "M": 4,                           # BA/Powerlaw的边参数

    "BATCH_SIZE": 64,
    "GAMMA": 0.95,          # 降低折扣因子，更关注短期“少选节点+多覆盖”
    "EPS_START": 1.0,       # 初始探索率
    "EPS_END": 0.01,         # 降低最终探索率，后期更稳定
    "EPS_DECAY": 3000,      # 减缓ε衰减，给模型足够时间调整策略
    "EPISODES": 5000,       # 训练轮次
    "LEARNING_RATE": 1.2e-5,# 降低学习率，避免Q头参数震荡
    "S2V_HIDDEN": 128,      # S2V嵌入维度
    "Q_HIDDEN": 64,         # Q网络维度
    "S2V_NUM_ITER": 5,      # S2V消息传递迭代次数（适配QNetwork）
    "REPLAY_CAPACITY": 50000,# 经验池容量
    "VAL_INTERVAL": 50,     # 验证间隔
    "MAX_STEPS_PER_EPISODE": 60,  # 单轮步数
    "WEIGHT_DECAY": 2e-5,   # L2正则（增强稳定）
    "LOAD_LAST_MODEL": False, # 启用断点续训（加载最新模型）
    "N_STEP": 5,            # n-step Q-learning（处理延迟奖励）
    "BASELINE_COVER": 14.70   # 传统贪心基线（来自baseline_mvc.py）
}

# 模型保存路径配置
MODEL_DIR = "C:/GNN/code/s2v_mvc"
os.makedirs(MODEL_DIR, exist_ok=True)  # 确保目录存在
LAST_MODEL_PATH = os.path.join(MODEL_DIR, "final_mvc_qnet.pth")  # 最新模型（断点续训用）
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_mvc_qnet.pth")   # 最佳模型

# --------------------------
# 经验回放池（支持n-step奖励计算）
# --------------------------
Transition = namedtuple('Transition', (
    'state', 'action', 'n_step_reward', 'next_state', 'done', 'edge_index'
))

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
        self.temp_buffer = []  # 临时存储用于计算n-step奖励

    def push_temp(self, state, action, reward, next_state, done, edge_index):
        # 存储带clone的状态，避免引用问题
        self.temp_buffer.append((
            state.clone(), action, reward, next_state.clone(), done, edge_index.clone()
        ))
        # 满足n-step或终止时，计算经验并存入主缓冲区
        if len(self.temp_buffer) >= config["N_STEP"] or done:
            self._compute_n_step_experience(done)

    def _compute_n_step_experience(self, done):
        n = config["N_STEP"]
        max_idx = len(self.temp_buffer) - n + 1 if not done else len(self.temp_buffer)
        for i in range(max_idx):
            # 提取基础信息
            state, action, _, _, _, edge_index = self.temp_buffer[i]
            n_step_reward = 0.0
            # 计算累积奖励
            for j in range(n):
                if i + j >= len(self.temp_buffer):
                    break
                _, _, r, next_s, d, _ = self.temp_buffer[i + j]
                n_step_reward += r * (config["GAMMA"] ** j)
                if d:  # 提前终止时停止累积
                    break
            # 确定最终的next_state和done
            final_idx = min(i + n - 1, len(self.temp_buffer) - 1)
            final_next_state = self.temp_buffer[final_idx][3]
            final_done = self.temp_buffer[final_idx][4]
            self.buffer.append(Transition(
                state, action, n_step_reward, final_next_state, final_done, edge_index
            ))
        # 保留未完成的n-step序列
        self.temp_buffer = self.temp_buffer[-n+1:] if not done else []

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)

# --------------------------
# 数据加载与模型初始化
# --------------------------
print("=== 数据加载验证 ===")
# 加载训练图（使用C:\GNN\路径）


# 加载训练图：根据config参数构造路径
print("=== 数据加载验证 ===")
# 构造训练图路径（与gen_graph_only.py的输出格式一致）
data_path = f"C:/GNN/data/mvc/gtype-{config['GRAPH_TYPE']}-nrange-{config['MIN_N']}-{config['MAX_N']}-n_graph-{config['TRAIN_NUM_GRAPH']}-p-{config['P']:.2f}-m-{config['M']}.pkl"
graphs = load_graph_data(data_path)
if not graphs:
    raise ValueError(f"未加载到训练图，请检查路径：{data_path}")
print(f"成功加载 {len(graphs)} 个训练图（{config['MIN_N']}-{config['MAX_N']}节点{config['GRAPH_TYPE']}图）")


# 初始化Q网络（补充s2v_num_iter参数）
device = torch.device('cpu')
policy_net = QNetwork(
    input_dim=2,
    s2v_hidden=config["S2V_HIDDEN"],
    q_hidden=config["Q_HIDDEN"],
    s2v_num_iter=config["S2V_NUM_ITER"]  # 适配Structure2Vec迭代次数
).to(device)

# 断点续训：加载最新模型（final_mvc_qnet.pth）
if config["LOAD_LAST_MODEL"] and os.path.exists(LAST_MODEL_PATH):
    try:
        policy_net.load_state_dict(torch.load(LAST_MODEL_PATH, map_location=device))
        print(f"✅ 加载最新模型（断点续训）：{LAST_MODEL_PATH}")
    except Exception as e:
        print(f"⚠️ 加载最新模型失败：{e}，将从头训练")

# 优化器（仅更新可训练参数）
optimizer = optim.AdamW(
    [
        {"params": policy_net.s2v.parameters(), "weight_decay": config["WEIGHT_DECAY"]},
        {"params": policy_net.fc1.parameters(), "weight_decay": config["WEIGHT_DECAY"]},
        {"params": policy_net.fc2.parameters(), "weight_decay": config["WEIGHT_DECAY"]},
        {"params": policy_net.fc3.parameters(), "weight_decay": 5e-4},  # 输出层加大正则化
    ],
    lr=config["LEARNING_RATE"]
)
memory = ReplayBuffer(config["REPLAY_CAPACITY"])

# --------------------------
# ε-贪心动作选择
# --------------------------
def select_action(state, edge_index, eps_threshold, node_degree):
    # 标记高degree节点（用于策略分析）
    high_degree_nodes = torch.where(node_degree.squeeze() >= node_degree.mean())[0].tolist()
    if random.random() > eps_threshold:
        # 贪心选择：Q值最大的可用节点
        with torch.no_grad():
            q_values = policy_net(state, edge_index)
            available_mask = ~state[:, 1].bool()  # 未选中的节点为可用
            available_q = q_values.masked_fill(~available_mask, -float('inf'))
            action = available_q.argmax().item()
    else:
        # 随机探索：从可用节点中随机选择
        available_nodes = torch.where(~state[:, 1].bool())[0].tolist()
        action = random.choice(available_nodes)
    # 返回动作及是否为高degree节点
    return action, (action in high_degree_nodes)

# --------------------------
# 训练主循环
# --------------------------
print("\n开始训练...")
# 初始化最佳验证覆盖集（如果存在最佳模型则加载其性能作为初始值）
best_val_cover = float('inf')
if os.path.exists(BEST_MODEL_PATH):
    try:
        # 尝试加载最佳模型的历史性能（这里简化为直接使用新指标）
        print(f"📌 已存在最佳模型：{BEST_MODEL_PATH}，将基于此优化")
    except:
        pass

done_count = 0                 # 完成覆盖的 episode 计数
train_cover_sizes = []         # 训练集覆盖集大小记录
train_rewards = []             # 训练集奖励记录
high_degree_select_count = 0   # 高degree节点选择计数
total_select_count = 0         # 总选择节点计数

for episode in range(config["EPISODES"]):
    # 随机选择一个训练图
    graph = random.choice(graphs)
    env = MVCEvironment(graph)
    state = env.reset()  # 初始状态：[N, 2]（度+选中状态）
    edge_index = graph.edge_index.to(device)
    node_degree = env.node_degree  # 节点度信息
    total_reward = 0.0
    steps = 0
    loss_record = []
    episode_done = False
    episode_high_select = 0  # 本轮高degree选择计数

    while steps < config["MAX_STEPS_PER_EPISODE"]:
        # 计算当前探索率ε
        decay_episodes = 5000  # 目标衰减轮次
        if episode < decay_episodes:
            eps_threshold = config["EPS_START"] - (config["EPS_START"] - config["EPS_END"]) * (episode / decay_episodes)
        else:
            eps_threshold = config["EPS_END"]
        
        # 选择动作
        action, is_high = select_action(state, edge_index, eps_threshold, node_degree)
        if is_high:
            episode_high_select += 1
            high_degree_select_count += 1
        total_select_count += 1

        # 执行动作
        next_state, reward, done = env.step(action)
        # 奖励标准化（稳定训练）
        max_possible_reward = 3 * env.num_unique_edges + 40  # 预估最大奖励
        reward = reward / env.num_unique_edges  # 用总边数标准化，更稳定
        total_reward += reward

        # 存储临时经验（用于n-step计算）
        memory.push_temp(state, action, reward, next_state, done, edge_index)
        state = next_state
        steps += 1

        # 经验回放更新
        if len(memory) >= config["BATCH_SIZE"]:
            transitions = memory.sample(config["BATCH_SIZE"])
            optimizer.zero_grad()
            total_loss = 0.0

            for t in transitions:
                # 当前Q值
                current_q = policy_net(t.state, t.edge_index)[t.action]
                # 目标Q值计算
                if t.done:
                    target_q = torch.tensor(t.n_step_reward, dtype=torch.float32).to(device)
                else:
                    with torch.no_grad():
                        next_q = policy_net(t.next_state, t.edge_index).max()
                        target_q = torch.tensor(t.n_step_reward, dtype=torch.float32).to(device) + \
                                   (config["GAMMA"] ** config["N_STEP"]) * next_q
                # 累计损失
                total_loss += torch.nn.functional.mse_loss(current_q, target_q)

            # 梯度下降
            avg_loss = total_loss / config["BATCH_SIZE"]
            avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=1.0)  # 梯度裁剪
            optimizer.step()
            loss_record.append(avg_loss.item())

        if done:
            episode_done = True
            done_count += 1
            train_cover_sizes.append(env.selected_nodes.sum().item())
            train_rewards.append(total_reward)
            break

    # 记录未完成的episode
    if not episode_done:
        train_cover_sizes.append(env.selected_nodes.sum().item())
        train_rewards.append(total_reward)

    # 训练状态监控（每20轮）
    if episode % 20 == 0:
        avg_loss = np.mean(loss_record) if loss_record else 0.0
        recent_covers = train_cover_sizes[-20:] if len(train_cover_sizes)>=20 else train_cover_sizes
        avg_train_cover = np.mean(recent_covers)
        avg_train_reward = np.mean(train_rewards[-20:]) if len(train_rewards)>=20 else np.mean(train_rewards)
        high_degree_ratio = episode_high_select / steps if steps > 0 else 0.0
        cover_gap = avg_train_cover - config["BASELINE_COVER"]  # 与贪心基线的差距

        # 平均Q值监控
        with torch.no_grad():
            avg_q = policy_net(state, edge_index).mean().item()
        
        done_status = "✅" if episode_done else "❌"
        print(f"Episode {episode:3d} | 奖励: {avg_train_reward:5.3f} | 损失: {avg_loss:.4f} | "
              f"平均Q值: {avg_q:.2f} | ε: {eps_threshold:.2f} | 完成: {done_status} | "
              f"平均覆盖集: {avg_train_cover:.2f} | 与基线差距: {cover_gap:.2f} | "
              f"高degree选择率: {high_degree_ratio:.2f}")

    # 验证与模型保存（每50轮）
    if episode % config["VAL_INTERVAL"] == 0 and episode > 0:
        # 训练指标统计
        done_rate = done_count / config["VAL_INTERVAL"] * 100
        avg_train_cover_50 = np.mean(train_cover_sizes[-config["VAL_INTERVAL"]:])
        avg_train_reward_50 = np.mean(train_rewards[-config["VAL_INTERVAL"]:])
        cover_gap_50 = avg_train_cover_50 - config["BASELINE_COVER"]
        print(f"\n=== 训练统计 (Episode {episode}) ===")
        print(f"近50轮完成率: {done_rate:.1f}% | 平均奖励: {avg_train_reward_50:.3f}")
        print(f"近50轮平均覆盖集: {avg_train_cover_50:.2f} | 与基线差距: {cover_gap_50:.2f}")
        print(f"累计高degree选择率: {high_degree_select_count/total_select_count:.2f}")
        # 重置计数器
        done_count = 0
        high_degree_select_count = 0
        total_select_count = 0

        # 验证过程
        policy_net.eval()
        val_cover_sizes = []
        val_done_count = 0
        val_graphs = random.sample(graphs, 10)  # 随机选择10个验证图

        for val_graph in val_graphs:
            val_env = MVCEvironment(val_graph)
            val_state = val_env.reset()
            val_edge_index = val_graph.edge_index
            val_step = 0
            val_done = False

            while not val_done and val_step < config["MAX_STEPS_PER_EPISODE"]:
                with torch.no_grad():
                    available_mask = ~val_state[:, 1].bool()
                    val_q = policy_net(val_state, val_edge_index)
                    available_val_q = val_q.masked_fill(~available_mask, -float('inf'))
                    val_action = available_val_q.argmax().item()
                val_state, _, val_done = val_env.step(val_action)
                val_step += 1

            val_cover_sizes.append(val_env.selected_nodes.sum().item())
            if val_done:
                val_done_count += 1

        # 验证指标统计
        avg_val_cover = np.mean(val_cover_sizes)
        val_done_rate = val_done_count / len(val_graphs) * 100
        val_cover_gap = avg_val_cover - config["BASELINE_COVER"]
        print(f"=== 验证结果 (Episode {episode}) ===")
        print(f"平均覆盖集大小: {avg_val_cover:.2f} | 与基线差距: {val_cover_gap:.2f}")
        print(f"验证完成率: {val_done_rate:.1f}% | 训练vs验证差异: {abs(avg_train_cover_50 - avg_val_cover):.2f}\n")
        best_val_cover = float('inf')
        # 首次验证后更新初始值（在episode % VAL_INTERVAL == 0 块内）
        
        # 在 episode % VAL_INTERVAL == 0 块内（约第350行）
        if episode == config["VAL_INTERVAL"]:  # 首次验证（Episode=50）
            best_val_cover = avg_val_cover  # 初始化最佳验证覆盖集为首次验证结果
            print(f"📌 初始化最佳验证覆盖集：{best_val_cover:.2f}")
        else:
            # 非首次验证：比较当前avg_val_cover与best_val_cover
            if avg_val_cover < best_val_cover and val_done_rate >= 80 and val_cover_gap <= 0:
                best_val_cover = avg_val_cover
                torch.save(policy_net.state_dict(), BEST_MODEL_PATH)
                print(f"📌 保存最优模型至 {BEST_MODEL_PATH}（覆盖集: {best_val_cover:.2f}, 与基线差距: {val_cover_gap:.2f}）")

        policy_net.train()

    # 每轮保存最新模型（用于断点续训）
    torch.save(policy_net.state_dict(), LAST_MODEL_PATH)

# 最终确认保存
torch.save(policy_net.state_dict(), LAST_MODEL_PATH)
print("="*60)
print("训练完成！模型已保存")
print(f"最新模型路径: {LAST_MODEL_PATH}")
print(f"最佳模型路径: {BEST_MODEL_PATH}")
print(f"最佳验证覆盖集大小: {best_val_cover:.2f}")
print(f"训练集最终平均覆盖集: {np.mean(train_cover_sizes[-50:]):.2f}")
print(f"最终与基线差距: {np.mean(train_cover_sizes[-50:]) - config['BASELINE_COVER']:.2f}")
print("="*60)