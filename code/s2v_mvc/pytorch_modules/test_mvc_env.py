import torch
from torch_geometric.data import Data
from mvc_environment import MVCEvironment
from test_data_loader import load_graph_data  # 复用之前的加载逻辑

# 1. 加载测试图
data_path = "/home/wenzhe/graph_comb_opt-master/data/mvc/gtype-barabasi_albert-nrange-10-10-n_graph-5-p-0.00-m-4.pkl"
graphs = load_graph_data(data_path)  # 假设load_graph_data返回PyG图列表
test_graph = graphs[0]  # 选择第一个图

# 2. 初始化环境
env = MVCEvironment(test_graph)
initial_state = env.get_state()
print(f"初始状态特征形状: {initial_state.shape} （预期：[10, 2]）")
print(f"初始已选节点数: {env.selected_nodes.sum().item()} （预期：0）")
print(f"初始覆盖边数: {env.covered_edges.sum().item()} （预期：0）")

# 3. 测试第一步动作（选择节点0）
action = 0
next_state, reward, done = env.step(action)
print(f"\n选择节点0后的奖励: {reward} （预期：正整数，因覆盖新边）")
print(f"选择节点0后已选节点数: {env.selected_nodes.sum().item()} （预期：1）")
print(f"选择节点0后覆盖边数: {env.covered_edges.sum().item()} （预期：>0）")

# 4. 测试重复选择同一节点（无效动作）
next_state2, reward2, done2 = env.step(action)
print(f"\n重复选择节点0的奖励: {reward2} （预期：-1）")
print(f"重复选择后已选节点数: {env.selected_nodes.sum().item()} （预期：1，无变化）")

# 5. 测试终止条件（假设选择节点1可覆盖剩余边）
action2 = 1
next_state3, reward3, done3 = env.step(action2)
print(f"\n选择节点1后的奖励: {reward3}")
print(f"是否完成（done）: {done3} （可能为False，需多次选择才会True）")
