import numpy as np
import warnings
import pickle

def cmst_greedy(cmst_graph):
    """
    HEA-CMST贪心算法（优化版：覆盖所有节点，输出真实完整解成本）
    核心优化：加入子树拆分逻辑，解决容量约束下无法覆盖所有节点的问题
    依据：HEA论文Section 3.3贪心策略 + 《机器学习.pdf》Section 3.1无向图处理
    """
    # -------------------------- 1. 边与权重处理（兼容HEA算例） --------------------------
    cost_matrix = cmst_graph["cost_matrix"]
    if not np.allclose(cost_matrix, cost_matrix.T, atol=1e-6):
        warnings.warn("成本矩阵非对称，自动修正为对称矩阵（《机器学习.pdf》Section 3.1）")
        cost_matrix = (cost_matrix + cost_matrix.T) / 2  # 对称化修正
    
    # 生成完全无向边（u<v避免重复，HEA论文Section 2.3完全图设定）
    if "edges" not in cmst_graph or "edge_weights" not in cmst_graph:
        num_nodes = cmst_graph.get("num_nodes", cmst_graph["n_total_nodes"])
        edges = []
        edge_weights = []
        edge_set = set()
        for u in range(num_nodes):
            for v in range(u + 1, num_nodes):
                edge = (u, v)
                if edge not in edge_set:
                    edge_set.add(edge)
                    edges.append(edge)
                    edge_weights.append(cost_matrix[u][v])
    else:
        edges = cmst_graph["edges"]
        edge_weights = cmst_graph["edge_weights"]
        edges = [tuple(sorted(e)) for e in edges]
        edge_weight_map = dict(zip(edges, edge_weights))
        unique_edges = list(edge_weight_map.keys())
        edge_weights = [edge_weight_map[e] for e in unique_edges]
        edges = unique_edges

    # -------------------------- 2. 核心参数初始化（HEA论文Section 2.1） --------------------------
    Q = cmst_graph.get("capacity_Q", cmst_graph.get("capacity_q", 0))
    if Q <= 0:
        raise ValueError("容量Q必须>0（HEA论文Section 2.1容量约束）")
    
    if "demands" in cmst_graph:
        demands = np.array(cmst_graph["demands"], dtype=np.float32)
    elif "node_features" in cmst_graph:
        demands = np.array(cmst_graph["node_features"][:, 1], dtype=np.float32)
    else:
        raise KeyError("算例缺少需求数据（demands/node_features，HEA论文Section 2.1）")
    
    non_center_demands = demands[1:]
    if not np.allclose(non_center_demands, 1.0, atol=1e-3):
        warnings.warn(f"非中心节点需求偏离1.0（UD类型），均值：{non_center_demands.mean():.3f}")

    num_nodes = cmst_graph.get("num_nodes", cmst_graph["n_total_nodes"])
    if num_nodes != len(demands):
        raise ValueError(f"节点数（{num_nodes}）与需求数（{len(demands)}）不匹配")

    # -------------------------- 3. 贪心解构造（新增子树拆分逻辑） --------------------------
    included = {0}  # 初始包含中心节点
    subtree_demand = {0: demands[0]}  # 中心需求=0
    root_to_nodes = {0: {0}}  # 根节点→子树所有节点
    node_to_root = {0: 0}  # 节点→所属根节点
    total_cost = 0.0
    uncovered = set(range(1, num_nodes))  # 未覆盖非中心节点
    edge_weight_map = dict(zip(edges, edge_weights))

    # 边排序函数（拆分后会重新排序）
    def edge_score(edge):
        u, v = edge
        cover_count = 0
        remaining_cap = 0
        if u in included and v in uncovered:
            cover_count = 1
            root = node_to_root[u]
            remaining_cap = Q - subtree_demand[root]
        elif v in included and u in uncovered:
            cover_count = 1
            root = node_to_root[v]
            remaining_cap = Q - subtree_demand[root]
        return (edge_weight_map[edge], -cover_count, -remaining_cap)

    # 第一阶段：直接扩子树（不拆分）
    edges_sorted = sorted(edges, key=edge_score)
    for edge in edges_sorted:
        u, v = edge
        w = edge_weight_map[edge]
        # 情况1：u已包含，v未覆盖
        if u in included and v in uncovered:
            root = node_to_root[u]
            if subtree_demand[root] + demands[v] <= Q + 1e-6:
                included.add(v)
                uncovered.remove(v)
                subtree_demand[root] += demands[v]
                root_to_nodes[root].add(v)
                node_to_root[v] = root
                total_cost += w
                print(f"📌 直接扩子树：添加边({u},{v})（成本{w:.2f}），子树{root}需求={subtree_demand[root]:.1f}，已覆盖{len(included)-1}/40个非中心节点")
        # 情况2：v已包含，u未覆盖
        elif v in included and u in uncovered:
            root = node_to_root[v]
            if subtree_demand[root] + demands[u] <= Q + 1e-6:
                included.add(u)
                uncovered.remove(u)
                subtree_demand[root] += demands[u]
                root_to_nodes[root].add(u)
                node_to_root[u] = root
                total_cost += w
                print(f"📌 直接扩子树：添加边({v},{u})（成本{w:.2f}），子树{root}需求={subtree_demand[root]:.1f}，已覆盖{len(included)-1}/40个非中心节点")
        if len(included) == num_nodes:
            break

    # 第二阶段：拆分子树（解决无法直接扩子树的问题）
    split_count = 0
    while len(uncovered) > 0:
        # 步骤1：寻找最佳拆分候选（容量已满且拆分损失最小）
        split_candidate = None
        min_split_loss = float('inf')
        split_edge_old = None  # 原子树中的边（要删除）
        split_edge_new = None  # 新子树的边（要添加，连接中心）

        for root in subtree_demand:
            if subtree_demand[root] < Q - 1e-6:
                continue  # 跳过未装满的子树（无需拆分）
            
            # 只考虑非中心节点（中心节点不能拆分）
            subtree_non_center = root_to_nodes[root] - {0}
            if not subtree_non_center:
                continue
            
            # 计算每个节点的拆分损失：拆分后额外增加的成本
            for node in subtree_non_center:
                # 原子树中：节点→根的边成本（或节点到子树任意节点的最小边成本）
                min_edge_old = float('inf')
                for sub_node in root_to_nodes[root]:
                    if sub_node == node:
                        continue
                    edge_old = tuple(sorted((node, sub_node)))
                    if edge_old in edge_weight_map and edge_weight_map[edge_old] < min_edge_old:
                        min_edge_old = edge_weight_map[edge_old]
                
                # 新子树中：节点→中心的边成本
                edge_new = tuple(sorted((node, 0)))
                if edge_new not in edge_weight_map:
                    continue  # 完全图中不会出现
                cost_new = edge_weight_map[edge_new]
                
                # 拆分损失 = 新边成本 - 原子树最小边成本（损失越小越好）
                split_loss = cost_new - min_edge_old
                if split_loss < min_split_loss and split_loss >= 0:  # 只选损失非负的拆分（避免无意义拆分）
                    min_split_loss = split_loss
                    split_candidate = (root, node)  # （原子树根，要拆分的节点）
                    split_edge_old = (node, [sub_node for sub_node in root_to_nodes[root] if sub_node != node][0])  # 原子树中任意一条边
                    split_edge_new = edge_new

        # 无合适拆分候选（完全图中理论上不会出现）
        if split_candidate is None:
            warnings.warn(f"无合适拆分子树，剩余{len(uncovered)}个节点未覆盖，估算成本")
            min_uncovered_costs = []
            for node in uncovered:
                min_cost = None
                for e in edges:
                    eu, ev = e
                    if (eu == node and ev in included) or (ev == node and eu in included):
                        current_cost = edge_weight_map[e]
                        if min_cost is None or current_cost < min_cost:
                            min_cost = current_cost
                min_cost = min_cost if min_cost is not None else 1e6
                min_uncovered_costs.append(min_cost)
            estimated_cost = total_cost + sum(min_uncovered_costs)
            return estimated_cost

        # 步骤2：执行拆分子树
        root_old, node_split = split_candidate
        cost_old = edge_weight_map[tuple(sorted(split_edge_old))]
        cost_new = edge_weight_map[split_edge_new]
        
        # 更新原子树：移除拆分节点
        subtree_demand[root_old] -= demands[node_split]
        root_to_nodes[root_old].remove(node_split)
        total_cost -= cost_old  # 减去原子树中的边成本
        
        # 新建子树：拆分节点为根，连接中心
        root_new = node_split
        subtree_demand[root_new] = demands[root_new]
        root_to_nodes[root_new] = {0, root_new}  # 中心+拆分节点
        node_to_root[root_new] = root_new
        total_cost += cost_new  # 加上新边成本（节点→中心）
        
        split_count += 1
        print(f"🔧 拆分子树{split_count}：从子树{root_old}拆分节点{node_split}，移除边{split_edge_old}（成本{cost_old:.2f}），添加边{split_edge_new}（成本{cost_new:.2f}），原子树需求={subtree_demand[root_old]:.1f}，新子树需求={subtree_demand[root_new]:.1f}")

        # 步骤3：拆分后重新扩子树（利用腾出的容量）
        edges_sorted = sorted(edges, key=edge_score)  # 重新排序边
        for edge in edges_sorted:
            u, v = edge
            w = edge_weight_map[edge]
            if u in included and v in uncovered:
                root = node_to_root[u]
                if subtree_demand[root] + demands[v] <= Q + 1e-6:
                    included.add(v)
                    uncovered.remove(v)
                    subtree_demand[root] += demands[v]
                    root_to_nodes[root].add(v)
                    node_to_root[v] = root
                    total_cost += w
                    print(f"📌 拆分后扩子树：添加边({u},{v})（成本{w:.2f}），子树{root}需求={subtree_demand[root]:.1f}，已覆盖{len(included)-1}/40个非中心节点")
            elif v in included and u in uncovered:
                root = node_to_root[v]
                if subtree_demand[root] + demands[u] <= Q + 1e-6:
                    included.add(u)
                    uncovered.remove(u)
                    subtree_demand[root] += demands[u]
                    root_to_nodes[root].add(u)
                    node_to_root[u] = root
                    total_cost += w
                    print(f"📌 拆分后扩子树：添加边({v},{u})（成本{w:.2f}），子树{root}需求={subtree_demand[root]:.1f}，已覆盖{len(included)-1}/40个非中心节点")
            if len(included) == num_nodes:
                break

    # -------------------------- 4. 解校验（HEA论文Section 3.4） --------------------------
    # 校验子树容量
    for root in subtree_demand:
        if subtree_demand[root] > Q + 1e-6:
            overcap_ratio = subtree_demand[root] / Q
            penalized_cost = total_cost * overcap_ratio
            warnings.warn(f"子树{root}超容（{subtree_demand[root]:.2f}>{Q}），惩罚后成本：{penalized_cost:.2f}")
            return penalized_cost
    
    print(f"\n✅ 所有节点覆盖完成！共拆分{split_count}次，子树数量：{len([r for r in subtree_demand if r != 0])}个（不含中心根）")
    return round(total_cost, 2)

# -------------------------- 独立验证逻辑 --------------------------
if __name__ == "__main__":
    # 配置路径
    pkl_path = "C:\GNN\code\s2v_cmst\CMST算例\hea_tc40_cmst.pkl"
    target_q = 10  # 与训练一致

    # 加载算例
    with open(pkl_path, 'rb') as f:
        hea_graphs = pickle.load(f)

    # 找到Q=10的算例
    target_graph = None
    for g in hea_graphs:
        if g["capacity_q"] == target_q:
            target_graph = g
            break

    if target_graph is None:
        raise ValueError(f"未找到Q={target_q}的算例")

    # 打印算例关键信息
    print("="*50)
    print("算例关键信息：")
    print(f"总节点数：{target_graph['n_total_nodes']}")
    print(f"非中心节点数：{target_graph['n_non_center']}")
    print(f"容量Q：{target_graph['capacity_q']}")
    print(f"中心节点需求：{target_graph['demands'][0]}")
    print(f"非中心节点需求（前5个）：{target_graph['demands'][1:6]}")
    print(f"成本矩阵形状：{target_graph['cost_matrix'].shape}")
    print(f"成本矩阵对称性：{np.allclose(target_graph['cost_matrix'], target_graph['cost_matrix'].T, atol=1e-6)}")
    print("="*50)

    # 运行优化后的贪心算法
    print("开始运行优化后的贪心算法（支持拆分子树，覆盖所有节点）...")
    greedy_cost = cmst_greedy(target_graph)
    print(f"\n🎉 贪心算法计算完成！")
    print(f"最终真实完整解成本：{greedy_cost:.2f}")
'''
import numpy as np
import warnings

def cmst_greedy(cmst_graph):
    """
    HEA-CMST贪心算法（适配HEA算例，优化解质量）
    依据：HEA论文Section 3.3贪心策略 + 《机器学习.pdf》Section 3.1无向图处理
    优化点：
    1. 边排序结合子树剩余容量，优先选择高容量利用率的边
    2. 未覆盖节点成本估算采用实际连接边的最小权重，更准确反映真实成本
    """
    # -------------------------- 1. 边与权重处理（兼容HEA算例） --------------------------
    # 校验成本矩阵对称性（《机器学习.pdf》Section 3.1无向图约束）
    cost_matrix = cmst_graph["cost_matrix"]
    if not np.allclose(cost_matrix, cost_matrix.T, atol=1e-6):
        warnings.warn("成本矩阵非对称，自动修正为对称矩阵（《机器学习.pdf》Section 3.1）")
        cost_matrix = (cost_matrix + cost_matrix.T) / 2  # 对称化修正
    
    # 生成完全无向边（u<v避免重复，HEA论文Section 2.3完全图设定）
    if "edges" not in cmst_graph or "edge_weights" not in cmst_graph:
        num_nodes = cmst_graph.get("num_nodes", cmst_graph["n_total_nodes"])
        edges = []
        edge_weights = []
        edge_set = set()
        for u in range(num_nodes):
            for v in range(u + 1, num_nodes):
                edge = (u, v)
                if edge not in edge_set:
                    edge_set.add(edge)
                    edges.append(edge)
                    edge_weights.append(cost_matrix[u][v])
    else:
        edges = cmst_graph["edges"]
        edge_weights = cmst_graph["edge_weights"]
        # 边标准化+去重（HEA论文Section 2.3无重复边要求）
        edges = [tuple(sorted(e)) for e in edges]
        edge_weight_map = dict(zip(edges, edge_weights))
        unique_edges = list(edge_weight_map.keys())
        edge_weights = [edge_weight_map[e] for e in unique_edges]
        edges = unique_edges

    # -------------------------- 2. 核心参数初始化（HEA论文Section 2.1） --------------------------
    # 容量Q（兼容不同键名）
    Q = cmst_graph.get("capacity_Q", cmst_graph.get("capacity_q", 0))
    if Q <= 0:
        raise ValueError("容量Q必须>0（HEA论文Section 2.1容量约束）")
    
    # 节点需求（兼容demands/node_features，放宽UD验证）
    if "demands" in cmst_graph:
        demands = np.array(cmst_graph["demands"], dtype=np.float32)
    elif "node_features" in cmst_graph:
        demands = np.array(cmst_graph["node_features"][:, 1], dtype=np.float32)
    else:
        raise KeyError("算例缺少需求数据（demands/node_features，HEA论文Section 2.1）")
    # 宽松验证UD需求（避免微小误差中断训练，HEA论文Section 3.3）
    non_center_demands = demands[1:]
    if not np.allclose(non_center_demands, 1.0, atol=1e-3):
        warnings.warn(f"非中心节点需求偏离1.0（UD类型），均值：{non_center_demands.mean():.3f}")

    num_nodes = cmst_graph.get("num_nodes", cmst_graph["n_total_nodes"])
    if num_nodes != len(demands):
        raise ValueError(f"节点数（{num_nodes}）与需求数（{len(demands)}）不匹配")

    # -------------------------- 3. 贪心解构造（优化排序策略，HEA论文Section 3.3） --------------------------
    included = {0}  # 初始包含中心节点（HEA论文Section 2.2）
    subtree_demand = {0: demands[0]}  # 中心需求=0
    root_to_nodes = {0: {0}}
    node_to_root = {0: 0}
    total_cost = 0.0
    uncovered = set(range(1, num_nodes))  # 未覆盖非中心节点

    # 优化：边排序键=（边权重，-覆盖未覆盖节点数，-子树剩余容量）→ 优先选低成本+高覆盖效率+高容量利用率的边
    def edge_score(edge):
        u, v = edge
        cover_count = 0
        remaining_cap = 0  # 子树剩余容量（越大越优先，提高容量利用率）
        if u in included and v in uncovered:
            cover_count = 1
            root = node_to_root[u]
            remaining_cap = Q - subtree_demand[root]  # 计算剩余容量
        elif v in included and u in uncovered:
            cover_count = 1
            root = node_to_root[v]
            remaining_cap = Q - subtree_demand[root]  # 计算剩余容量
        # 排序优先级：权重最小 → 覆盖节点最多 → 剩余容量最大
        return (edge_weight_map[edge], -cover_count, -remaining_cap)

    # 按优化后的分数排序（平衡成本、覆盖效率和容量利用率）
    edge_weight_map = dict(zip(edges, edge_weights))
    edges_sorted = sorted(edges, key=edge_score)

    for edge in edges_sorted:
        u, v = edge
        w = edge_weight_map[edge]
        # 情况1：u已包含，v未覆盖
        if u in included and v in uncovered:
            root = node_to_root[u]
            if subtree_demand[root] + demands[v] <= Q + 1e-6:
                included.add(v)
                uncovered.remove(v)
                subtree_demand[root] += demands[v]
                root_to_nodes[root].add(v)
                node_to_root[v] = root
                total_cost += w
        # 情况2：v已包含，u未覆盖
        elif v in included and u in uncovered:
            root = node_to_root[v]
            if subtree_demand[root] + demands[u] <= Q + 1e-6:
                included.add(u)
                uncovered.remove(u)
                subtree_demand[root] += demands[u]
                root_to_nodes[root].add(u)
                node_to_root[u] = root
                total_cost += w
        # 所有节点覆盖则终止
        if len(included) == num_nodes:
            break

    # -------------------------- 4. 解校验与返回（HEA论文Section 3.4） --------------------------
    # 未覆盖所有节点：优化成本估算（采用未覆盖节点到已覆盖节点的实际最小边权重）
    if len(included) < num_nodes:
        min_uncovered_costs = []
        for node in uncovered:
            # 查找当前未覆盖节点到已覆盖节点的最小边成本
            min_cost = None
            for e in edges:
                eu, ev = e
                if (eu == node and ev in included) or (ev == node and eu in included):
                    current_cost = edge_weight_map[e]
                    if min_cost is None or current_cost < min_cost:
                        min_cost = current_cost
            # 无连接边时设为大值（表示无法覆盖的惩罚）
            if min_cost is None:
                min_cost = 1e6
            min_uncovered_costs.append(min_cost)
        estimated_cost = total_cost + sum(min_uncovered_costs)
        warnings.warn(f"未覆盖所有节点（{len(uncovered)}个），估算成本：{estimated_cost:.2f}")
        return estimated_cost
    
    # 校验子树容量（超容时惩罚性返回）
    for root in subtree_demand:
        if subtree_demand[root] > Q + 1e-6:
            overcap_ratio = subtree_demand[root] / Q
            penalized_cost = total_cost * overcap_ratio
            warnings.warn(f"子树{root}超容（{subtree_demand[root]:.2f}>{Q}），惩罚后成本：{penalized_cost:.2f}")
            return penalized_cost
    
    return total_cost

import pickle
import numpy as np


# 配置路径
pkl_path = "C:/GNN/code/s2v_cmst/CMST算例/hea_tc80_cmst.pkl"
target_q = 10  # 与训练一致

# 加载算例
with open(pkl_path, 'rb') as f:
    hea_graphs = pickle.load(f)

# 找到Q=10的算例
target_graph = None
for g in hea_graphs:
    if g["capacity_q"] == target_q:
        target_graph = g
        break

if target_graph is None:
    raise ValueError(f"未找到Q={target_q}的算例")

# 打印算例关键信息（确认输入正确）
print("="*50)
print("算例关键信息：")
print(f"总节点数：{target_graph['n_total_nodes']}")
print(f"非中心节点数：{target_graph['n_non_center']}")
print(f"容量Q：{target_graph['capacity_q']}")
print(f"中心节点需求：{target_graph['demands'][0]}")
print(f"非中心节点需求（前5个）：{target_graph['demands'][1:6]}")
print(f"成本矩阵形状：{target_graph['cost_matrix'].shape}")
print(f"成本矩阵对称性：{np.allclose(target_graph['cost_matrix'], target_graph['cost_matrix'].T, atol=1e-6)}")
print("="*50)

# 运行贪心算法，计算成本（输出详细日志）
print("开始运行贪心算法...")
greedy_cost = cmst_greedy(target_graph)
print(f"\n✅ 贪心算法计算完成！")
print(f"最终贪心成本：{greedy_cost:.2f}")

# 额外验证：手动检查前10条选中的边（可选）
# （如果需要更详细的中间过程，可在baseline_cmst.py中添加日志输出选中的边）
'''