
import random
import torch
import numpy as np
from scipy.sparse.csgraph import shortest_path  # 用于计算节点到中心的最短路径

class CMSTEnvironment:
    def __init__(self, cmst_graph, greedy_cost):  # 新增：接收贪心成本作为参考
        """初始化CMST环境（严格对齐HEA论文Section 2.1-2.3与《机器学习.pdf》Section 3.1-3.2）"""
        # 1. 中心节点固定为0（两篇论文共同设定：HEA Section 2.1 + ML Section 3.1）
        self.center_node = 0
        
        # 2. 基础参数读取（从HEA算例提取核心数据）
        self.cmst_graph = cmst_graph
        self.num_total_nodes = cmst_graph["n_total_nodes"]  # HEA论文tc40算例固定41
        self.capacity_Q = cmst_graph["capacity_q"]          # 容量Q=10（匹配HEA算例键）
        # 需求统一为torch张量（适配S2V计算，HEA论文UD类型：中心0，非中心1.0）
        self.node_demands = torch.tensor(cmst_graph["demands"], dtype=torch.float32)
        self.cost_matrix = cmst_graph["cost_matrix"]        # 41×41成本矩阵（无向图核心）
        self.greedy_cost = greedy_cost  # 新增：存储贪心算法成本作为参考基准
       
        # 3. 生成完全无向边（HEA论文Section 2.3完全图设定，解决KeyError）
        if "edges" not in cmst_graph:
            self.edges = []
            self.edge_set = set()
            self.edge_weights = []
            for u in range(self.num_total_nodes):
                for v in range(u + 1, self.num_total_nodes):
                    edge = (u, v)
                    self.edges.append(edge)
                    self.edge_set.add(edge)
                    self.edge_weights.append(self.cost_matrix[u][v])  # 边权重=成本矩阵值（ML Section 3.2）
            self.num_edges = len(self.edges)
            print(f" 从成本矩阵生成完全图边：共{self.num_edges}条（HEA论文Section 2.3完全图设定）")
        else:
            # 兼容已有edges键的算例（边标准化u<v）
            raw_edges = cmst_graph["edges"]
            self.edges = []
            self.edge_set = set()
            for u, v in raw_edges:
                if u > v:
                    u, v = v, u
                if (u, v) not in self.edge_set:
                    self.edge_set.add((u, v))
                    self.edges.append((u, v))
            self.num_edges = len(self.edges)
            self.edge_weights = cmst_graph.get("edge_weights", [1.0]*self.num_edges)
        
        # 4. 构建邻接表（《机器学习.pdf》Section 3.2：S2V需邻接表传递消息）
        self.adj_list = [[] for _ in range(self.num_total_nodes)]
        for idx, (u, v) in enumerate(self.edges):
            self.adj_list[u].append(v)
            self.adj_list[v].append(u)
        
        # 5. 预计算节点到中心的最短路径成本（新增特征）
        self.center_dist = self._compute_center_distances()
        
        # 新增：初始化是否创建新子树的标记
        self.is_new_subtree = False
        
        # 6. 初始化环境状态
        self.reset()

    def _compute_center_distances(self):
        """新增：计算所有节点到中心节点的最短路径成本（用于状态特征）"""
        dist_matrix = shortest_path(self.cost_matrix)
        return torch.tensor(dist_matrix[self.center_node], dtype=torch.float32).unsqueeze(1)

    def reset(self):
        """重置环境（更新为5维状态特征，包含到中心的最短路径成本）"""
        self.printed_roots = set()
        
        # 节点覆盖状态：仅中心节点包含（HEA论文Section 2.2）
        self.included_nodes = torch.zeros(self.num_total_nodes, dtype=torch.bool)
        self.included_nodes[self.center_node] = True
        
        # 子树需求与并查集（HEA论文Section 2.2 R-subtree管理）
        self.subtree_demand = torch.zeros(self.num_total_nodes, dtype=torch.float32)
        self.subtree_demand[self.center_node] = self.node_demands[self.center_node]  # 中心需求=0
        self.parent = list(range(self.num_total_nodes))
        
        # 解构造辅助变量
        self.selected_edges = []
        self.uncovered_non_center = set(range(self.num_total_nodes)) - {self.center_node}
        
        # 重置新子树标记
        self.is_new_subtree = False
        
        # 生成S2V 5维节点特征（新增：节点到中心的最短路径成本）
        # 特征1：节点度（从邻接表计算，反映局部拓扑）
        node_degree = torch.tensor([len(neighbors) for neighbors in self.adj_list], dtype=torch.float32).unsqueeze(1)
        # 特征2：节点需求（HEA论文UD类型，固定1.0）
        node_demand = self.node_demands.unsqueeze(1)
        # 特征3：节点覆盖状态（0=未包含，1=已包含）
        included_feature = self.included_nodes.float().unsqueeze(1)
        # 特征4：子树需求（反映R-subtree容量使用情况）
        subtree_demand_feature = self.subtree_demand.unsqueeze(1)
        # 特征5：节点到中心的最短路径成本（新增）
        center_dist_feature = self.center_dist
        
        # 拼接5维特征（增强S2V对低成本路径的感知）
        self.state = torch.cat([
            node_degree, 
            node_demand, 
            included_feature, 
            subtree_demand_feature,
            center_dist_feature  # 新增特征
        ], dim=1)
        return self.state

    def _find_root(self, node):
        """并查集找根（带路径压缩，HEA论文Section 2.2 R-subtree根节点管理）"""
        if self.parent[node] != node:
            self.parent[node] = self._find_root(self.parent[node])  # 路径压缩优化
        # 打印新R-subtree根节点（HEA论文Section 2.6进度跟踪）
        if (node != self.center_node 
            and self.parent[node] == node 
            and self.included_nodes[node] 
            and node not in self.printed_roots):
            print(f"新R-subtree根节点：{node} | 需求：{self.subtree_demand[node]:.2f}（HEA Section 2.2）")
            self.printed_roots.add(node)
        return self.parent[node]

    def _check_all_subtree_capacity(self):
        """全量子树容量校验（HEA论文Section 2.2核心约束：R-subtree需求≤Q）"""
        subtree_roots = set()
        r_subtree_count = 0
        for node in range(self.num_total_nodes):
            if self.included_nodes[node]:
                root = self._find_root(node)
                subtree_roots.add(root)
                if root != self.center_node and self.parent[root] == root:
                    r_subtree_count += 1
        # 校验每个R-subtree容量
        for root in subtree_roots:
            if self.subtree_demand[root] > self.capacity_Q + 1e-6:
                print(f"❌ R-subtree {root} 溢出：{self.subtree_demand[root]:.2f} > Q={self.capacity_Q}")
                return False
        print(f" 当前R-subtree数量：{r_subtree_count} | 所有子树合规（HEA Section 2.2）")
        return True

    def _get_valid_edges(self):
        """筛选有效边（HEA论文Section 2.2两种R-subtree边类型）"""
        valid_edges = []
        new_r_subtree_edge_count = 0
        for idx, (u, v) in enumerate(self.edges):
            is_u_included = self.included_nodes[u]
            is_v_included = self.included_nodes[v]
            edge_valid = False

            # 类型1：中心→未覆盖节点（创建新R-subtree，HEA Section 2.2）
            if (is_u_included and not is_v_included) and u == self.center_node:
                if self.node_demands[v] <= self.capacity_Q + 1e-6:
                    edge_valid = True
                    new_r_subtree_edge_count += 1
            elif (is_v_included and not is_u_included) and v == self.center_node:
                if self.node_demands[u] <= self.capacity_Q + 1e-6:
                    edge_valid = True
                    new_r_subtree_edge_count += 1
            
            # 类型2：非中心已包含→未覆盖节点（扩展R-subtree，HEA Section 2.2）
            elif (is_u_included != is_v_included) and (u != self.center_node and v != self.center_node):
                included_node = u if is_u_included else v
                new_node = v if is_u_included else u
                root_included = self._find_root(included_node)
                if self.subtree_demand[root_included] + self.node_demands[new_node] <= self.capacity_Q + 1e-6:
                    edge_valid = True
            
            # 避免环：仅不同子树的边有效（HEA论文Section 2.3无环约束）
            if edge_valid and self._find_root(u) != self._find_root(v):
                valid_edges.append(idx)
        
        print(f" 有效边：{len(valid_edges)}条 | 新R-subtree边：{new_r_subtree_edge_count}条 | 未覆盖：{len(self.uncovered_non_center)}个")
        return valid_edges

    def get_total_cost(self):
        """计算当前解总成本（HEA论文Section 2.1目标函数：最小化边权重和）"""
        total_cost = 0.0
        edge_weight_map = {tuple(sorted((u, v))): w for (u, v), w in zip(self.edges, self.edge_weights)}
        for u, v in self.selected_edges:
            key = tuple(sorted((u, v)))
            total_cost += edge_weight_map.get(key, 0.0)
        return total_cost

    def get_subtree_root(self, node):
        """查找节点所在子树的根节点（根节点的父节点是自身）"""
        # 追溯父节点直到找到根节点（parent[root] == root）
        current = node
        while self.parent[current] != current:
            current = self.parent[current]
        return current
    
    def step(self, edge_idx, steps):
        """执行边选择动作（强化高成本惩罚+优化奖励函数）"""
        u, v = self.edges[edge_idx]
        done = False
        reward = 0.0
        create_new_r_subtree = False
        new_node = None

        # 重置新子树标记（每次step开始时默认不是新子树）
        self.is_new_subtree = False

        # 1. 避免环：同一子树的边无效（HEA论文Section 2.3）
        root_u = self._find_root(u)
        root_v = self._find_root(v)
        if root_u == root_v:
            reward = -20.0  # 增强环惩罚
            return self.state, reward, done

        # 2. 执行R-subtree操作（HEA论文Section 2.2核心逻辑）
        is_u_included = self.included_nodes[u]
        is_v_included = self.included_nodes[v]

        # 情况A：创建新R-subtree（中心→未覆盖节点）
        if (is_u_included and not is_v_included) and u == self.center_node:
            new_node = v
            create_new_r_subtree = True
            self.is_new_subtree = True  # 标记为新子树
            self.included_nodes[new_node] = True
            self.uncovered_non_center.discard(new_node)
            self.subtree_demand[new_node] = self.node_demands[new_node]
            self.parent[new_node] = new_node
            self.selected_edges.append((u, v))
        elif (is_v_included and not is_u_included) and v == self.center_node:
            new_node = u
            create_new_r_subtree = True
            self.is_new_subtree = True  # 标记为新子树
            self.included_nodes[new_node] = True
            self.uncovered_non_center.discard(new_node)
            self.subtree_demand[new_node] = self.node_demands[new_node]
            self.parent[new_node] = new_node
            self.selected_edges.append((u, v))
        
        # 情况B：扩展现有R-subtree（非中心已包含→未覆盖节点）
        elif (is_u_included != is_v_included) and (u != self.center_node and v != self.center_node):
            new_node = v if is_u_included else u
            included_node = u if is_u_included else v
            root_included = self._find_root(included_node)
            if self.subtree_demand[root_included] + self.node_demands[new_node] <= self.capacity_Q + 1e-6:
                self.included_nodes[new_node] = True
                self.uncovered_non_center.discard(new_node)
                self.subtree_demand[root_included] += self.node_demands[new_node]
                self.parent[new_node] = root_included
                self.selected_edges.append((u, v))
            else:
                reward = -20.0  # 增强超容惩罚
                return self.state, reward, done
        
        # 情况C：无效边（如已覆盖→已覆盖）
        else:
            reward = -20.0
            return self.state, reward, done

        # 3. 容量校验（HEA论文Section 2.2可行性保障）
        if not self._check_all_subtree_capacity():
            done = True
            reward = -100.0  # 重罚超容解
            return self.state, reward, done

        # 4. 奖励函数设计（强化低成本引导+覆盖效率+抑制过多R-subtree）
        current_edge_weight = self.edge_weights[edge_idx]
        
        # 计算当前R-subtree数量（用于动态调整奖励）
        current_r_subtree_count = sum(1 for n in range(self.num_total_nodes) 
                                     if self._find_root(n) == n and n != self.center_node)
        
        if len(self.uncovered_non_center) == 0:
            # 终止状态：总成本越低，奖励越高，同时考虑R-subtree数量和贪心成本参考
            done = True
            total_cost = self.get_total_cost()
            # 强化总成本对奖励的影响（系数从50→100）
            cost_reward = 100.0 / (total_cost / 100 + 1e-6)  # 成本奖励归一化
            
            # 终止时根据R-subtree数量调整奖励，鼓励更少的子树
            subtree_count_reward = -5.0 * current_r_subtree_count
            
            # 新增：接近贪心成本的额外奖励（低于120%贪心成本）
            greedy_bonus = 0.0
            if total_cost <= 1.2 * self.greedy_cost:
                greedy_bonus = 50.0  # 额外奖励
                print(f"✅ 解成本优于贪心算法120%，额外奖励{greedy_bonus}")
            
            reward = 50.0 + cost_reward + subtree_count_reward + greedy_bonus  # 整合额外奖励
            
            print(f"可行解：{current_r_subtree_count}个R-subtree | 总代价：{total_cost:.2f} | 奖励：{reward:.2f}")
        else:
            # 中间状态：多维度奖励引导
            coverage_ratio = 1 - len(self.uncovered_non_center) / (self.num_total_nodes - 1)
            base_reward = 2.0 + 15.0 * coverage_ratio  # 覆盖进度奖励
            
            # 子树利用率奖励（鼓励充分利用容量，剩余越少奖励越高）
            if create_new_r_subtree:
                remaining_cap = self.capacity_Q - self.node_demands[new_node]
            else:
                root_included = self._find_root(included_node)
                remaining_cap = self.capacity_Q - self.subtree_demand[root_included]
            util_reward = (1 - remaining_cap / self.capacity_Q) * 8.0  # 提高权重，鼓励充分利用容量
            
            # 高成本边惩罚强化（额外惩罚从5.0提升至10.0）
            max_edge_cost = np.max(self.edge_weights) if self.edge_weights else 50.0
            cost_reward = (-current_edge_weight / max_edge_cost) * 25.0  # 基础惩罚权重提升
            high_cost_threshold = np.percentile(self.edge_weights, 70)  # 70%分位作为高成本阈值
            if current_edge_weight > high_cost_threshold:
                cost_reward -= 10.0  # 额外惩罚增强
            
            # 覆盖效率奖励（低成本覆盖新节点奖励更高）
            cover_efficiency_reward = 0.0
            if new_node is not None:
                cover_efficiency_reward = (1 - current_edge_weight / max_edge_cost) * 8.0  # 范围[0,8]
            
            # 优化：子树策略奖励 - 大幅抑制新创建，提高扩展奖励上限
            subtree_strategy_reward = 0.0
            if create_new_r_subtree:
                # 加重新R-subtree惩罚（从-5-2*count→-10-3*count）
                subtree_strategy_reward = -10.0 - 3.0 * current_r_subtree_count
            else:
                # 提升扩展奖励上限（从5+5*util→8+8*util）
                utilization = (self.subtree_demand[root_included] / self.capacity_Q) if self.capacity_Q > 0 else 0
                subtree_strategy_reward = 8.0 + 8.0 * utilization  # 利用率越高，奖励越多
            
            # 总奖励整合（增强策略相关项权重）
            reward = (base_reward + cost_reward * 2.0 + util_reward + 
                     cover_efficiency_reward + subtree_strategy_reward * 2.0)  # 扩展奖励系数提升
            
            # 精简日志
            if steps % 8 == 0:
                print(f"{'新建' if create_new_r_subtree else '扩展'}R-subtree：节点{new_node} | 边成本：{current_edge_weight:.2f} | "
                      f"子树数：{current_r_subtree_count} | 未覆盖：{len(self.uncovered_non_center)} | 奖励：{reward:.2f}")

        # 5. 更新S2V状态特征（包含新增的中心距离特征）
        included_feature = self.included_nodes.float().unsqueeze(1)
        subtree_demand_feature = self.subtree_demand.unsqueeze(1)
        node_degree = self.state[:, :1]
        node_demand = self.state[:, 1:2]
        center_dist_feature = self.center_dist  # 新增特征保持更新
        self.state = torch.cat([
            node_degree, 
            node_demand, 
            included_feature, 
            subtree_demand_feature,
            center_dist_feature
        ], dim=1)

        # 6. 死胡同处理
        valid_edges = self._get_valid_edges()
        if not done and len(valid_edges) == 0:
            done = True
            reward = -100.0
            print(f"⚠️ 死胡同：未覆盖{len(self.uncovered_non_center)}个节点，终止轮次")

        return self.state, reward, done