'''
import os  
import pickle  # 解决pickle未定义，用于加载特征统计文件
import random
import torch
import numpy as np
from torch_geometric.data import Data
from baseline_cmst import cmst_greedy  # 贪心算法用于奖励计算

class CMSTEnvironment:
    def __init__(self, cmst_graph):
        """初始化CMST环境（对齐HEA论文Section 2.2与机器学习论文Section 3.2）"""
        # 1. HEA-CMST核心参数（HEA论文Section 2.1 CMST定义）
        self.cmst_graph = cmst_graph
        self.num_total_nodes = cmst_graph["num_nodes"]
        self.center_node = cmst_graph["center_node"]  # 固定为0（CMST标准定义）
        self.capacity_Q = cmst_graph["capacity_Q"]    # R-subtree容量上限（HEA论文Section 2.2）
        self.node_demands = cmst_graph["node_features"][:, 1]  # 非中心节点需求（HEA论文Section 2.1）
        self.edge_weights = cmst_graph.get("edge_weights", [1.0]*len(cmst_graph["edges"]))  # 边权重
        
        # 2. 局部搜索统计（HEA论文Section 2.6跟踪指标：调用次数、成本降低量）
        self.local_search_count = 0
        self.total_cost_reduction = 0.0
        
        # 3. 边标准化与去重（HEA论文Section 2.4交叉算子要求无重复边）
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
        
        # 4. 邻接表（机器学习论文Section 3.1 Structure2Vec要求输入图拓扑）
        self.adj_list = [[] for _ in range(self.num_total_nodes)]
        for u, v in self.edges:
            self.adj_list[u].append(v)
            self.adj_list[v].append(u)
        
        # 加载特征归一化统计（机器学习论文Section 3.2特征预处理要求）
        self.feature_stats = None
        stats_path = "C:/GNN/data/cmst/cmst_feature_stats.pkl"
        if os.path.exists(stats_path):
            with open(stats_path, 'rb') as f:
                self.feature_stats = pickle.load(f)
            print(f"加载特征统计信息：{stats_path}")
        
        # 5. 初始状态重置（HEA论文Section 2.3解构造起点：仅中心节点被包含）
        self.reset()

    def reset(self):
        """重置环境（HEA初始状态 + 机器学习论文S2V 4维归一化特征）"""
        self.printed_roots = set()  # 避免跨轮次重复打印R-subtree根
        
        # 节点覆盖状态（HEA论文Section 2.2初始约束）
        self.included_nodes = torch.zeros(self.num_total_nodes, dtype=torch.bool)
        self.included_nodes[self.center_node] = True
        
        # 子树需求与并查集（HEA论文R-subtree管理核心）
        self.subtree_demand = torch.zeros(self.num_total_nodes, dtype=torch.float32)
        self.subtree_demand[self.center_node] = self.node_demands[self.center_node]  # 中心需求为0
        self.parent = list(range(self.num_total_nodes))  # 并查集路径压缩初始化
        
        # 解构造辅助变量
        self.selected_edges = []  # 已选中边（CMST解的核心）
        self.uncovered_non_center = set(range(self.num_total_nodes)) - {self.center_node}
        
        # S2V输入特征（机器学习论文Section 3.2：4维节点特征）
        # 1. 节点度（归一化）
        node_degree = torch.tensor(self.cmst_graph["node_features"][:, 0], dtype=torch.float32)
        if self.feature_stats and "degree_mean" in self.feature_stats:
            node_degree = (node_degree - self.feature_stats["degree_mean"]) / self.feature_stats["degree_std"]
        node_degree = node_degree.unsqueeze(1)
        
        # 2. 节点需求（归一化）
        node_demand = torch.tensor(self.node_demands, dtype=torch.float32)
        if self.feature_stats and "demand_mean" in self.feature_stats:
            node_demand = (node_demand - self.feature_stats["demand_mean"]) / self.feature_stats["demand_std"]
        node_demand = node_demand.unsqueeze(1)
        
        # 3. 覆盖状态 + 4. 子树需求（无需归一化）
        included_feature = self.included_nodes.float().unsqueeze(1)
        subtree_demand_feature = self.subtree_demand.unsqueeze(1)
        
        self.state = torch.cat([node_degree, node_demand, included_feature, subtree_demand_feature], dim=1)
        return self.state

    def _find_root(self, node):
        """并查集找根（带路径压缩，HEA论文Section 2.6.1 R-subtree定位）"""
        if self.parent[node] != node:
            self.parent[node] = self._find_root(self.parent[node])  # 路径压缩优化
        # 首次创建R-subtree时打印根节点（HEA论文进度跟踪）
        if (node != self.center_node 
            and self.parent[node] == node 
            and self.included_nodes[node] 
            and node not in self.printed_roots):
            print(f"新R-subtree根节点：{node} | 需求：{self.subtree_demand[node]:.2f}")
            self.printed_roots.add(node)
        return self.parent[node]

    def _check_all_subtree_capacity(self):
        """全量子树容量校验（HEA论文Section 2.2核心约束：R-subtree需求≤Q）"""
        subtree_roots = set()
        r_subtree_count = 0  # 统计R-subtree数量（HEA论文定义：非中心根节点）
        
        # 收集所有已覆盖节点的根
        for node in range(self.num_total_nodes):
            if self.included_nodes[node]:
                root = self._find_root(node)
                subtree_roots.add(root)
                if root != self.center_node and self.parent[root] == root:
                    r_subtree_count += 1
        
        # 校验容量约束（浮点容差避免精度误判）
        for root in subtree_roots:
            if self.subtree_demand[root] > self.capacity_Q + 1e-6:
                print(f"R-subtree {root} 容量溢出：{self.subtree_demand[root]:.2f} > Q={self.capacity_Q}")
                return False
        
        # 精简日志（机器学习论文性能优化：避免冗余输出）
        print(f"🔍 当前R-subtree数量：{r_subtree_count} | 所有子树合规")
        return True

    def _get_valid_edges(self):
        """筛选3类有效边（完全对齐HEA论文Section 2.6.1 N1~N4算子）"""
        valid_edges = []
        new_r_subtree_edge_count = 0  # 扩展类-新R-subtree边数
        adjust_edge_count = 0         # 调整类-跨子树边数
        join_edge_count = 0           # 合并类-根节点边数

        # -------------------------- 1. 扩展类边（已覆盖→未覆盖，HEA论文N1/N2基础）--------------------------
        for idx, (u, v) in enumerate(self.edges):
            is_u_included = self.included_nodes[u]
            is_v_included = self.included_nodes[v]
            edge_valid = False

            # 类型1：中心→未覆盖节点（创建新R-subtree）
            if (is_u_included and not is_v_included) and u == self.center_node:
                if self.node_demands[v] <= self.capacity_Q + 1e-6:
                    edge_valid = True
                    new_r_subtree_edge_count += 1
            elif (is_v_included and not is_u_included) and v == self.center_node:
                if self.node_demands[u] <= self.capacity_Q + 1e-6:
                    edge_valid = True
                    new_r_subtree_edge_count += 1

            # 类型2：非中心已覆盖→未覆盖节点（扩展现有R-subtree）
            elif (is_u_included != is_v_included) and (u != self.center_node and v != self.center_node):
                included_node = u if is_u_included else v
                new_node = v if is_u_included else u
                root_included = self._find_root(included_node)
                if self.subtree_demand[root_included] + self.node_demands[new_node] <= self.capacity_Q + 1e-6:
                    edge_valid = True

            # 避免环（扩展类边基础约束）
            if edge_valid and self._find_root(u) != self._find_root(v):
                valid_edges.append(idx)

        # -------------------------- 2. 调整类边（已覆盖→已覆盖，HEA论文N2/N3算子）--------------------------
        for idx, (u, v) in enumerate(self.edges):
            is_u_included = self.included_nodes[u]
            is_v_included = self.included_nodes[v]
            edge_valid = False

            # 前提1：两端均已覆盖（调整类边核心特征）
            if is_u_included and is_v_included:
                root_u = self._find_root(u)
                root_v = self._find_root(v)
                # 前提2：跨不同子树（无环）
                if root_u != root_v:
                    # 场景A：u从root_u移到root_v（容量合规）
                    valid_a = (self.subtree_demand[root_u] - self.node_demands[u] >= -1e-6 
                               and self.subtree_demand[root_v] + self.node_demands[u] <= self.capacity_Q + 1e-6)
                    # 场景B：v从root_v移到root_u（容量合规）
                    valid_b = (self.subtree_demand[root_v] - self.node_demands[v] >= -1e-6 
                               and self.subtree_demand[root_u] + self.node_demands[v] <= self.capacity_Q + 1e-6)
                    if valid_a or valid_b:
                        edge_valid = True
                        adjust_edge_count += 1

            if edge_valid:
                valid_edges.append(idx)

        # -------------------------- 3. 合并类边（R-subtree根→根，HEA论文N4算子）--------------------------
        # 收集R-subtree根节点（HEA论文定义：非中心、自身为根、已覆盖）
        r_subtree_roots = []
        for node in range(self.num_total_nodes):
            if node != self.center_node and self.included_nodes[node] and self._find_root(node) == node:
                r_subtree_roots.append(node)
        
        # 筛选“根-根边+合并后容量合规”
        for idx, (u, v) in enumerate(self.edges):
            if u in r_subtree_roots and v in r_subtree_roots:
                root_u = self._find_root(u)
                root_v = self._find_root(v)
                if root_u != root_v:
                    total_demand = self.subtree_demand[root_u] + self.subtree_demand[root_v]
                    if total_demand <= self.capacity_Q + 1e-6:
                        edge_valid = True
                        join_edge_count += 1
                        valid_edges.append(idx)

        # 日志：三类边统计（HEA论文进度跟踪需求）
        print(f"有效边总数: {len(valid_edges)} | "
              f"扩展类（新R-subtree）: {new_r_subtree_edge_count} | "
              f"调整类（跨子树）: {adjust_edge_count} | "
              f"合并类（根合并）: {join_edge_count} | "
              f"未覆盖节点: {len(self.uncovered_non_center)}")
        return valid_edges

    def get_total_cost(self):
        """计算总代价（HEA论文Section 2.1 CMST核心目标：最小化总边成本）"""
        edge_weight_map = {tuple(sorted((u, v))): w for (u, v), w in zip(self.edges, self.edge_weights)}
        total_cost = 0.0
        for u, v in self.selected_edges:
            total_cost += edge_weight_map.get(tuple(sorted((u, v))), 0.0)  # 避免KeyError
        return total_cost

    def step(self, edge_idx, steps):
        """执行动作（HEA R-subtree操作 + 机器学习论文S2V状态更新 + 奖励优化）"""
        u, v = self.edges[edge_idx]
        done = False
        reward = 0.0
        create_new_r_subtree = False
        new_node = None

        # 1. 提前校验环（机器学习论文性能优化：避免重复调用_find_root）
        root_u = self._find_root(u)
        root_v = self._find_root(v)
        if root_u == root_v:
            reward = -10.0  # 环边惩罚（HEA论文无环约束）
            return self.state, reward, done

        # 2. 执行R-subtree操作（分三类边处理，完全对齐HEA论文）
        is_u_included = self.included_nodes[u]
        is_v_included = self.included_nodes[v]

        # -------------------------- 情况1：扩展类边（已覆盖→未覆盖）--------------------------
        if is_u_included != is_v_included:
            # 子情况1.1：中心→未覆盖节点（创建新R-subtree）
            if (is_u_included and u == self.center_node) or (is_v_included and v == self.center_node):
                new_node = v if (is_u_included and u == self.center_node) else u
                create_new_r_subtree = True
                # 更新状态
                self.included_nodes[new_node] = True
                self.uncovered_non_center.discard(new_node)
                self.subtree_demand[new_node] = self.node_demands[new_node]
                self.parent[new_node] = new_node
                self.selected_edges.append((u, v))
            
            # 子情况1.2：非中心已覆盖→未覆盖节点（扩展R-subtree）
            elif u != self.center_node and v != self.center_node:
                new_node = v if is_u_included else u
                included_node = u if is_u_included else v
                root_included = self._find_root(included_node)
                # 校验容量
                if self.subtree_demand[root_included] + self.node_demands[new_node] <= self.capacity_Q + 1e-6:
                    self.included_nodes[new_node] = True
                    self.uncovered_non_center.discard(new_node)
                    self.subtree_demand[root_included] += self.node_demands[new_node]
                    self.parent[new_node] = root_included
                    self.selected_edges.append((u, v))
                else:
                    reward = -10.0  # 超容惩罚
                    return self.state, reward, done
        
        # -------------------------- 情况2：调整类边（已覆盖→已覆盖，跨子树）--------------------------
        elif is_u_included and is_v_included:
            root_u = self._find_root(u)
            root_v = self._find_root(v)
            # 场景A：u移到root_v
            if (self.subtree_demand[root_u] - self.node_demands[u] >= -1e-6 
                and self.subtree_demand[root_v] + self.node_demands[u] <= self.capacity_Q + 1e-6):
                self.subtree_demand[root_u] -= self.node_demands[u]
                self.subtree_demand[root_v] += self.node_demands[u]
                self.parent[u] = root_v
                self.selected_edges.append((u, v))
                reward = 5.0  # 调整奖励：鼓励容量平衡（HEA论文优化目标）
                print(f"✅ 调整R-subtree：节点{u}从{root_u}移到{root_v} | 奖励: {reward:.2f}")
            
            # 场景B：v移到root_u
            elif (self.subtree_demand[root_v] - self.node_demands[v] >= -1e-6 
                  and self.subtree_demand[root_u] + self.node_demands[v] <= self.capacity_Q + 1e-6):
                self.subtree_demand[root_v] -= self.node_demands[v]
                self.subtree_demand[root_u] += self.node_demands[v]
                self.parent[v] = root_u
                self.selected_edges.append((u, v))
                reward = 5.0
                print(f"✅ 调整R-subtree：节点{v}从{root_v}移到{root_u} | 奖励: {reward:.2f}")
            
            else:
                reward = -10.0  # 调整后超容惩罚
                return self.state, reward, done
        
        # -------------------------- 情况3：合并类边（R-subtree根→根）--------------------------
        else:
            r_subtree_roots = [n for n in range(self.num_total_nodes) if n != self.center_node and self.included_nodes[n] and self._find_root(n) == n]
            if u in r_subtree_roots and v in r_subtree_roots:
                root_u = self._find_root(u)
                root_v = self._find_root(v)
                total_demand = self.subtree_demand[root_u] + self.subtree_demand[root_v]
                if total_demand <= self.capacity_Q + 1e-6:
                    # 查找根到中心的边成本（HEA论文N4算子：保留低成本边）
                    cost_u_center = float('inf')
                    cost_v_center = float('inf')
                    for idx_e, (a, b) in enumerate(self.edges):
                        if (a == self.center_node and b == root_u) or (a == root_u and b == self.center_node):
                            cost_u_center = self.edge_weights[idx_e]
                        if (a == self.center_node and b == root_v) or (a == root_v and b == self.center_node):
                            cost_v_center = self.edge_weights[idx_e]
                    # 合并逻辑：保留低成本边的根
                    if cost_u_center <= cost_v_center:
                        self.subtree_demand[root_u] = total_demand
                        self.parent[root_v] = root_u
                        self.selected_edges = [(a, b) for (a, b) in self.selected_edges if not ((a == self.center_node and b == root_v) or (a == root_v and b == self.center_node))]
                    else:
                        self.subtree_demand[root_v] = total_demand
                        self.parent[root_u] = root_v
                        self.selected_edges = [(a, b) for (a, b) in self.selected_edges if not ((a == self.center_node and b == root_u) or (a == root_u and b == self.center_node))]
                    self.selected_edges.append((u, v))
                    reward = 8.0  # 合并奖励：鼓励减少子树数量（HEA论文降成本目标）
                    print(f"✅ 合并R-subtree：根{root_u}与{root_v}合并 | 奖励: {reward:.2f}")
                else:
                    reward = -10.0  # 合并后超容惩罚
                    return self.state, reward, done
        
        # 3. 全量子树容量校验（HEA论文可行性最后保障）
        if not self._check_all_subtree_capacity():
            done = True
            reward = -50.0  # 超容重罚
            return self.state, reward, done

        # 4. 奖励计算（融合HEA目标与机器学习论文稠密奖励）
        current_edge_weight = self.edge_weights[edge_idx]
        if len(self.uncovered_non_center) == 0:
            # 终止状态：总代价越低奖励越高（HEA最小成本目标）
            done = True
            total_cost = self.get_total_cost()
            greedy_cost = cmst_greedy(self.cmst_graph)
            cost_reward = max(0.0, 1.0 - total_cost / greedy_cost) * 20.0  # 归一化到[0,20]
            reward = 90.0 + cost_reward  # 基础可行奖励+成本奖励
            r_subtree_count = sum(1 for n in range(self.num_total_nodes) if self._find_root(n) == n and n != self.center_node)
            print(f"🎉 可行解：创建{r_subtree_count}个R-subtree | 总代价：{total_cost:.2f} | 最终奖励：{reward:.2f}")
        else:
            # 中间状态：多维度引导（覆盖进度+低成本+子树利用率）
            if not (is_u_included and is_v_included) and not (u in r_subtree_roots and v in r_subtree_roots):
                # 仅扩展类边计算进度/利用率奖励（调整/合并类已单独奖励）
                coverage_ratio = 1 - len(self.uncovered_non_center) / (self.num_total_nodes - 1)
                base_reward = 1.0 + 10.0 * coverage_ratio  # 覆盖进度奖励
                cost_reward = max(0.0, (10.0 - current_edge_weight) / 10.0)  # 低成本边奖励
                # 子树利用率奖励（避免过早满容）
                if create_new_r_subtree:
                    remaining_cap = self.capacity_Q - self.node_demands[new_node]
                else:
                    root_included = self._find_root(included_node)
                    remaining_cap = self.capacity_Q - self.subtree_demand[root_included]
                util_reward = remaining_cap / self.capacity_Q
                reward += base_reward + cost_reward + util_reward
                # 精简日志：每5步打印一次
                if steps % 5 == 0:
                    print(f"✅ {'新建' if create_new_r_subtree else '扩展'}R-subtree：覆盖节点{new_node} | 边成本：{current_edge_weight:.2f} | 剩余未覆盖: {len(self.uncovered_non_center)} | 奖励: {reward:.2f}")

        # 5. 更新S2V状态特征（机器学习论文Section 3.2：实时反映子树变化）
        included_feature = self.included_nodes.float().unsqueeze(1)
        subtree_demand_feature = self.subtree_demand.unsqueeze(1)
        node_degree = self.state[:, :1]  # 已归一化，无需重算
        node_demand = self.state[:, 1:2]  # 已归一化
        self.state = torch.cat([node_degree, node_demand, included_feature, subtree_demand_feature], dim=1)

        # 6. 局部搜索触发（HEA论文Section 2.6：中期+后期优化，修复原return后无效问题）
        if (len(self.uncovered_non_center) <=20 and len(self.uncovered_non_center)>=10 and steps%6==0 and len(self.selected_edges)>5) or \
           (len(self.uncovered_non_center) <10 and steps%4==0 and len(self.selected_edges)>5):
            self.local_search(max_iter=6)  # max_iter=6（HEA论文局部搜索深度）

        # 7. 死胡同处理（HEA论文失败策略：无有效边则终止）
        valid_edges = self._get_valid_edges()
        if not done and len(valid_edges) == 0:
            done = True
            reward = -50.0
            print(f"⚠️ 死胡同：未覆盖节点{len(self.uncovered_non_center)}，无有效边可用")

        return self.state, reward, done

    # -------------------------- 局部搜索算子（完全对齐HEA论文Section 2.6.1 N1~N4）--------------------------
    def _swap_vertex(self, u, v):
        """算子1：Swap-vertex（HEA论文N1算子：交换不同R-subtree节点）"""
        root_u = self._find_root(u)
        root_v = self._find_root(v)
        # 校验前提：不同子树、非中心节点
        if root_u == root_v or u == self.center_node or v == self.center_node:
            return False
        # 校验交换后容量
        new_demand_u = self.subtree_demand[root_u] - self.node_demands[u] + self.node_demands[v]
        new_demand_v = self.subtree_demand[root_v] - self.node_demands[v] + self.node_demands[u]
        if new_demand_u > self.capacity_Q + 1e-6 or new_demand_v > self.capacity_Q + 1e-6:
            return False
        # 执行交换
        self.subtree_demand[root_u] = new_demand_u
        self.subtree_demand[root_v] = new_demand_v
        self.parent[u] = root_v
        self.parent[v] = root_u
        # 更新选中边
        self.selected_edges = [(a, b) for (a, b) in self.selected_edges if (a != u or b != root_u) and (a != v or b != root_v)]
        self.selected_edges.append((u, root_v))
        self.selected_edges.append((v, root_u))
        return True

    def _reallocate_subtree(self, subtree_root, target_root):
        """算子2：Reallocate-subtree（HEA论文N3算子：子树分配到目标R-subtree）"""
        # 校验前提：不同子树、子树非中心
        if subtree_root == target_root or subtree_root == self.center_node:
            return False
        # 校验合并后容量
        total_demand = self.subtree_demand[subtree_root] + self.subtree_demand[target_root]
        if total_demand > self.capacity_Q + 1e-6:
            return False
        # 执行分配
        self.subtree_demand[target_root] = total_demand
        self.parent[subtree_root] = target_root
        # 更新选中边（移除原中心边，添加子树间边）
        self.selected_edges = [(a, b) for (a, b) in self.selected_edges if not ((a == subtree_root and b == self.center_node) or (a == self.center_node and b == subtree_root))]
        self.selected_edges.append((subtree_root, target_root))
        return True

    def _join_subtrees(self, root1, root2):
        """算子3：Join-subtrees（HEA论文N4算子：合并两个R-subtree，修复KeyError）"""
        # 基础校验
        if root1 == self.center_node or root2 == self.center_node or root1 == root2:
            return False
        total_demand = self.subtree_demand[root1] + self.subtree_demand[root2]
        if total_demand > self.capacity_Q + 1e-6:
            return False
        # 查找根到中心的边成本（增加存在性校验，避免KeyError）
        center_edge_cost = {root1: float('inf'), root2: float('inf')}
        for idx, (u, v) in enumerate(self.edges):
            if (u == self.center_node and v == root1) or (u == root1 and v == self.center_node):
                center_edge_cost[root1] = self.edge_weights[idx]
            if (u == self.center_node and v == root2) or (u == root2 and v == self.center_node):
                center_edge_cost[root2] = self.edge_weights[idx]
        # 保留低成本边的根
        if center_edge_cost[root1] <= center_edge_cost[root2]:
            self.subtree_demand[root1] = total_demand
            self.parent[root2] = root1
            self.selected_edges = [(a, b) for (a, b) in self.selected_edges if not ((a == self.center_node and b == root2) or (a == root2 and b == self.center_node))]
        else:
            self.subtree_demand[root2] = total_demand
            self.parent[root1] = root2
            self.selected_edges = [(a, b) for (a, b) in self.selected_edges if not ((a == self.center_node and b == root1) or (a == root1 and b == self.center_node))]
        return True

    def local_search(self, max_iter=6):
        """局部搜索主函数（HEA论文Section 2.6：动态算子权重+早停）"""
        initial_cost = self.get_total_cost()
        self.local_search_count += 1
        optimized_cost = initial_cost
        no_improve_count = 0  # 连续无优化计数（早停逻辑）

        for _ in range(max_iter):
            # 动态算子权重（基于当前子树状态，HEA论文搜索策略优化）
            subtree_roots = [n for n in range(self.num_total_nodes) if self._find_root(n) == n and n != self.center_node]
            subtree_count = len(subtree_roots)
            demand_vars = np.var([self.subtree_demand[r].item() for r in subtree_roots]) if subtree_count > 1 else 0.0
            # 权重策略：子树多→优先合并，需求不均→优先交换
            if subtree_count >= 10:
                weights = [0.1, 0.3, 0.6]  # join权重60%
            elif demand_vars > 5.0:
                weights = [0.4, 0.4, 0.2]  # swap权重40%
            else:
                weights = [0.2, 0.5, 0.3]  # 默认权重

            # 选择算子并执行
            operator_choice = random.choices(["swap", "reallocate_subtree", "join_subtrees"], weights=weights, k=1)[0]
            temp_parent = self.parent.copy()
            temp_subtree_demand = self.subtree_demand.clone()
            temp_selected_edges = self.selected_edges.copy()
            success = False

            if operator_choice == "swap" and len(subtree_roots) >= 2:
                non_center_nodes = [n for n in range(self.num_total_nodes) if n != self.center_node]
                if len(non_center_nodes) >= 2:
                    u, v = random.sample(non_center_nodes, 2)
                    success = self._swap_vertex(u, v)
            elif operator_choice == "reallocate_subtree" and len(subtree_roots) >= 2:
                s_root, t_root = random.sample(subtree_roots, 2)
                success = self._reallocate_subtree(s_root, t_root)
            elif operator_choice == "join_subtrees" and len(subtree_roots) >= 2:
                r1, r2 = random.sample(subtree_roots, 2)
                success = self._join_subtrees(r1, r2)

            # 校验优化效果（仅保留成本降低的修改）
            current_cost = self.get_total_cost()
            if success and current_cost < optimized_cost - 1e-6:
                optimized_cost = current_cost
                no_improve_count = 0
            else:
                # 回滚无效修改
                self.parent = temp_parent
                self.subtree_demand = temp_subtree_demand
                self.selected_edges = temp_selected_edges
                no_improve_count += 1
                if no_improve_count >= 2:  # 连续2次无优化→早停
                    break

        # 统计成本降低（HEA论文优化效果评估）
        actual_reduction = initial_cost - optimized_cost
        if actual_reduction > 1e-6:
            self.total_cost_reduction += actual_reduction
            print(f"🔧 局部搜索优化：成本从{initial_cost:.2f}降至{optimized_cost:.2f}（降低{actual_reduction/initial_cost:.1%}）")
        else:
            print(f"🔧 局部搜索未优化：成本维持{initial_cost:.2f}")

        return optimized_cost
'''