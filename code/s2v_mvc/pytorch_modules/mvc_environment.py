import torch
from torch_geometric.data import Data

class MVCEvironment:
    def __init__(self, graph: Data):
        """初始化MVC环境，对齐论文核心设计：无向图唯一边提取+节点-边关联预计算"""
        self.graph = graph
        self.num_nodes = graph.num_nodes
        self.edge_index = graph.edge_index  # [2, 2E]（无向图双向存储）
        
        # 1. 提取唯一无向边（避免重复计算，论文中MVC的边定义）
        self.unique_edges = []
        self.edge_to_idx = {}
        for u, v in self.edge_index.T.numpy():
            edge = tuple(sorted((u, v)))  # 标准化边（u<=v）确保唯一性
            if edge not in self.edge_to_idx:
                self.edge_to_idx[edge] = len(self.unique_edges)
                self.unique_edges.append(edge)
        self.num_unique_edges = len(self.unique_edges)
        
        # 2. 预计算节点-边关联（加速覆盖检测，论文中S2V需高效邻域信息）
        self.node_edges = [[] for _ in range(self.num_nodes)]  # 节点→关联边索引
        for edge_idx, (u, v) in enumerate(self.unique_edges):
            self.node_edges[u].append(edge_idx)
            self.node_edges[v].append(edge_idx)
        
        # 3. 初始化核心状态（部分解+节点度，论文中S2V的输入基础）
        self.selected_nodes = torch.zeros(self.num_nodes, dtype=torch.bool)  # 选中节点S
        self.covered_edges = torch.zeros(self.num_unique_edges, dtype=torch.bool)  # 已覆盖边
        # 计算节点度（补全孤立节点，避免维度不匹配）
        self.node_degree = torch.bincount(self.edge_index[0]).float().unsqueeze(1)
        if self.node_degree.shape[0] < self.num_nodes:
            pad = torch.zeros((self.num_nodes - self.node_degree.shape[0], 1), dtype=torch.float32)
            self.node_degree = torch.cat([self.node_degree, pad], dim=0)

    def reset(self):
        """重置到空解状态（论文中“增量构建解”的起始点）"""
        self.selected_nodes = torch.zeros(self.num_nodes, dtype=torch.bool)
        self.covered_edges = torch.zeros(self.num_unique_edges, dtype=torch.bool)
        return self.get_state()

    def get_state(self):
        """提取S2V输入特征（论文3.2节：[N, 2]，仅保留核心特征）"""
        selected_feature = self.selected_nodes.float().unsqueeze(1)  # [N, 1]：部分解状态
        return torch.cat([self.node_degree, selected_feature], dim=1)  # [N, 2]：度+选中状态

    def step(self, action: int):
        """
        执行动作（选节点），核心优化：
        1. 覆盖集惩罚从0.018微调至0.02（平衡最小化与完全覆盖）
        2. 保持完成奖励动态化（区分覆盖集质量）
        3. 维持正奖励与惩罚的平衡，避免模型策略偏移
        """
        # 1. 重复选择惩罚（无效动作，轻罚避免模型畏缩）
        if self.selected_nodes[action]:
            return self.get_state(), -2.0, False
        
        # 2. 更新部分解状态
        self.selected_nodes[action] = True
        new_covered = 0
        # 计算新覆盖边数（核心正奖励来源）
        for edge_idx in self.node_edges[action]:
            if not self.covered_edges[edge_idx]:
                self.covered_edges[edge_idx] = True
                new_covered += 1
        
        # 3. 奖励计算（严格关联MVC双目标：完全覆盖+最小化）
        cover_size = self.selected_nodes.sum().item()
        reward = 0.0
        
        # 3.1 正奖励：新覆盖边数（鼓励覆盖进度）
        reward += 3.0 * new_covered
        
        # 3.2 覆盖集惩罚：从0.018微调至0.02（核心修改点）
        # 轻微增强惩罚，促使模型减少冗余选择，但不影响覆盖积极性
        reward -= 0.12 * cover_size
        
        # 3.3 动态完成奖励（根据覆盖集大小区分奖励，强化最小化）
        done = self.covered_edges.all().item()
        if done:
            ideal_cover = max(5, self.num_nodes // 2 - 3)  # 20-30节点理想覆盖集约8-12
            if cover_size <= ideal_cover:
                reward += 50.0  # 优秀解（不变）
            elif cover_size <= ideal_cover + 2:
                reward += 20.0  # 良好解（原30.0，降低以区分优秀解）
            else:
                reward += 5.0   # 合格解（原10.0，降低以抑制冗余选择）
        
        return self.get_state(), reward, done

    def get_metrics(self):
        """返回论文5.1节评估指标（便于与传统贪心对比）"""
        covered_ratio = self.covered_edges.sum().item() / self.num_unique_edges
        return {
            "covered_ratio": covered_ratio,
            "selected_size": self.selected_nodes.sum().item(),
            "is_fully_covered": self.covered_edges.all().item(),
            "remaining_edges": self.num_unique_edges - self.covered_edges.sum().item()
        }

    def debug(self):
        """论文5.5节“策略可解释性”调试信息"""
        return {
            "selected_nodes": torch.where(self.selected_nodes)[0].tolist(),
            "uncovered_edges": [self.unique_edges[i] for i in range(self.num_unique_edges) if not self.covered_edges[i]],
            "node_degree": self.node_degree.squeeze().tolist()
        }
