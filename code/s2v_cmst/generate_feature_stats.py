import os
import pickle
import numpy as np
from data_loader import load_graph_data

def generate_feature_stats(train_graphs_path, save_path):
    """
    生成CMST特征统计信息（节点度、需求的均值和标准差）
    :param train_graphs_path: 训练图数据路径
    :param save_path: 统计信息保存路径
    """
    # 加载训练图
    graphs = load_graph_data(train_graphs_path)
    if not graphs:
        raise ValueError(f"❌ 未加载到训练图，请检查路径：{train_graphs_path}")
    
    # 收集所有节点的度和需求
    all_degrees = []
    all_demands = []
    for g in graphs:
        # 节点度（node_features[:, 0]）
        degrees = g["node_features"][:, 0]
        # 节点需求（node_features[:, 1]）
        demands = g["node_features"][:, 1]
        # 过滤中心节点（需求为0）的需求（避免影响统计）
        non_center_demands = demands[demands > 1e-6]  # 中心节点需求为0，过滤掉
        # 累加数据
        all_degrees.extend(degrees.tolist())
        all_demands.extend(non_center_demands.tolist())
    
    # 计算均值和标准差
    degree_mean = np.mean(all_degrees)
    degree_std = np.std(all_degrees)
    demand_mean = np.mean(all_demands)
    demand_std = np.std(all_demands)
    
    # 保存统计信息
    stats = {
        "degree_mean": degree_mean,
        "degree_std": degree_std,
        "demand_mean": demand_mean,
        "demand_std": demand_std
    }
    with open(save_path, 'wb') as f:
        pickle.dump(stats, f)
    print(f"✅ 特征统计信息生成完成！保存至：{save_path}")
    print(f"📊 统计结果：")
    print(f"   - 节点度：均值={degree_mean:.2f}，标准差={degree_std:.2f}")
    print(f"   - 节点需求：均值={demand_mean:.2f}，标准差={demand_std:.2f}")

if __name__ == "__main__":
    # 配置路径（与train_cmst.py的训练图路径一致）
    TRAIN_GRAPHS_PATH = "C:/GNN/data/cmst/gtype-barabasi_albert-nrange-20-30-Q-20-n_graph-150-m-4.pkl"
    SAVE_STATS_PATH = "C:/GNN/data/cmst/cmst_feature_stats.pkl"
    
    # 确保保存目录存在
    os.makedirs(os.path.dirname(SAVE_STATS_PATH), exist_ok=True)
    
    # 生成统计信息
    generate_feature_stats(TRAIN_GRAPHS_PATH, SAVE_STATS_PATH)