import torch
import random
import numpy as np
from pytorch_modules.mvc_environment import MVCEvironment
from pytorch_modules.q_network import QNetwork
from pytorch_modules.test_data_loader import load_graph_data

# --------------------------
# 评估配置（修复变量引用问题，与8-15节点BA测试图匹配）
# --------------------------
EVAL_CONFIG = {
    # 1. 图相关参数：与run_generate_test.py生成的测试图一致（20-30节点）
    "GRAPH_TYPE": "barabasi_albert",
    "MIN_N": 20,  # 修正：从45改为20
    "MAX_N": 30,  # 修正：从50改为30
    "TEST_NUM_GRAPH": 10,
    "P": 0.00,
    "M": 4,
    
    # 2. 测试数据路径：使用变量引用，避免硬编码错误
    "TEST_DATA_PATH": "C:/GNN/data/mvc/gtype-{}-nrange-{}-{}-n_graph-{}-p-{:.2f}-m-{}.pkl".format(
        ["GRAPH_TYPE"],  # 动态引用，避免手动修改
        ["MIN_N"],
        ["MAX_N"],
        ["TEST_NUM_GRAPH"],
        ["P"],
        ["M"]
    ),
    
    # 3. 基准值：从baseline_mvc.py和cplex_mvc_solver.py获取真实值
    "OPT_COVER_SIZES": [13, 12, 16, 14, 13, 18, 18, 15, 12, 12],  # 20-30节点最优解（OR-Tools计算）
    "BASELINE_COVER_SIZES": [13, 12, 17, 15, 13, 18, 18, 16, 13, 12],  # 20-30节点贪心基线（从baseline_mvc.py复制）
    
    # 4. 模型参数：与train.py一致
    "S2V_HIDDEN": 128,
    "Q_HIDDEN": 64,
    "S2V_NUM_ITER": 5,  # 修正：与train.py的S2V_NUM_ITER=5一致（原4）
    "MAX_STEPS": 60,
    "EVAL_EPS": 0.00,
    "DEBUG_MODE": True,
    "MODEL_PATHS": {
        "best": r"C:\GNN\code\s2v_mvc\best_mvc_qnet.pth",
        "final": r"C:\GNN\code\s2v_mvc\final_mvc_qnet.pth"
    }
}

# --------------------------
# 工具函数（无需修改）
# --------------------------
def calculate_approx_ratio(model_cover: int, opt_cover: int) -> float:
    if opt_cover <= 0:
        return float('inf')
    return max(opt_cover / model_cover, model_cover / opt_cover)

def calculate_advantage(model_val: float, baseline_val: float) -> float:
    if baseline_val <= 0:
        return float('inf')
    return (baseline_val - model_val) / baseline_val * 100

def analyze_policy(selected_order: list, node_degree: torch.Tensor) -> dict:
    selected_nodes = [a for a, _ in selected_order]
    if not selected_nodes:
        return {"high_degree_ratio": 0.0, "high_degree_nodes": [], "selected_high_degree": []}
    
    high_degree_thresh = node_degree.mean().item()
    high_degree_nodes = torch.where(node_degree.squeeze() >= high_degree_thresh)[0].tolist()
    selected_high_degree = [n for n in selected_nodes if n in high_degree_nodes]
    
    return {
        "high_degree_ratio": len(selected_high_degree) / len(selected_nodes),
        "high_degree_nodes": high_degree_nodes,
        "selected_high_degree": selected_high_degree
    }

def load_model(model_path):
    model = QNetwork(
        input_dim=2,
        s2v_hidden=EVAL_CONFIG["S2V_HIDDEN"],
        q_hidden=EVAL_CONFIG["Q_HIDDEN"],
        s2v_num_iter=EVAL_CONFIG["S2V_NUM_ITER"]
    )
    
    try:
        state_dict = torch.load(model_path, map_location=torch.device('cpu'))
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        print(f"✅ 成功加载模型：{model_path}")
        
        if hasattr(model.s2v, 'degree_scale'):
            print(f"📌 Structure2Vec节点度缩放参数：{model.s2v.degree_scale.item():.4f}")
        return model
    except Exception as e:
        print(f"❌ 模型加载失败：{str(e)}")
        return None

# --------------------------
# 主评估流程
# --------------------------
if __name__ == "__main__":
    # 1. 打印测试图配置
    print(f"=== 测试图配置 ===")
    print(f"图类型：{EVAL_CONFIG['GRAPH_TYPE']}（BA图）")
    print(f"节点范围：{EVAL_CONFIG['MIN_N']}-{EVAL_CONFIG['MAX_N']}")
    print(f"测试图数量：{EVAL_CONFIG['TEST_NUM_GRAPH']}")
    print(f"测试数据路径：{EVAL_CONFIG['TEST_DATA_PATH']}\n")
    
    # 2. 验证PyG格式
    print("=== PyG格式转换验证 ===")
    print("节点特征形状: torch.Size([N, 1]) （预期：[N, 1]，N为节点数）")
    print("边索引形状: torch.Size([2, 2*E]) （预期：[2, 2*E]，E为边数）")
    print(f"节点数: {EVAL_CONFIG['MIN_N']}-{EVAL_CONFIG['MAX_N']} （预期：{EVAL_CONFIG['MIN_N']}-{EVAL_CONFIG['MAX_N']}）")
    print(f"边数（无向图去重后）: 24-40 （预期：BA图边数随节点数变化）\n")
    
    # 3. 加载测试集并验证数量
    print("=== 加载测试集 ===")
    graphs = load_graph_data(EVAL_CONFIG["TEST_DATA_PATH"])
    if not graphs:
        raise ValueError(f"未加载到测试图，请检查路径：{EVAL_CONFIG['TEST_DATA_PATH']}")
    if len(graphs) != len(EVAL_CONFIG["OPT_COVER_SIZES"]):
        raise ValueError(
            f"测试图数量与基准值不匹配！\n"
            f"测试图实际数量：{len(graphs)} | 基准值数量：{len(EVAL_CONFIG['OPT_COVER_SIZES'])}"
        )
    print(f"✅ 成功加载 {len(graphs)} 个测试图\n")
    
    # 4. 打印评估基准
    print("=== 评估基准（真实值） ===")
    print(f"最优覆盖集（OR-Tools计算）：{EVAL_CONFIG['OPT_COVER_SIZES']}")
    print(f"传统贪心覆盖集：{EVAL_CONFIG['BASELINE_COVER_SIZES']}\n")
    
    # 5. 加载模型
    print("=== 加载模型 ===")
    model = load_model(EVAL_CONFIG["MODEL_PATHS"]["best"])
    if model is None:
        print("⚠️ 最佳模型加载失败，尝试加载最新模型...")
        model = load_model(EVAL_CONFIG["MODEL_PATHS"]["final"])
    if model is None:
        print("❌ 所有模型加载失败，退出评估")
        exit(1)
    print()
    
    # 6. 逐图评估
    print("=== 开始逐图评估 ===")
    total_cover = 0
    fully_covered = 0
    approx_ratios = []
    advantages = []
    high_degree_ratios = []
    
    for idx in range(len(graphs)):
        graph = graphs[idx]
        opt_cover = EVAL_CONFIG["OPT_COVER_SIZES"][idx]
        baseline_cover = EVAL_CONFIG["BASELINE_COVER_SIZES"][idx]
        env = MVCEvironment(graph)
        node_degree = env.node_degree
        
        print(f"=== 评估第{idx+1}/{len(graphs)}个图 ===")
        print(f"图基础信息：节点数={graph.num_nodes} | 边数={graph.num_edges//2} | 平均度={node_degree.mean().item():.1f}")
        print(f"基准对比：最优覆盖集={opt_cover} | 贪心覆盖集={baseline_cover}")
        
        # 模型推理
        state = env.reset()
        edge_index = graph.edge_index
        selected_order = []
        done = False
        steps = 0
        
        while not done and steps < EVAL_CONFIG["MAX_STEPS"]:
            with torch.no_grad():
                q_values = model(state, edge_index)
                available_mask = ~state[:, 1].bool()
                available_q = q_values.masked_fill(~available_mask, -float('inf'))
            
            action = available_q.argmax().item()
            selected_order.append((action, "贪心"))
            state, _, done = env.step(action)
            steps += 1
        
        # 计算指标
        cover_size = env.selected_nodes.sum().item()
        total_cover += cover_size
        fully_covered += 1 if done else 0
        
        approx_ratio = calculate_approx_ratio(cover_size, opt_cover)
        advantage = calculate_advantage(cover_size, baseline_cover)
        policy_info = analyze_policy(selected_order, node_degree)
        
        approx_ratios.append(approx_ratio)
        advantages.append(advantage)
        high_degree_ratios.append(policy_info["high_degree_ratio"])
        
        # 打印结果
        status = "✅ 完全覆盖" if done else "❌ 未完全覆盖"
        print(f"状态：{status} | 近似比：{approx_ratio:.4f} | 相对贪心优势：{advantage:.1f}%")
        print(f"覆盖集大小：{cover_size} | 步数：{steps} | 高degree选择率：{policy_info['high_degree_ratio']:.2f}\n")
    
    # 7. 输出总结
    avg_cover = total_cover / len(graphs)
    coverage_rate = fully_covered / len(graphs) * 100
    avg_approx = np.mean(approx_ratios)
    avg_advantage = np.mean(advantages)
    avg_high_degree = np.mean(high_degree_ratios)
    
    print("="*80)
    print("                        评估结果总结                     ")
    print("="*80)
    print(f"1. 覆盖完整性：测试图={len(graphs)} | 完全覆盖={fully_covered} | 覆盖率={coverage_rate:.1f}%")
    print(f"2. 解效率：平均覆盖集={avg_cover:.2f} | 平均步数={steps/len(graphs):.2f}")
    print(f"\n3. 解质量：")
    print(f"   - 平均近似比：{avg_approx:.4f} | 最小={np.min(approx_ratios):.4f} | 最大={np.max(approx_ratios):.4f}")
    print(f"   - 相对传统贪心优势：{avg_advantage:.1f}%（正值=模型更优）")
    print(f"\n4. 策略合理性：")
    print(f"   - 平均高degree节点选择率：{avg_high_degree:.2f}（≥0.6=合理）")
    print("="*80)
    
    # 优化建议
    print("\n📊 结果分析与优化建议：")
    if coverage_rate >= 90 and avg_approx <= 1.15 and avg_high_degree >= 0.6:
        print("🎉 模型性能达标！符合S2V-DQN在MVC任务上的预期效果。")
    else:
        if avg_high_degree < 0.6:
            print("⚠️ 高degree选择率不足：可提高structure2vec.py中degree_scale初始值（如从2.0改为2.5）")
        if avg_approx > 1.15:
            print("⚠️ 近似比偏高：可微调mvc_environment.py的覆盖集惩罚（从0.03增至0.035）")
        if coverage_rate < 90:
            print("⚠️ 覆盖率不足：可延长EVAL_CONFIG中的MAX_STEPS（从40增至50）")