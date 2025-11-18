import pickle
import numpy as np

def parse_hea_cmst_txt(
    txt_path, 
    save_pkl_path, 
    q_values=[5, 10, 20],
    demand_type="UD"
):
    """
    解析HEA论文tc系列CMST算例（自动兼容首行格式，容错性更强）
    适配场景：首行为文件名（字符串）或非中心节点数（数字），自动识别
    """
    # 1. 读取文件，过滤空行，自动处理首行
    with open(txt_path, 'r') as f:
        valid_lines = [line.strip() for line in f if line.strip()]
        data_lines = valid_lines.copy()
    
    # 2. 自动识别并跳过首行（若首行是字符串，非数字）
    all_numbers = []
    first_line = data_lines[0]
    try:
        # 尝试解析首行，若失败则跳过
        list(map(float, [x for x in first_line.split() if x]))
        print("首行是有效数字，不跳过")
    except ValueError:
        data_lines = data_lines[1:]  # 首行是字符串（如tc80-1.txt），跳过
        print(f"首行是无效字符串，已跳过：{first_line}")
    
    # 3. 提取所有有效数字（容错处理，跳过无效行）
    for line in data_lines:
        try:
            numbers = list(map(float, [x for x in line.split() if x]))
            all_numbers.extend(numbers)
        except ValueError as e:
            print(f"跳过无效行：{line}，错误：{e}")
            continue
    
    # 4. 关键校验：数字总数必须足够（含非中心节点数）
    if len(all_numbers) == 0:
        raise ValueError("未提取到任何有效数字，文件格式错误")
    
    # 5. 确定节点数（非中心节点数=all_numbers[0]，总节点数=非中心节点数+1）
    n_non_center = int(all_numbers[0])
    n_total_nodes = n_non_center + 1
    cost_matrix_numbers = all_numbers[1:]  # 移除非中心节点数，剩余为成本矩阵
    required_total = n_total_nodes * n_total_nodes  # 预期成本矩阵数字数
    
    # 6. 数字总数校验（若不匹配，打印实际数量供排查）
    if len(cost_matrix_numbers) != required_total:
        print(f"⚠️  成本矩阵数字总数不匹配！预期{required_total}，实际{len(cost_matrix_numbers)}")
        print(f"⚠️  建议检查：算例总节点数应为{n_total_nodes}，对应的成本矩阵应是{n_total_nodes}×{n_total_nodes}")
        # 若官网算例格式特殊（如总节点数直接为n_non_center），可尝试兼容
        n_total_nodes = n_non_center
        required_total = n_total_nodes * n_total_nodes
        if len(cost_matrix_numbers) == required_total:
            print(f"✅ 自动兼容：实际总节点数={n_total_nodes}（非中心节点数={n_total_nodes-1}）")
        else:
            raise AssertionError(f"无法兼容，实际数字总数={len(cost_matrix_numbers)}，请确认算例格式")
    
    print(f"解析成功：非中心节点数={n_total_nodes-1}，总节点数={n_total_nodes}，成本矩阵数字数={len(cost_matrix_numbers)}")
    
    # 7. 重组成本矩阵
    cost_matrix = np.array(cost_matrix_numbers).reshape(n_total_nodes, n_total_nodes)
    
    # 8. 对称性校验（容错：允许微小误差）
    if not np.allclose(cost_matrix, cost_matrix.T, atol=1e-6):
        print("⚠️  成本矩阵非对称（可能是算例格式特殊），继续执行（若训练报错需检查算例）")
    else:
        print("成本矩阵验证：对称无向图")
    
    # 9. 生成节点需求（UD类型）
    demands = np.ones(n_total_nodes, dtype=np.float32)
    demands[0] = 0.0  # 中心节点需求为0
    
    # 10. 构造实例并保存
    cmst_graphs = []
    for q in q_values:
        graph = {
            "n_total_nodes": n_total_nodes,
            "n_non_center": n_total_nodes - 1,
            "cost_matrix": cost_matrix,
            "demands": demands,
            "capacity_q": q
        }
        cmst_graphs.append(graph)
        print(f"生成实例：容量Q={q}，中心节点需求={demands[0]}，非中心节点需求={demands[1]}")
    
    with open(save_pkl_path, 'wb') as f:
        pickle.dump(cmst_graphs, f)
    print(f"\n✅ 解析完成！{len(cmst_graphs)}个实例已保存至：{save_pkl_path}")


# ------------------- 配置参数 -------------------
if __name__ == "__main__":
    TXT_PATH = r"C:\GNN\code\s2v_cmst\CMST算例\tc80-1.txt"
    SAVE_PKL_PATH = "C:/GNN/code/s2v_cmst/CMST算例/hea_tc80_cmst.pkl"
    
    parse_hea_cmst_txt(
        txt_path=TXT_PATH,
        save_pkl_path=SAVE_PKL_PATH,
        q_values=[5, 10, 20],
        demand_type="UD"
    )