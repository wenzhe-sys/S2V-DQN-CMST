import pickle
import numpy as np

def parse_hea_cmst_txt(
    txt_path, 
    save_pkl_path, 
    q_values=[5, 10, 20],
    demand_type="UD"
):
    """
    解析HEA论文tc系列CMST算例（完全通用，兼容两种首行格式）
    适配场景：
    1. 首行为字符串（如tc40-1.txt）→ 跳过，第二行是「非中心节点数」
    2. 首行为数字（如80 5）→ 不跳过，包含「非中心节点数+容量约束」
    """
    # 1. 读取文件，过滤空行
    with open(txt_path, 'r') as f:
        valid_lines = [line.strip() for line in f if line.strip()]
        data_lines = valid_lines.copy()
    
    # 2. 自动识别首行，记录是否跳过（关键标记）
    all_numbers = []
    first_line = data_lines[0]
    first_line_skipped = False  # 标记首行是否被跳过
    try:
        # 尝试解析首行（判断是否为数字格式）
        list(map(float, [x for x in first_line.split() if x]))
        print("首行是有效数字，不跳过")
    except ValueError:
        # 首行是字符串（文件名），跳过
        data_lines = data_lines[1:]
        first_line_skipped = True
        print(f"首行是无效字符串，已跳过：{first_line}")
    
    # 3. 提取所有有效数字（容错处理）
    for line in data_lines:
        try:
            numbers = list(map(float, [x for x in line.split() if x]))
            all_numbers.extend(numbers)
        except ValueError as e:
            print(f"跳过无效行：{line[:50]}...，错误：{e}")
            continue
    
    # 4. 基础校验
    if len(all_numbers) == 0:
        raise ValueError("未提取到任何有效数字，文件格式错误")
    
    # 5. 动态判断需要移除的数字个数（核心修复）
    if first_line_skipped:
        # 首行是字符串（如tc40-1.txt）→ 仅移除1个数字（非中心节点数）
        n_non_center = int(all_numbers[0])
        cost_matrix_numbers = all_numbers[1:]
        print(f"适配格式：首行已跳过，移除1个数字（非中心节点数={n_non_center}）")
    else:
        # 首行是数字（如tc80-1.txt）→ 移除2个数字（非中心节点数+容量约束）
        n_non_center = int(all_numbers[0])
        cost_matrix_numbers = all_numbers[2:]
        print(f"适配格式：首行未跳过，移除2个数字（非中心节点数={n_non_center}，容量约束={all_numbers[1]}）")
    
    # 6. 计算总节点数和预期成本矩阵数字数
    n_total_nodes = n_non_center + 1
    required_total = n_total_nodes * n_total_nodes  # tc40→41×41=1681，tc80→81×81=6561
    
    # 7. 数字总数校验
    if len(cost_matrix_numbers) != required_total:
        print(f"⚠️  成本矩阵数字总数不匹配！预期{required_total}，实际{len(cost_matrix_numbers)}")
        # 最后兜底：尝试兼容“总节点数=非中心节点数”的格式
        n_total_nodes = n_non_center
        required_total = n_total_nodes * n_total_nodes
        if len(cost_matrix_numbers) == required_total:
            print(f"✅ 自动兼容：实际总节点数={n_total_nodes}（非中心节点数={n_total_nodes-1}）")
        else:
            raise AssertionError(f"无法兼容，实际数字总数={len(cost_matrix_numbers)}，请确认算例格式")
    
    # 8. 输出解析结果
    print(f"解析成功：非中心节点数={n_total_nodes-1}，总节点数={n_total_nodes}，成本矩阵数字数={len(cost_matrix_numbers)}")
    
    # 9. 重组成本矩阵
    cost_matrix = np.array(cost_matrix_numbers).reshape(n_total_nodes, n_total_nodes)
    
    # 10. 对称性校验
    if not np.allclose(cost_matrix, cost_matrix.T, atol=1e-6):
        print("⚠️  成本矩阵非对称（可能是算例格式特殊），继续执行（训练报错需检查算例）")
    else:
        print("成本矩阵验证：对称无向图")
    
    # 11. 生成节点需求
    demands = np.ones(n_total_nodes, dtype=np.float32)
    demands[0] = 0.0  # 中心节点需求为0
    
    # 12. 构造实例并保存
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
    # 可直接切换tc40或tc80算例，无需修改代码
    TXT_PATH = r"C:\GNN\code\s2v_cmst\CMST算例\tc40-1.txt"
    SAVE_PKL_PATH = "C:/GNN/code/s2v_cmst/CMST算例/hea_tc40_cmst2.pkl"
    
    parse_hea_cmst_txt(
        txt_path=TXT_PATH,
        save_pkl_path=SAVE_PKL_PATH,
        q_values=[5, 10, 20],
        demand_type="UD"
    )