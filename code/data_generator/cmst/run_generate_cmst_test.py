import os
import subprocess
import sys

def generate_cmst_test_graphs(
    graph_type="barabasi_albert",
    min_non_center_n=22, max_non_center_n=28,  # 核心修改：与训练集20-30接近，差异仅±2
    num_graph=15,  # 测试图数量增加到15，统计结果更可靠
    capacity_Q=20,  # 与训练集Q=20完全一致
    m=4,  # 与训练集BA图参数m=4完全一致
    demand_range="1,5",  # 与训练集需求范围完全一致
    weight_range="1.0,10.0"  # 与训练集边权重范围完全一致
):
    # 核心修改1：测试集专属目录，避免与训练集混淆
    output_root = "C:/GNN/data/cmst/test_ba_graphs"  # 新增test_ba_graphs子目录
    os.makedirs(output_root, exist_ok=True)
    
    # 核心修改2：校验gen_cmst_graph.py路径是否存在，提前报错
    gen_script_path = "C:/GNN/code/data_generator/cmst/gen_cmst_graph.py"
    if not os.path.exists(gen_script_path):
        print(f"❌ 图生成脚本不存在：{gen_script_path}")
        sys.exit(1)
    
    # 构造命令行参数（与训练集参数严格对齐，仅节点范围微调）
    cmd = [
        sys.executable,
        gen_script_path,
        "-save_dir", output_root,
        "-max_n", str(max_non_center_n),
        "-min_n", str(min_non_center_n),
        "-num_graph", str(num_graph),
        "-graph_type", graph_type,
        "-m", str(m),
        "-Q", str(capacity_Q),
        "-demand", demand_range,
        "-weight", weight_range
    ]
    
    # 执行生成命令（核心修改3：明确标注“测试图”，日志更清晰）
    print(f"🚀 生成CMST测试图（{num_graph}个，{graph_type}类型）...")
    print(f"📌 测试图参数（与训练集对齐）：")
    print(f"   - 非中心节点数：{min_non_center_n}-{max_non_center_n}（训练集：20-30）")
    print(f"   - 容量约束Q：{capacity_Q} | BA图参数m：{m}")
    print(f"   - 需求范围：{demand_range} | 边权重范围：{weight_range}")
    print(f"   - 保存路径：{output_root}")
    
    try:
        result = subprocess.run(
            cmd, check=True, capture_output=True, text=True
        )
        # 核心修改4：打印测试图文件名，便于后续评估时定位
        generated_files = [f for f in os.listdir(output_root) if f.endswith(".pkl")]
        if generated_files:
            print(f"\n✅ 测试图生成完成！生成文件：")
            for f in generated_files:
                print(f"   - {os.path.join(output_root, f)}")
        print(f"\n📝 生成日志：{result.stdout}")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ 测试图生成失败：{e.stderr}")
        sys.exit(1)

if __name__ == "__main__":
    # 核心修改5：注释与实际参数一致，明确是“测试图”
    generate_cmst_test_graphs(
        graph_type="barabasi_albert",  # 强制BA图，与训练集统一
        min_non_center_n=22,  # 比训练集下限高2，避免完全重叠
        max_non_center_n=28,  # 比训练集上限低2，控制规模差异
        num_graph=15,  # 测试图数量15，兼顾统计可靠性与生成速度
        capacity_Q=20,
        m=4
    )