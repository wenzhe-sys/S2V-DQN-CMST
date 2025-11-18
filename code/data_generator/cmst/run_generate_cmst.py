import os
import subprocess
import sys

def generate_cmst_train_graphs(
    graph_type="barabasi_albert",
    min_non_center_n=20, max_non_center_n=30,  # 非中心节点数范围
    num_graph=150,
    capacity_Q=20,  # CMST容量约束
    m=4
):
    # 数据保存路径
    output_root = "C:/GNN/data/cmst"
    os.makedirs(output_root, exist_ok=True)
    
    # 定位图生成脚本
    gen_script_path = "C:/GNN/code/data_generator/cmst/gen_cmst_graph.py"
    
    # 构造命令行参数（传递容量Q、需求范围）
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
    "-demand", "1,5",
    "-weight", "1.0,10.0"  # 新增：传递权重范围
]
    
    # 执行生成命令
    print(f"🚀 生成CMST训练图（{num_graph}个，非中心节点{min_non_center_n}-{max_non_center_n}，Q={capacity_Q}）...")
    try:
        result = subprocess.run(
            cmd, check=True, capture_output=True, text=True
        )
        print(f"✅ 训练图生成完成！输出路径：{output_root}")
        print(f"日志：{result.stdout}")
    except subprocess.CalledProcessError as e:
        print(f"❌ 生成失败：{e.stderr}")
        sys.exit(1)

if __name__ == "__main__":
    # 生成20-30个非中心节点、容量Q=20的BA图（100个）
    generate_cmst_train_graphs(
        graph_type="barabasi_albert",
        min_non_center_n=20,
        max_non_center_n=30,
        num_graph=150,
        capacity_Q=20,
        m=4
    )