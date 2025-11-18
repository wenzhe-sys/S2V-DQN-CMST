import os
import subprocess
import sys

def generate_train_graphs(
        graph_type="barabasi_albert",  # 新增：图类型参数
    min_n=8, max_n=15,             # 新增：节点数范围参数
    num_graph=200,                 # 训练图数量
    p=0.00, m=4                    # 图类型依赖参数
):
    # 1. 定义参数（替换硬编码，使用传入参数）
    gtype = graph_type
    output_root = "C:/GNN/data/mvc"
    # 2. 构造命令行参数（新增传递 -graph_type、-min_n、-max_n）
    cmd = [
        sys.executable,
        "C:/GNN/code/data_generator/mvc/gen_graph_only.py",
        "-save_dir", output_root,
        "-max_n", str(max_n),       # 传递节点数上限
        "-min_n", str(min_n),       # 传递节点数下限
        "-num_graph", str(num_graph),
        "-p", str(p),
        "-graph_type", gtype,       # 传递图类型
        "-m", str(m)
    ]
    # 1. 定义原Bash脚本中的参数（与原逻辑完全一致）
    min_n = 20
    max_n = 30
    gtype = "barabasi_albert"
    p = 0.00
    m = 4
    num_graph = 100  # 训练集固定100个图
    # 输出根目录（修改为C:\GNN\下的路径）
    output_root = "C:/GNN/data/mvc"

    # 2. 检查并创建输出目录（复现 Bash 的 mkdir -p 逻辑）
    if not os.path.exists(output_root):
        os.makedirs(output_root, exist_ok=True)  # exist_ok=True 对应 mkdir -p
        print(f"✅ 已创建输出目录：{output_root}")
    else:
        print(f"ℹ️  输出目录已存在：{output_root}")

    # 3. 定位 gen_graph_only.py 的路径（修改为C:\GNN\下的绝对路径）
    gen_script_path = "C:/GNN/code/data_generator/mvc/gen_graph_only.py"

    # 4. 构造命令行参数（完全对齐原逻辑）
    cmd = [
        sys.executable,  # 使用当前Python环境
        gen_script_path,
        "-save_dir", output_root,
        "-max_n", str(max_n),
        "-min_n", str(min_n),
        "-num_graph", str(num_graph),
        "-p", str(p),
        "-graph_type", gtype,
        "-m", str(m)
    ]

    # 5. 执行命令
    print(f"🚀 开始生成训练集图（{num_graph}个，{min_n}-{max_n}节点BA图）...")
    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True
        )
        print(f"✅ 训练集图生成完成！")
        print(f"📝 gen_graph_only.py 输出日志：\n{result.stdout}")
        if result.stderr:
            print(f"⚠️ gen_graph_only.py 警告日志：\n{result.stderr}")
    except subprocess.CalledProcessError as e:
        print(f"❌ 训练集图生成失败！")
        print(f"❌ 错误信息：{e.stderr}")
        sys.exit(1)

    # 调用时可指定扩展参数（示例：生成20-50节点ER图，200个）
if __name__ == "__main__":
    # 方式1：直接修改调用参数（快速测试）
    generate_train_graphs(
       #graph_type="erdos_renyi",
        graph_type="barabasi_albert",
        min_n=20, max_n=50,
        p=0.15,
        num_graph=200
    )