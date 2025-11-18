import os
import subprocess
import sys

def generate_test_graphs(
        graph_type="barabasi_albert",
    min_n=45, max_n=50,
    num_graph=10,  # 测试集默认10个图
    p=0.00, m=4
):
    # 1. 定义参数（替换硬编码）
    gtype = graph_type
    output_root = "C:/GNN/data/mvc"
    # 2. 构造命令行参数（新增传递 -graph_type、-min_n、-max_n）
    cmd = [
        sys.executable,
        "C:/GNN/code/data_generator/mvc/gen_graph_only.py",
        "-save_dir", output_root,
        "-max_n", str(max_n),
        "-min_n", str(min_n),
        "-num_graph", str(num_graph),
        "-p", str(p),
        "-graph_type", gtype,
        "-m", str(m)
    ]
    # 1. 定义原Bash脚本中的参数（与 run_generate_test.sh 完全一致）
    min_n = 20
    max_n = 30
    gtype = "barabasi_albert"
    p = 0.00
    m = 4
    num_graph = 10  # 测试集固定10个图
    # 输出根目录（修改为C:\GNN\下的路径）
    output_root = "C:/GNN/data/mvc"

    # 2. 检查并创建输出目录
    if not os.path.exists(output_root):
        os.makedirs(output_root, exist_ok=True)
        print(f"✅ 已创建输出目录：{output_root}")
    else:
        print(f"ℹ️  输出目录已存在：{output_root}")

    # 3. 定位 gen_graph_only.py 路径（修改为C:\GNN\下的绝对路径）
    gen_script_path = "C:/GNN/code/data_generator/mvc/gen_graph_only.py"

    # 4. 构造命令行参数
    cmd = [
        sys.executable,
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
    print(f"🚀 开始生成测试集图（{num_graph}个，{min_n}-{max_n}节点BA图）...")
    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True
        )
        print(f"✅ 测试集图生成完成！")
        print(f"📝 gen_graph_only.py 输出日志：\n{result.stdout}")
        if result.stderr:
            print(f"⚠️ gen_graph_only.py 警告日志：\n{result.stderr}")
    except subprocess.CalledProcessError as e:
        print(f"❌ 测试集图生成失败！")
        print(f"❌ 错误信息：{e.stderr}")
        sys.exit(1)

if __name__ == "__main__":
    generate_test_graphs(
        #graph_type="erdos_renyi",
        graph_type="barabasi_albert",
        min_n=45, max_n=50,
        p=0.15,
        num_graph=10
    )