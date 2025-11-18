import pickle

def load_graph_data(file_path):
    """
    加载 CMST 图数据
    :param file_path: .pkl 文件路径
    :return: list[dict] 每个元素是一个图的信息
    """
    with open(file_path, 'rb') as f:
        graphs = pickle.load(f)
    return graphs