import random
from collections import deque, namedtuple

# 定义经验格式：(状态, 动作, 奖励, 下一状态, 是否终止)
Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)  # 有限容量的队列

    def push(self, *args):
        self.buffer.append(Transition(*args))  # 存入经验

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)  # 随机采样

    def __len__(self):
        return len(self.buffer)  # 当前经验数
