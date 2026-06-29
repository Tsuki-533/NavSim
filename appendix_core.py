"""论文附录 — 核心算法代码（无需粘贴全部代码，仅展示创新点）"""

# ===========================================================================
# 【关键代码1】A* + DQN 融合控制器（本文创新核心）
# 功能: 高层A*规划全局路径，低层DQN做局部避障决策
# ===========================================================================

def build_dqn_state(lidar_readings, agent_pos, subgoal):
    """
    构建DQN状态向量 —— 融合感知信息与规划信息
    输入:
      lidar_readings: 8路LiDAR测距值 (归一化至[0,1])
      subgoal: A*在全局路径上选取的前瞻亚目标
    输出: 10维状态向量 = [8路LiDAR, 亚目标dx, 亚目标dy]
    """
    lidar_norm = np.clip(lidar_readings / 4.0, 0.0, 1.0)
    diff = np.clip((subgoal - agent_pos) / 20.0, -1.0, 1.0)
    return np.concatenate([lidar_norm, diff])


class AStarRLController:
    """A* 全局规划 + DQN 局部控制 = 本文融合算法"""

    def __init__(self, config, planner, agent):
        self.planner = planner   # A* 规划器
        self.agent = agent       # DQN 智能体
        self.lidar = Lidar(config)
        self.path = None
        # 8个离散动作方向: N, NE, E, SE, S, SW, W, NW
        self.action_angles = np.linspace(0, 2*math.pi, 8, endpoint=False)

    def set_path(self, path):
        """设置A*规划出的全局路径"""
        self.path = path

    def get_subgoal(self, pos):
        """从A*路径上提取前瞻亚目标（关键融合点）"""
        if self.path is None or len(self.path) == 0:
            return config.GOAL_POS  # 无路径时直指终点

        # 找路径上距离当前位置最近的点
        min_d, nearest = float('inf'), 0
        for i, wp in enumerate(self.path):
            d = np.linalg.norm(pos - wp)
            if d < min_d:
                min_d, nearest = d, i

        # 沿路径向前取第5个点作为亚目标（前瞻步长控制）
        target = min(len(self.path) - 1, nearest + 5)
        return self.path[target]

    def get_action(self, pos, eval_mode=True):
        """融合决策：一次完整的感知-规划-决策闭环"""
        # 1. LiDAR感知
        lidar = self.lidar.sense(pos, self.planner.env.all_obstacles)
        # 2. A*规划 -> 亚目标
        subgoal = self.get_subgoal(pos)
        # 3. DQN决策
        state = build_dqn_state(lidar, pos, subgoal)
        action = self.agent.act(state, eval_mode)
        # 4. 动作->移动向量
        angle = self.action_angles[action]
        return np.array([np.cos(angle), np.sin(angle)]) * MAX_STEP_SIZE


# ===========================================================================
# 【关键代码2】Double DQN 训练算法（含经验回放与Polyak软更新）
# ===========================================================================

class DQNAgent:
    """Double DQN 智能体"""

    def __init__(self, state_dim=10, action_dim=8):
        self.q_network = NeuralNetwork([state_dim, 64, 32, action_dim])
        self.target_network = self.q_network.copy()  # 目标网络
        self.replay_buffer = ReplayBuffer(50000)     # 经验回放池
        self.epsilon = 1.0    # 探索率
        self.gamma = 0.95     # 折扣因子
        self.lr = 0.0005      # 学习率
        self.soft_tau = 0.005 # 软更新系数(Polyak平均)

    def act(self, state, eval_mode=False):
        """ε-贪心动作选择"""
        eps = 0.03 if eval_mode else self.epsilon
        if np.random.random() < eps:
            return np.random.randint(8)  # 随机探索
        q = self.q_network.forward(state.reshape(1, -1))
        return int(np.argmax(q[0]))      # 贪心利用

    def train_step(self):
        """Double DQN 训练步骤（核心算法）"""
        if len(self.replay_buffer) < 64:
            return 0.0

        # 1. 从经验回放池采样
        s, a, r, ns, d = self.replay_buffer.sample(64)
        a = a.flatten()

        # 2. Double DQN: 动作选择用Q网络，动作评估用目标网络
        best_a = np.argmax(self.q_network.forward(ns), axis=1)
        max_q = self.target_network.forward(ns)[np.arange(64), best_a]
        targets = r + self.gamma * max_q * (1.0 - d)  # TD目标

        # 3. 计算TD误差（均方误差）
        current_q = self.q_network.forward(s)
        td_err = current_q[np.arange(64), a] - targets
        loss = float(np.mean(td_err**2))

        # 4. 梯度下降更新主网络
        grad = np.zeros((64, 8))
        grad[np.arange(64), a] = 2.0 * td_err / 64
        gw, gb = self.q_network.backward(grad)
        self.q_network.update(gw, gb, self.lr)

        # 5. Polyak软更新目标网络 (τ=0.005)
        for i in range(len(self.target_network.weights)):
            tw = self.target_network.weights[i]
            tw[:] = self.soft_tau*self.q_network.weights[i] + (1-self.soft_tau)*tw
            tb = self.target_network.biases[i]
            tb[:] = self.soft_tau*self.q_network.biases[i] + (1-self.soft_tau)*tb

        return loss
