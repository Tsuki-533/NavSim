"""
=============================================================================
具身智能导航仿真系统 — A* 全局规划 + DQN 深度强化学习融合
论文附录代码 — 可独立运行

Embodied Navigation Agent System
A* Global Planning + Double DQN Deep Reinforcement Learning Fusion

运行: python appendix_code.py
依赖: numpy, matplotlib
=============================================================================
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import heapq, math, random, os, time
from collections import deque
from typing import List, Tuple, Optional

# ============================================================================
# 1. 超参数配置
# ============================================================================
class Config:
    # 环境参数
    ENV_SIZE = 20.0
    START_POS = np.array([2.0, 2.0])
    GOAL_POS = np.array([17.0, 17.0])
    GOAL_THRESHOLD = 0.8
    MAX_STEPS = 250
    AGENT_RADIUS = 0.1

    # LiDAR 参数
    LIDAR_NUM_RAYS = 8
    LIDAR_MAX_RANGE = 4.0
    LIDAR_SAFE_DIST = 1.2

    # 运动参数
    MAX_STEP_SIZE = 0.25

    # APF 控制器参数
    APF_K_ATT = 1.5
    APF_K_REP = 1.2
    APF_REP_INFLUENCE = 1.2

    # A* 规划参数
    ASTAR_GRID_RES = 0.2
    ASTAR_INFLATION = 0.2

    # DQN 参数
    DQN_HIDDEN1 = 64
    DQN_HIDDEN2 = 32
    DQN_LR = 0.0005
    DQN_GAMMA = 0.95
    DQN_EPSILON_START = 1.0
    DQN_EPSILON_END = 0.05
    DQN_EPSILON_DECAY = 0.985
    DQN_BUFFER_SIZE = 50000
    DQN_BATCH_SIZE = 64
    DQN_TARGET_UPDATE = 10
    DQN_TAU = 0.005
    DQN_TRAIN_EPISODES = 600
    DQN_STATE_DIM = 10

    # 障碍物布局
    STATIC_OBSTACLES = [
        (5.5, 7.0, 1.5), (10.0, 5.5, 1.2),
        (8.0, 12.0, 1.8), (14.5, 11.0, 1.2),
        (4.5, 13.5, 1.0),
    ]
    DYNAMIC_OBSTACLES = [
        {'init': (9.5, 9.0), 'radius': 0.6, 'vx': 0.22, 'vy': 0.0,
         'x_range': (7.5, 12.0), 'y_range': (9.0, 9.0)},
        {'init': (13.5, 12.0), 'radius': 0.6, 'vx': 0.0, 'vy': 0.20,
         'x_range': (13.5, 13.5), 'y_range': (10.5, 16.0)},
    ]

    NUM_TEST_EPISODES = 20
    RESULTS_DIR = "output"


# ============================================================================
# 2. 环境与物理引擎
# ============================================================================
class Environment:
    """2D连续空间仿真环境，管理静态与动态障碍物"""
    def __init__(self, config: Config):
        self.cfg = config
        self.size = config.ENV_SIZE
        self.static_obstacles = [
            {'center': np.array([cx, cy]), 'radius': r, 'type': 'static'}
            for (cx, cy, r) in config.STATIC_OBSTACLES]
        self.dynamic_obstacles = []
        for dobj in config.DYNAMIC_OBSTACLES:
            self.dynamic_obstacles.append({
                'center': np.array(dobj['init'], dtype=float),
                'init_center': np.array(dobj['init']),
                'radius': dobj['radius'],
                'velocity': np.array([dobj['vx'], dobj['vy']]),
                'x_range': dobj['x_range'],
                'y_range': dobj['y_range'],
                'type': 'dynamic'})
        self.all_obstacles = self.static_obstacles + self.dynamic_obstacles

    def reset_dynamic(self):
        for dobj in self.dynamic_obstacles:
            dobj['center'] = dobj['init_center'].copy()
        self._sync()

    def step_dynamic(self):
        for dobj in self.dynamic_obstacles:
            dobj['center'] += dobj['velocity']
            x, y = dobj['center']
            if x < dobj['x_range'][0] or x > dobj['x_range'][1]:
                dobj['velocity'][0] *= -1
                dobj['center'][0] = np.clip(x, *dobj['x_range'])
            if y < dobj['y_range'][0] or y > dobj['y_range'][1]:
                dobj['velocity'][1] *= -1
                dobj['center'][1] = np.clip(y, *dobj['y_range'])
        self._sync()

    def _sync(self):
        self.all_obstacles = self.static_obstacles + self.dynamic_obstacles

    def check_collision(self, pos: np.ndarray) -> bool:
        margin = self.cfg.AGENT_RADIUS
        if (pos[0] < margin or pos[0] > self.size - margin or
            pos[1] < margin or pos[1] > self.size - margin):
            return True
        for obs in self.all_obstacles:
            if np.linalg.norm(pos - obs['center']) < margin + obs['radius']:
                return True
        return False


# ============================================================================
# 3. 8方向激光雷达
# ============================================================================
class Lidar:
    """8方向激光雷达测距传感器"""
    def __init__(self, config: Config):
        self.cfg = config
        self.num_rays = config.LIDAR_NUM_RAYS
        self.max_range = config.LIDAR_MAX_RANGE
        self.safe_dist = config.LIDAR_SAFE_DIST
        self.angles = np.linspace(0, 2*math.pi, self.num_rays, endpoint=False)
        self.directions = np.column_stack([np.cos(self.angles), np.sin(self.angles)])

    def sense(self, pos: np.ndarray, obstacles: list) -> np.ndarray:
        """射线-圆相交检测，返回8方向探测距离"""
        distances = np.ones(self.num_rays) * self.max_range
        for i, direction in enumerate(self.directions):
            min_dist = self.max_range
            for obs in obstacles:
                ec = pos - obs['center']
                a, b, c = 1.0, 2*(ec[0]*direction[0]+ec[1]*direction[1]), \
                           ec[0]**2+ec[1]**2-obs['radius']**2
                d = b*b - 4*a*c
                if d >= 0:
                    t1 = (-b - math.sqrt(d)) / (2*a)
                    t2 = (-b + math.sqrt(d)) / (2*a)
                    if 0.01 < t1 < min_dist: min_dist = t1
                    if 0.01 < t2 < min_dist: min_dist = t2
            distances[i] = min_dist
        return distances


# ============================================================================
# 4. A* 全局路径规划
# ============================================================================
class AStarPlanner:
    """基于栅格的A*全局路径规划（仅基于静态障碍物）"""
    def __init__(self, config: Config, env: Environment):
        self.cfg, self.env = config, env
        self.res = config.ASTAR_GRID_RES
        self.grid_size = int(config.ENV_SIZE / self.res)
        self._build_costmap()

    def _build_costmap(self):
        self.costmap = np.zeros((self.grid_size, self.grid_size), dtype=bool)
        for ix in range(self.grid_size):
            for iy in range(self.grid_size):
                pos = np.array([ix*self.res+self.res/2, iy*self.res+self.res/2])
                for obs in self.env.static_obstacles:
                    if np.linalg.norm(pos - obs['center']) < obs['radius'] + self.cfg.ASTAR_INFLATION:
                        self.costmap[iy, ix] = True; break

    def plan(self, start: np.ndarray, goal: np.ndarray) -> Optional[np.ndarray]:
        sx, sy = self._to_grid(start)
        gx, gy = self._to_grid(goal)
        if self.costmap[sy, sx]: sx, sy = self._nearest_free(sx, sy)
        if self.costmap[gy, gx]: gx, gy = self._nearest_free(gx, gy)

        start_node, goal_node = (sx, sy), (gx, gy)
        open_set = [(0.0, start_node)]
        came_from = {}
        g_score = {start_node: 0.0}
        f_score = {start_node: self._h(start_node, goal_node)}
        directions = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]

        found = False
        while open_set:
            _, current = heapq.heappop(open_set)
            if current == goal_node: found = True; break
            cx, cy = current
            for dx, dy in directions:
                nx, ny = cx+dx, cy+dy
                if not (0<=nx<self.grid_size and 0<=ny<self.grid_size): continue
                if self.costmap[ny, nx]: continue
                cost = 1.0 if (dx==0 or dy==0) else math.sqrt(2)
                ng = g_score[current] + cost
                if ng < g_score.get((nx,ny), float('inf')):
                    came_from[(nx,ny)] = current
                    g_score[(nx,ny)] = ng
                    heapq.heappush(open_set, (ng + self._h((nx,ny), goal_node), (nx,ny)))

        if not found: return None
        path = []; node = goal_node
        while node in came_from: path.append(node); node = came_from[node]
        path.append(start_node); path.reverse()
        return np.array([self._to_world(gx, gy) for gx, gy in path])

    def _to_grid(self, pos): return np.clip(int(pos[0]/self.res),0,self.grid_size-1), np.clip(int(pos[1]/self.res),0,self.grid_size-1)
    def _to_world(self, gx, gy): return np.array([gx*self.res+self.res/2, gy*self.res+self.res/2])
    def _h(self, a, b): dx, dy = abs(a[0]-b[0]), abs(a[1]-b[1]); return max(dx,dy)+(math.sqrt(2)-1)*min(dx,dy)
    def _nearest_free(self, gx, gy):
        best, bd = (gx, gy), float('inf')
        for ix in range(max(0,gx-5), min(self.grid_size,gx+6)):
            for iy in range(max(0,gy-5), min(self.grid_size,gy+6)):
                if not self.costmap[iy, ix]:
                    d = (ix-gx)**2+(iy-gy)**2
                    if d < bd: bd, best = d, (ix,iy)
        return best


# ============================================================================
# 5. 纯NumPy神经网络
# ============================================================================
class NeuralNetwork:
    """全连接神经网络（纯NumPy实现前向/反向传播）"""
    def __init__(self, layer_dims: List[int]):
        self.num_layers = len(layer_dims) - 1
        self.weights, self.biases = [], []
        for i in range(self.num_layers):
            self.weights.append(np.random.randn(layer_dims[i], layer_dims[i+1]) * math.sqrt(2.0/layer_dims[i]))
            self.biases.append(np.zeros((1, layer_dims[i+1])))
        self.cache = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.cache = {'a0': x.copy()}
        a = x
        for i in range(self.num_layers):
            z = np.dot(a, self.weights[i]) + self.biases[i]
            self.cache[f'z{i}'] = z
            a = np.maximum(0, z) if i < self.num_layers-1 else z
            self.cache[f'a{i+1}'] = a
        return a

    def backward(self, grad_output: np.ndarray):
        grad_w, grad_b = [None]*self.num_layers, [None]*self.num_layers
        grad = grad_output
        for i in range(self.num_layers-1, -1, -1):
            if i < self.num_layers-1:
                grad = grad * (self.cache[f'z{i}'] > 0).astype(np.float64)
            a_prev = self.cache['a0'] if i==0 else self.cache[f'a{i}']
            grad_w[i] = np.dot(a_prev.T, grad)
            grad_b[i] = np.sum(grad, axis=0, keepdims=True)
            if i > 0: grad = np.dot(grad, self.weights[i].T)
        return grad_w, grad_b

    def update(self, grad_w, grad_b, lr: float):
        for i in range(self.num_layers):
            self.weights[i] -= lr * np.clip(grad_w[i], -5, 5)
            self.biases[i] -= lr * np.clip(grad_b[i], -5, 5)

    def copy(self):
        new = NeuralNetwork([])
        new.num_layers = self.num_layers
        new.weights = [w.copy() for w in self.weights]
        new.biases = [b.copy() for b in self.biases]
        return new

    def save(self, path): np.savez(path, *self.weights, *self.biases)
    def load(self, path):
        data = np.load(path, allow_pickle=True); i=0
        for j in range(len(self.weights)): self.weights[j] = data[f'arr_{i}']; i+=1
        for j in range(len(self.biases)): self.biases[j] = data[f'arr_{i}']; i+=1


# ============================================================================
# 6. DQN 智能体 (Double DQN)
# ============================================================================
class ReplayBuffer:
    def __init__(self, capacity: int): self.buffer = deque(maxlen=capacity)
    def push(self, s, a, r, ns, d): self.buffer.append((s, a, r, ns, d))
    def sample(self, bs: int):
        batch = random.sample(self.buffer, min(bs, len(self.buffer)))
        s,a,r,ns,d = zip(*batch)
        return np.array(s), np.array(a).reshape(-1,1), np.array(r), np.array(ns), np.array(d)
    def __len__(self): return len(self.buffer)

class DQNAgent:
    """Deep Q-Network 智能体（使用Double DQN + 软更新）"""
    def __init__(self, config: Config):
        self.cfg = config
        self.state_dim, self.action_dim = config.DQN_STATE_DIM, 8
        self.gamma, self.lr = config.DQN_GAMMA, config.DQN_LR
        self.epsilon = config.DQN_EPSILON_START
        self.epsilon_end = config.DQN_EPSILON_END
        self.epsilon_decay = config.DQN_EPSILON_DECAY
        self.batch_size = config.DQN_BATCH_SIZE
        self.soft_tau = config.DQN_TAU
        layers = [self.state_dim, config.DQN_HIDDEN1, config.DQN_HIDDEN2, self.action_dim]
        self.q_network = NeuralNetwork(layers)
        self.target_network = self.q_network.copy()
        self.replay_buffer = ReplayBuffer(config.DQN_BUFFER_SIZE)
        self.training_steps = 0
        self.episode_count = 0

    def act(self, state: np.ndarray, eval_mode: bool = False) -> int:
        eps = 0.03 if eval_mode else self.epsilon
        if np.random.random() < eps:
            return np.random.randint(self.action_dim)
        q = self.q_network.forward(state.reshape(1, -1))
        return int(np.argmax(q[0]))

    def store_transition(self, s, a, r, ns, d):
        self.replay_buffer.push(s, a, r, ns, d)

    def train_step(self) -> float:
        if len(self.replay_buffer) < self.batch_size: return 0.0
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        actions = actions.flatten()
        # Double DQN: 动作选择来自当前网络，评估来自目标网络
        best_actions = np.argmax(self.q_network.forward(next_states), axis=1)
        max_next_q = self.target_network.forward(next_states)[np.arange(self.batch_size), best_actions]
        targets = rewards + self.gamma * max_next_q * (1.0 - dones)
        current_q = self.q_network.forward(states)
        batch_idx = np.arange(self.batch_size)
        td_err = current_q[batch_idx, actions] - targets
        loss = float(np.mean(td_err**2))
        grad = np.zeros((self.batch_size, self.action_dim))
        grad[batch_idx, actions] = 2.0 * td_err / self.batch_size
        grad_w, grad_b = self.q_network.backward(grad)
        self.q_network.update(grad_w, grad_b, self.lr)
        # 软更新目标网络 (Polyak平均)
        for i in range(len(self.target_network.weights)):
            self.target_network.weights[i] = self.soft_tau*self.q_network.weights[i] + (1-self.soft_tau)*self.target_network.weights[i]
            self.target_network.biases[i] = self.soft_tau*self.q_network.biases[i] + (1-self.soft_tau)*self.target_network.biases[i]
        self.training_steps += 1
        return loss

    def update_target_network(self):
        """全量同步目标网络"""
        self.target_network = self.q_network.copy()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path): self.q_network.save(path)
    def load(self, path):
        self.q_network.load(path)
        self.target_network = self.q_network.copy()
        self.epsilon = self.epsilon_end


# ============================================================================
# 7. 构建DQN状态向量
# ============================================================================
def build_dqn_state(lidar_readings: np.ndarray, agent_pos: np.ndarray,
                    subgoal: np.ndarray) -> np.ndarray:
    """状态 = [8路LiDAR归一化读数, 亚目标方向dx, 亚目标方向dy]"""
    lidar_norm = np.clip(lidar_readings / 4.0, 0.0, 1.0)
    diff = np.clip((subgoal - agent_pos) / 20.0, -1.0, 1.0)
    return np.concatenate([lidar_norm, diff])


# ============================================================================
# 8. 控制器
# ============================================================================
class PureAPFController:
    """纯人工势场法控制器（基线方法1）"""
    def __init__(self, config: Config, env: Environment):
        self.cfg, self.env, self.lidar = config, env, Lidar(config)

    def get_action(self, pos: np.ndarray, goal: np.ndarray) -> np.ndarray:
        to_goal = goal - pos
        dist = np.linalg.norm(to_goal)
        if dist < 0.01: return np.zeros(2)
        att = (to_goal / dist) * self.cfg.APF_K_ATT
        lidar = self.lidar.sense(pos, self.env.all_obstacles)
        rep = np.zeros(2)
        for i, d in enumerate(lidar):
            if d < self.cfg.APF_REP_INFLUENCE:
                angle = self.lidar.angles[i]
                strength = self.cfg.APF_K_REP * (1.0 - d / self.cfg.APF_REP_INFLUENCE)
                rep -= np.array([np.cos(angle), np.sin(angle)]) * strength
        total = att + rep
        n = np.linalg.norm(total)
        if n < 0.001: return np.zeros(2)
        return (total / n) * min(n, self.cfg.MAX_STEP_SIZE)


class PureAStarController:
    """纯A*路径跟踪控制器（基线方法2）"""
    def __init__(self, config: Config, planner: AStarPlanner):
        self.cfg, self.planner = config, planner
        self.path, self.idx = None, 0

    def set_path(self, path): self.path, self.idx = path, 0

    def get_action(self, pos: np.ndarray) -> np.ndarray:
        if self.path is None or self.idx >= len(self.path): return np.zeros(2)
        target = self.path[self.idx]
        diff = target - pos; dist = np.linalg.norm(diff)
        if dist < 0.3 and self.idx < len(self.path)-1:
            self.idx += 1; target = self.path[self.idx]; diff = target - pos; dist = np.linalg.norm(diff)
        if dist < 0.01: return np.zeros(2)
        return (diff/dist) * min(dist, self.cfg.MAX_STEP_SIZE)


class AStarRLController:
    """A* + DQN 融合控制器（本文方法, Ours）"""
    def __init__(self, config: Config, planner: AStarPlanner, agent: DQNAgent):
        self.cfg, self.planner, self.agent = config, planner, agent
        self.lidar = Lidar(config)
        self.path = None
        self.action_angles = np.linspace(0, 2*math.pi, 8, endpoint=False)

    def set_path(self, path): self.path = path

    def get_subgoal(self, pos: np.ndarray) -> np.ndarray:
        """在A*路径上提取前瞻亚目标"""
        if self.path is None or len(self.path) == 0: return self.cfg.GOAL_POS
        min_d, nei = float('inf'), 0
        for i, wp in enumerate(self.path):
            d = np.linalg.norm(pos - wp)
            if d < min_d: min_d, nei = d, i
        return self.path[min(len(self.path)-1, nei+5)]

    def get_action(self, pos: np.ndarray, eval_mode: bool = True) -> np.ndarray:
        lidar = self.lidar.sense(pos, self.planner.env.all_obstacles)
        subgoal = self.get_subgoal(pos)
        state = build_dqn_state(lidar, pos, subgoal)
        action = self.agent.act(state, eval_mode)
        angle = self.action_angles[action]
        return np.array([np.cos(angle), np.sin(angle)]) * self.cfg.MAX_STEP_SIZE


# ============================================================================
# 9. 仿真运行器
# ============================================================================
class SimulationResult:
    def __init__(self):
        self.success = self.collision = self.timeout = False
        self.steps = 0; self.path_length = 0.0; self.collision_alarms = 0
        self.trajectory = []

class Simulation:
    def __init__(self, config: Config, env: Environment):
        self.cfg, self.env, self.lidar = config, env, Lidar(config)

    def run_apf(self) -> SimulationResult:
        result = SimulationResult()
        pos, goal = self.cfg.START_POS.copy(), self.cfg.GOAL_POS
        controller = PureAPFController(self.cfg, self.env)
        result.trajectory = [pos.copy()]
        for step in range(self.cfg.MAX_STEPS):
            self.env.step_dynamic()
            lidar = self.lidar.sense(pos, self.env.all_obstacles)
            result.collision_alarms += int(np.sum(lidar < self.cfg.LIDAR_SAFE_DIST))
            new_pos = self._step(pos, controller.get_action(pos, goal))
            if self.env.check_collision(new_pos):
                result.collision = True; result.path_length += np.linalg.norm(new_pos-pos)
                result.steps = step+1; break
            result.path_length += np.linalg.norm(new_pos-pos)
            pos = new_pos; result.trajectory.append(pos.copy()); result.steps = step+1
            if np.linalg.norm(pos-goal) < self.cfg.GOAL_THRESHOLD: result.success = True; break
        if not result.success and not result.collision: result.timeout = True
        return result

    def run_astar(self) -> SimulationResult:
        result = SimulationResult()
        pos, goal = self.cfg.START_POS.copy(), self.cfg.GOAL_POS
        planner = AStarPlanner(self.cfg, self.env)
        path = planner.plan(pos, goal)
        if path is None: result.timeout = True; return result
        controller = PureAStarController(self.cfg, planner); controller.set_path(path)
        result.trajectory = [pos.copy()]
        for step in range(self.cfg.MAX_STEPS):
            self.env.step_dynamic()
            lidar = self.lidar.sense(pos, self.env.all_obstacles)
            result.collision_alarms += int(np.sum(lidar < self.cfg.LIDAR_SAFE_DIST))
            new_pos = self._step(pos, controller.get_action(pos))
            if self.env.check_collision(new_pos):
                result.collision = True; result.path_length += np.linalg.norm(new_pos-pos)
                result.steps = step+1; break
            result.path_length += np.linalg.norm(new_pos-pos)
            pos = new_pos; result.trajectory.append(pos.copy()); result.steps = step+1
            if np.linalg.norm(pos-goal) < self.cfg.GOAL_THRESHOLD: result.success = True; break
        if not result.success and not result.collision: result.timeout = True
        return result

    def run_dqn(self, agent: DQNAgent, eval_mode: bool = True) -> SimulationResult:
        result = SimulationResult()
        pos, goal = self.cfg.START_POS.copy(), self.cfg.GOAL_POS
        planner = AStarPlanner(self.cfg, self.env)
        path = planner.plan(pos, goal)
        if path is None: result.timeout = True; return result
        controller = AStarRLController(self.cfg, planner, agent); controller.set_path(path)
        result.trajectory = [pos.copy()]
        for step in range(self.cfg.MAX_STEPS):
            self.env.step_dynamic()
            lidar = self.lidar.sense(pos, self.env.all_obstacles)
            result.collision_alarms += int(np.sum(lidar < self.cfg.LIDAR_SAFE_DIST))
            new_pos = self._step(pos, controller.get_action(pos, eval_mode))
            if self.env.check_collision(new_pos): result.collision = True; break
            result.path_length += np.linalg.norm(new_pos-pos)
            pos = new_pos; result.trajectory.append(pos.copy()); result.steps = step+1
            if np.linalg.norm(pos-goal) < self.cfg.GOAL_THRESHOLD: result.success = True; break
        if not result.success and not result.collision: result.timeout = True
        return result

    def _step(self, pos, step_vec):
        new = pos + step_vec
        return np.clip(new, self.cfg.AGENT_RADIUS, self.cfg.ENV_SIZE-self.cfg.AGENT_RADIUS)


# ============================================================================
# 10. DQN 训练器
# ============================================================================
class DQNTrainer:
    """带Double DQN和软更新的训练器"""
    def __init__(self, config: Config, env: Environment):
        self.cfg, self.env = config, env
        self.dqn = DQNAgent(config)
        self.lidar = Lidar(config)
        self.action_angles = np.linspace(0, 2*math.pi, 8, endpoint=False)

    def train(self) -> DQNAgent:
        print(f"\n{'='*50}")
        print(f"  DQN Training | Episodes: {self.cfg.DQN_TRAIN_EPISODES}")
        print(f"  Network: {self.cfg.DQN_STATE_DIM}->{self.cfg.DQN_HIDDEN1}->{self.cfg.DQN_HIDDEN2}->8")
        print(f"{'='*50}")
        episode_rewards, episode_success = [], []
        best_sr = 0.0
        start = time.time()

        for ep in range(1, self.cfg.DQN_TRAIN_EPISODES+1):
            self.env.reset_dynamic()
            planner = AStarPlanner(self.cfg, self.env)
            path = planner.plan(self.cfg.START_POS, self.cfg.GOAL_POS)

            pos, goal = self.cfg.START_POS.copy(), self.cfg.GOAL_POS
            ep_reward = 0.0
            prev_dist = np.linalg.norm(self.cfg.START_POS - goal)
            done, at_goal, collision = False, False, False

            for step in range(self.cfg.MAX_STEPS):
                self.env.step_dynamic()
                lidar = self.lidar.sense(pos, self.env.all_obstacles)
                # A*亚目标
                if path is not None and len(path) > 0:
                    min_d, nei = float('inf'), 0
                    for i, wp in enumerate(path):
                        d = np.linalg.norm(pos - wp)
                        if d < min_d: min_d, nei = d, i
                    subgoal = path[min(len(path)-1, nei+5)]
                else:
                    subgoal = goal
                # DQN决策
                state = build_dqn_state(lidar, pos, subgoal)
                action = self.dqn.act(state, eval_mode=False)
                angle = self.action_angles[action]
                step_vec = np.array([np.cos(angle), np.sin(angle)]) * self.cfg.MAX_STEP_SIZE
                new_pos = pos + step_vec
                new_pos = np.clip(new_pos, self.cfg.AGENT_RADIUS, self.cfg.ENV_SIZE-self.cfg.AGENT_RADIUS)
                collision = self.env.check_collision(new_pos)
                at_goal = np.linalg.norm(new_pos-goal) < self.cfg.GOAL_THRESHOLD
                # 奖励
                if at_goal: reward, done = 200.0, True
                elif collision: reward, done = -100.0, True
                else:
                    d_sub = np.linalg.norm(new_pos-subgoal)
                    sub_bonus = 10.0 if d_sub < 0.5 else 0.0
                    d_goal = np.linalg.norm(new_pos-goal)
                    progress = (prev_dist - d_goal) * 2.0
                    reward = progress + sub_bonus - 0.5
                    prev_dist = d_goal
                # 下一状态
                if not done:
                    nl = self.lidar.sense(new_pos, self.env.all_obstacles)
                    if path is not None and len(path) > 0:
                        min_d, nei = float('inf'), 0
                        for i, wp in enumerate(path):
                            d = np.linalg.norm(new_pos-wp)
                            if d < min_d: min_d, nei = d, i
                        ns_sub = path[min(len(path)-1, nei+5)]
                    else: ns_sub = goal
                    next_state = build_dqn_state(nl, new_pos, ns_sub)
                else: next_state = state.copy()
                # 存储 + 训练
                self.dqn.store_transition(state, action, reward, next_state, done)
                self.dqn.train_step()
                ep_reward += reward; pos = new_pos
                if done: break

            self.dqn.episode_count += 1
            self.dqn.decay_epsilon()
            if ep % self.cfg.DQN_TARGET_UPDATE == 0: self.dqn.update_target_network()

            episode_rewards.append(ep_reward)
            episode_success.append(1 if (at_goal and not collision) else 0)

            if ep % 20 == 0:
                sr = np.mean(episode_success[-20:]) * 100
                avg_r = np.mean(episode_rewards[-20:])
                print(f"  Ep {ep:4d}/{self.cfg.DQN_TRAIN_EPISODES} | SR: {sr:5.1f}% | "
                      f"Reward: {avg_r:6.1f} | Eps: {self.dqn.epsilon:.3f} | "
                      f"Time: {time.time()-start:.0f}s")
                if sr >= best_sr + 5:
                    best_sr = sr
                    os.makedirs(self.cfg.RESULTS_DIR, exist_ok=True)
                    self.dqn.save(os.path.join(self.cfg.RESULTS_DIR, "dqn_best.npz"))

        total = time.time()-start
        print(f"\n  Training done in {total:.0f}s | Best SR: {best_sr:.1f}%")
        best_path = os.path.join(self.cfg.RESULTS_DIR, "dqn_best.npz")
        if os.path.exists(best_path): self.dqn.load(best_path); print("  Loaded best model")
        self.dqn.epsilon = 0.03
        return self.dqn


# ============================================================================
# 11. 可视化
# ============================================================================
def plot_trajectory(config: Config, env: Environment, trajectory: list,
                    method: str, result: SimulationResult, astar_path=None, save_path=None):
    fig, ax = plt.subplots(figsize=(10,10))
    ax.set(xlim=(0,config.ENV_SIZE), ylim=(0,config.ENV_SIZE), aspect='equal',
           xlabel='X (m)', ylabel='Y (m)')
    ax.set_title(f'{method} Navigation Trajectory', fontsize=14); ax.grid(True, alpha=0.3)
    for obs in env.static_obstacles:
        ax.add_patch(Circle(obs['center'], obs['radius'], color='salmon', alpha=0.7, edgecolor='darkred'))
    for dobj in env.dynamic_obstacles:
        ax.add_patch(Circle(dobj['center'], dobj['radius'], color='crimson', alpha=0.6, edgecolor='darkred'))
    if astar_path is not None:
        ax.plot(astar_path[:,0], astar_path[:,1], '--', color='royalblue', lw=2, alpha=0.7, label='A* Path')
    if len(trajectory) > 0:
        traj = np.array(trajectory)
        ax.plot(traj[:,0], traj[:,1], '-', color='forestgreen', lw=2, alpha=0.8, label='Agent Trajectory')
    ax.plot(*config.START_POS, 'o', color='lime', ms=12, markeredgecolor='darkgreen', markeredgewidth=2, label='Start')
    ax.plot(*config.GOAL_POS, '*', color='gold', ms=20, markeredgecolor='darkgoldenrod', markeredgewidth=2, label='Goal')
    status = '✓ Success' if result.success else ('✗ Collision' if result.collision else '⚠ Timeout')
    ax.text(0.02, 0.98, f"Status: {status}\nSteps: {result.steps}\nPath: {result.path_length:.2f}m\nCA: {result.collision_alarms}",
            transform=ax.transAxes, va='top', fontsize=11, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax.legend(loc='lower right')
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    plt.tight_layout(); plt.close()


# ============================================================================
# 12. 主程序
# ============================================================================
def main():
    os.makedirs(Config.RESULTS_DIR, exist_ok=True)

    # 阶段1: 训练DQN
    train_env = Environment(Config)
    trainer = DQNTrainer(Config, train_env)
    agent = trainer.train()

    # 阶段2: 对比实验
    print(f"\n{'='*50}\n  Comparison: {Config.NUM_TEST_EPISODES} episodes each\n{'='*50}")
    methods = {}
    for name in ["Pure APF", "Pure A*", "Ours (A*+DQN)"]:
        res = []
        for i in range(Config.NUM_TEST_EPISODES):
            env = Environment(Config)
            sim = Simulation(Config, env)
            if name == "Pure APF": r = sim.run_apf()
            elif name == "Pure A*": r = sim.run_astar()
            else: r = sim.run_dqn(agent, eval_mode=True)
            res.append(r)
        methods[name] = res
        sr = sum(1 for r in res if r.success)/len(res)*100
        print(f"  {name:<20}: {sr:.1f}%")

    # 结果表格
    print(f"\n{'='*65}")
    print(f"  Table 1: Performance Comparison")
    print(f"{'='*65}")
    print(f"  {'Method':<22} | {'SR(%)':<8} | {'APL(m)':<10} | {'CA':<6} | {'Steps':<6}")
    print(f"  {'-':>60}")
    table_data = []
    for name, res_list in methods.items():
        sr = sum(1 for r in res_list if r.success)/len(res_list)*100
        apl = np.mean([r.path_length for r in res_list])
        ca = np.mean([r.collision_alarms for r in res_list])
        st = np.mean([r.steps for r in res_list])
        table_data.append((name, sr, apl, ca, st))
        print(f"  {name:<22} | {sr:>5.1f}% | {apl:>6.2f}  | {ca:>4.1f} | {st:>5.1f}")
    print(f"  {'-':>60}")

    # 保存
    with open(os.path.join(Config.RESULTS_DIR, "experiment_results.txt"), 'w') as f:
        for name, sr, apl, ca, st in table_data:
            f.write(f"{name:<22} | {sr:>5.1f}% | {apl:>6.2f}  | {ca:>4.1f} | {st:>5.1f}\n")

    # 轨迹图
    env_viz = Environment(Config)
    sim_viz = Simulation(Config, env_viz)
    result_viz = sim_viz.run_dqn(agent, eval_mode=True)
    planner_viz = AStarPlanner(Config, env_viz)
    path_viz = planner_viz.plan(Config.START_POS, Config.GOAL_POS)
    plot_trajectory(Config, env_viz, result_viz.trajectory,
                    "Ours (A*+DQN)", result_viz, path_viz,
                    os.path.join(Config.RESULTS_DIR, "navigation_result.png"))

    print(f"\n  Done! All results saved to {Config.RESULTS_DIR}/")

if __name__ == '__main__':
    main()
