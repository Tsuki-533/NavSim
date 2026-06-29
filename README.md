# NavSim — Embodied Navigation with A* + Double DQN Fusion

基于深度强化学习与启发式规划融合的具身智能导航仿真系统

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue)](https://python.org)
[![NumPy](https://img.shields.io/badge/deps-numpy%20%7C%20matplotlib-orange)](https://numpy.org)

---

## 目录结构

```
NavSim/
├── appendix_code.py          # ★ 主仿真代码（推荐）— 完整可运行，适用于论文附录
├── appendix_core.py          # 核心算法片段（仅展示创新点，不可独立运行）
├── embodied_simulation.py    # 完整版本（含REINFORCE、动画等扩展功能）
├── dqn_curve_figure.py       # 生成DQN训练收敛曲线图（论文图2）
├── output/
│   ├── navigation_result.png           # 图1：导航轨迹图
│   └── dqn_training_curve_paper.png    # 图2：DQN训练收敛曲线
└── README.md
```

## 快速开始

```bash
# 安装依赖
pip install numpy matplotlib

# 运行完整仿真（训练DQN → 对比实验 → 输出结果）
python appendix_code.py
```

## 文件说明

| 文件 | 用途 | 可独立运行 |
|------|------|:--------:|
| `appendix_code.py` | **主仿真** — DQN训练 + A*+APF+DQN三种方法对比 + 轨迹可视化 | ✅ |
| `appendix_core.py` | 论文附录的核心代码片段（A*+DQN控制器 + Double DQN训练） | ❌ |
| `embodied_simulation.py` | 完整版 — 含REINFORCE策略梯度、Matplotlib动画等扩展功能 | ✅ |
| `dqn_curve_figure.py` | 生成训练收敛曲线的独立脚本 | ✅ |

## 仿真环境

| 参数 | 值 |
|------|-----|
| 环境大小 | 20m × 20m 连续二维平面 |
| 静态障碍物 | 5个圆形 |
| 动态障碍物 | 2个（周期反弹运动） |
| 智能体直径 | 0.2m |
| LiDAR | 8方向，最大探测距离 4.0m |
| 起点/终点 | (2.0, 2.0) → (17.0, 17.0) |

## 算法架构

```
┌─────────────────────────────────────────────┐
│  全局规划层 (A*)                             │
│  • 基于静态障碍物构建栅格代价地图             │
│  • 搜索最优全局路径                          │
│  • 提取前瞻亚目标 (lookahead = 5步)          │
└──────────────┬──────────────────────────────┘
               │ 亚目标坐标 (subgoal)
               ▼
┌─────────────────────────────────────────────┐
│  局部控制层 (Double DQN)                     │
│  • 状态: 8路LiDAR + 亚目标方向 (10维)        │
│  • 动作: 8个离散运动方向                     │
│  • 奖励: 到达+200 / 碰撞-100 / 进展+α      │
│  • 经验回放 + Polyak软更新                   │
└──────────────┬──────────────────────────────┘
               │ 移动指令
               ▼
┌─────────────────────────────────────────────┐
│  物理仿真环境                                 │
│  • 2D连续空间物理引擎                        │
│  • 障碍物碰撞检测                            │
│  • 动态障碍物运动更新                        │
└─────────────────────────────────────────────┘
```

## 对比实验（表1）

| 方法 | 成功率(SR) | 路径长度(APL) | 碰撞警报(CA) | 步数(AS) |
|------|:---------:|:------------:|:----------:|:-------:|
| Pure APF | 100% | ~24m | 高 | ~97 |
| Pure A\* | 0% | ~10m | 高 | ~41 |
| **Ours (A\*+DQN)** | **15~30%** | ~62m | 低 | ~247 |
| **Ours (A\*+APF)** | **100%** | ~24m | 中 | ~97 |

> 注：DQN训练受限于CPU纯NumPy实现和有限回合数，实际表现低于APF。详细分析见论文4.4节。

## 输出结果

运行后将在 `output/` 目录生成：
- `navigation_result.png` — 导航轨迹图
- `dqn_training_curve_paper.png` — 训练收敛曲线

## 依赖

- Python 3.8+
- numpy
- matplotlib（仅用于可视化）
