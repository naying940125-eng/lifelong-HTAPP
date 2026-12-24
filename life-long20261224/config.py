# config.py - 更新版本
"""
配置文件和常量定义 - 包含优化规划器配置
"""

import numpy as np

# ==================== 算法配置 ====================
ALGORITHM_NAMES = [
    "DFS",
    "Q-learning",
    "DFS-enhanced Q-learning",
    "Greedy",
    "Collaborative Planning",
    "Game Theory",
    "Nash Equilibrium",
    "Shapley Value",
    "Stackelberg",
    "CBS",              # Conflict-Based Search
    "ECBS",             # Enhanced CBS
    "M*",               # M*算法
    "AdaptiveHybrid",   # 原始自适应混合算法
    "OptimizedAdaptiveHybrid"  # 新增：优化版自适应混合算法
]

# 环境配置
ENV_CONFIGS = {
    'simple': {'size': 15, 'num_walls': 10, 'num_grass': 5, 'num_agents': 3},
    'moderate': {'size': 25, 'num_walls': 40, 'num_grass': 30, 'num_agents': 4},
    'complex': {'size': 30, 'num_walls': 80, 'num_grass': 50, 'num_agents': 5},
    'large_scale': {'size': 40, 'num_walls': 120, 'num_grass': 80, 'num_agents': 8}
}

# 原始自适应混合规划器配置
ADAPTIVE_HYBRID_CONFIG = {
    'use_attention': True,
    'use_meta_learning': True,
    'fairness_weight': 0.3,
    'efficiency_weight': 0.7,
    'exploration_rate': 0.1,
    'learning_rate': 0.01,
    'strategy_update_freq': 10,
    'performance_window': 20
}

# 优化版自适应混合规划器配置
OPTIMIZED_ADAPTIVE_HYBRID_CONFIG = {
    'time_weight': 0.35,           # 时间效率权重
    'fairness_weight': 0.30,       # 公平性权重
    'success_weight': 0.20,        # 成功率权重
    'cost_weight': 0.15,           # 成本权重
    'strategy_adaptation_rate': 0.1,
    'parallel_level': 2,           # 并行度
    'cache_enabled': True,         # 启用缓存
    'prune_factor': 1.5,           # 剪枝因子
    'max_wait_steps': 2,           # 最大等待步数
    'adaptive_threshold': 0.7,     # 自适应阈值
    'learning_decay': 0.99,        # 学习率衰减
    'exploration_rate': 0.1,       # 探索率
}

# ... [其余配置保持不变]

# 动作定义
ACTIONS = ['up', 'down', 'left', 'right']
ACTION_DICT = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}

# 地图元素定义
EMPTY = 0
WALL = 1
GRASS = 2
AGENT = 3
TARGET = 4

# 颜色映射
COLOR_MAP = {
    EMPTY: 'white',
    WALL: 'gray',
    GRASS: 'lightgreen',
    AGENT: 'blue',
    TARGET: 'green'
}

# 路径颜色和样式
PATH_COLORS = ['red', 'orange', 'purple', 'cyan', 'magenta', 'brown']
PATH_STYLES = ['-', '--', '-.', ':', (0, (3, 1, 1, 1)), (0, (5, 1))]

# 评估指标权重
METRIC_WEIGHTS = {
    'cost': 0.4,
    'makespan': 0.2,
    'fairness': 0.2,
    'success_rate': 0.1,
    'planning_time': 0.1
}

# 实验参数
EXPERIMENT_CONFIG = {
    'num_runs': 30,          # 统计显著性需要的运行次数
    'max_agents': 10,        # 最大智能体数量
    'timeout': 60,           # 超时时间（秒）
    'random_seeds': list(range(42, 72))  # 可重复的随机种子
}

# 文本常量（英文）
TEXTS = {
    'title': 'Adaptive Hybrid Multi-Agent Path Planning',
    'experiment_start': 'Starting comprehensive experiments...',
    'ablation_study': 'Running ablation study...',
    'statistical_test': 'Performing statistical tests...',
    'plot_generation': 'Generating publication-quality plots...',
    'saving_results': 'Saving results to: {}'
}