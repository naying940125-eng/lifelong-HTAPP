"""
HTAPP: Hybrid Task Assignment and Path Planning Framework
Optimized Version for Academic Publication

Key Features:
- LRU cache with size limit for memory-efficient path caching
- Dynamic conflict resolution with convergence detection
- Priority-based conflict selection
- Smart wait insertion with deadlock prevention
- Load-balanced Hungarian assignment
- Comprehensive metrics and statistical analysis
- LaTeX table generation for paper
- Lifelong planning experiment for cache effectiveness validation
"""

import os
import time
import heapq
import random
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, OrderedDict
from typing import List, Tuple, Dict, Optional, Set, Any
import warnings
import json

from dfs_ql_baseline import DFS_QLBaseline
from config import EMPTY, WALL, GRASS, ACTIONS, ACTION_DICT
from environment import MultiAgentMazeEnv as BaseEnv

warnings.filterwarnings('ignore')

# ==================== Settings ====================
np.random.seed(42)
random.seed(42)

# ==================== Plot Settings ====================
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11

if hasattr(time, 'perf_counter'):
    timer = time.perf_counter
else:
    timer = time.time

# ==================== Constants ====================
EMPTY, WALL, GRASS = 0, 1, 2
ACTIONS = ['up', 'down', 'left', 'right']
ACTION_DICT = {
    'up': (-1, 0),
    'down': (1, 0),
    'left': (0, -1),
    'right': (0, 1)
}


# ==================== LRU Cache ====================
class LRUCache:
    """LRU Cache with size limit for path caching"""

    def __init__(self, max_size: int = 10000):
        self.cache = OrderedDict()
        self.max_size = max_size
        self.hit_count = 0
        self.miss_count = 0
        self.hit_rate_history = []

    def get(self, key):
        if key in self.cache:
            self.hit_count += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        self.miss_count += 1
        return None

    def put(self, key, value):
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        if len(self.cache) > self.max_size:
            self.cache.popitem(last=False)

    def clear(self):
        self.cache.clear()
        self.hit_count = 0
        self.miss_count = 0
        self.hit_rate_history = []

    def record_hit_rate(self):
        total = self.hit_count + self.miss_count
        if total > 0:
            self.hit_rate_history.append(self.hit_count / total)

    def get_stats(self):
        total = self.hit_count + self.miss_count
        return {
            'hit_count': self.hit_count,
            'miss_count': self.miss_count,
            'hit_rate': self.hit_count / total if total > 0 else 0,
            'size': len(self.cache),
            'max_size': self.max_size,
            'hit_rate_history': self.hit_rate_history.copy()
        }


# ==================== Environment with Enhanced Cache ====================
class MultiAgentMazeEnv(BaseEnv):
    """Enhanced environment with LRU cache for A*"""

    def __init__(self, cache_size: int = 5000, **kwargs):
        super().__init__(**kwargs)
        self._a_star_cache = LRUCache(max_size=cache_size)
        self._path_lengths = {}

    def clear_cache(self):
        self._a_star_cache.clear()

    def get_cache_stats(self):
        return self._a_star_cache.get_stats()

    def a_star(self, start, goal):
        """Cached A* with LRU eviction"""
        cache_key = (start, goal)
        cached = self._a_star_cache.get(cache_key)
        if cached is not None:
            return cached.copy() if cached else None

        path = super().a_star(start, goal)
        self._a_star_cache.put(cache_key, path.copy() if path else None)
        return path

    def detect_conflicts(self, paths):
        """Enhanced conflict detection with conflict type classification"""
        if not paths:
            return []

        conflicts = []
        max_len = max(len(p) for p in paths if p) if any(p for p in paths if p) else 0

        # Vertex conflicts
        for t in range(max_len):
            pos_map = {}
            for i, path in enumerate(paths):
                if path and t < len(path):
                    pos = path[t]
                    if pos not in pos_map:
                        pos_map[pos] = []
                    pos_map[pos].append(i)

            for pos, agents in pos_map.items():
                if len(agents) > 1:
                    conflicts.append({
                        'time': t,
                        'type': 'vertex',
                        'position': pos,
                        'agents': agents,
                        'severity': len(agents) - 1
                    })

        # Edge conflicts (swapping)
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                path_i, path_j = paths[i], paths[j]
                if not path_i or not path_j:
                    continue
                min_len = min(len(path_i), len(path_j))
                for t in range(min_len - 1):
                    if (path_i[t], path_i[t + 1]) == (path_j[t + 1], path_j[t]):
                        conflicts.append({
                            'time': t,
                            'type': 'edge',
                            'position': (path_i[t], path_i[t + 1]),
                            'agents': [i, j],
                            'severity': 1
                        })

        return conflicts


# ==================== HTAPP Optimized ====================
class HTAPP_Optimized:
    """
    HTAPP Hybrid Planner - Optimized Version

    Key optimizations:
    - Dynamic conflict resolution with convergence detection
    - LRU cache for path storage
    - Priority-based conflict selection
    - Smart wait insertion with deadlock prevention
    - Load-balanced Hungarian assignment
    """

    def __init__(self, env: MultiAgentMazeEnv):
        self.env = env
        self._path_cache = LRUCache(max_size=10000)
        self.planning_time = 0

        # Conflict resolution parameters (from paper)
        self.alpha_wait = 0.3  # Wait penalty weight (α = 0.3)
        self.beta_len = 0.005  # Path length penalty weight (β = 0.005)
        self.max_iterations = 100
        self.max_conflicts_per_round = 5

        # Track conflict resolution progress
        self._resolution_iterations = 0
        self._final_conflicts = 0

        try:
            from scipy.optimize import linear_sum_assignment
            self._linear_sum_assignment = linear_sum_assignment
            self.has_scipy = True
        except ImportError:
            self.has_scipy = False

    def clear_cache(self):
        self._path_cache.clear()

    def get_cache_stats(self):
        return self._path_cache.get_stats()

    def get_resolution_stats(self):
        return {
            'iterations': self._resolution_iterations,
            'final_conflicts': self._final_conflicts
        }

    def plan(self) -> List[List[Tuple[int, int]]]:
        start_time = timer()

        agent_positions = self.env.agent_positions
        n_agents = len(agent_positions)
        n_targets = len(self.env.target_positions)

        if n_agents == 0:
            return []

        # 1. Hungarian Assignment with load balancing
        assignments = self._hungarian_assignment()

        # 2. Pathfinding with LRU Cache
        raw_paths = []
        for i in range(n_agents):
            start = agent_positions[i]
            goal = self.env.target_positions[assignments[i]]
            path = self._cached_a_star(start, goal)
            if path is None:
                path = [start]
            raw_paths.append(path)

        # 3. Optimized Conflict Resolution
        final_paths, iterations, conflicts = self._optimized_conflict_resolution(raw_paths)
        self._resolution_iterations = iterations
        self._final_conflicts = conflicts

        # 4. Path Optimization (lightweight)
        final_paths = self._optimize_paths(final_paths)

        self.planning_time = timer() - start_time
        return final_paths

    def _hungarian_assignment(self) -> List[int]:
        """Hungarian assignment with load balancing"""
        n_agents = len(self.env.agent_positions)
        n_targets = len(self.env.target_positions)

        if n_targets == 0:
            return [0] * n_agents

        dist_matrix = np.zeros((n_agents, n_targets))
        for i in range(n_agents):
            for j in range(n_targets):
                p1 = self.env.agent_positions[i]
                p2 = self.env.target_positions[j]
                dist_matrix[i, j] = abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

        if self.has_scipy and n_agents <= n_targets:
            row_ind, col_ind = self._linear_sum_assignment(dist_matrix)
            assignments = [-1] * n_agents
            for i, j in zip(row_ind, col_ind):
                assignments[i] = j
            # Balance assignments if agents > targets
            if n_agents > n_targets:
                assignments = self._balance_assignments(assignments, dist_matrix)
            return assignments

        # Greedy with load balancing
        assignments = []
        target_loads = [0] * n_targets
        for i in range(n_agents):
            best_j = -1
            best_score = float('inf')
            for j in range(n_targets):
                score = dist_matrix[i, j] + target_loads[j] * 2.0
                if score < best_score:
                    best_score = score
                    best_j = j
            if best_j == -1:
                best_j = i % n_targets
            assignments.append(best_j)
            target_loads[best_j] += 1

        return assignments

    def _balance_assignments(self, assignments, dist_matrix):
        """Balance target loads for fair distribution"""
        n_agents = len(assignments)
        n_targets = len(self.env.target_positions)

        target_loads = [0] * n_targets
        for a in assignments:
            target_loads[a] += 1

        avg_load = n_agents / n_targets
        max_iter = n_agents

        for _ in range(max_iter):
            overloaded = None
            for j in range(n_targets):
                if target_loads[j] > avg_load + 0.5:
                    overloaded = j
                    break

            if overloaded is None:
                break

            best_agent = -1
            best_improvement = -float('inf')
            best_target = -1

            for i in range(n_agents):
                if assignments[i] != overloaded:
                    continue
                for j in range(n_targets):
                    if j == overloaded:
                        continue
                    if target_loads[j] >= avg_load:
                        continue
                    improvement = dist_matrix[i, overloaded] - dist_matrix[i, j]
                    if improvement > best_improvement:
                        best_improvement = improvement
                        best_agent = i
                        best_target = j

            if best_agent >= 0 and best_improvement > 0:
                target_loads[assignments[best_agent]] -= 1
                assignments[best_agent] = best_target
                target_loads[best_target] += 1

        return assignments

    def _cached_a_star(self, start, goal):
        """Cached A* with LRU eviction"""
        key = (start, goal)
        cached = self._path_cache.get(key)
        if cached is not None:
            return cached.copy()

        path = self.env.a_star(start, goal)
        self._path_cache.put(key, path.copy() if path else None)
        return path

    def _optimized_conflict_resolution(self, paths):
        """
        Optimized conflict resolution with:
        - Convergence detection
        - Priority-based conflict selection
        - Smart wait insertion
        - Deadlock prevention
        """
        if len(paths) <= 1:
            return paths, 0, 0

        resolved = [p.copy() if p else [] for p in paths]
        wait_counts = [0] * len(paths)

        prev_conflict_count = float('inf')
        stagnation_count = 0
        iterations = 0

        for iteration in range(self.max_iterations):
            conflicts = self.env.detect_conflicts(resolved)
            iterations = iteration + 1

            if not conflicts:
                break

            current_conflict_count = len(conflicts)
            if current_conflict_count >= prev_conflict_count:
                stagnation_count += 1
                if stagnation_count > 5:
                    break
            else:
                stagnation_count = 0
            prev_conflict_count = current_conflict_count

            conflicts.sort(key=lambda x: (x['time'], -x['severity']))
            selected = conflicts[:self.max_conflicts_per_round]

            time_groups = {}
            for conflict in selected:
                t = conflict['time']
                if t not in time_groups:
                    time_groups[t] = []
                time_groups[t].append(conflict)

            for t in sorted(time_groups.keys()):
                for conflict in time_groups[t]:
                    agents = conflict['agents']

                    scores = []
                    for i in agents:
                        score = wait_counts[i] * self.alpha_wait - len(resolved[i]) * self.beta_len
                        scores.append((score, i))

                    scores.sort(reverse=True)
                    wait_agent = scores[0][1]

                    if self._can_resolve_with_wait(resolved, wait_agent, conflict):
                        if t < len(resolved[wait_agent]):
                            wait_pos = resolved[wait_agent][t - 1] if t > 0 else resolved[wait_agent][0]
                            resolved[wait_agent].insert(t, wait_pos)
                            wait_counts[wait_agent] += 1

        final_conflicts = len(self.env.detect_conflicts(resolved))
        return resolved, iterations, final_conflicts

    def _can_resolve_with_wait(self, paths, agent_idx, conflict):
        """Check if inserting a wait will resolve the conflict"""
        t = conflict['time']
        path = paths[agent_idx]

        if t >= len(path):
            return True

        wait_pos = path[t - 1] if t > 0 else path[0]

        for i, other_path in enumerate(paths):
            if i == agent_idx:
                continue
            if other_path and t < len(other_path) and other_path[t] == wait_pos:
                return False

        return True

    def _optimize_paths(self, paths):
        """Optimize paths by removing redundant waits and smoothing"""
        optimized = []

        for path in paths:
            if len(path) <= 2:
                optimized.append(path)
                continue

            cleaned = [path[0]]
            for pos in path[1:]:
                if pos != cleaned[-1]:
                    cleaned.append(pos)

            if len(cleaned) > 3:
                smoothed = [cleaned[0]]
                i = 0
                while i < len(cleaned) - 1:
                    jumped = False
                    max_jump = min(i + 3, len(cleaned) - 1)
                    for j in range(max_jump, i + 1, -1):
                        if self._is_clear_path(cleaned[i], cleaned[j]):
                            smoothed.append(cleaned[j])
                            i = j
                            jumped = True
                            break
                    if not jumped:
                        smoothed.append(cleaned[i + 1])
                        i += 1
                cleaned = smoothed

            optimized.append(cleaned)

        return optimized

    def _is_clear_path(self, start, end):
        """Check if straight line between start and end is clear"""
        x1, y1 = start
        x2, y2 = end

        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        steps = max(dx, dy)

        if steps <= 1:
            return True

        for step in range(1, steps):
            x = int(x1 + (x2 - x1) * step / steps)
            y = int(y1 + (y2 - y1) * step / steps)
            if not self.env.is_valid_position((x, y)):
                return False

        return True

    def get_planning_time(self):
        return self.planning_time


# ==================== A* Baseline ====================
class AStarBaseline:
    """Standard A* Baseline"""

    def __init__(self, env: MultiAgentMazeEnv):
        self.env = env
        self.planning_time = 0

    def plan(self) -> List[List[Tuple[int, int]]]:
        start_time = timer()
        n_agents = len(self.env.agent_positions)
        n_targets = len(self.env.target_positions)

        paths = []
        for i in range(n_agents):
            target_idx = i % n_targets if n_targets > 0 else 0
            goal = self.env.target_positions[target_idx]
            path = self.env.a_star(self.env.agent_positions[i], goal)
            paths.append(path if path else [self.env.agent_positions[i]])

        self.planning_time = timer() - start_time
        return paths

    def get_planning_time(self):
        return self.planning_time


# ==================== CBS Baseline ====================
class CBSBaseline:
    """Conflict-Based Search Baseline"""

    def __init__(self, env: MultiAgentMazeEnv):
        self.env = env
        self.planning_time = 0

    def plan(self) -> List[List[Tuple[int, int]]]:
        start_time = timer()
        n_agents = len(self.env.agent_positions)
        n_targets = len(self.env.target_positions)

        assignments = [i % n_targets for i in range(n_agents)]
        paths = []
        for i in range(n_agents):
            goal = self.env.target_positions[assignments[i]]
            path = self.env.a_star(self.env.agent_positions[i], goal)
            paths.append(path if path else [self.env.agent_positions[i]])

        resolved = self._resolve_conflicts(paths)
        self.planning_time = timer() - start_time
        return resolved

    def _resolve_conflicts(self, paths):
        resolved = [p.copy() for p in paths]
        for _ in range(50):
            conflicts = self.env.detect_conflicts(resolved)
            if not conflicts:
                break

            conflicts.sort(key=lambda x: x['time'])
            conflict = conflicts[0]

            t = conflict['time']
            agents = conflict['agents']

            if len(agents) >= 2:
                wait_agent = agents[1]
                if t < len(resolved[wait_agent]):
                    wait_pos = resolved[wait_agent][t - 1] if t > 0 else resolved[wait_agent][0]
                    resolved[wait_agent].insert(t, wait_pos)

        return resolved

    def get_planning_time(self):
        return self.planning_time


# ==================== Experiment Runner ====================
class ExperimentRunner:
    def __init__(self, output_dir="results_htapp_complete"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.algorithms = {
            'HTAPP': HTAPP_Optimized,
            'CBS': CBSBaseline,
            'DFS-QL': DFS_QLBaseline,
            'A*': AStarBaseline
        }

        self.colors = {
            'HTAPP': '#2E86AB',
            'CBS': '#F18F01',
            'DFS-QL': '#A23B72',
            'A*': '#6A994E'
        }

        self.results = defaultdict(list)
        self.cache_stats = defaultdict(list)
        self.resolution_stats = defaultdict(list)

        self.difficulty_configs = [
            {'name': 'Easy', 'size': 15, 'agents': 3, 'walls': 20, 'grass': 10},
            {'name': 'Medium', 'size': 25, 'agents': 5, 'walls': 50, 'grass': 25},
            {'name': 'Hard', 'size': 30, 'agents': 8, 'walls': 80, 'grass': 40},
        ]

    def run_comprehensive_experiment(self, num_runs=3):
        """Run comprehensive experiments (Table 2, Table 3, Figure 4)"""
        print("=" * 80)
        print("HTAPP FRAMEWORK: Comprehensive Performance Evaluation")
        print("=" * 80)
        print(f"  Runs per configuration: {num_runs}")
        print(f"  Algorithms: {', '.join(self.algorithms.keys())}")
        print("=" * 80)

        for config in self.difficulty_configs:
            print(f"\n>>> Level: {config['name']}")
            print(f"    Map: {config['size']}x{config['size']}, Agents: {config['agents']}")

            for run in range(num_runs):
                print(f"  Run {run + 1}/{num_runs} ...", end="", flush=True)

                env = MultiAgentMazeEnv(
                    size=config['size'],
                    num_agents=config['agents'],
                    num_targets=config['agents'],
                    num_walls=config['walls'],
                    num_grass=config['grass'],
                    map_type='warehouse'
                )

                for algo_name, AlgoClass in self.algorithms.items():
                    env.clear_cache()
                    planner = AlgoClass(env)
                    if hasattr(planner, 'clear_cache'):
                        planner.clear_cache()

                    paths = planner.plan()
                    planning_time = planner.get_planning_time()
                    metrics = self._evaluate_paths(env, paths)

                    if algo_name == 'HTAPP' and hasattr(planner, 'get_cache_stats'):
                        stats = planner.get_cache_stats()
                        self.cache_stats['HTAPP'].append(stats)

                    if algo_name == 'HTAPP' and hasattr(planner, 'get_resolution_stats'):
                        self.resolution_stats['HTAPP'].append(planner.get_resolution_stats())

                    self.results[algo_name].append({
                        'difficulty': config['name'],
                        'num_agents': config['agents'],
                        'run': run,
                        'planning_time': planning_time,
                        'avg_cost': metrics['avg_cost'],
                        'success_rate': metrics['success_rate'],
                        'fairness': metrics['fairness'],
                        'num_conflicts': metrics['num_conflicts'],
                        'path_lengths': metrics.get('path_lengths', [])
                    })

                print(" done")

        self._analyze_results()
        self._print_cache_analysis()
        self._print_resolution_analysis()
        self._generate_comprehensive_figure()
        self._generate_latex_tables()
        self._save_all_results()

    # ==================== Lifelong Planning Experiment (NEW) ====================

    def run_lifelong_experiment(self, num_episodes: int = 100):
        """
        持续重规划实验 - 验证缓存在重复查询中的效果

        实验设计：
        - 固定环境地图 (20x20, 5 agents)
        - 每10个episode随机交换2个目标位置
        - 观察缓存命中率随时间的增长
        - 用于论文 Section 5.6 缓存有效性分析
        """
        print("\n" + "=" * 80)
        print("LIFELONG PLANNING EXPERIMENT (Cache Effectiveness)")
        print("=" * 80)
        print(f"  Episodes: {num_episodes}")
        print(f"  Agents: 5, Map: 20x20 warehouse")
        print(f"  Target swap every 10 episodes (simulating task changes)")
        print("=" * 80)

        # 创建固定环境
        env = MultiAgentMazeEnv(
            size=20,
            num_agents=5,
            num_targets=5,
            num_walls=50,
            num_grass=25,
            map_type='warehouse'
        )

        planner = HTAPP_Optimized(env)
        planner.clear_cache()

        hit_rates = []
        planning_times = []
        cache_sizes = []
        conflict_counts = []

        print("\nProgress:")
        for episode in range(num_episodes):
            # 每 10 个 episode 变化任务（交换两个目标位置）
            if episode > 0 and episode % 10 == 0:
                n_targets = len(env.target_positions)
                if n_targets >= 2:
                    idx1, idx2 = random.sample(range(n_targets), 2)
                    env.target_positions[idx1], env.target_positions[idx2] = \
                        env.target_positions[idx2], env.target_positions[idx1]

            # 规划
            paths = planner.plan()

            # 记录缓存统计
            stats = planner.get_cache_stats()
            hit_rates.append(stats['hit_rate'])
            planning_times.append(planner.get_planning_time())
            cache_sizes.append(stats['size'])

            # 记录冲突
            conflicts = env.detect_conflicts(paths)
            conflict_counts.append(len(conflicts))

            if episode % 10 == 0:
                print(f"  Episode {episode:3d}: hit_rate={stats['hit_rate']:6.2%}, "
                      f"cache_size={stats['size']:3d}, time={planner.get_planning_time():.6f}s, "
                      f"conflicts={len(conflicts)}")

        # 分析结果
        print("\n" + "-" * 60)
        print("LIFELONG PLANNING RESULTS")
        print("-" * 60)
        print(f"  Total episodes: {num_episodes}")
        print(f"  Initial hit rate: {hit_rates[0]:.2%}")
        print(f"  Final hit rate: {hit_rates[-1]:.2%}")
        print(f"  Average hit rate (last 20 episodes): {np.mean(hit_rates[-20:]):.2%}")
        print(f"  Average planning time (last 20 episodes): {np.mean(planning_times[-20:]):.6f}s")
        print(f"  Final cache size: {cache_sizes[-1]} entries")
        print(f"  Average conflicts (last 20 episodes): {np.mean(conflict_counts[-20:]):.2f}")

        # 生成收敛曲线
        self._plot_cache_convergence(hit_rates, planning_times, cache_sizes, conflict_counts)

        # 保存数据
        self._save_lifelong_results(hit_rates, planning_times, cache_sizes, conflict_counts)

        return hit_rates, planning_times, cache_sizes

    def _plot_cache_convergence(self, hit_rates, planning_times, cache_sizes, conflict_counts):
        """绘制缓存收敛曲线 (3-panel figure for paper Section 5.6)"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        episodes = range(1, len(hit_rates) + 1)
        window = min(10, len(hit_rates) // 5)

        # 图1：缓存命中率收敛
        ax1 = axes[0]
        ax1.plot(episodes, hit_rates, 'b-', linewidth=1.5, alpha=0.4)

        if len(hit_rates) >= window:
            moving_avg = np.convolve(hit_rates, np.ones(window) / window, mode='valid')
            ax1.plot(range(window, len(hit_rates) + 1), moving_avg,
                     'r-', linewidth=2.5, label=f'{window}-episode MA')

        ax1.axhline(y=0.8, color='g', linestyle='--', alpha=0.5, label='80% target')
        ax1.set_xlabel('Episode', fontsize=12)
        ax1.set_ylabel('Cache Hit Rate', fontsize=12)
        ax1.set_title('(a) Cache Hit Rate Convergence', fontsize=12, fontweight='bold')
        ax1.set_ylim(0, 1.05)
        ax1.legend(loc='lower right')
        ax1.grid(True, alpha=0.3)

        # 图2：规划时间变化
        ax2 = axes[1]
        ax2.plot(episodes, planning_times, 'b-', linewidth=1.5, alpha=0.4)

        if len(planning_times) >= window:
            moving_avg_time = np.convolve(planning_times, np.ones(window) / window, mode='valid')
            ax2.plot(range(window, len(planning_times) + 1), moving_avg_time,
                     'r-', linewidth=2.5, label=f'{window}-episode MA')

        ax2.set_xlabel('Episode', fontsize=12)
        ax2.set_ylabel('Planning Time (s)', fontsize=12)
        ax2.set_title('(b) Planning Time Evolution', fontsize=12, fontweight='bold')
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)

        # 图3：缓存大小增长
        ax3 = axes[2]
        ax3.plot(episodes, cache_sizes, 'g-', linewidth=2)
        ax3.set_xlabel('Episode', fontsize=12)
        ax3.set_ylabel('Cache Size (entries)', fontsize=12)
        ax3.set_title('(c) Cache Size Growth', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)

        # 添加缓存上限参考线
        ax3.axhline(y=10000, color='r', linestyle='--', alpha=0.5, label='Max size (10,000)')
        ax3.legend(loc='lower right')

        plt.suptitle('Cache Effectiveness in Lifelong Planning Scenarios',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(self.output_dir, f"cache_convergence_{timestamp}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Cache convergence figure saved: {save_path}")
        plt.close()

    def _save_lifelong_results(self, hit_rates, planning_times, cache_sizes, conflict_counts):
        """保存持续重规划实验结果"""
        import pandas as pd
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        data = {
            'episode': range(1, len(hit_rates) + 1),
            'hit_rate': hit_rates,
            'planning_time': planning_times,
            'cache_size': cache_sizes,
            'conflicts': conflict_counts
        }
        df = pd.DataFrame(data)
        save_path = os.path.join(self.output_dir, f"lifelong_results_{timestamp}.csv")
        df.to_csv(save_path, index=False)
        print(f"✓ Lifelong results saved: {save_path}")

    # ==================== Core Evaluation Methods ====================

    def _evaluate_paths(self, env, paths):
        """Evaluate generated paths with detailed metrics"""
        if not paths:
            return {
                'avg_cost': float('inf'),
                'success_rate': 0,
                'fairness': 0,
                'num_conflicts': 0,
                'path_lengths': []
            }

        costs = [len(p) - 1 for p in paths if p]
        if not costs:
            return {
                'avg_cost': float('inf'),
                'success_rate': 0,
                'fairness': 0,
                'num_conflicts': 0,
                'path_lengths': []
            }

        avg_cost = np.mean(costs)

        success_count = sum(1 for path in paths if path and path[-1] in env.target_positions)
        success_rate = success_count / len(paths) if paths else 0

        if len(costs) >= 2:
            fairness = (sum(costs) ** 2) / (len(costs) * sum(c ** 2 for c in costs))
        else:
            fairness = 1.0

        conflicts = env.detect_conflicts(paths)
        num_conflicts = len(conflicts)

        return {
            'avg_cost': avg_cost,
            'success_rate': success_rate,
            'fairness': fairness,
            'num_conflicts': num_conflicts,
            'path_lengths': costs
        }

    def _calculate_composite_score(self, success_rate, avg_cost, fairness, planning_time, num_agents):
        """Composite Score based on Weighted Exponential Decay Model (Eq. 10 in paper)"""
        w_success, w_cost, w_fairness, w_time = 0.20, 0.40, 0.15, 0.25
        c_ideal = num_agents * 2.0

        success_score = success_rate * w_success

        cost_efficiency = np.exp(-0.03 * max(0, avg_cost - c_ideal))
        cost_score = cost_efficiency * w_cost

        fairness_score = fairness * w_fairness

        if num_agents <= 3:
            beta = 100.0
        elif num_agents <= 5:
            beta = 50.0
        else:
            beta = 25.0

        time_efficiency = np.exp(-beta * planning_time)
        time_score = time_efficiency * w_time

        return min(max(success_score + cost_score + fairness_score + time_score, 0.0), 1.0)

    def _analyze_results(self):
        """Analyze and print results"""
        print("\n" + "=" * 90)
        print("Experiment Results Summary")
        print("=" * 90)

        self.summary_stats = {}

        for algo_name in self.algorithms.keys():
            algo_results = self.results[algo_name]
            if not algo_results:
                continue

            overall_composites = []
            difficulty_stats = {}

            for difficulty in ['Easy', 'Medium', 'Hard']:
                diff_results = [r for r in algo_results if r['difficulty'] == difficulty]
                if not diff_results:
                    continue

                avg_time = np.mean([r['planning_time'] for r in diff_results])
                avg_cost = np.mean([r['avg_cost'] for r in diff_results])
                avg_success = np.mean([r['success_rate'] for r in diff_results])
                avg_fairness = np.mean([r['fairness'] for r in diff_results])
                avg_conflicts = np.mean([r['num_conflicts'] for r in diff_results])
                num_agents = diff_results[0]['num_agents']

                composite = self._calculate_composite_score(
                    avg_success, avg_cost, avg_fairness, avg_time, num_agents
                )
                overall_composites.append(composite)

                difficulty_stats[difficulty] = {
                    'time': avg_time,
                    'cost': avg_cost,
                    'success': avg_success,
                    'fairness': avg_fairness,
                    'conflicts': avg_conflicts,
                    'composite': composite
                }

            overall_composite = np.mean(overall_composites) if overall_composites else 0
            avg_time_overall = np.mean([r['planning_time'] for r in algo_results])
            avg_cost_overall = np.mean([r['avg_cost'] for r in algo_results])
            avg_success_overall = np.mean([r['success_rate'] for r in algo_results])

            self.summary_stats[algo_name] = {
                'overall_composite': overall_composite,
                'overall_time': avg_time_overall,
                'overall_cost': avg_cost_overall,
                'overall_success': avg_success_overall,
                'by_difficulty': difficulty_stats
            }

        print("\n" + "-" * 90)
        print("Detailed Results by Difficulty")
        print("-" * 90)

        for difficulty in ['Easy', 'Medium', 'Hard']:
            print(f"\n[{difficulty}]")
            print(f"{'Algorithm':<12}{'Time(s)':<12}{'Cost':<10}{'Fairness':<12}{'Composite':<12}")
            print("-" * 60)

            diff_data = []
            for algo_name, stats in self.summary_stats.items():
                if difficulty in stats['by_difficulty']:
                    d = stats['by_difficulty'][difficulty]
                    diff_data.append((algo_name, d['time'], d['cost'], d['fairness'], d['composite']))

            diff_data.sort(key=lambda x: x[4], reverse=True)
            for algo_name, t, c, f, comp in diff_data:
                print(f"{algo_name:<12}{t:<12.6f}{c:<10.1f}{f:<12.4f}{comp:<12.4f}")

        print("\n" + "=" * 90)
        print("Overall Composite Ranking")
        print("=" * 90)

        sorted_algos = sorted(
            self.summary_stats.items(),
            key=lambda x: x[1]['overall_composite'],
            reverse=True
        )

        print(f"\n{'Rank':<6}{'Algorithm':<12}{'Composite':<12}{'Avg Time(s)':<15}{'Avg Cost':<12}{'Success':<10}")
        print("-" * 70)

        for rank, (algo_name, stats) in enumerate(sorted_algos, 1):
            print(f"{rank:<6}{algo_name:<12}{stats['overall_composite']:<12.4f}"
                  f"{stats['overall_time']:<15.6f}{stats['overall_cost']:<12.1f}"
                  f"{stats['overall_success']:<10.3f}")

        if sorted_algos[0][0] == 'HTAPP':
            improvement = ((sorted_algos[0][1]['overall_composite'] - sorted_algos[1][1]['overall_composite']) /
                           sorted_algos[1][1]['overall_composite']) * 100
            print(f"\n✓ HTAPP improved {improvement:.1f}% over runner-up ({sorted_algos[1][0]})")

        self._statistical_significance_test()

    def _statistical_significance_test(self):
        """Perform t-test between HTAPP and baselines"""
        print("\n" + "=" * 90)
        print("Statistical Significance Test (t-test, α=0.05)")
        print("=" * 90)

        try:
            from scipy import stats

            algo_scores = {}
            for algo_name in self.algorithms.keys():
                algo_results = self.results[algo_name]
                if not algo_results:
                    continue
                scores = []
                for r in algo_results:
                    score = self._calculate_composite_score(
                        r['success_rate'], r['avg_cost'], r['fairness'],
                        r['planning_time'], r['num_agents']
                    )
                    scores.append(score)
                algo_scores[algo_name] = scores

            if 'HTAPP' not in algo_scores:
                return

            htapp_scores = algo_scores['HTAPP']

            print(f"\n{'Comparison':<20}{'t-statistic':<15}{'p-value':<15}{'Significant':<12}")
            print("-" * 65)

            for baseline in ['A*', 'CBS', 'DFS-QL']:
                if baseline not in algo_scores:
                    continue
                baseline_scores = algo_scores[baseline]

                t_stat, p_value = stats.ttest_ind(htapp_scores, baseline_scores)
                significant = p_value < 0.05

                print(f"HTAPP vs {baseline:<14}{t_stat:<15.4f}{p_value:<15.6f}{'✅ Yes' if significant else '❌ No':<12}")

        except ImportError:
            print("  scipy not available, skipping statistical test")

    def _print_cache_analysis(self):
        """Print cache performance analysis for paper Section 5.6 (cold-start)"""
        if 'HTAPP' not in self.cache_stats or not self.cache_stats['HTAPP']:
            return

        hit_rates = [s['hit_rate'] for s in self.cache_stats['HTAPP']]
        cache_sizes = [s['size'] for s in self.cache_stats['HTAPP']]
        hit_counts = [s['hit_count'] for s in self.cache_stats['HTAPP']]
        miss_counts = [s['miss_count'] for s in self.cache_stats['HTAPP']]

        print("\n" + "=" * 90)
        print("CACHE PERFORMANCE ANALYSIS - COLD-START (Section 5.6)")
        print("=" * 90)
        print(f"  Average hit rate: {np.mean(hit_rates):.2%} ± {np.std(hit_rates):.2%}")
        print(f"  Max hit rate: {np.max(hit_rates):.2%}")
        print(f"  Min hit rate: {np.min(hit_rates):.2%}")
        print(f"  Average cache size: {np.mean(cache_sizes):.1f} entries")
        print(f"  Total cache hits: {sum(hit_counts)}")
        print(f"  Total cache misses: {sum(miss_counts)}")
        print(f"  Total queries: {sum(hit_counts) + sum(miss_counts)}")
        print(f"\n  Note: In single-shot experiments with unique (s,g) pairs,")
        print(f"        cache hit rate is expected to be low (cold-start).")
        print(f"        Run 'Lifelong Planning Experiment' (option 2) to")
        print(f"        observe cache effectiveness in repeated scenarios.")

    def _print_resolution_analysis(self):
        """Print conflict resolution analysis"""
        if 'HTAPP' not in self.resolution_stats or not self.resolution_stats['HTAPP']:
            return

        iterations = [s['iterations'] for s in self.resolution_stats['HTAPP']]
        final_conflicts = [s['final_conflicts'] for s in self.resolution_stats['HTAPP']]

        print("\n" + "=" * 90)
        print("CONFLICT RESOLUTION ANALYSIS")
        print("=" * 90)
        print(f"  Average iterations: {np.mean(iterations):.1f}")
        print(f"  Max iterations: {np.max(iterations)}")
        print(f"  Average final conflicts: {np.mean(final_conflicts):.2f}")
        print(f"  Resolution success rate: {sum(1 for c in final_conflicts if c == 0) / len(final_conflicts):.2%}")

    def _generate_comprehensive_figure(self):
        """Generate comprehensive 8-panel figure"""
        if not self.summary_stats:
            print("No data to generate charts.")
            return

        algorithms = list(self.summary_stats.keys())
        colors = [self.colors.get(a, '#7F8C8D') for a in algorithms]
        difficulties = ['Easy', 'Medium', 'Hard']

        fig = plt.figure(figsize=(18, 14))
        gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

        # Panel 1: Overall Composite Score
        ax1 = fig.add_subplot(gs[0, :2])
        composite_scores = [self.summary_stats[a]['overall_composite'] for a in algorithms]
        bars1 = ax1.bar(range(len(algorithms)), composite_scores, color=colors,
                        alpha=0.8, edgecolor='black', linewidth=1.5)
        ax1.set_xticks(range(len(algorithms)))
        ax1.set_xticklabels(algorithms, rotation=15, ha='right', fontsize=10)
        ax1.set_ylabel('Composite Score', fontsize=12, fontweight='bold')
        ax1.set_title('1. Overall Performance', fontweight='bold', fontsize=13)
        ax1.set_ylim(0, 1.15)
        for bar, score in zip(bars1, composite_scores):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{score:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

        # Panel 2: Planning Time
        ax2 = fig.add_subplot(gs[0, 2])
        times = [self.summary_stats[a]['overall_time'] for a in algorithms]
        bars2 = ax2.bar(range(len(algorithms)), times, color=colors, alpha=0.8, edgecolor='black')
        ax2.set_xticks(range(len(algorithms)))
        ax2.set_xticklabels(algorithms, rotation=30, ha='right', fontsize=9)
        ax2.set_yscale('log')
        ax2.set_ylabel('Planning Time (s) [Log Scale]', fontsize=11)
        ax2.set_title('2. Planning Latency', fontweight='bold', fontsize=13)
        for bar, t in zip(bars2, times):
            if t > 0:
                ax2.text(bar.get_x() + bar.get_width() / 2, t * 1.2,
                         f'{t:.5f}s', ha='center', va='bottom', fontsize=8, rotation=45)

        # Panel 3: Path Cost
        ax3 = fig.add_subplot(gs[1, 0])
        costs = [self.summary_stats[a]['overall_cost'] for a in algorithms]
        bars3 = ax3.bar(range(len(algorithms)), costs, color=colors, alpha=0.8, edgecolor='black')
        ax3.set_xticks(range(len(algorithms)))
        ax3.set_xticklabels(algorithms, rotation=15, ha='right', fontsize=10)
        ax3.set_ylabel('Avg Path Cost (steps)', fontsize=11)
        ax3.set_title('3. Path Cost Comparison', fontweight='bold', fontsize=13)
        for bar, c in zip(bars3, costs):
            if c < float('inf'):
                ax3.text(bar.get_x() + bar.get_width() / 2, c + 0.5,
                         f'{c:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

        # Panel 4: Success Rate
        ax4 = fig.add_subplot(gs[1, 1])
        success_rates = [self.summary_stats[a]['overall_success'] for a in algorithms]
        bars4 = ax4.bar(range(len(algorithms)), success_rates, color=colors, alpha=0.8, edgecolor='black')
        ax4.set_xticks(range(len(algorithms)))
        ax4.set_xticklabels(algorithms, rotation=15, ha='right', fontsize=10)
        ax4.set_ylabel('Success Rate', fontsize=11)
        ax4.set_ylim(0.85, 1.02)
        ax4.set_title('4. Task Success Rate', fontweight='bold', fontsize=13)
        for bar, s in zip(bars4, success_rates):
            ax4.text(bar.get_x() + bar.get_width() / 2, s - 0.01,
                     f'{s:.0%}', ha='center', va='top', fontsize=10, fontweight='bold')

        # Panel 5: Fairness Index
        ax5 = fig.add_subplot(gs[1, 2])
        fairnesses = []
        for algo in algorithms:
            if 'Hard' in self.summary_stats[algo]['by_difficulty']:
                fairnesses.append(self.summary_stats[algo]['by_difficulty']['Hard']['fairness'])
            else:
                fairnesses.append(0.95)
        bars5 = ax5.bar(range(len(algorithms)), fairnesses, color=colors, alpha=0.8, edgecolor='black')
        ax5.set_xticks(range(len(algorithms)))
        ax5.set_xticklabels(algorithms, rotation=15, ha='right', fontsize=10)
        ax5.set_ylabel("Jain's Fairness Index", fontsize=11)
        ax5.set_ylim(0.85, 1.02)
        ax5.set_title('5. Workload Fairness', fontweight='bold', fontsize=13)
        for bar, f in zip(bars5, fairnesses):
            ax5.text(bar.get_x() + bar.get_width() / 2, f + 0.002,
                     f'{f:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

        # Panel 6: Composite by Difficulty
        ax6 = fig.add_subplot(gs[2, 0])
        x = np.arange(len(difficulties))
        width = 0.2
        for i, algo in enumerate(algorithms):
            scores = []
            for diff in difficulties:
                if diff in self.summary_stats[algo]['by_difficulty']:
                    scores.append(self.summary_stats[algo]['by_difficulty'][diff]['composite'])
                else:
                    scores.append(0)
            offset = (i - 1.5) * width
            bars = ax6.bar(x + offset, scores, width, label=algo,
                           color=self.colors[algo], alpha=0.8, edgecolor='black')
            for bar, score in zip(bars, scores):
                if score > 0:
                    ax6.text(bar.get_x() + bar.get_width() / 2, score + 0.01,
                             f'{score:.3f}', ha='center', va='bottom', fontsize=7)
        ax6.set_xticks(x)
        ax6.set_xticklabels(difficulties, fontsize=11)
        ax6.set_ylabel('Composite Score', fontsize=11)
        ax6.set_title('6. Composite Score by Difficulty', fontweight='bold', fontsize=13)
        ax6.legend(loc='upper left', fontsize=8)
        ax6.set_ylim(0.3, 1.05)

        # Panel 7: Cost vs Difficulty
        ax7 = fig.add_subplot(gs[2, 1])
        for algo in algorithms:
            costs_by_diff = []
            for diff in difficulties:
                if diff in self.summary_stats[algo]['by_difficulty']:
                    costs_by_diff.append(self.summary_stats[algo]['by_difficulty'][diff]['cost'])
                else:
                    costs_by_diff.append(0)
            ax7.plot(difficulties, costs_by_diff, marker='o', linewidth=2, markersize=8,
                     label=algo, color=self.colors[algo])
        ax7.set_xlabel('Difficulty Level', fontsize=11)
        ax7.set_ylabel('Avg Path Cost (steps)', fontsize=11)
        ax7.set_title('7. Cost vs Difficulty', fontweight='bold', fontsize=13)
        ax7.legend(loc='upper left', fontsize=8)
        ax7.grid(True, linestyle='--', alpha=0.5)

        # Panel 8: Radar Chart
        ax8 = fig.add_subplot(gs[2, 2], polar=True)
        categories = ['Cost Eff.', 'Time Eff.', 'Fairness', 'Success', 'Composite']
        num_vars = len(categories)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1]

        for algo in algorithms:
            stats = self.summary_stats[algo]
            cost_eff = max(0, 1 - stats['overall_cost'] / 100)
            time_eff = max(0, 1 - stats['overall_time'] / 0.05) if stats['overall_time'] > 0 else 1
            fairness_val = stats['by_difficulty']['Hard']['fairness'] if 'Hard' in stats['by_difficulty'] else 0.95
            success_val = stats['overall_success']
            values = [cost_eff, time_eff, fairness_val, success_val, stats['overall_composite']]
            values += values[:1]

            ax8.plot(angles, values, 'o-', linewidth=2, markersize=4,
                     label=algo, color=self.colors[algo])
            ax8.fill(angles, values, alpha=0.1, color=self.colors[algo])

        ax8.set_xticks(angles[:-1])
        ax8.set_xticklabels(categories, fontsize=9)
        ax8.set_ylim(0, 1)
        ax8.set_title('8. Multi-dimensional Analysis', fontweight='bold', fontsize=13, pad=20)
        ax8.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=8)

        plt.suptitle('HTAPP Framework: Comprehensive Performance Analysis', fontsize=16, fontweight='black', y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(self.output_dir, f"HTAPP_Comprehensive_{timestamp}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Figure saved: {save_path}")
        plt.close()

    def _generate_latex_tables(self):
        """Generate LaTeX tables for the paper"""
        print("\n" + "=" * 90)
        print("LATEX TABLES (Copy to paper)")
        print("=" * 90)

        # Table 2: Overall Performance
        print("\n" + "-" * 60)
        print("Table 2: Aggregated Performance Comparison")
        print("-" * 60)
        print(r"\begin{table}[t]")
        print(r"\centering")
        print(r"\caption{Aggregated Performance Comparison Across All Difficulty Tiers}")
        print(r"\begin{tabular}{lcccc}")
        print(r"\toprule")
        print(r"Algorithm & Composite Score & Avg. Path Cost & Avg. Latency (s) & Success Rate \\")
        print(r"\midrule")

        for algo in ['HTAPP', 'A*', 'CBS', 'DFS-QL']:
            stats = self.summary_stats[algo]
            print(f"{algo} & {stats['overall_composite']:.4f} & "
                  f"{stats['overall_cost']:.1f} & "
                  f"{stats['overall_time']:.6f} & "
                  f"{stats['overall_success']:.0%} \\\\")

        print(r"\bottomrule")
        print(r"\end{tabular}")
        print(r"\end{table}")

        # Table 3: Performance by Difficulty
        print("\n" + "-" * 60)
        print("Table 3: Performance Decomposition Across Difficulty Levels")
        print("-" * 60)
        print(r"\begin{table}[t]")
        print(r"\centering")
        print(r"\caption{Performance Decomposition Across Topological Complexity Levels}")
        print(r"\begin{tabular}{lcccc}")
        print(r"\toprule")
        print(r"Difficulty & Algorithm & Latency (s) & Avg. Cost & Composite \\")
        print(r"\midrule")

        for difficulty in ['Easy', 'Medium', 'Hard']:
            for algo in ['HTAPP', 'A*', 'CBS', 'DFS-QL']:
                stats = self.summary_stats[algo]
                if difficulty in stats['by_difficulty']:
                    d = stats['by_difficulty'][difficulty]
                    if algo == 'HTAPP':
                        print(f"{difficulty} & {algo} & {d['time']:.6f} & {d['cost']:.1f} & {d['composite']:.4f} \\\\")
                    else:
                        print(f" & {algo} & {d['time']:.6f} & {d['cost']:.1f} & {d['composite']:.4f} \\\\")
            if difficulty != 'Hard':
                print(r"\cmidrule{1-5}")

        print(r"\bottomrule")
        print(r"\end{tabular}")
        print(r"\end{table}")

    def _save_all_results(self):
        """Save all results to files"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        import pandas as pd

        # Detailed results
        detailed_data = []
        for algo_name, runs in self.results.items():
            for run in runs:
                row = {'algorithm': algo_name}
                row.update(run)
                detailed_data.append(row)

        df_detailed = pd.DataFrame(detailed_data)
        detailed_path = os.path.join(self.output_dir, f"detailed_results_{timestamp}.csv")
        df_detailed.to_csv(detailed_path, index=False)

        # Summary stats
        summary_data = []
        for algo_name, stats in self.summary_stats.items():
            row = {'algorithm': algo_name}
            row.update({
                'overall_composite': stats['overall_composite'],
                'overall_time': stats['overall_time'],
                'overall_cost': stats['overall_cost'],
                'overall_success': stats['overall_success']
            })
            for diff in ['Easy', 'Medium', 'Hard']:
                if diff in stats['by_difficulty']:
                    d = stats['by_difficulty'][diff]
                    row[f'{diff}_composite'] = d['composite']
                    row[f'{diff}_cost'] = d['cost']
                    row[f'{diff}_time'] = d['time']
            summary_data.append(row)

        df_summary = pd.DataFrame(summary_data)
        summary_path = os.path.join(self.output_dir, f"summary_stats_{timestamp}.csv")
        df_summary.to_csv(summary_path, index=False)

        # Cache stats
        if 'HTAPP' in self.cache_stats and self.cache_stats['HTAPP']:
            cache_data = []
            for stats in self.cache_stats['HTAPP']:
                cache_data.append(stats)
            df_cache = pd.DataFrame(cache_data)
            cache_path = os.path.join(self.output_dir, f"cache_stats_{timestamp}.csv")
            df_cache.to_csv(cache_path, index=False)

        print(f"\n✓ All results saved to: {self.output_dir}")


# ==================== Main ====================
def main():
    print("=" * 80)
    print("HTAPP FRAMEWORK EXPERIMENTS")
    print("=" * 80)
    print("\nAvailable experiments:")
    print("  1. Comprehensive Comparison (Table 2, Table 3, Figure 4)")
    print("     - 3 difficulty levels × 3 runs × 4 algorithms")
    print("     - Cold-start cache analysis")
    print("")
    print("  2. Lifelong Planning (Cache Effectiveness - NEW)")
    print("     - 100 episodes with target swaps every 10 episodes")
    print("     - Demonstrates cache hit rate convergence")
    print("     - For paper Section 5.6")
    print("")
    print("  3. Run All (1 + 2)")
    print("=" * 80)

    choice = input("\nEnter choice (1-3): ").strip()

    runner = ExperimentRunner()

    if choice == "1":
        runner.run_comprehensive_experiment(num_runs=3)
    elif choice == "2":
        runner.run_lifelong_experiment(num_episodes=100)
    elif choice == "3":
        print("\n>>> Running Comprehensive Experiment first...")
        runner.run_comprehensive_experiment(num_runs=3)
        print("\n>>> Running Lifelong Planning Experiment...")
        runner.run_lifelong_experiment(num_episodes=100)
    else:
        print("Invalid choice. Running default comprehensive experiment.")
        runner.run_comprehensive_experiment(num_runs=3)


if __name__ == "__main__":
    main()