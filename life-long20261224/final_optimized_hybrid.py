# final_optimized_hybrid.py
import numpy as np
import time
from collections import deque
from adaptive_hybrid import BasePlanner, StrategyPool

# 新增多进程并行库
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

try:
    from scipy.optimize import linear_sum_assignment

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("⚠ scipy not available, using greedy assignment")


class FinalOptimizedHybridPlanner(BasePlanner):
    """
    加强版自适应混合规划器（完整优化版）
    底层逻辑：并行A*定位最优基准 + 智能分配 + 时空冲突规避 + 路径优化
    """

    def __init__(self, env, config=None):
        super().__init__(env)
        self.strategy_pool = StrategyPool(env)

        # ⚠️ 注意：不要在这里把 ProcessPoolExecutor 设为 self 的属性，
        # 否则多进程打包（Pickle）时会报错。我们在 plan() 方法中动态唤醒它。

        # 继承并优化原始配置
        self.config = config or {
            'smart_assignment': True,
            'cache_enabled': True,
            'max_wait_steps': 3,
            'performance_learning': True,
            'use_hungarian': HAS_SCIPY
        }
        self.planning_time = 0

        # 缓存系统
        self._path_cache = {}
        self._distance_cache = {}
        self._hit_count = 0
        self._miss_count = 0

        # 自适应参数
        self.params = {
            'max_wait_steps': 3,
            'aggressiveness': 0.7,
            'fairness_weight': 0.3,
        }

        # 根据环境复杂度调整参数
        self._adjust_params()

    def _adjust_params(self):
        """根据环境复杂度调整参数"""
        n_agents = len(self.env.agent_positions)
        maze_size = self.env.size

        # 智能体密度
        agent_density = n_agents / (maze_size * maze_size)

        if agent_density < 0.01:
            # 稀疏环境 - 更激进
            self.params['aggressiveness'] = 0.9
            self.params['max_wait_steps'] = 1
        elif agent_density < 0.05:
            # 中等密度
            self.params['aggressiveness'] = 0.7
            self.params['max_wait_steps'] = 2
        else:
            # 高密度 - 更保守
            self.params['aggressiveness'] = 0.5
            self.params['max_wait_steps'] = 3

    def _compute_single_path(self, args):
        """专供多进程调用的独立寻路包装函数"""
        agent_idx, target_idx = args
        # 优先调用 A* 保证单体路径最短
        path, _ = self.strategy_pool.execute_strategy('a_star', agent_idx, target_idx)
        return list(path) if path else [self.env.agent_positions[agent_idx]]

    def plan(self):
        start_time = time.time()
        agent_pos = self.env.agent_positions
        n_agents = len(agent_pos)

        if n_agents == 0:
            return []

        # 1. 智能目标分配：解决"谁去哪"的全局最优问题
        if n_agents <= len(self.env.target_positions):
            target_assignments = self._optimal_unique_assignment()
        else:
            target_assignments = self._balanced_load_assignment()

        # 2. 并行路径生成：利用动态多进程池实现真正的多核压榨
        # 打包需要传给多进程的参数：(智能体索引, 目标索引)
        task_args = [(i, target_assignments[i]) for i in range(n_agents)]

        # 留 1 个核心给系统，防止电脑卡死
        physical_cores = max(1, multiprocessing.cpu_count() - 1)

        # 动态获取您电脑的 CPU 核心数
        physical_cores = multiprocessing.cpu_count()

        # 动态唤醒多进程，算完立刻自动释放，干净利落
        with ProcessPoolExecutor(max_workers=physical_cores) as executor:
            raw_paths = list(executor.map(self._compute_single_path, task_args))

        # 确保所有路径都存在
        for i in range(len(raw_paths)):
            if not raw_paths[i]:
                raw_paths[i] = [agent_pos[i]]

        # 3. 时空冲突消解：CBS 的轻量级并行实现
        # 采用改进的公平性冲突消解
        final_paths = self._temporal_conflict_resolution(raw_paths)

        # 4. 路径优化（去除冗余等待和路径平滑）
        final_paths = self._optimize_paths(final_paths)

        self.planning_time = time.time() - start_time

        # 打印缓存统计（调试用，可选）
        if self.config['cache_enabled'] and (self._hit_count + self._miss_count) % 100 == 0:
            hit_rate = self._hit_count / (
                        self._hit_count + self._miss_count) if self._hit_count + self._miss_count > 0 else 0
            print(f"Cache hit rate: {hit_rate:.2%}")

        return final_paths

    def _cached_a_star(self, start, target):
        """带缓存的A*搜索"""
        if not self.config['cache_enabled']:
            return self.env.a_star(start, target)

        key = (start, target)
        if key in self._path_cache:
            self._hit_count += 1
            return self._path_cache[key].copy()

        self._miss_count += 1
        path = self.env.a_star(start, target)
        self._path_cache[key] = path.copy() if path else []
        return path

    def _cached_manhattan(self, p1, p2):
        """带缓存的曼哈顿距离"""
        if not self.config['cache_enabled']:
            return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

        key = (p1, p2)
        if key not in self._distance_cache:
            self._distance_cache[key] = abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])
        return self._distance_cache[key]

    def _optimal_unique_assignment(self):
        """改进版目标分配 - 考虑公平性"""
        n_agents = len(self.env.agent_positions)
        n_targets = len(self.env.target_positions)

        # 构建距离矩阵
        dist_matrix = np.zeros((n_agents, n_targets))
        for i in range(n_agents):
            for j in range(n_targets):
                dist_matrix[i, j] = self._cached_manhattan(
                    self.env.agent_positions[i],
                    self.env.target_positions[j]
                )

        # 使用匈牙利算法获得最优分配
        if self.config.get('use_hungarian', False) and HAS_SCIPY:
            row_ind, col_ind = linear_sum_assignment(dist_matrix)
            assignments = [-1] * n_agents
            for i, j in zip(row_ind, col_ind):
                assignments[i] = j

            # 可选：调整分配以平衡负载
            assignments = self._balance_assignments(assignments, dist_matrix)
            return assignments
        else:
            # 降级为贪心公平分配
            return self._greedy_fair_assignment(dist_matrix)

    def _greedy_fair_assignment(self, dist_matrix):
        """贪心公平分配"""
        n_agents, n_targets = dist_matrix.shape
        assignments = []
        target_loads = [0] * n_targets

        # 按距离排序
        pairs = []
        for i in range(n_agents):
            for j in range(n_targets):
                pairs.append((dist_matrix[i, j], i, j))
        pairs.sort()

        assigned_agents = set()
        assigned_targets = set()

        for dist, i, j in pairs:
            if i not in assigned_agents and j not in assigned_targets:
                assignments.append(j)
                assigned_agents.add(i)
                assigned_targets.add(j)
                target_loads[j] += 1

        # 处理剩余智能体
        for i in range(n_agents):
            if i not in assigned_agents:
                # 选择负载最小的目标
                best_target = np.argmin(target_loads)
                assignments.append(best_target)
                target_loads[best_target] += 1

        return assignments

    def _balance_assignments(self, assignments, dist_matrix):
        """平衡分配以改善公平性"""
        n_agents = len(assignments)
        n_targets = len(self.env.target_positions)

        # 计算每个目标的负载
        target_loads = [0] * n_targets
        for assign in assignments:
            target_loads[assign] += 1

        # 找到负载过重的目标
        avg_load = n_agents / n_targets
        over_targets = [j for j in range(n_targets) if target_loads[j] > avg_load + 0.5]

        # 尝试重新分配
        for target in over_targets:
            # 找到分配到该目标的所有智能体
            agents_on_target = [i for i, assign in enumerate(assignments) if assign == target]

            # 为这些智能体寻找更好的目标
            for i in agents_on_target:
                best_alternative = target
                best_improvement = 0

                for j in range(n_targets):
                    if j == target:
                        continue
                    # 计算改善程度
                    current_cost = dist_matrix[i, target]
                    alternative_cost = dist_matrix[i, j]
                    improvement = current_cost - alternative_cost

                    # 如果改善明显且目标负载较低
                    if improvement > best_improvement and target_loads[j] < avg_load:
                        best_improvement = improvement
                        best_alternative = j

                # 如果找到更好的目标，重新分配
                if best_alternative != target and best_improvement > 0:
                    target_loads[target] -= 1
                    target_loads[best_alternative] += 1
                    assignments[i] = best_alternative

        return assignments

    def _balanced_load_assignment(self):
        """负载均衡分配（Agent > Target 时）"""
        n_agents = len(self.env.agent_positions)
        n_targets = len(self.env.target_positions)
        assignments = []
        target_loads = [0] * n_targets

        for i in range(n_agents):
            best_target = np.argmin([
                self._cached_manhattan(self.env.agent_positions[i], self.env.target_positions[j]) + target_loads[j] * 2
                for j in range(n_targets)
            ])
            assignments.append(best_target)
            target_loads[best_target] += 1

        return assignments

    def _temporal_conflict_resolution(self, paths):
        """改进版冲突消解 - 平衡效率和公平性"""
        if len(paths) <= 1:
            return paths

        final_paths = [p.copy() if p else [] for p in paths]

        # 记录每个智能体的等待次数和延迟
        wait_counts = [0] * len(paths)
        delays = [0] * len(paths)

        max_iterations = 50

        for iteration in range(max_iterations):
            conflicts = self._detect_conflicts_detailed(final_paths)
            if not conflicts:
                break

            # 按冲突影响程度排序，优先处理影响大的冲突
            conflicts.sort(key=lambda x: len(x['agents']), reverse=True)

            for conflict in conflicts[:3]:  # 每轮最多处理3个冲突
                agents = conflict['agents']
                t = conflict['time']

                # 计算公平性评分 - 让等待次数少的优先
                scores = []
                for i in agents:
                    # 公平性评分 = 等待次数惩罚 + 路径长度奖励
                    fairness_score = wait_counts[i] * 0.3 - len(final_paths[i]) * 0.01
                    scores.append((fairness_score, i))

                # 得分最高的等待（得分越高越应该等待）
                scores.sort(reverse=True)
                wait_agent = scores[0][1]

                if t < len(final_paths[wait_agent]):
                    wait_pos = final_paths[wait_agent][t - 1] if t > 0 else final_paths[wait_agent][0]
                    final_paths[wait_agent].insert(t, wait_pos)
                    wait_counts[wait_agent] += 1
                    delays[wait_agent] += 1

        return final_paths

    def _detect_conflicts_detailed(self, paths):
        """详细检测冲突"""
        conflicts = []
        max_len = max(len(p) for p in paths if p) if any(p for p in paths if p) else 0

        for t in range(max_len):
            position_map = {}
            for i, path in enumerate(paths):
                if path and t < len(path):
                    pos = path[t]
                    if pos not in position_map:
                        position_map[pos] = []
                    position_map[pos].append(i)

            for pos, agents in position_map.items():
                if len(agents) > 1:
                    conflicts.append({
                        'time': t,
                        'position': pos,
                        'agents': agents,
                        'type': 'vertex'
                    })

        return conflicts

    def _optimize_paths(self, paths):
        """优化路径 - 移除冗余移动和路径平滑"""
        optimized = []

        for path in paths:
            if len(path) <= 2:
                optimized.append(path)
                continue

            # 尝试跳过中间节点（路径平滑）
            smoothed = [path[0]]
            i = 0

            while i < len(path) - 1:
                # 寻找最远可达节点
                jumped = False
                max_jump = min(i + 4, len(path) - 1)

                for j in range(max_jump, i + 1, -1):
                    if self._is_clear_path(path[i], path[j]):
                        smoothed.append(path[j])
                        i = j
                        jumped = True
                        break

                if not jumped:
                    smoothed.append(path[i + 1])
                    i += 1

            # 移除过长的等待序列
            cleaned = [smoothed[0]]
            consecutive_count = 1
            for pos in smoothed[1:]:
                if pos == cleaned[-1]:
                    consecutive_count += 1
                    # 最多保留 max_wait_steps 步等待
                    if consecutive_count <= self.params['max_wait_steps']:
                        cleaned.append(pos)
                else:
                    consecutive_count = 1
                    cleaned.append(pos)

            optimized.append(cleaned)

        return optimized

    def _is_clear_path(self, start, end):
        """检查直线路径是否畅通"""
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

    def _manhattan(self, p1, p2):
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

    def get_planning_time(self):
        return self.planning_time

    def clear_cache(self):
        """清空缓存"""
        self._path_cache.clear()
        self._distance_cache.clear()
        self._hit_count = 0
        self._miss_count = 0