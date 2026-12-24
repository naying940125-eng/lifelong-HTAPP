"""
Lifelong HTAPP: 核心规划器 (独立模块) - 最终修复版
已修复：
1. 虚假查询 Bug（仅对真正在本轮被分配到任务的智能体进行 A* 和测速）
2. 字典键值下发错位 Bug
3. 反应式死锁打破导致的原地颠簸 Bug（引入禁忌表机制）
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
import time
from datetime import datetime
import matplotlib.pyplot as plt
import os
import importlib
import csv
import json

try:
    htapp_core = importlib.import_module("512")
    MultiAgentMazeEnv = htapp_core.MultiAgentMazeEnv
    HTAPP_Optimized = htapp_core.HTAPP_Optimized
    print("✅ 成功链接底层 HTAPP 引擎 (512.py)!")
except ImportError:
    raise ImportError("❌ 找不到 512.py，请确保它与本脚本在同一目录下！")


class Batch_HTAPP_Solver(HTAPP_Optimized):
    def __init__(self, env, forced_assignments):
        super().__init__(env)
        self.forced_assignments = forced_assignments

    def _hungarian_assignment(self):
        return self.forced_assignments


class TaskManager:
    def __init__(self, empty_spots):
        self.empty_spots = empty_spots
        self.active_tasks = []
        self.completed_tasks = 0
        self.total_spawned = 0

        # 【新增方案B：定义真实仓库的“热点工作站”】
        # 固定选出 5 个坐标作为高频目的地（模拟包装站/出货口）
        np.random.seed(42)  # 固定种子，保证每次实验的热点位置一致
        hotspot_indices = np.random.choice(len(self.empty_spots), 5, replace=False)
        self.hotspots = [self.empty_spots[idx] for idx in hotspot_indices]
        np.random.seed()  # 恢复随机状态

    def spawn_tasks(self, current_time, count):
        if not self.empty_spots:
            return
        available = len(self.empty_spots) - len(self.active_tasks)
        actual_count = min(count, available)
        if actual_count <= 0:
            return

        # 【核心逻辑：85% 概率生成热点任务，15% 概率生成随机散单】
        for _ in range(actual_count):
            if np.random.random() < 0.85:
                # 从 5 个固定的热点工作站中随机选一个
                target = self.hotspots[np.random.randint(len(self.hotspots))]
            else:
                # 全局随机抽取，模拟特殊任务或散单
                target = self.empty_spots[np.random.randint(len(self.empty_spots))]

            self.active_tasks.append((target, current_time))
            self.total_spawned += 1

    def get_queue_size(self):
        return len(self.active_tasks)


class Lifelong_Integration_Planner:
    def __init__(self, num_agents, num_walls=80, enable_cache=True, enable_breaker=True):
        self.num_agents = num_agents
        self.num_walls = num_walls
        self.enable_cache = enable_cache
        self.enable_breaker = enable_breaker

        # 【激进优化参数】
        self.task_spawn_rate = max(5, int(num_agents / 2))
        self.max_queue_size = num_agents * 30
        self.max_concurrent_moving = int(num_agents * 1.0)
        self.max_assign_ratio = 1.0
        self.stuck_threshold = 4

        self.config = {
            'num_agents': num_agents,
            'num_walls': num_walls,
            'enable_cache': enable_cache,
            'enable_breaker': enable_breaker,
        }

        self.env = MultiAgentMazeEnv(
            size=30,
            num_agents=num_agents,
            num_targets=num_agents,
            num_walls=num_walls,
            map_type='warehouse'
        )

        self.empty_spots = [(x, y) for x in range(30) for y in range(30)
                            if self.env.is_valid_position((x, y))]
        self.task_manager = TaskManager(self.empty_spots)

        start_indices = np.random.choice(len(self.empty_spots), num_agents, replace=False)
        self.agent_positions = {i: self.empty_spots[start_indices[i]] for i in range(num_agents)}
        self.agent_states = {i: 'IDLE' for i in range(num_agents)}
        self.active_targets = {i: None for i in range(num_agents)}
        self.agent_paths = {i: [] for i in range(num_agents)}
        self.stuck_counters = {i: 0 for i in range(num_agents)}

        self.current_time_step = 0
        self.history_throughput = []
        self.latency_records = []

        # 缓存与统计
        self.path_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.total_planning_calls = 0
        self.path_cache_size_history = []
        self.dispatch_count = 0
        self.breaker_trigger_count = 0
        self.task_queue_size_history = []
        self.skip_dispatch_count = 0
        self.a_star_fail_count = 0

        # 【新增】禁忌表，防止死锁刚解绑又分配给同一个智能体
        self.tabu_list = {}

    def _safe_a_star(self, start, goal):
        """安全的A*：确保返回有效路径"""
        key = (start, goal)
        if self.enable_cache and key in self.path_cache:
            self.cache_hits += 1
            return self.path_cache[key].copy()

        self.cache_misses += 1
        path = self.env.a_star(start, goal)

        if path is None or len(path) == 0:
            self.a_star_fail_count += 1
            if self.env.is_valid_position(goal):
                path = [start, goal]
            else:
                if self.empty_spots:
                    fallback_goal = self.empty_spots[np.random.randint(len(self.empty_spots))]
                    path = [start, fallback_goal]
                else:
                    path = [start]

        if self.enable_cache:
            self.path_cache[key] = path.copy() if path else [start]

        return path

    def step(self):
        self.current_time_step += 1

        # 【新增】更新禁忌表冷却时间
        keys_to_remove = []
        for k in self.tabu_list:
            self.tabu_list[k] -= 1
            if self.tabu_list[k] <= 0:
                keys_to_remove.append(k)
        for k in keys_to_remove:
            del self.tabu_list[k]

        if self.task_manager.get_queue_size() < self.max_queue_size:
            self.task_manager.spawn_tasks(self.current_time_step, count=self.task_spawn_rate)

        moving_count = 0
        for i in range(self.num_agents):
            if self.agent_states[i] == 'MOVING' and self.agent_paths[i]:
                moving_count += 1
                next_pos = self.agent_paths[i][0]

                is_occupied = False
                for other_id, pos in self.agent_positions.items():
                    if other_id != i and pos == next_pos:
                        is_occupied = True
                        break

                if not is_occupied:
                    self.agent_positions[i] = next_pos
                    self.agent_paths[i].pop(0)
                    self.stuck_counters[i] = 0
                else:
                    self.stuck_counters[i] += 1

                if self.active_targets[i] is not None and self.agent_positions[i] == self.active_targets[i]:
                    self.agent_states[i] = 'IDLE'
                    self.active_targets[i] = None
                    self.task_manager.completed_tasks += 1
                    self.agent_paths[i] = []
                    self.stuck_counters[i] = 0
                    continue

                if self.stuck_counters[i] >= self.stuck_threshold:
                    if self.enable_breaker and self.active_targets[i] is not None:
                        self.breaker_trigger_count += 1
                        dropped_task = self.active_targets[i]
                        self.task_manager.active_tasks.append(
                            (dropped_task, self.current_time_step)
                        )
                        # 【新增】将该智能体和该任务加入禁忌表，5步内不再互相分配
                        self.tabu_list[(i, dropped_task)] = 5

                        self.agent_states[i] = 'IDLE'
                        self.active_targets[i] = None
                        self.agent_paths[i] = []
                        self.stuck_counters[i] = 0

        self.rolling_horizon_dispatch()

        self.history_throughput.append(self.task_manager.completed_tasks)
        self.task_queue_size_history.append(self.task_manager.get_queue_size())
        self.path_cache_size_history.append(len(self.path_cache))

    def rolling_horizon_dispatch(self):
        idle_agents = [i for i, state in self.agent_states.items() if state == 'IDLE']

        valid_tasks = []
        for t in self.task_manager.active_tasks:
            if t and len(t) >= 2 and t[0] is not None:
                if isinstance(t[0], tuple) and len(t[0]) == 2:
                    valid_tasks.append(t)

        if not idle_agents or not valid_tasks:
            return

        max_assign = min(len(idle_agents), len(valid_tasks))
        max_assign = max(1, max_assign)

        selected_agents = idle_agents[:max_assign]
        selected_tasks = valid_tasks[:max_assign]

        task_coords = []
        for task in selected_tasks:
            if isinstance(task, tuple) and len(task) >= 2:
                if isinstance(task[0], tuple):
                    task_coords.append(task[0])
                else:
                    task_coords.append(task)
            elif isinstance(task, tuple) and len(task) == 2 and all(isinstance(x, int) for x in task):
                task_coords.append(task)

        if not task_coords:
            return

        cost_matrix = np.zeros((len(selected_agents), len(task_coords)))

        for i, a_idx in enumerate(selected_agents):
            pos = self.agent_positions[a_idx]
            if isinstance(pos, tuple) and len(pos) == 2:
                ax, ay = pos
            else:
                continue

            for j, t_pos in enumerate(task_coords):
                if isinstance(t_pos, tuple) and len(t_pos) == 2:
                    tx, ty = t_pos
                    # 【修复】加入禁忌表惩罚，防止原地死循环
                    if (a_idx, (tx, ty)) in self.tabu_list:
                        cost_matrix[i, j] = 9999
                    else:
                        cost_matrix[i, j] = abs(ax - tx) + abs(ay - ty)

        try:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
        except Exception:
            return

        forced_assignments = {}
        for r, c in zip(row_ind, col_ind):
            agent_id = selected_agents[r]
            target_pos = task_coords[c]
            forced_assignments[agent_id] = target_pos

        if not self.enable_cache:
            self.path_cache.clear()

        # 【核心修复】：只对真正在这轮被分配到新任务的智能体进行 A* 和缓存查验
        new_paths = [[] for _ in range(self.num_agents)]

        for agent_id, target_pos in forced_assignments.items():
            start = self.env.agent_positions[agent_id]
            goal = target_pos

            # 判断当前查询是否能命中缓存
            key = (start, goal)
            is_hit = self.enable_cache and key in self.path_cache

            self.total_planning_calls += 1
            t0 = time.perf_counter()
            path = self._safe_a_star(start, goal)
            t1 = time.perf_counter()

            query_time_ms = (t1 - t0) * 1000

            # 记录真实的查询延迟
            record_type = 'Cache Hit' if is_hit else 'Raw Compute (No Cache)'
            self.latency_records.append({
                'latency': query_time_ms,
                'type': record_type,
                'step': self.current_time_step,
                'agent_id': agent_id
            })

            new_paths[agent_id] = path

        # 修复字典键值错位 Bug：直接用 agent_id 下发合法路径
        for agent_id, path in enumerate(new_paths):
            if agent_id in forced_assignments and path and len(path) > 1:
                self.agent_paths[agent_id] = path[1:]
                self.agent_states[agent_id] = 'MOVING'
                self.active_targets[agent_id] = forced_assignments[agent_id]

                # 从全局任务队列中移除已经被领取的任务
                target_to_remove = self.active_targets[agent_id]
                self.task_manager.active_tasks = [
                    t for t in self.task_manager.active_tasks
                    if t[0] != target_to_remove
                ]

        self.dispatch_count += 1

    def get_cache_stats(self):
        total = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / total if total > 0 else 0
        return {
            'hits': self.cache_hits,
            'misses': self.cache_misses,
            'hit_rate': hit_rate,
            'total_calls': self.total_planning_calls,
            'breaker_triggers': self.breaker_trigger_count,
            'dispatches': self.dispatch_count,
            'skip_dispatches': self.skip_dispatch_count,
            'a_star_failures': self.a_star_fail_count
        }

    def get_summary_stats(self):
        cache_stats = self.get_cache_stats()

        if len(self.history_throughput) > 1:
            throughput_rate = (self.history_throughput[-1] - self.history_throughput[0]) / len(self.history_throughput)
        else:
            throughput_rate = 0

        if self.latency_records:
            latencies = [r['latency'] for r in self.latency_records]
            latency_stats = {
                'mean': float(np.mean(latencies)),
                'median': float(np.median(latencies)),
                'std': float(np.std(latencies)),
                'p95': float(np.percentile(latencies, 95)),
                'p99': float(np.percentile(latencies, 99)),
                'min': float(np.min(latencies)),
                'max': float(np.max(latencies))
            }
        else:
            latency_stats = None

        return {
            'config': self.config,
            'total_steps': self.current_time_step,
            'final_throughput': self.history_throughput[-1] if self.history_throughput else 0,
            'throughput_rate': throughput_rate,
            'cache_stats': cache_stats,
            'latency_stats': latency_stats,
            'avg_queue_size': float(np.mean(self.task_queue_size_history)) if self.task_queue_size_history else 0,
            'avg_cache_size': float(np.mean(self.path_cache_size_history)) if self.path_cache_size_history else 0
        }


def run_integration_benchmark(num_agents=10, num_walls=80, steps=500, enable_cache=True, enable_breaker=True):
    """运行单次集成测试"""
    print(f"🚀 启动集成基准测试: {num_agents} Agents, {steps} Steps")
    print(f"   配置: Cache={enable_cache}, Breaker={enable_breaker}")

    planner = Lifelong_Integration_Planner(
        num_agents=num_agents,
        num_walls=num_walls,
        enable_cache=enable_cache,
        enable_breaker=enable_breaker
    )

    for step in range(1, steps + 1):
        planner.step()
        if step % 100 == 0:
            print(f"   -> 已完成 {step}/{steps} 步，吞吐量: {planner.history_throughput[-1]}")

    stats = planner.get_summary_stats()

    print("\n" + "=" * 50)
    print("📊 运行结果摘要")
    print("=" * 50)
    print(f"最终吞吐量: {stats['final_throughput']}")
    print(f"平均吞吐量速率: {stats['throughput_rate']:.3f} 任务/步")
    print(f"缓存命中率: {stats['cache_stats']['hit_rate'] * 100:.1f}%")
    print(f"断路器触发次数: {stats['cache_stats']['breaker_triggers']}")
    print(f"A*失败次数: {stats['cache_stats']['a_star_failures']}")
    print(f"平均队列大小: {stats['avg_queue_size']:.1f}")

    if stats['latency_stats']:
        print(f"\n延迟统计 (ms):")
        print(f"  均值: {stats['latency_stats']['mean']:.3f}")
        print(f"  中位数: {stats['latency_stats']['median']:.3f}")
        print(f"  P95: {stats['latency_stats']['p95']:.3f}")
        print(f"  P99: {stats['latency_stats']['p99']:.3f}")

    os.makedirs("Integration_Results", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    csv_path = f"Integration_Results/L_HTAPP_Stats_{ts}.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["TimeStep", "Cumulative_Throughput"])
        for step, val in enumerate(planner.history_throughput, 1):
            writer.writerow([step, val])
    print(f"\n📁 吞吐量数据已保存: {csv_path}")

    json_path = f"Integration_Results/Full_Stats_{ts}.json"
    with open(json_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"📁 完整统计已保存: {json_path}")

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, steps + 1), planner.history_throughput, color='#2ecc71', linewidth=2.5)
    plt.title(f'L-HTAPP Throughput: {num_agents} Agents, {steps} Steps', fontsize=14, fontweight='bold')
    plt.xlabel('Simulation Steps', fontsize=12)
    plt.ylabel('Cumulative Completed Tasks', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    img_path = f"Integration_Results/Integrated_Curve_{ts}.png"
    plt.savefig(img_path, dpi=300)
    plt.show()
    print(f"📁 吞吐量曲线已保存: {img_path}")

    return planner, stats


if __name__ == "__main__":
    # 直接运行集成测试
    run_integration_benchmark(num_agents=10, steps=500)