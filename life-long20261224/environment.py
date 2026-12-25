# environment.py
"""
多智能体迷宫环境
基于原始代码重构，增加更多功能
"""

import numpy as np
import random
import heapq
from collections import deque
import time

from config import *


class MultiAgentMazeEnv:
    def __init__(self, size=25, num_walls=40, num_grass=30,
                 num_agents=3, num_targets=2, min_path_ratio=2.0,
                 dynamic_obstacles=False, difficulty=None, map_type='random'):

        # === 难度自动映射 ===
        if difficulty is not None:
            levels = {
                '简单': {'size': 15, 'num_walls': 10, 'num_grass': 5, 'num_agents': 2},
                '容易': {'size': 20, 'num_walls': 30, 'num_grass': 15, 'num_agents': 3},
                '困难': {'size': 30, 'num_walls': 70, 'num_grass': 40, 'num_agents': 5}
            }
            conf = levels.get(difficulty, {})
            size = conf.get('size', size)
            num_walls = conf.get('num_walls', num_walls)
            num_grass = conf.get('num_grass', num_grass)
            num_agents = conf.get('num_agents', num_agents)
            print(f"--- 载入预设难度: {difficulty} (Size: {size}, Agents: {num_agents}, Map: {map_type}) ---")

        self.size = size
        self.num_walls = num_walls
        self.num_grass = num_grass
        self.num_agents = num_agents
        self.num_targets = num_targets
        self.min_path_ratio = min_path_ratio
        self.dynamic_obstacles = dynamic_obstacles
        self.map_type = map_type  # 保存地图类型

        # 地图元素
        self.EMPTY = EMPTY
        self.WALL = WALL
        self.GRASS = GRASS
        self.AGENT = AGENT
        self.TARGET = TARGET

        # 初始化位置
        self._init_positions()

        # 生成迷宫
        self.maze = None
        self._generate_balanced_maze()

        # 动态障碍物（如果启用）
        self.obstacle_timesteps = {}
        if dynamic_obstacles:
            self._add_dynamic_obstacles()

    def _init_positions(self):
        """初始化智能体和目标位置"""
        # 智能体初始位置（主要分布在左上角区域）
        self.agent_positions = []
        for i in range(self.num_agents):
            if i == 0:
                pos = (0, 0)
            elif i == 1:
                pos = (0, self.size // 2)
            elif i == 2:
                pos = (0, self.size - 1)
            else:
                pos = (random.randint(0, max(1, self.size // 4)),
                       random.randint(0, self.size - 1))
            self.agent_positions.append(pos)

        # 目标位置（主要分布在右下角区域）
        self.target_positions = []
        for i in range(self.num_targets):
            if i == 0:
                pos = (self.size - 1, 0)
            elif i == 1:
                pos = (self.size - 1, self.size - 1)
            else:
                pos = (random.randint(3 * self.size // 4, self.size - 1),
                       random.randint(0, self.size - 1))
            self.target_positions.append(pos)

    def _generate_balanced_maze(self):
        """生成平衡的迷宫（保证可达性）"""
        attempt = 0
        max_attempts = 50

        while attempt < max_attempts:
            attempt += 1
            self.maze = np.zeros((self.size, self.size))

            # ================= 地图类型分发 =================
            if self.map_type == 'warehouse':
                self._build_warehouse_walls()
            else:
                # 原来的随机墙壁生成逻辑
                walls = set()
                max_wall_attempts = self.num_walls * 2

                for _ in range(max_wall_attempts):
                    if len(walls) >= self.num_walls:
                        break

                    x, y = random.randint(1, self.size - 2), random.randint(1, self.size - 2)
                    pos = (x, y)

                    if (pos in self.agent_positions or
                            pos in self.target_positions or
                            pos in walls):
                        continue

                    temp_maze = self.maze.copy()
                    temp_maze[x, y] = self.WALL

                    if self._check_all_paths_reachable(temp_maze):
                        self.maze[x, y] = self.WALL
                        walls.add(pos)
            # ====================================================

            # 强制清空起终点上的墙壁（防止被货架覆盖）
            for pos in self.agent_positions + self.target_positions:
                x, y = pos
                self.maze[x, y] = self.EMPTY

            # 添加草地（降低行驶速度的区域）
            for _ in range(self.num_grass):
                for _ in range(20):
                    x, y = random.randint(0, self.size - 1), random.randint(0, self.size - 1)
                    pos = (x, y)
                    if (pos not in self.agent_positions and
                            pos not in self.target_positions and
                            self.maze[x, y] == self.EMPTY):
                        self.maze[x, y] = self.GRASS
                        break

            if self._validate_maze_quality():
                if self.map_type != 'warehouse':  # 仓库是规律地形，不需要一直刷生成成功的提示
                    print(f"Maze generated successfully after {attempt} attempts")
                return

        print("Warning: Reached max attempts, using last generated maze")

    def _build_warehouse_walls(self):
        """生成类似亚马逊物流仓库的规则货架地形"""
        # 货架的尺寸和过道间隔
        shelf_length = 6
        shelf_width = 2
        aisle_width = 2

        # 规律性地铺设货架
        for x in range(aisle_width + 1, self.size - aisle_width - shelf_width + 1, shelf_width + aisle_width):
            for y in range(aisle_width + 1, self.size - aisle_width - shelf_length + 1, shelf_length + aisle_width):
                for i in range(shelf_width):
                    for j in range(shelf_length):
                        # 边界安全检查
                        if x + i < self.size and y + j < self.size:
                            self.maze[x + i, y + j] = self.WALL

    def _print_connectivity_info(self):
        """打印连通性信息（已全部注释，防止大规模压力测试卡死）"""
        pass

    def _add_dynamic_obstacles(self):
        """添加动态障碍物"""
        num_dynamic = min(5, self.size // 5)
        for _ in range(num_dynamic):
            while True:
                x, y = random.randint(0, self.size - 1), random.randint(0, self.size - 1)
                if self.maze[x, y] == self.EMPTY:
                    appear = random.randint(10, 30)
                    disappear = random.randint(appear + 10, appear + 40)
                    self.obstacle_timesteps[(x, y)] = (appear, disappear)
                    break

    def _check_all_paths_reachable(self, maze):
        """检查所有路径是否可达"""
        for agent_pos in self.agent_positions:
            reachable = False
            for target_pos in self.target_positions:
                if self._is_reachable(maze, agent_pos, target_pos):
                    reachable = True
                    break
            if not reachable:
                return False
        return True

    def _is_reachable(self, maze, start, goal):
        """BFS可达性检查"""
        queue = deque([start])
        visited = set()

        while queue:
            pos = queue.popleft()
            if pos == goal:
                return True
            if pos in visited:
                continue
            visited.add(pos)

            for dx, dy in ACTION_DICT.values():
                x, y = pos[0] + dx, pos[1] + dy
                if (0 <= x < self.size and 0 <= y < self.size and
                        maze[x, y] != self.WALL):
                    queue.append((x, y))

        return False

    def _validate_maze_quality(self):
        """验证迷宫质量"""
        for agent_pos in self.agent_positions:
            has_reasonable_path = False
            for target_pos in self.target_positions:
                path = self.dfs(agent_pos, target_pos)
                if path:
                    path_cost = self.calculate_path_cost(path)
                    min_cost = (abs(agent_pos[0] - target_pos[0]) +
                                abs(agent_pos[1] - target_pos[1]))
                    if path_cost <= min_cost * self.min_path_ratio:
                        has_reasonable_path = True
                        break
            if not has_reasonable_path:
                return False
        return True

    def is_valid_position(self, pos, timestep=0):
        """检查位置是否有效（考虑动态障碍物）"""
        x, y = pos
        if not (0 <= x < self.size and 0 <= y < self.size):
            return False

        if self.maze[x, y] == self.WALL:
            return False

        if self.dynamic_obstacles:
            if (x, y) in self.obstacle_timesteps:
                appear, disappear = self.obstacle_timesteps[(x, y)]
                if appear <= timestep < disappear:
                    return False

        return True

    def get_neighbors(self, pos, timestep=0):
        """获取有效邻居位置"""
        neighbors = []
        for action in ACTIONS:
            dx, dy = ACTION_DICT[action]
            new_pos = (pos[0] + dx, pos[1] + dy)
            if self.is_valid_position(new_pos, timestep):
                neighbors.append(new_pos)
        return neighbors

    def dfs(self, start, goal):
        """深度优先搜索"""
        stack = [(start, [start])]
        visited = set()

        while stack:
            pos, path = stack.pop()
            if pos == goal:
                return path

            if pos in visited:
                continue
            visited.add(pos)

            neighbors = self.get_neighbors(pos)
            neighbors.sort(key=lambda n:
            abs(n[0] - goal[0]) + abs(n[1] - goal[1]))

            for neighbor in neighbors:
                if neighbor not in visited:
                    stack.append((neighbor, path + [neighbor]))

        return None

    def a_star(self, start, goal):
        """A*算法"""

        def heuristic(a, b):
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}
        f_score = {start: heuristic(start, goal)}

        while open_set:
            current_f, current = heapq.heappop(open_set)

            if current == goal:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path

            for neighbor in self.get_neighbors(current):
                move_cost = 2 if self.maze[neighbor[0], neighbor[1]] == self.GRASS else 1
                tentative_g_score = g_score[current] + move_cost

                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = tentative_g_score + heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))

        return None

    def calculate_path_cost(self, path):
        """计算路径成本"""
        if not path:
            return float('inf')

        cost = 0
        for pos in path:
            x, y = pos
            if self.maze[x, y] == self.GRASS:
                cost += 2
            else:
                cost += 1
        return cost

    def get_path_statistics(self, path):
        """获取路径统计信息"""
        if not path:
            return {
                'path_length': 0,
                'cost': float('inf'),
                'grass_count': 0,
                'success': False
            }

        path_length = len(path)
        cost = 0
        grass_count = 0

        for pos in path:
            x, y = pos
            if self.maze[x, y] == self.GRASS:
                cost += 2
                grass_count += 1
            else:
                cost += 1

        return {
            'path_length': path_length,
            'cost': cost,
            'grass_count': grass_count,
            'success': True
        }

    def detect_path_conflicts(self, paths):
        """检测路径冲突"""
        if not paths:
            return []

        conflicts = []
        max_length = max(len(p) for p in paths if p) if any(p for p in paths if p) else 0

        for t in range(max_length):
            positions = {}

            for i, path in enumerate(paths):
                if path and t < len(path):
                    positions[i] = path[t]

            pos_count = {}
            for agent_id, pos in positions.items():
                if pos not in pos_count:
                    pos_count[pos] = []
                pos_count[pos].append(agent_id)

            for pos, agents in pos_count.items():
                if len(agents) > 1:
                    conflicts.append({
                        'time': t,
                        'position': pos,
                        'agents': agents,
                        'type': 'Position conflict'
                    })

        return conflicts

    def get_environment_features(self):
        """提取环境特征（用于自适应策略选择）"""
        features = np.zeros(10)

        features[0] = np.sum(self.maze == self.WALL) / (self.size * self.size)
        features[1] = np.sum(self.maze == self.GRASS) / (self.size * self.size)
        features[2] = len(self.agent_positions) / (self.size * self.size)

        if len(self.target_positions) > 1:
            centroids = np.mean(self.target_positions, axis=0)
            dispersion = np.mean([
                np.linalg.norm(np.array(t) - centroids)
                for t in self.target_positions
            ])
            features[3] = dispersion / self.size

        features[4] = self._estimate_path_complexity()

        return features

    def _estimate_path_complexity(self):
        """估计路径复杂度"""
        total_cost = 0
        count = 0

        for _ in range(10):
            start = (random.randint(0, self.size - 1), random.randint(0, self.size - 1))
            goal = (random.randint(0, self.size - 1), random.randint(0, self.size - 1))

            if self.is_valid_position(start) and self.is_valid_position(goal):
                path = self.a_star(start, goal)
                if path:
                    total_cost += self.calculate_path_cost(path)
                    count += 1

        if count == 0:
            return 1.0

        avg_cost = total_cost / count
        max_cost = self.size * self.size * 2

        return min(1.0, avg_cost / max_cost)

    def reset(self):
        """重置环境"""
        self._init_positions()
        return self.get_state()

    def get_state(self):
        """获取环境状态"""
        return {
            'maze': self.maze.copy(),
            'agent_positions': self.agent_positions.copy(),
            'target_positions': self.target_positions.copy(),
            'features': self.get_environment_features()
        }

    def step(self, actions):
        """执行一步动作"""
        new_positions = []
        rewards = []

        for i, action in enumerate(actions):
            dx, dy = ACTION_DICT.get(action, (0, 0))
            current_pos = self.agent_positions[i]
            new_pos = (current_pos[0] + dx, current_pos[1] + dy)

            if self.is_valid_position(new_pos):
                self.agent_positions[i] = new_pos
                reward = self._calculate_reward(i, new_pos)
            else:
                new_pos = current_pos
                reward = -5

            new_positions.append(new_pos)
            rewards.append(reward)

        done = all(pos in self.target_positions for pos in new_positions)

        return new_positions, rewards, done

    def _calculate_reward(self, agent_id, position):
        """计算奖励"""
        if position in self.target_positions:
            return 100

        x, y = position
        reward = -3 if self.maze[x, y] == self.GRASS else -0.5

        target = self.target_positions[agent_id % len(self.target_positions)]
        distance = abs(position[0] - target[0]) + abs(position[1] - target[1])
        reward -= distance * 0.1

        return reward