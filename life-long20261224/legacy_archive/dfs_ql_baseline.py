# dfs_ql_baseline.py
"""
DFS-Enhanced Q-Learning for Multi-Agent Path Planning
使用 DFS 路径初始化 Q 表，解决冷启动问题
"""

import numpy as np
import random
from collections import defaultdict
from typing import List, Tuple

# 环境常量（与主程序保持一致）
ACTIONS = ['up', 'down', 'left', 'right']
ACTION_DICT = {
    'up': (-1, 0),
    'down': (1, 0),
    'left': (0, -1),
    'right': (0, 1)
}
EMPTY, WALL, GRASS = 0, 1, 2


class DFS_QLBaseline:
    """
    DFS-Enhanced Q-Learning
    使用 DFS 路径初始化 Q 表，然后通过 Q-learning 优化
    """

    def __init__(self, env):
        self.env = env
        self.planning_time = 0

        # Q-learning 参数
        self.q_table = defaultdict(lambda: np.zeros(5))  # 5 actions: up, down, left, right, wait
        self.alpha = 0.3           # 学习率
        self.gamma = 0.9           # 折扣因子
        self.epsilon = 0.3         # 探索率
        self.min_epsilon = 0.05
        self.epsilon_decay = 0.99
        self.max_steps = 200

    def _get_action_index(self, action):
        """获取动作索引"""
        return ACTIONS.index(action)

    def _get_action_between(self, from_pos, to_pos):
        """获取从 from_pos 到 to_pos 的动作"""
        dx = to_pos[0] - from_pos[0]
        dy = to_pos[1] - from_pos[1]
        for action, (adx, ady) in ACTION_DICT.items():
            if adx == dx and ady == dy:
                return action
        return None

    def _dfs_initial_path(self, start, goal):
        """DFS 找一条可行路径（用于初始化 Q 表）"""
        stack = [(start, [start])]
        visited = set()

        while stack:
            pos, path = stack.pop()
            if pos == goal:
                return path
            if pos in visited:
                continue
            visited.add(pos)

            neighbors = self.env.get_neighbors(pos)
            # 按启发式排序，优先探索靠近目标的方向
            neighbors.sort(key=lambda n: abs(n[0] - goal[0]) + abs(n[1] - goal[1]))

            for neighbor in neighbors:
                if neighbor not in visited:
                    stack.append((neighbor, path + [neighbor]))

        return None

    def _initialize_q_table_with_dfs(self, start, goal):
        """使用 DFS 路径初始化 Q 表，解决冷启动问题"""
        dfs_path = self._dfs_initial_path(start, goal)

        if not dfs_path or len(dfs_path) <= 1:
            return False

        for i in range(len(dfs_path) - 1):
            current = dfs_path[i]
            next_pos = dfs_path[i + 1]
            action = self._get_action_between(current, next_pos)

            if action:
                action_idx = self._get_action_index(action)
                # 路径前半部分给更高奖励，鼓励沿着初始路径走
                progress = i / len(dfs_path)
                init_value = 50 * (1 - progress)
                self.q_table[current][action_idx] = max(self.q_table[current][action_idx], init_value)

                # 惩罚回头路（除非是起点）
                opposite = {'up': 'down', 'down': 'up', 'left': 'right', 'right': 'left'}.get(action)
                if opposite and i > 0:
                    opp_idx = self._get_action_index(opposite)
                    self.q_table[next_pos][opp_idx] = -30

        return True

    def _choose_action(self, state, goal):
        """
        ε-greedy 策略选择动作
        结合 Q 值和距离启发式
        """
        if random.random() < self.epsilon:
            # 探索：随机选择有效动作
            valid_actions = []
            for i, a in enumerate(ACTIONS):
                dx, dy = ACTION_DICT[a]
                new_pos = (state[0] + dx, state[1] + dy)
                if self.env.is_valid_position(new_pos):
                    valid_actions.append(i)
            valid_actions.append(4)  # wait 动作总是有效
            return random.choice(valid_actions)

        # 利用：选择 Q 值 + 启发式 最高的动作
        best_score = -float('inf')
        best_action = 4  # 默认 wait

        # 评估移动动作
        for i, a in enumerate(ACTIONS):
            dx, dy = ACTION_DICT[a]
            new_pos = (state[0] + dx, state[1] + dy)

            if not self.env.is_valid_position(new_pos):
                continue

            q_value = self.q_table[state][i]

            # 距离启发式奖励：靠近目标给正奖励
            curr_dist = abs(state[0] - goal[0]) + abs(state[1] - goal[1])
            next_dist = abs(new_pos[0] - goal[0]) + abs(new_pos[1] - goal[1])
            heuristic = (curr_dist - next_dist) * 8

            score = q_value + heuristic
            if score > best_score:
                best_score = score
                best_action = i

        # 评估 wait 动作
        wait_score = self.q_table[state][4] - 1  # wait 有小惩罚
        if wait_score > best_score:
            best_action = 4

        return best_action

    def _get_reward(self, state, next_state, goal):
        """
        计算奖励函数
        - 到达目标: 大正奖励
        - 靠近目标: 小正奖励
        - 远离目标: 负奖励
        - 走草地: 小负奖励
        """
        if next_state == goal:
            return 200  # 到达目标

        reward = 0

        # 距离奖励
        curr_dist = abs(state[0] - goal[0]) + abs(state[1] - goal[1])
        next_dist = abs(next_state[0] - goal[0]) + abs(next_state[1] - goal[1])

        if next_dist < curr_dist:
            reward += 5   # 靠近目标
        elif next_dist > curr_dist:
            reward -= 3   # 远离目标

        # 草地惩罚
        if self.env.maze[next_state[0], next_state[1]] == GRASS:
            reward -= 1

        # 小步数惩罚，鼓励找最短路径
        reward -= 0.1

        return reward

    def _q_learning_search(self, start, goal):
        """
        Q-learning 搜索最优路径
        1. 用 DFS 初始化 Q 表（解决冷启动）
        2. 多 episode 训练
        """
        # 重置 Q 表
        self.q_table.clear()
        self.epsilon = 0.3

        # 1. DFS 初始化
        self._initialize_q_table_with_dfs(start, goal)

        best_path = None
        best_cost = float('inf')

        # 2. 训练多个 episode
        for episode in range(50):  # 50 个 episode 足够收敛
            state = start
            path = [state]
            steps = 0

            while state != goal and steps < self.max_steps:
                steps += 1

                action_idx = self._choose_action(state, goal)

                # 执行动作
                if action_idx == 4:  # wait
                    next_state = state
                else:
                    action = ACTIONS[action_idx]
                    dx, dy = ACTION_DICT[action]
                    next_state = (state[0] + dx, state[1] + dy)

                # 检查有效性
                if not self.env.is_valid_position(next_state):
                    self.q_table[state][action_idx] = -20
                    break

                # 计算奖励
                reward = self._get_reward(state, next_state, goal)

                # Q-learning 更新
                best_next_q = max(self.q_table[next_state]) if next_state in self.q_table else 0
                td_target = reward + self.gamma * best_next_q
                td_error = td_target - self.q_table[state][action_idx]
                self.q_table[state][action_idx] += self.alpha * td_error

                state = next_state
                path.append(state)

                # 更新最佳路径
                if state == goal and len(path) < best_cost:
                    best_cost = len(path)
                    best_path = path.copy()

            # 衰减探索率
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

        # 3. 返回最佳路径或 DFS 后备
        if best_path:
            return best_path

        dfs_path = self._dfs_initial_path(start, goal)
        if dfs_path:
            return dfs_path

        return [start]

    def plan(self) -> List[List[Tuple[int, int]]]:
        """多智能体路径规划"""
        import time
        start_time = time.time()

        n_agents = len(self.env.agent_positions)
        n_targets = len(self.env.target_positions)

        # 贪心分配（简化，保持与主程序一致）
        assignments = self._hungarian_assignment()

        paths = []
        for i in range(n_agents):
            start = self.env.agent_positions[i]
            goal = self.env.target_positions[assignments[i]]

            # Q-learning 搜索
            path = self._q_learning_search(start, goal)

            # 后备方案
            if path is None or len(path) <= 1:
                path = self.env.a_star(start, goal)
            if path is None:
                path = [start]

            paths.append(path)

        # 简单冲突解决
        resolved = self._simple_conflict_resolution(paths)

        self.planning_time = time.time() - start_time
        return resolved

    def _hungarian_assignment(self) -> List[int]:
        """匈牙利算法分配"""
        n_agents = len(self.env.agent_positions)
        n_targets = len(self.env.target_positions)

        if n_targets == 0:
            return [0] * n_agents

        # 构建距离矩阵
        dist_matrix = np.zeros((n_agents, n_targets))
        for i in range(n_agents):
            for j in range(n_targets):
                p1 = self.env.agent_positions[i]
                p2 = self.env.target_positions[j]
                dist_matrix[i, j] = abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

        # 贪心分配
        assignments = []
        used_targets = set()
        for i in range(n_agents):
            best_j = -1
            best_dist = float('inf')
            for j in range(n_targets):
                if j in used_targets:
                    continue
                if dist_matrix[i, j] < best_dist:
                    best_dist = dist_matrix[i, j]
                    best_j = j
            if best_j == -1:
                best_j = i % n_targets
            assignments.append(best_j)
            used_targets.add(best_j)

        return assignments

    def _simple_conflict_resolution(self, paths):
        """简单冲突解决（与主程序的 CBS 保持一致）"""
        if len(paths) <= 1:
            return paths

        resolved = [p.copy() for p in paths]
        max_len = max(len(p) for p in resolved if p) if any(p for p in resolved if p) else 0

        # 扩展到相同长度
        for i in range(len(resolved)):
            if resolved[i] and len(resolved[i]) < max_len:
                resolved[i] = resolved[i] + [resolved[i][-1]] * (max_len - len(resolved[i]))

        # 解决顶点冲突
        for t in range(max_len):
            pos_map = {}
            for i in range(len(resolved)):
                if resolved[i] and t < len(resolved[i]):
                    pos = resolved[i][t]
                    if pos not in pos_map:
                        pos_map[pos] = []
                    pos_map[pos].append(i)

            for pos, agents in pos_map.items():
                if len(agents) > 1:
                    for agent in agents[1:]:
                        wait_pos = resolved[agent][t]
                        resolved[agent].insert(t, wait_pos)

        return resolved

    def get_planning_time(self):
        return self.planning_time