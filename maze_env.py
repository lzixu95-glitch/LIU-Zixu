# maze_env.py
import numpy as np
import random


class MazeEnv:
    def __init__(self, size=10):
        self.size = size
        self.start = (0, 0)
        self.goal = (9, 9)
        self.grid = np.zeros((size, size), dtype=int)
        self.visited = set()  # 记录访问过的位置
        self._place_rewards()

    def _place_rewards(self):
        """放置奖励和惩罚点（10-20个）"""
        points = [(i, j) for i in range(self.size) for j in range(self.size)]
        points.remove(self.start)
        points.remove(self.goal)

        # 大幅增加奖惩点数量：10-20个
        total_rewards = random.randint(10, 20)
        num_pos = random.randint(total_rewards // 2, total_rewards - 3)  # 5-17个加分点
        num_neg = total_rewards - num_pos  # 剩余为减分点

        for _ in range(num_pos):
            if points:
                p = random.choice(points)
                self.grid[p] = 5  # 奖励点 +5分
                points.remove(p)

        for _ in range(num_neg):
            if points:
                p = random.choice(points)
                self.grid[p] = -3  # 惩罚点 -3分
                points.remove(p)

    def get_state(self, pos):
        return pos[0] * self.size + pos[1]

    def step(self, pos, action):
        x, y = pos

        # 移动逻辑
        if action == 0:  # 上
            x = max(x - 1, 0)
        elif action == 1:  # 下
            x = min(x + 1, self.size - 1)
        elif action == 2:  # 左
            y = max(y - 1, 0)
        elif action == 3:  # 右
            y = min(y + 1, self.size - 1)

        new_pos = (x, y)
        reward = self.grid[new_pos]
        done = (new_pos == self.goal)

        # 检查是否重复访问（大幅提高惩罚到-10分）
        if new_pos in self.visited and new_pos != self.start:
            reward -= 10  # 重复访问惩罚提高到-10分

        # 记录访问（起点不记录）
        if new_pos != self.start:
            self.visited.add(new_pos)

        # 到达终点给予大奖励
        if done:
            reward += 20

        return new_pos, reward, done

    def reset(self):
        self.visited = set()  # 重置时清空访问记录
        return self.start

    def get_reward_count(self):
        """获取奖惩点数量统计"""
        pos_count = np.sum(self.grid == 5)
        neg_count = np.sum(self.grid == -3)
        return pos_count, neg_count
