# q_learning.py
import numpy as np
from collections import defaultdict
import random


class QLearningAgent:
    def __init__(self, n_states, n_actions=4, lr=0.2, gamma=0.95, eps=0.3):
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.eps = eps

        # 动态调整探索率
        self.initial_eps = eps
        self.min_eps = 0.01
        self.decay_rate = 0.999

        self.q_table = defaultdict(lambda: np.zeros(n_actions))

    def choose_action(self, state, visited_positions=None):
        """
        选择动作，考虑已访问的位置
        visited_positions: 已访问的位置集合，用于避免重复
        """
        if random.random() < self.eps:
            return random.randint(0, self.n_actions - 1)
        else:
            q_vals = self.q_table[state]

            # 如果有访问记录，优先选择未访问的位置
            if visited_positions:
                # 这里可以添加更复杂的逻辑，但简单版本先用贪心
                pass

            return np.argmax(q_vals)

    def learn(self, state, action, reward, next_state, done):
        current_q = self.q_table[state][action]

        if done:
            target = reward
        else:
            max_next_q = np.max(self.q_table[next_state])
            target = reward + self.gamma * max_next_q

        self.q_table[state][action] = current_q + self.lr * (target - current_q)

    def decay_epsilon(self, episode):
        """随着训练进行，逐渐减少探索"""
        self.eps = max(self.min_eps, self.epoch_eps * (self.decay_rate ** episode))
