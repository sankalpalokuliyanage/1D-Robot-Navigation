"""Policies receive the current state, never the location of the goal."""

from random import Random


class RandomAgent:
    def __init__(self, seed=42):
        self.rng = Random(seed)

    def select_action(self, state):
        return self.rng.randrange(2)


class QLearningAgent(RandomAgent):
    """Store one action value per position and direction."""

    def __init__(self, seed=42, alpha=0.2, gamma=0.9):
        import numpy as np
        from environment import RobotEnvironment

        super().__init__(seed)
        if not 0 < alpha <= 1 or not 0 <= gamma <= 1:
            raise ValueError("Require 0 < alpha <= 1 and 0 <= gamma <= 1.")
        self.alpha = alpha
        self.gamma = gamma
        self.q = np.zeros((RobotEnvironment.num_states, RobotEnvironment.num_actions))

    def select_action(self, state, epsilon=0.1):
        if not 0 <= epsilon <= 1:
            raise ValueError("Epsilon must be between 0 and 1.")
        if self.rng.random() < epsilon:
            return super().select_action(state)
        left, right = self.q[state]
        if left == right:
            return super().select_action(state)
        return int(right > left)

    def update(self, state, action, reward, next_state, done):
        target = reward
        if not done:
            target += self.gamma * max(self.q[next_state])
        self.q[state, action] += self.alpha * (target - self.q[state, action])
