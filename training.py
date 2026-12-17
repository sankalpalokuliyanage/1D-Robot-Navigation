"""One call to advance performs one move, for both the CLI and the GUI."""

from agents import QLearningAgent, RandomAgent
from environment import RobotEnvironment


class Training:
    def __init__(self, seed=42, alpha=.2, gamma=.9, epsilon=.8, decay=.97,
                 random_walk=False, limit=50):
        if not 0 <= epsilon <= 1 or not 0 <= decay <= 1 or limit < 1:
            raise ValueError("Invalid exploration settings or step limit.")
        self.env = RobotEnvironment()
        self.agent = RandomAgent(seed) if random_walk else QLearningAgent(seed, alpha, gamma)
        self.random_walk = random_walk
        self.initial = epsilon
        self.decay = decay
        self.limit = limit
        self.history = []
        self.begin()

    def begin(self):
        self.path = [self.env.reset()]
        self.score = 0
        self.outcome = "Moving"
        floor = min(.05, self.initial)
        self.epsilon = 1 if self.random_walk else max(floor, self.initial * self.decay ** len(self.history))

    def advance(self):
        if self.outcome != "Moving":
            self.begin()
        state = self.env.state
        if self.random_walk:
            action = self.agent.select_action(state)
        else:
            action = self.agent.select_action(state, self.epsilon)
        dest, reward, done = self.env.step(action)
        if not self.random_walk:
            self.agent.update(state, action, reward, dest, done)
        self.score += reward
        self.path.append(dest)
        steps = len(self.path) - 1
        if done:
            self.outcome = "Goal" if dest == self.env.GOAL else "Fire"
        elif steps >= self.limit:
            self.outcome = "Timeout"
        if self.outcome != "Moving":
            self.history.append(dict(episode=len(self.history)+1, steps=steps,
                                     reward=self.score, outcome=self.outcome, epsilon=self.epsilon))
        return state, action, reward, dest

    def run(self, episodes):
        target = len(self.history) + episodes
        while len(self.history) < target:
            self.advance()
        return self.history


def evaluate(agent, limit=50):
    """Follow a frozen greedy policy. Resolve exact ties toward the left."""
    env = RobotEnvironment()
    path, score = [env.state], 0
    for _ in range(limit):
        action = int(agent.q[env.state].argmax())
        state, reward, done = env.step(action)
        score += reward
        path.append(state)
        if done:
            break
    return path, score
