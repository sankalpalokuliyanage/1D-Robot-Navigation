"""A seven-position world with fire on the left and treasure on the right."""

from numbers import Integral


class RobotEnvironment:
    """Move one position per step. Reaching fire or treasure ends the episode."""

    FIRE = 0
    START = 2
    GOAL = 6
    LEFT = 0
    RIGHT = 1
    num_states = 7
    num_actions = 2

    def __init__(self):
        self.reset()

    def reset(self) -> int:
        """Start a new episode and return the initial state."""
        self.state = self.START
        return self.state

    @property
    def done(self) -> bool:
        return self.state in (self.FIRE, self.GOAL)

    def step(self, action: int) -> tuple[int, int, bool]:
        """Return (next_state, reward, done) for a left or right move."""
        if self.done:
            raise RuntimeError("Episode finished. Call reset() before moving again.")

        # Accept integer action IDs, including NumPy integer indices.
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("Action must be an integer.")
        if action not in (self.LEFT, self.RIGHT):
            raise ValueError("Choose LEFT (0) or RIGHT (1).")

        if action == self.LEFT:
            self.state -= 1
        else:
            self.state += 1

        if self.state == self.FIRE:
            reward = -100
        elif self.state == self.GOAL:
            reward = 100
        else:
            reward = -1

        return self.state, reward, self.done
