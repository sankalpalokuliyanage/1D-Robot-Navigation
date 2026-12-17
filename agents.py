"""Policies receive the current state, never the location of the goal."""

from random import Random


class RandomAgent:
    def __init__(self, seed=42):
        self.rng = Random(seed)

    def select_action(self, state):
        return self.rng.randrange(2)
