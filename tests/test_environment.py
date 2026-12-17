import unittest

from agents import RandomAgent
from environment import RobotEnvironment


class NavigationTests(unittest.TestCase):
    def test_paths(self):
        env = RobotEnvironment()
        for action, length, target, total in [(0, 2, 0, -101), (1, 4, 6, 97)]:
            self.assertEqual(env.reset(), 2)
            steps = [env.step(action) for _ in range(length)]
            self.assertEqual(sum(row[1] for row in steps), total)
            self.assertEqual(steps[-1][0], target)
            self.assertTrue(env.done)
            with self.assertRaises(RuntimeError):
                env.step(action)

    def test_random_choices(self):
        a, b = RandomAgent(7), RandomAgent(7)
        choices = [a.select_action(2) for _ in range(20)]
        self.assertEqual(choices, [b.select_action(2) for _ in range(20)])
        self.assertEqual(set(choices), {0, 1})
