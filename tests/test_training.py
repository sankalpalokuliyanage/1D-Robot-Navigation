import unittest

from agents import QLearningAgent
from training import Training, evaluate


class LearningTests(unittest.TestCase):
    def test_terminal_update(self):
        agent = QLearningAgent()
        agent.q[6] = 300
        agent.update(5, 1, 100, 6, True)
        self.assertEqual(agent.q[5, 1], 20)
        agent.update(4, 1, -1, 5, False)
        self.assertAlmostEqual(agent.q[4, 1], 3.4)

    def test_timeout_and_reset(self):
        session = Training(limit=1)
        session.run(2)
        self.assertEqual(session.outcome, "Timeout")
        self.assertEqual(session.path[0], 2)
        self.assertFalse(session.env.done)

    def test_frozen_route(self):
        session = Training()
        session.run(300)
        before = session.agent.q.copy()
        self.assertEqual(evaluate(session.agent), ([2, 3, 4, 5, 6], 97))
        self.assertTrue((before == session.agent.q).all())

    def test_exploration(self):
        agent = QLearningAgent()
        agent.q[2, 1] = 1
        self.assertEqual(agent.select_action(2, 0), 1)
        self.assertEqual({agent.select_action(2, 1) for _ in range(30)}, {0, 1})
