import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from simulator import Lab, W


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.lab = Lab()
        self.addCleanup(self.lab.close)

    def test_buttons(self):
        lab = self.lab
        lab.step.click()
        self.assertEqual(len(lab.session.path), 2)
        lab.start.click()
        self.assertTrue(lab.timer.isActive())
        lab.timer.timeout.emit()
        lab.start.click()
        self.assertFalse(lab.timer.isActive())
        self.assertEqual(lab.session.outcome, "Fire")
        lab.step.click()
        self.assertEqual(lab.session.path[0], 2)
        lab.reset.click()
        self.assertTrue(lab.mode.isEnabled())
        self.assertFalse(lab.session.agent.q.any())

    def test_both_modes_finish(self):
        for index, expected in [(0, 293), (1, 115)]:
            lab = self.lab
            lab.reset.click()
            lab.mode.setCurrentIndex(index)
            lab.speed.setCurrentIndex(3)
            lab.start.click()
            for _ in range(1001):
                if not lab.timer.isActive():
                    break
                lab.tick()
            self.assertEqual(len(lab.session.history), 300)
            self.assertEqual(lab.goals, expected)
            self.assertFalse(lab.step.isEnabled())
            self.assertFalse(lab.timer.isActive())
