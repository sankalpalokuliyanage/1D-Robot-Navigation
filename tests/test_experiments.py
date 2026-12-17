import unittest

from experiments import CONFIGS, experiment


class ExperimentTests(unittest.TestCase):
    def test_repeatability_and_rates(self):
        summary, curves = experiment(2, 6)
        self.assertEqual((summary, curves), experiment(2, 6))
        self.assertEqual(len(curves), 6 * len(CONFIGS))
        for row in summary:
            rates = [c[3] for c in curves if c[0] == row[0]]
            self.assertAlmostEqual(row[4], sum(rates) * 100 / 6)
