import unittest
import numpy as np
from simulation.kinematic.lateral import simulate


class TrackingRegression(unittest.TestCase):
    def test_seed_seven(self):
        for feedforward, expected_mae, expected_p95 in [(False, 6.61, 16.17), (True, 2.81, 7.15)]:
            with self.subTest(feedforward=feedforward):
                rows = simulate(feedforward, 7)
                errors = [abs(row['error_mm']) for row in rows if row['visible'] and row['active']]
                self.assertAlmostEqual(np.mean(errors), expected_mae, places=2)
                self.assertAlmostEqual(np.percentile(errors, 95), expected_p95, places=2)
