import unittest
from src.geospatial_engine import compute_sleep_disruption_index as score

class SleepIndexTests(unittest.TestCase):
    def test_examples(self):
        for leq, lmax, expected in [(62, 62, 18.2), (62.56, 70, 19.7), (62.56, 88, 49.8), (62.56, 87.96, 49.7)]:
            self.assertEqual(score(leq, lmax, "commercial", 23)["score"], expected)

    def test_boundaries_and_cap(self):
        for hour, expected in [(5, 18.2), (6, 14), (21, 14), (22, 18.2)]:
            # Use an explicit commercial limit at night and day-specific limits.
            limit = 55 if hour < 6 or hour >= 22 else 65
            self.assertEqual(score(limit + 7, limit + 7, "commercial", hour)["score"], expected)
        self.assertEqual(score(100, 130, "commercial", 23)["score"], 100)
        self.assertEqual(score(55, 65, "commercial", 23)["score"], 0)
        self.assertFalse(score(55, 65, "commercial", 23)["is_violation"])
