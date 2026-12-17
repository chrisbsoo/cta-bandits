"""Unit tests for the stdlib-only reward-rate helpers."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cta_data.rewards import (  # noqa: E402
    click_rate,
    completion_rate,
    compute_reward,
    download_rate,
    engagement_rate,
    like_rate,
    peak_normalized_rate,
    subscriber_conversion_rate,
)


class RewardTests(unittest.TestCase):
    def test_download_rate(self):
        self.assertAlmostEqual(download_rate(1000, 25), 0.025)
        self.assertIsNone(download_rate(None, 25))
        self.assertIsNone(download_rate(0, 0))

    def test_smoothing_and_prior(self):
        # (1 + 100 * 0.01) / (10 + 100) = 2/110
        rate = download_rate(10, 1, smoothing=100, prior_rate=0.01)
        self.assertAlmostEqual(rate, 2 / 110)
        self.assertAlmostEqual(download_rate(0, 0, smoothing=10, prior_rate=0.02), 0.02)

    def test_cap_and_floor(self):
        self.assertEqual(download_rate(10, 20, cap=1.0), 1.0)
        self.assertEqual(download_rate(10, 20, cap=None), 2.0)
        self.assertEqual(download_rate(10, 0, floor=0.01), 0.01)
        with self.assertRaises(ValueError):
            download_rate(10, 1, floor=2.0, cap=1.0)

    def test_multi_component_weights(self):
        self.assertAlmostEqual(download_rate(1000, 25), 0.025)
        self.assertAlmostEqual(like_rate(1000, 40), 0.04)
        self.assertAlmostEqual(subscriber_conversion_rate(1_000_000, 3000), 0.003)
        self.assertAlmostEqual(
            compute_reward(1000, downloads=25, likes=10), 0.035
        )
        self.assertAlmostEqual(
            engagement_rate(
                1000,
                downloads=10,
                likes=20,
                weights={"downloads": 2.0, "likes": 0.5},
            ),
            0.03,
        )

    def test_click_rate(self):
        self.assertAlmostEqual(click_rate(100, 25), 0.25)
        self.assertAlmostEqual(click_rate(10, 1, smoothing=10, prior_rate=0.1), 0.1)
        self.assertIsNone(click_rate(0, 0))

    def test_completion_rate(self):
        self.assertAlmostEqual(
            completion_rate(1000, hours_viewed=1500, runtime_hours=2.0), 0.75
        )
        # Snowballing: hours / runtime gives completed-view equivalents.
        self.assertAlmostEqual(
            compute_reward(1000, hours_viewed=1000, runtime_hours=2.0), 0.5
        )
        self.assertIsNone(completion_rate(1000, 1500, 0))
        with self.assertRaises(ValueError):
            compute_reward(1000, hours_viewed=1000)

    def test_peak_normalized_rate(self):
        self.assertAlmostEqual(peak_normalized_rate(5_000_000, 10_000_000), 0.5)
        self.assertEqual(peak_normalized_rate(20, 10), 1.0)
        self.assertEqual(peak_normalized_rate(20, 10, cap=None), 2.0)
        self.assertIsNone(peak_normalized_rate(5, 0))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            compute_reward(-1, downloads=1)
        with self.assertRaises(ValueError):
            compute_reward(10, downloads=-1)
        with self.assertRaises(ValueError):
            compute_reward(10, downloads=1, smoothing=-1)
        self.assertIsNone(compute_reward(10))  # no numerator mode
        self.assertIsNone(compute_reward(10, downloads=None))


if __name__ == "__main__":
    unittest.main()
