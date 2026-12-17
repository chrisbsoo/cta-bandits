"""Unit tests for the pure helpers in scripts/clean_data.py."""

import importlib.util
import sys
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "clean_data", ROOT / "scripts" / "clean_data.py"
)
clean_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(clean_data)


class CleanHelperTests(unittest.TestCase):
    def test_nearest_monday(self):
        self.assertEqual(clean_data.nearest_monday(date(2015, 1, 5)), date(2015, 1, 5))
        self.assertEqual(clean_data.nearest_monday(date(2015, 1, 8)), date(2015, 1, 5))
        self.assertEqual(clean_data.nearest_monday(date(2015, 1, 10)), date(2015, 1, 12))
        self.assertEqual(clean_data.nearest_monday(date(2015, 1, 11)), date(2015, 1, 12))

    def test_slug(self):
        self.assertEqual(clean_data.slug("Films (English)"), "films-english")
        self.assertEqual(clean_data.slug("Howto & Style"), "howto-style")
        self.assertEqual(clean_data.slug(""), "unknown")

    def test_kuairand_arm_id(self):
        self.assertEqual(clean_data.kuairand_arm_id(42, "standard"), "42::standard")
        self.assertEqual(clean_data.kuairand_arm_id(42, "random"), "42::random")
        self.assertNotEqual(
            clean_data.kuairand_arm_id(42, "standard"),
            clean_data.kuairand_arm_id(42, "random"),
        )

    def test_netflix_arm_id_disambiguates_category(self):
        self.assertNotEqual(
            clean_data.netflix_arm_id("Inheritance", "N/A", "Films (English)"),
            clean_data.netflix_arm_id("Inheritance", "N/A", "Films (Non-English)"),
        )
        self.assertEqual(
            clean_data.netflix_arm_id("Show", None, "TV (English)"),
            "Show :: N/A :: TV (English)",
        )


if __name__ == "__main__":
    unittest.main()
