"""`python3 -m unittest discover -s comparisons/opencv-gate/tests`: the ratio, the verdict and the printed number."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import verdict as v  # noqa: E402


def row(ours, theirs=1.0, **more):
    return dict(ox_ms=ours, ocv_ms=theirs, **more)


class Ratio(unittest.TestCase):
    def test_is_oxipix_over_opencv_from_the_unrounded_times(self):
        self.assertEqual(v.ratio(row(3.0, 2.0)), 1.5)
        # 0.0624 / 0.0595 is 1.0487; the same times rounded to three decimals give 0.062 / 0.060 = 1.033.
        self.assertAlmostEqual(v.ratio(row(0.0624, 0.0595)), 1.04874, places=5)

    def test_is_none_without_both_times(self):
        for bad in (None, {}, {"error": "x"}, row(1.0, 0.0), dict(ocv_ms=1.0)):
            self.assertIsNone(v.ratio(bad), bad)


class Verdict(unittest.TestCase):
    def test_the_bar_itself_is_within_and_anything_above_is_not(self):
        self.assertEqual(v.verdict(row(1.05)), "parity")
        self.assertEqual(v.verdict(row(1.0500001)), "slower")

    def test_one_is_parity_and_below_one_is_faster(self):
        self.assertEqual(v.verdict(row(1.0)), "parity")
        self.assertEqual(v.verdict(row(0.9999)), "faster")

    def test_a_missing_re_run_does_not_clear_a_cell_above_the_bar(self):
        self.assertEqual(v.verdict(row(1.2), None), "slower")
        self.assertEqual(v.verdict(row(1.2), {"error": "timeout"}), "slower")

    def test_a_re_run_at_or_below_the_bar_makes_the_cell_unconfirmed_not_a_pass(self):
        self.assertEqual(v.verdict(row(1.2), row(1.05)), "unconfirmed")
        self.assertEqual(v.verdict(row(1.2), row(1.06)), "slower")

    def test_a_re_run_never_turns_a_cell_within_the_bar_into_a_failure(self):
        self.assertEqual(v.verdict(row(1.01), row(3.0)), "parity")

    def test_cells_without_a_ratio(self):
        self.assertEqual(v.verdict(None), "missing")
        self.assertEqual(v.verdict({"error": "unavailable at this ref: clahe"}), "n/a")
        self.assertEqual(v.verdict({"error": "exit 101"}), "error")
        self.assertEqual(v.verdict(row(1.0, 0.0)), "error")

    def test_different_work_is_a_mismatch_whatever_the_ratio(self):
        self.assertEqual(v.verdict(row(0.5, parity=False)), "mismatch")
        self.assertEqual(v.verdict(row(2.0, parity=False), row(2.0)), "mismatch")

    def test_the_worst_verdict_of_a_group_wins_and_not_available_cells_do_not_count(self):
        self.assertEqual(v.worst(["faster", "parity", "n/a"]), "parity")
        self.assertEqual(v.worst(["faster", "unconfirmed", "slower"]), "slower")
        self.assertEqual(v.worst(["faster", "missing", "unconfirmed"]), "missing")
        self.assertEqual(v.worst(["n/a", "n/a"]), "n/a")
        self.assertEqual(v.worst([]), "missing")


class Confirmed(unittest.TestCase):
    def test_needs_a_first_reading_above_the_bar(self):
        self.assertFalse(v.confirmed(None, None))
        self.assertFalse(v.confirmed(1.05, 2.0))
        self.assertTrue(v.confirmed(1.06, None))
        self.assertTrue(v.confirmed(1.06, 1.06))
        self.assertFalse(v.confirmed(1.06, 1.0))


class Shown(unittest.TestCase):
    def test_two_decimals_when_they_do_not_change_the_side(self):
        self.assertEqual(v.shown(0.874), "0.87")
        self.assertEqual(v.shown(1.05), "1.05")
        self.assertEqual(v.shown(7.326), "7.33")

    def test_more_decimals_for_a_ratio_that_would_round_across_the_bar_or_across_one(self):
        self.assertEqual(v.shown(1.0504), "1.0504")
        self.assertEqual(v.shown(1.051), "1.051")
        self.assertEqual(v.shown(0.9991), "0.999")
        self.assertEqual(v.shown(1.0496), "1.05")

    def test_the_printed_number_always_reads_as_its_verdict(self):
        for k in range(9000, 11000):
            r = k / 10000 + 3e-7
            text = float(v.shown(r))
            self.assertEqual((text > v.BAR, text < 1.0), (r > v.BAR, r < 1.0), r)


if __name__ == "__main__":
    unittest.main()
