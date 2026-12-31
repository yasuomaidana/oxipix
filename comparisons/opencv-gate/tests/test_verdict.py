"""`python3 -m unittest discover -s comparisons/opencv-gate/tests`: the ratio, the printed number and the state of a
cell (`tally.py`), which the report of a run and the tables of the READMEs both use."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tally as t  # noqa: E402


def row(ours, theirs=1.0, parity=True, **more):
    return dict(ox_ms=ours, ocv_ms=theirs, parity=parity, **more)


def state(first, again=None):
    return t.time_state([first, again])[0]


class Ratio(unittest.TestCase):
    def test_is_oxipix_over_opencv_from_the_unrounded_times(self):
        self.assertEqual(t.ratio(row(3.0, 2.0)), 1.5)
        # 0.0624 / 0.0595 is 1.0487; the same times rounded to three decimals give 0.062 / 0.060 = 1.033.
        self.assertAlmostEqual(t.ratio(row(0.0624, 0.0595)), 1.04874, places=5)

    def test_is_none_without_both_times(self):
        for bad in (None, {}, {"error": "x"}, row(1.0, 0.0), dict(ocv_ms=1.0)):
            self.assertIsNone(t.ratio(bad), bad)


class State(unittest.TestCase):
    def test_the_bar_itself_passes_and_anything_above_does_not(self):
        self.assertEqual(state(row(1.05)), t.PASS)
        self.assertEqual(state(row(1.0500001)), t.MISS)

    def test_a_missing_or_failed_re_run_does_not_clear_a_cell_above_the_bar(self):
        self.assertEqual(state(row(1.2), None), t.MISS)
        self.assertEqual(state(row(1.2), {"error": "timeout"}), t.MISS)

    def test_a_re_run_at_or_below_the_bar_makes_the_cell_unconfirmed_not_a_pass(self):
        self.assertEqual(state(row(1.2), row(1.05)), t.UNCONFIRMED)
        self.assertEqual(state(row(1.2), row(1.06)), t.MISS)

    def test_a_re_run_never_turns_a_cell_within_the_bar_into_a_miss(self):
        self.assertEqual(state(row(1.01), row(3.0)), t.PASS)

    def test_only_an_error_of_oxipix_is_an_error(self):
        self.assertEqual(t.time_state([{"error": "exit 101"}, None]), (t.ERROR, "oxipix returned an error"))
        self.assertEqual(t.time_state([{"error": "unavailable at this ref: clahe"}, None]), (t.UNMEASURED, t.LACKS))
        self.assertEqual(t.time_state([{"error": "OpenCV: exit 1"}, None]), (t.UNMEASURED, "OpenCV failed"))

    def test_cells_without_a_ratio_are_not_measured(self):
        self.assertEqual(t.time_state([None, None]), (t.UNMEASURED, "no result"))
        self.assertEqual(t.time_state([row(1.0, 0.0), None]), (t.UNMEASURED, "no ratio"))

    def test_different_work_is_not_measured_whatever_the_ratio(self):
        self.assertEqual(state(row(0.5, parity=False)), t.UNMEASURED)
        self.assertEqual(state(row(2.0, parity=False), row(2.0)), t.UNMEASURED)

    def test_the_worst_state_of_two_wins_and_unconfirmed_is_worse_than_a_pass(self):
        def worst(*states):
            return t.worst([(s, "") for s in states])[0]

        self.assertEqual(worst(t.PASS, t.UNCONFIRMED), t.UNCONFIRMED)
        self.assertEqual(worst(t.UNCONFIRMED, t.UNMEASURED), t.UNMEASURED)
        self.assertEqual(worst(t.UNMEASURED, t.MISS), t.MISS)
        self.assertEqual(worst(t.MISS, t.ERROR), t.ERROR)


class Confirmed(unittest.TestCase):
    def test_needs_a_first_reading_above_the_bar(self):
        self.assertFalse(t.confirmed(None, None))
        self.assertFalse(t.confirmed(1.05, 2.0))
        self.assertTrue(t.confirmed(1.06, None))
        self.assertTrue(t.confirmed(1.06, 1.06))
        self.assertFalse(t.confirmed(1.06, 1.0))


class Shown(unittest.TestCase):
    def test_two_decimals_when_they_do_not_change_the_side(self):
        self.assertEqual(t.shown(0.874), "0.87")
        self.assertEqual(t.shown(1.05), "1.05")
        self.assertEqual(t.shown(7.326), "7.33")

    def test_more_decimals_for_a_ratio_that_would_round_across_the_bar_or_across_one(self):
        self.assertEqual(t.shown(1.0504), "1.0504")
        self.assertEqual(t.shown(1.051), "1.051")
        self.assertEqual(t.shown(0.9991), "0.999")
        self.assertEqual(t.shown(1.0496), "1.05")

    def test_the_printed_number_always_reads_as_its_state(self):
        for k in range(9000, 11000):
            r = k / 10000 + 3e-7
            text = float(t.shown(r))
            self.assertEqual((text > t.BAR, text < 1.0), (r > t.BAR, r < 1.0), r)


if __name__ == "__main__":
    unittest.main()
