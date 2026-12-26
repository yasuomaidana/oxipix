"""The summary of a run (`report.py`) and the pure parts of the driver (`gate.py`, `cells.py`, `request.py`)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cells  # noqa: E402
import gate  # noqa: E402
import report  # noqa: E402
import request  # noqa: E402


def measured(r, parity=True, base=1.0):
    """A row whose ratio to OpenCV is `r`; oxipix takes `r * base` ms."""
    return dict(ox_ms=r * base, ocv_ms=base, r=r, parity=parity)


def sides(first, again=None, base=(None, None)):
    return {"head": [first, again], "base": list(base)}


class Cell(unittest.TestCase):
    def test_a_cell_within_the_bar_is_plain(self):
        self.assertEqual(report.cell(sides(measured(0.874))), ("0.87", set()))

    def test_a_cell_above_the_bar_twice_is_marked(self):
        text, flags = report.cell(sides(measured(1.3), measured(1.2)))
        self.assertEqual((text, flags), ("**1.30** ❗ (1.20)", {"above"}))

    def test_a_cell_above_the_bar_without_its_re_run_is_marked(self):
        self.assertEqual(report.cell(sides(measured(1.3))), ("**1.30** ❗", {"above"}))

    def test_a_cell_cleared_by_its_re_run_is_counted_apart(self):
        self.assertEqual(report.cell(sides(measured(1.3), measured(1.0))), ("1.30 (1.00)", {"once"}))

    def test_a_ratio_just_above_the_bar_is_not_printed_as_the_bar(self):
        self.assertEqual(report.cell(sides(measured(1.0504), measured(0.98)))[0], "1.0504 (0.98)")

    def test_a_slowdown_against_the_merge_base_needs_both_runs(self):
        base = (measured(1.0), measured(1.0))
        self.assertEqual(report.cell(sides(measured(1.2), measured(1.2), base)),
                         ("**1.20** ❗ (1.20) ×1.20 🐢", {"above", "slower"}))
        once = report.cell(sides(measured(1.2), measured(1.0), base))
        self.assertEqual(once, ("1.20 (1.00) ×1.20", {"once"}))

    def test_cells_without_a_ratio_say_why(self):
        self.assertEqual(report.cell({}), ("", set()))
        self.assertEqual(report.cell(sides({"error": "unavailable at this ref: x"})), ("n/a", set()))
        self.assertEqual(report.cell(sides({"error": "exit 1"})), ("error", set()))
        self.assertEqual(report.cell(sides(dict(ox_ms=1.0, ocv_ms=0.0, r=None, parity=True))), ("error", set()))

    def test_different_work_keeps_its_ratio_and_gets_a_mark(self):
        self.assertEqual(report.cell(sides(measured(0.5, parity=False)))[0], "0.50 ≠")


class Table(unittest.TestCase):
    def found(self):
        key = lambda platform, kernel: (platform, "parallel", kernel, "256x256", "one")
        return {key("a", "k1"): sides(measured(1.3), measured(1.3)), key("b", "k1"): sides(measured(0.9)),
                key("a", "k2"): sides(measured(1.3), measured(1.0))}

    def test_counts_rows_by_flag_and_rows_with_an_empty_cell(self):
        _, line, flagged = report.table(self.found())
        self.assertEqual({k: len(v) for k, v in flagged.items()}, dict(above=1, once=1, slower=0, blank=1))
        self.assertEqual(line[("k2", "256x256", "one")], "| k2 | 256x256 | one | 1.30 (1.00) |  |\n")

    def test_the_summary_states_every_count(self):
        text = report.render(self.found(), {"a": ["OpenCV 5.1.0", "ref abc"]})
        self.assertIn("Rows with a cell above 1.05: 1. Rows with a repeated slowdown: 0.", text)
        self.assertIn("only in the first run (not marked): 1. Rows with an empty cell", text)
        self.assertIn("- **a**: OpenCV 5.1.0; ref abc\n", text)

    def test_a_platform_with_only_errors_is_missing(self):
        found = {("a", "parallel", "k", "s", "one"): sides({"error": "x"}),
                 ("b", "parallel", "k", "s", "one"): sides(measured(1.0))}
        self.assertEqual(report.missing(found), [])
        try:
            report.os.environ["PLATFORMS"] = "a,b,c"
            self.assertEqual(report.missing(found), ["a", "c"])
        finally:
            del report.os.environ["PLATFORMS"]


class Gate(unittest.TestCase):
    def test_the_lower_quartile_of_nine_rounds_is_the_third_smallest(self):
        self.assertEqual(gate.lower_quartile([9, 1, 8, 2, 7, 3, 6, 4, 5]), 3)
        self.assertEqual(gate.lower_quartile(list(range(15))), 4)
        self.assertEqual(gate.lower_quartile([5.0]), 5.0)

    def test_parity_of_pictures_is_size_and_mean(self):
        a = dict(w=10, h=10, mean=100.0)
        self.assertTrue(gate.parity(a, dict(w=10, h=10, mean=104.9)))
        self.assertFalse(gate.parity(a, dict(w=10, h=10, mean=105.1)))
        self.assertFalse(gate.parity(a, dict(w=11, h=10, mean=100.0)))

    def test_parity_of_counts_is_within_a_quarter(self):
        self.assertTrue(gate.parity(dict(w=100, h=1, mean=0), dict(w=75, h=1, mean=0)))
        self.assertFalse(gate.parity(dict(w=100, h=1, mean=0), dict(w=74, h=1, mean=0)))

    def test_parity_of_a_number_is_tight(self):
        self.assertTrue(gate.parity(dict(w=0, h=0, mean=0.5), dict(w=0, h=0, mean=0.5005)))
        self.assertFalse(gate.parity(dict(w=0, h=0, mean=0.5), dict(w=0, h=0, mean=0.502)))

    def rows(self, head, base):
        common = dict(kernel="k", size="s", mode="one", ocv_ms=1.0)
        return [dict(common, build="head-pool", ox_ms=head, r=head), dict(common, build="base-pool", ox_ms=base, r=base)]

    def test_a_cell_above_the_bar_runs_again(self):
        self.assertEqual(gate.suspects(self.rows(1.2, 1.2)), {("k", "s"): {("head-pool", "one"), ("base-pool", "one")}})
        self.assertEqual(gate.suspects(self.rows(1.0, 1.0)), {})

    def test_a_ref_slower_than_its_base_runs_again_with_the_base(self):
        self.assertEqual(gate.suspects(self.rows(0.9, 0.8)), {("k", "s"): {("head-pool", "one"), ("base-pool", "one")}})
        self.assertEqual(gate.suspects(self.rows(0.84, 0.8)), {})


class Cells(unittest.TestCase):
    def test_every_pair_is_listed_once(self):
        pairs = cells.pairs()
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_every_mode_has_an_opencv_run(self):
        modes = {m for k, s in cells.pairs() for m in cells.modes_for(k, s)}
        self.assertEqual({cells.opencv_mode(m) for m in modes}, {"one", "all", "spaced"})
        self.assertEqual(cells.opencv_mode("direct"), "all")

    def test_an_unknown_kernel_stops(self):
        with self.assertRaises(SystemExit):
            cells.pairs("no_such_kernel")

    def test_noisy_cells_get_more_rounds_only_in_a_full_length_run(self):
        self.assertEqual(cells.rounds_for("median3_rgb", "640x480", 9), 15)
        self.assertEqual(cells.rounds_for("ssim", "640x480", 9), 21)
        self.assertEqual(cells.rounds_for("ssim", "640x480", 3), 3)
        self.assertEqual(cells.rounds_for("canny", "640x480", 9), 9)


class Request(unittest.TestCase):
    def test_one_shard_per_sixty_pairs_up_to_five_on_every_platform(self):
        self.assertEqual(len(request.matrix(1)), 3)
        self.assertEqual(len(request.matrix(61)), 6)
        self.assertEqual({m["shards"] for m in request.matrix(10_000)}, {5})


if __name__ == "__main__":
    unittest.main()
