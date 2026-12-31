"""The summary of a run (`report.py`) and the pure parts of the driver (`gate.py`, `cells.py`, `request.py`)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cells  # noqa: E402
import gate  # noqa: E402
import report  # noqa: E402
import request  # noqa: E402
import tally  # noqa: E402

COLUMN = ("linux-x86_64", "parallel")


def measured(r, parity=True, base=1.0):
    """A row whose ratio to OpenCV is `r`; oxipix takes `r * base` ms."""
    return dict(ox_ms=r * base, ocv_ms=base, r=r, parity=parity)


def sides(first, again=None, base=(None, None)):
    return {"head": [first, again], "base": list(base)}


class Cell(unittest.TestCase):
    def test_a_cell_within_the_bar_is_plain(self):
        self.assertEqual(report.cell(sides(measured(0.874))), ("0.87", False, False))

    def test_a_cell_above_the_bar_twice_is_lost(self):
        self.assertEqual(report.cell(sides(measured(1.3), measured(1.2))), ("**1.30** ❗ (1.20)", True, False))

    def test_a_cell_above_the_bar_without_its_re_run_is_lost(self):
        self.assertEqual(report.cell(sides(measured(1.3))), ("**1.30** ❗ (no second run)", True, False))
        failed = report.cell(sides(measured(1.3), {"error": "exit 1"}))
        self.assertEqual(failed, ("**1.30** ❗ (second run failed)", True, False))

    def test_a_cell_at_or_below_the_bar_in_its_re_run_is_unconfirmed_and_not_lost(self):
        self.assertEqual(report.cell(sides(measured(1.3), measured(1.0))), ("1.30 (1.00) ?", False, False))

    def test_a_ratio_just_above_the_bar_is_not_printed_as_the_bar(self):
        self.assertEqual(report.cell(sides(measured(1.0504), measured(0.98)))[0], "1.0504 (0.98) ?")

    def test_a_slowdown_against_the_merge_base_needs_both_runs(self):
        base = (measured(1.0), measured(1.0))
        twice = report.cell(sides(measured(1.2), measured(1.2), base))
        self.assertEqual(twice, ("**1.20** ❗ (1.20) ×1.20 🐢", True, True))
        self.assertEqual(report.cell(sides(measured(1.2), measured(1.0), base)), ("1.20 (1.00) ? ×1.20", False, False))

    def test_cells_without_a_ratio_say_why_and_only_an_error_of_oxipix_is_lost(self):
        self.assertEqual(report.cell({}), ("", False, False))
        self.assertEqual(report.cell(sides({"error": "unavailable at this ref: x"})), ("n/a", False, False))
        self.assertEqual(report.cell(sides({"error": "OpenCV: exit 1"})), ("OpenCV error", False, False))
        self.assertEqual(report.cell(sides({"error": "exit 1"})), ("**error** ❗", True, False))
        self.assertEqual(report.cell(sides(dict(measured(1.0), ocv_ms=0.0))), ("no ratio", False, False))

    def test_different_work_keeps_its_ratio_and_gets_a_mark(self):
        self.assertEqual(report.cell(sides(measured(0.5, parity=False)))[0], "0.50 ≠")


class Table(unittest.TestCase):
    def setUp(self):
        key = lambda kernel, size, column=COLUMN: (*column, kernel, size, "one")  # noqa: E731
        self.found = {key("canny", cells.S): sides(measured(1.3), measured(1.3)),
                      key("canny", cells.S, ("linux-arm64", "parallel")): sides(measured(0.9)),
                      key("canny", cells.T): sides(measured(1.3), measured(1.0)),
                      key("page_planes", cells.A4): sides(measured(0.9))}
        self.states = tally.judge(self.found, {}, [COLUMN], "canny,page_planes")

    def test_counts_the_rows_with_a_lost_and_with_an_unconfirmed_cell(self):
        _, line, flagged, counts = report.table(self.found, self.states, set())
        self.assertEqual((counts, flagged), ((1, 0, 1), {("canny", cells.S, "one")}))
        self.assertEqual(line[("canny", cells.T, "one")], f"| canny | {cells.T} | one |  | 1.30 (1.00) ? |\n")

    def test_a_cell_against_the_nearest_pipeline_and_an_output_that_was_not_compared_are_marked(self):
        line = report.table(self.found, self.states, set())[1]
        self.assertEqual(line[("page_planes", cells.A4, "one")], f"| page_planes ≈ | {cells.A4} | one |  | 0.90 out? |\n")

    def test_the_summary_states_every_count(self):
        text = report.render(self.found, {"a": ["OpenCV 5.1.0", "ref abc"]}, self.states, set())
        self.assertIn("Rows with a lost cell or output: 1. Rows with a repeated slowdown: 0.", text)
        self.assertIn("Rows with an unconfirmed cell (not marked as lost): 1.", text)
        self.assertIn("- **a**: OpenCV 5.1.0; ref abc\n", text)

    def test_the_totals_count_an_unconfirmed_cell_apart_from_pass_and_miss(self):
        row = next(x for x in tally.counts(self.states).splitlines() if x.startswith("| time | same function"))
        # The 6 sizes of canny in 3 modes each: one miss, one unconfirmed, and 16 that the run did not measure.
        self.assertEqual(row, "| time | same function | 18 | 0 | 1 | 1 | 0 | 16 |")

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
        self.assertTrue(gate.parity("canny", a, dict(w=10, h=10, mean=104.9)))
        self.assertFalse(gate.parity("canny", a, dict(w=10, h=10, mean=105.1)))
        self.assertFalse(gate.parity("canny", a, dict(w=11, h=10, mean=100.0)))

    def test_parity_of_counts_is_within_a_quarter(self):
        self.assertTrue(gate.parity("fast", dict(w=100, h=1, mean=0), dict(w=75, h=1, mean=0)))
        self.assertFalse(gate.parity("fast", dict(w=100, h=1, mean=0), dict(w=74, h=1, mean=0)))

    def test_parity_of_a_number_has_the_tolerance_of_its_kernel(self):
        number = lambda v: dict(w=1, h=0, mean=v, values=[v])  # noqa: E731
        self.assertTrue(gate.parity("ssim", number(0.5), number(0.5005)))
        self.assertFalse(gate.parity("ssim", number(0.5), number(0.502)))
        self.assertTrue(gate.parity("page_overlap", number(350), number(351)))
        self.assertFalse(gate.parity("page_overlap", number(350), number(352)))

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

    def test_a_kept_picture_cell_has_the_sizes_and_modes_of_the_cell_that_allocates(self):
        kept = [k for k, _ in cells.pairs("*_into")]
        self.assertEqual(len(set(kept)), 5)
        for kernel in set(kept):
            plain = kernel.removesuffix("_into")
            self.assertEqual([s for _, s in cells.pairs(kernel)], [s for _, s in cells.pairs(plain)])
            self.assertEqual(cells.modes_for(kernel, cells.UHD), cells.modes_for(plain, cells.UHD))

    def test_a_page_cell_is_timed_in_every_mode_but_not_at_the_odd_width_and_not_a_refusal(self):
        self.assertEqual(tuple(cells.modes_for("page_gray", cells.PHOTO)), cells.MODES)
        self.assertNotIn(("page_gray", cells.ODD), cells.timed_pairs("page_gray"))
        self.assertIn(("page_gray", cells.ODD), cells.pairs("page_gray"))
        self.assertEqual(cells.timed_pairs("page_panorama_apart"), [])


class Request(unittest.TestCase):
    def test_one_shard_per_sixty_pairs_up_to_five_on_every_platform(self):
        self.assertEqual(len(request.matrix(1)), 3)
        self.assertEqual(len(request.matrix(61)), 6)
        self.assertEqual({m["shards"] for m in request.matrix(10_000)}, {5})


if __name__ == "__main__":
    unittest.main()
