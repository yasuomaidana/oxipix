"""The README tables (`table.py`): storing a run, the blocks it gives, and the check that catches a stale block."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import table  # noqa: E402

REF = "a" * 40
ENV = ["OpenCV 5.1.0; rustc 1.101.0 (x 2026-12-22); Linux x86_64", f"ref {REF}; merge base {'b' * 40}",
       "cpu: Some CPU, 4 threads", "measured: 2026-12-26", "load before measuring: 1.50"]


def raw(kernel, r, mode="one", build="head-parallel", **more):
    row = dict(kernel=kernel, size="451x300", build=build, mode=mode, ox_ms=r * 2.0, ocv_ms=2.0, r=r, load_max=1.0,
               rounds=9, parity=True)
    return dict(row, **more)


def job(root, name, rows, env=ENV, shard="0/1"):
    (root / name).mkdir()
    (root / name / "env.txt").write_text("\n".join(env + [f"shard: {shard}"]) + "\n")
    (root / name / "raw.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))


class Stored(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir()
        self.results = self.root / "main.jsonl"
        # Only the cells of the test, not every cell of a whole run.
        expected, table.expected = table.expected, lambda columns: set()
        self.addCleanup(setattr, table, "expected", expected)
        self.whole_run = expected

    def collect(self):
        return table.main(["--collect", str(self.artifacts), "--run", "42", "--results", str(self.results)])

    def stored(self, rows):
        job(self.artifacts, "gate-linux-x86_64-0", rows)
        self.collect()
        return table.load(self.results)


class Collect(Stored):
    def test_keeps_the_unrounded_times_of_the_measured_ref_and_its_re_run(self):
        rows = [raw("canny", 1.2), raw("canny", 1.0, rerun=True), raw("canny", 9.0, build="base-parallel")]
        meta, found = self.stored(rows)
        first, again = found[("linux-x86_64", "parallel", "canny", "451x300", "one")]
        self.assertEqual((first["ox_ms"], first["ocv_ms"], again["ox_ms"]), (2.4, 2.0, 2.0))
        self.assertEqual(len(found), 1)
        self.assertEqual((meta["run"], meta["ref"]), ("42", REF))

    def test_records_what_the_platform_ran_on(self):
        meta, _ = self.stored([raw("canny", 1.0)])
        self.assertEqual(meta["platforms"]["linux-x86_64"],
                         dict(cpu=["Some CPU, 4 threads (1 of 1 jobs)"], jobs=1, measured=["2026-12-26"],
                              opencv=["5.1.0"], os=["Linux x86_64"], rustc=["1.101.0 (x 2026-12-22)"]))

    def test_stops_when_the_jobs_measure_different_commits(self):
        job(self.artifacts, "gate-linux-x86_64-0", [raw("canny", 1.0)])
        job(self.artifacts, "gate-linux-arm64-0", [raw("canny", 1.0)], env=ENV[:1] + ["ref " + "c" * 40])
        with self.assertRaisesRegex(SystemExit, "one commit"):
            self.collect()

    def test_stops_when_a_shard_is_absent(self):
        job(self.artifacts, "gate-linux-x86_64-0", [raw("canny", 1.0)], shard="0/2")
        with self.assertRaisesRegex(SystemExit, "shards"):
            self.collect()

    def test_keeps_an_error_row(self):
        row = dict(kernel="clahe", size="451x300", build="head-parallel", mode="one", error="unavailable at this ref")
        _, found = self.stored([row])
        self.assertEqual(table.verdict(*next(iter(found.values()))), "n/a")


class Blocks(Stored):
    def summary(self, rows):
        return table.summary(*self.stored(rows))

    def test_the_caption_names_run_commit_processor_opencv_and_day(self):
        text = self.summary([raw("canny", 1.0)])
        self.assertIn("[`opencv-gate` run 42](https://github.com/yasuomaidana/oxipix/actions/runs/42)", text)
        self.assertIn("at commit `aaaaaaa`", text)
        self.assertIn("- **linux-x86_64**: Some CPU, 4 threads (1 of 1 jobs); OpenCV 5.1.0; rustc 1.101.0 "
                      "(x 2026-12-22); measured 2026-12-26; 1 jobs; highest load average 1.0.", text)

    def test_a_kernel_row_shows_the_worst_ratio_per_thread_setting(self):
        rows = [raw("canny", 0.8), raw("canny", 1.3, mode="all"), raw("canny", 1.3, mode="all", rerun=True),
                raw("canny", 0.5, mode="direct")]
        line = [x for x in self.summary(rows).splitlines() if x.startswith("| `canny`")][0]
        self.assertIn("| 0.80 | **1.30** |", line)

    def test_cells_a_whole_run_measures_and_the_file_lacks_read_missing(self):
        table.expected = self.whole_run
        text = self.summary([raw("canny", 0.8)])
        self.assertTrue("| 0.80 (5 missing) |" in text)
        canny = [x for x in text.splitlines() if x.startswith("| `canny`")][0]
        self.assertRegex(canny, r"missing: \d+ of \d+ cells \|$")
        self.assertIn("| `median3_rgb` |", text)

    def test_the_counts_are_computed_from_the_cells(self):
        rows = [raw("canny", 0.8), raw("canny", 1.3, mode="all"), raw("canny", 1.3, mode="all", rerun=True),
                raw("sobel_x", 1.2), raw("sobel_x", 1.0, rerun=True), raw("fast", 0.5, parity=False)]
        _, found = self.stored(rows)
        column = [("linux-x86_64", "parallel")]
        self.assertEqual(list(table.count_rows(column, found)), ["| Linux x86_64 | 1 of 3 | 0 of 1 | 1 | 1 | 1 mismatch |\n"])
        self.assertEqual(table.kernel_counts(found),
                         "Of 3 kernels, **0** are within 1.05 of OpenCV's time or faster in every cell on every "
                         "platform (0 of them faster in every cell), and **1** have at least one cell above 1.05. "
                         "Other kernels: 1 mismatch; 1 unconfirmed.")

    def test_group_cells_are_marked_by_their_verdict(self):
        one = lambda r, **more: (dict(ox_ms=r, ocv_ms=1.0, **more), None)
        self.assertEqual(table.group_text([one(0.5), one(1.04)]), "1.04")
        self.assertEqual(table.group_text([(one(1.3)[0], one(1.0)[0]), one(0.5)]), "1.30 ?")
        self.assertEqual(table.group_text([one(0.5, parity=False)]), "0.50 ≠")
        self.assertEqual(table.group_text([({"error": "unavailable"}, None)]), "n/a")
        self.assertEqual(table.group_text([]), "")
        self.assertEqual(table.group_text([(None, None)]), "1 missing")

    def test_every_cell_prints_both_times_and_the_ratio(self):
        text = table.every_cell(*self.stored([raw("canny", 1.3), raw("canny", 1.1, rerun=True)]))
        self.assertIn("| `canny` | 451x300 | one | **2.600 / 2.000 (1.30)**, re-run 1.10 |\n", text)


class Check(Stored):
    def setUp(self):
        super().setUp()
        self.stored([raw("canny", 0.8)])
        self.page = self.root / "README.md"
        self.page.write_text("before\n<!-- opencv-gate:summary:begin -->\nold\n<!-- opencv-gate:summary:end -->\nafter\n")

    def run_table(self, *more):
        with contextlib.redirect_stderr(io.StringIO()):
            return table.main(["--results", str(self.results), str(self.page), *more])

    def test_a_stale_block_fails_the_check_and_is_left_alone(self):
        before = self.page.read_text()
        self.assertEqual(self.run_table("--check"), 1)
        self.assertEqual(self.page.read_text(), before)

    def test_writing_makes_the_check_pass_and_keeps_the_text_around_the_block(self):
        self.assertEqual(self.run_table(), 0)
        self.assertEqual(self.run_table("--check"), 0)
        text = self.page.read_text()
        self.assertTrue(text.startswith("before\n<!-- opencv-gate:summary:begin -->\nMeasured by"))
        self.assertTrue(text.endswith("<!-- opencv-gate:summary:end -->\nafter\n"))

    def test_a_hand_edit_of_one_number_fails_the_check(self):
        self.run_table()
        self.page.write_text(self.page.read_text().replace("| 0.80 |", "| 0.79 |", 1))
        self.assertEqual(self.run_table("--check"), 1)

    def test_a_file_without_a_block_stops(self):
        self.page.write_text("no block\n")
        with self.assertRaisesRegex(SystemExit, "no opencv-gate block"):
            self.run_table("--check")

    def test_a_block_without_its_end_stops(self):
        self.page.write_text("<!-- opencv-gate:summary:begin -->\n")
        with self.assertRaisesRegex(SystemExit, "not one ordered pair"):
            self.run_table()


if __name__ == "__main__":
    unittest.main()
