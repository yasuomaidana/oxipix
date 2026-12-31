# opencv-gate

The harness of the `opencv-gate` workflow. How to start it: [../README.md](../README.md).

- `cpp/` and `src/` are the two sides: same kernel names, parameters and input bytes. `cells.py` lists the cells.
- Modes: `one` (one thread each, CPU time), `all` (all threads, wall clock), `direct` (oxipix called outside a
  rayon pool), `spaced` and `spacedall` (calls 2 ms apart, median and remap).
- A cell is the lower quartile of interleaved rounds (each round is the median of up to 30 samples of one process).
  Cells above 1.05 are run a second time in the same job.
- Both sides read the same input bytes and allocate a fresh output on every call, but for the `*_into` cells
  ([Kept pictures](#kept-pictures)).
- The harness always comes from the branch the workflow runs on; only the library comes from the measured ref.
  Each kernel family is a cargo feature: a family that does not compile against the ref shows as `n/a`.

## The tables of the READMEs

`table.py` generates the performance tables of `README.md`, `crates/oxipix-imgproc/README.md`,
`crates/oxipix-mosaic/README.md` and `docs/research/opencv-parity/results/gate/main.md` from one stored run of `main`
with every kernel and without `before_after`. From the root of the repository:

```sh
gh run download <run id> -D /tmp/gate                                           # every artifact of the run
python3 -B comparisons/opencv-gate/table.py --collect /tmp/gate --run <run id>  # writes results/gate/main.jsonl
python3 -B comparisons/opencv-gate/table.py --compare /tmp/gate/ratio-table/table.md  # against the run's own report
python3 -B comparisons/opencv-gate/table.py                                     # rewrites the marked blocks
python3 -B comparisons/opencv-gate/table.py --check                             # what CI runs: exit 1 on a difference
python3 -B -m unittest discover -s comparisons/opencv-gate/tests                # the tests of the Python code
```

- `main.jsonl` holds the description of the run (run id, commit, kernel list, and per platform the processors, OpenCV,
  rustc, day, load before measuring and the kernel families that did not compile), one line per cell with the unrounded
  times of the first run and of the re-run, and one line per output comparison (`accuracy.jsonl`). Rows of the merge
  base are left out. `kernels` is the kernel list of the request (empty for a whole run); `listed_kernels` is every
  kernel that `cells.py` listed at the measured commit.
- `--collect` stops when a platform has no job, when the jobs measured different commits or when a shard is absent.
  It reads `listed_kernels` from the measured commit with `git show`, so that commit must be in the clone.
  `--kernels` records the kernel list of a run that did not measure everything; the caption then names it.
- A block is the text between `<!-- opencv-gate:<name>:begin -->` and `<!-- opencv-gate:<name>:end -->`. `summary` has
  the caption, the counts and one row per kernel; `imgproc`, `mosaic` and `vectorize` are the same for the kernels of
  one crate (`CRATES` in `table.py`); `cells` has the totals of the report, every cell with both times and the output
  comparison. Writing is idempotent: a second run changes no byte.
- No state is decided in `table.py`. Ratios, printed numbers and the states pass, unconfirmed, miss, error and not
  measured come from `tally.py` ([Totals](#totals)), so a cell reads the same in the report of a run and in a README.
  Bold is a miss, `?` is unconfirmed, and neither is ever counted or printed as a pass. `faster` and `parity` split
  the kernels that pass in every cell: all below 1.0, or all at most 1.05.
- A row of the kernel table prints, per build and for one thread and all threads, the largest ratio among the cells in
  the worst state (miss, then unconfirmed, then pass), and in brackets the cells without a verdict: `n/a` (the ref
  lacks the API), `missing` (no result), `skipped` (left out on that platform, `cells.SKIPPED`), `≠` (different work),
  `OpenCV error`, `**error**`. "All threads" covers the modes `all`, `direct`, `spaced` and `spacedall`.
- `Output` is the comparison of whole outputs (`accuracy.py`) over every build and size of the kernel, the odd width
  included; `—` is a kernel without a rule. The cells that are compared and not timed on purpose (the odd width,
  `page_panorama_apart`) have no row of times, and the block says so.
- A kernel added to `cells.py` after the stored run changes no table and does not fail `--check`: `table.py` only names
  it ("added after this run, not measured yet"). Store a new run of `main` once the kernel is there.
- Any other cell that a whole run measures and the file lacks is "not measured: no result". So a new size or mode of a
  kernel in `listed_kernels` changes the tables: run `table.py` again in the same change, and store a new run later. A
  file without `listed_kernels` judges every kernel this way.
- The run must come from a harness that writes `cpu`, `measured` and `shard` to `env.txt` (this one does); for an
  older run give `--date`, and the caption says that the processor was not recorded.

## Kept pictures

The `*_into` cells (`gaussian14_gray_into`, `gaussian10_rgb_into`, `gaussian11r2_rgb_into`, `gaussian25_rgb_into`,
`warp_blur_into`) write into pictures that both sides keep from call to call: oxipix into a picture of the caller,
OpenCV into a `cv::Mat` it allocates in the first call only. They have the sizes, parameters and modes of the cells
without `_into`, which allocate their output in every call on both sides. `gaussian25_rgb` and `gaussian25_rgb_into`
are a window of 11 taps (sigma 2.5): the windows above 9 taps are another kernel in oxipix.
When the output is wanted, before the timed calls, the oxipix side also runs the allocating form and stops if the kept
picture is not the same, byte for byte; it starts full of other bytes. Against OpenCV these cells have the `parity`
mark of the other Gaussian cells: size and mean.

## Pages

The `page_*` cells run whole pages, A4 at 150 dpi (1240x1754) and 300 dpi (2480x3508) and a 12 MP photo
(4000x3000), with the parameters of a document pipeline: single colour planes for the filters, RGBA for the warps.
The input is a synthetic page of text (`src/page.rs`). Kernels that work pixel by pixel are also compared, not timed, at
the odd width 1241x1754, because all other widths are multiples of 8.

Functions without one OpenCV call are measured against the nearest pipeline, so their ratio compares two ways to the
same result and not two versions of one algorithm. Both tables mark them with ≈:

| cell | OpenCV side |
|---|---|
| `page_unsharp` | `GaussianBlur`, then a masked `addWeighted` |
| `page_crop` | a copy of the rectangle (oxipix: `unwarp_quad_rgba` of an upright quadrilateral) |
| `page_planes` | `split`, a copy of each plane, `merge` (oxipix: `map_rgb_channels`) |
| `page_overlap` | `matchTemplate` of the top strip, best row (oxipix: zero-mean differences on a sparse grid) |
| `page_drift` | `phaseCorrelate` of the shared strip |
| `page_stitch_*` | copies, and `addWeighted` or `blendLinear` row by row over the shared part |
| `page_panorama`, `page_panorama_scene` | ORB, `BFMatcher`, `findHomography`, `warpPerspective`, `blendLinear` |
| `page_panorama_apart` | the same registration, refused below a confidence of 1 as in `cv::Stitcher`; not timed |
| `page_dewarp` | Otsu, `findContours`, `boundingRect`, crop |
| `page_vectorize` | Otsu, every fourth pixel, `findContours`, `approxPolyDP` |
| `page_phash`, `page_dhash` | the steps of `img_hash` (a contrib module) with `resize` and `dct` |

## Output comparison

`accuracy.py` compares the whole outputs of the `page_*` cells against one rule per kernel (the top of the file has
them all), in the modes `one`, `all` and `direct`, each with the OpenCV run its time is compared with. The worst mode
counts, and the table names the modes where they differ. The `parity` mark of the ratio table compares only size, mean
or a few numbers. The rules:

- Identical where the library promises it or only one answer is right, otherwise every sample within 12 grey levels
  (5 %). The 99.9th percentile is shown beside the largest difference.
- `page_skew`, `page_undistort`, `page_unwarp`: OpenCV fades the outermost pixel of the source into the border and
  oxipix cuts it off. A pixel is left out only if it shows that edge of the source (`src/edge.rs`) and the two sides
  differ in opacity; at most 0.5 % of the pixels may be, and the table shows how many.
- Where the picture OpenCV makes with one thread differs from the one it makes with all threads, by at most one level,
  OpenCV has no single answer. Then the mode `one` too is compared with the picture of all threads, which oxipix
  documents as its reference. The harness finds these cells by comparing OpenCV with itself, marks them in both tables
  (‡) and counts them beside the totals. A larger difference between OpenCV's modes changes nothing: `one` is compared
  with one thread.
- `page_hough`: the 100 strongest lines are the same, because a deskew reads no others. The table also shows the share
  of all lines that differ.
- `page_components*`: every pixel belongs to the same component once the numbers are matched, and every component has
  the same box, area and centre. The table shows how many are numbered otherwise.
- `page_contours`: the same contours with the same area, box and points, in any order, from any start point and either
  way round. The table shows the share that starts or runs otherwise.
- `page_panorama*`: against the picture the frames were cut from. 18 patches over both frames must be found within
  1 pixel of their place, 99.9 % of the samples must be within 12 levels, every sample within 12 levels of what the
  true picture shows within a pixel, and the canvas within 1 pixel. OpenCV's numbers are shown and change no limit.
- `page_panorama_apart`: two halves of a page that do not overlap but repeat five text lines must be refused. For a ref
  that also refuses pages of text that do overlap, this proves nothing: the table says so, and the cell counts as not
  measured.
- `page_vectorize`: numbers of paths and points. This can show a miss, but equal counts do not prove equal paths.

### What the comparison does not notice

Within the rules:

- Differences up to the limits: 12 levels, 5 % of the bits of `page_dhash`, 5 % of the numbers of `page_vectorize`, 1 of
  `page_overlap` and of the level of `page_otsu_vectorize`, 1 pixel in a panorama. A picture that is 12 levels too dark
  everywhere passes. A stroke of one pixel that a panorama loses on less than 0.1 % of the samples passes.
- Wrong lines of `page_hough` after the first 100, and the order of those 100.
- Equal numbers of wrong paths in `page_vectorize`: the paths themselves are not compared.
- A wrong opacity on the one-pixel edge of a warped source, on up to 0.5 % of the pixels.
- The order of components, contours and measures, the numbers of the components, and the start and direction of a
  contour. For components and contours the table shows the numbers, starts and directions that differ.
- The match score of `page_overlap`: oxipix returns a mean difference and OpenCV a correlation, which have no common
  scale. For the same reason nothing checks that a bad match gets a bad score.
- For the cells marked ‡: that oxipix with one thread differs by a level from OpenCV with one thread. Only the mark
  tells.

What no cell shows:

- Other inputs: one synthetic page of upright text, one texture, one angle, one lens, one odd width, and no odd width
  for `page_measures`, `page_hough`, the hashes, `page_overlap`, `page_drift`, the panoramas and `page_vectorize`.
- Panorama frames are exact crops of one picture, without tilt, change of light or noise between them.
- `page_panorama_apart` is one layout per size. It does not measure how often wrong pairs are stitched.
- The horizontal axis of the overlap and the drift, and the small crops that a document pipeline vectorises and hashes.
- Results that change from call to call: each output is computed once per mode. The outputs of the timed calls are not
  compared, and other numbers of threads than one and all are not tried.
- Slow cells whose first time is at most 1.05 by chance, see Totals.
- Kernels without a rule (all but `page_*`): their `parity` mark allows 25 % other counts, and compares pictures by size
  and mean only.

`selfcheck.py` damages the outputs (a shifted text line, one wrong row, a small block, a hole, one wrong label, one
moved contour point, a blank panorama; `src/damage.rs` has them all) and fails when a rule does not notice.
The comparison has no timing, so it also runs on a busy machine:

```sh
c++ -O3 -std=c++17 cpp/*.cpp $(pkg-config --cflags --libs opencv5) -o bin/gate_cpp
cargo build --release --all-features && cp target/release/cvg-bench bin/ox_head-pool
bin/ox_head-pool prep data assets 1240x1754 1241x1754 2480x3508 4000x3000
python3 -B selfcheck.py && python3 -B accuracy.py --only 'page_*'
```

## Totals

The report starts with how many cells passed, missed, failed or were not measured, out of those the request should have
measured, with the cells against a nearest pipeline apart. "Time and output" counts a cell only if both pass. Missing
jobs, errors of OpenCV, skipped cells and different work (the `parity` mark) are "not measured", and are named with the
reason. A time above 1.05 is measured a second time. It is a miss unless the second time is at most 1.05; then the cell
is "unconfirmed", which is neither a pass nor a miss and has its own column and a `?` in the table: taking the better of
two readings would lean towards a pass. A missing or failed second time leaves the miss. A time of at most 1.05 gets no
second look, so the totals still lean towards a pass. `tally.py` has `ratio`, `confirmed`, `shown` and `BAR` for this. To report downloaded artifacts:

```sh
KERNELS='page_*' PLATFORMS=macos-arm64,linux-arm64,linux-x86_64 python3 -B report.py <directory of the gate-* folders>
```

## Limits

- Refs from before the `crates/oxipix-imgproc` layout do not build.
- Linux uses OpenCV built from source (cached); macOS uses the current Homebrew OpenCV. The version of each is in
  the summary.
- Hosted runners are shared and noisy: trust a mark that repeats, and re-run before drawing conclusions from
  differences of a few percent.
- A repeated mark is not proof. On macOS, two builds of the same median code have read up to ×1.3 apart in both
  runs (`all` and `spaced` modes): check a 🐢 with a second run.
- A measured ref can run arbitrary code on the runner (build scripts). The jobs have a read-only token, but read a
  pull request from a fork before you measure it.
- A full run with `before_after` takes hours of runner time; give `kernels` when you can.

A new kernel needs a line in `cells.py`, a case in `cpp/` and one in `src/cases/` (a new family also needs a feature
in `Cargo.toml`). A new `page_*` kernel also needs a rule in `accuracy.py`.
