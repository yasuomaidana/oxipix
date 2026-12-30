# opencv-gate

The harness of the `opencv-gate` workflow. How to start it: [../README.md](../README.md).

- `cpp/` and `src/` are the two sides: same kernel names, parameters and input bytes. `cells.py` lists the cells.
- Modes: `one` (one thread each, CPU time), `all` (all threads, wall clock), `direct` (oxipix called outside a
  rayon pool), `spaced` and `spacedall` (calls 2 ms apart, median and remap).
- A cell is the lower quartile of interleaved rounds (each round is the median of up to 30 samples of one process).
  Cells above 1.05 are run a second time in the same job.
- Both sides read the same input bytes and allocate a fresh output on every call.
- The harness always comes from the branch the workflow runs on; only the library comes from the measured ref.
  Each kernel family is a cargo feature: a family that does not compile against the ref shows as `n/a`.

## Verdicts

`verdict.py` is the only code that turns two times into a ratio, a printed number and a verdict; `report.py` (the
summary of a run) and `table.py` (the tables of the READMEs) both call it. It works on the unrounded times.

| Verdict | Rule |
|---|---|
| `faster` | ratio below 1.0 |
| `parity` | ratio from 1.0 to 1.05, both included |
| `slower` | ratio above 1.05, and the re-run is not at or below 1.05 (a missing re-run does not clear the cell) |
| `unconfirmed` | above 1.05 in the first run, at or below it in the re-run: neither a pass nor a failure |
| `mismatch` | the output fingerprints differ, so the two sides did different work |
| `n/a`, `error`, `missing` | the ref lacks the API; a side failed; the cell has no row |

Only cells above 1.05 are run again, so taking the better of the two readings would favour a pass: that is why such
a cell is `unconfirmed` and is counted apart. The summary of a run marks (❗) the `slower` cells and gives the number
of rows that were above 1.05 only in the first run. A ratio is printed with two decimals, or with more when two
would put it on the other side of 1.0 or 1.05 (1.0504 is not printed as 1.05). A group of cells has the worst verdict
of its cells.

The fingerprint is coarse: the same size and a mean within 2 grey levels or 5 %, or a count within 25 %. It catches
different work, not a different pixel.

## The tables of the READMEs

```sh
gh run download <run id> -D /tmp/gate                    # the artifacts of a whole run of one commit
python3 -B table.py --collect /tmp/gate --run <run id>   # writes docs/research/opencv-parity/results/gate/main.jsonl
python3 -B table.py                                      # rewrites the marked blocks from that file
python3 -B table.py --check                              # what CI runs: exit 1 when a block differs
python3 -B -m unittest discover -s tests                 # the tests of verdict.py, report.py and table.py
```

- `main.jsonl` holds the description of the run (run id, commit, and per platform the processors, OpenCV, rustc and
  day) and one line per cell with the unrounded times of the first run and of the re-run.
- A block is the text between `<!-- opencv-gate:<name>:begin -->` and `<!-- opencv-gate:<name>:end -->`. `summary` has
  the caption, the counts and one row per kernel (the worst ratio over its sizes, per platform, for one thread and for
  all threads, where `all` covers the modes `all`, `direct`, `spaced` and `spacedall`). `cells` has every cell with
  both times. Ratios, verdicts and counts are computed, never typed.
- `--collect` stops when the jobs measured different commits or a shard is absent. A cell that a whole run measures
  and the file lacks reads `missing` and makes its kernel `missing`.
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
