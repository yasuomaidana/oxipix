# opencv-gate

The harness of the `opencv-gate` workflow. How to start it: [../README.md](../README.md).

- `cpp/` and `src/` are the two sides: same kernel names, parameters and input bytes. `cells.py` lists the cells.
- Modes: `one` (one thread each, CPU time), `all` (all threads, wall clock), `direct` (oxipix called outside a
  rayon pool), `spaced` and `spacedall` (calls 2 ms apart, median and remap).
- A cell is the lower quartile of interleaved rounds. Cells above 1.05 are run a second time in the same job.
- The harness always comes from the branch the workflow runs on; only the library comes from the measured ref.
  Each kernel family is a cargo feature: a family that does not compile against the ref shows as `n/a`.

## Pages

The `page_*` cells run whole pages, A4 at 150 dpi (1240x1754) and 300 dpi (2480x3508) and a 12 MP photo
(4000x3000), with the parameters of a document pipeline: single colour planes for the filters, RGBA for the warps.
The input is a synthetic page of text (`src/page.rs`).

Functions without one OpenCV call are measured against the nearest pipeline, so their ratio compares two ways to the
same result and not two versions of one algorithm. Both tables mark them with ≈:

| cell | OpenCV side |
|---|---|
| `page_unsharp` | `GaussianBlur`, then a masked `addWeighted` |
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
them all). The `parity` mark of the ratio table compares only size, mean or a few numbers. The rules:

- Identical where the library promises it or only one answer is right, otherwise 5 % (12 grey levels).
- `page_skew`, `page_undistort`, `page_unwarp`: 12 levels where both sides are equally opaque. OpenCV fades the
  outermost pixel of the source into the border and oxipix cuts it off, so a band of one pixel differs. The band is
  limited to 0.5 % of the pixels, and the table shows it beside the difference over all pixels.
- `page_hough`: the 100 strongest lines are the same, because a deskew reads no others. The table also shows the share
  of all lines that differ.
- `page_panorama*`: both sides against the picture the frames were cut from: content within 1 pixel of its true place,
  and a 99.9th percentile error at most 12 levels above OpenCV's.
- `page_panorama_apart`: two halves of a page that do not overlap but repeat five text lines must be refused.
- `page_vectorize`: numbers of paths and points. This can show a miss, but equal counts do not prove equal paths.

`selfcheck.py` damages the outputs (a shifted text line, rotated lines, wrong opacity, a wrong number) and fails when
a rule does not notice. The comparison has no timing, so it also runs on a busy machine:

```sh
c++ -O3 -std=c++17 cpp/*.cpp $(pkg-config --cflags --libs opencv5) -o bin/gate_cpp
cargo build --release --all-features && cp target/release/cvg-bench bin/ox_head-pool
bin/ox_head-pool prep data assets 1240x1754 2480x3508 4000x3000
python3 -B selfcheck.py && python3 -B accuracy.py --only 'page_*'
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
