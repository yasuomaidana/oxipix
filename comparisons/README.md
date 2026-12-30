# Comparisons

## OpenCV gate

`.github/workflows/opencv-gate.yml` measures oxipix against OpenCV on macOS arm64 (with and without `apple-pool`),
Linux arm64 and Linux x86_64, and writes one oxipix/OpenCV ratio table to the summary of the run. A ratio above
1.05 that repeats in the in-job re-run is marked.

```sh
# A branch, a commit SHA or a pull request number; kernels are names or patterns, empty means all.
gh workflow run opencv-gate.yml -f ref=89 -f 'kernels=resize_*,canny'
# Also build the merge base with `base` (default main) and report slowdowns.
gh workflow run opencv-gate.yml -f ref=my-branch -f before_after=true -f base=main
```

### Without `workflow_dispatch`

GitHub offers `workflow_dispatch` only for a workflow that is on the default branch. A push to a `bench/run-**`
branch starts the same run and reads `comparisons/bench-request.txt`. The branch must contain the harness:

```sh
git switch -c bench/run-mine origin/main   # before the merge: the branch that adds the gate
printf 'ref=main\nkernels=canny,median3_rgb\nbefore_after=true\n' > comparisons/bench-request.txt
git add comparisons/bench-request.txt
git commit -m "bench: request"
git push -u origin bench/run-mine
```

Delete the branch afterwards. Keys: `ref`, `kernels`, `before_after`, `base`.

### The tables of the READMEs

The performance tables of `README.md`, `crates/oxipix-imgproc/README.md` and `crates/oxipix-mosaic/README.md` are
generated from the stored results of one whole run of `main`
(`docs/research/opencv-parity/results/gate/main.jsonl`), and CI fails when they differ:

```sh
gh workflow run opencv-gate.yml --ref main -f ref=<commit of main>   # no kernels, no before_after: every cell
gh run download <run id> -D /tmp/gate
python3 -B comparisons/opencv-gate/table.py --collect /tmp/gate --run <run id>
python3 -B comparisons/opencv-gate/table.py --compare /tmp/gate/ratio-table/table.md
python3 -B comparisons/opencv-gate/table.py              # then commit main.jsonl and the changed files
```

Details: [opencv-gate/README.md](opencv-gate/README.md#the-tables-of-the-readmes).

### Reading the table

See [opencv-gate/README.md](opencv-gate/README.md) for what is measured and the limits.
