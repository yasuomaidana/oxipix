# phase_correlate against cv::phaseCorrelate (OXI-120)

Machine: Apple M3, 8 threads. OpenCV 5.1.0 (Homebrew). Pictures: grey pseudo-random noise, seeds 1 and 2
(`hash = (x*0x9E3779B1 ^ y*0x85EBCA77 ^ seed) * 0xC2B2AE3D`, value `hash >> 24`); OpenCV gets CV_32F pictures and a
`createHanningWindow`. Single thread: CPU time; 8 threads: wall time. Milliseconds, OpenCV / oxipix.
The candidate is `zaft` 0.3.17 for the 1-D transforms, transposes merged into the column passes, the peak search
merged into the inverse row pass, OpenCV's 5x5 weighted-centroid estimator.

| set (load average) | 256 1t | 256 8t | 1080p 1t | 1080p 8t | A4 1t | A4 8t |
|---|---|---|---|---|---|---|
| A r1 (9.5) | 0.40 / 0.47 | 0.43 / 0.39 | 14.78 / 13.17 | 7.52 / 3.42 | 88.2 / 62.6 | 41.4 / 17.7 |
| A r2 (8.9) | 0.39 / 0.27 | 0.43 / 0.27 | 14.71 / 13.19 | 7.54 / 3.43 | 88.2 / 62.8 | 42.2 / 17.8 |
| A r3 (8.0) | 0.39 / 0.28 | 0.42 / 0.28 | 14.71 / 13.43 | 7.56 / 4.06 | 88.0 / 63.8 | 47.5 / 19.2 |
| B r1 (4.5) | 0.41 / 0.28 | 0.43 / 0.28 | 15.70 / 13.39 | 7.76 / 4.02 | 90.5 / 66.0 | 44.8 / 19.4 |
| B r2 (4.4) | 0.42 / 0.27 | 0.47 / 0.27 | 15.87 / 13.44 | 8.08 / 4.01 | 90.0 / 63.6 | 42.1 / 20.1 |
| B r3 (4.1) | 0.41 / 0.28 | 0.42 / 0.28 | 15.11 / 13.34 | 7.89 / 3.48 | 88.7 / 63.8 | 42.4 / 19.6 |

Set B (load under 5) is the verdict: worst ratios 0.68, 0.65, 0.88, 0.52, 0.73, 0.47 (every cell under 1.05 in every
round). One outlier in set A (256, 1 thread, round 1: 1.18); the other five rounds of that cell are 0.27-0.28 ms.
Tried and rejected: rayon with rustfft (1080p 1t 24-27 ms against 15); half-resolution correlation (up to 0.31 px off
OpenCV); oxifft (3 to 6 times slower than rustfft, banned).
Accuracy: with the same window the estimate equals OpenCV's within 1e-6 px; with oxipix's full Hann window against
OpenCV's window it differs by up to 0.023 px on the half-pixel fixtures. The full Hann window is kept because it recovers
the true 2 px drift of the `ecc_smooth_*` fixtures (OpenCV's window gives -0.72, which rounds to 1).
Known, deliberate differences: no half-pixel offset on odd padded sizes; a black picture returns no shift (OpenCV returns
the centre).
Rerun: `scripts/bench-queue.sh --max-load 10 -- <rounds script>` (see OXI-118; the queue script is not in the repo yet).
Not measured: x86_64; the 512x128 mosaic strip after this change.
