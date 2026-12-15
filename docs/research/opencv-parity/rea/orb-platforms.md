# `cv::ORB` across platforms (OpenCV 5.1.0)

What differs between the OpenCV builds that oxipix ORB must equal, found by comparing the goldens of
`crates/oxipix-imgproc/tests/data/orb/` (made by `gen_orb_golden.cpp`, on a Mac with Homebrew OpenCV and on GitHub's
`ubuntu-24.04` and `ubuntu-24.04-arm` runners with OpenCV built from source by GCC 13.3).

| | macOS arm64 | Linux arm64 | Linux x86_64 with AVX2 | Linux x86_64 without |
|---|---|---|---|---|
| `retainBest` order | libc++ | libstdc++ | libstdc++ | libstdc++ |
| `orb.cpp` arithmetic (Harris, angle, pattern rotation) | fused | fused | not fused | not fused |
| Blur before description (dispatched filter) | fused | fused | fused | not fused |

- The blur hashes are the same on the three fused configurations.
- On x86_64, disabling AVX2 and FMA3 (`OPENCV_CPU_DISABLE`) changes both the blur and the ORB output, so oxipix
  chooses the rounding of the blur at run time. On arm64, disabling the dispatched features changes nothing.
- The `retainBest` goldens of the two Linux architectures are identical.
- Includes McIlroy adversary inputs, which drive libstdc++ `nth_element` into its heap-selection fallback.
- `compute` on the keypoints of `detectAndCompute` differs from it when `firstLevel > 0`: `compute` first removes
  keypoints within `edgeThreshold` of the input's border, in input coordinates.
- The second dispatch level of x86_64 (AVX-512) was available on the runner; no separate reference without it
  exists.
