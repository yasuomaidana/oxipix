"""Prints the golden lines of tests/adaptive_threshold_golden.rs from the installed OpenCV.

    pip install opencv-python-headless==5.1.0.95
    python3 gen_adaptive_threshold.py > golden.csv

The macOS arm64 (Homebrew), Linux x86_64 and Linux arm64 (PyPI) builds of OpenCV 5.1.0 print the same lines.
Columns: width, height, seed, shift, base, radius, offset, FNV-1a of the source, FNV-1a of the output. A source byte is
`base + (noise >> shift)`, so that a large shift gives a flat picture whose pixels sit at the threshold.
"""
import cv2
import numpy as np

# (width, height, shift, base): contrast from full range down to four levels, at the dark and the bright end.
PICTURES = [(1, 1, 0, 0), (1, 40, 0, 0), (40, 1, 0, 0), (5, 4, 0, 0), (97, 61, 0, 0), (97, 61, 6, 0), (97, 61, 6, 252),
            (333, 64, 4, 120), (640, 480, 5, 100)]
WINDOWS = [(1, 0), (1, 1), (2, 7), (5, -3), (7, 2.5), (7, -2.5), (12, 1), (25, 10), (40, 0.25), (81, 1), (127, 0)]
EXTREMES = [(3, 255), (3, 256), (3, 1e9), (3, -254), (3, -255), (3, -1e9)]


def noise(count, seed):
    z = np.arange(count, dtype=np.uint32) * np.uint32(0x9E3779B9) + np.uint32(seed)
    z ^= z >> np.uint32(16)
    z *= np.uint32(0x7FEB352D)
    z ^= z >> np.uint32(15)
    z *= np.uint32(0x846CA68B)
    return ((z ^ (z >> np.uint32(16))) >> np.uint32(24)).astype(np.uint8)


def fnv(data):
    value = 0xCBF29CE484222325
    for byte in data.tobytes():
        value = (value ^ byte) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def main():
    cases = [(picture, window) for picture in PICTURES for window in WINDOWS]
    cases += [((97, 61, 0, 0), window) for window in EXTREMES]
    for seed, ((w, h, shift, base), (radius, offset)) in enumerate(cases, start=2000):
        src = base + (noise(w * h, seed) >> shift).reshape(h, w)
        out = cv2.adaptiveThreshold(src, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 2 * radius + 1, offset)
        print(w, h, seed, shift, base, radius, offset, fnv(src), fnv(out), sep=",")


if __name__ == "__main__":
    main()
