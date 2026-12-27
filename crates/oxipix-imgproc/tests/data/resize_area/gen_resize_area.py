"""Prints the golden lines of tests/resize_area_golden.rs, and compares two builds of OpenCV.

    pip install opencv-python-headless==5.1.0.95     # on x86_64
    python3 gen_resize_area.py golden > golden.csv
    python3 gen_resize_area.py dump one.npz          # on each of two machines
    python3 gen_resize_area.py compare one.npz two.npz

The golden lines come from Linux x86_64. arm64 builds fuse multiply and add, so some of their pixels differ by one.
Columns: channels, source width and height, target width and height, seed, FNV-1a of the source, FNV-1a of the output.
"""
import sys

import cv2
import numpy as np

SIZES = [
    # Whole ratios, the halving included.
    (64, 48, 32, 24), (64, 48, 16, 12), (63, 48, 21, 16), (60, 40, 20, 10), (100, 80, 20, 20), (320, 240, 40, 30),
    (128, 96, 64, 96), (255, 255, 1, 1), (5, 3, 1, 1),
    # 1 / (1 / 49) is not 49 in f64, so these take the path of the fractional ratios.
    (147, 98, 3, 2), (98, 49, 2, 1),
    # Fractional ratios.
    (100, 75, 64, 48), (97, 61, 40, 33), (97, 61, 96, 60), (201, 31, 22, 17), (301, 200, 100, 99), (97, 61, 97, 30),
    (500, 3, 7, 1), (320, 240, 107, 80), (640, 480, 481, 361), (1240, 877, 850, 601),
    # One axis grows, or both.
    (40, 30, 20, 60), (40, 30, 80, 20), (41, 31, 20, 60), (40, 30, 80, 60), (40, 30, 77, 41), (40, 30, 60, 45),
    (40, 30, 120, 90), (40, 30, 40, 60), (1, 1, 5, 3), (2, 1, 3, 1),
    # The same size.
    (33, 21, 33, 21),
]
# Resized with 1 and 4 channels only.
LONG = [
    # Spans that cover less than a thousandth of their first or last pixel, which OpenCV leaves out.
    (20011, 1, 10003, 1), (1, 20011, 1, 10003), (200003, 1, 100001, 1), (4007, 1201, 2003, 1200),
    # Spans long enough for the rounding errors of the f32 sums to show.
    (349945, 1, 2, 1), (1, 349945, 1, 2), (1199993, 1, 5, 1), (3001, 701, 2, 2),
]


def noise(count, seed):
    z = np.arange(count, dtype=np.uint32) * np.uint32(0x9E3779B9) + np.uint32(seed)
    for shift, factor in ((16, 0x7FEB352D), (15, 0x846CA68B)):
        z = (z ^ (z >> np.uint32(shift))) * np.uint32(factor)
    return ((z ^ (z >> np.uint32(16))) >> np.uint32(24)).astype(np.uint8)


def fnv(data):
    value = 0xCBF29CE484222325
    for byte in data.tobytes():
        value = (value ^ byte) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def cases():
    """Every case as its columns, source and output."""
    every = [(channels, *size) for channels in (1, 2, 3, 4) for size in SIZES]
    every += [(channels, *size) for channels in (1, 4) for size in LONG]
    for seed, (channels, sw, sh, dw, dh) in enumerate(every, start=3000):
        source = noise(sw * sh * channels, seed).reshape(sh, sw, channels)
        yield (channels, sw, sh, dw, dh, seed), source, cv2.resize(source, (dw, dh), interpolation=cv2.INTER_AREA)


def compare(first, second):
    """Prints how many bytes differ per case, and the largest difference."""
    one, two = np.load(first), np.load(second)
    for name in one.files:
        gap = np.abs(one[name].astype(int) - two[name].astype(int))
        if gap.any():
            print(f"{name}: {np.count_nonzero(gap)} of {gap.size} bytes differ, by at most {gap.max()}")


def main(mode, *paths):
    if mode == "golden":
        for columns, source, out in cases():
            print(*columns, fnv(source), fnv(out), sep=",")
    elif mode == "dump":
        np.savez(paths[0], **{"x".join(map(str, columns)): out for columns, _, out in cases()})
    else:
        compare(*paths)


if __name__ == "__main__":
    main(*sys.argv[1:])
