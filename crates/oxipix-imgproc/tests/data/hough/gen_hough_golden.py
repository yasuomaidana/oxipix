"""Prints the golden lines of tests/hough_golden/main.rs from OpenCV 5.1.0.

    python3 -m venv venv && venv/bin/pip install numpy opencv-python-headless==5.1.0.*
    venv/bin/python gen_hough_golden.py > hough_arm64.csv    # hough_x86_64.csv on such a processor

Each line is `picture,w,h,rho,theta,min_theta,max_theta,threshold,lines,fnv1a64`: the hash is over `rho`, `theta` and
the votes of every line as OpenCV returns them, 32-bit floats in its order. The builds of OpenCV differ on arm64 and
x86_64, because only the first fuses a multiplication with the following addition, so each has its file.
Linux and macOS on arm64 give the same.
"""
import math

import cv2
import numpy as np

DEGREE = math.pi / 180


def noise(w, h, seed):
    """The picture of `common::noise` in the tests."""
    z = (seed + np.arange(w * h, dtype=np.uint64) * 0x9E3779B9) & 0xFFFFFFFF
    z ^= z >> 16
    z = z * 0x7FEB352D & 0xFFFFFFFF
    z ^= z >> 15
    z = z * 0x846CA68B & 0xFFFFFFFF
    z ^= z >> 16
    return (z >> 24).astype(np.uint8).reshape(h, w)


def picture(kind, w, h):
    y, x = np.mgrid[:h, :w]
    if kind == "full":
        return np.full((h, w), 255, np.uint8)
    if kind == "grid":
        return (((x + y) % 13 == 0) | (y % 9 == 0) | (x % 31 == 0)).astype(np.uint8)
    # One pixel in `256 / most`, and lines that rise by one pixel in 23 and fall by three in 7.
    most = {"sparse": 6, "dense": 100}[kind]
    ruled = ((x + 23 * y) % 920 < 23) | ((3 * x + 7 * y) % 1400 < 7)
    return ((noise(w, h, 1) < most) | ruled).astype(np.uint8)


def fnv(data):
    value = 0xCBF29CE484222325
    for byte in data:
        value = (value ^ byte) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return value


def golden(kind, w, h, rho, theta, low, high, threshold):
    found = cv2.HoughLinesWithAccumulator(picture(kind, w, h), rho, theta, threshold, min_theta=low, max_theta=high)
    found = np.zeros((0, 3), np.float32) if found is None else found
    numbers = ",".join(map(repr, (rho, theta, low, high)))
    print(f"{kind},{w},{h},{numbers},{threshold},{len(found)},{fnv(found.tobytes()):016x}", flush=True)


SIZES = [("full", 1, 1, 0), ("full", 1, 90, 1), ("full", 90, 1, 1), ("full", 33, 17, 0), ("sparse", 64, 97, 1),
         ("dense", 131, 50, 3), ("grid", 301, 200, 9), ("sparse", 868, 600, 20), ("dense", 640, 480, 180)]
# rho, theta, min_theta, max_theta
STEPS = [
    (1.0, DEGREE, 0.0, math.pi),
    (1.0, DEGREE / 10, math.pi / 4, 3 * math.pi / 4),
    (0.5, DEGREE / 4, -0.3, 0.9),
    (1.7, 0.031, 0.0, math.pi),
    (3.0, 0.5, -10.0, 10.0),
    (400.0, 0.1, 0.0, 1.0),
    (1.0, 2.0, 1.5, 1.5),
]
for size in SIZES:
    for steps in STEPS:
        golden(*size[:3], *steps, size[3])
golden("sparse", 1240, 1754, 1.0, DEGREE, 0.0, math.pi, 60)
golden("sparse", 1240, 1754, 1.0, DEGREE / 10, -math.pi / 4, 3 * math.pi / 4, 80)
golden("dense", 1240, 1754, 1.0, DEGREE / 2, 0.0, math.pi, 620)
golden("sparse", 2480, 3508, 1.0, DEGREE, 0.0, math.pi, 120)
