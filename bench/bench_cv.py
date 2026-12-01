"""Same measurement as bench2.cpp, with the official opencv-python wheel (IPP on x86_64, its own threading)."""
import time
import cv2
import numpy as np


def noise(w, h, seed):
    x = np.arange(w, dtype=np.uint32)[None, :]
    y = np.arange(h, dtype=np.uint32)[:, None]
    hsh = ((x * np.uint32(0x9E3779B1)) ^ (y * np.uint32(0x85EBCA77)) ^ np.uint32(seed)) * np.uint32(0xC2B2AE3D)
    return (hsh >> np.uint32(24)).astype(np.uint8)


def lower_quartile(fn, clock):
    for _ in range(2):
        fn()
    s = []
    for _ in range(25):
        t = clock()
        fn()
        s.append((clock() - t) * 1000.0)
    s.sort()
    return s[len(s) // 4]


threads = cv2.getNumThreads()
for name, w, h in [("256", 256, 256), ("1080p", 1920, 1080), ("a4", 2480, 3508)]:
    ga, gb = noise(w, h, 1), noise(w, h, 2)
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)

    def run():
        cv2.phaseCorrelate(ga.astype(np.float32), gb.astype(np.float32), win)

    cv2.setNumThreads(1)
    one = lower_quartile(run, time.process_time)
    cv2.setNumThreads(threads)
    allt = lower_quartile(run, time.perf_counter)
    print(f"opencv-wheel {name} 1thread_cpu={one:.2f} all{threads}_wall={allt:.2f}")
