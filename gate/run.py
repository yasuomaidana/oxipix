"""Interleaved rounds of OpenCV and oxipix; the ratio of the lower quartiles per cell (ADR-0006)."""
import os, subprocess, sys

cv, st_bin, mt_bin = sys.argv[1:4]
rounds = int(os.environ.get("ROUNDS", "9"))
sizes = [(256, 256), (1920, 1080), (3840, 2160)]
cases = [("orb_scene", 1)] if os.environ.get("ORB") else [(op, c) for op in ("pyr_down", "pyr_up") for c in (1, 3, 4)] + [(op, c) for op in ("resize_down12", "resize_half", "resize_up2") for c in (1, 3, 4)] + [("fast_scene", 1), ("fast_noise", 1)]

def one(binary, *args):
    return float(subprocess.check_output([binary, *map(str, args)]))

def quartile(v):
    return sorted(v)[(len(v) + 2) // 4]

print("| op | channels | mode | size | OpenCV ms | oxipix ms | r | |")
print("|---|---|---|---|---|---|---|---|")
failed = total = 0
for op, c in cases:
    for mode in ("st", "mt"):
        for w, h in sizes:
            a, b = [], []
            for _ in range(rounds):
                a.append(one(cv, op, mode, w, h, c))
                b.append(one(st_bin if mode == "st" else mt_bin, op, mode, w, h, c))
            x, y = quartile(a), quartile(b)
            r = y / x
            total += 1
            failed += r > 1.05
            print(f"| {op} | {c} | {mode} | {w}x{h} | {x:.4g} | {y:.4g} | {r:.3f} | {'FAIL' if r > 1.05 else 'ok'} |", flush=True)
print(f"\n**{failed} of {total} cells above 1.05**")
