"""Interleaved rounds of OpenCV and oxipix (several band counts for mt); the ratio of the lower quartiles per cell."""
import os, subprocess, sys

cv, st_bin, mt_bin = sys.argv[1:4]
rounds = int(os.environ.get("ROUNDS", "9"))
sizes = [(256, 256), (1920, 1080), (3840, 2160)]
CFG = [("def", {}), ("B1", {"OXI_B": "1"}), ("D1", {"OXI_D": "1"}), ("D2", {"OXI_D": "2"}), ("D4", {"OXI_D": "4"}), ("D8", {"OXI_D": "8"})]
cases = [("resize_half", 1), ("resize_half", 3), ("resize_half", 4), ("resize_down12", 1), ("resize_up2", 1), ("pyr_down", 1), ("pyr_down", 4)]

def one(binary, env, *args):
    e = dict(os.environ); e.update(env)
    return float(subprocess.check_output([binary, *map(str, args)], env=e))

def quartile(v):
    return sorted(v)[(len(v) + 2) // 4]

print("| op | ch | mode | size | OpenCV ms | ms by config | r by config | best |")
print("|---|---|---|---|---|---|---|---|")
for op, c in cases:
    for mode in ("st", "mt"):
        for w, h in sizes:
            cfgs = [("st", {})] if mode == "st" else CFG
            a = []; b = [[] for _ in cfgs]
            for _ in range(rounds):
                a.append(one(cv, {}, op, mode, w, h, c))
                for i, (n, e) in enumerate(cfgs):
                    b[i].append(one(st_bin if mode == "st" else mt_bin, e, op, mode, w, h, c))
            x = quartile(a); ys = [quartile(v) for v in b]
            rs = [y / x for y in ys]
            best = min(range(len(rs)), key=lambda i: rs[i])
            print(f"| {op} | {c} | {mode} | {w}x{h} | {x:.4g} | " + " ".join(f"{y:.4g}" for y in ys) + " | " + " ".join(f"{n}={r:.2f}" for (n, _), r in zip(cfgs, rs)) + f" | {cfgs[best][0]} |", flush=True)
