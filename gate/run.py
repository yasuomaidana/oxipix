"""Experiment: interleaved rounds of OpenCV and oxipix under several threshold configs (mt) and the st binary."""
import os, subprocess, sys

cv, st_bin, mt_bin = sys.argv[1:4]
rounds = int(os.environ.get("ROUNDS", "9"))
sizes = [(256, 256), (1920, 1080), (3840, 2160)]
cases = [("pyr_down", c) for c in (1, 3, 4)] + [(op, c) for op in ("resize_down12", "resize_half", "resize_up2") for c in (1, 3, 4)]
CONFIGS = [("def", {}), ("T18B4", {"OXI_T": "262144", "OXI_B": "4"}), ("T18B2", {"OXI_T": "262144", "OXI_B": "2"}), ("T17B4", {"OXI_T": "131072", "OXI_B": "4"}), ("T19B4", {"OXI_T": "524288", "OXI_B": "4"}), ("T22B4", {"OXI_T": "4194304", "OXI_B": "4"})]

def one(binary, env, *args):
    e = dict(os.environ); e.update(env)
    return float(subprocess.check_output([binary, *map(str, args)], env=e))

def quartile(v):
    return sorted(v)[(len(v) + 2) // 4]

names = [n for n, _ in CONFIGS]
print("| op | ch | mode | size | OpenCV ms | " + " | ".join(names) + " | r " + " | r ".join(names) + " | best |")
print("|" + "---|" * (5 + 2 * len(names) + 1))
for op, c in cases:
    for mode in ("st", "mt"):
        for w, h in sizes:
            cfgs = [("st", {})] if mode == "st" else CONFIGS
            a = []; b = [[] for _ in cfgs]
            for _ in range(rounds):
                a.append(one(cv, {}, op, mode, w, h, c))
                for i, (n, e) in enumerate(cfgs):
                    b[i].append(one(st_bin if mode == "st" else mt_bin, e, op, mode, w, h, c))
            x = quartile(a); ys = [quartile(v) for v in b]
            rs = [y / x for y in ys]
            best = min(range(len(rs)), key=lambda i: rs[i])
            print(f"| {op} | {c} | {mode} | {w}x{h} | {x:.4g} | " + " | ".join(f"{y:.4g}" for y in ys) + " | " + " | ".join(f"{r:.2f}" for r in rs) + f" | {rs[best]:.2f} ({cfgs[best][0]}) |", flush=True)
