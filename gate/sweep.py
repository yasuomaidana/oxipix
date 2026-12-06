import os, subprocess, sys
cv, st_bin, mt_bin = sys.argv[1:4]
rounds = int(os.environ.get("ROUNDS", "9"))
S = [(1920, 1080), (3840, 2160)]
cells = [("resize_half", c, w, h) for c in (1, 3, 4) for w, h in S] + [("pyr_down", c, w, h) for c in (1, 4) for w, h in S] + [("resize_up2", 1, w, h) for w, h in S] + [("resize_down12", 1, 256, 256), ("resize_up2", 1, 256, 256), ("resize_half", 4, 3840, 2160)]
cfgs = {"cur": {}, "lb1": {"OXI_LB": "1"}, "lb2": {"OXI_LB": "2"}, "lb3": {"OXI_LB": "3"}}
def one(binary, env, *args):
    e = dict(os.environ); e.update(env)
    return float(subprocess.check_output([binary, *map(str, args)], env=e))
def q(v): return sorted(v)[(len(v) + 2) // 4]
names = list(cfgs)
print("| cell | cv ms | " + " | ".join(names) + " |")
print("|---|---|" + "---|" * len(names))
for op, c, w, h in cells:
    a = []; b = {n: [] for n in names}
    for _ in range(rounds):
        a.append(one(cv, {}, op, "mt", w, h, c))
        for n in names: b[n].append(one(mt_bin, cfgs[n], op, "mt", w, h, c))
    x = q(a)
    print(f"| {op} {c} {w}x{h} | {x:.4g} | " + " | ".join(f"{q(b[n])/x:.3f}" for n in names) + " |", flush=True)
