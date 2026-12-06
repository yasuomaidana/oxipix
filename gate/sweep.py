import os, subprocess, sys
cv, st_bin, mt_bin = sys.argv[1:4]
rounds = int(os.environ.get("ROUNDS", "9"))
S = [(1920, 1080), (3840, 2160)]
cells = [("resize_half", 4, w, h) for w, h in [(256,256),(1920,1080),(3840,2160)]] * 2
cfgs = {"cur": {}, "h64": {"OXI_H64": "1"}}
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

print("st")
for w, h in [(1920,1080),(3840,2160)]:
    a=[];b={n:[] for n in names}
    for _ in range(rounds):
        a.append(one(cv, {}, "resize_half", "st", w, h, 4))
        for n in names: b[n].append(one(st_bin, cfgs[n], "resize_half", "st", w, h, 4))
    x=q(a); print(f"| st {w}x{h} | {x:.4g} | " + " | ".join(f"{q(b[n])/x:.3f}" for n in names) + " |", flush=True)
