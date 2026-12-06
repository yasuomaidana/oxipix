import os, subprocess, sys
cv, st_bin, mt_bin = sys.argv[1:4]
rounds = int(os.environ.get("ROUNDS", "7"))
sizes = [(256, 256), (1920, 1080), (3840, 2160)]
cases = [("pyr_down", c) for c in (1, 4)] + [("resize_down12", c) for c in (1, 3, 4)] + [("resize_half", c) for c in (1, 3, 4)] + [("resize_up2", 1)]
cfgs = {
 "a T h4off": {"OXI_PYMIN":"16384","OXI_RZMIN":"32768"},
 "b T h4on": {"OXI_PYMIN":"16384","OXI_RZMIN":"32768","OXI_H4":"1"},
 "c N2": {"OXI_PYMIN":"16384","OXI_RZMIN":"32768","OXI_H4":"1","OXI_BN":"2"},
 "d N3": {"OXI_PYMIN":"16384","OXI_RZMIN":"32768","OXI_H4":"1","OXI_BN":"3"},
 "e N6": {"OXI_PYMIN":"16384","OXI_RZMIN":"32768","OXI_H4":"1","OXI_BN":"6"},
}
def one(binary, env, *args):
    e = dict(os.environ); e.update(env)
    return float(subprocess.check_output([binary, *map(str, args)], env=e))
def q(v): return sorted(v)[(len(v) + 2) // 4]
names = list(cfgs)
print("| cell | cv ms | " + " | ".join(n.split()[0] for n in names) + " |")
print("|---|---|" + "---|" * len(names))
for op, c in cases:
    for w, h in (sizes if op != 'resize_down12' else sizes[:1]):
        a = []; b = {n: [] for n in names}
        for _ in range(rounds):
            a.append(one(cv, {}, op, "mt", w, h, c))
            for n in names: b[n].append(one(mt_bin, cfgs[n], op, "mt", w, h, c))
        x = q(a)
        print(f"| {op} {c} {w}x{h} | {x:.4g} | " + " | ".join(f"{q(b[n])/x:.3f}" for n in names) + " |", flush=True)

print("\nst half (cpu time ratio)")
for c in (3, 4):
    for w, h in sizes:
        a = []; b = {n: [] for n in names[:2]}
        for _ in range(rounds):
            a.append(one(cv, {}, "resize_half", "st", w, h, c))
            for n in names[:2]: b[n].append(one(st_bin, cfgs[n], "resize_half", "st", w, h, c))
        x = q(a)
        print(f"| half {c} {w}x{h} | {x:.4g} | " + " | ".join(f"{q(b[n])/x:.3f}" for n in names[:2]) + " |", flush=True)
