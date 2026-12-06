import os, subprocess, sys
cv, st_bin, mt_bin = sys.argv[1:4]
rounds = int(os.environ.get("ROUNDS", "7"))
sizes = [(256, 256), (1920, 1080), (3840, 2160)]
cases = [("pyr_down", c) for c in (1, 3, 4)] + [(op, c) for op in ("resize_down12", "resize_half", "resize_up2") for c in (1, 3, 4)]
cfgs = {
 "A bm4 py32k rz256k": {"OXI_BM":"4","OXI_PYMIN":"32768","OXI_RZMIN":"262144"},
 "B bm1 py32k rz256k": {"OXI_BM":"1","OXI_PYMIN":"32768","OXI_RZMIN":"262144"},
 "C bm1 py16k rz32k": {"OXI_BM":"1","OXI_PYMIN":"16384","OXI_RZMIN":"32768"},
 "D bm4 py16k rz32k": {"OXI_BM":"4","OXI_PYMIN":"16384","OXI_RZMIN":"32768"},
 "E bm2 py16k rz64k": {"OXI_BM":"2","OXI_PYMIN":"16384","OXI_RZMIN":"65536"},
}
def one(binary, env, *args):
    e = dict(os.environ); e.update(env)
    return float(subprocess.check_output([binary, *map(str, args)], env=e))
def q(v): return sorted(v)[(len(v) + 2) // 4]
names = list(cfgs)
print("| cell | cv ms | " + " | ".join(n.split()[0] for n in names) + " |")
print("|---|---|" + "---|" * len(names))
for op, c in cases:
    for w, h in sizes:
        a = []; b = {n: [] for n in names}
        for _ in range(rounds):
            a.append(one(cv, {}, op, "mt", w, h, c))
            for n in names: b[n].append(one(mt_bin, cfgs[n], op, "mt", w, h, c))
        x = q(a)
        print(f"| {op} {c} {w}x{h} | {x:.4g} | " + " | ".join(f"{q(b[n])/x:.3f}" for n in names) + " |", flush=True)
