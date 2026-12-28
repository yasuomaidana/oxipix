"""Interleaved rounds of every cell; prints the lower quartile in ms."""
import subprocess
import sys

SIZES = ["1240x1754", "2480x3508", "4000x3000"]
GRAY = ["cur", "m3", "m6", "m10", "m13", "m16"]
PLANES = ["old", "cur", "cur10", "split_cur", "splitm10", "mergem0", "mergem10", "merge_cur"]
CPP = {"gray": ["fresh", "reuse"], "planes": ["full", "split", "clone3", "merge"]}
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 7


def run(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if out.returncode:
        return float("nan")
    return float(out.stdout.strip())


def lower_quartile(v):
    v = sorted(v)
    return v[int((len(v) - 1) * 0.25 + 0.5)]


def main():
    for kind, variants in (("gray", GRAY), ("planes", PLANES)):
        for size in SIZES:
            cells = [("cpp", m, v) for m in ("one", "all") for v in CPP[kind]]
            cells += [("ox", m, v) for m in ("one", "all", "direct") for v in variants]
            got = {c: [] for c in cells}
            for n in range(ROUNDS):
                for c in cells if n % 2 == 0 else reversed(cells):
                    binary = "./diagcpp" if c[0] == "cpp" else "target/release/oxi214-diag"
                    got[c].append(run([binary, kind, size, c[1], c[2]]))
            print(f"\n## {kind} {size} (ms, lower quartile of {ROUNDS}; min in brackets)")
            print("| variant | one | all | direct |")
            print("|---|---:|---:|---:|")
            for side, names in (("cpp", CPP[kind]), ("ox", variants)):
                for v in names:
                    row = []
                    for m in ("one", "all", "direct"):
                        t = got.get((side, m, v))
                        row.append(f"{lower_quartile(t):.3f} [{min(t):.3f}]" if t else "")
                    print(f"| {side} {v} | " + " | ".join(row) + " |", flush=True)


main()
