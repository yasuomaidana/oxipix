"""Markdown pivot of results.csv: r = oxipix / OpenCV per op, size and mode. Usage: summary.py results.csv header.txt"""
import csv, sys

rows = list(csv.DictReader(open(sys.argv[1])))
print("## " + open(sys.argv[2]).read().strip().splitlines()[0])
print("```\n" + open(sys.argv[2]).read().strip() + "\n```")
cols = sorted({(r["size"], r["mode"]) for r in rows}, key=lambda c: (int(c[0].split("x")[0]), c[1] != "1T"))
ops = list(dict.fromkeys(r["op"] for r in rows))
cell = {(r["op"], r["size"], r["mode"]): float(r["r"]) for r in rows}
print("\nr = oxipix / OpenCV (min of rounds); **bold** is above 1.05.\n")
print("| op | " + " | ".join(f"{s} {m}" for s, m in cols) + " |")
print("|---|" + "---:|" * len(cols))
for op in ops:
    vals = []
    for s, m in cols:
        v = cell.get((op, s, m))
        vals.append("" if v is None else (f"**{v:.2f}**" if v > 1.05 else f"{v:.2f}"))
    print(f"| {op} | " + " | ".join(vals) + " |")
bad = [(o, s, m, v) for (o, s, m), v in cell.items() if v > 1.05]
print(f"\n{len(bad)} of {len(cell)} cells above 1.05.")
