"""Gate driver: interleaved rounds per cell group, lower quartile, load per cell, re-run of cells above the bar."""
import argparse, datetime, fcntl, json, os, platform, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BAR = 1.05
START_LOAD = float(os.environ.get("GATE_MAX_LOAD", "8"))

S, T, V, TUT, HD, UHD, SQ = "256x256", "451x300", "640x480", "868x600", "1920x1080", "3840x2160", "384x303"
STD = [S, T, V, HD, UHD]
SMALL = [T, HD]


def probes():
    """(pr, kernel, sizes)."""
    p = []
    add = lambda pr, sizes, *ks: p.extend((pr, k, sizes) for k in ks)
    add("80", STD, "add_weighted_general", "add_weighted_37", "add_weighted_half")
    add("80", STD + ["600x400"], "convert_scale")
    add("68", STD + ["560x420"], "contours_external", "contours_tree", "approx_poly")
    add("68", [T, HD], "contours_dense", "approx_poly_dense")
    add("77", STD + [TUT], "gaussian14_gray", "gaussian10_rgb", "gaussian11r2_rgb", "canny", "hough_lines", "canny_hough")
    add("77", [T, HD, UHD], "warp_affine", "warp_perspective", "remap", "warp_blur")
    add("79/82", STD + [TUT], "equalize_hist")
    add("78", [SQ, T, V, HD, UHD], "hough_circles")
    add("84", STD, "match_t40", "match_t128")
    add("82", [SQ, T, V, HD, UHD], "otsu")
    add("67", STD + ["320x240"], "in_range_hsv")
    add("81", STD, "filter2d_box_rgb", "filter2d_box_gray", "filter2d_sharpen_rgb")
    add("69", STD + [TUT], "ssim")
    add("65", [S, SQ, T, V, HD, UHD], "distance_coins", "distance_blobs")
    add("66", STD, "bilateral_rgb", "bilateral_gray")
    morph = [("erode", r) for r in (1, 5, 7, 10, 15, 25)] + [(o, r) for o in ("dilate", "open", "tophat") for r in (5, 15)]
    morph += [(o, 2) for o in ("erode", "close", "blackhat", "gradient")]
    add("83", [SQ, T, V, HD, UHD], *[f"morph_{o}_{r}" for o, r in morph])
    add("85", [T, V, HD, UHD], "pyrdown_c1", "pyrdown_c3")
    scales = [("kleidi", "1_2"), ("kleidi", "2_1"), ("kleidi", "3_4"), ("kleidi", "3_2"),
              ("exact", "1_2"), ("exact", "5_6"), ("exact", "2_1")]
    add("89", [T, V, HD, UHD], *[f"resize_{m}_{s}_c{c}" for m, s in scales for c in (1, 3)])
    add("shared", SMALL, "median5_rgb", "sobel_x", "pyrup_c3", "clahe", "unsharp", "laplaciansharpen", "fast", "undistort")
    return p


def ab_probes():
    """Median and remap on several oxipix trees."""
    sizes = [T, V, HD, UHD]
    return [("62/71/88", k, sizes) for k in ("median3_rgb", "median5_rgb", "remap")]


def sizes_all():
    return sorted({s for _, _, sizes in probes() + ab_probes() for s in sizes})


def rounds_for(kernel, size, base):
    """More rounds for the cells the gate notes single out."""
    extra = kernel == "ssim" or (kernel == "resize_kleidi_1_2_c1" and size == T)
    return max(base, 21) if extra and base >= 9 else base


def modes_for(kernel, size):
    """`direct` (outside any pool) everywhere at two sizes, and at every size for blur, Canny, Hough and warps."""
    pool_sensitive = kernel.startswith(("gaussian", "canny", "hough_lines", "warp", "remap", "median"))
    spaced = ["spaced", "spacedall"] if kernel.startswith(("median", "remap")) else []
    return ["one", "all"] + (["direct"] if pool_sensitive or size in SMALL else []) + spaced


def run(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if out.returncode:
        raise RuntimeError(f"{' '.join(map(str, cmd))}: {out.stderr.strip()[-400:]}")
    return json.loads(out.stdout)


def lower_quartile(v):
    v = sorted(v)
    return v[int((len(v) - 1) * 0.25 + 0.5)]


def parity(a, b):
    """The harness rule: counts (h == 1) within 25 %, otherwise size equal and mean within 2 or 5 %."""
    if a["h"] == 1 and b["h"] == 1:
        ok = abs(a["w"] - b["w"]) <= 0.25 * max(a["w"], b["w"], 1)
    else:
        tol = 1e-3 if a["w"] == 0 else max(2.0, 0.05 * abs(a["mean"]))
        ok = a["w"] == b["w"] and a["h"] == b["h"] and abs(a["mean"] - b["mean"]) <= tol
    return "ok" if ok else "MISMATCH"


def ocv_mode(mode):
    """The OpenCV run an oxipix mode is compared with."""
    return "one" if mode == "one" else "spaced" if mode.startswith("spaced") else "all"


def measure(kernel, size, wanted, rounds):
    """Interleaved rounds of one kernel and size. `wanted` is a set of (build, mode). Returns one row per element."""
    ocv_modes = sorted({ocv_mode(m) for _, m in wanted})
    ox = {key: [] for key in wanted}
    ocv = {m: [] for m in ocv_modes}
    digests, loads, errors = {}, [], {}
    for n in range(rounds):
        loads.append(os.getloadavg()[0])
        try:
            for m in ocv_modes:
                r = run([ROOT / "bin/gate_cpp", DATA, kernel, size, m])
                ocv[m].append(r["ms"])
                digests[m] = r
        except Exception as e:
            return [dict(kernel=kernel, size=size, build=b, mode=m, error=str(e)) for b, m in sorted(wanted)]
        # Alternate the order of the two builds from round to round.
        for key in sorted(wanted, reverse=n % 2 == 1):
            if key in errors:
                continue
            try:
                r = run([ROOT / f"bin/ox_{key[0]}", "cell", DATA, kernel, size, key[1]])
                ox[key].append(r["ms"])
                digests[key] = r
            except Exception as e:
                errors[key] = str(e)
        loads.append(os.getloadavg()[0])
    rows = []
    for key in sorted(wanted):
        build, mode = key
        if key in errors:
            rows.append(dict(kernel=kernel, size=size, build=build, mode=mode, error=errors[key]))
            continue
        om = ocv_mode(mode)
        a, b = lower_quartile(ox[key]), lower_quartile(ocv[om])
        rows.append(dict(kernel=kernel, size=size, build=build, mode=mode, ox_ms=a, ocv_ms=b, r=a / b if b else None,
                         load_min=min(loads), load_max=max(loads), rounds=rounds, parity=parity(digests[om], digests[key])))
    return rows


HEAD = ("| PR | kernel | size | build | mode | OpenCV ms | oxipix ms | r | load min-max | rounds | parity | re-run r |\n"
        "|---|---|---|---|---|---:|---:|---:|---|---:|---|---:|\n")


def line(x):
    base = f"| {x['pr']} | {x['kernel']} | {x['size']} | {x['build']} | {x['mode']} |"
    if "error" in x:
        return f"{base} ERROR: {x['error'][:200].replace(chr(10), ' ').replace('|', '/')} |||||||\n"
    again = f"{x['r2']:.3f} (load {x['load2']:.1f})" if x.get("r2") is not None else ""
    return (f"{base} {x['ocv_ms']:.4f} | {x['ox_ms']:.4f} | {x['r']:.3f} | {x['load_min']:.1f}-{x['load_max']:.1f} |"
            f" {x['rounds']} | {x['parity']} | {again} |\n")


def report(out, rows, meta, done):
    (out / "results.md").write_text(f"{meta}\nStatus: {done}\n\n{HEAD}" + "".join(map(line, rows)))
    above = sorted((x for x in rows if x.get("r") is not None and x["r"] > BAR), key=lambda x: -x["r"])
    rep = [x for x in above if x.get("r2") is not None and x["r2"] > BAR]
    bad = [x for x in rows if "error" in x or x.get("parity") == "MISMATCH"]
    (out / "above_1.05.md").write_text(
        f"{meta}\nStatus: {done}\n\n## Above {BAR} in both runs ({len(rep)})\n\n{HEAD}" + "".join(map(line, rep))
        + f"\n## Above {BAR} once, not repeated or not yet re-run ({len(above) - len(rep)})\n\n{HEAD}"
        + "".join(line(x) for x in above if x not in rep)
        + f"\n## Errors and parity mismatches ({len(bad)}; a mismatch compares different work)\n\n{HEAD}" + "".join(map(line, bad)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--only", help="regex on 'kernel size'")
    ap.add_argument("--modes", help="comma list of one,all,direct")
    ap.add_argument("--out", default=str(ROOT / "results" / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--sizes", action="store_true")
    ap.add_argument("--builds", default="pool,nopool", help="comma list; each is a binary bin/ox_<name>")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th kernel and size pair, from the i-th")
    ap.add_argument("--ab", action="store_true", help="the before/after probes instead of the gate")
    a = ap.parse_args()
    if a.sizes:
        print(" ".join(sizes_all()))
        return
    import re
    table = ab_probes() if a.ab else probes()
    groups = [(pr, k, s) for pr, k, sizes in table for s in sizes if not a.only or re.search(a.only, f"{k} {s}")]
    part, parts = map(int, a.shard.split("/"))
    groups = groups[part::parts]
    builds = a.builds.split(",")
    wanted = {(k, s): {(b, m) for b in builds for m in modes_for(k, s) if not a.modes or m in a.modes.split(",")}
              for _, k, s in groups}
    cells = sum(map(len, wanted.values()))
    if a.list:
        for pr, k, s in groups:
            print(pr, k, s, " ".join(modes_for(k, s)))
        print(f"{len(groups)} kernel/size pairs, {cells} cells")
        return
    lock = open(ROOT / "gate.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another gate run holds the lock")
    load = os.getloadavg()[0]
    if load >= START_LOAD:
        sys.exit(f"not starting: 1-minute load {load:.1f} >= {START_LOAD:.0f}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cv = subprocess.run(["pkg-config", "--modversion", "opencv5"], capture_output=True, text=True).stdout.strip()
    meta = (f"oxipix {head}; OpenCV {cv}; {platform.system()} {platform.machine()}; shard {a.shard}; {os.cpu_count()} CPUs; started {datetime.datetime.now():%F %T}, load {load:.1f}; "
            f"r = oxipix / OpenCV, lower quartile of interleaved rounds; bar {BAR}; load >= 10 is indicative only.")
    rows, t0 = [], time.time()
    with open(out / "raw.jsonl", "w") as raw:
        for n, (pr, k, s) in enumerate(groups, 1):
            if not wanted[(k, s)]:
                continue
            new = measure(k, s, wanted[(k, s)], rounds_for(k, s, a.rounds))
            for x in new:
                x["pr"] = pr
                raw.write(json.dumps(x) + "\n")
            raw.flush()
            rows += new
            print(f"[{n}/{len(groups)}] {k} {s}: worst r {max((x.get('r') or 0 for x in new)):.3f}, "
                  f"load {os.getloadavg()[0]:.1f}, {time.time() - t0:.0f}s", flush=True)
            report(out, rows, meta, f"first pass {n}/{len(groups)}")
        again = {}
        for x in rows:
            if x.get("r") is not None and x["r"] > BAR:
                again.setdefault((x["kernel"], x["size"]), {})[(x["build"], x["mode"])] = x
        for n, ((k, s), found) in enumerate(again.items(), 1):
            for y in measure(k, s, set(found), rounds_for(k, s, a.rounds)):
                x = found[(y["build"], y["mode"])]
                x["r2"], x["load2"] = y.get("r"), y.get("load_max")
                raw.write(json.dumps(dict(y, rerun=True, pr=x["pr"])) + "\n")
            raw.flush()
            print(f"[re-run {n}/{len(again)}] {k} {s}", flush=True)
            report(out, rows, meta, f"re-running {n}/{len(again)}")
    report(out, rows, meta, f"complete in {time.time() - t0:.0f}s")
    print(f"done: {out}/results.md and {out}/above_1.05.md")


if __name__ == "__main__":
    main()
