"""Summary of the orientation benchmark (F745).

Usage: python summarize.py ENTRIES_TSV RESULTS_DIR OUT_TSV

Per entry (OUT_TSV): OPM's slab, the angle to OPM's normal (folded) and the
shift of the midplane along the normal for PPM3 and for each pymemembed
seed, PPM3's hydrophobic thickness against OPM's, and the angles between
methods and between seeds.

Summary (stdout): n, median, IQR (Q1-Q3, linear interpolation) and the
fraction within the F650 bound (angle <= 5 deg: the alarm is strictly
"> 5", Lomize et al., NAR 2012, 40, D370) for the PRIMARY set (OPM's paired
atoms reach both boundary planes of its slab, the F650 criterion for "TM"),
per stratum and for all entries. The thickness is judged against the 1 A
of the same source ("1 A for the hydrophobic thickness"). PPM3 against
pymemembed: paired, exact two-sided sign test (no new threshold). No bound
is applied to the midplane shift (F650: there is no published one).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

BOUND_DEG = 5.0       # F650, Lomize et al. NAR 2012 (defaults.opm_tilt_alarm_deg)
BOUND_THICK = 1.0     # Lomize et al. NAR 2012: "1 A for the hydrophobic thickness"
MAIN_SEED = 42


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    pos = (len(xs) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def describe(xs, bound=None, absval=False):
    xs = [abs(x) if absval else x for x in xs if x is not None]
    if not xs:
        return "n=0"
    s = (f"n={len(xs)} median={quantile(xs, .5):.2f} "
         f"IQR={quantile(xs, .25):.2f}-{quantile(xs, .75):.2f} "
         f"max={max(xs):.2f}")
    if bound is not None:
        k = sum(x <= bound for x in xs)
        s += f" <= {bound:g}: {k}/{len(xs)} ({100 * k / len(xs):.0f} %)"
    return s


def sign_test(a, b):
    """Exact two-sided sign test on pairs (a_i < b_i counts for a)."""
    wins_a = sum(x < y for x, y in zip(a, b))
    wins_b = sum(x > y for x, y in zip(a, b))
    n = wins_a + wins_b
    if n == 0:
        return wins_a, wins_b, 1.0
    k = min(wins_a, wins_b)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return wins_a, wins_b, min(1.0, 2 * p)


def load(entries_tsv: Path, results: Path):
    rows = []
    header = None
    for line in entries_tsv.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        f = line.split("\t")
        if header is None:
            header = f
            continue
        meta = dict(zip(header, f))
        rj = results / meta["pdbid"] / "result.json"
        r = json.loads(rj.read_text(encoding="utf-8")) if rj.is_file() else {
            "error": "no result.json"}
        rows.append((meta, r))
    return rows


def flatten(meta, r) -> dict:
    d = {"stratum": meta["stratum"], "pdbid": meta["pdbid"],
         "residues": meta["residues"], "opm_tilt": meta["opm_tilt"],
         "opm_thickness": meta["opm_thickness"],
         "span_both_planes": r.get("opm_span_both_planes"),
         "error": r.get("error", "")}
    p = r.get("ppm3") or {}
    v = p.get("vs_opm") or {}
    d["ppm3_angle"] = v.get("tilt_deg")
    d["ppm3_flipped"] = v.get("flipped")
    d["ppm3_dz"] = v.get("dz")
    d["ppm3_thick"] = p.get("ppm3_thickness")
    half = r.get("opm_half_thickness")
    # the REMARK of OPM's FILE (2h), which is what ppm3_dthick uses; the
    # API's opm_thickness can differ (3 of 36 entries, F745 review)
    d["opm_file_thickness"] = None if half is None else round(2 * half, 2)
    d["ppm3_dthick"] = (None if p.get("ppm3_thickness") is None or half is None
                        else round(p["ppm3_thickness"] - 2 * half, 2))
    d["ppm3_seconds"] = p.get("seconds")
    d["ppm3_error"] = p.get("error", "")
    mem = {m.get("seed"): m for m in r.get("memembed") or []}
    for s, m in sorted(mem.items()):
        v = m.get("vs_opm") or {}
        d[f"mem{s}_angle"] = v.get("tilt_deg")
        d[f"mem{s}_dz"] = v.get("dz")
        d[f"mem{s}_energy"] = m.get("energy")
        d[f"mem{s}_error"] = m.get("error", "")
    d["mem_seconds"] = (round(sum(m.get("seconds") or 0 for m in mem.values()), 1)
                        if mem else None)
    # the lowest-energy seed: what a user rerunning would most often keep
    ok = [m for m in mem.values() if m.get("energy") is not None
          and m.get("vs_opm")]
    best = min(ok, key=lambda m: m["energy"]) if ok else None
    d["mem_best_seed"] = best["seed"] if best else None
    d["mem_best_angle"] = best["vs_opm"]["tilt_deg"] if best else None
    btw = r.get("between") or {}
    seeds = sorted(mem)
    pairs = [btw.get(f"memembed_s{a}__memembed_s{b}", {}).get("tilt_deg")
             for i, a in enumerate(seeds) for b in seeds[i + 1:]]
    pairs = [x for x in pairs if x is not None]
    d["mem_seed_spread_max"] = max(pairs) if pairs else None
    d["ppm3_vs_mem42"] = btw.get(f"memembed_s{MAIN_SEED}__ppm3", {}).get(
        "tilt_deg")
    return d


def main(argv=None) -> int:
    entries_tsv, results, out = (Path(p) for p in (argv or sys.argv[1:]))
    flat = [flatten(m, r) for m, r in load(entries_tsv, results)]
    cols = list(dict.fromkeys(k for d in flat for k in d))
    with open(out, "w", encoding="utf-8", newline="\n") as g:
        g.write("\t".join(cols) + "\n")
        for d in flat:
            g.write("\t".join("" if d.get(c) is None else str(d.get(c))
                              for c in cols) + "\n")

    seeds = sorted({int(c[3:-6]) for c in cols
                    if c.startswith("mem") and c.endswith("_angle")
                    and c[3:-6].isdigit()})
    groups = [("PRIMARY (OPM slab spanned)",
               [d for d in flat if d["span_both_planes"]]),
              ("ALL entries", flat)]
    for st in ("A1", "A2", "BT", "BB"):
        groups.append((f"stratum {st} (spanned)",
                       [d for d in flat if d["stratum"] == st
                        and d["span_both_planes"]]))
    print(f"entries: {len(flat)}; with a top-level error: "
          f"{sum(bool(d['error']) for d in flat)}; PPM3 errors: "
          f"{sum(bool(d['ppm3_error']) for d in flat)}; pymemembed errors: "
          f"{sum(bool(d.get(f'mem{s}_error')) for d in flat for s in seeds)}")
    for name, ds in groups:
        print(f"\n== {name}: {len(ds)} entries")
        print("  PPM3 vs OPM angle (deg):      ",
              describe([d["ppm3_angle"] for d in ds], BOUND_DEG))
        for s in seeds:
            print(f"  pymemembed s{s} vs OPM (deg): ",
                  describe([d.get(f"mem{s}_angle") for d in ds], BOUND_DEG))
        print("  pymemembed best-E vs OPM (deg):",
              describe([d["mem_best_angle"] for d in ds], BOUND_DEG))
        print("  PPM3 vs pymemembed s42 (deg): ",
              describe([d["ppm3_vs_mem42"] for d in ds], BOUND_DEG))
        print("  pymemembed seed spread, max pairwise (deg):",
              describe([d["mem_seed_spread_max"] for d in ds], BOUND_DEG))
        print("  |midplane shift| PPM3 (A):    ",
              describe([d["ppm3_dz"] for d in ds], absval=True))
        print(f"  |midplane shift| pymemembed s{MAIN_SEED} (A):",
              describe([d.get(f"mem{MAIN_SEED}_dz") for d in ds],
                       absval=True))
        print("  |PPM3 thickness - OPM| (A):   ",
              describe([d["ppm3_dthick"] for d in ds], BOUND_THICK,
                       absval=True))
        pr = [(d["ppm3_angle"], d.get(f"mem{MAIN_SEED}_angle")) for d in ds
              if d["ppm3_angle"] is not None
              and d.get(f"mem{MAIN_SEED}_angle") is not None]
        if pr:
            a, b, p = sign_test([x for x, _ in pr], [y for _, y in pr])
            print(f"  paired, closer to OPM: PPM3 {a}, pymemembed s42 {b} "
                  f"(ties {len(pr) - a - b}); exact sign test p = {p:.3g}")
        fl = [d["ppm3_flipped"] for d in ds if d["ppm3_flipped"] is not None]
        if fl:
            print(f"  PPM3 flipped vs OPM with n_ter 'in': {sum(fl)}/{len(fl)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
