#!/usr/bin/env python3
"""F568 harvest of the SA system (and the lab server baseline): area per molecule of
each leaflet net of the protein cross-section, against the symmetric bilayers.

Usage: harvest_sa.py DATA_DIR MOLECHESTRA_ROOT [SUBDIR N_UP N_LOW]

Without the optional arguments: the F568 SA system (DATA_DIR/sa, 119 // 133) and
the lab server baseline (DATA_DIR/base, 120 // 133). With them (F568 option b, the
SA126 iteration): only DATA_DIR/SUBDIR, replicas 1-3, files
bilayer_area_repK_production.dat and ap_SUBDIR_repK.dat, with N_UP molecules in
the z > 0 leaflet (POPC:POPE:POPS) and N_LOW in the z < 0 one (POPC:CHL1),
COUNTED in the system that ran (F811), not taken from the request.
"""
import json
import math
import sys
from pathlib import Path

D = Path(sys.argv[1])
sys.path.insert(0, sys.argv[2])
from molechestra.analysis.bilayer import plateau, statistical_inefficiency  # noqa: E402

# symmetric references (ANALISIS F568, harvest of the symmetric bilayers, n = 3):
# mean, sd, sem of the production APM (A^2 per molecule)
REF = {"up": (57.43, 1.11, 0.64),    # POPC:POPE:POPS 2:1:1, Na+ (z > 0 leaflet)
       "low": (53.28, 0.48, 0.27)}   # POPC:CHL1 4:1, Na+ (z < 0 leaflet)
T975 = {2: 4.303}                    # Student t, 95 % two-sided, 2 dof (table)


def read(path, cols):
    out = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        v = line.split()
        out.append([float(v[c]) for c in cols])
    return list(zip(*out))


def msem(x):
    n = len(x)
    m = sum(x) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1))
    g, _ = statistical_inefficiency(list(x))
    return m, sd * math.sqrt(g / n), g


def blocks(x, nb):
    k = len(x) // nb
    return [sum(x[i * k:(i + 1) * k]) / k for i in range(nb)]


def one(box_dat, ap_dat, n_up, n_low):
    t, A = read(box_dat, [0, 1])
    _, ap_u, ap_l = read(ap_dat, [0, 1, 2])
    assert len(A) == len(ap_u), (box_dat, len(A), len(ap_u))
    up = [(a - p) / n_up for a, p in zip(A, ap_u)]
    low = [(a - p) / n_low for a, p in zip(A, ap_l)]
    t_ps = [x * 1000.0 for x in t]
    r = {}
    for name, s in (("A", A), ("ap_up", ap_u), ("ap_low", ap_l),
                    ("apm_up", up), ("apm_low", low)):
        m, se, g = msem(s)
        h = len(s) // 2
        r[name] = {"mean": round(m, 3), "sem": round(se, 3), "g": round(g, 1),
                   "half2_minus_half1": round(sum(s[-h:]) / h - sum(s[:h]) / h, 3),
                   "blocks10": [round(b, 2) for b in blocks(s, 10)]}
        if name in ("apm_up", "apm_low", "A"):
            p = plateau(t_ps, list(s))
            r[name]["verdict"] = p["verdict"]
            r[name]["z"] = p.get("z")
            r[name]["n_eff_half"] = p.get("n_effective_per_half")
    r["ratio_up"] = round(r["apm_up"]["mean"] / REF["up"][0], 4)
    r["ratio_low"] = round(r["apm_low"]["mean"] / REF["low"][0], 4)
    # SA balance with THIS trajectory's A_p (fixed leaflet n_up, Na+ references)
    r["n_low_sa_with_this_ap"] = round(
        (n_up * REF["up"][0] + r["ap_up"]["mean"] - r["ap_low"]["mean"]) / REF["low"][0], 2)
    return r


def across(vals):
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    sem = sd / math.sqrt(n)
    return {"n": n, "mean": round(m, 3), "sd": round(sd, 3), "sem": round(sem, 3),
            "ci95": [round(m - T975[n - 1] * sem, 3), round(m + T975[n - 1] * sem, 3)],
            "values": [round(v, 3) for v in vals]}


if len(sys.argv) == 6:
    sub, n_up, n_low = sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    res = {"sa": {}, "system": sub, "counts_up_low": [n_up, n_low]}
    for k in (1, 2, 3):
        res["sa"][f"rep{k}"] = one(D / sub / f"bilayer_area_rep{k}_production.dat",
                                   D / sub / f"ap_{sub}_rep{k}.dat", n_up, n_low)
elif len(sys.argv) == 3:
    res = {"sa": {}, "base": {}}
    for k in (1, 2, 3):
        res["sa"][f"rep{k}"] = one(D / "sa" / f"bilayer_area_rep{k}_production.dat",
                                   D / "sa" / f"ap_sa_rep{k}.dat", 119, 133)
    res["base"]["rep1"] = one(D / "base" / "bilayer_area_rep1_production.dat",
                              D / "base" / "ap_base_md.dat", 120, 133)
else:
    sys.exit(__doc__)
summ = {}
for key in ("A", "ap_up", "ap_low", "apm_up", "apm_low"):
    summ[key] = across([res["sa"][r][key]["mean"] for r in res["sa"]])
for key in ("ratio_up", "ratio_low", "n_low_sa_with_this_ap"):
    summ[key] = across([res["sa"][r][key] for r in res["sa"]])
summ["ratio_low_minus_up"] = across([res["sa"][r]["ratio_low"] - res["sa"][r]["ratio_up"]
                                     for r in res["sa"]])
# relative strain of each leaflet against its symmetric APM, with the uncertainty of
# the reference added in quadrature (reference sd: 3 replicas of ONE packing)
for side in ("up", "low"):
    m = summ[f"apm_{side}"]["mean"]
    se = summ[f"apm_{side}"]["sem"]
    ref, rsd, rsem = REF[side]
    eps = m / ref - 1
    summ[f"strain_{side}"] = {
        "mean_pct": round(100 * eps, 2),
        "u_pct_ref_sem": round(100 * (m / ref) * math.hypot(se / m, rsem / ref), 2),
        "u_pct_ref_sd": round(100 * (m / ref) * math.hypot(se / m, rsd / ref), 2)}
res["across_sa"] = summ
print(json.dumps(res, indent=1))
