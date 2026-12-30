"""P6: MM/GBSA vs experiment table and ranking statistics -> RESUMEN.txt.

Reads, per prepared complex:
  sys/<lig>/analysis/mmgbsa/rep*/FINAL_RESULTS_MMPBSA.dat   (one run per
  replica: the spread BETWEEN replicas is the only honest error, PROJECT
  §5.10) and sys/<lig>/redock.json (RMSD of the chosen pose).

Statistics following Hahn et al., LiveCoMS 4:1497 (2022),
doi:10.33011/livecoms.4.1.1497: Kendall tau-b and Spearman rho with a 95% CI by
bootstrap over the LIGANDS (10000 resamples, percentiles 2.5/97.5), which is
what propagates the small n. Pearson r is added only to compare with
Hou et al., JCIM 51:69 (2011), which reports r.

Usage: summary_p6.py [BASE]      (default: the current directory)
"""
import glob
import json
import math
import os
import random
import re
import statistics as st
import sys

B_RESAMPLES = 10000
SEED = 42


# --------------------------------------------------------------------------- #
# reading                                                                     #
# --------------------------------------------------------------------------- #
def delta_total(path):
    """DELTA TOTAL (kcal/mol) of a FINAL_RESULTS_MMPBSA.dat."""
    txt = open(path, encoding="utf-8", errors="replace").read()
    try:
        from molechestra import mmgbsa
        comp = mmgbsa.parse_final(txt)
        for k in comp:
            if k.upper().startswith("DELTA TOTAL"):
                return float(comp[k]["mean"])
    except Exception:                                        # noqa: BLE001
        pass
    m = re.search(r"^DELTA\s+TOTAL\s+(-?\d+\.?\d*)", txt, re.M)
    return float(m.group(1)) if m else None


def production_ns(rep_dir):
    """ns of production of one replica, from what it RAN: nstlim x dt of its
    md.in times the number of chunks (md.nc, or md.001.nc, md.002.nc... with
    --chunk-ns, where md.in carries the steps of ONE chunk). None if it cannot
    be read: the length is not written from memory (F294: the text said
    '2 ns' after the set was re-simulated at 10 ns)."""
    try:
        txt = open(os.path.join(rep_dir, "md.in"), encoding="utf-8",
                   errors="replace").read()
    except OSError:
        return None
    m = re.search(r"&cntrl(.*?)(?:&end|/\s*$)", txt, re.S | re.M | re.I)
    if not m:
        return None
    cntrl = m.group(1)
    nstlim = re.search(r"\bnstlim\s*=\s*(\d+)", cntrl, re.I)
    dt = re.search(r"\bdt\s*=\s*([0-9.]+)", cntrl, re.I)
    if not (nstlim and dt):
        return None
    chunks = len(glob.glob(os.path.join(rep_dir, "md.[0-9][0-9][0-9].nc")))
    if not chunks:
        chunks = 1 if os.path.exists(os.path.join(rep_dir, "md.nc")) else 0
    if not chunks:
        return None
    return int(nstlim.group(1)) * float(dt.group(1)) * chunks / 1000.0


def sampling_text(rows):
    """'5 independent replicas x 10 ns', from the systems themselves; if
    complexes or replicas differ, the range is given instead of one number."""
    nreps = sorted({f["n_rep"] for f in rows if f["n_rep"]})
    ns = sorted({round(x, 3) for f in rows for x in f["ns"] if x is not None})
    unknown = sum(1 for f in rows for x in f["ns"] if x is None)
    rep_txt = ("%d" % nreps[0] if len(nreps) == 1 else
               "%d-%d" % (nreps[0], nreps[-1]) if nreps else "?")
    ns_txt = ("%g ns" % ns[0] if len(ns) == 1 else
              "%g-%g ns" % (ns[0], ns[-1]) if ns else
              "? ns (md.in not readable)")
    txt = "%s independent replicas x %s" % (rep_txt, ns_txt)
    if unknown and ns:
        txt += " (%d replica(s) without a readable md.in)" % unknown
    return txt


def read_list(base):
    out = []
    with open(os.path.join(base, "set", "lista.tsv")) as f:
        head = f.readline().rstrip("\n").split("\t")
        for ln in f:
            out.append(dict(zip(head, ln.rstrip("\n").split("\t"))))
    return out


# --------------------------------------------------------------------------- #
# correlations                                                                #
# --------------------------------------------------------------------------- #
def kendall_tau_b(x, y):
    n = len(x)
    con = dis = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            p = dx * dy
            if dx == 0 and dy == 0:
                tx += 1
                ty += 1
            elif dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif p > 0:
                con += 1
            else:
                dis += 1
    n0 = n * (n - 1) / 2
    den = math.sqrt((n0 - tx) * (n0 - ty))
    return (con - dis) / den if den else float("nan")


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        mid = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = mid
        i = j + 1
    return r


def pearson(x, y):
    mx, my = st.fmean(x), st.fmean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def bootstrap_ci(x, y, fn, n=B_RESAMPLES, seed=SEED):
    rng = random.Random(seed)
    m = len(x)
    vals = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        xs = [x[i] for i in idx]
        ys = [y[i] for i in idx]
        if len(set(xs)) < 2 or len(set(ys)) < 2:
            continue
        v = fn(xs, ys)
        if v == v:                                    # drops nan
            vals.append(v)
    vals.sort()
    if len(vals) < 100:
        return (float("nan"), float("nan"), len(vals))
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(0.975 * (len(vals) - 1))]
    return (lo, hi, len(vals))


# --------------------------------------------------------------------------- #
def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "."
    ligs = read_list(base)
    rows = []
    for L in ligs:
        d = os.path.join(base, "sys", L["name"])
        reps = sorted(glob.glob(os.path.join(
            d, "analysis", "mmgbsa", "rep*", "FINAL_RESULTS_MMPBSA.dat")))
        vals = [v for v in (delta_total(p) for p in reps) if v is not None]
        # the length of each replica whose MM/GBSA is reported
        ns = [production_ns(os.path.join(d, os.path.basename(
            os.path.dirname(p)))) for p in reps]
        rj = os.path.join(d, "redock.json")
        rmsd = pose = None
        if os.path.exists(rj):
            j = json.load(open(rj))
            rmsd, pose = j.get("mejor_rmsd"), j.get("mejor_pose")
        rows.append({
            "name": L["name"], "dG_exp": float(L["dG_exp"]),
            "ic50": L["ic50"], "unidad": L["unidad"], "err_exp": L["err"],
            "n_rep": len(vals), "vals": vals, "ns": ns,
            "rmsd_pose": rmsd, "pose": pose,
            "mmgbsa": st.fmean(vals) if vals else None,
            "sd": st.stdev(vals) if len(vals) > 1 else None,
            "sem": (st.stdev(vals) / math.sqrt(len(vals))
                    if len(vals) > 1 else None),
            "amplitud": (max(vals) - min(vals)) if len(vals) > 1 else None,
        })

    usable = [f for f in rows if f["mmgbsa"] is not None]
    out = []
    out.append("P6 - molechestra MM/GBSA against known affinities (p38alpha)")
    out.append("=" * 72)
    out.append("")
    out.append("Set: 12 of the 29 p38 ligands of the OpenFF protein-ligand-")
    out.append("benchmark; IC50 from doi:10.1021/jm101423y (a single paper, a")
    out.append("single assay). Receptor: 3FLY via the benchmark. dG_exp =")
    out.append("RT ln(IC50) at 300 K (apparent; monotonic in IC50, it does not")
    out.append("change the ranking). MM/GBSA: igb=2 + mbondi2, saltcon 0.150 M,")
    out.append("one run per replica, %s" % sampling_text(rows))
    out.append("(Genheden & Ryde, doi:10.1517/17460441.2015.1032936).")
    out.append("")
    out.append("%-16s %9s %7s %8s %7s %7s %6s %5s %6s" % (
        "ligand", "IC50", "dG_exp", "MMGBSA", "SEM", "SD", "ampl", "nrep",
        "rmsd"))
    for f in sorted(rows, key=lambda x: x["dG_exp"]):
        out.append("%-16s %6s %-2s %7.2f %8s %7s %7s %6s %5d %6s" % (
            f["name"], f["ic50"], f["unidad"], f["dG_exp"],
            "%.2f" % f["mmgbsa"] if f["mmgbsa"] is not None else "-",
            "%.2f" % f["sem"] if f["sem"] else "-",
            "%.2f" % f["sd"] if f["sd"] else "-",
            "%.2f" % f["amplitud"] if f["amplitud"] else "-",
            f["n_rep"],
            "%.2f" % f["rmsd_pose"] if f["rmsd_pose"] is not None else "-"))
    out.append("")
    out.append("n usable = %d of %d" % (len(usable), len(rows)))

    if len(usable) >= 4:
        x = [f["dG_exp"] for f in usable]
        y = [f["mmgbsa"] for f in usable]
        for label, fn in (("Kendall tau-b", kendall_tau_b),
                           ("Spearman rho", spearman),
                           ("Pearson r", pearson)):
            v = fn(x, y)
            lo, hi, nb = bootstrap_ci(x, y, fn)
            out.append("%-14s = %6.3f   95%% CI bootstrap [%.3f ; %.3f] "
                       "(n=%d ligands, %d useful resamples)"
                       % (label, v, lo, hi, len(usable), nb))
        amp = [f["amplitud"] for f in usable if f["amplitud"]]
        if amp:
            out.append("")
            out.append("Range between replicas, median = %.2f kcal/mol "
                       "(range %.2f-%.2f); the experimental range of the set is "
                       "%.2f kcal/mol." % (
                           st.median(amp), min(amp), max(amp),
                           max(x) - min(x)))
        out.append("")
        out.append("Published reference (Hou et al., JCIM 51:69 (2011), "
                   "doi:10.1021/ci100275a): MM/GBSA r per system between")
        out.append("0.35 (cytochrome c peroxidase) and 0.93 (avidin); with "
                   "GB_OBC1 (= igb=2, the molechestra default) the best was")
        out.append("0.93 for avidin and 0.91 for alpha-thrombin. That work does NOT "
                   "include p38alpha, so the comparison is with the range")
        out.append("of the method, not with the same target.")
    else:
        out.append("Not enough complexes with MM/GBSA: no correlation "
                   "is computed.")

    out.append("")
    out.append("Method caveats (PROJECT §5.10): it is not a binding free "
               "energy, the absolute value is not quoted as an affinity, it is")
    out.append("only defensible to compare similar ligands in the same receptor "
               "with the same protocol, it is single-trajectory and if the")
    out.append("ligand dissociated the average means nothing.")

    text = "\n".join(out) + "\n"
    open(os.path.join(base, "RESUMEN.txt"), "w", newline="\n").write(text)
    json.dump(rows, open(os.path.join(base, "resultados.json"), "w"),
              indent=1)
    print(text)


if __name__ == "__main__":
    main()
