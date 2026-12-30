#!/usr/bin/env python3
"""P5 summary: hydration dG per charge set against experiment and against FreeSolv.

  python3 analysis.py BASE  -> BASE/RESUMEN.txt if every molecule of every requested set is
                               there, otherwise BASE/RESUMEN_PARCIAL.txt
  python3 analysis.py BASE --require resp,abcg2   (old spelling --exigir still accepted)
                            -> also exits with 2 if any of those sets is missing a molecule
                               (F135: a run in which every molecule fails cannot give rc=0)
Statistics (over the molecules with a result): RMSE, MUE, mean signed error (MSE), R^2
(squared Pearson) and 95 % CI by bootstrapping molecules (10000 resamples, seed 42,
percentiles). Paired RESP - ABCG2 comparison of RMSE and MUE with the same bootstrap.
Per-molecule table: BASE/tabla_dG.tsv.
"""
import argparse
import json
from pathlib import Path

import numpy as np

CHARGE_SETS = ("resp", "abcg2", "bcc")
NBOOT, SEED = 10000, 42


def stats(x, y):
    e = x - y
    r = np.corrcoef(x, y)[0, 1] if len(x) > 2 else np.nan
    return {"RMSE": float(np.sqrt(np.mean(e ** 2))), "MUE": float(np.mean(np.abs(e))),
            "MSE": float(np.mean(e)), "R2": float(r ** 2)}


def boot(x, y, rng):
    n = len(x)
    reps = {k: [] for k in ("RMSE", "MUE", "MSE", "R2")}
    for _ in range(NBOOT):
        i = rng.integers(0, n, n)
        for k, v in stats(x[i], y[i]).items():
            reps[k].append(v)
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
            for k, v in reps.items()}


def fmt(name, x, y, rng):
    s, ic = stats(x, y), boot(x, y, rng)
    return (f"  {name:<26} n={len(x):>2}  " + "  ".join(
        f"{k} {s[k]:.2f} [{ic[k][0]:.2f}; {ic[k][1]:.2f}]" for k in ("RMSE", "MUE", "MSE", "R2")))


def boot_mbar(x, sx, y, rng):
    """Bootstrap over molecules PLUS the MBAR sigma of each computed dG.

    In each resample the computed value of each molecule is perturbed with an independent
    Gaussian N(0, sigma_MBAR_i), so that the CI does not discard the statistical uncertainty
    of the calculation. NBOOT resamples with the seed stated in the summary header.
    """
    n = len(x)
    reps = {k: [] for k in ("RMSE", "MUE", "MSE", "R2")}
    for _ in range(NBOOT):
        i = rng.integers(0, n, n)
        for k, v in stats(x[i] + rng.normal(0.0, sx[i]), y[i]).items():
            reps[k].append(v)
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
            for k, v in reps.items()}


def fmt_mbar(name, x, sx, y, rng):
    s, ic = stats(x, y), boot_mbar(x, sx, y, rng)
    return (f"  {name:<26} n={len(x):>2}  " + "  ".join(
        f"{k} {s[k]:.2f} [{ic[k][0]:.2f}; {ic[k][1]:.2f}]" for k in ("RMSE", "MUE", "MSE", "R2")))


def paired(ids, res, mol, ja, jb, rng):
    """Paired difference ja - jb over the SAME molecules (the only valid comparison).

    Paired bootstrap: each resample takes the same indices for both sets (which cancels the
    between-molecule variance, the dominant one) and perturbs each set with its own MBAR
    sigma, independent of each other because they are different simulations.
    """
    e = np.array([mol[i]["expt"] for i in ids])
    a = np.array([res[ja][i]["dG_hid"] for i in ids])
    sa = np.array([res[ja][i]["err"] for i in ids])
    b = np.array([res[jb][i]["dG_hid"] for i in ids])
    sb = np.array([res[jb][i]["err"] for i in ids])
    d = []
    for _ in range(NBOOT):
        k = rng.integers(0, len(ids), len(ids))
        ak, bk, ek = a[k] + rng.normal(0.0, sa[k]), b[k] + rng.normal(0.0, sb[k]), e[k]
        d.append((stats(ak, ek)["RMSE"] - stats(bk, ek)["RMSE"],
                  stats(ak, ek)["MUE"] - stats(bk, ek)["MUE"],
                  float(np.mean(np.abs(ak - ek) - np.abs(bk - ek)))))
    d = np.array(d)
    obs = (stats(a, e)["RMSE"] - stats(b, e)["RMSE"], stats(a, e)["MUE"] - stats(b, e)["MUE"],
           float(np.mean(np.abs(a - e) - np.abs(b - e))))
    txt = "  ".join(
        f"d{k} {obs[c]:+.2f} [{np.percentile(d[:, c], 2.5):+.2f}; "
        f"{np.percentile(d[:, c], 97.5):+.2f}]"
        for c, k in enumerate(("RMSE", "MUE", "mean |err|")))
    return f"  {ja} - {jb:<6} n={len(ids):>2}  {txt}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="P5 summary (FreeSolv)")
    ap.add_argument("base", type=Path)
    ap.add_argument("--require", "--exigir", dest="require", default="",
                    help="comma-separated charge sets that must be complete (otherwise rc=2)")
    args = ap.parse_args(argv)
    require = [j for j in args.require.split(",") if j]
    unknown = [j for j in require if j not in CHARGE_SETS]
    if unknown:
        ap.error(f"unknown charge set in --require: {', '.join(unknown)} "
                 f"(valid: {', '.join(CHARGE_SETS)})")
    base = args.base
    rows = [ln.rstrip("\n").split("\t") for ln in open(base / "seleccion.tsv")][1:]
    mol = {f[0]: {"name": f[2], "expt": float(f[4]), "expt_u": float(f[5]),
                  "fs": float(f[6]), "fs_u": float(f[7]),
                  "groups": f[8] if len(f) > 8 else ""} for f in rows}
    res = {j: {} for j in CHARGE_SETS}
    for j in CHARGE_SETS:
        for i in mol:
            p = base / "fe" / j / i / "dG.json"
            if p.exists():
                res[j][i] = json.loads(p.read_text())
    present = [j for j in CHARGE_SETS if res[j]]
    complete = all(len(res[j]) == len(mol) for j in ("resp", "abcg2"))
    rng = np.random.default_rng(SEED)
    out = ["P5 FreeSolv: hydration dG (kcal/mol), GAFF2 + TIP3P, FreeSolv protocol "
           "(20 states, MBAR)", f"molecules in the selection: {len(mol)}; with a result: " +
           ", ".join(f"{j}={len(res[j])}" for j in CHARGE_SETS), ""]
    ids_fs = list(mol)
    out.append("Database reference (FreeSolv calc = GAFF/AM1-BCC/TIP3P vs experiment):")
    out.append(fmt("FreeSolv calc (subset)", np.array([mol[i]["fs"] for i in ids_fs]),
                   np.array([mol[i]["expt"] for i in ids_fs]), rng))
    for j in present:
        ids = sorted(res[j])
        x = np.array([res[j][i]["dG_hid"] for i in ids])
        out.append(f"\nCharge set {j} (calc - reference; 95 % bootstrap CI):")
        out.append(fmt("vs experiment", x, np.array([mol[i]["expt"] for i in ids]), rng))
        out.append(fmt("vs FreeSolv calc", x, np.array([mol[i]["fs"] for i in ids]), rng))
        out.append(fmt("FreeSolv calc, same mol.", np.array([mol[i]["fs"] for i in ids]),
                       np.array([mol[i]["expt"] for i in ids]), rng))
        errs = np.array([res[j][i]["err"] for i in ids])
        conv = np.array([abs(res[j][i]["dG_mitad1"] - res[j][i]["dG_mitad2"]) for i in ids])
        ov = np.array([res[j][i]["overlap_min"] for i in ids])
        out.append(f"  MBAR error median {np.median(errs):.3f} (max {errs.max():.3f}); "
                   f"|half1-half2| median {np.median(conv):.2f} (max {conv.max():.2f}); "
                   f"overlap_min < 0.03 in {int((ov < 0.03).sum())} molecules")
    if res["resp"] and res["abcg2"]:
        ids = sorted(set(res["resp"]) & set(res["abcg2"]))
        e = np.array([mol[i]["expt"] for i in ids])
        a = np.array([res["resp"][i]["dG_hid"] for i in ids])
        b = np.array([res["abcg2"][i]["dG_hid"] for i in ids])
        d = []
        for _ in range(NBOOT):
            k = rng.integers(0, len(ids), len(ids))
            d.append((stats(a[k], e[k])["RMSE"] - stats(b[k], e[k])["RMSE"],
                      stats(a[k], e[k])["MUE"] - stats(b[k], e[k])["MUE"]))
        d = np.array(d)
        out.append(f"\nPaired RESP - ABCG2 (n={len(ids)}): dRMSE "
                   f"{stats(a, e)['RMSE'] - stats(b, e)['RMSE']:+.2f} "
                   f"[{np.percentile(d[:, 0], 2.5):+.2f}; {np.percentile(d[:, 0], 97.5):+.2f}]  "
                   f"dMUE {stats(a, e)['MUE'] - stats(b, e)['MUE']:+.2f} "
                   f"[{np.percentile(d[:, 1], 2.5):+.2f}; {np.percentile(d[:, 1], 97.5):+.2f}]")

    # --- What follows uses its own generator (SEED + 1) so as not to advance the one above:
    #     adding these sections does not change any number in the earlier ones.
    rng2 = np.random.default_rng(SEED + 1)
    if present:
        out.append("\n--- Uncertainty with the MBAR sigma propagated ---")
        out.append(f"95 % CI by bootstrapping molecules ({NBOOT} resamples, seed {SEED + 1}) "
                   "perturbing each computed dG with N(0, sigma_MBAR_i):")
        for j in present:
            ids = sorted(res[j])
            x = np.array([res[j][i]["dG_hid"] for i in ids])
            sx = np.array([res[j][i]["err"] for i in ids])
            y = np.array([mol[i]["expt"] for i in ids])
            out.append(fmt_mbar(f"{j} vs experiment", x, sx, y, rng2))
            floor = float(np.sqrt(np.mean(sx ** 2)))
            # Check of the MBAR sigma against the spread observed between halves: if the two
            # halves are independent estimates with variance 2 sigma^2, median|h1-h2| = 1.349 sigma.
            m = np.array([abs(res[j][i]["dG_mitad1"] - res[j][i]["dG_mitad2"]) for i in ids])
            out.append(f"    statistical floor sqrt(<sigma_MBAR^2>) = {floor:.3f} kcal/mol; "
                       f"sigma implied by halves = {float(np.median(m)) / 1.349:.3f} "
                       f"(median|h1-h2|/1.349)")
        floor_e = float(np.sqrt(np.mean(np.array([mol[i]["expt_u"] for i in mol]) ** 2)))
        out.append(f"  experimental floor of the selection sqrt(<u_expt^2>) = {floor_e:.3f} kcal/mol")

    if len(present) > 1:
        out.append("\n--- Paired over the SAME molecules (paired bootstrap + MBAR sigma) ---")
        out.append("  negative sign = the first set is BETTER (less error than the second)")
        for ja, jb in (("resp", "bcc"), ("abcg2", "bcc"), ("resp", "abcg2")):
            if res[ja] and res[jb]:
                ids = sorted(set(res[ja]) & set(res[jb]))
                out.append(paired(ids, res, mol, ja, jb, rng2))

    if len(present) > 1:
        # Sensitivity: the molecule that weighs most on the RMSE (the max |error| across sets).
        common = sorted(set.intersection(*[set(res[j]) for j in present]))
        if common:
            # FULL leave-one-out: in how many of the n the RMSE ranking flips.
            # Picking "the one with the largest |error|" and showing that the ranking changes
            # would be circular; this picks nothing (requested by revisor-cientifico at harvest, F199).
            def _rmse(j, sub):
                e = np.array([res[j][i]["dG_hid"] - mol[i]["expt"] for i in sub])
                return float(np.sqrt(np.mean(e ** 2)))

            order0 = tuple(sorted(present, key=lambda j: _rmse(j, common)))
            flipped = [i for i in common
                       if tuple(sorted(present, key=lambda j: _rmse(j, [k for k in common
                                                                       if k != i]))) != order0]
            out.append(f"\n--- Leave-one-out over the {len(common)}: the RMSE ranking "
                       f"{' < '.join(order0)} flips when removing {len(flipped)} of "
                       f"{len(common)} ---")
            for i in flipped:
                o = tuple(sorted(present, key=lambda j: _rmse(j, [k for k in common if k != i])))
                out.append(f"  without {mol[i]['name'][:42]:<42} -> {' < '.join(o)}")
            worst = max(common, key=lambda i: max(
                abs(res[j][i]["dG_hid"] - mol[i]["expt"]) for j in present))
            ids = [i for i in common if i != worst]
            out.append(f"\n--- Sensitivity: without {mol[worst]['name'][:40]} "
                       f"(the one with the largest |error|), n={len(ids)} ---")
            for j in present:
                x = np.array([res[j][i]["dG_hid"] for i in ids])
                sx = np.array([res[j][i]["err"] for i in ids])
                y = np.array([mol[i]["expt"] for i in ids])
                out.append(fmt_mbar(f"{j} vs experiment", x, sx, y, rng2))
            out.append(fmt("FreeSolv calc, same mol.",
                           np.array([mol[i]["fs"] for i in ids]),
                           np.array([mol[i]["expt"] for i in ids]), rng2))
            for ja, jb in (("resp", "bcc"), ("abcg2", "bcc"), ("resp", "abcg2")):
                if res[ja] and res[jb]:
                    out.append(paired(ids, res, mol, ja, jb, rng2))

    for j in present:
        ids = sorted(res[j])
        err = {i: res[j][i]["dG_hid"] - mol[i]["expt"] for i in ids}
        worst10 = sorted(ids, key=lambda i: -abs(err[i]))[:10]
        # With the three diagnostics next to the error: without them "the charge model failed"
        # cannot be told apart from "it did not converge" (requested by revisor-cientifico, F199).
        out.append(f"\n--- 10 worst of {j} (calc - expt, kcal/mol) ---")
        out.append("   err  (FreeSolv)  sigma |h1-h2| overlap  name / groups")
        for i in worst10:
            d = res[j][i]
            e_fs = mol[i]["fs"] - mol[i]["expt"]
            out.append(f"  {err[i]:+6.2f} ({e_fs:+6.2f})   {d['err']:6.3f} {abs(d['dG_mitad1'] - d['dG_mitad2']):7.2f}"
                       f" {d['overlap_min']:7.4f}  {mol[i]['name'][:38]:<38}  {mol[i]['groups']}")

    # Column names of tabla_dG.tsv are a data format read by other scripts: kept as they were.
    with open(base / "tabla_dG.tsv", "w") as f:
        f.write("id\tnombre\texpt\tfreesolv_calc\t" + "\t".join(
            f"{j}\t{j}_err" for j in CHARGE_SETS) + "\n")
        for i, m in mol.items():
            f.write(f"{i}\t{m['name']}\t{m['expt']}\t{m['fs']}\t" + "\t".join(
                f"{res[j][i]['dG_hid']:.3f}\t{res[j][i]['err']:.3f}" if i in res[j] else "\t"
                for j in CHARGE_SETS) + "\n")
    summary = "RESUMEN.txt" if complete else "RESUMEN_PARCIAL.txt"
    (base / summary).write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"-> {base / summary}")
    missing = {j: len(mol) - len(res[j]) for j in require if len(res[j]) < len(mol)}
    if missing:
        print("FAILURE: missing results in " + ", ".join(
            f"{j} ({n} of {len(mol)})" for j, n in missing.items()))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
