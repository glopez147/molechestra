"""P9 of fisica_integrador: analysis (CPU, numpy only). Writes <dir>/RESUMEN_P9.txt.

A. NVE with tightened tolerances: detrended standard deviation of Etot (sd_det) per dt and the
   log-log exponent (expected 2; Merz & Shirts 2018). Compared with the P1 one (nve/, SPFP and
   default tol).
B. NVT 300 K: <EPtot> (discarding 1 ns; error from 10 blocks) of HMR 2 fs, no HMR 1 fs and HMR 4 fs
   ischeme=1, against the P1 references (ens/: no HMR 2 fs and HMR 4 fs at T1) and the slope
   dEP/dT of no-HMR NVT T1/T2, to express each difference as an equivalent temperature.
No threshold of our own: the numbers and their error are reported.
"""
import argparse
import glob
import os
import re

import numpy as np

RX_T = re.compile(r"TIME\(PS\) =\s*([-\d.]+)\s+TEMP\(K\) =\s*([-\d.]+)")
RX_E = re.compile(r"Etot\s*=\s*([-\d.]+)\s+EKtot\s*=\s*([-\d.]+)\s+EPtot\s*=\s*([-\d.]+)")


def read_mdout(f):
    """Series (t, T, Etot, EPtot) of the mdout, without the averages block."""
    rows, head = [], None
    for line in open(f, errors="replace"):
        if "A V E R A G E S" in line:
            break
        m = RX_T.search(line)
        if m:
            head = (float(m.group(1)), float(m.group(2)))
            continue
        m = RX_E.search(line)
        if m and head:
            rows.append((head[0], head[1], float(m.group(1)), float(m.group(3))))
            head = None
    return np.array(rows).reshape(-1, 4)


def sd_det(t, e):
    a, b = np.polyfit(t, e, 1)
    return float(np.std(e - (a * t + b), ddof=1)), float(a * 1000.0)  # kcal/mol, kcal/mol/ns


def exponent(dts, sds):
    x, y = np.log(dts), np.log(sds)
    (m, c), cov = np.polyfit(x, y, 1, cov=True) if len(x) > 2 else (np.polyfit(x, y, 1), None)
    return m, (float(np.sqrt(cov[0, 0])) if cov is not None else float("nan"))


def block_mean(x, nb=10):
    b = [v.mean() for v in np.array_split(x, nb)]
    return float(np.mean(x)), float(np.std(b, ddof=1) / np.sqrt(nb))


def nvt(f, discard_ps=1000.0):
    d = read_mdout(f)
    m = d[:, 0] >= d[0, 0] + discard_ps
    ep, eep = block_mean(d[m, 3])
    return float(d[m, 1].mean()), ep, eep, int(m.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    w = ap.parse_args().dir
    out = ["SUMMARY P9 fisica_integrador (1CRN + ethanol, the lab server). See P9_physics_dt_hmr.sh.", ""]

    out.append("== A. NVE 100 ps: sd_det of Etot vs dt (and drift) ==")
    tol = os.path.join(w, "p9", "tol_impresa.txt")
    if os.path.exists(tol):
        lines = open(tol).read().split()
        out.append("SHAKE tol printed by pmemd: " + " ".join(lines))
    groups = {"P1 (SPFP, tol 1e-5)": "nve/nve_sin_hmr_*.out",
              "A0 (DPFP, tol 1e-5)": "p9/nve_A0_*.out",
              "A1 (DPFP, tol 1e-7)": "p9/nve_A1_*.out",
              "A2 (A1 + dsum_tol 1e-7)": "p9/nve_A2_*.out",
              "A3 (A1 + fswitch 7)": "p9/nve_A3_*.out",
              "A4 (A1 + nscm=0)": "p9/nve_A4_*.out",
              "H with HMR (DPFP, tol 1e-7)": "p9/nve_H_*.out",
              "P1 with HMR (SPFP, tol 1e-5)": "nve/nve_con_hmr_*.out"}
    for name, pattern in groups.items():
        rows = []
        for f in sorted(glob.glob(os.path.join(w, pattern))):
            m = re.search(r"_(0\.\d+)\.out$", f)
            if not m:
                continue  # the _DPFP control of P1 stays out of the fit
            d = read_mdout(f)
            if len(d) < 10:
                out.append(f"  {os.path.basename(f)}: no data")
                continue
            sd, drift = sd_det(d[:, 0], d[:, 2])
            rows.append((float(m.group(1)), sd, drift, float(d[:, 1].mean())))
        out.append(f"-- {name}")
        for dt, sd, der, T in sorted(rows):
            out.append(f"   dt {dt * 1000:4.1f} fs  sd_det {sd:7.4f} kcal/mol  drift {der:+8.2f} "
                       f"kcal/mol/ns  <T> {T:7.2f}")
        if len(rows) >= 2:
            fl = sorted(rows)
            e, ee = exponent([x[0] for x in fl], [x[1] for x in fl])
            out.append(f"   exponent of sd_det vs dt: {e:.2f} +- {ee:.2f} (n={len(fl)} dt; expected 2)")

    out += ["", "== B. NVT 300 K, Langevin gamma_ln 2, 10 ns (discards 1 ns; error from 10 blocks) =="]
    ref = {}
    for tag, f in [("no HMR 2 fs (P1)", "ens/ens_sin_hmr_NVT_T1.out"),
                   ("HMR 4 fs (P1)", "ens/ens_con_hmr_NVT_T1.out")]:
        p = os.path.join(w, f)
        if os.path.exists(p):
            ref[tag] = nvt(p)
    slope = None
    p1 = os.path.join(w, "ens/ens_sin_hmr_NVT_T1.out")
    p2 = os.path.join(w, "ens/ens_sin_hmr_NVT_T2.out")
    if os.path.exists(p1) and os.path.exists(p2):
        a, b = nvt(p1), nvt(p2)
        slope = (b[1] - a[1]) / (b[0] - a[0])
        out.append(f"slope dEP/dT (no HMR NVT T1/T2 from P1): {slope:.1f} kcal/mol/K")
    for f in sorted(glob.glob(os.path.join(w, "p9/nvt_*.out"))):
        d = read_mdout(f)
        if len(d) < 100:
            out.append(f"  {os.path.basename(f)}: no data (see the .out)")
            continue
        ref[os.path.basename(f)[:-4]] = nvt(f)
    base = ref.get("no HMR 2 fs (P1)")
    for tag, (T, ep, eep, n) in ref.items():
        line = f"   {tag:28s} <T> {T:8.3f}  <EP> {ep:11.2f} +- {eep:5.2f}  n={n}"
        if base and slope:
            dep = ep - base[1]
            line += f"  dEP vs no HMR 2 fs {dep:+8.1f} (~{dep / slope:+5.1f} K)"
        out.append(line)
    with open(os.path.join(w, "RESUMEN_P9.txt"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
