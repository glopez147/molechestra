"""P9 of fisica_integrador: uncertainty of what p9_analysis.py gives (CPU, numpy only).

Reads the same mdouts as p9_analysis.py (and reuses its parser) and adds:

A. NVE: sd_det of Etot in 4 blocks of 25 ps (each block without its own linear trend),
   mean +- standard error (n = 4 blocks) per dt, and the log-log exponent of those means. If the
   floor at small dt is a slow drift and not step noise, the per-block sd drops with respect to
   the sd of the whole 100 ps.
B. NVT: <EPtot> in two halves of the analysed stretch (1-5.5 ns and 5.5-10 ns; stationarity), the
   error with 10 and 20 blocks (if it grows, the blocks are correlated), and the differences
   against no HMR at 1 fs with the error combined in quadrature.
No threshold of our own. Usage: python3 -I p9_blocks.py --dir <fisica_integrador>
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p9_analysis import read_mdout  # noqa: E402


def sd_det(t, e):
    a, b = np.polyfit(t, e, 1)
    return float(np.std(e - (a * t + b), ddof=1))


def block_err(x, nb):
    b = [v.mean() for v in np.array_split(x, nb)]
    return float(np.std(b, ddof=1) / np.sqrt(nb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    w = ap.parse_args().dir
    out = ["== A. NVE: sd_det in 4 blocks of 25 ps (mean +- SE, n = 4) =="]
    groups = {"P1 SPFP tol 1e-5": "nve/nve_sin_hmr_*.out", "A0": "p9/nve_A0_*.out",
              "A1": "p9/nve_A1_*.out", "A2": "p9/nve_A2_*.out", "A3": "p9/nve_A3_*.out",
              "A4": "p9/nve_A4_*.out", "H (HMR)": "p9/nve_H_*.out",
              "P1 HMR SPFP": "nve/nve_con_hmr_*.out"}
    for name, pattern in groups.items():
        rows = []
        for f in sorted(glob.glob(os.path.join(w, pattern))):
            m = re.search(r"_(0\.\d+)\.out$", f)
            if not m:
                continue
            d = read_mdout(f)
            tot = sd_det(d[:, 0], d[:, 2])
            sds = [sd_det(b[:, 0], b[:, 2]) for b in np.array_split(d, 4)]
            rows.append((float(m.group(1)), tot, float(np.mean(sds)),
                         float(np.std(sds, ddof=1) / 2.0), len(d)))
        rows.sort()
        out.append(f"-- {name}")
        for dt, tot, mb, eb, n in rows:
            out.append(f"   dt {dt * 1000:4.1f} fs  sd_100ps {tot:.4f}  sd_25ps {mb:.4f} +- {eb:.4f}"
                       f"  (n points {n})")
        if len(rows) >= 2:
            x = np.log([f[0] for f in rows])
            y = np.log([f[2] for f in rows])
            out.append(f"   exponent of sd_25ps vs dt: {np.polyfit(x, y, 1)[0]:.2f}")
            if len(rows) == 3:
                out.append(f"   ratio sd_25ps 2/1 fs {rows[2][2] / rows[1][2]:.2f}, "
                           f"1/0.5 fs {rows[1][2] / rows[0][2]:.2f} (dt^2 would give 4)")

    out += ["", "== B. NVT 300 K: <EPtot> by halves and block error (discards 1 ns) =="]
    runs = {"no HMR 2 fs (P1)": "ens/ens_sin_hmr_NVT_T1.out", "HMR 4 fs (P1)": "ens/ens_con_hmr_NVT_T1.out"}
    for f in sorted(glob.glob(os.path.join(w, "p9/nvt_*.out"))):
        runs[os.path.basename(f)[:-4]] = os.path.relpath(f, w)
    res = {}
    for tag, rel in runs.items():
        d = read_mdout(os.path.join(w, rel))
        m = d[:, 0] >= d[0, 0] + 1000.0
        ep = d[m, 3]
        h1, h2 = np.array_split(ep, 2)
        e10, e20 = block_err(ep, 10), block_err(ep, 20)
        res[tag] = (float(ep.mean()), max(e10, e20))
        out.append(f"   {tag:28s} <EP> {ep.mean():11.2f}  SE10 {e10:5.2f}  SE20 {e20:5.2f}  "
                   f"half1 {h1.mean():11.2f}  half2 {h2.mean():11.2f}  diff {h2.mean() - h1.mean():+6.2f}"
                   f"  <T> {d[m, 1].mean():7.2f}  n {m.sum()}")
    ref = res.get("nvt_sin_hmr_0.001")
    if ref:
        out.append("   differences against no HMR 1 fs (error = max(SE10, SE20) in quadrature):")
        for tag, (ep, ee) in res.items():
            out.append(f"   {tag:28s} dEP {ep - ref[0]:+8.1f} +- {np.hypot(ee, ref[1]):4.1f}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
