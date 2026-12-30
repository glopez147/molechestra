#!/usr/bin/env python3
"""MBAR (alchemlyb + pymbar) over the dhdl.xvg of the 20 windows of fe_molecule.sh.

Writes DIR/dG.json with (key names are kept: they are read back by analysis.py and verdict.py):
  dG_hid      = -(f[decoupled] - f[coupled]) in kcal/mol (state 0 = coupled)
  err         = MBAR (pymbar) error in kcal/mol, on decorrelated data
  dG_mitad1/2 = the same with the first and the second half of each production
                (convergence check of Mey et al., LiveCoMS 2:18378, 2020)
  overlap_min = minimum overlap between neighbouring windows (MBAR matrix); Mey et al.
                (same reference, analysis section) recommend checking values < 0.03
Usage: python3 mbar.py DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from alchemlyb import concat
from alchemlyb.estimators import MBAR
from alchemlyb.parsing.gmx import extract_u_nk
from alchemlyb.preprocessing.subsampling import decorrelate_u_nk

T = 298.15
KT = 0.0019872043 * T          # R in kcal/(mol K) (CODATA) x T


def fit(parts):
    m = MBAR().fit(concat(parts))
    df, ddf = m.delta_f_, m.d_delta_f_
    return m, -df.iloc[0, -1] * KT, ddf.iloc[0, -1] * KT


def main():
    d = Path(sys.argv[1])
    xvgs = sorted(d.glob("lambda_*/prod.xvg"))
    if len(xvgs) != 20:
        sys.exit(f"missing windows: {len(xvgs)}/20 prod.xvg in {d}")
    raw = [extract_u_nk(str(f), T=T) for f in xvgs]
    dec = [decorrelate_u_nk(u, method="dE", remove_burnin=True) for u in raw]
    m, dg, err = fit(dec)
    ov = np.asarray(m.overlap_matrix)
    neighbours = [ov[i, i + 1] for i in range(len(ov) - 1)]
    halves = []
    for k in (0, 1):
        parts = []
        for u in raw:
            t = u.index.get_level_values("time")
            tm = (t.min() + t.max()) / 2
            sel = u[(t <= tm)] if k == 0 else u[(t > tm)]
            parts.append(decorrelate_u_nk(sel, method="dE", remove_burnin=True))
        halves.append(fit(parts)[1:])
    out = {"dG_hid": dg, "err": err,
           "dG_mitad1": halves[0][0], "err_mitad1": halves[0][1],
           "dG_mitad2": halves[1][0], "err_mitad2": halves[1][1],
           "overlap_min": float(min(neighbours)),
           "n_muestras_decorr": int(sum(len(u) for u in dec)),
           "ps_por_ventana": float(raw[0].index.get_level_values("time").max()
                                   - raw[0].index.get_level_values("time").min())}
    (d / "dG.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    pd.set_option("display.width", 200)


if __name__ == "__main__":
    main()
