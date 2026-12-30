"""F164: free Karplus fit (A, B, C) on the crystal phi and J_exp.

Usage (from the rmn/ folder on the lab server): python f164_refit.py analyse_nmr.py 1UBQ.pdb datos/ubq_3j_hnha.tsv
Reuses pdb_atoms, phi_per_residue and read_tsv from the versioned script. Linear least squares
in (cos^2 th, cos th, 1), th = phi - 60. Also prints the rms with exclusions.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("ar", sys.argv[1])
ar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ar)

at = ar.pdb_atoms(Path(sys.argv[2]))
phis = ar.phi_per_residue(at, np.array([[x[3:6] for x in at]]))
exp = {int(f["resid"]): float(f["J_exp"]) for f in ar.read_tsv(Path(sys.argv[3]))}
res = sorted(r for r in exp if r in phis)
phi = np.array([float(phis[r][0]) for r in res])
J = np.array([exp[r] for r in res])
th = np.radians(phi - 60.0)
X = np.column_stack([np.cos(th) ** 2, np.cos(th), np.ones_like(th)])


def fit(mask):
    c, *_ = np.linalg.lstsq(X[mask], J[mask], rcond=None)
    rms = float(np.sqrt(np.mean((X[mask] @ c - J[mask]) ** 2)))
    return c, rms


def rms_fixed(mask, kset):
    return float(np.sqrt(np.mean((ar.karplus(phi[mask], kset) - J[mask]) ** 2)))


everything = np.ones(len(res), bool)
c, r = fit(everything)
print(f"n={everything.sum()} free fit A,B,C = {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}  rms {r:.3f} Hz")
print(f"n={everything.sum()} wangbax1996_xray fixed rms {rms_fixed(everything, 'wangbax1996_xray'):.3f} Hz")
res_a = np.array(res)
for label, excluded in (("without 71-76", set(range(71, 77))),
                      ("without 7-10 and 71-76", set(range(7, 11)) | set(range(71, 77)))):
    mk = ~np.isin(res_a, list(excluded))
    print(f"{label}: n={mk.sum()} wangbax1996_xray rms {rms_fixed(mk, 'wangbax1996_xray'):.3f}; "
          f"free fit rms {fit(mk)[1]:.3f}")
err = np.abs(ar.karplus(phi, "wangbax1996_xray") - J)
order = np.argsort(-err)
for k in (5, 8):
    mk = everything.copy()
    mk[order[:k]] = False
    print(f"without the {k} worst ({', '.join(str(res[i]) for i in order[:k])}): n={mk.sum()} "
          f"wangbax1996_xray rms {rms_fixed(mk, 'wangbax1996_xray'):.3f}")
# Wang & Bax 1996 subset: without Gln2, Leu73 and Arg74 (SI, table 2, note e) -> n = 60.
mk = ~np.isin(res_a, [2, 73, 74])
c60, r60 = fit(mk)
d = ar.karplus(phi[mk], "wangbax1996_xray") - J[mk]
print(f"without 2, 73, 74 (Wang & Bax): n={mk.sum()} free fit A,B,C = {c60[0]:.2f} {c60[1]:.2f} "
      f"{c60[2]:.2f} rms {r60:.3f}; fixed rms {np.sqrt(np.mean(d ** 2)):.3f}, "
      f"mean absolute error {np.mean(np.abs(d)):.3f} Hz")
for f in (1.05, 1.08, 1.11):
    rr = float(np.sqrt(np.mean((ar.karplus(phi, 'wangbax1996_xray') - f * J) ** 2)))
    print(f"J_exp x {f}: rms {rr:.3f}")
