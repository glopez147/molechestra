"""dU = U_B - U_A per frame from the sp.sh outputs (same coordinates, only the site charges
differ, so dU = d(EEL) + d(1-4 EEL)). usage: python du.py TAG [TAG...]
Reports n, mean, SD across frames (the frame-to-frame spread is the self-calibrated floor of the
single point), SD/kT, and the second-cumulant estimate of the A->B free-energy shift."""
import re
import sys
import numpy as np

KT = 0.0019872041 * 300.0  # kcal/mol at 300 K (R from CODATA; T = molechestra's temp0)


def blocks(path):
    txt = open(path).read()
    # each frame of imin=5 ends with a "FINAL RESULTS" section followed by its energy block
    parts = txt.split("FINAL RESULTS")[1:]
    out = []
    for p in parts:
        eel = re.search(r"\n\s*EELEC\s*=\s*(-?\d+\.\d+)|(?<!1-4 )\bEEL\s*=\s*(-?\d+\.\d+)", p)
        e14 = re.search(r"1-4 EEL\s*=\s*(-?\d+\.\d+)", p)
        tot = re.search(r"\n\s+\d+\s+(-?\d+\.\d+E[+-]\d+)", p)
        if not (eel and e14):
            continue
        v = float(eel.group(1) or eel.group(2))
        out.append((v, float(e14.group(1)), float(tot.group(1)) if tot else np.nan))
    return np.array(out)


means = {}
for tag in sys.argv[1:]:
    a = blocks(f"sp/{tag}_A.out")
    b = blocks(f"sp/{tag}_B.out")
    if len(a) == 0 or len(a) != len(b):
        print(tag, "PARSE PROBLEM", len(a), len(b))
        continue
    d_eel = b[:, 0] - a[:, 0]
    d_14 = b[:, 1] - a[:, 1]
    du = d_eel + d_14
    np.savetxt(f"sp/{tag}_dU.dat", np.column_stack([du, d_eel, d_14]),
               header="dU dEEL d14EEL (kcal/mol)", fmt="%.4f")
    means[tag] = du.mean()
    sd = du.std(ddof=1) if len(du) > 1 else float("nan")
    print(f"{tag}: n={len(du)} mean dU={du.mean():+.2f} kcal/mol (dEEL {d_eel.mean():+.2f}, "
          f"d14 {d_14.mean():+.2f}); frame SD={sd:.2f} = {sd / KT:.1f} kT; "
          f"2nd-cumulant var/2kT={sd**2 / (2 * KT):.1f} kcal/mol; dTOT check "
          f"{np.nanmean(b[:, 2] - a[:, 2]):+.2f}")
if "A1" in means and "B1" in means:
    # Gibbs-Bogoliubov: <dU>_B <= dA(A->B) <= <dU>_A (n = 1 trajectory per ensemble)
    print(f"Gibbs-Bogoliubov bracket of dA(A->B): {means['B1']:+.2f} <= dA <= {means['A1']:+.2f} "
          f"kcal/mol; width {means['A1'] - means['B1']:.2f} kcal/mol "
          f"(width = sum of the two reorganisation terms; 0 if the ensembles were the same)")
