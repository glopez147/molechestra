"""Summary of ions in water (126 vs 1264): IOD and CN per replica and mean.

IOD = r of the maximum of the ion-O g(r); CN = intrdf at the first minimum of g(r)
after the peak (Li et al. JCTC 2013, 9, 2733). Reads <ion>_<model>/rep*/
rdf.dat and intrdf.dat (output of cpptraj's 'radial', 0.01 A bins).
References (TIP3P), copied from the papers' tables:
  126 = CM set: Li, Roberts, Chakravorty, Merz, JCTC 2013, 9, 2733, Table 9c
  1264: Li & Merz, JCTC 2014, 10, 289, Table 3
  experiment: Table 1 of both papers (Marcus 1988; Ca: Jalilehvand et al.)
Usage: python3 ions_water_summary.py DIR
"""
import statistics
import sys
from pathlib import Path

REF = {  # (IOD A, CN)
    ("ZN", "126"): (1.93, 6.0), ("CA", "126"): (2.49, 8.0),
    ("MG", "126"): (2.03, 6.0),
    ("ZN", "1264"): (2.09, 6.0), ("CA", "1264"): (2.46, 8.0),
    ("MG", "1264"): (2.09, 6.0),
}
EXP = {"ZN": "2.09+-0.06 / 6", "CA": "2.46 / 8", "MG": "2.09+-0.04 / 6"}


def read_xy(path):
    xs, ys = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            a, b = line.split()[:2]
            xs.append(float(a))
            ys.append(float(b))
    return xs, ys


def iod_cn(rep):
    r, g = read_xy(rep / "rdf.dat")
    _ri, n = read_xy(rep / "intrdf.dat")
    ip = max(range(len(r)), key=lambda i: g[i])
    # first minimum: the lowest g(r) between the peak and peak+1.6 A
    upto = [i for i in range(ip + 1, len(r)) if r[i] <= r[ip] + 1.6]
    im = min(upto, key=lambda i: g[i])
    return r[ip], g[ip], r[im], n[im]


def ms(v):
    if len(v) < 2:
        return f"{v[0]:.3f}" if v else "-"
    return f"{statistics.mean(v):.3f} +- {statistics.stdev(v):.3f}"


def main():
    d = Path(sys.argv[1])
    print("ion model  n  IOD(A) mean+-SD    CN mean+-SD    r_min(A)  "
          "| ref paper IOD/CN | exp IOD/CN | per replica (IOD, CN)")
    for ion in ("ZN", "CA", "MG"):
        for m in ("126", "1264"):
            reps = sorted((d / f"{ion}_{m}").glob("rep*/intrdf.dat"))
            vals = [iod_cn(p.parent) for p in reps]
            iod = [v[0] for v in vals]
            cn = [v[3] for v in vals]
            rmin = [v[2] for v in vals]
            ref = REF[(ion, m)]
            det = "; ".join(f"({v[0]:.2f}, {v[3]:.2f})" for v in vals)
            print(f"{ion:3s} {m:5s} {len(vals)}  {ms(iod):18s} {ms(cn):16s} "
                  f"{ms(rmin):8s} | {ref[0]:.2f} / {ref[1]:.1f} | {EXP[ion]} "
                  f"| {det}")


if __name__ == "__main__":
    main()
