"""Normalises the scans: how much the fit degrades PER ELECTRON moved.

It is the only thing that makes a haem (1 Fe, 167-atom model) comparable with
an Fe-S cluster (2-3 Fe, 73-110 atom models).
"""
import json
import pathlib
import sys

CASES = [("hemo c 1HRC", "check_heme"),
         ("fe2s2-ox", "f_FES_ox"), ("fe2s2-red", "f_FES_red_f304"),
         ("fe3s4-ox", "f_F3S_ox"), ("fe3s4-red", "f_F3S_red")]

root = pathlib.Path(sys.argv[1])
print(f"{'case':14s} {'scale':>7s} {'e moved':>10s} {'relRMS-1':>9s} "
      f"{'%rel-1':>8s} {'%/e e1':>8s} {'%rel-2':>8s}")
for name, d in CASES:
    f = root / d / "scan.json"
    if not f.is_file():
        print(f"{name:14s}  (no scan.json in {f})")
        continue
    rows = json.loads(f.read_text())
    base = rows[0]
    q0 = base["metals"]
    for r in rows[1:]:
        moved = sum(abs(q0[k] - r["metals"][k]) for k in q0)
        p1 = 100 * (r["rrms1"] - base["rrms1"]) / base["rrms1"]
        p2 = 100 * (r["rrms2"] - base["rrms2"]) / base["rrms2"]
        print(f"{name:14s} {r['scale']:>7.3f} {moved:>10.3f} "
              f"{r['rrms1']:>9.5f} {p1:>+8.1f} {p1 / moved:>+8.1f} "
              f"{p2:>+8.1f}")
    print()
