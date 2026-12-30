"""Reads a charge scan: who absorbs the charge and how the group sums behave.

The atom names come from the PDB of the large model.

Usage: python3 metal_charge_scan_report.py <mcpb dir> <scan.json>
"""
import json
import pathlib
import sys

SRC = pathlib.Path(sys.argv[1])
rows = json.loads(pathlib.Path(sys.argv[2]).read_text())

# names of the large model, in the SAME order as the resp input
names = []
for cand in ("SITE_large_mk.pdb", "SITE_large.pdb"):
    f = SRC / cand
    if f.is_file():
        for line in f.read_text().splitlines():
            if line.startswith(("ATOM", "HETATM")):
                names.append((line[12:16].strip(), line[17:20].strip(),
                              line[22:26].strip()))
        if names:
            print(f"nombres leidos de {cand}: {len(names)}")
            break
if not names:
    print("the PDB of the large model was not found; indices are reported")

ref = rows[0]["charges"]
fe_i = next(i for i, r in enumerate(rows) if abs(r["target"] - 1.568414) < 1e-5)
assert fe_i == 0

def label(i):
    if i < len(names):
        n, res, seq = names[i]
        return f"{n}({res}{seq})"
    return f"#{i + 1}"

# the Fe and the four N of the core, by name
core_idx = [i for i, t in enumerate(names) if t[0] in ("FE", "NA", "NB", "NC", "ND")]
print(f"\nFe+4N core: {[label(i) for i in core_idx]}")

print("\n{:>10} {:>9} {:>9} {:>11} {:>12}".format(
    "Fe imposed", "relRMS-1", "relRMS-2", "dq rest RMS", "Fe+4N sum"))
for r in rows:
    q = r["charges"]
    core = sum(q[i] for i in core_idx) if core_idx else float("nan")
    print("{:>+10.4f} {:>9.5f} {:>9.5f} {:>11.4f} {:>+12.4f}".format(
        r["fe"], r["rrms1"], r["rrms2"], r["rms_others"], core))

print("\nwho absorbs the change (lowest scale against the free fit):")
last = rows[-1]["charges"]
dq = [(abs(b - a), b - a, i) for i, (a, b) in enumerate(zip(ref, last))]
dq.sort(reverse=True)
for _, d, i in dq[:10]:
    print(f"  {label(i):22s} {ref[i]:+.4f} -> {last[i]:+.4f}  ({d:+.4f})")

# how much the fit changes per electron of change in the Fe
d_fe = rows[0]["fe"] - rows[-1]["fe"]
d_rms1 = rows[-1]["rrms1"] - rows[0]["rrms1"]
print(f"\nSENSITIVITY: moving the metal {d_fe:.3f} e changes the rel.RMS of "
      f"stage 1 by {d_rms1:+.5f} "
      f"({100 * d_rms1 / rows[0]['rrms1']:+.2f} % relative);"
      f"\n  stage 2 changes by {rows[-1]['rrms2'] - rows[0]['rrms2']:+.5f} "
      f"({100 * (rows[-1]['rrms2'] - rows[0]['rrms2']) / rows[0]['rrms2']:+.2f} %).")
