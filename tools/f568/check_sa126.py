#!/usr/bin/env python3
"""F568 option (b): checks of the SA126 system BEFORE its MD. Exit 0 only if all pass.
Usage: check_sa126.py SYSDIR EMBED.pdb TOOLS_DIR
 1. heads per leaflet in bilayer.pdb (P31 of PC/PE/PS, O1 of CHL; split at the mean z):
    z < mid = 101 PC + 25 CHL, z > mid = 59 PC + 30 PE + 30 PS
 2. protein CA in bilayer.pdb against the SA complex_tleapin_EMBED.pdb: RMSD after
    translation only < 0.01 A and best-fit rotation < 0.01 deg
 3. N-/C-terminal CA depth relative to the bilayer centre within 1 A of the depth in the
    EMBED frame (membrane centre z = 0). Centre = midpoint of the two P31 planes (mean z of
    each leaflet's P31), NOT the mean of all P31 as nterm_side.py: in this asymmetric bilayer
    the CHL leaflet has fewer P (101 vs 119) and the pooled mean moves ~1.5 A to the top
 4. validate: net charge 0; ions and salt printed (same rule as the SA: F569, seed 42)
"""
import json
import sys
from collections import Counter
from pathlib import Path

S, EMBED, TOOLS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.path.insert(0, TOOLS)
import freeze_orientation as fo  # noqa: E402

ok = True
bil = S / "bilayer.pdb"
heads, p31 = [], []
for line in open(bil):
    if not line.startswith(("ATOM", "HETATM")):
        continue
    name, res, z = line[12:16].strip(), line[17:21].strip(), float(line[46:54])
    if (name == "P31" and res in ("PC", "PE", "PS")) or (name == "O1" and res == "CHL"):
        heads.append((res, z))
    if name == "P31":
        p31.append(z)
mid = sum(z for _, z in heads) / len(heads)
low = dict(Counter(r for r, z in heads if z <= mid))
up = dict(Counter(r for r, z in heads if z > mid))
print("1. heads: lower (z<mid)", low, "upper", up, "mid z", round(mid, 2))
if low != {"PC": 101, "CHL": 25} or up != {"PC": 59, "PE": 30, "PS": 30}:
    print("   FAIL: counts are not 101:25 // 59:30:30")
    ok = False

e = fo.read_atoms(EMBED, ca_only=True)
b = fo.read_atoms(bil, ca_only=True)
p, q = fo.matched(e, b)
r, _, rfit = fo.kabsch(p, q)
rt = fo.translation_only_rmsd(p, q)
ang = fo.rotation_angle(r)
print(f"2. orientation: n CA {len(p)}, RMSD translation only {rt:.4f} A, best-fit rotation {ang:.4f} deg, "
      f"shift {[round(float(v), 3) for v in q.mean(0) - p.mean(0)]}")
if rt > 0.01 or ang > 0.01:
    print("   FAIL: the protein orientation is not the SA one")
    ok = False

m_all = sum(p31) / len(p31)
up_p = [z for z in p31 if z > m_all]
lo_p = [z for z in p31 if z <= m_all]
midp = (sum(up_p) / len(up_p) + sum(lo_p) / len(lo_p)) / 2
print(f"3. P31 planes: upper {sum(up_p) / len(up_p):.2f} (n {len(up_p)}), lower "
      f"{sum(lo_p) / len(lo_p):.2f} (n {len(lo_p)}), midpoint {midp:.2f}; pooled P31 mean {m_all:.2f}")
for i, j, tag in ((0, 0, "first CA chain A"), (39, 39, "last CA chain A"), (40, 40, "first CA chain B"),
                  (len(p) - 1, len(q) - 1, "last CA chain B")):
    d_new, d_embed = q[j][2] - midp, p[i][2]
    print(f"3. {tag}: dz new {d_new:+.2f}  dz EMBED frame {d_embed:+.2f}")
    if abs(d_new - d_embed) > 1.0:
        print("   FAIL: terminus depth differs by > 1 A")
        ok = False

st = json.loads((S / "state.json").read_text())
v = st["stages"]["validate"]["extra"]
t = st["stages"]["tleap"]["extra"]
print("4. net charge", v["net_charge"], "| counts", v["counts"], "| salt", v["salt_conc_mM"], "mM, pairs",
      t.get("nacl_pairs"), "seed", t.get("salt_seed"), "| ion_model", t.get("ion_model"),
      "| phosphorus_per_leaflet", t.get("phosphorus_per_leaflet"), "| orientation", t.get("orientation_method"))
if abs(v["net_charge"]) > 1e-3:
    print("   FAIL: net charge")
    ok = False
print("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
sys.exit(0 if ok else 1)
