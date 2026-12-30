# Compares state.json (output hashes per stage) and coordinates between runs.
import json
import numpy as np
import parmed as pmd
runs = ["m250_base", "rep_lib", "rep_lib2", "rep_fresh", "x_m250tleap"]
st = {r: json.load(open(f"{r}/state.json")) for r in runs}
print("== state.json: output hashes per stage (equal to m250_base?) ==")
for stage, d in st["m250_base"]["stages"].items():
    for f, h in d.get("outputs", {}).items():
        row = []
        for r in runs[1:]:
            h2 = st[r]["stages"].get(stage, {}).get("outputs", {}).get(f)
            row.append("=" if h2 == h else ("--" if h2 is None else "DIF"))
        print(f"{stage:10s} {f:22s} {h}  " + " ".join(f"{r}:{x}" for r, x in zip(runs[1:], row)))
def lig(f):
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open(f) if l.startswith(("ATOM", "HETATM"))])
a, b = lig("m250_base/LIG_pose.pdb"), lig("rep_lib/LIG_pose.pdb")
print("\nLIG_pose GPU station vs lab server: n=%d atoms, RMSD=%.3f A, max|d|=%.3f A" % (len(a), np.sqrt(((a-b)**2).sum(1).mean()), np.abs(a-b).max()))
for x, y in (("m250_base", "rep_lib"), ("m250_base", "x_m250tleap"), ("rep_lib", "rep_lib2"), ("rep_lib", "rep_fresh")):
    s, t = pmd.load_file(f"{x}/SYS.prmtop", f"{x}/SYS.inpcrd"), pmd.load_file(f"{y}/SYS.prmtop", f"{y}/SYS.inpcrd")
    print(f"\n{x} vs {y}: natom {len(s.atoms)} / {len(t.atoms)}; box {np.round(s.box[:3],4)} / {np.round(t.box[:3],4)}")
    sol = [i for i, at in enumerate(s.atoms) if at.residue.name not in ("WAT", "Na+", "Cl-")]
    if len(s.atoms) == len(t.atoms):
        d = np.abs(s.coordinates - t.coordinates).max(1)
        print(f"  max|dxyz| solute={d[sol].max():.4g} A, whole system={d.max():.4g} A; atoms with |d|>1e-6: {(d>1e-6).sum()}")
        mis = [i for i in range(len(s.atoms)) if s.atoms[i].residue.name != t.atoms[i].residue.name]
        print(f"  atoms with a different residue at the same position: {len(mis)}")
        ions = lambda m: sorted((at.residue.name, tuple(np.round(m.coordinates[at.idx], 3))) for at in m.atoms if at.residue.name in ("Na+", "Cl-"))
        print(f"  ions at the same position: {len(set(ions(s)) & set(ions(t)))} of {len(ions(s))}")
