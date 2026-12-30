"""Build topology B: same as A (Shahrokh DIOXY via --metal-site-params) but with
the site charges replaced by our MCPB RESP charges (on the GPU station, ~/scratch_shahrokh/DIOXY,
HM1/FE1/OY1/CM1.mol2, header 'RESP Charge'). Everything else (bonded, LJ, types) stays A.
Matching by atom name; aborts on any unmatched atom or any total-charge mismatch."""
import sys
import parmed as pmd

def mol2_charges(path):
    out, inatom = {}, False
    with open(path) as fh:
        lines = fh.read().splitlines()
    assert lines[4].strip() == "RESP Charge" or "RESP" in lines[4], (path, lines[4])
    for ln in lines:
        if ln.startswith("@<TRIPOS>"):
            inatom = ln.strip() == "@<TRIPOS>ATOM"
            continue
        if inatom and ln.strip():
            f = ln.split()
            out[f[1]] = float(f[8])
    return out

ours_het, ours_cys = {}, {}
for m in ("HM1", "FE1", "OY1"):
    for k, v in mol2_charges(f"ours/{m}.mol2").items():
        assert k not in ours_het, k
        ours_het[k] = v
ours_cys = mol2_charges("ours/CM1.mol2")
# F273: the published DIOXY HEM.mol2 has O2A/O1D swapped w.r.t. its own geometry; the
# e2e params (topology A) carry the corrected names, our MCPB model kept the published ones.
ours_het["O2A"], ours_het["O1D"] = ours_het["O1D"], ours_het["O2A"]
SWAP = {"O2A": "O1D", "O1D": "O2A"}


def mol2_bonds(path, swap):
    m = pmd.load_file(path)
    out = set()
    for b in m.bonds:
        n1, n2 = swap.get(b.atom1.name, b.atom1.name), swap.get(b.atom2.name, b.atom2.name)
        out.add(frozenset((n1, n2)))
    return out

parm = pmd.load_file("A/SYS.prmtop", "A/SYS.inpcrd")
resnames = sorted({r.name for r in parm.residues})
print("residue names:", [r for r in resnames if r not in ("WAT",)][:80])
site_res = [r for r in parm.residues if r.name in sys.argv[1:]]
print("site residues:", [(r.name, r.number, len(r.atoms)) for r in site_res])

het = [r for r in site_res if len(r.atoms) > 30]
cys = [r for r in site_res if len(r.atoms) <= 30]
assert len(het) == 1 and len(cys) == 1, (het, cys)
rows = []
for res, ours in ((het[0], ours_het), (cys[0], ours_cys)):
    names = {a.name for a in res.atoms}
    miss_a = sorted(names - set(ours))
    miss_b = sorted(set(ours) - names)
    print(res.name, "n_A", len(names), "n_ours", len(ours), "unmatched A:", miss_a, "unmatched ours:", miss_b)
    assert not miss_a and not miss_b
    qa = sum(a.charge for a in res.atoms)
    qb = sum(ours[a.name] for a in res.atoms)
    print(f"  sum A {qa:+.4f}  sum ours {qb:+.4f}")
    for a in res.atoms:
        rows.append((res.name, a.name, a.idx + 1, a.charge, ours[a.name]))
# bond-graph check: every intra-unit bond of our mol2 must exist in A with the same names
a_bonds = {frozenset((b.atom1.name, b.atom2.name)) for b in parm.bonds
           if b.atom1.residue is b.atom2.residue and b.atom1.residue in (het[0], cys[0])}
for path, swap in (("ours/HM1.mol2", SWAP), ("ours/OY1.mol2", {}), ("ours/CM1.mol2", {})):
    ob = mol2_bonds(path, swap)
    bad = [tuple(b) for b in ob if b not in a_bonds]
    print(path, "bonds", len(ob), "not in A:", bad)
    assert not bad
tot_a = sum(r[3] for r in rows)
tot_b = sum(r[4] for r in rows)
print(f"site total A {tot_a:+.5f}  ours {tot_b:+.5f}  diff {tot_b - tot_a:+.5f}")
if abs(tot_b - tot_a) > 1e-3:
    sys.exit("site totals differ: not a pure charge redistribution, abort")
with open("site_charges.tsv", "w") as fh:
    fh.write("res\tatom\tidx\tq_shahrokh\tq_ours\tdq\n")
    for r in rows:
        fh.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]:.6f}\t{r[4]:.6f}\t{r[4]-r[3]:+.6f}\n")
# spread the residual (< 1e-3 e) is NOT done: report it; parmed writes charges as given
for r in rows:
    parm.atoms[r[2] - 1].charge = r[4]
import os
os.makedirs("B", exist_ok=True)
parm.save("B/SYS.prmtop", overwrite=False)
print("net system charge B:", round(sum(a.charge for a in parm.atoms), 5))
