# Compares the official prmtop of the tutorial (A, without solvent) with the one
# built from the renamed package + GAFF2 (B): bonds, angles, dihedrals, charges
# and LJ of the site.
import parmed
A = parmed.load_file("A.prmtop")
B = parmed.load_file("B.prmtop")
key = lambda atoms: tuple(f"{a.residue.idx}:{a.name}" for a in atoms)
norm = lambda k: min(k, k[::-1])
def bo(p): return {norm(key((b.atom1, b.atom2))): (round(b.type.k, 4), round(b.type.req, 4)) for b in p.bonds}
def an(p): return {norm(key((g.atom1, g.atom2, g.atom3))): (round(g.type.k, 3), round(g.type.theteq, 3)) for g in p.angles}
def di(p):
    d = {}
    for x in p.dihedrals:
        if x.improper:
            continue
        d.setdefault(norm(key((x.atom1, x.atom2, x.atom3, x.atom4))), []).append(
            (round(x.type.phi_k, 5), round(x.type.per, 2), round(x.type.phase, 1)))
    return {k: sorted(v) for k, v in d.items()}
for name, f in (("bonds", bo), ("angles", an), ("dihedrals", di)):
    a, b = f(A), f(B)
    diff = [k for k in a if a[k] != b.get(k)]
    print(name, len(a), "different:", len(diff), [(k, a[k], b.get(k)) for k in diff[:3]])
site = lambda p: [(at.name, round(at.charge, 6), round(at.rmin, 4), round(at.epsilon, 6))
                   for at in p.atoms if at.residue.name in ("HM1", "FE1", "CM1")]
print("site atoms", len(site(A)), "charges and LJ identical:", site(A) == site(B))
print("site charge:", round(sum(x[1] for x in site(B)), 4))
# impropers touching the site: same atoms, same order and same values
def im(p):
    return {key((x.atom1, x.atom2, x.atom3, x.atom4)): (round(x.type.phi_k, 4), round(x.type.per, 1), round(x.type.phase, 1))
            for x in p.dihedrals if x.improper
            and any(a.residue.name in ("HM1", "FE1", "CM1") for a in (x.atom1, x.atom2, x.atom3, x.atom4))}
ia, ib = im(A), im(B)
print("site impropers", len(ia), "identical:", ia == ib)
