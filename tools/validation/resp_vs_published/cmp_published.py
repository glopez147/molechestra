"""Compares molechestra's RESP charges against the PUBLISHED charges of a cofactor.

Method (the same as the NADPH vs Ryde comparison of 2026-09-28,
PROJECT.md 5.19): UNITED ATOM, the charge of each heavy atom + that of its H, so
the names of the H do not matter. Compared with that script, it adds:

* published -> molechestra mapping by ISOMORPHISM of the heavy-atom graph with
  elements (RDKit), not by name. If the published set comes with a name map
  (Ryde: cofactors/nadph.map) it is checked to be one of the isomorphisms;
* among equivalent isomorphisms (permutations of terminal phosphate O, which
  are symmetric in the graph) the one with the lowest RMS is taken and stated;
* check of the SAME PROTONATION STATE: same number of H on each heavy atom;
* charge per chemical group: phosphate(s) (P + its O), sugars (ribose/ribityl)
  and bases (rings with N), cutting the N(ring)-C(outside the ring) bonds.

Usage:
  python cmp_published.py --molechestra X.mol2 --pub FILE --unit U [--map nadph.map]
                           [--label text] [--json output.json]
(--unidad, --unidad-molechestra and --etiqueta are accepted as aliases.)
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pubread  # noqa: E402
from rdkit import Chem  # noqa: E402

Z = {"H": 1, "C": 6, "N": 7, "O": 8, "P": 15, "S": 16}


def read_mol2(path):
    """atoms [(name, charge, Z)], bonds [(i, j)] 0-based."""
    atoms, bonds, sec = [], [], None
    for l in Path(path).read_text().splitlines():
        if l.startswith("@<TRIPOS>"):
            sec = l.strip()
            continue
        f = l.split()
        if sec == "@<TRIPOS>ATOM" and len(f) >= 9:
            name, atype = f[1], f[5]
            el = atype[0].upper()
            # GAFF types: h*, c*, n*, o*, p*, s*. Careful: 'cl', 'br' do not appear here
            atoms.append((name, float(f[8]), Z[el]))
        elif sec == "@<TRIPOS>BOND" and len(f) >= 4:
            bonds.append((int(f[1]) - 1, int(f[2]) - 1))
    return atoms, bonds


def united(atoms, bonds):
    """{heavy_index: (united charge, nH)} and the heavy-atom graph."""
    heavy = [i for i, a in enumerate(atoms) if a[2] != 1]
    q = {i: [atoms[i][1], 0] for i in heavy}
    gp = []
    for i, j in bonds:
        hi, hj = atoms[i][2] == 1, atoms[j][2] == 1
        if hi and not hj:
            q[j][0] += atoms[i][1]
            q[j][1] += 1
        elif hj and not hi:
            q[i][0] += atoms[j][1]
            q[i][1] += 1
        elif not hi and not hj:
            gp.append((i, j))
    return heavy, q, gp


def heavy_mol(atoms, heavy, gp):
    rw = Chem.RWMol()
    idx = {}
    for i in heavy:
        a = Chem.Atom(atoms[i][2])
        a.SetNoImplicit(True)
        idx[i] = rw.AddAtom(a)
    for i, j in gp:
        rw.AddBond(idx[i], idx[j], Chem.BondType.SINGLE)
    m = rw.GetMol()
    m.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(m)
    return m, idx


def groups(mol, names):
    """{group: [mol indices]} phosphates / sugars / bases."""
    ri = mol.GetRingInfo()
    rings = [set(r) for r in ri.AtomRings()]

    def share_ring(a, b):
        return any(a in r and b in r for r in rings)

    phos = set()
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 15:
            phos.add(a.GetIdx())
            phos.update(n.GetIdx() for n in a.GetNeighbors()
                        if n.GetAtomicNum() == 8)
    # graph without phosphates and without N(ring)-C(other ring or chain) bonds
    nbr = {a.GetIdx(): set() for a in mol.GetAtoms() if a.GetIdx() not in phos}
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in phos or j in phos:
            continue
        ai, aj = mol.GetAtomWithIdx(i), mol.GetAtomWithIdx(j)
        cut = False
        for x, y in ((ai, aj), (aj, ai)):
            if (x.GetAtomicNum() == 7 and x.IsInRing() and y.GetAtomicNum() == 6
                    and not share_ring(x.GetIdx(), y.GetIdx())):
                cut = True
        if not cut:
            nbr[i].add(j)
            nbr[j].add(i)
    comp, seen = [], set()
    for s in nbr:
        if s in seen:
            continue
        stack, c = [s], set()
        while stack:
            k = stack.pop()
            if k in c:
                continue
            c.add(k)
            stack.extend(nbr[k] - c)
        seen |= c
        comp.append(c)
    out = {}
    # phosphates: connected components inside the set (pyrophosphate vs 2'-P)
    vf = {k: set() for k in phos}
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in phos and j in phos:
            vf[i].add(j)
            vf[j].add(i)
    seen_p = set()
    nf = 0
    for s in sorted(phos):
        if s in seen_p:
            continue
        stack, c = [s], set()
        while stack:
            k = stack.pop()
            if k in c:
                continue
            c.add(k)
            stack.extend(vf[k] - c)
        seen_p |= c
        np_ = sum(1 for k in c if mol.GetAtomWithIdx(k).GetAtomicNum() == 15)
        nf += 1
        out[f"phosphate{'s' if np_ > 1 else ''} {nf} ({np_} P)"] = sorted(c)
    for c in sorted(comp, key=lambda c: -len(c)):
        nN = sum(1 for k in c if mol.GetAtomWithIdx(k).GetAtomicNum() == 7)
        ring_N = any(mol.GetAtomWithIdx(k).GetAtomicNum() == 7
                     and mol.GetAtomWithIdx(k).IsInRing() for k in c)
        if ring_N:
            name = {5: "base adenine", 4: "base isoalloxazine",
                    2: "base nicotinamide"}.get(nN, f"base ({nN} N)")
        else:
            cyclic = any(mol.GetAtomWithIdx(k).IsInRing() for k in c)
            name = "ribose" if cyclic else "ribityl"
        base = name
        k = 2
        while name in out:
            name = f"{base} {k}"
            k += 1
        out[name] = sorted(c)
    # label of the ribose after the base it is bonded to (in the full graph)
    ren = {}
    for g, ats in out.items():
        if not g.startswith("ribose"):
            continue
        for b in mol.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            for x, y in ((i, j), (j, i)):
                if x in ats:
                    for g2, at2 in out.items():
                        if g2.startswith("base") and y in at2:
                            ren[g] = f"ribose of {g2.split(' ', 1)[1]}"
    return {ren.get(g, g): v for g, v in out.items()}


def read_pub(path, unit):
    p = Path(path)
    d = pubread.read_prep(p) if p.suffix == ".prep" else pubread.read_off(p)
    at, en = d[unit]
    atoms = []
    for name, atype, q, el in at:
        if el is None:   # .prep: the element comes from the Amber type
            t = atype.upper()
            el = 1 if t.startswith("H") else Z.get(t[0], 0)
            if t in ("DU",):
                continue
        atoms.append((name, q, el))
    return atoms, en


def read_map(path):
    m = {}
    for l in Path(path).read_text().splitlines():
        if l.strip().startswith("#") or not l.strip():
            continue
        f = l.split()
        for k in range(0, len(f) - 1, 2):
            m[f[k]] = f[k + 1]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--molechestra", required=True)
    ap.add_argument("--pub", required=True)
    ap.add_argument("--unit", "--unidad", dest="unit", required=True)
    ap.add_argument("--map", default=None)
    ap.add_argument("--label", "--etiqueta", dest="label", default="")
    ap.add_argument("--json", default=None)
    ap.add_argument("--unit-molechestra", "--unidad-molechestra", dest="unit_mdprep",
                    default=None,
                    help="if --molechestra is a .prep/.lib/.off (to compare two "
                         "published sets with each other)")
    a = ap.parse_args()

    if a.molechestra.endswith(".mol2"):
        am, em = read_mol2(a.molechestra)
    else:
        am, em = read_pub(a.molechestra, a.unit_mdprep)
    ap_, ep = read_pub(a.pub, a.unit)
    pm, qm, gm = united(am, em)
    pp, qp, gp = united(ap_, ep)
    mm, im = heavy_mol(am, pm, gm)
    mp, ip = heavy_mol(ap_, pp, gp)
    inv_m = {v: k for k, v in im.items()}
    inv_p = {v: k for k, v in ip.items()}
    print(f"### {a.label}")
    print(f"molechestra: {a.molechestra}: {len(am)} atoms, {len(pm)} heavy, "
          f"charge {sum(x[1] for x in am):+.4f}")
    print(f"published: {a.pub} [{a.unit}]: {len(ap_)} atoms, {len(pp)} "
          f"heavy, charge {sum(x[1] for x in ap_):+.4f}")
    if mm.GetNumAtoms() != mp.GetNumAtoms() or len(gm) != len(gp):
        print(f"DIFFERENT GRAPH: heavy {mm.GetNumAtoms()} vs {mp.GetNumAtoms()},"
              f" bonds {len(gm)} vs {len(gp)}")
    matches = mm.GetSubstructMatches(mp, uniquify=False, useChirality=False,
                                     maxMatches=100000)
    if not matches:
        print("NO ISOMORPHISM: the heavy-atom graph does not match")
        sys.exit(2)
    # matches[k][idx_pub] = idx_mdprep
    def dq(match):
        return {inv_p[ki]: inv_m[kj] for ki, kj in enumerate(match)}

    def rms_of(mp_):
        d = [qm[j][0] - qp[i][0] for i, j in mp_.items()]
        return math.sqrt(sum(x * x for x in d) / len(d))

    maps = [dq(m) for m in matches]
    rmss = [rms_of(x) for x in maps]
    best = min(range(len(maps)), key=lambda k: rmss[k])
    M = maps[best]
    # atoms on which the isomorphisms differ
    var = set()
    for x in maps:
        var |= {i for i in x if x[i] != M[i]}
    var_n = sorted(ap_[i][0] for i in var)
    nbr_p = {i: set() for i in range(len(ap_))}
    for i, j in ep:
        nbr_p[i].add(j)
        nbr_p[j].add(i)
    only_phos_O = all(ap_[i][2] == 8 and any(ap_[j][2] == 15 for j in nbr_p[i])
                      for i in var)
    print(f"isomorphisms: {len(maps)}; atoms permuted among them: "
          f"{var_n if var_n else 'none'}"
          f"{' (terminal phosphate O only)' if var and only_phos_O else ''};"
          f" RMS min/max over isomorphisms {min(rmss):.4f}/{max(rmss):.4f}")
    if a.map:
        name_map = read_map(a.map)
        name_m = {am[j][0]: j for j in pm}
        by_name = {i: name_m.get(name_map.get(ap_[i][0], ap_[i][0])) for i in pp}
        ok = any(all(by_name[i] == x[i] for i in pp) for x in maps)
        # equal except for a permutation of phosphate O
        ok2 = all(by_name[i] == M[i] for i in pp if i not in var)
        print(f"name map {Path(a.map).name}: is an isomorphism: {ok}; "
              f"matches the chosen one except for phosphate O: {ok2}")
    # protonation
    difH = [(ap_[i][0], qp[i][1], am[j][0], qm[j][1]) for i, j in M.items()
            if qp[i][1] != qm[j][1]]
    print(f"same number of H per heavy atom: {not difH}" +
          (f"  DIFFERENCES: {difH}" if difH else ""))
    d = {i: qm[j][0] - qp[i][0] for i, j in M.items()}
    rms = math.sqrt(sum(x * x for x in d.values()) / len(d))
    worst = sorted(d.items(), key=lambda kv: -abs(kv[1]))
    imax = worst[0][0]
    print(f"RESULT: n={len(d)} united atoms, RMS {rms:.3f} e, max |dq| "
          f"{abs(d[imax]):.3f} e on {ap_[imax][0]} (pub) = {am[M[imax]][0]} "
          f"(molechestra): molechestra {qm[M[imax]][0]:+.3f} vs pub {qp[imax][0]:+.3f}")
    print("  worst 8: " + ", ".join(
        f"{ap_[i][0]}/{am[M[i]][0]} {v:+.3f}" for i, v in worst[:8]))
    print("  per group (united charge: molechestra | published | delta):")
    gr = groups(mp, None)
    group_rows = {}
    for g, ats in gr.items():
        ids = [inv_p[k] for k in ats]
        s_m = sum(qm[M[i]][0] for i in ids)
        s_p = sum(qp[i][0] for i in ids)
        rg = math.sqrt(sum(d[i] ** 2 for i in ids) / len(ids))
        # the JSON keys stay as in the files already on disk
        group_rows[g] = {"n": len(ids), "mdprep": s_m, "pub": s_p,
                         "delta": s_m - s_p, "rms": rg,
                         "atomos_pub": [ap_[i][0] for i in ids]}
        print(f"    {g:28s} n={len(ids):2d}  {s_m:+7.3f} | {s_p:+7.3f} | "
              f"{s_m - s_p:+7.3f}   (intra RMS {rg:.3f})")
    tot_m = sum(x[1] for x in am)
    tot_p = sum(x[1] for x in ap_)
    print(f"  total charge: molechestra {tot_m:+.4f} | published {tot_p:+.4f}")
    if a.json:
        Path(a.json).write_text(json.dumps({
            "etiqueta": a.label, "mdprep": a.molechestra, "pub": a.pub,
            "unidad": a.unit, "n_atomos_mdprep": len(am),
            "n_atomos_pub": len(ap_), "n_unidos": len(d), "rms": rms,
            "max": abs(d[imax]), "atomo_max_pub": ap_[imax][0],
            "atomo_max_mdprep": am[M[imax]][0],
            "q_total_mdprep": tot_m, "q_total_pub": tot_p,
            "isomorfismos": len(maps), "permutan": var_n,
            "difH": difH, "grupos": group_rows,
            "por_atomo": {ap_[i][0]: {"mdprep_nombre": am[M[i]][0],
                                      "mdprep": qm[M[i]][0], "pub": qp[i][0]}
                          for i in M},
        }, indent=1))


if __name__ == "__main__":
    main()
