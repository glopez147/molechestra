"""First-shell metal-ligand distances along the molechestra MD.

`molechestra analyze` has no metal-site analysis (only --reactive-pair, one
distance). This takes the metal-ligand pairs that the deposition itself
declares (`metalc` records of the mmCIF _struct_conn, with no made-up distance
cutoffs), finds them in complex.pdb (crystal frame; same element and
<= 0.5 A), maps them to the prmtop by residue ordinal + atom name, and
measures each distance in rep*/md.00N.nc with cpptraj.
Pairs with a crystal water are skipped if the water did not enter the system.
If the `metalc` atom is a carboxylate O (OD1/OD2 of Asp, OE1/OE2 of Glu,
O/OXT of the C-terminus), the sibling O and the minimum of the two are measured
as well: a carboxylate that rotates and coordinates with the other O is not a
loss of the ligand.

Usage: python3 metal_first_shell.py SYSTEM STRUCTURE.cif [--stride N]
Output: SYSTEM/analysis/metal/{metal.in,metal.log,dist_repN.dat,resumen.txt}
"""
import argparse
import re
import statistics
import subprocess
from pathlib import Path

TOL = 0.5  # A: crystal -> topology correspondence (same element)


# Sibling O of the carboxylate by prmtop residue name (Asp/Glu and their Amber
# protonated forms); O/OXT of the C-terminus is resolved separately (any residue).
SIBLINGS = {("ASP", "OD1"): "OD2", ("ASP", "OD2"): "OD1",
            ("ASH", "OD1"): "OD2", ("ASH", "OD2"): "OD1",
            ("GLU", "OE1"): "OE2", ("GLU", "OE2"): "OE1",
            ("GLH", "OE1"): "OE2", ("GLH", "OE2"): "OE1",
            # Gla (gamma-carboxyglutamate, coordinates Ca): two carboxylates
            ("CGU", "OE11"): "OE12", ("CGU", "OE12"): "OE11",
            ("CGU", "OE21"): "OE22", ("CGU", "OE22"): "OE21"}
# in the protonated forms one O is the OH: the min does not say which one coordinates
PROTONATED = {"ASH", "GLH"}


def carboxylate_sibling(resname: str, atom: str, res_names) -> str | None:
    """Name of the carboxylate's sibling O, or None if `atom` is not a
    carboxylate O. `res_names`: names of the residue's atoms."""
    h = SIBLINGS.get((resname.upper(), atom.upper()))
    if h is None and "OXT" in res_names:
        h = {"O": "OXT", "OXT": "O"}.get(atom.upper())
    return h if h in res_names else None


WATERS = ("HOH", "WAT", "DOD")


def metalc_pair(p1, p2) -> tuple[int, int]:
    """(metal index, ligand index) of a `metalc`, with p = (resname,
    number of atoms in the residue). The metal is the one-atom ion that is not a
    water (a mmCIF HOH also has a single atom). The water is NOT discarded here
    (F155): if it did not enter the system, `match_atom` does not find it and warns."""
    if p1[1] == 1 and p1[0] not in WATERS:
        return 0, 1
    return 1, 0


#: waters of a bonded site (ZAFF centre 6, MCPB water): they are not called WAT
SITE_WATERS = ("WT1",)


def compatible_residue(resname_cif: str, resname_prmtop: str) -> bool:
    """If the `metalc` ligand is a water, the matched atom has to belong to
    a water: if assemble removed it (F58) and a ligand O landed in its place,
    Zn-O(ligand) is not measured under the water's label (review of F155)."""
    if resname_cif not in WATERS:
        return True
    return resname_prmtop in WATERS or resname_prmtop in SITE_WATERS


def prmtop_residue(ordinal: int, resnames_complex: list,
                   resnames_prmtop: list) -> int | None:
    """prmtop residue index of residue `ordinal` of complex.pdb. For
    everything but water it is the same ordinal (tleap keeps the order). The
    crystal waters are not (F155): tleap puts the addions ions between the solute
    and them, so the k-th water of complex.pdb is the k-th of the prmtop
    (the box waters are added afterwards)."""
    if resnames_complex[ordinal] not in WATERS:
        return ordinal
    k = sum(1 for r in resnames_complex[:ordinal] if r in WATERS)
    waters = [i for i, r in enumerate(resnames_prmtop) if r in WATERS]
    return waters[k] if k < len(waters) else None


def ntwprt_of(md_in: Path) -> int | None:
    m = re.search(r"ntwprt\s*=\s*(\d+)", md_in.read_text())
    return int(m.group(1)) if m else None


def read_complex(pdb: Path):
    """Atoms of complex.pdb (crystal frame; tleap later translates/rotates when
    solvating) with the residue ordinal, which is the prmtop residue index
    (tleap keeps the order of the PDB residues)."""
    atoms, prev_key, ordinal = [], None, -1
    for line in pdb.read_text().splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        key = (line[21], line[22:27], line[17:20])
        if key != prev_key:
            ordinal += 1
            prev_key = key
        name = line[12:16].strip()
        elem = line[76:78].strip()   # "" if missing: element_matches resolves it
        atoms.append((ordinal, name, elem.upper(), float(line[30:38]),
                      float(line[38:46]), float(line[46:54]), key[2]))
    return atoms


def element_matches(elem_col: str, name: str, element: str) -> bool:
    """Whether the complex.pdb atom is of the mmCIF `element`. The element
    column rules; if it is missing (the metal of the MCPB site, F185), the atom
    name has to start with the symbol: with the first letter alone, a CU
    passed as C and was never matched. The distance (TOL) breaks ties."""
    element = element.upper()
    if elem_col.strip():
        return elem_col.strip().upper() == element
    return re.sub(r"[^A-Za-z]", "", name).upper().startswith(element)


def require_pairs(pairs, warnings) -> None:
    """With no pair measured there is no result: abort with rc != 0 (F185; it
    used to exit with rc = 0 and the queue took it as good)."""
    if not pairs:
        raise SystemExit("no metal-ligand pairs in the topology ("
                         f"{len(warnings)} unmatched metalc): nothing measured")


def match_atom(atoms, parm, pos, element):
    """Index (0-based) in the prmtop of the complex.pdb atom with that element
    within TOL of `pos` (crystal coordinates), or None."""
    best, dmin = None, TOL
    for (ordinal, name, elem, x, y, z, _rn) in atoms:
        if not element_matches(elem, name, element):
            continue
        d = ((x - pos.x) ** 2 + (y - pos.y) ** 2 + (z - pos.z) ** 2) ** 0.5
        if d <= dmin:
            best, dmin = (ordinal, name), d
    if best is None:
        return None
    names_c = {}
    for (ordinal, _n, _e, _x, _y, _z, rn) in atoms:
        names_c.setdefault(ordinal, rn.strip())
    ir = prmtop_residue(best[0], [names_c[i] for i in sorted(names_c)],
                        [r.name for r in parm.residues])
    if ir is None:
        return None
    res = parm.residues[ir]
    for at in res.atoms:
        if at.name == best[1]:
            return at.idx
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system")
    ap.add_argument("cif")
    ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args()
    import gemmi
    import parmed as pmd
    s = Path(a.system).resolve()
    out = s / "analysis" / "metal"
    out.mkdir(parents=True, exist_ok=True)
    parm = pmd.load_file(str(s / "SYS.prmtop"))
    atoms = read_complex(s / "complex.pdb")
    ntwprt = ntwprt_of(s / "md.in")
    st = gemmi.read_structure(a.cif)
    st.setup_entities()
    pairs, warnings = [], []
    for c in st.connections:
        if c.type != gemmi.ConnectionType.MetalC:
            continue
        cra1 = st[0].find_cra(c.partner1)
        cra2 = st[0].find_cra(c.partner2)
        if cra1.atom is None or cra2.atom is None:
            continue
        # the metal is the one-atom ion; a ligand water is measured if it
        # entered the system (--keep-waters, ZAFF's WT1; F155)
        cras = (cra1, cra2)
        i_m, i_l = metalc_pair((cra1.residue.name, len(cra1.residue)),
                               (cra2.residue.name, len(cra2.residue)))
        met, lig = cras[i_m], cras[i_l]
        im = match_atom(atoms, parm, met.atom.pos, met.atom.element.name)
        il = match_atom(atoms, parm, lig.atom.pos, lig.atom.element.name)
        label = (f"{met.residue.name}{met.chain.name}{met.residue.seqid.num}-"
                 f"{lig.residue.name}{lig.chain.name}{lig.residue.seqid.num}"
                 f"@{lig.atom.name}")
        if il is not None and not compatible_residue(
                lig.residue.name, parm.atoms[il].residue.name):
            print(f"# {label}: in its place there is "
                  f"{parm.atoms[il].residue.name}@{parm.atoms[il].name}, not a "
                  "water (assemble removed it, F58): not measured")
            continue
        if im is None or il is None:
            warnings.append(f"# {label}: not in the topology (discarded chain?)")
            print(warnings[-1])
            continue
        if ntwprt and (im >= ntwprt or il >= ntwprt):
            print(f"# {label}: beyond ntwprt={ntwprt}, not in the .nc")
            continue
        top = (f"[prmtop {parm.atoms[im].residue.name}{parm.atoms[im].residue.idx + 1}"
               f"@{parm.atoms[im].name}-{parm.atoms[il].residue.name}"
               f"{parm.atoms[il].residue.idx + 1}@{parm.atoms[il].name}]")
        res_l = parm.atoms[il].residue
        nh = carboxylate_sibling(res_l.name, parm.atoms[il].name,
                                 [x.name for x in res_l.atoms])
        ih = next((x.idx for x in res_l.atoms if x.name == nh), None) if nh else None
        if ih is not None and ntwprt and ih >= ntwprt:
            ih = None
        pairs.append((f"{label} {top}", im + 1, il + 1,
                      c.reported_distance, (nh, ih + 1) if ih is not None else None))
    require_pairs(pairs, warnings)
    reps = sorted(p for p in s.glob("rep*") if p.is_dir())
    lines = [f"parm {s / 'SYS.prmtop'}"]
    if ntwprt:
        lines.append(f"parmstrip !@1-{ntwprt}")
    for r in reps:
        trs = sorted(r.glob("md.0*.nc")) or sorted(r.glob("md.nc"))
        if not trs:
            continue
        lines.append("clear trajin")
        for t in trs:
            lines.append(f"trajin {t} 1 last {a.stride}")
        for k, (_e, i, j, _d, h) in enumerate(pairs):
            # unique name per replica: with plain 'd{k}' the 2nd replica clashes
            # with the 1st ("DataSet already present") and its .dat comes out empty
            lines.append(f"distance d{k}_{r.name} @{i} @{j} out "
                         f"{out / ('dist_' + r.name + '.dat')}")
            if h:
                lines.append(f"distance d{k}h_{r.name} @{i} @{h[1]} out "
                             f"{out / ('dist_' + r.name + '.dat')}")
        lines.append("run")
        lines.append("clear actions")
    lines.append("quit")
    (out / "metal.in").write_text("\n".join(lines) + "\n")
    with open(out / "metal.log", "w") as fh:
        rc = subprocess.run(["cpptraj", "-i", str(out / "metal.in")],
                            stdout=fh, stderr=subprocess.STDOUT,
                            check=False).returncode
    log = (out / "metal.log").read_text()
    if rc != 0 or "Error" in log:
        raise SystemExit(f"cpptraj failed (rc={rc}); see {out / 'metal.log'}")
    res = [(f"# {s.name}: metal-ligand distances (A), 'metalc' pairs of "
            f"{Path(a.cif).name}; stride {a.stride}"),
           "# pair | crystal | per replica: mean +- SD [min, max] (n frames)"]
    # if the crystal declares BOTH O of the same carboxylate (bidentate), the
    # min of each row is the same series and does not measure the loss of one of them
    pairs_o = {(i, j) for (_e, i, j, _d, _h) in pairs}
    # .dat columns in the order the distances were declared
    cols, c = [], 1
    for (_e, _i, _j, _d, h) in pairs:
        cols.append((c, c + 1 if h else None))
        c += 2 if h else 1
    for k, (e, i_met, _j, d0, h) in enumerate(pairs):
        series = {"": [], "h": [], "min": []}
        parts = {"": [], "h": [], "min": []}
        for r in reps:
            f = out / f"dist_{r.name}.dat"
            if not f.exists():
                continue
            rows = [line.split() for line in f.read_text().splitlines()
                    if line.strip() and not line.startswith("#")]
            ca, cb = cols[k]
            series[""] = [float(x[ca]) for x in rows]
            if cb:
                series["h"] = [float(x[cb]) for x in rows]
                series["min"] = [min(p, q) for p, q in zip(series[""], series["h"])]
            for key, vals in series.items():
                if len(vals) > 1:
                    parts[key].append(
                        f"{r.name} {statistics.mean(vals):.2f}+-"
                        f"{statistics.stdev(vals):.2f} [{min(vals):.2f},"
                        f"{max(vals):.2f}] (n={len(vals)})")
        res.append(f"{e} | {d0:.2f} | " + "; ".join(parts[""]))
        if h:
            note = ""
            res_top = e.split("[prmtop", 1)[-1].split("-", 1)[-1][:3]
            if (i_met, h[1]) in pairs_o:
                note = (" [bidentate in the crystal: the min does not measure the loss "
                        "of one O; look at the two raw rows]")
            elif res_top in PROTONATED:
                note = " [protonated carboxyl: the two O are not equivalent]"
            res.append(f"  sibling @{h[0]} | - | " + "; ".join(parts["h"]))
            res.append(f"  min(@{e.split('@')[1].split()[0]},@{h[0]}){note} | - | "
                       + "; ".join(parts["min"]))
    (out / "resumen.txt").write_text("\n".join(res) + "\n")
    print("\n".join(res))


if __name__ == "__main__":
    main()
