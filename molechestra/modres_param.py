"""modres_param.py - parameterise a modified amino acid (level B).

THE RECIPE (the standard AMBER one for a non-standard residue, with ABCG2
instead of RESP so as not to depend on Gaussian)
-----------------------------------------------------------------------------
1. The residue is taken FROM THE CRYSTAL and given ACE/NME caps built with the
   atoms of the previous residue (CA, C, O) and of the next one (N, CA): the
   geometry of the junction is the real one, not an invented one.
2. The chemistry comes from the `_chem_comp_bond` of the mmCIF (CCD bond orders)
   + the valence rules of ccd.py + the protonation VARIANT of the catalogue
   (modres.py), which is where the literature lives. If the resulting charge is
   not the one the variant says, it aborts: it means the CCD carries a different
   chemistry from the one the catalogue assumes.
3. antechamber with the charge model of the run (ABCG2 by default) over the
   capped molecule, GAFF2 types.
4. BACKBONE WITH ff14SB: N, H, CA, HA, C, O are moved to the ff14SB types
   (N, H, CX, H1, C, O) and to the CHARGES of the parent amino acid in ff14SB
   (read from the AmberTools .lib, not from a copied table). That way the
   phi/psi of the modified residue uses the same backbone torsions as the rest
   of the protein. The difference with the integer charge is spread over the
   side chain and reported.
5. parmchk2 fills in what is missing. **AND IT IS FILTERED**: parmchk2 also
   writes the pure ff14SB terms (C-N, C-CX-N...) with GAFF2 values, and a frcmod
   loaded after ff14SB would OVERWRITE THEM FOR THE WHOLE PROTEIN without
   anything failing (measured: C-N 317 kcal/mol 1.397 A of GAFF2 against
   490 kcal/mol 1.335 A of the ff14SB peptide bond). Only the terms that have at
   least one GAFF type (lower case) are kept.
6. tleap: loadmol2 + head/tail/connect + restype protein -> .lib.
7. It is saved in the library (<library>/residues/<KEY>/) and reused.

Caveat to declare in methods: a GAFF2 side chain + an ff14SB backbone is the
usual practice for non-standard residues, but it is NOT a parameter set fitted
jointly like those of phosaa or xFPchromophores.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import modres, mol2io, pdbio, reskey
from .defaults import default, value
from .errors import StageError
from .shell import copy_file

LOG = logging.getLogger("molechestra")

#: cap names (CHARMM style, so as not to clash with CCD names)
ACE = ("CAY", "CY", "OY")      # CH3 (= previous CA), C, O
NME = ("NT", "CAT")            # N (= next N), CH3 (= next CA)
CAPS = set(ACE) | set(NME)

#: ff14SB types of the backbone and of the caps.
#: The cap methyls ARE the CA of the real neighbour, which in ff14SB is CX (not
#: CT): with CT, parmchk2 generated 'CT-C-ns' and tleap then looked for
#: 'CX-C-ns' and aborted (uncovered by the MIO of 3CZO, 2026-09-26).
BACKBONE_TYPE = {"N": "N", "H": "H", "CA": "CX", "HA": "H1", "HA2": "H1",
                  "HA3": "H1", "C": "C", "O": "O"}
CAP_TYPE = {"CAY": "CX", "CY": "C", "OY": "O", "NT": "N", "CAT": "CX"}

#: above this, the charge correction spread over the side chain is no longer
#: "rounding": it is warned about
LARGE_CORRECTION = 0.30

#: recipe version. It goes into the library key: if the recipe changes, what was
#: saved with the previous one is NOT reused.
#:   1 (2026-09-26) first version
#:   2 (2026-09-26) cap methyls typed CX/H1 (the real CA of the neighbour)
#:   3 (2026-09-26) covalent adducts; charges on the crystal geometry for the
#:                  large molecules (see SQM_SIN_OPTIMIZAR)
RECIPE = 3

#: From this number of atoms on, the charges are computed on the CRYSTAL
#: geometry (sqm with maxcyc=0) instead of optimising in the gas phase.
#:
#: Why: antechamber optimises the geometry in the GAS PHASE before computing the
#: charges. For a small molecule it makes no difference, but in a large
#: polyanionic cofactor -a FAD has two phosphates- the optimisation in vacuum
#: folds the phosphates onto the rest of the molecule looking for intramolecular
#: hydrogen bonds that do NOT exist in the protein, and the charges come out of
#: that artificial conformation. The crystal geometry is the one the molecule
#: has in the protein, which is where it is going to be used.
#: Besides: measured on the His-FAD adduct of 1VAO (111 atoms), the optimisation
#: had not finished after 25 minutes and the single point takes 4 SECONDS.
#: Either of the two can be forced with --modres-sqm-maxcyc.
SQM_UNOPTIMISED = 90

#: sqm options for the single point on the input geometry
SQM_SINGLE_POINT = ("maxcyc=0, qm_theory='AM1', scfconv=1.d-10, "
                   "ndiis_attempts=700")

#: parmchk2 penalty above which a parameter is a weak analogy and is worth a
#: look. ONE source for the two paths (F454): the ligand that comes from SMILES
#: uses the same number, through `s06_param._high_penalty()`.
HIGH_PENALTY = value("parmchk2_penalty")


@dataclass
class Built:
    """Residue (+ caps) with H, ready to be written as a mol2."""
    heavy: list          # [{"name","element","x","y","z","tapa": bool}]
    bonds: list          # [{"a1","a2","order"}] between heavy atoms
    hydrogens: list       # [{"name","element","x","y","z","padre","tapa"}]
    charge: int             # net charge of the capped molecule (= that of the residue)
    #: BIcovalent adduct (F78): the second piece merged into this molecule.
    #: {"unidad", "nombres": {name_in_the_molecule: real_name}, "carga",
    #:  "atomo", "atomo_a", "padre"}. None in the usual case.
    second: dict | None = None


# --------------------------------------------------------------------------- #
# Construction                                                                  #
# --------------------------------------------------------------------------- #
def neighbours_of(protein_atoms: list, key: tuple):
    """(atoms of the residue, of the previous one, of the next one) in the same
    chain."""
    residues: dict = {}
    order: list = []
    for a in protein_atoms:
        k = pdbio.residue_key(a)
        if k not in residues:
            residues[k] = []
            order.append(k)
        residues[k].append(a)
    if key not in residues:
        raise StageError(f"[modres] I cannot find the residue {key} in the "
                         "protein.")
    i = order.index(key)
    prev = residues[order[i - 1]] if i > 0 and order[i - 1][0] == key[0] \
        else None
    nxt = residues[order[i + 1]] if (i + 1 < len(order)
                                     and order[i + 1][0] == key[0]) else None
    return residues[key], prev, nxt


def _atom(atom_list, name):
    for a in atom_list or []:
        if a.name == name:
            return a
    return None


#: prefix of the substitute atoms (see `build(substituents=)`): no atom of
#: the CCD or of the caps starts like this
SUBSTITUTE_PREFIX = "ZZ"


def build(res_atoms: list, prev: list | None, nxt: list | None,
              bonds: list, *, head: str | None, tail: str | None,
              variant: modres.Variant | None, label: str,
              substituents: list | tuple = ()) -> Built:
    """Crystal residue + caps + H according to the rules and the variant.

    `substituents` [{"atomo", "element", "x", "y", "z"}]: bonds to ANOTHER
    unit (the junction of a bicovalent adduct, F125). A substitute atom is added
    with the real element of the neighbour, at its crystal position, bound to
    `atomo`; the tautomer is rearranged if needed (as in F43) and the
    protonation rules see the SUBSTITUTED atom: the H the bond replaces is not
    put in, the charge is that of the bound species and the H around it are
    oriented with the neighbour present. Afterwards the substitute and its H are
    removed: they are not part of the piece."""
    from . import ccd

    heavy_atoms = [{"name": a.name, "element": (a.element or a.name[:1]).strip(),
                "x": a.x, "y": a.y, "z": a.z, "tapa": False}
               for a in res_atoms if (a.element or "").upper() != "H"]
    names = {p["name"] for p in heavy_atoms}
    clash = names & CAPS
    if clash:
        raise StageError(f"[modres] {label}: the residue already has atoms "
                         f"called {sorted(clash)}, which are those of the "
                         "caps.")
    bonds_list = [dict(b) for b in bonds
               if b["a1"] in names and b["a2"] in names]
    substitutes = []
    for i, s in enumerate(substituents, 1):
        if s["atomo"] not in names:
            raise StageError(f"[modres] {label}: the bond to the other unit "
                             f"starts at {s['atomo']}, which is not in the "
                             "piece.")
        sub_name = f"{SUBSTITUTE_PREFIX}{i}"
        substitutes.append(sub_name)
        heavy_atoms.append({"name": sub_name, "element": s["element"], "x": s["x"],
                        "y": s["y"], "z": s["z"], "tapa": False})
        bonds_list.append({"a1": s["atomo"], "a2": sub_name, "order": 1})
    if substitutes:
        from . import covalent
        plain = [{"name": p["name"], "element": p["element"]}
                 for p in heavy_atoms]
        # F433: a bond that ADDS ACROSS a double bond saturates it, and that is
        # declared by the catalogue entry (`satura`), never deduced
        bonds_list = covalent.saturate(
            plain, bonds_list,
            [(s["atomo"], n) for s in substituents
             for n in (s.get("satura") or ())])
        bonds_list = covalent.shift_tautomer(
            plain, bonds_list, [s["atomo"] for s in substituents])

    if head:
        c_prev, o_prev, ca_prev = (_atom(prev, "C"), _atom(prev, "O"),
                                   _atom(prev, "CA"))
        if not (c_prev and o_prev and ca_prev):
            raise StageError(
                f"[modres] {label} is at the N end of the chain (or the "
                f"previous residue is incomplete): it cannot be capped with "
                f"ACE. A terminal modified residue is not supported; way out: "
                f"--modres-revert.")
        for sub_name, at, elem in (("CAY", ca_prev, "C"), ("CY", c_prev, "C"),
                            ("OY", o_prev, "O")):
            heavy_atoms.append({"name": sub_name, "element": elem, "x": at.x, "y": at.y,
                            "z": at.z, "tapa": True})
        bonds_list += [{"a1": "CAY", "a2": "CY", "order": 1},
                    {"a1": "CY", "a2": "OY", "order": 2},
                    {"a1": "CY", "a2": head, "order": 1}]
    if tail:
        n_next, ca_next = _atom(nxt, "N"), _atom(nxt, "CA")
        if not (n_next and ca_next):
            raise StageError(
                f"[modres] {label} is at the C end of the chain (or the "
                f"next residue has no N/CA): it cannot be capped with NME. "
                f"Way out: --modres-revert.")
        for sub_name, at, elem in (("NT", n_next, "N"), ("CAT", ca_next, "C")):
            heavy_atoms.append({"name": sub_name, "element": elem, "x": at.x, "y": at.y,
                            "z": at.z, "tapa": True})
        bonds_list += [{"a1": tail, "a2": "NT", "order": 1},
                    {"a1": "NT", "a2": "CAT", "order": 1}]

    info, charge = ccd.protonation_from_bonds(heavy_atoms, bonds_list)
    for atom, nh, q in (variant.changes if variant else ()):
        if atom not in info:
            raise StageError(f"[modres] {label}: the variant "
                             f"'{variant.name}' touches the atom {atom}, "
                             f"which is not in the residue.")
        charge += q - info[atom]["charge"]
        info[atom] = {"nH": nh, "charge": q}
    if variant and variant.charge is not None and charge != variant.charge:
        raise StageError(
            f"[modres] {label}: with the variant '{variant.name}' the "
            f"charge comes out {charge:+d} and the catalogue expects "
            f"{variant.charge:+d}. The CCD of this entry describes a different "
            f"chemistry from the one the catalogue assumes: check the bond "
            f"orders before going on.")

    mol, _idx = _rdkit(heavy_atoms, bonds_list, info, label)
    from rdkit import Chem
    with_h = Chem.AddHs(mol, addCoords=True)
    conf = with_h.GetConformer()
    names_by_idx = [p["name"] for p in heavy_atoms]
    is_cap = {p["name"]: p["tapa"] for p in heavy_atoms}
    hydrogens_out, n_side, count = [], 0, {}
    for at in with_h.GetAtoms():
        if at.GetAtomicNum() != 1:
            continue
        parent = names_by_idx[at.GetNeighbors()[0].GetIdx()]
        if parent in substitutes:
            continue
        count[parent] = count.get(parent, 0) + 1
        if is_cap[parent]:
            base = {"CAY": "HY", "NT": "HNT", "CAT": "HT"}[parent]
            name = base if parent == "NT" else f"{base}{count[parent]}"
        elif parent == head == "N" and count[parent] == 1:
            name = "H"
        elif parent == "CA":
            name = "HA" if count[parent] == 1 else f"HA{count[parent] + 1}"
        else:
            n_side += 1
            name = f"H{n_side:02d}" if n_side < 100 else f"H{n_side}"
        pos = conf.GetAtomPosition(at.GetIdx())
        hydrogens_out.append({"name": name, "element": "H", "x": pos.x,
                           "y": pos.y, "z": pos.z, "padre": parent,
                           "tapa": is_cap[parent]})
    _rename_glycine_ha(hydrogens_out)
    if substitutes:
        excluded = set(substitutes)
        charge -= sum(info[n]["charge"] for n in substitutes)
        heavy_atoms = [p for p in heavy_atoms if p["name"] not in excluded]
        bonds_list = [b for b in bonds_list if not ({b["a1"], b["a2"]} & excluded)]
    return Built(heavy_atoms, bonds_list, hydrogens_out, charge)


#: suffix of the names of the SECOND piece inside the joint molecule: the two
#: residues have N, CA, C, O, CB and caps with the same names. It goes at the
#: end so that the name still starts with the element (resp deduces it from
#: there) and no CCD atom ends in Q.
SUFFIX_B = "Q"


def _drop_h(c: Built, atom: str, label: str) -> None:
    hs = [h for h in c.hydrogens if h["padre"] == atom and not h["tapa"]]
    if len(hs) != 1:
        raise StageError(
            f"[modres] {label}: the {atom} that makes the covalent bond "
            f"has {len(hs)} H and 1 was expected (the one the bond replaces). "
            "The chemistry of the CCD is not the one expected for this "
            "linkage: the bond is not invented.")
    c.hydrogens.remove(hs[0])


def merge(a: Built, b: Built, atom_a: str, atom_b: str, *,
             unit_b: str, drop_h: bool = True) -> Built:
    """Parameterisation molecule of a BIcovalent adduct (F78).

    `a` is the residue1+cofactor adduct and `b` the second residue, each capped
    with its real neighbours. With `drop_h` the H that the bond replaces is
    removed at each end (the one on the C6 of the flavin and the HG of the Cys);
    without it, the pieces already come built with the bond in place
    (`build(substituents=)`, F125). Piece B is renamed with the suffix
    SUFFIX_B and they are joined through `atom_a`-`atom_b`. That way
    antechamber, RESP and parmchk2 see the junction as one more bond of the
    molecule. `second` records how to get back to the real names of B."""
    import copy
    a, b = copy.deepcopy(a), copy.deepcopy(b)
    if drop_h:
        _drop_h(a, atom_a, f"piece 1 ({atom_a})")
        _drop_h(b, atom_b, f"piece 2 ({unit_b}, {atom_b})")
    used = {x["name"] for x in a.heavy + a.hydrogens}
    b_rename = {}
    for x in b.heavy + b.hydrogens:
        n = x["name"]
        new = (n if len(n) < 4 else n[:3]) + SUFFIX_B
        if new in used or new in b_rename.values():
            raise StageError(f"[modres] {unit_b}: the name {n} -> {new} "
                             "clashes with another atom of the joint molecule.")
        b_rename[n] = new
    heavy_ab = a.heavy + [dict(x, name=b_rename[x["name"]]) for x in b.heavy]
    hs = a.hydrogens + [dict(h, name=b_rename[h["name"]], padre=b_rename[h["padre"]])
                         for h in b.hydrogens]
    bonds_ab = a.bonds + [dict(e, a1=b_rename[e["a1"]], a2=b_rename[e["a2"]])
                       for e in b.bonds]
    bonds_ab.append({"a1": atom_a, "a2": b_rename[atom_b], "order": 1})
    return Built(heavy_ab, bonds_ab, hs, a.charge + b.charge,
                      second={"unidad": unit_b,
                               "nombres": {v: k for k, v in b_rename.items()},
                               "carga": b.charge, "atomo": b_rename[atom_b],
                               "atomo_a": atom_a})


def plan_crossings(plan: dict, second_seg: dict | None) -> list[tuple[str, str]]:
    """The cofactor-protein bonds of the parameterisation molecule, as
    (cofactor atom, residue atom) with the names of the molecule: those merged
    into the unit and, in a bicovalent adduct, the second one."""
    cov = plan.get("covalente") or {}
    out = [(e["atom_cof"], e["atom_res"]) for e in cov.get("enlaces", ())]
    if second_seg:
        out.append((second_seg["atomo_a"], second_seg["atomo"]))
    return out


def uncorrected_impropers(plan: dict, dest: dict,
                           dest_b: dict | None) -> list[str]:
    """`ca-ca-ca-X` impropers of a cofactor-protein junction that still carry
    the generic parmchk2 analogy in an entry REUSED from the library
    (parameterised before F126). It only reads the files: it does not fix
    anything."""
    cov = plan.get("covalente") or {}
    if not cov:
        return []
    try:
        types_a = {a["name"]: a["type"] for a in read_mol2(dest[".mol2"])[0]}
        types_b = ({a["name"]: a["type"]
                    for a in read_mol2(dest_b[".mol2"])[0]}
                   if dest_b else {})
        frcmod = dest[".frcmod"].read_text(encoding="utf-8",
                                              errors="replace")
    except (OSError, ValueError, KeyError, IndexError):
        return []
    pairs = [(types_a.get(e["atom_cof"]), types_a.get(e["atom_res"]))
             for e in cov.get("enlaces", ())]
    seg = cov.get("segundo")
    if seg:
        pairs.append((types_a.get(seg["atom_cof"]),
                      types_b.get(seg["atom_res"])))
    targets = {f"ca-ca-ca-{y}" for x, y in pairs if x == "ca" and y}
    bad, section = [], None
    for line in frcmod.splitlines():
        word = line.strip().split()[0] if line.strip() else ""
        if word in SECTIONS:
            section = word
            continue
        if section != "IMPROPER":
            continue
        for o in targets:
            if (line.replace(" ", "").startswith(o.replace(" ", ""))
                    and "X -X -cc-X" in line):
                bad.append(o)
    return bad


#: reference improper for a substituent on an aromatic carbon. In gaff2.dat
#: (IMPROPER section) all the explicit substituents ca-ca-ca-{c2,c3,f,cl,br,i}
#: have the same value; the value is READ from there.
REFERENCE_IMPROPER = "ca-ca-ca-c3"


def aromatic_substituent_improper(frcmod: str, type_b: str, dat: str,
                                    dat_name: str) -> tuple[str, str | None]:
    """The improper of the aromatic C that receives the second bond (F78).

    gaff2.dat has no `ca-ca-ca-ss`: parmchk2 falls back on the generic X-X-cc-X
    (10.5 kcal/mol, penalty 41.9) and the S ends up ~10 times stiffer out of
    plane than any other substituent of the ring. It is replaced by the
    parameters of IMPROPIO_REFERENCIA read from `dat` (project decision,
    2026-10-13). Returns (frcmod, note), with note=None if there was nothing to
    touch."""
    ref = None
    for line in dat.splitlines():
        if line.replace(" ", "").startswith(REFERENCE_IMPROPER.replace(" ", "")):
            p = line[len(REFERENCE_IMPROPER):].split()
            try:
                ref = (float(p[0]), float(p[1]), float(p[2]))
                break
            except (IndexError, ValueError):
                continue
    target = f"ca-ca-ca-{type_b}"
    lines = frcmod.splitlines(keepends=True)
    # ONLY in the IMPROPER section: in DIHE there is a proper dihedral with the
    # same name (the torsion of the ring towards the S) that is left alone
    idx, section = [], None
    for i, x in enumerate(lines):
        word = x.strip().split()[0] if x.strip() else ""
        if word in SECTIONS:
            section = word
        elif (section == "IMPROPER"
              and x.replace(" ", "").startswith(target.replace(" ", ""))):
            idx.append(i)
    if not idx:
        return frcmod, None
    if ref is None:
        raise StageError(
            f"[param] I cannot find {REFERENCE_IMPROPER} in {dat_name}: it "
            f"is the reference for the improper {target} of the second bond "
            f"(F78).")
    k, phase, per = ref
    note = None
    for i in idx:
        old = lines[i].split()
        lines[i] = (f"{target:<14}{k:10.1f}{phase:15.1f}{per:14.1f}          "
                     f"Same as {REFERENCE_IMPROPER} in {dat_name} (aromatic "
                     f"substituent; molechestra F78, was {old[1]} by analogy)\n")
        note = (f"improper {target}: {old[1]} (generic parmchk2 analogy) "
                f"-> {k} kcal/mol, from {REFERENCE_IMPROPER} in "
                f"{dat_name}")
    return "".join(lines), note


def charges_per_segment(atoms: list, segments: list) -> list[float]:
    """Charges of the BACKUP level (ABCG2/AM1-BCC) brought over to the recipe.

    Each segment {"nombres", "esq", "carga"} is a residue: its backbone is moved
    to the ff14SB charges and the difference with its INTEGER charge is spread
    over its side chain, with the final rounding on the most charged side chain
    atom. A normal residue is one segment; a bicovalent adduct, two (each tleap
    unit has to have an integer charge). Returns the correction of each one."""
    corrections = []
    for s in segments:
        residue = [x for x in atoms if x["name"] in s["nombres"]]
        backbone = s.get("esq") or {}
        for x in residue:
            if x["name"] in backbone:
                x["charge"] = backbone[x["name"]]
        lateral = [x for x in residue if x["name"] not in backbone]
        correction = s["carga"] - sum(x["charge"] for x in residue)
        if lateral:
            d = correction / len(lateral)
            for x in lateral:
                x["charge"] += d
            remainder = s["carga"] - round(sum(x["charge"] for x in residue), 6)
            if abs(remainder) > 0:
                max(lateral, key=lambda x: abs(x["charge"]))["charge"] += remainder
        corrections.append(correction)
    return corrections


def _rename_glycine_ha(hs: list) -> None:
    """A CA with two H (Gly derivatives) carries HA2/HA3, as in ff14SB."""
    on_ca = [h for h in hs if h["padre"] == "CA" and not h["tapa"]]
    if len(on_ca) == 2:
        on_ca[0]["name"], on_ca[1]["name"] = "HA2", "HA3"


def _rdkit(heavy_atoms, bonds_list, info, label):
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    rw = Chem.RWMol()
    idx = {}
    for p in heavy_atoms:
        at = Chem.Atom(p["element"].strip().capitalize())
        at.SetNoImplicit(True)
        at.SetFormalCharge(info[p["name"]]["charge"])
        at.SetNumExplicitHs(info[p["name"]]["nH"])
        idx[p["name"]] = rw.AddAtom(at)
    order = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
             3: Chem.BondType.TRIPLE}
    for b in bonds_list:
        rw.AddBond(idx[b["a1"]], idx[b["a2"]],
                   order.get(b["order"], Chem.BondType.SINGLE))
    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, p in enumerate(heavy_atoms):
        conf.SetAtomPosition(i, Point3D(float(p["x"]), float(p["y"]),
                                        float(p["z"])))
    mol.AddConformer(conf, assignId=True)
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:  # noqa: BLE001
        raise StageError(f"[modres] {label}: the connectivity of the "
                         f"dictionary does not give a valid molecule ({e}).")
    return mol, idx


def mol2_elemental(c: Built, resname: str) -> str:
    """mol2 with the bond orders and only the element as the type (input for
    antechamber -j 5)."""
    from . import ccd
    h_bonds = [{"a1": h["padre"], "a2": h["name"], "order": 1}
               for h in c.hydrogens]
    return ccd.mol2_from_component(c.heavy, c.bonds, resname=resname,
                                   hydrogens=c.hydrogens, h_bonds=h_bonds)


# --------------------------------------------------------------------------- #
# Tripos mol2: minimal reading/writing                                         #
# --------------------------------------------------------------------------- #
# they live in mol2io; the long-standing names are kept for compatibility
read_mol2 = mol2io.read
write_mol2 = mol2io.write


# --------------------------------------------------------------------------- #
# ff14SB backbone charges                                                      #
# --------------------------------------------------------------------------- #
def lib_charges(lib_path: Path, unit: str) -> dict[str, float]:
    """{atom: charge} of a unit of an AMBER .lib/.off."""
    text = Path(lib_path).read_text(encoding="utf-8", errors="replace")
    m = re.search(rf'!entry\.{re.escape(unit)}\.unit\.atoms table.*?\n(.*?)'
                  r'!entry', text, re.DOTALL)
    if not m:
        return {}
    out = {}
    for line in m.group(1).strip().splitlines():
        f = line.split()
        if len(f) >= 8:
            out[f[0].strip('"')] = float(f[7])
    return out


#: the AMBER .lib does not have a unit for every name a PDB carries: there is no
#: 'HIS' (they are HID/HIE/HIP) and no 'CYM'. For the BACKBONE charges
#: (N, H, CA, HA, C, O), which is the only thing read from here, any variant of
#: the same amino acid will do.
LIB_EQUIV = {"HIS": "HID", "CYM": "CYS", "CYX": "CYS", "ASH": "ASP",
             "GLH": "GLU", "LYN": "LYS"}


def backbone_charges(parent: str, protein_ff: str) -> dict[str, float]:
    """Charges of N/H/CA/HA/C/O of the parent amino acid in the protein force
    field, read from the AmberTools .lib ($AMBERHOME)."""
    import os
    home = os.environ.get("AMBERHOME")
    if not home:
        raise StageError("[modres] AMBERHOME is not defined: it is needed to "
                         "read the ff14SB backbone charges.")
    lib = "amino19.lib" if (protein_ff or "").lower() == "ff19sb" \
        else "amino12.lib"
    lib_file = Path(home) / "dat" / "leap" / "lib" / lib
    for name in (parent, LIB_EQUIV.get(parent), "ALA"):
        if not name:
            continue
        all_charges = lib_charges(lib_file, name)
        if all_charges:
            if name != parent:
                level = (LOG.info if LIB_EQUIV.get(parent) == name
                         else LOG.warning)
                level("param: %s is not a unit of %s; the backbone charges are "
                      "taken from %s (the N-CA-C-O is practically the same in "
                      "any amino acid).", parent, lib, name)
            return {k: v for k, v in all_charges.items() if k in BACKBONE_TYPE}
    raise StageError(f"[modres] I cannot find the unit {parent} in {lib_file}.")


# --------------------------------------------------------------------------- #
# frcmod filter                                                                #
# --------------------------------------------------------------------------- #
SECTIONS = ("MASS", "BOND", "ANGLE", "DIHE", "IMPROPER", "NONBON")


def _line_types(section: str, line: str) -> list[str]:
    if section in ("MASS", "NONBON"):
        return [line[:2].strip()] if line.strip() else []
    n = {"BOND": 2, "ANGLE": 3, "DIHE": 4, "IMPROPER": 4}[section]
    type_field = line[:3 * n - 1]
    return [t.strip() for t in type_field.split("-")]


def filter_frcmod(text: str) -> tuple[str, dict]:
    """Keeps only the terms with at least one GAFF type (lower case).

    Returns (filtered_text, {"descartados": n, "attn": n, "penalidades":
    [(line, penalty)]})."""
    out, sec = [], None
    discarded, attn, penalties = 0, 0, []
    for line in text.splitlines():
        head_word = line.strip().upper()
        if head_word in SECTIONS:
            sec = head_word
            out.append(line)
            continue
        if sec is None or not line.strip():
            out.append(line)
            continue
        types = _line_types(sec, line)
        if types and not any(t and t[0].islower() for t in types):
            discarded += 1
            continue
        if "ATTN" in line:
            attn += 1
        m = re.search(r"penalty score=\s*([\d.]+)", line)
        if m and float(m.group(1)) >= HIGH_PENALTY:
            penalties.append((line.split("same as")[0].strip(),
                          float(m.group(1))))
        out.append(line)
    return "\n".join(out) + "\n", {"descartados": discarded, "attn": attn,
                                   "penalidades": penalties}


# --------------------------------------------------------------------------- #
# Library                                                                      #
# --------------------------------------------------------------------------- #
def library_key(unit: str, variant: str, charge: int, ff_token: str,
                     protein_ff: str, c: Built, sqm: str = "") -> str:
    """Identity of the residue: code + variant + charge + ff + fingerprint of
    the connectivity (names and bond orders; NOT the coordinates, which change
    from one crystal to another without changing the molecule)."""
    signature = sorted(f"{b['a1']}-{b['a2']}:{b['order']}" for b in c.bonds
                   if not ({b["a1"], b["a2"]} & CAPS))
    h = hashlib.sha256("|".join(signature).encode()).hexdigest()[:10]
    q = f"q{'m' if charge < 0 else 'p'}{abs(int(charge))}"
    return (f"{unit}-{variant}-{q}-{ff_token}-{protein_ff.lower()}-{h}"
            f"{('-' + sqm) if sqm else ''}-r{RECIPE}")


# --------------------------------------------------------------------------- #
# Accuracy levels of the charges                                               #
# --------------------------------------------------------------------------- #
#: From the most reliable to the backup. `param` uses the HIGHEST one it finds
#: already saved. If there is nothing, it computes the high one (RESP, the
#: default since 2026-09-28) unless --am1bcc or no Psi4, in which case it
#: computes the backup.
LEVELS = ("resp", "abcg2", "bcc")

LEVEL_DESC = {
    "resp": "two-stage RESP HF/6-31G(d), the ff14SB level",
    "abcg2": "AM1-BCC/ABCG2, a fast approximation to RESP",
    "bcc": "AM1-BCC, a fast approximation to RESP",
}


def level_order(charge_model: str, requested_model: str | None) -> list[str]:
    """Levels to try, from the most accurate to the backup.

    `charge_model` is the one `resolve_ligand_ff` resolved (the backup). If an
    explicit one was requested, ONLY that one is used: asking for a level and
    being given another one in silence is worse than failing.
    """
    if requested_model and requested_model != "auto":
        return [requested_model]
    order = [n for n in LEVELS if n == "resp"]
    if charge_model not in order:
        order.append(charge_model)
    return order


def key_parts(key: str) -> dict:
    """Takes a library key apart into its pieces.

    It is read FROM THE RIGHT because the variant can have hyphens ('tipo-I',
    'sulfinato'): the key ends in '-rN', before that there may be a geometry
    token and before that is the connectivity fingerprint, which is exactly 10
    hexadecimal characters.

        LLP-tipo-I-qm2-gaff2-abcg2-ff14sb-c9c590761e-r3
        CSD-sulfinato-qm1-gaff2-resp-ff14sb-c5c13aed7c-gsp-r3
    """
    pieces = key.split("-")
    out = {"key": key, "receta": None, "geom": "", "conectividad": None,
           "protein_ff": None, "nivel": None, "unidad": pieces[0]}
    if pieces and re.fullmatch(r"r\d+", pieces[-1]):
        out["receta"] = int(pieces.pop()[1:])
    if pieces and not re.fullmatch(r"[0-9a-f]{10}", pieces[-1]):
        out["geom"] = pieces.pop()
    if pieces and re.fullmatch(r"[0-9a-f]{10}", pieces[-1]):
        out["conectividad"] = pieces.pop()
    if pieces:
        out["protein_ff"] = pieces.pop()
    # what is left: unit-variant...-charge-ff[-model]
    if pieces and pieces[-1] in LEVELS:
        out["nivel"] = pieces.pop()
    elif pieces:
        out["nivel"] = "bcc"        # AM1-BCC carries no suffix (see ff_token)
    if pieces:
        out["ff"] = pieces.pop()
    for i, p in enumerate(pieces):
        if re.fullmatch(r"q[mp]\d+", p):
            out["carga"] = (-1 if p[1] == "m" else 1) * int(p[2:])
            out["variante"] = "-".join(pieces[1:i])
            break
    return out


def identity(key: str) -> tuple:
    """What makes two entries THE SAME residue at a different level: the same
    molecule (unit, variant, charge, connectivity), the same protein force field
    and the same recipe. Neither the charge level nor the geometry goes in."""
    p = key_parts(key)
    return (p.get("unidad"), p.get("variante"), p.get("carga"),
            p.get("conectividad"), p.get("protein_ff"), p.get("receta"))


def keys_per_level(unit: str, variant: str, charge: int, gaff: str,
                     protein_ff: str, c: Built, levels: list[str],
                     geom: dict[str, str]) -> list[tuple[str, str]]:
    """[(level, key)] in the order in which they have to be looked for.

    `geom` gives, per level, the geometry token: the same molecule computed on
    the crystal geometry and on a gas phase minimum is NOT the same entry (see
    F44), so they cannot share a key.
    """
    from .s06_param import ff_token
    return [(n, library_key(unit, variant, charge, ff_token(gaff, n),
                                 protein_ff, c, geom.get(n, "")))
            for n in levels]


#: residues molechestra parameterised that SHIP WITH THE PACKAGE. They are read-only:
#: they are reused but nothing is ever written there. The provenance, the recipe
#: and the published alternatives are in their README.md.
def published_dir() -> Path:
    from .paramcache import PUBLISHED
    return PUBLISHED / "residues"


def _residues_dir(args) -> Path | None:
    """Where what is parameterised on this machine is SAVED."""
    from .paramcache import ParamLibrary
    if getattr(args, "no_param_cache", False):
        return None
    return ParamLibrary(getattr(args, "params_dir", None)).root / "residues"


def find_stored(key: str, unit: str, args, extra=()) -> tuple:
    """Looks for the residue already parameterised. Returns (folder, origin).

    First in the ones the package ships, then in the local library. That way a
    residue that already comes solved is not recomputed even the first time.
    """
    if not getattr(args, "no_param_cache", False):
        pub = published_dir() / key
        if all((pub / f"{u}{s}").exists() for u in (unit, *extra)
               for s in (".mol2", ".frcmod", ".lib")):
            return pub, "paquete"
    base = _residues_dir(args)
    local = base / key if base else None
    if local and all((local / f"{u}{s}").exists() for u in (unit, *extra)
                     for s in (".mol2", ".frcmod", ".lib")):
        return local, "biblioteca local"
    return None, None


def find_best(keys: list[tuple[str, str]], unit: str, args,
                 extra=()) -> tuple:
    """Goes through the levels from the most accurate to the backup and returns
    the first one that is saved: (folder, origin, level, key, skipped).

    `skipped` are the higher levels that were NOT there, so that the console
    can say that the backup is being used and that something better exists.
    """
    skipped = []
    for level, key in keys:
        folder, origin = find_stored(key, unit, args, extra)
        if folder:
            return folder, origin, level, key, skipped
        skipped.append(level)
    return None, None, None, None, skipped


def publish(args, keys=None) -> list[str]:
    """Copies entries of the local library into the residues the package ships,
    and rebuilds its index.json.

    It is a repo MAINTENANCE task, not something a run does: what is published
    goes on to be distributed with molechestra and has to be justifiable (see the
    README of that folder).
    """
    import json as _json

    base = _residues_dir(args)
    if base is None or not base.exists():
        raise StageError(f"[params] there is no local residue library in "
                         f"{base}: there is nothing to publish.")
    dest = published_dir()
    dest.mkdir(parents=True, exist_ok=True)
    from .paramcache import is_staging_name
    available = sorted(d.name for d in base.iterdir()
                       if d.is_dir() and not is_staging_name(d.name))
    requested = list(keys) if keys else available
    missing = [k for k in requested if k not in available]
    if missing:
        raise StageError(
            f"[params] not in the local library: {', '.join(missing)}.\n"
            f"  Available: {', '.join(available) or '(none)'}")

    # First the metadata of ALL the candidates is read, without copying
    # anything: it has to be known which one supersedes which before touching
    # the disk, or an entry would be copied only to be deleted two lines later
    # (and it would be recorded in the history of removals on every
    # publication).
    candidates = {}
    for key in requested:
        origin = base / key
        try:
            meta = _json.loads((origin / "meta.json").read_text(
                encoding="utf-8"))
        except (OSError, ValueError) as e:
            LOG.warning("params: %s does not have a readable meta.json (%s); "
                        "it is skipped.", key, e)
            continue
        unit = meta.get("unidad")
        files = [origin / f"{unit}{s}"
                    for s in (".mol2", ".frcmod", ".lib")]
        if not all(f.exists() and f.stat().st_size for f in files):
            LOG.warning("params: %s is missing files; it is skipped.", key)
            continue
        candidates[key] = (meta, files, _index_entry(meta, key))

    previous = {e["key"]: e for e in published()}
    all_charges = dict(previous)
    for key, (_, _, entry) in candidates.items():
        all_charges[key] = entry
    already_superseded = {v["key"] for v, _ in superseded(list(all_charges.values()))} \
        if not getattr(args, "keep_superseded", False) else set()

    entries, done = [], []
    for key, (meta, files, entry) in candidates.items():
        if key in already_superseded and key not in previous:
            LOG.info("params: %s is NOT published: there is already one of the "
                     "same residue at a more accurate level.", key)
            continue
        dst = dest / key
        dst.mkdir(parents=True, exist_ok=True)
        for f in files:
            copy_file(f, dst / f.name)
        (dst / "meta.json").write_text(_json.dumps(meta, indent=2),
                                       encoding="utf-8")
        entries.append(entry)
        done.append(key)
        LOG.info("params: published %s -> %s", key, dst)

    # the index covers EVERYTHING in the folder, not only what has just been
    # copied
    for e in entries:
        previous[e["key"]] = e
    # the entries from before 2026-09-28 do not carry 'nivel'; it is filled in
    # from the key so that the index does not show None for something that is
    # known
    for e in previous.values():
        e.setdefault("nivel", None)
        if not e["nivel"]:
            e["nivel"] = level_of(e)
        e.setdefault("nivel_desc", LEVEL_DESC.get(e["nivel"], e["nivel"]))

    idx = dest / "index.json"
    index_header = {}
    if idx.exists():
        try:
            index_header = _json.loads(idx.read_text(encoding="utf-8"))
        except ValueError:
            pass

    # --- remove what has been superseded by a more accurate level ---
    # It is not cosmetic cleaning: if the two coexist, `param` always picks the
    # one above and the one below only serves to confuse whoever looks at the
    # folder. The real backup is not this file, it is the RECIPE: if tomorrow a
    # residue with no RESP set shows up, molechestra computes AM1-BCC for it on the
    # fly in seconds.
    excluded = superseded(list(previous.values()))
    if getattr(args, "keep_superseded", False):
        for old_entry, better in excluded:
            LOG.info("params: %s was superseded by %s (level '%s'), but it is "
                     "kept because of --keep-superseded.",
                     old_entry["key"], better["key"], level_of(better))
        excluded = []
    # the history is indexed by key: republishing must not duplicate rows
    history = {b.get("key"): b for b in (index_header.get("superseded") or [])}
    for old_entry, better in excluded:
        folder = dest / old_entry["key"]
        if folder.is_dir():
            shutil.rmtree(folder)
        previous.pop(old_entry["key"], None)
        history[old_entry["key"]] = {
            "key": old_entry["key"], "nivel": level_of(old_entry),
            "reemplazada_por": better["key"], "nivel_nuevo": level_of(better),
            "fecha": datetime.now().astimezone().isoformat(timespec="seconds"),
            "como_recuperarla": "molechestra all --to param --modres-charges "
                                f"{level_of(old_entry)} ...",
        }
        LOG.warning("params: DELETED %s (level '%s'): it is replaced by %s "
                    "(level '%s'), which is more accurate. It is recorded in "
                    "index.json -> superseded.", old_entry["key"],
                    level_of(old_entry), better["key"], level_of(better))

    index_header["residues"] = [previous[k] for k in sorted(previous)]
    if history:
        index_header["superseded"] = [history[k] for k in sorted(history)]
    idx.write_text(_json.dumps(index_header, indent=2) + "\n",
                   encoding="utf-8")
    LOG.info("params: index.json rebuilt with %d entry(ies)%s",
             len(index_header["residues"]),
             f", {len(excluded)} removed" if excluded else "")
    return done


#: published sets of a higher level than ours, per unit. The README of
#: published/residues/ writes it with the full citation; here goes the short
#: pointer that 'params --list' prints.
BEST_PUBLISHED = {
    "LLP": "Chen et al., Front Mol Biosci 2022;9:886358 "
           "(doi:10.3389/fmolb.2022.886358) - HF/6-31G*, four states of the "
           "PLP; it comes in Xplor/NAMD format, it has to be converted",
    "CSO": "Pedron et al., J Chem Inf Model 2023;63:595 "
           "(doi:10.1021/acs.jcim.2c01104) - Lennard-Jones of oxidised Cys "
           "only, not charges",
    "CSD": "Pedron et al., J Chem Inf Model 2023;63:595 "
           "(doi:10.1021/acs.jcim.2c01104) - Lennard-Jones of oxidised Cys "
           "only, not charges",
    "OCS": "Pedron et al., J Chem Inf Model 2023;63:595 "
           "(doi:10.1021/acs.jcim.2c01104) - Lennard-Jones of oxidised Cys "
           "only, not charges",
}


def _index_entry(meta: dict, key: str) -> dict:
    """The index.json row of a published residue."""
    from . import covalent, modres

    unit = meta.get("unidad", "")
    ccd_code = meta.get("codigo", unit)
    e = modres.lookup(ccd_code)
    u = next((x for x in covalent.CATALOGUE if x.resname == unit), None)
    if u is not None:
        desc = f"covalent adduct {u.name}"
    elif e is not None:
        desc = e.name
    else:
        desc = ccd_code
    level = meta.get("nivel") or meta.get("charge_model") or "bcc"
    e_idx = {"key": key, "unidad": unit, "codigo": ccd_code,
             "descripcion": desc, "variante": meta.get("variante"),
             "carga": meta.get("carga"), "ff": meta.get("ff"),
             "nivel": level, "nivel_desc": LEVEL_DESC.get(level, level),
             "charge_model": meta.get("charge_model"),
             "protein_ff": meta.get("protein_ff"),
             "n_atomos": meta.get("n_atomos_total") or meta.get("n_atomos"),
             "sqm": "opt" if meta.get("sqm_optimizado", True) else "sp",
             "correccion_carga": meta.get("correccion_carga"),
             "frcmod_descartados": meta.get("frcmod_descartados"),
             "parametrizado_por": "mdprep",
             "mejor_publicado": BEST_PUBLISHED.get(unit),
             "files": {s: f"{key}/{unit}{s}"
                       for s in (".mol2", ".frcmod", ".lib")}}
    if level == "resp":
        # 'sqm' describes the AM1 run that gave the GAFF2 TYPES; along the RESP
        # route its charges are discarded, so putting it in would be
        # misleading: the geometry that matters is that of the ESP and it goes
        # in the 'qm' block.
        e_idx["sqm"] = None
        qm = meta.get("resp_qm") or {}
        e_idx["qm"] = {
            "nivel_teoria": f"{meta.get('resp_metodo', '?').upper()}/"
                            f"{meta.get('resp_base', '?')}",
            "ajuste": "2-stage RESP (AmberTools' resp), qwt="
                      f"{meta.get('resp_qwt')}",
            "geometria": qm.get("geometria"),
            "grilla": f"Merz-Singh-Kollman, shells {qm.get('capas')}, "
                      f"{qm.get('densidad')} points/A^2, "
                      f"{qm.get('n_puntos')} points",
            "esqueleto_fijado": meta.get("resp_fijas"),
            "psi4": qm.get("psi4"),
        }
    return e_idx


def level_of(entry: dict) -> str:
    """The charge level of an index entry.

    The entries from before 2026-09-28 do not carry the `nivel` field, so it
    falls back to `charge_model` and, if that is missing either, it is taken
    from the KEY, which always carries it."""
    return (entry.get("nivel") or entry.get("charge_model")
            or key_parts(entry.get("key", "")).get("nivel") or "bcc")


def superseded(entries: list[dict]) -> list[tuple[dict, dict]]:
    """[(superseded_entry, the_one_that_supersedes_it)] within the same
    molecule.

    Two entries with the same `identity` (unit, variant, charge, connectivity,
    protein ff and recipe) are the SAME residue computed at a different level of
    accuracy: the lower one adds nothing, because `param` will never pick it
    while the other one is there.
    """
    by_identity: dict = {}
    for e in entries:
        by_identity.setdefault(identity(e["key"]), []).append(e)
    excluded = []
    for group in by_identity.values():
        if len(group) < 2:
            continue
        group.sort(key=lambda e: LEVELS.index(level_of(e))
                   if level_of(e) in LEVELS else len(LEVELS))
        better = group[0]
        excluded += [(e, better) for e in group[1:]]
    return excluded


def _index_entries(key: str) -> list[dict]:
    """One list of published/residues/index.json. A missing or broken index
    gives [] (F389: it was the same body in published() and retired())."""
    import json as _json
    idx = published_dir() / "index.json"
    if not idx.exists():
        return []
    try:
        return _json.loads(idx.read_text(encoding="utf-8")).get(key, [])
    except (OSError, ValueError):
        return []


def published() -> list[dict]:
    """The parameterised residues that ship with molechestra, from their
    index.json."""
    return _index_entries("residues")


# --------------------------------------------------------------------------- #
# Stage: parameterise the residues of the plan                                 #
# --------------------------------------------------------------------------- #
def plan_bonds(plan: dict, cif, res_atoms: list) -> list[dict]:
    """Internal bonds of the residue to be parameterised.

    For a normal modified residue they are those of the `_chem_comp_bond` of its
    code. For a COVALENT ADDUCT they are those of the protein residue + those of
    the cofactor + the covalent bond(s) that join them: that is what leaves the
    junction INSIDE the molecule so that parmchk2 can generate its parameters
    (see covalent.py)."""
    from . import ccd

    if not cif:
        return []
    cov = plan.get("covalente")
    if not cov:
        return ccd.component_bonds(cif, plan["codigo"])
    names = {a.name for a in res_atoms}
    bonds = []
    for comp in (plan["codigo"], cov["cof_resname"]):
        bonds += [b for b in ccd.component_bonds(cif, comp)
                  if b["a1"] in names and b["a2"] in names]
    for e in cov["enlaces"]:
        bonds.append({"a1": e["atom_res"], "a2": e["atom_cof"], "order": 1})
    # the CCD describes ONE tautomer: if the bond lands on an N that already had
    # a double bond, it has to be shifted or the ring is left with a charge (see
    # covalent.shift_tautomer); and if the bond is an ADDITION across a double
    # bond (a bilin), that bond is left single (F433, covalent.saturate)
    from . import covalent
    atoms = [{"name": a.name, "element": a.element or a.name[:1]}
             for a in res_atoms]
    # F437: an UNCATALOGUED bond onto a carbon with an isolated double bond is
    # an addition nobody declared, and it would go through in silence. Both
    # crossings are checked here, the merged one and the second one, because
    # this is the only place that has the chemistry of the cofactor in hand.
    for atom_cof, atom_res, residue in adduct_crossings(plan):
        covalent.check_addition(cov["cof_resname"], atom_cof, residue,
                                atom_res, atoms, bonds)
    bonds = covalent.saturate(atoms, bonds, [
        (e["atom_cof"], n) for e in cov["enlaces"]
        for n in covalent.added_across(cov["cof_resname"], e["atom_cof"],
                                       plan["codigo"], e["atom_res"])])
    substituted = [e["atom_res"] for e in cov["enlaces"]] +                   [e["atom_cof"] for e in cov["enlaces"]]
    return covalent.shift_tautomer(atoms, bonds, substituted)


def adduct_crossings(plan: dict) -> list[tuple[str, str, str]]:
    """Every cofactor-protein bond of an adduct, as
    (cofactor atom, residue atom, residue code): the one(s) merged into the
    unit and, in a bicovalent adduct, the second one."""
    cov = plan.get("covalente") or {}
    out = [(e["atom_cof"], e["atom_res"], plan["codigo"])
           for e in cov.get("enlaces", ())]
    seg = cov.get("segundo")
    if seg:
        out.append((seg["atom_cof"], seg["atom_res"], seg["resname"]))
    return out


def state_variant(plan: dict):
    """The protonation state of the COFACTOR of a covalent adduct.

    The variant of a normal modified residue is looked up with the CCD of the
    RESIDUE (`modres.lookup`), and for an adduct that code is a plain Cys or His
    with no variants: the state of the chromophore has to come from the CCD of
    the COFACTOR. It is `modres.Variant`-shaped, which is what `build` consumes,
    and its name is already inside `plan['variante']`, so it reaches the key of
    the parameter library."""
    from . import covalent
    cov = plan.get("covalente") or {}
    name = cov.get("estado")
    if not name:
        return None
    v = covalent.cofactor_state(cov["cof_resname"], name)
    if v is None:
        raise StageError(
            f"[param] the plan asks for the state '{name}' of "
            f"{cov['cof_resname']} and molechestra does not know it. Re-run "
            "'separate' (the catalogue of states changed).")
    return v


def adduct_substituent(cov: dict, atoms: list, label: str) -> dict:
    """The atom of the SECOND unit as a substituent of the adduct, with the
    saturation its linkage declares (F433)."""
    from . import covalent
    seg = cov["segundo"]
    return dict(substituent(atoms, seg["atom_res"], label),
                atomo=seg["atom_cof"],
                satura=covalent.added_across(
                    cov["cof_resname"], seg["atom_cof"], seg["resname"],
                    seg["atom_res"]))


def substituent(atoms: list, name: str, label: str) -> dict:
    """The neighbour of the OTHER unit, as a substituent for `build`."""
    for x in atoms:
        if x.name == name:
            return {"atomo": None, "element": (x.element or x.name[:1]).strip(),
                    "x": x.x, "y": x.y, "z": x.z}
    raise StageError(f"[param] {label}: I cannot find the atom {name} of "
                     "the other end of the bond between units.")


def _with_second(c: Built, seg: dict, prot: list, cif,
                 label: str, cof_atoms: list) -> Built:
    """Parameterisation molecule of a bicovalent adduct: the adduct + the second
    residue capped with its real neighbours, joined by the second bond.

    `c` already comes built with the second bond in place (without the H the
    bond replaces). The second residue is built in the same way, with the
    cofactor atom as a substituent: that way an imidazole N shifts its tautomer
    and is left neutral (F43), and the charge is that of the bound species
    (F125)."""
    from . import ccd, covalent
    pc = covalent.second_parent(seg["resname"], seg["atom_res"])
    if pc is None:
        raise StageError(
            f"[param] {label}: the second bond goes to "
            f"{seg['resname']}{seg['resseq']}@{seg['atom_res']}, which is not "
            "supported as a separate residue (covalent.SECOND). Ways out: "
            "--covalent-fuse to merge the cofactor with that residue, or "
            "--no-covalent.")
    parent, expected_charge = pc
    res, prev, nxt = neighbours_of(
        prot, reskey.make(seg["chain"], seg["resseq"]))
    bonds = ccd.component_bonds(cif, seg["resname"]) if cif else []
    if not bonds:
        raise StageError(f"[param] {label}: without the _chem_comp_bond of "
                         f"{seg['resname']} in --structure the second residue "
                         "cannot be built.")
    subs = dict(substituent(cof_atoms, seg["atom_cof"], label),
               atomo=seg["atom_res"])
    c2 = build(res, prev, nxt, bonds, head="N", tail="C", variant=None,
                   label=f"{seg['unidad']} {seg['chain']}:{seg['resseq']}",
                   substituents=[subs])
    if c2.charge != expected_charge:
        raise StageError(
            f"[param] {label}: {seg['resname']}{seg['resseq']} bound "
            f"through {seg['atom_res']} comes out with charge {c2.charge:+d} "
            f"and its ff14SB parent ({parent}) is {expected_charge:+d}. The CCD "
            "describes a different chemistry from the one covalent.SECOND "
            "assumes: it does not go on.")
    out = merge(c, c2, seg["atom_cof"], seg["atom_res"],
                   unit_b=seg["unidad"], drop_h=False)
    out.second["padre"] = parent
    LOG.info("param: %s is BICOVALENT: ONE molecule is parameterised with the "
             "adduct and %s%d joined through %s-%s (%d heavy atoms + %d H with "
             "caps); afterwards it is split into the units %s and %s.",
             label, seg["resname"], seg["resseq"], seg["atom_cof"],
             seg["atom_res"], len(out.heavy), len(out.hydrogens), "aducto",
             seg["unidad"])
    return out


def param_modres(ctx) -> list[dict]:
    """Leaves <UNIT>.mol2/.frcmod/.lib in the work dir for each modified residue
    with the 'parametrizar' policy. Returns what it did."""
    plans = [p for p in modres.load(ctx.paths.modres_json)
              if p.get("policy") == "parametrizar"]
    if not plans:
        return []
    from .s06_param import resolve_ligand_ff

    a = ctx.args
    gaff, charge_model = resolve_ligand_ff(a)
    protein_ff = default(a, "protein_ff")
    prot = list(pdbio.iter_atoms(ctx.paths.protein_raw))
    cif = Path(a.structure) if getattr(a, "structure", None) else None

    done_units, seen = [], set()
    for plan in plans:
        unit = plan["unit"]
        if unit in seen or plan.get("pareja"):
            continue              # the 2nd residue of a bicovalent one: with its partner
        seen.add(unit)
        e = modres.lookup(plan["codigo"])
        var = state_variant(plan) or (e.variant(plan["variante"]) if e
                                      else None)
        label = (f"{plan['covalente']['cof_resname']}-{plan['codigo']} "
                    f"{plan['chain']}:{plan['resseq']} (covalent adduct)"
                    if plan.get("covalente") else
                    f"{plan['codigo']} {plan['chain']}:{plan['resseq']}")
        res, prev, nxt = neighbours_of(prot, reskey.of(plan))
        bonds = plan_bonds(plan, cif, res)
        if not bonds:
            raise StageError(f"[param] {label}: without a _chem_comp_bond "
                             "in --structure it cannot be parameterised.")
        seg = (plan.get("covalente") or {}).get("segundo")
        subs = []
        if seg:
            res2 = neighbours_of(
                prot, reskey.make(seg["chain"], seg["resseq"]))[0]
            subs = [adduct_substituent(plan["covalente"], res2, label)]
        c = build(res, prev, nxt, bonds, head=plan["cabeza"],
                      tail=plan["cola"], variant=var, label=label,
                      substituents=subs)
        dest_b, extra_units = None, ()
        if seg:
            c = _with_second(c, seg, prot, cif, label, res)
            dest_b = {s: ctx.work / f"{seg['unidad']}{s}"
                         for s in (".mol2", ".frcmod", ".lib")}
            extra_units = (seg["unidad"],)
        n_at = len(c.heavy) + len(c.hydrogens)
        mx = getattr(a, "modres_sqm_maxcyc", None)
        opt = (n_at < SQM_UNOPTIMISED) if mx is None else (int(mx) != 0)
        geom_resp = (getattr(a, "resp_geometry", None) or "none")
        levels = level_order(charge_model,
                                   getattr(a, "modres_charges", None))
        geom = {n: ("" if opt else "sp") for n in LEVELS}
        geom["resp"] = {"h-only": "ghsp", "none": "gsp",
                        "full": ""}.get(geom_resp, "ghsp")
        keys = keys_per_level(unit, plan["variante"], c.charge, gaff,
                                  protein_ff, c, levels, geom)
        dest = {s: ctx.work / f"{unit}{s}"
                   for s in (".mol2", ".frcmod", ".lib")}
        stored, origin, level, key, skipped = (None, None, None, None, [])
        if not getattr(a, "refresh_params", False):
            stored, origin, level, key, skipped = find_best(
                keys, unit, a, extra_units)
        if stored and skipped and "resp" in skipped \
                and not getattr(a, "am1bcc", False):
            # there is a backup saved but the default is RESP: if it can be
            # computed, it is computed (same criterion as ligand and cofactor)
            from .s06_param import resp_possible
            if resp_possible(a):
                LOG.info("param: %s is saved only at the '%s' level; RESP is "
                         "computed, which is the default.", unit, level)
                stored = None
        if stored and skipped:
            LOG.warning(
                "param: %s is reused at the '%s' level (%s). There is nothing "
                "saved at the %s level, which is more accurate. To compute it: "
                "run param again with --modres-charges resp (it takes a "
                "while).",
                unit, level,
                LEVEL_DESC.get(level, level),
                " or ".join(f"'{s}'" for s in skipped))
        elif stored:
            LOG.info("param: %s is reused at the '%s' level (%s), which is the "
                     "most accurate one available.", unit, level,
                     LEVEL_DESC.get(level, level))
        if stored:
            from .paramcache import entry_lock
            # F381: the local library is copied under the entry lock (the
            # package ships read-only entries, nobody writes them in a run)
            with (entry_lock(stored) if origin == "biblioteca local"
                  else contextlib.nullcontext()):
                for s, d in dest.items():
                    copy_file(stored / f"{unit}{s}", d)
                for s, d in (dest_b or {}).items():
                    copy_file(stored / f"{seg['unidad']}{s}", d)
                try:
                    meta = json.loads((stored / "meta.json").read_text())
                except (OSError, ValueError):
                    meta = {"unidad": unit, "key": key}
            LOG.info("param: residue %s REUSED (%s: %s)", unit, origin,
                     stored)
            for old in uncorrected_impropers(plan, dest, dest_b):
                LOG.warning(
                    "param: %s comes from the library with the improper %s by "
                    "generic analogy (X -X -cc-X), from before F126. To "
                    "recompute it with the one from gaff2.dat: "
                    "--refresh-params.",
                    unit, old)
            if origin == "paquete":
                LOG.info("param: %s comes parameterised with molechestra; the "
                         "recipe and the published alternatives are in %s",
                         unit, published_dir() / "README.md")
            done_units.append({**meta, "reused_from": str(stored),
                           "origen": origin})
            continue
        # There is nothing saved. Since 2026-09-28 RESP is the default for
        # everything molechestra parameterises: with --modres-charges auto the high
        # level is computed, unless --am1bcc or Psi4 is not there (then, the
        # backup).
        level = levels[-1]
        if len(levels) > 1:
            from .s06_param import resp_possible
            if not getattr(a, "am1bcc", False) and resp_possible(a):
                level = levels[0]
            else:
                LOG.warning(
                    "param: %s is going to be computed at the BACKUP level "
                    "'%s' (%s)%s.", unit, level, LEVEL_DESC.get(level, level),
                    " because --am1bcc was asked for"
                    if getattr(a, "am1bcc", False)
                    else "; RESP cannot be computed on this machine")
        key = dict(keys)[level]
        LOG.info("param: parameterising the modified residue %s (%s, "
                 "variant %s, charge %+d, %d heavy atoms + %d H with caps), "
                 "level '%s'. It takes a few minutes.", unit,
                 e.name if e else "?", plan["variante"], c.charge,
                 len(c.heavy), len(c.hydrogens), level)
        info = _parameterise(ctx, unit, c, plan, gaff, charge_model,
                             protein_ff, dest, level=level,
                             dest_b=dest_b)
        # the level that was ACHIEVED may not be the one requested: if the RESP
        # fails it goes on with the ABCG2, and then the entry has to be saved
        # with the key of the real level or the next run would believe it has
        # RESP.
        actual_level = info.get("charge_model", charge_model)
        if actual_level != level:
            key = keys_per_level(unit, plan["variante"], c.charge, gaff,
                                     protein_ff, c, [actual_level], geom)[0][1]
        base = _residues_dir(a)
        dest_lib = base / key if base else None
        meta = {"unidad": unit, "codigo": plan["codigo"],
                "variante": plan["variante"], "carga": c.charge,
                "ff": gaff, "charge_model": actual_level, "nivel": actual_level,
                "protein_ff": protein_ff, "key": key,
                "stored_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                **info}
        if dest_lib:
            try:
                files = {f"{unit}{s}": d for s, d in dest.items()}
                files.update({f"{seg['unidad']}{s}": d
                              for s, d in (dest_b or {}).items()})
                _save_residue(dest_lib, files, meta)
                LOG.info("param: residue %s saved in the library -> %s",
                         unit, dest_lib)
            except (OSError, StageError) as ex:
                LOG.warning("param: I could not save %s in the library (%s)",
                            unit, ex)
        done_units.append(meta)
    return done_units


def _save_residue(dest_lib: Path, files: dict, meta: dict) -> None:
    """Saves a parameterised residue in the local library: the whole entry
    staged and swapped in under its lock (F379), never copied over the old
    files in place."""
    from .paramcache import staged_entry
    with staged_entry(dest_lib) as tmp:
        for name, src in files.items():
            copy_file(src, tmp / name)
        (tmp / "meta.json").write_text(json.dumps(meta, indent=2),
                                       encoding="utf-8")


def _parameterise(ctx, unit: str, c: Built, plan: dict, gaff: str,
                  charge_model: str, protein_ff: str, dest: dict,
                  level: str | None = None,
                  dest_b: dict | None = None) -> dict:
    from .s06_param import _antechamber_hint, sqm_not_converged
    from .shell import run_script

    w = ctx.work
    capped = w / f"{unit}_capped.mol2"
    capped.write_text(mol2_elemental(c, unit), encoding="utf-8")
    typed = w / f"{unit}_capped_{gaff}.mol2"
    n_atoms = len(c.heavy) + len(c.hydrogens)
    maxcyc = getattr(ctx.args, "modres_sqm_maxcyc", None)
    if maxcyc is None:
        optimise = n_atoms < SQM_UNOPTIMISED
    else:
        optimise = int(maxcyc) != 0
    if optimise:
        ek = ""
    else:
        ek = f' -ek "{SQM_SINGLE_POINT}"'
        LOG.info("param: %s has %d atoms: the charges are computed on the "
                 "CRYSTAL GEOMETRY (sqm maxcyc=0), not on a gas phase minimum "
                 "that would fold the phosphates onto the molecule. Declare it "
                 "in methods; it is changed with --modres-sqm-maxcyc.",
                 unit, n_atoms)
    # F175: an sqm.out of another unit (or of a re-run) in the same work dir
    # would make any failure be diagnosed as 'sqm did not converge'
    def _antechamber(model: str, sqm_options: str) -> None:
        try:
            (w / "sqm.out").unlink()
        except OSError:
            pass
        run_script(
            f"antechamber -i {capped.name} -fi mol2 -o {typed.name} -fo mol2 "
            f"-c {model} -nc {c.charge} -at {gaff} -rn {unit} -s 2 "
            f"-j 5 -dr no{sqm_options}",
            stage="param", work=w, name=f"antechamber_{unit}", amber=True,
            tag="antechamber")

    #: F176 (same criterion as F146 in s06_param): at the RESP level the
    #: antechamber charges are discarded entirely, so if sqm does not converge
    #: it is retried with Gasteiger (no QM) only for the GAFF2 types. The RESP
    #: takes the coordinates from the typed mol2, which antechamber leaves equal
    #: to the input ones, and with '-c gas' the same types, bonds, frcmod and
    #: respin come out as with abcg2 (F176: 8 real units on the GPU station). The
    #: backbone and cap types are reassigned below as always.
    no_am1 = False
    try:
        _antechamber(charge_model, ek)
    except StageError as e:
        if not (level == "resp" and sqm_not_converged(e, w)):
            raise _antechamber_hint(e, charge_model, w) from e
        LOG.warning(
            "param: %s: sqm (AM1) did not converge. Since the requested "
            "charges are RESP and the RESP replaces ALL the antechamber "
            "charges, it is retried with '-c gas' (Gasteiger, no QM): only the "
            "GAFF TYPES and the connectivity are used from antechamber. If the "
            "RESP does not come out, this aborts: Gasteiger charges are not an "
            "acceptable charge model for MD.", unit)
        no_am1 = True
        try:
            _antechamber("gas", "")
        except StageError as e2:
            raise _antechamber_hint(e2, charge_model, w) from e2
    if not typed.exists():
        raise StageError(f"[param] antechamber did not generate {typed.name}.")

    atoms, bonds_list = read_mol2(typed)
    cap = {p["name"] for p in c.heavy if p["tapa"]} | \
        {h["name"] for h in c.hydrogens if h["tapa"]}
    h_parent = {h["name"]: h["padre"] for h in c.hydrogens}
    # bicovalent adduct (F78): the atoms of the second piece carry another name
    # in the joint molecule; `real` gives back their own
    seg2 = c.second
    from_b = seg2["nombres"] if seg2 else {}

    def real(n: str) -> str:
        return from_b.get(n, n)

    # --- types: backbone and caps to ff14SB ---
    for a in atoms:
        n, r = a["name"], real(a["name"])
        if r in CAP_TYPE and n in cap:
            a["type"] = CAP_TYPE[r]
        elif n in cap:                                  # H of the caps
            a["type"] = "H" if real(h_parent.get(n, "")) == "NT" else "H1"
        elif plan["esqueleto_estandar"] and r in BACKBONE_TYPE:
            a["type"] = BACKBONE_TYPE[r]

    # --- charges ---
    residue = [a for a in atoms if a["name"] not in cap]
    res_a = [a for a in residue if a["name"] not in from_b]
    res_b = [a for a in residue if a["name"] in from_b]
    backbone = backbone_charges(plan["parent"], protein_ff) \
        if plan["esqueleto_estandar"] else {}
    backbone_b = {}
    if seg2:
        real_b = {v: k for k, v in from_b.items()}
        backbone_b = {real_b[k]: v for k, v in
                 backbone_charges(seg2["padre"], protein_ff).items()
                 if k in real_b}
    extra: dict = {}
    actual_level = charge_model

    if level == "resp":
        # The RESP does not adjust the charges afterwards: they are imposed on
        # the FIT. That is why there is no correction to spread and the side
        # chain is not deformed.
        from . import resp as _resp
        kw = {}
        if seg2:
            def group(real_names):
                return [k for k, v in from_b.items() if v in real_names
                        and k in cap]
            extras = [
                (group({"CAY", "HY1", "HY2", "HY3", "CY", "OY"}), 0.0),
                (group({"NT", "HNT", "CAT", "HT1", "HT2", "HT3"}), 0.0),
                ([a["name"] for a in res_b], float(seg2["carga"]))]
            kw = {"backbone": {k for k in backbone_b
                                if real(k) in _resp.FIXED_BACKBONE},
                  "extra_groups": [g for g in extras if g[0]]}
        try:
            fixed = {k: v for k, v in backbone.items()
                     if any(a["name"] == k for a in atoms)}
            fixed.update(backbone_b)
            q, meta_resp = _resp.charges(ctx, unit, atoms, c.charge, cap,
                                        fixed, gaff, typed, **kw)
            for a in atoms:
                a["charge"] = q[a["name"]]
            extra = meta_resp
            actual_level = "resp"
            correction = 0.0
            LOG.info("param: %s: RESP HF/6-31G(d) charges; the backbone went "
                     "in as a RESTRAINT of the fit, so there is no correction "
                     "to spread over the side chain.", unit)
        except StageError as ex:
            if no_am1:
                raise StageError(
                    f"[param] {unit}: the RESP failed ({ex}) and the charges "
                    "in the mol2 are Gasteiger, from the retry without AM1 "
                    "(sqm had not converged). It does not go on: Gasteiger "
                    "charges are not an acceptable charge model for MD, not "
                    "even with the backbone correction.\n"
                    "  Options: fix the RESP (look at the Psi4 log), check the "
                    "charge and the input geometry, or save published "
                    "parameters of the residue in the library."
                ) from ex
            LOG.warning("param: %s: the RESP could not be done (%s). It goes "
                        "on with the %s charges, which is the BACKUP level: "
                        "the system comes out right, but less accurate.",
                        unit, ex, charge_model.upper())
            level = None            # falls back to the usual route

    if level != "resp":
        segments = [{"nombres": {a["name"] for a in res_a}, "esq": backbone,
                      "carga": c.charge - (seg2["carga"] if seg2 else 0)}]
        if seg2:
            segments.append({"nombres": {a["name"] for a in res_b},
                              "esq": backbone_b, "carga": seg2["carga"]})
        corrections = charges_per_segment(atoms, segments)
        correction = max(corrections, key=abs)
        for s, corr in zip(segments, corrections):
            n_side = len(s["nombres"] - set(s["esq"]))
            if abs(corr) > LARGE_CORRECTION:
                LOG.warning("param: %s: the ff14SB backbone charge and the %s "
                            "one differ by %.3f e; it was spread over %d atoms "
                            "of the side chain. It is more than rounding: look "
                            "at the charges.", unit, charge_model.upper(),
                            corr, n_side)
            else:
                LOG.info("param: %s: charge correction spread over the side "
                         "chain = %+.3f e (%d atoms)", unit, corr,
                         n_side)

    retyped = w / f"{unit}_capped_mix.mol2"
    write_mol2(retyped, atoms, bonds_list, unit)
    write_mol2(dest[".mol2"], res_a, bonds_list, unit)
    if seg2:
        u2 = seg2["unidad"]
        write_mol2(dest_b[".mol2"],
                      [dict(a, name=real(a["name"])) for a in res_b], bonds_list,
                      u2)
        for name, group_atoms in ((unit, res_a), (u2, res_b)):
            LOG.info("param: unit %s: charge %+.4f", name,
                     sum(a["charge"] for a in group_atoms))

    # --- parmchk2 over the capped molecule, and the filter ---
    raw_frcmod = w / f"{unit}_parmchk2_raw.frcmod"
    run_script(f"parmchk2 -i {retyped.name} -f mol2 -s {gaff} -a Y "
               f"-o {raw_frcmod.name}", stage="param", work=w,
               name=f"parmchk2_{unit}", amber=True, tag="parmchk2")
    filtered, stats = filter_frcmod(raw_frcmod.read_text(encoding="utf-8"))
    # the improper of the aromatic C of the cofactor that receives a bond to the
    # protein (F78), in ALL the junctions: those merged into the unit and the
    # second one of a bicovalent adduct (F126: before, only the second one)
    types = {a["name"]: a["type"] for a in atoms}
    aromatic = [(x, y) for x, y in plan_crossings(plan, seg2)
                  if types.get(x) == "ca" and y in types]
    impropers = []
    if aromatic:
        import os
        dat = Path(os.environ.get("AMBERHOME", "")) / "dat" / "leap" / \
            "parm" / f"{gaff}.dat"
        if not dat.exists():
            raise StageError(f"[param] I cannot find {dat}: it is needed for "
                             "the improper of the aromatic C of the covalent "
                             "bond (F78).")
        dat_text = dat.read_text(encoding="utf-8", errors="replace")
        for x, y in aromatic:
            filtered, note = aromatic_substituent_improper(
                filtered, types[y], dat_text, dat.name)
            if note:
                LOG.info("param: %s: %s.", unit, note)
                impropers.append(f"{x}-{real(y)}: {note}")
    dest[".frcmod"].write_text(filtered, encoding="utf-8")
    if seg2:
        # a single frcmod for both units: it has the terms of the junction
        dest_b[".frcmod"].write_text(filtered, encoding="utf-8")
    LOG.info("param: %s.frcmod: %d pure ff14SB term(s) were discarded that "
             "parmchk2 would have redefined for the whole protein.",
             unit, stats["descartados"])
    for line, pen in stats["penalidades"]:
        LOG.warning("param: %s: parameter by weak analogy (penalty %.0f): "
                    "%s", unit, pen, line)
    if stats["attn"]:
        LOG.warning("param: %s: parmchk2 left %d parameter(s) marked ATTN "
                    "(with no analogue): check them.", unit, stats["attn"])

    # --- tleap: .lib with head/tail ---
    ff = "ff19SB" if protein_ff.lower() == "ff19sb" else "ff14SB"
    units = [(unit, dest, plan.get("cabeza"), plan.get("cola"))]
    if seg2:
        units.append((seg2["unidad"], dest_b, "N", "C"))
    for u, dst, head, tail in units:
        lines = [f"source leaprc.protein.{ff}", f"source leaprc.{gaff}",
                  f"loadamberparams {dst['.frcmod'].name}",
                  f"{u} = loadmol2 {dst['.mol2'].name}"]
        if head:
            lines += [f"set {u} head {u}.1.{_q(head)}",
                       f"set {u}.1 connect0 {u}.1.{_q(head)}"]
        if tail:
            lines += [f"set {u} tail {u}.1.{_q(tail)}",
                       f"set {u}.1 connect1 {u}.1.{_q(tail)}"]
        lines += [f"set {u} restype protein", f"set {u}.1 restype protein",
                   f"saveoff {u} {dst['.lib'].name}", "quit"]
        run_script("tleap -f - <<'EOF'\n" + "\n".join(lines) + "\nEOF",
                   stage="param", work=w, name=f"saveoff_{u}", amber=True,
                   tag="tleap")
        for d in dst.values():
            if not d.exists() or d.stat().st_size == 0:
                raise StageError(f"[param] {d.name} was not generated")
    info = {"correccion_carga": round(correction, 4),
            "sqm_optimizado": optimise, "n_atomos_total": n_atoms,
            "frcmod_descartados": stats["descartados"],
            "frcmod_attn": stats["attn"],
            "penalidades_altas": len(stats["penalidades"]),
            "n_atomos": len(res_a), "charge_model": actual_level, **extra}
    if plan.get("covalente"):
        # always, even when empty: that is how `methods` tells a meta from
        # before F126 (without the key) from a junction with no aromatic C
        info["impropios_aromaticos"] = impropers
    if seg2:
        info["segundo"] = {"unidad": seg2["unidad"], "padre": seg2["padre"],
                           "carga": seg2["carga"], "n_atomos": len(res_b),
                           "enlace": f"{seg2['atomo_a']}-"
                                     f"{real(seg2['atomo'])}"}
    return info


def _docking_substituents(plan: dict, protein_atoms: list,
                          label: str) -> list[dict]:
    """The neighbour of the other unit of a bicovalent adduct, for `build`,
    or [] if the plan has no bond to another unit or the neighbour is not
    there."""
    seg = (plan.get("covalente") or {}).get("segundo")
    partner = plan.get("pareja")
    if seg:                    # the cofactor unit: the neighbour is the 2nd one
        neighbours = [x for x in protein_atoms
                      if (x.chain, x.resseq) == (seg["chain"], seg["resseq"])]
        try:
            return [adduct_substituent(plan["covalente"], neighbours, label)]
        except StageError:
            return []
    if partner and partner.get("atom") and plan.get("quitar_h"):
        where, name, atom = ((partner["chain"], partner["resseq"]),
                                partner["atom"], plan["quitar_h"][0])
    else:
        return []
    neighbours = [x for x in protein_atoms if (x.chain, x.resseq) == where]
    try:
        return [dict(substituent(neighbours, name, label), atomo=atom)]
    except StageError:
        return []


def _q(name: str) -> str:
    """tleap needs quotes for names with an apostrophe (C4')."""
    return f'"{name}"' if "'" in name else name


# --------------------------------------------------------------------------- #
# Hydrogens for the docking receptor                                           #
# --------------------------------------------------------------------------- #
def docking_hydrogens(ctx, protein_atoms: list, plans: list[dict]) -> dict:
    """{residue_key: [pdbio.Atom H]} for the modified residues.

    pdb2pqr lets them through with no H. For the MD it does not matter (tleap
    puts them in from the .lib), but the Vina receptor needs the polar H to type
    donors. They are put in with the same construction as the parameterisation
    (CCD + variant). If there is no CCD, the residue is left with no H and a
    warning is given."""
    from . import ccd

    cif = Path(ctx.args.structure) if getattr(ctx.args, "structure", None) \
        else None
    out = {}
    for plan in plans:
        key = reskey.of(plan)
        label = f"{plan['codigo']} {plan['chain']}:{plan['resseq']}"
        if plan.get("covalente"):
            # the adduct: residue + cofactor + the bond that joins them
            res_atoms = [x for x in protein_atoms
                         if reskey.of(x) == key]
            bonds = plan_bonds(plan, cif, res_atoms) if cif else []
        else:
            bonds = ccd.component_bonds(cif, plan["codigo"]) if cif else []
        if not bonds:
            LOG.info("protonate: %s has no _chem_comp_bond: it is left with no "
                     "H in the docking receptor (the MD is not affected).",
                     label)
            continue
        e = modres.lookup(plan["codigo"])
        var = state_variant(plan) or (
            e.variant(plan.get("variante"))
            if (e and plan.get("variante")) else None)
        remove = set(plan.get("quitar_h") or ())
        try:
            res, prev, nxt = neighbours_of(protein_atoms, key)
            # the names may have been changed to those of the AMBER unit
            back = {v: k for k, v in modres.UNIT_RENAMES.get(
                res[0].resname, {}).items()}
            for a in res:
                a.name = back.get(a.name, a.name)
            # the bond to ANOTHER unit (bicovalent): the neighbour goes in as a
            # substituent, so the H the bond replaces does not appear and an
            # imidazole shifts its tautomer (F125)
            subs = _docking_substituents(plan, protein_atoms, label)
            if subs:
                remove = set()
            c = build(res, prev, nxt, bonds, head=plan.get("cabeza"),
                          tail=plan.get("cola"), variant=var,
                          label=label, substituents=subs)
            for a in res:
                a.name = {v: k for k, v in back.items()}.get(a.name, a.name)
        except StageError as ex:
            LOG.info("protonate: %s is left with no H in the docking receptor "
                     "(%s)", label, ex)
            continue
        base = res[0]
        # without a substituent (old plans): the H that replaces a bond to
        # ANOTHER unit (bicovalent, F78) is removed by the name of the atom
        out[key] = [pdbio.Atom("ATOM", 0, h["name"], base.resname,
                                 base.chain, base.resseq, h["x"], h["y"],
                                 h["z"], "H", icode=base.icode)
                      for h in c.hydrogens
                      if not h["tapa"] and h["padre"] not in remove]
    return out


def retired() -> list[dict]:
    """The entries that were taken out of published/residues/ because a more
    accurate level replaced them. They are recorded on purpose: the methods
    section has to be able to say what was used and what was discarded."""
    return _index_entries("superseded")
