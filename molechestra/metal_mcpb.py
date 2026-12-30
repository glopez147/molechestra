"""Metal sites WITHOUT a published package: MCPB.py + Psi4 inside the pipeline.

`--metal-sites mcpb`. For every MONATOMIC metal that no package of
cofactors/published/metal/ covers (Fe, Cu, Mn, Co, Ni, five/six-coordinate
Zn...):

  separate   records the metal, its charge/multiplicity and the first shell
             (metalsites.mcpb_site);
  protonate  fixes the states of the coordinating residues and restores their
             crystal geometry (just as with the published packages);
  param      THIS MODULE: builds the MCPB.py input, runs 1 -> QM with Psi4
             (mcpb.py) -> 2 -> 3 -> 4, and translates what comes out into what
             the rest of the pipeline uses (mcpb_sites.json + bonds.json).
             The result is SAVED in the library: it is hours of QM;
  assemble   renames the residues to the MCPB units and puts the metal in;
  tleap      loads the units (.mol2), the types and the MCPB frcmod.

What is NOT automated: clusters and prosthetic groups (heme, Fe-S, MoCo) need a
.mol2 of the organic part that MCPB does not generate on its own, and a metal
that coordinates the cofactor or the ligand needs that ligand to enter the
model. That is what `molechestra mcpb` with a hand-written MCPB input is for.

The unit names (HD1, CY1, ZN1...) are decided by MCPB. Since they are per run,
ALL the MCPB sites of a system go in ONE run (otherwise two different HD1 would
clash in tleap); that is why with more than one open-shell metal it aborts: the
multiplicity of the whole cannot be decided on its own.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

from . import water, bonds, mcpb, metalsites, pdbio, reskey
from .defaults import default
from .errors import PreflightError, StageError
from .shell import copy_file

LOG = logging.getLogger("molechestra")

#: recipe version (if it changes, what was saved with the previous one is not
#: reused)
RECIPE = "mcpb-psi4-r1"
GROUP = "SITE"


def json_path(ctx) -> Path:
    return ctx.work / "mcpb_sites.json"


def load(ctx) -> dict | None:
    f = json_path(ctx)
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


# --------------------------------------------------------------------------- #
# MCPB input                                                                   #
# --------------------------------------------------------------------------- #
def _water_with_h(o: dict, metal: dict) -> list[dict]:
    """H of the coordinated water, pointing away from the metal (TIP3P: 0.9572
    A, 104.52 degrees). If they pointed towards the metal, the QM model would be
    absurd.

    The geometry is built by `water.hydrogens`, the same one the docking
    receptor has used since F188 (it used to be asked of `obabel -h`, which is
    not deterministic); here it is only translated into the dicts MCPB uses. The
    coordinates are the same as before, operation by operation."""
    xyz = water.hydrogens((o["x"], o["y"], o["z"]),
                          (metal["x"], metal["y"], metal["z"]))
    return [{"name": name, "element": "H", **dict(zip("xyz", p))}
            for name, p in zip(("H1", "H2"), xyz)]


def _protein_with_h(ctx, d: Path, protein_ff: str) -> Path:
    """protein_amber.pdb (heavy atoms, AMBER names already forced by
    'protonate') with ALL the H put in by tleap from the templates. The pdb2pqr
    H are not used: with a forced state (a His coordinating by NE2 -> HID)
    pdb2pqr may have left the H on the wrong N, BETWEEN the N and the metal."""
    from .s09_tleap import _modres_header
    from .shell import run_script
    out_path = d / "prot_H.pdb"
    lines = [f"source leaprc.protein.{protein_ff}", *_modres_header(ctx, protein_ff),
              f"m = loadpdb {ctx.paths.protein_amber.name}",
              f"savepdb m {out_path.relative_to(ctx.work).as_posix()}", "quit"]
    run_script("tleap -f - <<'EOF'\n" + "\n".join(lines) + "\nEOF",
               stage="param", work=ctx.work, name="tleap_mcpb_H", amber=True,
               tag="tleap")
    if not out_path.exists():
        raise StageError("[param] tleap could not add the protein H for MCPB "
                         "(see leap.log).")
    return out_path


def _residue_order(pdb: Path) -> list[tuple]:
    out, previous = [], None
    for at in pdbio.iter_atoms(pdb):
        k = (*reskey.of(at), at.resname)
        if k != previous:
            out.append(k)
            previous = k
    return out


def _mol2_ion(path: Path, el: str, q: int) -> None:
    path.write_text(
        f"@<TRIPOS>MOLECULE\n{el}\n    1     0     1     0     0\nSMALL\n"
        f"User Assigned Charge\n\n\n@<TRIPOS>ATOM\n"
        f"      1 {el:<4}        0.0000    0.0000    0.0000 {el:<4}"
        f"     1 {el:<4}     {q:9.6f}\n@<TRIPOS>BOND\n@<TRIPOS>SUBSTRUCTURE\n"
        f"     1 {el:<4}        1 TEMP              0 ****  ****    0 ROOT\n")


def _mol2_water(path: Path) -> None:
    """WAT.mol2 for naa_mol2files: MCPB demands it if there is a water in the
    site ("WAT is required in naa_mol2files", 5CPA). It only provides the types
    (OW/HW) and the starting charges (TIP3P): those of the site water are
    readjusted by the RESP of step 3, like those of the side chains."""
    path.write_text(
        "@<TRIPOS>MOLECULE\nWAT\n    3     2     1     0     0\nSMALL\n"
        "User Assigned Charge\n\n\n@<TRIPOS>ATOM\n"
        "      1 O           0.0000    0.0000    0.0000 OW        1 WAT"
        "      -0.834000\n"
        "      2 H1          0.9572    0.0000    0.0000 HW        1 WAT"
        "       0.417000\n"
        "      3 H2         -0.2400    0.9266    0.0000 HW        1 WAT"
        "       0.417000\n"
        "@<TRIPOS>BOND\n     1    1    2 1\n     2    1    3 1\n"
        "@<TRIPOS>SUBSTRUCTURE\n"
        "     1 WAT         1 TEMP              0 ****  ****    0 ROOT\n")


def input_text(ion_ids: list[int], mol2s: list[str], naa: list[str],
                  protein_ff: str, water_model: str, spin: int,
                  frcmods: list[str] | None = None,
                  additional: list[int] | None = None) -> str:
    lines = [f"original_pdb {GROUP}.pdb", f"group_name {GROUP}",
              f"cut_off {metalsites.CUTOFF_MCPB}",
              "ion_ids " + " ".join(map(str, ion_ids)),
              "ion_mol2files " + " ".join(mol2s)]
    if additional:
        # residues that enter the QM models without a bond to the metal (the
        # Cys of the heme c thioethers)
        lines.append("additional_resids " + " ".join(map(str, additional)))
    if naa:
        lines.append("naa_mol2files " + " ".join(naa))
    if frcmods:
        # an organic residue (the heme) typed with GAFF2, like the rest of the
        # system: MCPB has to read gaff2.dat and not gaff.dat (its default)
        lines += ["frcmod_files " + " ".join(frcmods), "gaff 2"]
    lines += [f"force_field {protein_ff}", f"water_model {water_model}",
               "software_version g16", "large_opt 0",
               f"smmodel_spin {spin}", f"lgmodel_spin {spin}"]
    return "\n".join(lines) + "\n"


def _heme_with_h(ctx, r: dict, d: Path) -> list[dict]:
    """The heavy atoms of the crystal heme + their H, and HEM.mol2/HEM.frcmod
    (GAFF2, AM1-BCC) for naa_mol2files, as in the official MCPB.py tutorial for
    the heme (antechamber -c bcc -nc -4).

    The H are put in by tleap with the HM1 template of the published package
    (hemo-cys-4zf6): ONLY the geometry of the H is taken from there (bond
    lengths and angles), not charges or types. The AM1-BCC charges are only the
    starting point: the RESP of MCPB step 3 readjusts the whole heme (it is
    entirely inside the large model). Single sqm point on the crystal geometry
    (SQM_SINGLE_POINT; the reason is in modres_param)."""
    from .modres_param import SQM_SINGLE_POINT
    from .s09_tleap import _stage_into_work
    from .shell import run_script
    pq = metalsites.PACKAGES["hemo-cys-4zf6"]
    tmpl, f_template = next((u, f) for u, f in pq["mol2"]
                                  if u.startswith("HM"))
    heavy = d / "hem_pesados.pdb"
    heavy.write_text("\n".join(
        pdbio.format_atom(pdbio.Atom("HETATM", i, x["name"], tmpl, "A", 1,
                                     x["x"], x["y"], x["z"], x["element"]),
                          serial=i)
        for i, x in enumerate(r["atoms"], 1)) + "\nTER\nEND\n")
    with_h = d / "hem_H.pdb"
    lines = ["source leaprc.gaff2", *metalsites.tleap_lines(
        [{"paquete": "hemo-cys-4zf6"}],
        lambda f: _stage_into_work(f, ctx.work)),
        f"m = loadpdb {heavy.relative_to(ctx.work).as_posix()}",
        f"savepdb m {with_h.relative_to(ctx.work).as_posix()}", "quit"]
    run_script("tleap -f - <<'FIN'\n" + "\n".join(lines) + "\nFIN",
               stage="param", work=ctx.work, name="tleap_hemo_H", amber=True,
               tag="tleap")
    if not with_h.exists():
        raise StageError("[param] tleap could not put in the heme H (see "
                         "leap.log).")
    # the element comes from the NAME (C*, N*, O*, H*: the heme without the Fe
    # has no two-letter elements): savepdb of tleap writes something derived
    # from the type in that column ('YA' for the N typed Y2-Y5) and antechamber
    # aborts
    heme_atoms = [{"name": a.name, "element": a.name.strip()[0],
               "x": a.x, "y": a.y, "z": a.z}
              for a in pdbio.iter_atoms(with_h)]
    n_h = sum(1 for a in heme_atoms if a["element"].upper() == "H")
    expected = sum(1 for n, _ in metalsites._mol2_atoms(
        metalsites.METAL_DIR / pq["dir"] / f_template) if n.startswith("H"))
    if n_h != expected:
        raise StageError(f"[param] the heme ended up with {n_h} H and the "
                         f"template has {expected}: check {with_h.name}.")
    hem = d / "HEM_H.pdb"
    hem.write_text("\n".join(
        pdbio.format_atom(pdbio.Atom("HETATM", i, x["name"], "HEM", "A", 1,
                                     x["x"], x["y"], x["z"], x["element"]),
                          serial=i)
        for i, x in enumerate(heme_atoms, 1)) + "\nEND\n")
    charge = int(r.get("carga_naa", metalsites.HEM_CHARGE_WITHOUT_FE))
    run_script(
        f"cd {d.relative_to(ctx.work).as_posix()}\n"
        f"antechamber -i HEM_H.pdb -fi pdb -o HEM.mol2 -fo mol2 -c bcc "
        f"-nc {charge} -at gaff2 -rn HEM -s 2 -pf y -ek \"{SQM_SINGLE_POINT}\"\n"
        "parmchk2 -i HEM.mol2 -f mol2 -o HEM.frcmod -s gaff2\n",
        stage="param", work=ctx.work, name="antechamber_hemo", amber=True,
        tag="antechamber")
    for f in ("HEM.mol2", "HEM.frcmod"):
        if not (d / f).exists():
            raise StageError(f"[param] antechamber/parmchk2 did not generate "
                             f"{f} of the heme (see "
                             "scripts/antechamber_hemo.sh).")
    return heme_atoms


# --------------------------------------------------------------------------- #
# Heme c (metalsites.HEME_C): link H in the QM, SG-CAB/CAC bonds in tleap      #
# --------------------------------------------------------------------------- #
#: H of the heme c unit by heavy atom, with the CCD names of HEC (its leaving
#: H1/H2, which the SG replace, and the carboxylic H2A/H2D are not built). The
#: link H of CAB/CAC (metalsites.HEME_C_LINK_H) are placed apart.
HEC_H_NAMES = {
    "CHA": ("HHA",), "CHB": ("HHB",), "CHC": ("HHC",), "CHD": ("HHD",),
    "CMA": ("HMA1", "HMA2", "HMA3"), "CAA": ("HAA1", "HAA2"),
    "CBA": ("HBA1", "HBA2"), "CMB": ("HMB1", "HMB2", "HMB3"),
    "CAB": ("HAB",), "CBB": ("HBB1", "HBB2", "HBB3"),
    "CMC": ("HMC1", "HMC2", "HMC3"), "CAC": ("HAC",),
    "CBC": ("HBC1", "HBC2", "HBC3"), "CMD": ("HMD1", "HMD2", "HMD3"),
    "CAD": ("HAD1", "HAD2"), "CBD": ("HBD1", "HBD2")}
#: C-H of the link H that caps CAB/CAC in the QM models, along C -> SG: the
#: CT-H1 r0 of parm10.dat (1.090 A)
LINK_CH = 1.09
#: atoms of the Cys that enter the junction fragment
_CYS_JUNCTION = ("CA", "CB", "HB2", "HB3", "SG")


def _cyx_types(protein_ff: str) -> dict[str, str]:
    """Types of the CYX atoms of the junction, read from the AmberTools .lib
    of the protein force field (in ff14SB the CB is '2C', not 'CT')."""
    import os
    home = os.environ.get("AMBERHOME") or os.environ.get("CONDA_PREFIX")
    lib = ("amino19.lib" if (protein_ff or "").lower() == "ff19sb"
           else "amino12.lib")
    f = Path(home or ".") / "dat" / "leap" / "lib" / lib
    m = re.search(r'!entry\.CYX\.unit\.atoms table.*?\n(.*?)!entry',
                  f.read_text(encoding="utf-8", errors="replace")
                  if f.exists() else "", re.DOTALL)
    types = {}
    for line in (m.group(1).strip().splitlines() if m else []):
        p = line.split()
        if len(p) >= 2 and p[0].strip('"') in _CYS_JUNCTION:
            types[p[0].strip('"')] = p[1].strip('"')
    if set(types) != set(_CYS_JUNCTION):
        raise StageError(f"[param] heme c: I cannot read the CYX types from "
                         f"{f} (AMBERHOME?).")
    return types


def _heme_c_with_h(ctx, r: dict, d: Path) -> list[dict]:
    """The heme c with its H and a link H on CAB and on CAC (towards the SG of
    its Cys, at LINK_CH), and HEC.mol2/HEC.frcmod (GAFF2, AM1-BCC on the
    crystal geometry, as the heme b) for naa_mol2files.

    The bond orders come from the `_chem_comp_bond` of HEC in the input mmCIF
    (ccd.py), the H are placed by RDKit on the crystal heavy atoms (the link H
    first, so that RDKit places the rest around it). The formal charges are
    read from the valences: an N with two single bonds once the Fe is out is an
    anionic one of the porphyrin, an O with one single bond is a carboxylate;
    the sum has to be HEC_CHARGE_WITHOUT_FE."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    from . import ccd
    from .modres_param import SQM_SINGLE_POINT
    from .shell import run_script
    cif = Path(getattr(ctx.args, "structure", "") or "")
    cbonds = ccd.component_bonds(cif, metalsites.HEME_C)
    if not cbonds:
        raise StageError(
            f"[param] heme c: the bond orders of HEC are read from the "
            f"`_chem_comp_bond` of the input mmCIF, and {cif.name or '(none)'} "
            "does not carry them. Use the mmCIF of the entry.")
    heavy = r["atoms"]
    idx = {x["name"]: i for i, x in enumerate(heavy)}
    rw = Chem.RWMol()
    for x in heavy:
        rw.AddAtom(Chem.Atom(x["element"].capitalize()))
    for b in cbonds:
        if b["a1"] in idx and b["a2"] in idx:
            rw.AddBond(idx[b["a1"]], idx[b["a2"]],
                       Chem.BondType.DOUBLE if b["order"] == 2
                       else Chem.BondType.SINGLE)
    for at in rw.GetAtoms():
        order = sum(bd.GetBondTypeAsDouble() for bd in at.GetBonds())
        if at.GetSymbol() == "N" and order == 2:
            at.SetFormalCharge(-1)
        elif at.GetSymbol() == "O" and order == 1:
            at.SetFormalCharge(-1)
    xyz = [np.array([x["x"], x["y"], x["z"]]) for x in heavy]
    links = []
    for t in r["tioeteres"]:
        c = idx[t["heme_atom"]]
        v = np.array(t["sg_xyz"]) - xyz[c]
        xyz.append(xyz[c] + LINK_CH * v / np.linalg.norm(v))
        h = rw.AddAtom(Chem.Atom(1))
        rw.AddBond(c, h, Chem.BondType.SINGLE)
        links.append((h, t["link_h"]))
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    charge = Chem.GetFormalCharge(mol)
    expected = int(r.get("carga_naa", metalsites.HEC_CHARGE_WITHOUT_FE))
    if charge != expected:
        raise StageError(
            f"[param] heme c: the `_chem_comp_bond` of HEC gives a charge of "
            f"{charge} without the Fe, and the model is {expected} (porphyrin "
            "2-, both propionates 2-). Check the HEC of the input file.")
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, Point3D(*map(float, p)))
    mol.AddConformer(conf, assignId=True)
    molh = Chem.AddHs(mol, addCoords=True)
    pos = molh.GetConformer()
    out = [dict(x) for x in heavy]
    link_name = dict(links)
    used: dict[str, int] = {}
    for at in molh.GetAtoms():
        if at.GetSymbol() != "H":
            continue
        p = pos.GetAtomPosition(at.GetIdx())
        if at.GetIdx() in link_name:
            name = link_name[at.GetIdx()]
        else:
            parent = heavy[at.GetNeighbors()[0].GetIdx()]["name"]
            names = HEC_H_NAMES.get(parent, ())
            k = used.get(parent, 0)
            if k >= len(names):
                raise StageError(f"[param] heme c: {parent} got more H than "
                                 f"the CCD gives it ({names}).")
            used[parent] = k + 1
            name = names[k]
        out.append({"name": name, "element": "H", "x": p.x, "y": p.y,
                    "z": p.z})
    short = {p: n for p, n in HEC_H_NAMES.items() if used.get(p, 0) != len(n)}
    if short:
        raise StageError(f"[param] heme c: H missing on {sorted(short)}.")
    hec = d / "HEC_H.pdb"
    hec.write_text("\n".join(
        pdbio.format_atom(pdbio.Atom("HETATM", i, x["name"], "HEC", "A", 1,
                                     x["x"], x["y"], x["z"], x["element"]),
                          serial=i)
        for i, x in enumerate(out, 1)) + "\nEND\n")
    run_script(
        f"cd {d.relative_to(ctx.work).as_posix()}\n"
        f"antechamber -i HEC_H.pdb -fi pdb -o HEC.mol2 -fo mol2 -c bcc "
        f"-nc {expected} -at gaff2 -rn HEC -s 2 -pf y "
        f"-ek \"{SQM_SINGLE_POINT}\"\n"
        "parmchk2 -i HEC.mol2 -f mol2 -o HEC.frcmod -s gaff2\n",
        stage="param", work=ctx.work, name="antechamber_hemo_c", amber=True,
        tag="antechamber")
    for f in ("HEC.mol2", "HEC.frcmod"):
        if not (d / f).exists():
            raise StageError(f"[param] antechamber/parmchk2 did not generate "
                             f"{f} of the heme c (see "
                             "scripts/antechamber_hemo_c.sh).")
    links = {t["link_h"]: t["heme_atom"] for t in r["tioeteres"]}
    strip_link_h(d / "HEC.mol2", links)
    run_script(
        f"cd {d.relative_to(ctx.work).as_posix()}\n"
        "parmchk2 -i HEC.mol2 -f mol2 -o HEC.frcmod -s gaff2\n",
        stage="param", work=ctx.work, name="parmchk2_hemo_c", amber=True,
        tag="parmchk2")
    return [x for x in out if x["name"] not in links]


def strip_link_h(mol2: Path, links: dict[str, str]) -> None:
    """The link H only serve antechamber (AM1-BCC needs a closed molecule):
    in MCPB the heme goes WITHOUT them, bound to the SG of the Cys, which
    enter the QM models as metal-site residues (`additional_resids`). Their
    AM1-BCC charge (only a starting point: the RESP refits the heme) goes to
    CAB/CAC, so the unit stays at its integer charge. The H of CAB/CAC were
    typed with the link H in place of the S: with the S, GAFF2's own rule
    gives h1 ("H bonded to aliphatic carbon with 1 electrwd. group",
    gaff2.dat), not hc (review of 2026-11-23)."""
    from . import mol2io
    atoms, bond_list = mol2io.read(mol2)
    by_name = {a["name"]: a for a in atoms}
    by_id = {a["id"]: a for a in atoms}
    for hl, c in links.items():
        if hl not in by_name:
            raise StageError(f"[param] heme c: {hl} is not in {mol2.name}.")
        by_name[c]["charge"] += by_name[hl]["charge"]
    for i, j, _ in bond_list:
        for x, y in ((by_id[i], by_id[j]), (by_id[j], by_id[i])):
            if (x["name"] in links.values() and y["type"] == "hc"
                    and y["name"] not in links):
                y["type"] = "h1"
    mol2io.write(mol2, [a for a in atoms if a["name"] not in links],
                 bond_list, "HEC")


def heme_c_finish(ctx, d: Path, data: dict, sites: list[dict]) -> dict:
    """After MCPB, for a heme c: the SG(Cys)-CAB/CAC bonds are declared, and
    their terms (S-c3, 2C-S-c3, X-S-c3-X...) come from parmchk2 over a
    fragment with the real types (the Cys with those of its unit, the heme
    with those of the MCPB unit), filtered as modres_param does (only terms
    with a GAFF type). The Cys went into the QM models as metal-site residues
    (`additional_resids`), so MCPB already gave them RESP charges and their
    own units."""
    from . import mol2io
    from .modres_param import filter_frcmod
    from .shell import run_script
    thio = [t for s in sites for r in s["residuos"]
            for t in r.get("tioeteres", [])]
    if not thio:
        return data
    need = {t["heme_atom"] for t in thio}
    heme = next((e for e in data["extra"]
                 if need <= {a["name"] for a in e["atoms"]}
                 and "FE" not in {a["name"] for a in e["atoms"]}), None)
    if heme is None:
        raise StageError("[param] heme c: no MCPB residue carries "
                         f"{sorted(need)}.")
    unit = heme["resname"]
    src = next(f for u, f in data["mol2"] if u == unit)
    kept, bond_list = mol2io.read(ctx.work / src)
    by_name = {a["name"]: a for a in kept}
    final = {k: u["unidad"]
             for k, u in reskey.index(data["unidades"]).items()}
    unit_mol2 = dict((u, f) for u, f in data["mol2"])
    # --- the junction: fragment + parmchk2 + filter ---
    ids = {a["id"]: a for a in kept}
    neigh: dict[str, list[str]] = {}
    for i, j, _ in bond_list:
        if i in ids and j in ids:
            neigh.setdefault(ids[i]["name"], []).append(ids[j]["name"])
            neigh.setdefault(ids[j]["name"], []).append(ids[i]["name"])
    frag, fbonds = [], []

    def add(name, t):
        frag.append({"id": len(frag) + 1, "name": name, "x": 0.0, "y": 0.0,
                     "z": 0.0, "type": t, "charge": 0.0})
        return len(frag)
    cyx = _cyx_types(default(ctx.args, "protein_ff"))
    for t in thio:
        c = t["heme_atom"]
        cu = final.get(reskey.of(t))
        ty = dict(cyx)
        if cu and cu in unit_mol2:            # the MCPB unit of that Cys
            ty.update({a["name"]: a["type"] for a in mol2io.read(
                ctx.work / unit_mol2[cu])[0] if a["name"] in ty})
        i = {n: add(n, ty[n]) for n in ty}
        fbonds += [(i["CA"], i["CB"], "1"), (i["CB"], i["HB2"], "1"),
                   (i["CB"], i["HB3"], "1"), (i["CB"], i["SG"], "1")]
        i[c] = add(c, by_name[c]["type"])
        fbonds.append((i["SG"], i[c], "1"))
        for n in neigh.get(c, []):            # CAB: C3B, CBB, HAB
            i[n] = add(n, by_name[n]["type"])
            fbonds.append((i[c], i[n], "1"))
        # one shell more: the dihedrals of the retyped H (h1-c3-cd-cd...)
        for n in list(neigh.get(c, [])):
            for m in neigh.get(n, []):
                if m not in i:
                    i[m] = add(m, by_name[m]["type"])
                    fbonds.append((i[n], i[m], "1"))
    frag_mol2 = d / "hemo_c_junction.mol2"
    mol2io.write(frag_mol2, frag, fbonds, "JNC")
    raw = d / "hemo_c_junction_raw.frcmod"
    run_script(f"cd {d.relative_to(ctx.work).as_posix()}\n"
               f"parmchk2 -i {frag_mol2.name} -f mol2 -s gaff2 -a Y "
               f"-o {raw.name}\n", stage="param", work=ctx.work,
               name="parmchk2_hemo_c_junction", amber=True, tag="parmchk2")
    filtered, stats = filter_frcmod(raw.read_text(encoding="utf-8"))
    junction = d / "hemo_c_junction.frcmod"
    junction.write_text(filtered, encoding="utf-8")
    if stats.get("penalidades"):
        LOG.warning("param: heme c: weak parmchk2 analogies in the SG-heme "
                    "junction: %s", stats["penalidades"])
    data["frcmod"].append(f"mcpb/{junction.name}")
    # --- the bonds SG(Cys) - CAB/CAC ---
    for t in thio:
        k = reskey.of(t)
        data["bonds"].append({
            "a": {"chain": t["chain"], "resseq": t["resseq"],
                  "icode": t["icode"], "resname": final.get(k, "CYX"),
                  "atom": "SG"},
            "b": {"chain": heme["chain"], "resseq": heme["resseq"],
                  "icode": "", "resname": unit, "atom": t["heme_atom"]}})
    return data


# --------------------------------------------------------------------------- #
# Multiheme: one heme c through MCPB, its parameters to the equivalent ones   #
# --------------------------------------------------------------------------- #
# MCPB cannot take several open-shell Fe in one run (their coupling is not
# decided on its own), and one QM per heme would be days. The hemes c of a
# multiheme cytochrome with the SAME chemistry (state of the Fe, axial
# ligands by role, the two thioethers, the same atoms) get the parameters of
# the first one: the same transfer molechestra already does with ZAFF and with
# --mcpb-reuse-similar, declared in 'methods'.


def _heme_c_site_parts(site: dict) -> tuple[dict, dict, dict]:
    """(Fe residue, heme residue, {role: (chain, resseq, icode)}) of a heme c
    site. Roles: 'T:CAB'/'T:CAC' for the thioether Cys, '<class>:motif' for
    the axial ligand that follows the CAC Cys in the chain (the H of CXXCH)
    and '<class>:distal' for the other one."""
    fe, heme = site["residuos"][0], site["residuos"][-1]
    roles = {f"T:{t['heme_atom']}": reskey.of(t)
             for t in heme["tioeteres"]}
    cac = roles["T:CAC"]
    for lig in site["ligandos"]:
        if lig["clase"] not in ("HD", "HE", "M") or "chain" not in lig:
            continue
        key = reskey.of(lig)
        pos = ("motif" if (key[0], key[1]) == (cac[0], cac[1] + 1)
               else "distal")
        role = f"{lig['clase']}:{pos}"
        if role in roles:
            raise StageError(
                f"[param] heme c: two axial ligands with the same role "
                f"({role}) in {site['descripcion']}: the hemes cannot be "
                "matched one to one. Use 'molechestra mcpb' with a hand-written "
                "input.")
        roles[role] = key
    return fe, heme, roles


def _heme_c_signature(site: dict) -> tuple:
    fe, heme, roles = _heme_c_site_parts(site)
    return (fe["carga_metal"], fe["multiplicidad"], tuple(sorted(roles)),
            tuple(sorted(a["name"] for a in heme["atoms"])))


def _heme_label(site: dict) -> str:
    """CHAIN:NUM of the crystal HEC of a heme c site (its `consume`)."""
    c = next(x for x in site["consume"] if x[-1] == metalsites.HEME_C)
    return f"{c[0]}:{c[1]}{c[2] or ''}"


def split_heme_c(sites: list[dict], reference: str | None = None
                 ) -> tuple[list[dict], list[dict]]:
    """With several hemes c: (the one that goes to MCPB, the equivalent ones
    that will receive its parameters). `reference` (--heme-reference
    CHAIN:NUM) picks the computed one; by default it is the first in the
    order of the structure. Aborts if they are not all equivalent, if the
    reference is not one of them or if another MCPB site comes with them."""
    hemes = [s for s in sites if any(r.get("naa") == "hemo_c"
                                     for r in s["residuos"])]
    if reference and not hemes:
        raise StageError(f"[param] --heme-reference {reference}: there is no "
                         "heme c built with MCPB in this system.")
    if len(hemes) < 2:
        if reference and _heme_label(hemes[0]) != str(reference).strip():
            raise StageError(
                f"[param] --heme-reference {reference} is not the heme c of "
                f"this system ({_heme_label(hemes[0])}).")
        return sites, []
    if len(hemes) != len(sites):
        raise StageError(
            "[param] several hemes c and another MCPB site in the same "
            "system: they cannot go into one MCPB run. Use 'molechestra mcpb' "
            "with a hand-written input.")
    if reference:
        tok = str(reference).strip()
        match = [s for s in hemes if _heme_label(s) == tok]
        if not match:
            raise StageError(
                f"[param] --heme-reference {tok} is not one of the hemes c "
                "of this system: " + ", ".join(_heme_label(s) for s in hemes)
                + ".")
        hemes = match + [s for s in hemes if s is not match[0]]
    ref = _heme_c_signature(hemes[0])
    different = [s["descripcion"] for s in hemes[1:]
                 if _heme_c_signature(s) != ref]
    if different:
        raise StageError(
            "[param] the hemes c of this system are not all equivalent "
            f"(state of the Fe, axial ligands or atoms): {different} against "
            f"{hemes[0]['descripcion']}. Only equivalent hemes receive the "
            "parameters of the one computed; this system needs 'molechestra mcpb' "
            "with a hand-written input.")
    LOG.warning("param: %d hemes c with the same chemistry: the QM is done "
                "for %s (%s; %s) and its parameters go to the other %d. It is "
                "a parameter transfer, like ZAFF: 'methods' declares it.",
                len(hemes), _heme_label(hemes[0]), hemes[0]["descripcion"],
                "--heme-reference" if reference else
                "the first in the structure", len(hemes) - 1)
    return [hemes[0]], hemes[1:]


def clone_heme_c(ctx, data: dict, rep: dict, clones: list[dict]) -> dict:
    """The units, residues and bonds of the heme c computed by MCPB, repeated
    for each equivalent heme: its residues take the units of the residue with
    the same role, its Fe and heme enter with their crystal heavy atoms (tleap
    builds the H from the unit), and every bond of the computed site is
    translated by role. A bond to a residue outside the site (the peptide
    bonds MCPB declares) is translated by its position in the chain."""
    order = [(c, r, i) for c, r, i, _ in _residue_order(ctx.paths.protein_amber)]
    resname = {(c, r, i): rn for c, r, i, rn in
               _residue_order(ctx.paths.protein_amber)}
    pos = {k: n for n, k in enumerate(order)}
    fe0, heme0, roles0 = _heme_c_site_parts(rep)
    unit_of = {k: u["unidad"]
               for k, u in reskey.index(data["unidades"]).items()}
    extra_of = {(e["chain"], e["resseq"]): e for e in data["extra"]}
    fe0_k, heme0_k = ((fe0["chain"], fe0["resseq"]),
                      (heme0["chain"], heme0["resseq"]))
    if fe0_k not in extra_of or heme0_k not in extra_of:
        raise StageError("[param] heme c: the MCPB residues of the computed "
                         "heme are not where expected.")
    site_bonds = [b for b in data["bonds"]]

    def end_key(x):
        return reskey.of(x)
    report = []
    for site in clones:
        fe, heme, roles = _heme_c_site_parts(site)
        keymap = {roles0[r]: roles[r] for r in roles0}
        res_map = {reskey.of(fe0): reskey.of(fe),
                   reskey.of(heme0): reskey.of(heme)}
        for k0, k in keymap.items():
            if k0 in unit_of:
                data["unidades"].append({"chain": k[0], "resseq": k[1],
                                         "icode": k[2],
                                         "resname": resname.get(k, "?"),
                                         "unidad": unit_of[k0]})
        for r0, r in ((fe0, fe), (heme0, heme)):
            e0 = extra_of[(r0["chain"], r0["resseq"])]
            data["extra"].append({
                "chain": r["chain"], "resseq": r["resseq"], "icode": "",
                "resname": e0["resname"],
                "atoms": [dict(a, element=(a.get("element") or "").upper())
                          for a in r["atoms"]
                          if (a.get("element") or "").upper() != "H"]})
        allmap = {**keymap, **res_map}
        for b in site_bonds:
            ka, kb = end_key(b["a"]), end_key(b["b"])
            if ka not in allmap and kb not in allmap:
                continue
            new = {}
            for side, k, other in (("a", ka, kb), ("b", kb, ka)):
                if k in allmap:
                    nk = allmap[k]
                    new[side] = dict(b[side], chain=nk[0], resseq=nk[1],
                                     icode=nk[2])
                    continue
                # a neighbour in the chain: the same offset from its partner
                if other not in keymap or k not in pos or other not in pos:
                    raise StageError(
                        f"[param] heme c: the bond {b} of the computed heme "
                        "cannot be translated to the equivalent ones.")
                n = pos[keymap[other]] + pos[k] - pos[other]
                if not 0 <= n < len(order) or order[n][0] != keymap[other][0]:
                    raise StageError(
                        f"[param] heme c: the neighbour of {keymap[other]} "
                        "needed for a bond does not exist in the chain.")
                nk = order[n]
                new[side] = dict(b[side], chain=nk[0], resseq=nk[1],
                                 icode=nk[2], resname=unit_of.get(
                                     nk, resname.get(nk, b[side]["resname"])))
            data["bonds"].append({"a": new["a"], "b": new["b"]})
        d0 = {l["atom"] + "@" + str(l.get("resseq", "")): l["dist"]
              for l in rep["ligandos"] if l.get("metal_atom")}
        report.append({"hemo": _heme_label(site),
                       "sitio": site["descripcion"],
                       "fe_ligando": sorted(l["dist"] for l in site["ligandos"]
                                            if l.get("metal_atom")),
                       "fe_ligando_origen": sorted(d0.values())})
        LOG.info("param: heme c %s -> parameters of the computed one; Fe-L "
                 "(A) %s against %s in the computed one.", report[-1]["hemo"],
                 report[-1]["fe_ligando"], report[-1]["fe_ligando_origen"])
    # a neighbour of one heme can be a renamed residue of another one (2CTH:
    # His34 is the CXXCH His of a heme and the residue before the distal His35
    # of another): every endpoint takes its FINAL unit
    final = {k: u["unidad"]
             for k, u in reskey.index(data["unidades"]).items()}
    for b in data["bonds"]:
        for side in ("a", "b"):
            k = end_key(b[side])
            if k in final:
                b[side] = dict(b[side], resname=final[k])
    seen, unique = set(), []
    for b in data["bonds"]:
        k = frozenset((end_key(b[s]) + (b[s]["atom"],)) for s in ("a", "b"))
        if k not in seen:
            seen.add(k)
            unique.append(b)
    data["bonds"] = unique
    data["hemos_transferidos"] = {
        "origen": _heme_label(rep), "a": report}
    return data


def build_input(ctx, sites: list[dict], d: Path) -> tuple[Path, dict]:
    """SITE.pdb + SITE.in + the mol2 of the ions. Returns (input, map) where the
    map translates the SITE.pdb residue number into ours."""
    a = ctx.args
    protein_ff = default(a, "protein_ff")
    water_model = default(a, "water").upper()
    prot_h = _protein_with_h(ctx, d, protein_ff)
    ours_list = _residue_order(ctx.paths.protein_amber)
    theirs_list = _residue_order(prot_h)
    if len(ours_list) != len(theirs_list):
        raise StageError(f"[param] tleap returned {len(theirs_list)} protein "
                         f"residues and protein_amber.pdb has {len(ours_list)}.")
    mapping = {"proteina": {}, "extra": {}}
    lines, serial, n = [], 0, 0
    previous = None
    for at in pdbio.iter_atoms(prot_h):
        k = (*reskey.of(at), at.resname)
        if k != previous:
            n += 1
            previous = k
            c, r, i, rn = ours_list[n - 1]
            mapping["proteina"][n] = {"chain": c, "resseq": r, "icode": i,
                                   "resname": rn}
        serial += 1
        lines.append(pdbio.format_atom(pdbio.Atom(
            "ATOM", serial, at.name, at.resname, "A", n, at.x, at.y, at.z,
            at.element), serial=serial))
    lines.append("TER")
    ion_ids, mol2s, naa_orig = [], [], []
    for si, s in enumerate(sites):
        metal = s["residuos"][0]["atoms"][0]
        for ri, r in enumerate(s["residuos"]):
            n += 1
            mapping["extra"][n] = {"sitio": si, "residuo": ri}
            ats = list(r["atoms"])
            if r.get("naa") == "hemo":                   # porphyrin + its H
                ats = _heme_with_h(ctx, r, d)
                naa_orig.append(("HEM.mol2", "HEM.frcmod"))
            elif r.get("naa") == "hemo_c":    # heme c + its H + link H
                ats = _heme_c_with_h(ctx, r, d)
                naa_orig.append(("HEC.mol2", "HEC.frcmod"))
            elif ri > 0:                                 # water: + its H
                ats = ats + _water_with_h(ats[0], metal)
            for x in ats:
                serial += 1
                rn = (metal["element"].upper() if ri == 0
                      else r["resname"] if r.get("naa") else "WAT")
                name = metal["element"].upper() if ri == 0 else x["name"]
                if ri == 0:
                    ion_ids.append(serial)
                lines.append(pdbio.format_atom(pdbio.Atom(
                    "HETATM", serial, name, rn, "A", n, x["x"], x["y"],
                    x["z"], x["element"]), serial=serial))
            lines.append("TER")
        el = metal["element"].upper()
        f = f"{el}.mol2"
        if f not in mol2s:
            _mol2_ion(d / f, el, int(s["residuos"][0]["carga_metal"]))
            mol2s.append(f)
    (d / f"{GROUP}.pdb").write_text("\n".join(lines) + "\nEND\n")

    mults = [int(s["residuos"][0]["multiplicidad"]) for s in sites]
    open_shell = [m for m in mults if m != 1]
    if len(open_shell) > 1:
        raise StageError(
            "[param] there is more than one open-shell metal for MCPB "
            f"(multiplicities {mults}). The multiplicity of the joint model "
            "(ferro/antiferro coupling) cannot be decided on its own: build "
            "that system with 'molechestra mcpb' and a hand-written input.")
    spin = open_shell[0] if open_shell else 1
    naa = [m for m, _ in naa_orig]
    if any(not r.get("naa") for s in sites for r in s["residuos"][1:]):
        _mol2_water(d / "WAT.mol2")
        naa.append("WAT.mol2")
    input_file = d / f"{GROUP}.in"
    # heme c: the Cys of the thioethers go into the QM models (SITE numbers)
    thio = {reskey.of(t) for s in sites
            for r in s["residuos"] for t in r.get("tioeteres", [])}
    additional = sorted(n for n, v in mapping["proteina"].items()
                        if reskey.of(v) in thio)
    if len(additional) != len(thio):
        raise StageError("[param] heme c: the Cys of the thioethers are not "
                         "all in the protein that goes to MCPB.")
    input_file.write_text(input_text(ion_ids, mol2s, naa, protein_ff, water_model, spin,
                                     frcmods=[f for _, f in naa_orig],
                                     additional=additional))
    return input_file, mapping


# --------------------------------------------------------------------------- #
# What MCPB -s 4 leaves behind                                                 #
# --------------------------------------------------------------------------- #
def read_tleap_in(path: Path) -> dict:
    types, mol2, frcmod, bonds = [], [], [], []
    inside = False
    for l in path.read_text().splitlines():
        s = l.strip()
        if s.startswith("addAtomTypes"):
            inside = True
            continue
        if inside:
            if s == "}":
                inside = False
                continue
            p = [x.strip('"') for x in s.strip("{} ").split()]
            if len(p) == 3:
                types.append(p)
            continue
        p = s.split()
        if len(p) == 4 and p[1] == "=" and p[2] == "loadmol2":
            mol2.append([p[0], p[3]])
        elif len(p) == 2 and p[0] == "loadamberparams":
            frcmod.append(p[1])
        elif len(p) == 3 and p[0] == "bond":
            a = p[1].split(".")
            b = p[2].split(".")
            bonds.append([int(a[1]), a[2], int(b[1]), b[2]])
    return {"tipos": types, "mol2": mol2, "frcmod": frcmod, "bonds": bonds}


def _with_element(atoms: list[dict], site_residue: dict, ri: int) -> list[dict]:
    """F186: MCPB writes the metal (and the water) of SITE_mcpbpy.pdb without an
    element column (4AZU: CU of the CU1 unit). The element comes from the site
    molechestra detected: the metal is atom 0 of residue 0; the rest, by name among
    the atoms of the site; the H molechestra added to the water, H. If there is
    nowhere to take it from, it is left empty (it is not guessed)."""
    ref = site_residue.get("atoms") or []
    by_name = {a["name"].strip().upper(): (a.get("element") or "").strip()
                  for a in ref}
    out = []
    for a in atoms:
        el = (a.get("element") or "").strip()
        if not el:
            if ri == 0 and len(atoms) == 1 and ref:
                el = (ref[0].get("element") or "").strip()
            else:
                el = by_name.get(a["name"].strip().upper(), "")
            if not el and ri > 0 and re.fullmatch(r"H\d*", a["name"].strip()):
                el = "H"
        out.append(dict(a, element=el.upper()))
    return out


def translate(d: Path, mapping: dict, sites: list[dict]) -> dict:
    """From what MCPB uses (SITE.pdb numbering) to ours."""
    tl = read_tleap_in(d / f"{GROUP}_tleap.in")
    theirs = {}                                   # resseq -> (resname, atoms)
    for at in pdbio.iter_atoms(d / f"{GROUP}_mcpbpy.pdb"):
        r = theirs.setdefault(at.resseq, {"resname": at.resname, "atoms": []})
        r["atoms"].append({"name": at.name, "element": at.element,
                           "x": at.x, "y": at.y, "z": at.z})
    units, extra = [], []
    for n, ours in mapping["proteina"].items():
        n = int(n)
        rn = theirs.get(n, {}).get("resname")
        if rn and rn != ours["resname"]:
            units.append(dict(ours, unidad=rn))
    for n, ref in mapping["extra"].items():
        r = theirs[int(n)]
        s = sites[ref["sitio"]]["residuos"][ref["residuo"]]
        extra.append({"chain": s["chain"], "resseq": s["resseq"], "icode": "",
                      "resname": r["resname"],
                      "atoms": _with_element(r["atoms"], s, ref["residuo"])})
    final = {int(k): dict(v, resname=next(
        (u["unidad"] for u in units
         if reskey.of(u) == reskey.of(v)), v["resname"]))
        for k, v in mapping["proteina"].items()}
    for n, ref in mapping["extra"].items():
        e = extra[list(mapping["extra"]).index(n)]
        final[int(n)] = {"chain": e["chain"], "resseq": e["resseq"],
                         "icode": "", "resname": e["resname"]}
    bonds, foreign = [], []
    from_site = {int(n) for n, v in mapping["proteina"].items()
                 if any(reskey.of(u) == reskey.of(v)
                        for u in units)} | {int(n) for n in mapping["extra"]}
    for ra, xa, rb, xb in tl["bonds"]:
        if ra not in final or rb not in final:
            raise StageError(f"[param] MCPB declares a bond with residue "
                             f"{ra if ra not in final else rb} of {GROUP}.pdb "
                             "that could not be translated.")
        b = {"a": dict(final[ra], atom=xa), "b": dict(final[rb], atom=xb)}
        # F89: MCPB declares every S-S of the protein; those that do not touch
        # the site are already declared by molechestra (F56) and are not part of the
        # metal model
        if xa == xb == "SG" and ra not in from_site and rb not in from_site:
            foreign.append(b)
            continue
        bonds.append(b)
    ions = [f for f in tl["frcmod"] if not Path(f).name.startswith("frcmod.ions")]
    return {"unidades": units, "extra": extra, "tipos": tl["tipos"],
            "mol2": [[u, f"mcpb/{f}"] for u, f in tl["mol2"]],
            "frcmod": [f"mcpb/{f}" for f in ions if (d / f).exists()],
            "bonds": bonds, "ajenos": foreign}


def complete_summary(summary: dict, d: Path, input_file: Path, a) -> dict:
    """F90: a site reused from the library brings the summary of its
    listo.json, which may not have 'ezaff_fuera' (saved before the F86
    review): with empirical constants it is recomputed from the frcmod, so that
    the warning and 'methods' declare the extrapolation."""
    # F93: `in` let through a key that was present with a null value (the 5CPA
    # from before F90). An empty list IS a datum: it was looked at and there is
    # nothing.
    if mcpb.constants_step(a) != "2e" or summary.get("ezaff_fuera") is not None:
        return summary
    return dict(summary, ezaff_fuera=mcpb.outside_ezaff(d, input_file))


def check_foreign(foreign: list[dict], previous_bonds: list[dict]) -> None:
    """F89: an S-S that MCPB sees and molechestra did not declare (F56) is a
    discrepancy between the two: it aborts instead of losing it."""
    def k(e):
        return frozenset((*reskey.of(x), x["atom"])
                         for x in (e["a"], e["b"]))
    present = {k(e) for e in previous_bonds if e.get("tipo") == "disulfuro"}
    missing = [e for e in foreign if k(e) not in present]
    if missing:
        raise StageError(
            "[param] MCPB declares disulfide bridge(s) that protonate did not "
            "detect: " + ", ".join(
                f"{e['a']['chain']}{e['a']['resseq']}-{e['b']['chain']}"
                f"{e['b']['resseq']}" for e in missing)
            + ". Check --ss-cutoff or the geometry of those Cys.")
    if foreign:
        LOG.info("param: %d disulfide(s) of the MCPB tleap.in already declared "
                 "by molechestra: they are not repeated as site bonds (F89).",
                 len(foreign))


# --------------------------------------------------------------------------- #
# Stage                                                                        #
# --------------------------------------------------------------------------- #
SAVE = ("*.mol2", f"{GROUP}_mcpbpy.frcmod", f"{GROUP}_tleap.in",
           f"{GROUP}_mcpbpy.pdb", "psi4_mcpb.json", f"{GROUP}.in", "*.frcmod")


def exact_key(d: Path, input_file: Path, sites: list[dict], a) -> str:
    """Key of the complete artefact in the library: the model, the MCPB input,
    the .mol2 of the metal, the recipe and the METHOD used.

    It records the method with the literal value and not "whether it is the
    default": absence == Seminario, presence == gaff2. That way it stays
    unambiguous even if the default water angle depends on the mode (F87
    amendment), and the key of an entry already saved with Seminario does not
    change. A run that TODAY resolves to gaff2 (empirical + no-opt without the
    flag) has another key: it cannot reuse the exact frcmod of a site computed
    with Seminario; it reaches that site as "similar" (F96: charges only,
    frcmod recomputed)."""
    h = hashlib.sha256()
    for f in (d / f"{GROUP}.pdb", input_file):
        h.update(f.read_bytes())
    metals = {s["residuos"][0]["atoms"][0]["element"].upper() for s in sites}
    for f in sorted(d.glob("*.mol2")):
        if f.name[:-5].upper() in metals:
            h.update(f.read_bytes())
    h.update(RECIPE.encode())
    h.update(str(getattr(a, "mcpb_no_opt", False)).encode())
    if mcpb.constants_step(a) != "2":
        h.update(f"constantes={mcpb.constants_step(a)}".encode())
    if mcpb.water_angle(a) != "seminario":                       # F87
        h.update(f"agua={mcpb.water_angle(a)}".encode())
    return h.hexdigest()[:16]


def prepare(ctx) -> dict | None:
    """Called from 'param'. Leaves mcpb_sites.json and the 'mcpb' bonds."""
    p = ctx.paths
    a = ctx.args
    sites = [s for s in metalsites.load(p.metal_sites_json)
              if s.get("paquete") == "mcpb"]
    if not sites and getattr(a, "heme_reference", None):
        raise StageError(f"[param] --heme-reference {a.heme_reference}: there "
                         "is no heme c built with MCPB in this system (it "
                         "needs --metal-sites mcpb).")
    if not sites:
        if json_path(ctx).exists():
            json_path(ctx).unlink()
        bonds.replace_type(p.bonds_json, "mcpb", [])
        return None
    # multiheme: one heme c goes to MCPB, the equivalent ones get its parameters
    sites, heme_clones = split_heme_c(sites, getattr(a, "heme_reference",
                                                    None))
    check_method(sites, a)
    d = ctx.work / "mcpb"
    d.mkdir(exist_ok=True)
    input_file, mapping = build_input(ctx, sites, d)

    key = exact_key(d, input_file, sites, a)
    protein_ff = default(a, "protein_ff")
    water_model = default(a, "water").upper()
    cq = chemical_key(sites, protein_ff, water_model,
                       bool(getattr(a, "mcpb_no_opt", False)),
                       constants=mcpb.constants_step(a),
                       water_angle_method=mcpb.water_angle(a))
    root = saved = None
    if not getattr(a, "no_param_cache", False):
        from .paramcache import ParamLibrary
        try:
            root = ParamLibrary(getattr(a, "params_dir", None)).root \
                / "metal_mcpb"
            saved = root / key
        except (PreflightError, StageError, OSError) as e:
            LOG.warning("param: no library (%s): MCPB will not be saved", e)
    transferred = None
    listo = None      # the listo.json this run read or wrote (F380 guard)
    similar = (find_similar(root, cq[0]) if (root and cq) else None)
    if (saved and (saved / "listo.json").exists()
            and not getattr(a, "refresh_params", False)):
        summary, listo = _reuse_site(saved, d, input_file, a)
    elif (similar and getattr(a, "mcpb_reuse_similar", False)
          and not getattr(a, "refresh_params", False)):
        pl = json.loads((similar / "plantilla.json").read_text(encoding="utf-8"))
        summary, what = apply_transfer(
            d, similar, input_file, a, pl,
            has_water=any(len(s["residuos"]) > 1 for s in sites))
        order = [{"chain": c, "resseq": r, "icode": i, "resname": rn}
                 for c, r, i, rn in _residue_order(p.protein_amber)]
        data = transfer(pl, sites, order)
        transferred = {"origen": pl.get("origen"), "clave": similar.name,
                       "clave_quimica": cq[0], "especie": cq[1], "que": what,
                       # F101: the M-L of the donor and of this system
                       "distancias": summary.pop("distancias_transferencia",
                                                 None)}
        LOG.warning("param: MCPB site TRANSFERRED (--mcpb-reuse-similar) from "
                    "'%s' (%s): same chemistry (%s), no QM; what was "
                    "transferred: %s. It is a parameter transfer between "
                    "proteins: 'methods' declares it.", pl.get("origen"),
                    similar, cq[1],
                    "the charges (the constants were recomputed with the "
                    "geometry of this system)" if what == "cargas"
                    else "every parameter of the site")
    else:
        if similar:
            LOG.info("param: there is a site with the SAME chemistry already "
                     "computed (%s, from '%s'): with --mcpb-reuse-similar it "
                     "would be reused without QM. It is computed from "
                     "scratch.", cq[1], json.loads(
                         (similar / "plantilla.json").read_text(
                             encoding="utf-8")).get("origen"))
        elif getattr(a, "mcpb_reuse_similar", False):
            LOG.info("param: --mcpb-reuse-similar: there is no site in the "
                     "library with the same chemistry (%s). It is computed "
                     "from scratch.",
                     cq[1] if cq else "more than one site: not transferable")
        from . import resp
        ok, why = resp.available(a)
        if not ok:
            raise PreflightError(f"[param] --metal-sites mcpb needs Psi4: "
                                 f"{why}")
        LOG.warning("param: %d metal site(s) are built with MCPB.py + "
                    "Psi4. It is real QM (%s): from one to several hours. "
                    "It is saved and not repeated.", len(sites),
                    "ESP" if not mcpb.needs_hessian(a)
                    else ("" if getattr(a, "mcpb_no_opt", False)
                          else "optimisation + ") + "Hessian + ESP")
        summary = mcpb.run_qm(d, input_file, a) or {}
        if saved:
            listo = _save_site(saved, d, summary, key)
            LOG.info("param: MCPB saved in the library as %s", saved)

    if transferred is None:
        data = translate(d, mapping, sites)
        check_foreign(data.pop("ajenos"), bonds.load(p.bonds_json))
        data = heme_c_finish(ctx, d, data, sites)          # heme c arms
        if heme_clones:
            data = clone_heme_c(ctx, data, sites[0], heme_clones)
            data["hemos_transferidos"]["elegido_por"] = (
                "heme_reference" if getattr(a, "heme_reference", None)
                else "primero")
        # the chemical template: it is also written when REUSING an old exact
        # entry, so that the ones computed before this version become
        # transferable just by re-running 'param'
        if saved and cq and listo is not None:
            from .paramcache import update_entry
            order = [{"chain": c, "resseq": r, "icode": i, "resname": rn}
                     for c, r, i, rn in _residue_order(p.protein_amber)]
            try:
                text = json.dumps(
                    template(data, order, sites, cq[0], ctx.work.name),
                    indent=1)
                # F379: through the staged primitive, and only onto the entry
                # this run read/wrote
                if not update_entry(saved, {"plantilla.json": text},
                                    guard=("listo.json", listo)):
                    LOG.warning("param: the library entry %s was rewritten by "
                                "another run meanwhile: its template is left "
                                "as that run wrote it.", saved.name)
            except StageError as e:
                LOG.warning("param: the site could not be saved as "
                            "transferable (%s)", e)
    summary = complete_summary(summary, d, input_file, a)
    data["resumen"] = dict(summary, **({"transferido_de": transferred}
                                        if transferred else {}))
    data["clave"] = key
    if cq:
        data["especie"] = cq[1]
    json_path(ctx).write_text(json.dumps(data, indent=1), encoding="utf-8")
    bonds.replace_type(p.bonds_json, "mcpb", data["bonds"])
    LOG.info("param: MCPB -> %d renamed residue(s) (%s), %d bond(s) to "
             "declare in tleap", len(data["unidades"]),
             ", ".join(f"{u['chain']}{u['resseq']}{u['icode']}->{u['unidad']}"
                       for u in data["unidades"]), len(data["bonds"]))
    return data


def _save_site(saved: Path, d: Path, summary: dict, key: str) -> str:
    """Saves the computed site in the library: the SAVE files of the work dir
    plus listo.json, staged and swapped in whole under the lock (F379).
    Returns the text of listo.json (guard of later updates)."""
    from .paramcache import staged_entry
    with staged_entry(saved) as tmp:
        for pattern in SAVE:
            for f in d.glob(pattern):
                copy_file(f, tmp / f.name)
        (tmp / "listo.json").write_text(json.dumps(
            dict(summary, receta=RECIPE, clave=key), indent=2))
        listo = (tmp / "listo.json").read_text()
    return listo


def _reuse_site(saved: Path, d: Path, input_file: Path, a) -> tuple[dict, str]:
    """Copies a saved site to the work dir, under the entry lock (F381).
    Returns (summary, text of listo.json)."""
    from .paramcache import entry_lock, update_entry
    with entry_lock(saved):
        try:
            listo = (saved / "listo.json").read_text()
        except OSError as e:
            raise StageError(f"[param] the MCPB entry {saved} disappeared "
                             f"while it was being read ({e}).\n"
                             f"  Run the stage again.") from e
        for f in saved.iterdir():
            if f.is_file():
                copy_file(f, d / f.name)
    summary = json.loads(listo)
    LOG.info("param: MCPB metal site(s) REUSED from the "
             "library (%s): the QM is not repeated.", saved)
    # a site saved before F80 may not have the angle of the ligand water: it
    # is completed if the Hessian and the models are there, else it aborts.
    # F380: the work dir is corrected; the library is re-saved through the
    # staged primitive, and only if it is still the entry that was read.
    if mcpb.complete_water_angles(d, input_file,
                                   method=mcpb.water_angle(a)):
        if update_entry(saved, {f"{GROUP}_mcpbpy.frcmod":
                                d / f"{GROUP}_mcpbpy.frcmod"},
                        guard=("listo.json", listo)):
            LOG.info("param: library frcmod corrected (F80).")
        else:
            LOG.warning("param: the library entry %s was rewritten by another "
                        "run meanwhile: its frcmod is not touched (this run "
                        "uses its own corrected copy).", saved.name)
    mcpb.check_metal_constants(d, input_file)      # F83
    return summary, listo


# --------------------------------------------------------------------------- #
# Transferable library (--mcpb-reuse-similar)                                  #
# --------------------------------------------------------------------------- #
# The exact key above includes the crystal COORDINATES: it is only good for
# re-running the same site. The CHEMICAL key describes the species (metal,
# charge, multiplicity, each ligand with its class and its atoms, waters) and
# with the explicit flag it allows the site to be reused in another protein, as
# ZAFF does with its centres. It is a parameter transfer: it is declared in
# methods.

def _signature(site: dict) -> tuple[list[dict], int]:
    """The coordinating residues (sorted) with their signature, and how many
    waters."""
    by_res: dict = {}
    waters = 0
    for lig in site.get("ligandos", []):
        if lig.get("clase") == "W":
            waters += 1
            continue
        if "chain" not in lig:          # porphyrin N: part of the heme
            continue
        k = reskey.of(lig)
        e = by_res.setdefault(k, k.as_dict(clase=lig["clase"],
                                           atoms=[]))
        e["atoms"].append(lig["atom"])
    res = sorted(by_res.values(),
                 key=lambda e: (e["chain"], e["resseq"], e["icode"]))
    for e in res:
        e["firma"] = f"{e['clase']}:{'+'.join(sorted(e['atoms']))}"
    return res, waters


def check_method(sites: list[dict], a) -> None:
    """--mcpb-fc empirical runs `MCPB.py -s 2e` (EZAFF: Yu, Li and Merz, JCTC
    14 (2018) 242), which only has Zn; with another metal pymsmt fails AFTER
    hours of QM. It is stopped beforehand (F86 review)."""
    if mcpb.constants_step(a) != "2e":
        return
    others = sorted({s["residuos"][0]["atoms"][0]["element"].upper()
                    for s in sites} - {"ZN"})
    if others:
        raise PreflightError(
            f"[param] --mcpb-fc empirical uses the empirical constants of MCPB "
            f"(EZAFF), which only exist for Zn; this system has "
            f"{', '.join(others)}. Use Seminario (without --mcpb-fc) or "
            "--mcpb-metals ZN to send only the Zn to MCPB.")


def chemical_key(sites: list[dict], protein_ff: str, water_model: str,
                  no_opt: bool, constants: str = "2",
                  water_angle_method: str = "seminario"
                  ) -> tuple[str, str] | None:
    """(key, readable description) of the species of the site, or None if there
    is more than one MCPB site in the system (their units are built together and
    cannot be separated to transfer one at a time)."""
    if len(sites) != 1:
        return None
    s = sites[0]
    if any(r.get("naa") for r in s["residuos"]):
        # a heme: the transferable template only knows about metal + waters
        return None
    metal = s["residuos"][0]
    elem = metal["atoms"][0]["element"].upper()
    q, m = int(metal["carga_metal"]), int(metal["multiplicidad"])
    res, waters = _signature(s)
    signatures = sorted(e["firma"] for e in res)
    key = [elem, q, m, signatures, waters, protein_ff.lower(), water_model.upper(),
             RECIPE, bool(no_opt)]
    # just like the exact key: it is compared against the literal value, not
    # against "the default", so absence == Seminario and the old keys are kept
    if constants != "2":
        key.append(f"constantes={constants}")
    # F96: this key decides who can be the DONOR. In empirical mode only the
    # charges are taken from a donor and the whole frcmod is recomputed, the
    # water angle included, so which method the donor came out with is
    # irrelevant and cannot enter the key (if it did, the 5CPA site --saved
    # with Seminario-- would stop being transferable once the default changed
    # to gaff2). With Seminario the whole frcmod is transferred and it does
    # matter.
    if water_angle_method != "seminario" and constants == "2":     # F87
        key.append(f"agua={water_angle_method}")
    h = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
    desc = (f"{elem} {q:+d} (multiplicity {m}): " + ", ".join(signatures)
            + (f", {waters} W" if waters else ""))
    return h, desc


def _neighbours(order: list[dict]) -> tuple[dict, list]:
    pos = {reskey.of(r): i for i, r in enumerate(order)}
    return pos, order


def _neighbour(order: list[dict], pos: dict, k: tuple, step: int) -> dict | None:
    i = pos.get(k)
    if i is None:
        return None
    j = i + step
    if 0 <= j < len(order) and order[j]["chain"] == k[0]:
        return order[j]
    return None


def _k(d: dict) -> reskey.ResKey:
    """F408: the identity of a residue, in one spelling."""
    return reskey.of(d)


def template(data: dict, order: list[dict], sites: list[dict],
              chem_key: str, source: str) -> dict:
    """The chemistry of a site already built, with ROLES instead of numbers:
    each end of a bond is ligand k, its previous/next neighbour, or the
    metal/water j. It is what is needed to rebuild it in another protein."""
    s = sites[0]
    res, _ = _signature(s)
    lig_keys = [_k(e) for e in res]
    unit = {_k(u): u for u in data["unidades"]}
    ligands = []
    for e, k in zip(res, lig_keys):
        if k not in unit:
            raise StageError(f"[param] MCPB did not rename the ligand {k[0]}"
                             f"{k[1]}{k[2]}: the template cannot be built.")
        ligands.append({"firma": e["firma"], "unidad": unit[k]["unidad"],
                         "resname": unit[k]["resname"]})
    pos, _ = _neighbours(order)
    extra_keys = [_k(r) for r in s["residuos"]]

    def role(ext: dict) -> list:
        k = _k(ext)
        if k in lig_keys:
            return ["lig", lig_keys.index(k)]
        if k in extra_keys:
            return ["extra", extra_keys.index(k)]
        for i, lk in enumerate(lig_keys):
            for name, step in (("prev", -1), ("next", 1)):
                v = _neighbour(order, pos, lk, step)
                if v and _k(v) == k:
                    return [name, i]
        raise StageError(f"[param] MCPB declares a bond with {k[0]}{k[1]}"
                         f"{k[2]}, which is neither a ligand nor a neighbour "
                         "of one: the template cannot describe it.")

    bonds = [[role(b["a"]), b["a"]["atom"], role(b["b"]), b["b"]["atom"]]
             for b in data["bonds"]]
    return {"clave_quimica": chem_key, "origen": source, "receta": RECIPE,
            "ligandos": ligands,
            "extra": [{"unidad": e["resname"],
                       "atoms": [a["name"] for a in e["atoms"]]}
                      for e in data["extra"]],
            "bonds": bonds, "tipos": data["tipos"], "mol2": data["mol2"],
            "frcmod": data["frcmod"]}


def transfer(p: dict, sites: list[dict], order: list[dict]) -> dict:
    """Builds `data` (like translate()) for a NEW site with the template of
    another one: the MCPB units go to the new residues with the same signature
    (if two have the same, in sequence order), the geometry of the metal and of
    the water is that of the new crystal, and the peptide bonds go to the new
    neighbours. It aborts if the chemistry or the protonation do not match."""
    s = sites[0]
    res, waters = _signature(s)
    new_lines = sorted(e["firma"] for e in res)
    old_lines = sorted(x["firma"] for x in p["ligandos"])
    if new_lines != old_lines or waters != len(p["extra"]) - 1:
        raise StageError(
            f"[param] the site ({', '.join(new_lines)}, {waters} W) does not have "
            f"the same chemistry as the template of {p.get('origen')} "
            f"({', '.join(old_lines)}, {len(p['extra']) - 1} W).")
    pos, _ = _neighbours(order)
    used, assigned = set(), []
    for t in p["ligandos"]:
        e = next(e for e in res if e["firma"] == t["firma"]
                 and _k(e) not in used)
        used.add(_k(e))
        assigned.append(e)
    units = []
    for t, e in zip(p["ligandos"], assigned):
        i = pos.get(_k(e))
        ours = order[i]["resname"] if i is not None else None
        if ours != t["resname"]:
            raise StageError(
                f"[param] {e['chain']}{e['resseq']}{e['icode']} is {ours} "
                f"and in the template of {p.get('origen')} the ligand "
                f"{t['firma']} is {t['resname']}: another protonation state, "
                "the charges of the template do not apply to it. Without "
                "--mcpb-reuse-similar the site is computed from scratch.")
        units.append({"chain": e["chain"], "resseq": e["resseq"],
                         "icode": e["icode"], "resname": ours,
                         "unidad": t["unidad"]})
    by_k = {_k(u): u["unidad"] for u in units}

    metal = s["residuos"][0]["atoms"][0]
    extra = []
    for j, (r, t) in enumerate(zip(s["residuos"], p["extra"])):
        if j == 0:
            ats = [{"name": t["atoms"][0], "element": metal["element"],
                    "x": metal["x"], "y": metal["y"], "z": metal["z"]}]
        else:
            o = r["atoms"][0]
            hs = {h["name"]: h for h in _water_with_h(o, metal)}
            pos_at = {"O": dict(o, name="O", element="O"), **hs}
            if sorted(t["atoms"]) != sorted(pos_at):
                raise StageError(f"[param] the water of the template has "
                                 f"{t['atoms']} and {sorted(pos_at)} was "
                                 "expected.")
            ats = [{"name": n, "element": pos_at[n].get("element", "H"),
                    "x": pos_at[n]["x"], "y": pos_at[n]["y"],
                    "z": pos_at[n]["z"]} for n in t["atoms"]]
        extra.append({"chain": r["chain"], "resseq": r["resseq"], "icode": "",
                      "resname": t["unidad"], "atoms": ats})

    def end_of(role: list, atom: str) -> dict:
        kind, i = role
        if kind == "lig":
            u = units[i]
            return {"chain": u["chain"], "resseq": u["resseq"],
                    "icode": u["icode"], "resname": u["unidad"], "atom": atom}
        if kind == "extra":
            e = extra[i]
            return {"chain": e["chain"], "resseq": e["resseq"], "icode": "",
                    "resname": e["resname"], "atom": atom}
        v = _neighbour(order, pos, _k(units[i]), -1 if kind == "prev" else 1)
        if v is None:
            raise StageError(f"[param] the ligand {units[i]['resseq']} has "
                             f"no {kind} residue in the chain: the template "
                             "cannot be applied.")
        return {"chain": v["chain"], "resseq": v["resseq"],
                "icode": (v.get("icode") or "").strip(),
                "resname": by_k.get(_k(v), v["resname"]), "atom": atom}

    bonds = [{"a": end_of(ra, xa), "b": end_of(rb, xb)}
             for ra, xa, rb, xb in p["bonds"]]
    return {"unidades": units, "extra": extra, "tipos": p["tipos"],
            "mol2": p["mol2"], "frcmod": p["frcmod"], "bonds": bonds}


# --------------------------------------------------------------------------- #
# F96: what is transferred and what is recomputed                              #
# --------------------------------------------------------------------------- #
# The scientific review of F87-F90 measured the 5CPA -> 1M4L transfer: the
# frcmod came out md5-IDENTICAL to the donor's, so the r0 were the donor's
# distances and the EZAFF k -- which are k(d) over those same distances --
# differed between -25 % and +72 % from the ones the acceptor should have had,
# and the asymmetry of the bidentate carboxylate of Glu72 was inverted (in 5CPA
# OE1 2.176 < OE2 2.307; in 1M4L OE1 2.270 > OE2 2.246).
#
# With empirical constants that is AVOIDABLE and free as well: `-s 1` and
# `-s 2e` use no QM (gene_by_empirical_way reads the small.pdb, the fingerprint
# and the pre.frcmod), and what is expensive is the ESP of the large model that
# fits the CHARGES (57 min in 5CPA). So in empirical mode only the charges are
# transferred (the .mol2 of step 3) and the bonded terms are recomputed with the
# geometry of the acceptor. With Seminario there is no way to recompute them
# without QM, and transferring them is the ZAFF paradigm: there everything is
# still transferred.

def _mol2_types(path: Path) -> dict[str, str]:
    """{atom: type} of the atoms MCPB retyped (Yn/Mn) in a .mol2."""
    out: dict[str, str] = {}
    inside = False
    for l in Path(path).read_text().splitlines():
        if l.startswith("@<TRIPOS>"):
            inside = l.strip() == "@<TRIPOS>ATOM"
            continue
        p = l.split()
        if inside and len(p) >= 6 and re.fullmatch(r"[YM]\d+", p[5]):
            out[p[1]] = p[5]
    return out


def _retyped_types(fingerprint: Path) -> list[tuple[str, dict[str, str]]]:
    """[(crystal residue, {atom: new type})] in the ORDER of the fingerprint
    that `MCPB.py -s 1` writes, with the retyped atoms only. The order is that
    of SITE.pdb: the protein and then the metal and the waters."""
    out: list[tuple[str, dict[str, str]]] = []
    for l in Path(fingerprint).read_text().splitlines():
        if l.startswith("LINK"):
            break
        p = l.split()
        if len(p) < 5 or p[-2] != "->" or not re.fullmatch(r"[YM]\d+", p[-1]):
            continue
        res, atom = p[0].rsplit("-", 1)
        if not out or out[-1][0] != res:
            out.append((res, {}))
        out[-1][1][atom] = p[-1]
    return out


def check_transferred_types(d: Path, similar: Path, pl: dict) -> None:
    """The donor charges go by TYPE (in 5CPA Y2 is the OE1 of Glu72): if MCPB
    gives the new site other types, each charge would land on another atom. The
    acceptor fingerprint is compared with the donor .mol2, unit by unit and in
    the same order, and it aborts if they do not match."""
    theirs_list = _retyped_types(d / f"{GROUP}_standard.fingerprint")
    units = [t["unidad"] for t in pl["ligandos"]] + \
               [e["unidad"] for e in pl["extra"]]
    if len(theirs_list) != len(units):
        raise StageError(
            f"[param] MCPB retyped {len(theirs_list)} residue(s) in this system and "
            f"the template of {pl.get('origen')} has {len(units)} "
            f"({', '.join(units)}): the site cannot be transferred.")
    bad = []
    for (res, new), u in zip(theirs_list, units):
        f = Path(similar) / f"{u}.mol2"
        from_donor = _mol2_types(f) if f.exists() else {}
        if new != from_donor:
            bad.append(f"{u} ({res}): here {new}, in the donor "
                         f"{from_donor}")
    if bad:
        raise StageError(
            "[param] MCPB gave this site types different from the ones the "
            f"site saved from {pl.get('origen')} has, so its "
            "charges do not apply to it atom by atom: "
            + "; ".join(bad)
            + ". Without --mcpb-reuse-similar the site is computed from "
            "scratch.")


def _warn_distances(similar: Path, d: Path,
                       source: str | None) -> list[dict]:
    """The charges were fitted by RESP on the DONOR geometry and the constants
    come from the acceptor's. There is no published threshold for how much a
    first shell may differ for the charges to still hold, so no cutoff is
    invented: the two are MEASURED from the frcmod, warned about and returned so
    that they stay in the state and 'methods' declares them (F101)."""
    before = mcpb.metal_distances(Path(similar) / f"{GROUP}_mcpbpy.frcmod")
    now = mcpb.metal_distances(d / f"{GROUP}_mcpbpy.frcmod")
    common = [k for k in now if k in before]
    detail = "; ".join(f"{k} {before[k]:.3f} -> {now[k]:.3f}"
                        for k in sorted(common))
    worst = max((abs(now[k] - before[k]) for k in common), default=0.0)
    LOG.warning(
        "param: the CHARGES come from the RESP of '%s', fitted on ITS geometry; "
        "the metal constants were recomputed with the geometry of this system. "
        "M-L distances in A (donor -> this one, they differ by up to %.3f): "
        "%s. 'methods' declares it.", source, worst, detail or "no data")
    return [{"enlace": k, "donante": before[k], "este": now[k]}
            for k in sorted(common)]


def apply_transfer(d: Path, similar: Path, input_file: Path, a, pl: dict,
                          *, has_water: bool) -> tuple[dict, str]:
    """Brings over from the donor whatever applies and returns (summary, what
    was transferred). In empirical mode it recomputes the bonded terms with the
    geometry of THIS system (F96); with Seminario it transfers everything."""
    empirical = mcpb.constants_step(a) == "2e"
    if empirical and has_water and mcpb.water_angle(a) == "seminario":
        raise PreflightError(
            "[param] --mcpb-reuse-similar with --mcpb-fc empirical recomputes "
            "the metal constants with the geometry of this system and without "
            "QM, but --mcpb-water-angle seminario takes the H-O-H angle of the "
            "ligand water from the Hessian of THIS system, which is not "
            "computed. Use --mcpb-water-angle gaff2 (the default in this mode) "
            "or drop --mcpb-reuse-similar to compute the site from scratch.")
    from .paramcache import entry_lock
    with entry_lock(similar):                      # F381: one version
        for f in sorted(Path(similar).iterdir()):
            # the charges (.mol2 of step 3) are the expensive part and the
            # only thing transferred in empirical mode; the frcmod from there
            # has the geometry of the donor and is computed again
            if f.is_file() and (f.suffix == ".mol2"
                                or (f.suffix == ".frcmod" and not empirical)):
                copy_file(f, d / f.name)
        done = json.loads((Path(similar) / "listo.json").read_text())
    if not empirical:
        mcpb.complete_water_angles(   # without a Hessian: it aborts (F80)
            d, input_file, method=mcpb.water_angle(a))
        mcpb.check_metal_constants(d, input_file)      # F83
        return done, "todo"
    own = mcpb.run_qm(d, input_file, a, ("1", "2")) or {}
    check_transferred_types(d, similar, pl)
    dist = _warn_distances(similar, d, pl.get("origen"))
    # the QM of the summary is the donor's (it did the charges); the EZAFF
    # extrapolation belongs to the new constants
    return dict(done, **own, distancias_transferencia=dist), "cargas"


def find_similar(root: Path, chem_key: str) -> Path | None:
    """The most recent saved entry with the same chemical key."""
    root = Path(root)
    if not root.is_dir():
        return None
    candidates = []
    from .paramcache import is_staging_name
    for d in root.iterdir():
        if is_staging_name(d.name):
            continue
        f = d / "plantilla.json"
        if not (f.exists() and (d / "listo.json").exists()):
            continue
        try:
            p = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if p.get("clave_quimica") == chem_key:
            candidates.append(((d / "listo.json").stat().st_mtime, d))
    return max(candidates)[1] if candidates else None


def tleap_lines(data: dict, stage) -> list[str]:
    types = " ".join(f'{{ "{t}" "{e}" "{h}" }}' for t, e, h in data["tipos"])
    out = [f"addAtomTypes {{ {types} }}"] if types else []
    for u, f in data["mol2"]:
        out.append(f"{u} = loadmol2 {stage(f)}")
    for f in data["frcmod"]:
        out.append(f"loadamberparams {stage(f)}")
    return out
