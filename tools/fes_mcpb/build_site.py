"""MCPB.py input for an [Fe2S2] or [Fe3S4] cluster with its Cys (F260).

It is the derivation behind cofactors/published/metal/fes-mcpb/ (README there):
Carvalho & Swart (J. Chem. Inf. Model. 54 (2014) 613-620,
doi:10.1021/ci400718m) publish only the Fe-S bond constants (SI, Table S1),
the atom types (Table 3) and the Fe charges (Table 2). Charges of the sulfides
and of the Cys, angles and LJ are NOT published, so the whole site is derived
with molechestra's protocol: MCPB.py + Psi4 (`molechestra mcpb`), in the spin state of
their Table 1, as a broken-symmetry determinant (molechestra/broken_symmetry.py).

Crystal: NOT the one of the paper. In 1ZOY (Complex II, 2.4 A) the clusters
are distorted (Fe-S 1.88-2.37 A in the F3S, 1.95-2.31 in the FES, Fe-Fe 2.25
A; measured), and the ESP of the large model is computed on the crystal
geometry (large_opt 0), so its charges would be those of a distorted cluster.
The models are cut from high-resolution ferredoxins instead: 1CZP chain A
(Anabaena PCC 7119 Fd I, 1.17 A; FES Fe-S 2.18-2.29, Fe-SG 2.30-2.33) and 7FD1
chain A (A. vinelandii Fd I, 1.30 A; F3S Fe-S 2.19-2.29, Fe-SG 2.24-2.27).

Usage (molechestra env, with tleap):
    python3 build_site.py <pdb> <chain> <FES|F3S> <ox|red> <out dir>

It writes in <out dir>: SITE.pdb (chain with H + one residue per Fe and per
sulfide), FE3.mol2 / FE2.mol2 (ions), SUL.mol2 (sulfide) and SITE.in.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from molechestra import pdbio  # noqa: E402
from molechestra.metalsites import FES_STATES  # noqa: E402

#: Fe-SG distance that counts as a bond (the one metalsites uses for the Fe4S4)
CUTOFF_FE_SG = 2.6
#: MCPB cut_off: covers every Fe-S and Fe-SG of 1CZP and 7FD1 (<= 2.33 A,
#: measured). Fe...Fe is never bonded whatever the cut_off: pymsmt only binds
#: a metal to N, O, S, F, Cl, Br, I (BIND_ATOMS, mcpb/gene_model_files.py)
MCPB_CUTOFF = 2.6


def _mol2_atom(path: Path, resname: str, name: str, atype: str, q: float):
    path.write_text(
        f"@<TRIPOS>MOLECULE\n{resname}\n    1     0     1     0     0\nSMALL\n"
        "User Assigned Charge\n\n\n@<TRIPOS>ATOM\n"
        f"      1 {name:<4}        0.0000    0.0000    0.0000 {atype:<4}"
        f"     1 {resname:<4}     {q:9.6f}\n@<TRIPOS>BOND\n"
        "@<TRIPOS>SUBSTRUCTURE\n"
        f"     1 {resname:<4}        1 TEMP              0 ****  ****    0 ROOT\n")


def main(pdb: str, chain: str, cluster: str, state: str, out: str) -> int:
    st = FES_STATES[(cluster, state)]
    d = Path(out).resolve()
    d.mkdir(parents=True, exist_ok=True)
    atoms = list(pdbio.iter_atoms(Path(pdb)))
    prot = [a for a in atoms if a.record == "ATOM" and a.chain == chain
            and a.element.upper() != "H"]
    clus = [a for a in atoms if a.resname == cluster and a.chain == chain]
    fes = sorted([a for a in clus if a.element.upper() == "FE"],
                 key=lambda a: a.name)
    ss = sorted([a for a in clus if a.element.upper() == "S"],
                key=lambda a: a.name)
    if len(fes) != st["n_fe"]:
        raise SystemExit(f"{cluster} {chain}: {len(fes)} Fe")
    # the Cys bound to the cluster become CYM (thiolate)
    bound = set()
    for f in fes:
        for a in prot:
            if a.name == "SG" and math.dist((a.x, a.y, a.z),
                                            (f.x, f.y, f.z)) <= CUTOFF_FE_SG:
                bound.add((a.resseq, a.icode))
    n_cys = st["n_cys"]
    if len(bound) != n_cys:
        raise SystemExit(f"{len(bound)} Cys bound to the {cluster} "
                         f"({n_cys} expected)")
    for a in prot:
        if (a.resseq, a.icode) in bound:
            a.resname = "CYM"
    pdbio.write_pdb(d / "prot_heavy.pdb", prot)
    (d / "tleap_H.in").write_text(
        "source leaprc.protein.ff14SB\nm = loadpdb prot_heavy.pdb\n"
        "savepdb m prot_H.pdb\nquit\n")
    subprocess.run(["tleap", "-f", "tleap_H.in"], cwd=d, check=True,
                   stdout=open(d / "tleap_H.log", "w"))  # noqa: SIM115
    order = []                     # residues of prot_heavy, in order
    for a in prot:
        if not order or order[-1] != (a.resseq, a.icode):
            order.append((a.resseq, a.icode))
    site_map = {"protein": {}, "cluster": {}, "pdb": Path(pdb).name,
                "chain": chain, "cluster_resname": cluster, "state": state}
    lines, serial, nres, prev = [], 0, 0, None
    for a in pdbio.iter_atoms(d / "prot_H.pdb"):
        k = (a.resseq, a.resname)
        if k != prev:
            nres += 1
            prev = k
            site_map["protein"][nres] = {"resseq": order[nres - 1][0],
                                         "resname": a.resname}
        serial += 1
        lines.append(pdbio.format_atom(pdbio.Atom(
            "ATOM", serial, a.name, a.resname, "A", nres, a.x, a.y, a.z,
            a.element), serial=serial))
    lines.append("TER")
    ion_ids = []
    # Every Fe goes in as the Fe3+ ion of MCPB. pymsmt (mol/element.py,
    # METAL_PDB) recognises an Fe ONLY by (resname, atom name): ('FE', 'FE')
    # is Fe3+ and anything else not in that table is read as element F. Its
    # Fe2+ ('FE2', 'FE2') does not work in AmberTools 26: write_gau_mkf
    # (mol/gauio.py) takes the atom name as the symbol and aborts with "Could
    # not find VDW parameters/radius for element Fe2 with charge +2" (measured,
    # [Fe2S2]+ of 1ZOY). The ion charge only selects the LJ and the MK radius
    # of the Fe (that of Fe3+ for all of them, as the Fe4S4 package has one LJ
    # for its four Fe); the charges of the site are fitted by RESP with the
    # total charge of the state (smmodel_chg / lgmodel_chg).
    for f in fes:
        nres += 1
        serial += 1
        ion_ids.append(serial)
        site_map["cluster"][nres] = f.name
        lines.append(pdbio.format_atom(pdbio.Atom(
            "HETATM", serial, "FE", "FE", "A", nres, f.x, f.y, f.z, "FE"),
            serial=serial))
        lines.append("TER")
    _mol2_atom(d / "FE.mol2", "FE", "FE", "FE", 3.0)
    mol2s = ["FE.mol2"]
    for s in ss:
        nres += 1
        serial += 1
        site_map["cluster"][nres] = s.name
        lines.append(pdbio.format_atom(pdbio.Atom(
            "HETATM", serial, "S", "SUL", "A", nres, s.x, s.y, s.z, "S"),
            serial=serial))
        lines.append("TER")
    # sulfide S2-: the starting type is the thioether/disulfide S of ff14SB
    # (parm10.dat: MASS 32.06, LJ 2.0000 0.2500, the same as SH). MCPB retypes
    # every S bonded to an Fe and copies the LJ of that type; the charge is
    # refitted by the RESP of step 3.
    _mol2_atom(d / "SUL.mol2", "SUL", "S", "S", -2.0)
    (d / "SITE.pdb").write_text("\n".join(lines) + "\nEND\n")
    (d / "site_map.json").write_text(json.dumps(site_map, indent=1))
    q = st["model_charge"]
    (d / "SITE.in").write_text("\n".join([
        "original_pdb SITE.pdb", "group_name SITE", f"cut_off {MCPB_CUTOFF}",
        "ion_ids " + " ".join(map(str, ion_ids)),
        "ion_mol2files " + " ".join(mol2s), "naa_mol2files SUL.mol2",
        "force_field ff14SB", "water_model TIP3P", "software_version g16",
        "large_opt 0", f"smmodel_chg {q}", f"lgmodel_chg {q}",
        f"smmodel_spin {st['mult']}", f"lgmodel_spin {st['mult']}",
        "broken_symmetry {} {}".format(st["hs_mult"],
                                       " ".join(map(str, st["flip"]))),
        ""]))
    print(f"{cluster} {state}: Fe {[f.name for f in fes]}; "
          f"Cys {sorted(bound)}; ion_ids {ion_ids}; "
          f"charge {q}, multiplicity {st['mult']} (BS from {st['hs_mult']}, "
          f"flip Fe {st['flip']})")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
