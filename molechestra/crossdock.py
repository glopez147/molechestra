"""'crossdock' subcommand: does the protocol succeed with a ligand that did NOT
shape the receptor?

`redock` is self-docking: the receptor is in the conformation it adopted WITH
the ligand being searched for, so success says little. Cross-docking is the
strong test: take ANOTHER structure of the same protein with ANOTHER
co-crystallised ligand (L'), superpose it onto the system's receptor, and dock
L' into the system's receptor with the SAME protocol (box, preset, seeds) used
for the ligand of interest. If the receptor, which did not form around L',
lets the crystallographic pose of L' be found again, there are grounds to
trust the pose of a new ligand. If not, not even a perfect redocking makes up
for it.

What is measured, for each reference structure:
  * Calpha superposition (per-chain sequence alignment + iterative Kabsch that
    discards the regions that moved: a flexible loop should not ruin the fit
    of the core);
  * RMSD of each pose against the crystallographic L', WITH symmetry and
    WITHOUT superposition (as in redock: both are in the receptor frame);
  * success at pose 1 (search AND scoring), success at some pose (the search
    finds it but scoring does not prefer it), or none.

With several structures the success rate is reported, which is the number to
quote (e.g. "cross-docking: 4/5 at pose 1, 5/5 within the top 9").
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

from . import dockengines, reskey
from .context import Ctx
from .errors import PreflightError, StageError
from .resnames import WATER

LOG = logging.getLogger("molechestra")

SUCCESS_THRESHOLD = 2.0

#: one-letter code (with the AMBER variants that 'protonate' leaves)
AA1 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "ASH": "D", "CYS": "C",
       "CYM": "C", "CYX": "C", "GLN": "Q", "GLU": "E", "GLH": "E", "GLY": "G",
       "HIS": "H", "HID": "H", "HIE": "H", "HIP": "H", "ILE": "I", "LEU": "L",
       "LYS": "K", "LYN": "K", "MET": "M", "MSE": "M", "PHE": "F", "PRO": "P",
       "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}

#: what sits in a crystal and is not "the ligand" (crystallisation additives,
#: buffers, cryoprotectants). A lone ion or water is discarded by size anyway
#: (MIN_HEAVY), so taking every water name from resnames changes nothing.
NOT_LIGAND = WATER | {"GOL", "EDO", "SO4", "PO4", "ACT", "DMS",
              "PEG", "PG4", "1PE", "P6G", "PGE", "MPD", "TRS", "EPE", "MES",
              "FMT", "IMD", "BME", "DTT", "CIT", "TLA", "MLI", "NO3", "SCN",
              "IOD", "BR", "CL", "NA", "K", "EOH", "IPA", "ACY", "BU3"}
MIN_HEAVY = 5


# --------------------------------------------------------------------------- #
# Alignment and superposition                                                  #
# --------------------------------------------------------------------------- #
def ca_chains(pdb: Path) -> dict[str, list]:
    """{chain: [(letter, CA atom)]} in order, protein residues only."""
    from . import pdbio
    out: dict[str, list] = {}
    for at in pdbio.iter_atoms(pdb):
        if at.name == "CA" and at.record == "ATOM":
            out.setdefault(at.chain, []).append((AA1.get(at.resname, "X"), at))
    return out


def align(a: str, b: str, match=2, mismatch=-1, gap=-2) -> list[tuple]:
    """Global Needleman-Wunsch; pairs (i, j) of aligned positions."""
    n, m = len(a), len(b)
    S = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        S[i][0] = i * gap
    for j in range(1, m + 1):
        S[0][j] = j * gap
    for i in range(1, n + 1):
        ai = a[i - 1]
        row, prev = S[i], S[i - 1]
        for j in range(1, m + 1):
            d = prev[j - 1] + (match if ai == b[j - 1] and ai != "X"
                               else mismatch)
            row[j] = max(d, prev[j] + gap, row[j - 1] + gap)
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        d = S[i - 1][j - 1] + (match if a[i - 1] == b[j - 1] and a[i - 1] != "X"
                               else mismatch)
        if S[i][j] == d:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif S[i][j] == S[i - 1][j] + gap:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def pair_up(w: dict, y: dict) -> tuple[list, dict]:
    """CA pairs (W, Y). Each chain of W with the most similar chain of Y
    (identity over the aligned part), without repeats."""
    used, pairs, detail = set(), [], {}
    for cw, rw in w.items():
        sw = "".join(x[0] for x in rw)
        best = None
        for cy, ry in y.items():
            if cy in used:
                continue
            sy = "".join(x[0] for x in ry)
            al = align(sw, sy)
            ident = sum(1 for i, j in al if sw[i] == sy[j]) / max(1, len(sw))
            if best is None or ident > best[0]:
                best = (ident, cy, al)
        if best and best[0] >= 0.3:
            ident, cy, al = best
            used.add(cy)
            pairs += [(rw[i][1], y[cy][j][1]) for i, j in al]
            detail[cw] = {"cadena_ref": cy, "identidad": round(ident, 3),
                          "pares": len(al)}
    return pairs, detail


def kabsch(P, Q):
    """R, t that bring Q onto P (same order): P ~ Q @ R.T + t.

    `geometry.kabsch` with the arguments the other way round (it fits its
    FIRST argument onto its second), and the two centroids folded into the
    single translation this module works with."""
    from .geometry import kabsch as _kabsch
    R, cq, cp, _rmsd = _kabsch(Q, P)
    return R, cp - cq @ R.T


def superpose(pairs, cutoff: float = 2.0, iterations: int = 5) -> dict:
    """Iterative Kabsch: refit using only the pairs within `cutoff` A, as
    long as at least 50 % (and 20 pairs) remain. That way a domain or a loop
    that moved does not skew the fit of the rest."""
    import numpy as np
    P = np.array([[a.x, a.y, a.z] for a, _ in pairs])
    Q = np.array([[b.x, b.y, b.z] for _, b in pairs])
    if len(P) < 20:
        raise StageError(f"[crossdock] only {len(P)} paired Calpha: not "
                         "enough to superpose with confidence.")
    use = np.ones(len(P), bool)
    for _ in range(iterations):
        R, t = kabsch(P[use], Q[use])
        dev = np.linalg.norm(Q @ R.T + t - P, axis=1)
        new = dev <= cutoff
        if new.sum() < max(20, 0.5 * len(P)) or (new == use).all():
            break
        use = new
    R, t = kabsch(P[use], Q[use])
    dev = np.linalg.norm(Q @ R.T + t - P, axis=1)
    return {"R": R, "t": t, "n_total": len(P), "n_nucleo": int(use.sum()),
            "rmsd_nucleo": float(math.sqrt((dev[use] ** 2).mean())),
            "rmsd_todos": float(math.sqrt((dev ** 2).mean()))}


# --------------------------------------------------------------------------- #
# The ligand of the reference structure                                        #
# --------------------------------------------------------------------------- #
def candidates(pdb: Path, exclude: set) -> dict[tuple, list]:
    from . import pdbio
    out: dict[tuple, list] = {}
    for at in pdbio.iter_atoms(pdb):
        if at.record != "HETATM" or at.resname in NOT_LIGAND \
                or at.resname in exclude:
            continue
        if (at.element or at.name[:1]).upper() == "H":
            continue
        out.setdefault((*reskey.of(at), at.resname), []).append(at)
    return {k: v for k, v in out.items() if len(v) >= MIN_HEAVY}


def choose_ligand(cands: dict, sup: dict, center, box, resname: str | None):
    """The candidate whose centroid (in the system frame) falls closest to the
    centre of the docking box. Aborts if none falls inside."""
    import numpy as np
    rows = []
    for k, ats in cands.items():
        if resname and k[3] != resname.upper():
            continue
        X = np.array([[a.x, a.y, a.z] for a in ats]) @ sup["R"].T + sup["t"]
        c = X.mean(0)
        inside = all(abs(c[i] - center[i]) <= box[i] / 2 for i in range(3))
        rows.append((float(np.linalg.norm(c - np.asarray(center))), inside,
                     k, ats, X))
    if not rows:
        raise PreflightError(
            "[crossdock] the reference structure has no candidate "
            f"ligand{f' {resname}' if resname else ''} (water, ions, "
            "crystallisation additives and the cofactor are discarded).")
    rows.sort(key=lambda f: f[0])
    d, inside, k, ats, X = rows[0]
    if not inside:
        raise StageError(
            f"[crossdock] the closest ligand ({k[3]} {k[0]}{k[1]}) lies "
            f"{d:.1f} A from the box centre, OUTSIDE the box: it does not bind "
            "at the site being docked. Pick another with --cross-resname or "
            "check that the structure is of the same protein and the same "
            "site.")
    return k, ats, X, d


def rdkit_reference(Y: Path, k: tuple, ats: list, X, smiles: str | None):
    """RDKit molecule (heavy atoms, bond orders) in the system frame, and its
    SMILES. Bond orders come from the mmCIF `_chem_comp_bond` (H and charges
    from valence, like the cofactor in 'param'), or from --cross-smiles."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D

    from . import ccd

    names = [a.name for a in ats]
    if smiles:
        block = "\n".join(
            f"HETATM{i + 1:5d} {a.name:<4} {k[3]:>3} A   1    "
            f"{x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}  1.00  0.00          "
            f"{(a.element or a.name[:1]):>2}"
            for i, (a, x) in enumerate(zip(ats, X))) + "\nEND\n"
        raw = Chem.MolFromPDBBlock(block, removeHs=True, sanitize=False)
        template = Chem.MolFromSmiles(smiles)
        if raw is None or template is None:
            raise StageError("[crossdock] RDKit could not read the reference "
                             "or the --cross-smiles.")
        if template.GetNumAtoms() != raw.GetNumAtoms():
            raise StageError(
                f"[crossdock] {k[3]} has {raw.GetNumAtoms()} heavy atoms in "
                f"the crystal and the SMILES {template.GetNumAtoms()}: they "
                "are not the same molecule (or the crystal is missing atoms).")
        ref = AllChem.AssignBondOrdersFromTemplate(template, raw)
        return ref, Chem.MolToSmiles(template), "--cross-smiles"

    bonds = ccd.component_bonds(Y, k[3])
    if not bonds:
        raise PreflightError(
            f"[crossdock] {Y.name} does not carry the chemical dictionary of "
            f"{k[3]} (_chem_comp_bond: only in RCSB mmCIF). Pass the ligand "
            "SMILES with --cross-smiles.")
    present = set(names)
    heavy_ccd = {n for b in bonds for n in (b["a1"], b["a2"])
                 if not n.upper().startswith("H")}
    missing = sorted(heavy_ccd - present)
    if missing:
        raise StageError(
            f"[crossdock] the crystal's {k[3]} is missing heavy atoms "
            f"({', '.join(missing[:6])}): the RMSD against a complete pose "
            "would mean nothing. Use another structure or another copy.")
    heavy = [b for b in bonds if b["a1"] in present and b["a2"] in present]
    atoms = [{"name": a.name, "element": (a.element or a.name[:1])}
             for a in ats]
    info, _ = ccd.protonation_from_bonds(atoms, heavy)
    rw = Chem.RWMol()
    idx = {}
    for a in atoms:
        at = Chem.Atom(a["element"].strip().capitalize())
        at.SetNoImplicit(True)
        at.SetFormalCharge(info[a["name"]]["charge"])
        at.SetNumExplicitHs(info[a["name"]]["nH"])
        idx[a["name"]] = rw.AddAtom(at)
    order = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
             3: Chem.BondType.TRIPLE}
    for b in heavy:
        rw.AddBond(idx[b["a1"]], idx[b["a2"]],
                   order.get(b["order"], Chem.BondType.SINGLE))
    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, x in enumerate(X):
        conf.SetAtomPosition(i, Point3D(*map(float, x)))
    mol.AddConformer(conf, assignId=True)
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:  # noqa: BLE001
        raise StageError(f"[crossdock] the connectivity of {k[3]} does not "
                         f"give a valid molecule ({e}). Pass --cross-smiles.")
    return mol, Chem.MolToSmiles(mol), f"_chem_comp_bond of {Y.name}"


# --------------------------------------------------------------------------- #
# Subcommand                                                                   #
# --------------------------------------------------------------------------- #
def _parameters(ctx: Ctx):
    """The EXACT box, centre and parameters of the system's docking."""
    from . import dockparams
    f = ctx.paths.dock_energies
    if not f.exists():
        raise PreflightError(
            f"[crossdock] cannot find {f.name}: run 'molechestra dock' first. "
            "Cross-docking validates the protocol as it was used.")
    d = json.loads(f.read_text(encoding="utf-8"))
    fields = dockparams.DockParams.__dataclass_fields__
    dp = dockparams.DockParams(**{k: v for k, v in d.get("params", {}).items()
                                  if k in fields})
    # F453: `cpu` is deliberately NOT in the record (it is hardware, and
    # keeping it there would move every fingerprint taken before the flag
    # existed), so it has to come from the console here, or the longest
    # docking job of the project goes back to taking every core.
    cpu = getattr(ctx.args, "dock_cpu", None)
    if cpu is not None:
        dp.cpu = int(cpu)
    if dockengines.engine(dp.engine).gpu:
        # F196: the methods record does NOT store `gpu_bin` (it is a path on
        # this machine), so inheriting the engine inherits the engine and
        # nothing else. It is resolved HERE, before converting structures and
        # generating ligands, and not inside the first run.
        dp.gpu_bin = str(dockengines.find_gpu_binary(
            getattr(ctx.args, "vina_gpu_bin", None)))
        dockengines.gpu_kernel_dir(Path(dp.gpu_bin))
    return d["center"], d["box"], dp


def _effort(dp) -> str:
    """How the search effort is named in the log, depending on the engine.

    With vina-gpu `exhaustiveness` does not exist (F221): printing it would
    tell the user that their number means something."""
    if not dockengines.engine(getattr(dp, "engine", None)).exhaustiveness:
        return (f"thread {dp.gpu_thread}, search_depth "
                f"{dp.gpu_search_depth or 'heuristic'}")
    return f"exhaustiveness {dp.exhaustiveness}"


def _one(ctx: Ctx, Y: Path, resname: str | None, smiles: str | None,
         center, box, dp, cutoff: float, exclude: set) -> dict:
    from rdkit import Chem
    from rdkit.Chem import rdMolAlign

    from . import dockparams
    from .s03_ligprep import build_3d
    from .s05_dock import _dock_one
    from .s07_placepose import _load_poses
    from .shell import run

    p = ctx.paths
    d = ctx.work / "crossdock" / Y.stem
    d.mkdir(parents=True, exist_ok=True)
    ypdb = d / "ref.pdb"
    run(["gemmi", "convert", str(Y), str(ypdb)], stage="crossdock", tag="gemmi")

    pairs, chains = pair_up(ca_chains(p.protein_amber), ca_chains(ypdb))
    sup = superpose(pairs)
    LOG.info("crossdock: %s superposed on %d of %d Calpha (rigid core): "
             "RMSD %.2f A (%.2f A over all)", Y.name, sup["n_nucleo"],
             sup["n_total"], sup["rmsd_nucleo"], sup["rmsd_todos"])
    if sup["rmsd_nucleo"] > 1.5:
        LOG.warning("crossdock: the superposition is poor (%.2f A over the "
                    "core): is it the same protein?", sup["rmsd_nucleo"])

    k, ats, X, dist = choose_ligand(candidates(ypdb, exclude), sup, center,
                                    box, resname)
    ref, smi, source = rdkit_reference(Y, k, ats, X, smiles)
    LOG.info("crossdock: reference ligand %s %s%d (%d heavy atoms, %.1f A "
             "from the box centre); SMILES %s (bond orders from %s)", k[3],
             k[0], k[1], ref.GetNumAtoms(), dist, smi, source)

    # the ligand is prepared from the SMILES, like any other: the starting
    # conformer knows NOTHING about the crystallographic pose
    lig = {"sdf": d / "lig.sdf", "ref_pdb": d / "lig_ref.pdb",
           "pdbqt": d / "lig.pdbqt"}
    build_3d(smi, dp.seed, **lig)
    poses = []
    for s, seed in enumerate(dockparams.run_seeds(dp)):
        out = d / f"dock_{s}.pdbqt"
        affs = _dock_one(str(p.receptor_pdbqt), str(lig["pdbqt"]), center,
                         box, dp, seed, out)
        for af, m in zip(affs, _load_poses(out)):
            poses.append((af, Chem.RemoveHs(m)))
    poses.sort(key=lambda x: x[0])
    poses = poses[:dp.n_poses]

    rows = []
    for i, (af, m) in enumerate(poses, 1):
        try:
            r = rdMolAlign.CalcRMS(m, ref)        # symmetry, NO superposition
        except Exception as e:                    # noqa: BLE001
            raise StageError(
                f"[crossdock] could not compare pose {i} with the crystal's "
                f"{k[3]} ({e}): does the SMILES describe that molecule?")
        rows.append({"pose": i, "rmsd": round(r, 3), "afinidad": af})
    top = rows[0]
    best = min(rows, key=lambda f: f["rmsd"])
    first_hit = next((f["pose"] for f in rows if f["rmsd"] <= cutoff), None)
    res = {"estructura": Y.name,
           "ligando": f"{k[3]} {k[0]}{k[1]}{k[2]}", "smiles": smi,
           "ordenes_de": source,
           "superposicion": {"rmsd_nucleo_A": round(sup["rmsd_nucleo"], 3),
                             "calpha_nucleo": sup["n_nucleo"],
                             "calpha_total": sup["n_total"],
                             "cadenas": chains},
           "rmsd_pose1": top["rmsd"], "mejor_rmsd": best["rmsd"],
           "mejor_pose": best["pose"], "primera_pose_que_acierta": first_hit,
           "acierta_en_pose1": top["rmsd"] <= cutoff,
           "acierta_en_alguna": first_hit is not None, "poses": rows}
    if res["acierta_en_pose1"]:
        verdict = "SUCCESS at pose 1"
    elif first_hit:
        verdict = (f"found at #{first_hit} but scoring does not prefer it")
    else:
        verdict = "NOT found"
    LOG.info("crossdock: %s -> pose 1 at %.2f A; closest #%d at %.2f A "
             "(%s)", Y.name, top["rmsd"], best["pose"], best["rmsd"],
             verdict)
    return res


def crossdock_cmd(ctx: Ctx) -> None:
    a = ctx.args
    p = ctx.paths
    structures = [Path(x) for x in (getattr(a, "cross_structure", None) or [])]
    if not structures:
        raise PreflightError(
            "[crossdock] pass one or more structures of the SAME protein with "
            "ANOTHER co-crystallised ligand: --cross-structure A.cif B.cif ...")
    for y in structures:
        if not y.exists():
            raise PreflightError(f"[crossdock] {y} does not exist")
    for f, stage in ((p.receptor_pdbqt, "recprep"),
                     (p.protein_amber, "protonate")):
        if not f.exists():
            raise PreflightError(f"[crossdock] {f.name} is missing: run "
                                 f"'{stage}' first.")
    center, box, dp = _parameters(ctx)
    cutoff = float(getattr(a, "cross_cutoff", None) or SUCCESS_THRESHOLD)
    resname = getattr(a, "cross_resname", None)
    smiles = getattr(a, "cross_smiles", None)
    if smiles and len(structures) > 1:
        raise PreflightError("[crossdock] --cross-smiles is for ONE "
                             "structure (with several, the bond orders come "
                             "from each mmCIF).")
    from . import metalsites
    exclude = {x for x in (getattr(a, "cofactor_resname", None),
                           getattr(a, "cofactor_lib_resname", None)) if x}
    exclude |= {r["resname"] for s in metalsites.load(p.metal_sites_json)
                for r in s["residuos"]}
    LOG.info("crossdock: %d structure(s); box %s at %s; the system's "
             "protocol (engine %s, preset %s, %s, %d run(s))",
             len(structures), box, [round(c, 2) for c in center],
             dp.engine, dp.preset, _effort(dp), dp.runs)

    results, failures = [], []
    for y in structures:
        try:
            results.append(_one(ctx, y, resname, smiles, center, box, dp,
                                cutoff, exclude))
        except (PreflightError, StageError) as e:
            LOG.warning("crossdock: %s could not be evaluated: %s", y.name, e)
            failures.append({"estructura": y.name, "error": str(e)})
    if not results:
        raise StageError("[crossdock] no structure could be evaluated.")

    n = len(results)
    top1 = sum(r["acierta_en_pose1"] for r in results)
    any_hit = sum(r["acierta_en_alguna"] for r in results)
    LOG.info("-" * 68)
    for r in results:
        LOG.info("crossdock: %-14s %-10s pose1 %5.2f A | best %5.2f A (#%d) "
                 "| core %.2f A", r["estructura"], r["ligando"],
                 r["rmsd_pose1"], r["mejor_rmsd"], r["mejor_pose"],
                 r["superposicion"]["rmsd_nucleo_A"])
    LOG.info("-" * 68)
    LOG.info("crossdock: success at pose 1: %d/%d | within the top %d: "
             "%d/%d (cutoff %.1f A)", top1, n, dp.n_poses, any_hit, n, cutoff)
    if top1 < any_hit:
        LOG.warning("crossdock: in %d case(s) the search finds the correct "
                    "pose but scoring does not rank it first: picking the new "
                    "ligand's pose by affinity is risky.",
                    any_hit - top1)
    if any_hit < n:
        LOG.warning("crossdock: in %d case(s) the system's receptor does not "
                    "let the pose be found again: its conformation is not "
                    "suitable for every ligand of the site (or the box / the "
                    "exhaustiveness fall short).", n - any_hit)

    output = ctx.work / "crossdock.json"
    output.write_text(json.dumps({
        "umbral_A": cutoff, "caja": box, "centro": center,
        "protocolo": dp.as_dict(), "acierto_pose1": f"{top1}/{n}",
        "acierto_alguna": f"{any_hit}/{n}", "resultados": results,
        "no_evaluadas": failures}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    ctx.state.record("crossdock", inputs=[p.receptor_pdbqt, *structures],
                     outputs=[output],
                     extra={"acierto_pose1": f"{top1}/{n}",
                            "acierto_alguna": f"{any_hit}/{n}",
                            "umbral_A": cutoff,
                            "estructuras": [r["estructura"]
                                            for r in results]})
    LOG.info("crossdock: details in %s", output.name)
