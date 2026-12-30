"""Stage 1 - Separate the structure and locate the centre of the box (spec §5.1).

  gemmi convert input.cif full.pdb
  protein   = ATOM lines
  cofactor  = HETATM with the resname of the cofactor (e.g. NDP), one copy per chain
  centre    = coords of the centre atom (default C4N of the NADPH) of the cofactor

Generalisation exposed: --chains (a subset of protein chains),
--cofactor-resname, --cofactor-chains (or auto-detect),
--center-atom / --center-xyz / --center-on {cofactor,ligand,pocket,residues,xyz}.

If the protein has NO cofactor to anchor the active site to (--no-cofactor, or
simply no --cofactor-resname passed), the centre is resolved with **fpocket**
(--center-on pocket): the cavities are detected, sorted by probability and the
best one (--pockets 1) or the N best ones (--pockets 2) are proposed, which the
'dock' stage tries and compares. An alternative that is always available: the
box by hand with --center-on xyz --center-xyz X,Y,Z --box A,B,C.

It is parsed by columns (fixed width), never by whitespace.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from . import metalsites, pdbio, reskey
from .context import Ctx, is_apo
from .defaults import default
from .errors import PreflightError, StageError
from .preflight import check_files
from .resnames import WATER
from .shell import copy_file, run

LOG = logging.getLogger("molechestra")


def separate(ctx: Ctx) -> None:
    a = ctx.args
    p = ctx.paths
    structure = Path(a.structure) if getattr(a, "structure", None) else None
    if structure is None:
        raise PreflightError("separate requires --structure FILE.cif/.pdb")
    check_files([(structure, "input structure .cif/.pdb (protein+cofactor)")])

    # 0) F224: the input of the pipeline stays INSIDE the work dir
    input_copy = _persist_input(ctx, structure)

    _one_char_chains(structure)
    # 1) gemmi convert CIF/PDB -> a single PDB (it normalises the columns in
    # both cases)
    run(["gemmi", "convert", str(structure), str(p.full_pdb)],
        stage="separate", tag="gemmi")

    # 1bis) predicted structure: the B-factor is a pLDDT. It is looked at
    # BEFORE modelling loops and before separating, because a --trim-plddt
    # changes which residues there are and that conditions everything that
    # follows.
    from .predicted import check as _check_plddt
    plddt = _check_plddt(p.full_pdb, getattr(a, "trim_plddt", None))

    # 1ter) --on-gaps model: rebuild the missing loops BEFORE separating. It has
    # to be here and not in 'tleap': the new residues need to go through
    # protonate (H and AMBER names) like any other.
    loops_info = _model_loops_if_asked(ctx)

    apo = is_apo(a)
    cof_resname = getattr(a, "cofactor_resname", None)

    # 1quater) modified residues of the chain (LLP, SEP, KCX, MIO...): they are
    # detected BEFORE separating, because they come as HETATM and the split
    # below would drop them, leaving a gap in the chain.
    all_atoms = list(pdbio.iter_atoms(p.full_pdb))
    modres_plans, modres_atoms, other_chains, adducts = _modified_residues(
        ctx, all_atoms, structure, cof_resname)
    # a COVALENT cofactor is not extracted separately: it goes fused with its
    # residue
    covalent_cof = {(a.cof_chain, a.cof_num) for a in adducts}

    # 1quinquies) BONDED metal sites with the packages that ship (Fe4S4 and
    # ZAFF Zn taken from outside, the Fe-S ones derived here, F260):
    # what they use is neither dropped nor stopped like a loose metal
    metal_sites = _metal_sites(ctx, all_atoms)
    used_keys = metalsites.consumed_keys(metal_sites)
    # F156: the metal ions of the chains --chains drops go away with their
    # protein (the same as --keep-ions does); they do not stop the guard
    spec = getattr(a, "chains", None)
    other_metals = metals_of_dropped_chains(
        all_atoms, {c.strip() for c in str(spec).replace(" ", ",").split(",")
                if c.strip()} if spec else None, cofactor=cof_resname)
    # F271: a heme c bound by its thioethers to a dropped chain goes with it
    other_metals |= hemes_c_of_dropped_chains(
        all_atoms, {c.strip() for c in str(spec).replace(" ", ",").split(",")
                    if c.strip()} if spec else None,
        _covalent_bonds_of_input(a))
    if other_metals:
        LOG.info("separate: --chains: %d metal ion(s) of the other chains are "
                 "dropped, with their protein: %s", len(other_metals),
                 ", ".join(f"{k[3]} {k[0]}{k[1]}"
                           for k in sorted(other_metals)[:8]))

    # 2) split protein (ATOM) / cofactor (HETATM with resname)
    protein_atoms = []
    cof_by_chain: dict[str, list] = {}
    het_ignored: dict[str, int] = {}
    het_with_metal: set[str] = set()
    already_placed: set = set()
    from . import lig_in_str as _lis
    lig_res = _lis.resname(a)
    for atom in all_atoms:
        if lig_res and atom.resname.upper() == lig_res:
            continue      # F840: the ligand (every copy) is not the receptor
        key = pdbio.residue_key(atom)
        if key in modres_atoms:
            if key not in already_placed:          # in its place in the chain
                protein_atoms.extend(modres_atoms[key])
                already_placed.add(key)
            continue
        if key in other_chains:
            continue          # modified residue of a chain --chains takes out
        if atom.record == "ATOM":
            protein_atoms.append(atom)
        elif atom.record == "HETATM":
            if (*reskey.of(atom), atom.resname) in used_keys:
                continue                  # it goes to the complex as a bonded site
            if (*reskey.of(atom), atom.resname) in other_metals:
                continue                  # F156: it goes away with its chain
            if cof_resname and atom.resname == cof_resname:
                if (atom.chain or "_", atom.resseq) in covalent_cof:
                    continue      # it is already inside its adduct
                cof_by_chain.setdefault(atom.chain or "_", []).append(atom)
            else:
                het_ignored[atom.resname] = het_ignored.get(atom.resname, 0) + 1
                if is_metal(atom):
                    het_with_metal.add(atom.resname)

    # nothing is dropped silently: it is reported (and it aborts if there are
    # metals)
    _report_ignored_het(ctx, het_ignored, het_with_metal)

    if not protein_atoms:
        raise StageError("[separate] no ATOM lines (protein) were found in "
                         f"{p.full_pdb}.")

    # 2b) --chains: keep a subset of chains
    protein_atoms, cof_by_chain = _filter_chains(ctx, protein_atoms,
                                                   cof_by_chain)
    # 2c) F143: chain end with a mutilated backbone (pdb2pqr aborts)
    protein_atoms, removed_ends = _drop_ends_without_backbone(protein_atoms)
    # 2d) F217: an OXT that does not hang from its C (1HZY SER A365)
    protein_atoms, removed_oxt = _drop_detached_oxt(protein_atoms)
    pdbio.write_pdb(p.protein_raw, protein_atoms)
    LOG.info("separate: protein = %d atoms, %d chains",
             len(protein_atoms), len({x.chain for x in protein_atoms}))

    # 3) cofactor: one copy per chain (auto-detect) or as per --cofactor-chains
    chains: list[str] = []
    if apo and lig_res:
        LOG.info("separate: APO MODE (without a cofactor). The site is the "
                 "ligand of the structure (--lig-in-str %s).", lig_res)
    elif apo:
        LOG.info("separate: APO MODE (without a cofactor). The active site will "
                 "be located with fpocket or with the box you pass by hand.")
    else:
        if a.cofactor_chains:
            wanted = [c.strip() for c in str(a.cofactor_chains).split(",")
                      if c.strip()]
            chains = [c for c in wanted if c in cof_by_chain]
            missing = [c for c in wanted if c not in cof_by_chain]
            if missing:
                raise StageError(
                    f"[separate] --cofactor-chains asked for {missing} but the "
                    f"resname '{cof_resname}' does not appear in those chains. "
                    f"Present: {sorted(cof_by_chain)}")
        else:
            chains = sorted(cof_by_chain)

        if not chains and adducts:
            LOG.info("separate: every copy of the cofactor %s is covalently "
                     "bound and goes inside its adduct: there is no loose one "
                     "left to separate.", cof_resname)
        elif not chains:
            raise StageError(
                f"[separate] the cofactor (resname "
                f"'{cof_resname}') was not found as HETATM in {structure.name}.\n"
                f"  HETATM resnames present: "
                f"{sorted(_het_resnames(p.full_pdb))}\n"
                f"  Options:\n"
                f"    * fix --cofactor-resname;\n"
                f"    * if the protein has NO cofactor, run in apo mode:\n"
                f"        --no-cofactor --center-on pocket   (fpocket looks for "
                f"the cavity)\n"
                f"    * or give the box by hand: --center-on xyz --center-xyz "
                f"X,Y,Z --box 20,20,20")

    cof_chain_files = []
    for chain in chains:
        atoms = cof_by_chain[chain]
        out = p.cof_raw(chain)
        pdbio.write_pdb(out, atoms, ter_between_chains=False)
        cof_chain_files.append({"chain": chain, "file": out.name,
                                "atoms": len(atoms)})
        LOG.info("separate: cofactor copy of chain '%s' = %d atoms (%s)",
                 chain, len(atoms), out.name)
    p.cof_chains_json().write_text(json.dumps(cof_chain_files, indent=2))
    if chains:
        LOG.info("separate: %d cofactor copy/copies detected", len(chains))

    # 3bis) F840/F841: the ligand already in the structure. Read FIRST
    # (copy, heavy atoms, formula), then decide its chemistry (--smiles >
    # CCD > ask), and check right here that the two match: a wrong SMILES
    # must not cost the protonation and the charges before it shows.
    lig_struct = None
    if lig_res:
        lig_struct = _lis.extract(ctx, all_atoms)
        chem = _lis.resolve_chemistry(ctx, lig_struct)
        built = _lis.build_pose(a.smiles, list(pdbio.iter_atoms(
            p.lig_struct_raw)), lig_res)
        lig_struct["chemistry_source"] = chem["source"]
        lig_struct["symmetric_choice"] = built["symmetric_choice"]
        _lis.check_input_h(lig_struct, built)
        ctx.state.set_meta(lig_in_str=lig_res, ligand_chemistry=chem)
        LOG.info("separate: the chemistry (%s) matches the %d heavy atoms of "
                 "%s %s; formal charge %+d.", chem["source"],
                 lig_struct["n_heavy"], lig_res, lig_struct["copy"],
                 built["formal_charge"])
    elif (ctx.state.data.get("meta") or {}).get("lig_in_str"):
        # this run docks: a work dir that took its pose from the structure
        # before must not keep saying so
        ctx.state.set_meta(lig_in_str=None, ligand_chemistry=None)

    # 4) centre(s) of the docking box. Before that, the part of --reaction that
    # does not need coordinates: the reactive atom of the cofactor is ALSO the
    # one that centres the box, so it has to be resolved already.
    if getattr(a, "reaction", None):
        from . import reactions as _rx
        filled_in = _rx.resolve_early(
            ctx, adducts[0].resname if adducts else cof_resname, cof_resname)
        if filled_in:
            LOG.info("separate: from --reaction %s these come out on their "
                     "own: %s", a.reaction, "; ".join(filled_in))

    # a covalent cofactor is no longer in cof_by_chain (it is fused into the
    # protein), but the site is still centred on it: its atoms are passed in
    cof_for_center = dict(cof_by_chain)
    chains_for_center = list(chains)
    for ad in adducts:
        key = f"{ad.resname}:{ad.residues[0]['chain']}"
        cof_for_center[key] = [
            x for x in protein_atoms
            if x.resname == ad.resname and x.chain == ad.residues[0]["chain"]
            and x.resseq == ad.residues[0]["resseq"]]
        chains_for_center.append(key)
    no_lig = bool(getattr(a, "no_ligand", False))
    if needs_center(a):
        candidates, mode = _resolve_center(ctx, cof_for_center, chains_for_center,
                                           apo and not adducts)
        first = candidates[0]
    else:
        # F165: the protein alone and nobody asked for a centre. There is no
        # docking box: fpocket is not run and no site is invented
        # (--keep-waters site asks for it and aborts below, saying how to give
        # it)
        LOG.info("separate: without a ligand (--no-ligand): there is no docking "
                 "box to centre. If you want a site (e.g. for --keep-waters "
                 "site), pass --center-on.")
        candidates, mode = [], None
        first = {"center": None, "box": None,
                 "source": "without a ligand (--no-ligand): no docking box"}
    p.center_json.write_text(json.dumps(
        {"center": first["center"], "box": first.get("box"),
         "source": first["source"], "center_atom": a.center_atom,
         "center_on": mode, "apo": apo, "no_ligand": no_lig,
         "candidates": candidates}, indent=2))
    for c in candidates:
        LOG.info("separate: candidate box #%d centre=[%.3f, %.3f, %.3f] "
                 "box=%s  (%s)", c.get("rank", 1), c["center"][0],
                 c["center"][1], c["center"][2],
                 c.get("box") or "default", c["source"])
    if len(candidates) > 1:
        LOG.info("separate: 'dock' will try the %d cavities and keep the best "
                 "one.", len(candidates))

    # 4bis) crystallographic waters (it needs the centre of the site, which only
    # exists here). They do not go into protein_raw.pdb: they go separately, and
    # 'assemble' puts them at the end of the complex, next to the water tleap
    # adds afterwards.
    n_waters = keep_crystal_waters(
        ctx, center=first["center"],
        exclude={c[:3] for c in used_keys})
    ions = keep_structural_ions(ctx, exclude={c[:3] for c in used_keys},
                                 protein=protein_atoms)

    # 4ter) --reaction: from the chemistry to concrete atoms of THIS system
    reaction = _resolve_reaction(ctx, first["center"], protein_atoms,
                                 cof_resname, modres_plans, adducts)

    ctx.state.record("separate",
                     inputs=[structure],
                     outputs=[p.protein_raw, p.center_json, input_copy,
                              *([p.lig_struct_raw] if lig_struct else []),
                              *(p.cof_raw(c) for c in chains),
                              # F555: the loop model this system reuses
                              *([p.loops_model_pdb] if loops_info
                                and loops_info.get("n_residuos") else [])],
                     extra={"cofactor_chains": chains, "apo": apo,
                            "no_ligand": no_lig,
                            # F840: the ligand pose read from the structure
                            "lig_in_str": lig_struct,
                            # F224: the input of the pipeline, already in the
                            # work dir
                            "structure_copy": input_copy.name,
                            "structure_original": structure.name,
                            "center": first["center"],
                            "n_candidates": len(candidates), "crystal_waters": n_waters,
                            "structural_ions": ions,
                            "metal_sites": [
                                {"paquete": s.package,
                                 "descripcion": s.description,
                                 "carga": s.charge,
                                 "ligandos": [
                                     f"{l.get('unidad')} "
                                     f"{l.get('chain', 'agua')}"
                                     f"{l.get('resseq', '')}{l.get('icode', '')}"
                                     for l in s.ligands],
                                 # user-provided parameters: citation and
                                 # sha256 for 'methods'
                                 **({"externo": {
                                     k: s.external.get(k) for k in
                                     ("cita", "doi", "estado", "sha256", "gaff1",
                                      "ca_no_cx")}}
                                    if getattr(s, "external", None)
                                    else {})}
                                for s in metal_sites],
                            "modeled_loops": loops_info,
                            "removed_terminal_residues": removed_ends,
                            "removed_detached_oxt": removed_oxt,
                            "predicted": plddt or None,
                            "modified_residues": modres_plans,
                            "reaction": (reaction or {}).get("reaccion"),
                            "covalent_adducts": [
                                {"resname": x.resname,
                                 "cof_resname": x.cof_resname,
                                 "cof_num": x.cof_num,
                                 "bicovalente": x.bicovalent,
                                 "estado": x.state,
                                 "particion_por_defecto":
                                     _default_partition(x),
                                 "residuos": x.residues} for x in adducts]})


def _persist_input(ctx: Ctx, structure: Path) -> Path:
    """F224: copies the input structure to the work dir and returns the copy.

    The state between stages is files on disk, and the starting structure was
    the only input that was NOT: of it only the path it was invoked with
    remained (`state.json[separate].args.structure`), which may be relative to a
    directory that no longer exists. With that, the system of P3 (3ZDN) was left
    with an unrecoverable pipeline input and `molechestra bundle` cannot include it
    in the publishable deposit.

    The copy is called `input.<ext>` (`entrada.<ext>` before 2026-11-22; an
    old copy is left alone) and not like the original on purpose: a
    `--structure full.pdb` (the name of the gemmi conversion) would overwrite an
    output of this very stage. The original name is left in state.json.
    """
    p = ctx.paths
    p.work.mkdir(parents=True, exist_ok=True)
    # .cif.gz / .pdb.gz: the double extension is the one gemmi looks at
    suffix = ("".join(structure.suffixes[-2:])
              if structure.name.lower().endswith(".gz") else structure.suffix)
    target = p.input_structure(suffix.lower())
    if structure.resolve() == target.resolve():
        return target                       # it was already run against the copy
    # an old copy with ANOTHER extension (what was a .cif was re-run as .pdb)
    # would stay as the input of the system: out it goes
    for old in sorted(p.work.glob(f"{p.INPUT_STEM}.*")):
        if old.is_file() and old.resolve() != target.resolve():
            old.unlink()
            LOG.info("separate: the previous copy of the input structure (%s) "
                     "is deleted: this run uses %s.", old.name, structure.name)
    try:
        copy_file(structure, target)
    except OSError as e:
        raise StageError(
            f"[separate] could not copy the input structure "
            f"{structure} to {target}: {e}.\n"
            "  Without that copy the system depends on an outside path and the "
            "deposit of 'bundle' is left without the input of the pipeline.")
    LOG.info("separate: the input structure is left in the work dir: %s -> "
             "%s (the run no longer depends on the path it was invoked with).",
             structure.name, target.name)
    return target


#: atoms without which pdb2pqr can neither rebuild nor cap a residue at an end
#: ("Too few atoms present to reconstruct or cap residue"): it needs 3 reference
#: atoms and at an end there is no peptide neighbour to lend them.
#: Criterion validated with 1UNL and 2BSM (tools/validation/redock_posebusters/
#: rescue_backbone.py).
MIN_BACKBONE = ("N", "CA", "C")


def _drop_ends_without_backbone(protein_atoms: list) -> tuple[list, list]:
    """F143: takes out the amino acids at the END of a chain that are missing N,
    CA or C (1UNL: GLY D294 with only the N). It is not a gap: the residue is
    there, mutilated, and pdb2pqr aborts. At an end, taking it out opens no gap;
    it is repeated inwards in case there are two in a row. The ones in the
    middle are NOT touched (taking them out opens a gap the user has to decide
    about: protonate explains it if pdb2pqr fails). The caps (ACE/NME/NH2) are
    not amino acids and are not looked at."""
    from .geometry import AMINO_ACIDS
    by_chain: dict[str, list] = {}
    groups: dict[tuple, list] = {}
    for at in protein_atoms:
        k = pdbio.residue_key(at)
        if k not in groups:
            groups[k] = []
            by_chain.setdefault(at.chain, []).append(k)
        groups[k].append(at)

    def mutilated(k) -> list[str]:
        res = groups[k]
        if res[0].resname not in AMINO_ACIDS:
            return []
        names = {a.name for a in res}
        return [n for n in MIN_BACKBONE if n not in names]

    out_keys: set = set()
    for keys in by_chain.values():
        aa = [k for k in keys if groups[k][0].resname in AMINO_ACIDS]
        i, j = 0, len(aa) - 1
        while i <= j and mutilated(aa[i]):
            out_keys.add(aa[i])
            i += 1
        while j >= i and mutilated(aa[j]):
            out_keys.add(aa[j])
            j -= 1
    if not out_keys:
        return protein_atoms, []
    removed: list[dict] = []
    for k in (k for c in by_chain.values() for k in c if k in out_keys):
        r = groups[k][0]
        label = f"{r.resname} {r.chain}{r.resseq}{(r.icode or '').strip()}"
        removed.append({"residuo": label, "atomos": len(groups[k]),
                        "faltan": mutilated(k)})
        LOG.warning("separate: REMOVED %s, chain end with an incomplete "
                    "backbone (%d atom(s), missing %s): pdb2pqr cannot rebuild "
                    "it and would abort. Being the end, no gap is left; if you "
                    "need it, complete it outside and run again.", label,
                    len(groups[k]), ",".join(mutilated(k)))
    return [a for a in protein_atoms
            if pdbio.residue_key(a) not in out_keys], removed


def _drop_detached_oxt(protein_atoms: list) -> tuple[list, list]:
    """F217: takes out an OXT that does NOT hang from the carboxyl C of its own
    residue (and its HXT, if it has one), naming it in the log.

    1HZY (SER A365) deposits its OXT at 3.273 A from the C and 1.32 A from the
    CB; the deposit itself lists it as a bond outlier (`_pdbx_validate_rmsd_bond`
    of the mmCIF and the wwPDB validation report: C-OXT target 1.229-1.231 A,
    z = 102). Such an atom is not the second O of a carboxylate: kept,
    `validate` aborts on the CB-OXT overlap, and nothing downstream would ever
    move it. Without it the C terminus is completed from the template (pdb2pqr
    and tleap both rebuild a missing OXT from N, CA, C, O).

    "Does not hang" = farther than ``s10_validate.MAX_BOND`` from its C, the
    same distance with which `validate` decides that a bond of the topology
    cannot be a real chemical bond: no new threshold. An OXT whose residue has
    no C is left alone (F143 deals with a mutilated end)."""
    import math

    from .s10_validate import MAX_BOND
    by_res: dict[tuple, dict] = {}
    for at in protein_atoms:
        by_res.setdefault(pdbio.residue_key(at), {})[at.name] = at
    out: set[int] = set()
    removed: list[dict] = []
    for names in by_res.values():
        oxt, c = names.get("OXT"), names.get("C")
        if oxt is None or c is None:
            continue
        d = math.dist((c.x, c.y, c.z), (oxt.x, oxt.y, oxt.z))
        if d <= MAX_BOND:
            continue
        out.add(id(oxt))
        if "HXT" in names:
            out.add(id(names["HXT"]))
        label = (f"{oxt.resname} {oxt.chain}{oxt.resseq}"
                 f"{(oxt.icode or '').strip()}")
        removed.append({"residuo": label, "atomo": "OXT",
                        "d_C_OXT": round(d, 3)})
        LOG.warning("separate: REMOVED the OXT of %s: it is %.2f A from the C "
                    "of its residue (> %.1f A, no chemical bond is that long), "
                    "so it is not the O of the carboxylate but an error of the "
                    "input. The C terminus gets the OXT of the template "
                    "(pdb2pqr / tleap) instead.", label, d, MAX_BOND)
    if not out:
        return protein_atoms, []
    return [a for a in protein_atoms if id(a) not in out], removed


def _default_partition(adduct) -> bool:
    from . import covalent
    return covalent.default_partition(adduct)


def _resolve_reaction(ctx: Ctx, center, protein_atoms, cof_resname,
                      modres_plans, adducts=()):
    """--reaction: resolves donor/acceptor/transferred against this system and
    leaves it in reaction.json. Without --reaction it does nothing."""
    from . import reactions

    ctx.paths.reaction_json.unlink(missing_ok=True)
    if not getattr(ctx.args, "reaction", None):
        return None
    present = {p.get("unit") or p.get("codigo") for p in modres_plans}
    info = reactions.resolve(
        ctx, center=center, atoms=protein_atoms,
        cof_resname=adducts[0].resname if adducts else cof_resname,
        present_modres=present, cof_species=cof_resname)
    ctx.paths.reaction_json.write_text(json.dumps(info, indent=2),
                                       encoding="utf-8")
    applied = reactions.apply_to_args(info, ctx.args)
    if applied:
        LOG.info("reaction: from --reaction %s these come out on their own: %s",
                 info["reaccion"], "; ".join(applied))
    return info


def _modified_residues(ctx: Ctx, all_atoms: list, structure: Path,
                       cof_resname: str | None):
    """Detects and plans the modified residues of the chain and the covalent
    adducts with the cofactor.

    Returns (plans, {residue_key: [already transformed atoms]}, keys of other
    chains, adducts) and writes modres.json. It aborts if any of them cannot be
    handled."""
    from . import modres

    a = ctx.args
    ctx.paths.modres_json.unlink(missing_ok=True)
    asked: set | None = None
    spec = getattr(a, "chains", None)
    if spec:
        asked = {c.strip() for c in str(spec).replace(" ", ",").split(",")
                 if c.strip()}

    # --- cofactor covalently bound to the chain ---
    adducts = _covalent_adducts(ctx, all_atoms, structure, cof_resname, asked)
    cov_by_residue = {}
    for ad in adducts:
        for r in ad.residues:
            cov_by_residue[reskey.make(r["chain"], r["resseq"])] = (ad, r)

    exclude = {x for x in (cof_resname, getattr(a, "ligand_ref_resname", None),
                           # F840: the ligand taken from the structure is not
                           # a modified residue of the chain
                           getattr(a, "lig_in_str", None))
               if x}
    findings = modres.detect(all_atoms, structure, exclude)
    # with --chains, what belongs to the other chains is going to be dropped
    # anyway: there is no point in aborting over a residue that is not going to
    # be in the system (nor in listing it as a "dropped" HETATM, which confuses)
    other_keys: set = set()
    if asked is not None:
        other_keys = {h.key for h in findings if h.chain not in asked}
        findings = [h for h in findings if h.chain in asked]

    plans = modres.plan(findings, a, structure) if findings else []
    by_key = reskey.index(plans)
    transformed = {}
    for h in findings:
        plan = by_key[h.key]
        transformed[h.key] = modres.apply(h, plan)
        if plan["policy"] == "revertir":
            e = modres.lookup(h.code)
            LOG.warning("separate: %s is REVERTED to %s (%s). It changes the "
                        "chemistry of the residue: if the modification is "
                        "real, --modres-keep %s.", h.label, plan["parent"],
                        e.note if e else "asked for with --modres-revert",
                        h.code)
        elif plan["policy"] == "convertir":
            LOG.info("separate: %s -> MET (the Se is from the phasing; --mse "
                     "keep to keep it)", h.label)
        elif plan["policy"] != "estandar":
            LOG.info("separate: modified residue %s -> %s%s (%s)",
                     h.label, plan["policy"],
                     f", unit {plan['unit']}" if plan["unit"] else "",
                     h.reason)

    # --- the adducts: the cofactor is fused with its residue ---
    from . import bonds as _bonds
    between_units = []
    for ad in adducts:
        unit_plans, unit_atoms, unit_bonds = _plan_adduct(ctx, ad, all_atoms)
        plans.extend(unit_plans)
        transformed.update(unit_atoms)
        between_units += unit_bonds
    # the second bond of a bicovalent one is declared by tleap with `bond`
    # (F78); it is always rewritten, so re-running without an adduct does not
    # leave an old one
    _bonds.replace_type(ctx.paths.bonds_json, "cofactor_covalente",
                             between_units)

    kept_plans = [p for p in plans if p["policy"] not in ("estandar",
                                                         "convertir",
                                                         "revertir")]
    if kept_plans:
        modres.save(ctx.paths.modres_json, kept_plans)
        LOG.warning("separate: %d non-standard residue(s) are KEPT in the "
                    "chain: %s", len(kept_plans), modres.summary(kept_plans))
    return plans, transformed, other_keys, adducts


def _covalent_adducts(ctx: Ctx, all_atoms: list, structure: Path,
                      cof_resname: str | None, asked: set | None):
    """Covalent cofactor-chain adducts, or [] if there are none (or if
    --no-covalent)."""
    from . import covalent

    a = ctx.args
    if getattr(a, "no_covalent", False) or not cof_resname:
        return []
    prot = [x for x in all_atoms if x.record == "ATOM"]
    adducts = covalent.detect(structure, cof_resname, prot, asked)
    if not adducts:
        return []
    spec = getattr(a, "covalent_link", None)
    adducts = [covalent.choose_linkage(ad, spec) if ad.bicovalent else ad
               for ad in adducts]
    fuse = getattr(a, "covalent_fuse", None)
    adducts = [covalent.choose_fusion(ad, fuse) for ad in adducts]
    for ad in adducts:
        covalent.check(ad, a)
    _check_one_unit_per_molecule(adducts)
    # the protonation state of the cofactor: once per CCD code, so that a
    # complex with six bilins does not repeat the same notice six times
    states: dict = {}
    for ad in adducts:
        code = ad.cof_resname.upper()
        if code not in states:
            states[code] = covalent.choose_state(
                code, getattr(a, "bilin_state", None))
        ad.state = states[code].name if states[code] else None
    LOG.warning(
        "separate: the cofactor is COVALENTLY bound to the chain: %s. ONE "
        "single unit is built with the residue and the cofactor together, so "
        "that the parameters of the junction come from the molecule itself. The "
        "cofactor is no longer a separate molecule: the masks of 'analyze' are "
        "those of the adduct (e.g. %s@N5). With --no-covalent it is treated as "
        "a loose cofactor, but that leaves the residue with an H it does not "
        "have and the cofactor may dissociate.", covalent.summary(adducts),
        adducts[0].resname)
    return adducts


def _adduct_variant(ad, state) -> str:
    """The 'variant' of the plan of an adduct.

    It is what `modres_param.library_key` puts into the key of the parameter
    library, so the protonation state of the COFACTOR has to be in it: the
    fingerprint of the key is over the CONNECTIVITY, and two states of a bilin
    have exactly the same bonds. Without this, two different species would share
    an entry and one would silently eat the other's parameters."""
    base = "bicovalente" if ad.bicovalent else "covalente"
    return f"{base}-{state.name}" if state else base


def _check_one_unit_per_molecule(adducts) -> None:
    """Two DIFFERENT cofactors cannot share the resname of the adduct.

    The catalogue gives one resname per LINKAGE, not per cofactor, so a PEB and
    a DBV both bound to a Cys through their CAA come out as the same unit
    (1XG0, where the alpha subunits carry DBV and the beta ones PEB). They are
    different molecules: `param` would parameterise the first one and the second
    would silently take its parameters. It is not hypothetical, so it aborts
    with the way out."""
    by_unit: dict[str, set] = {}
    labels: dict[str, list] = {}
    for ad in adducts:
        by_unit.setdefault(ad.resname, set()).add(ad.cof_resname.upper())
        labels.setdefault(ad.resname, []).append(ad.label)
    for unit, cofactors in sorted(by_unit.items()):
        if len(cofactors) > 1:
            raise PreflightError(
                f"[separate] {' and '.join(sorted(cofactors))} are bound to "
                f"the chain through the same kind of linkage, so both adducts "
                f"would be the unit {unit}, and they are DIFFERENT molecules "
                f"({'; '.join(labels[unit])}). molechestra has one parameter set per "
                "unit: ways out: --chains to keep the chains of a single "
                "cofactor, or --no-covalent to treat them as loose cofactors "
                "(it changes the chemistry).")


def _plan_adduct(ctx: Ctx, ad, all_atoms: list):
    """Parameterisation plans of the adduct, its already fused atoms and the
    bonds between units: (plans, {key: atoms}, bonds).

    The adduct is anchored in the protein residue (it keeps its chain, its
    number and its N/C, so the chain is not cut) and the atoms of the cofactor
    are added to it with the same resname. In a BIcovalent one (F78) the
    cofactor is fused with the FIRST residue; the second stays as another unit
    of the chain (covalent.second_unit) and the bond between the two is
    declared by tleap."""
    from . import covalent
    main_res = ad.residues[0]
    second = ad.residues[1] if ad.bicovalent else None
    state = covalent.cofactor_state(ad.cof_resname, ad.state) if ad.state \
        else None
    res_atoms = [x for x in all_atoms if x.record == "ATOM"
                 and x.chain == main_res["chain"]
                 and x.resseq == main_res["resseq"] and not x.icode]
    cof_atoms = [x for x in all_atoms if x.record == "HETATM"
                 and x.resname == ad.cof_resname
                 and (x.chain or "_") == ad.cof_chain
                 and x.resseq == ad.cof_num]
    if not res_atoms or not cof_atoms:
        raise StageError(
            f"[separate] could not gather the atoms of the adduct {ad.label} "
            f"({len(res_atoms)} of the residue, {len(cof_atoms)} of the "
            f"cofactor).")

    clash = ({x.name for x in res_atoms if (x.element or '').upper() != 'H'}
             & {x.name for x in cof_atoms if (x.element or '').upper() != 'H'})
    if clash:
        raise StageError(
            f"[separate] the residue and the cofactor of {ad.label} share "
            f"atom names ({', '.join(sorted(clash))}): they cannot be fused "
            "into one unit without renaming them. Way out: --no-covalent.")

    fused = []
    for x in res_atoms + cof_atoms:
        if (x.element or "").upper() == "H" or x.name == "OXT":
            continue
        x.record = "ATOM"
        x.resname = ad.resname
        x.chain = main_res["chain"]
        x.resseq = main_res["resseq"]
        x.icode = ""
        fused.append(x)

    plan = {"chain": main_res["chain"], "resseq": main_res["resseq"],
            "icode": "", "codigo": main_res["resname"],
            "parent": main_res["resname"], "policy": "parametrizar",
            "unit": ad.resname, "library": None,
            "variante": _adduct_variant(ad, state),
            "carga": None, "cabeza": "N", "cola": "C",
            "esqueleto_estandar": True, "faltan": [],
            "motivo": "covalent bond declared in _struct_conn",
            "covalente": {"cof_resname": ad.cof_resname,
                          "cof_chain": ad.cof_chain, "cof_num": ad.cof_num,
                          "enlaces": [{"atom_res": main_res["atom_res"],
                                       "atom_cof": main_res["atom_cof"]}],
                          "union": main_res.get("union"),
                          "estado": state.name if state else None,
                          "bicovalente": ad.bicovalent}}
    LOG.info("separate: adduct %s -> residue %s %s:%d with %d heavy atoms "
             "(%d of the residue + %d of the cofactor)", ad.label,
             ad.resname, plan["chain"], plan["resseq"], len(fused),
             len([x for x in res_atoms
                  if (x.element or "").upper() != "H" and x.name != "OXT"]),
             len([x for x in cof_atoms if (x.element or "").upper() != "H"]))
    key = reskey.of(plan)
    if not second:
        return [plan], {key: fused}, []

    u2 = covalent.second_unit(second["resname"])
    res2 = [x for x in all_atoms if x.record == "ATOM"
            and x.chain == second["chain"] and x.resseq == second["resseq"]
            and not x.icode and (x.element or "").upper() != "H"
            and x.name != "OXT"]
    if not any(x.name == second["atom_res"] for x in res2):
        raise StageError(
            f"[separate] {ad.label}: cannot find "
            f"{second['resname']}{second['resseq']}@{second['atom_res']}, "
            "the second bond of the adduct.")
    for x in res2:
        x.resname = u2
    plan["covalente"]["segundo"] = {
        "chain": second["chain"], "resseq": second["resseq"],
        "resname": second["resname"], "atom_res": second["atom_res"],
        "atom_cof": second["atom_cof"], "unidad": u2,
        "union": second.get("union")}
    plan["quitar_h"] = [second["atom_cof"]]
    plan2 = {"chain": second["chain"], "resseq": second["resseq"],
             "icode": "", "codigo": second["resname"],
             "parent": second["resname"], "policy": "parametrizar",
             "unit": u2, "library": None, "variante": "bicovalente",
             "carga": None, "cabeza": "N", "cola": "C",
             "esqueleto_estandar": True, "faltan": [],
             "motivo": f"second covalent bond of {ad.cof_resname}"
                       f"{ad.cof_num} (bicovalent)",
             "pareja": {"unidad": ad.resname, "chain": plan["chain"],
                        "resseq": plan["resseq"],
                        "atom": second["atom_cof"]},
             "quitar_h": [second["atom_res"]]}
    bond = {"a": {"chain": plan["chain"], "resseq": plan["resseq"],
                    "icode": "", "resname": ad.resname,
                    "atom": second["atom_cof"]},
              "b": {"chain": second["chain"], "resseq": second["resseq"],
                    "icode": "", "resname": u2, "atom": second["atom_res"]}}
    LOG.info("separate: %s is BICOVALENT: %s%d -> unit %s, bound to %s through "
             "%s-%s with 'bond' in tleap.", ad.label, second["resname"],
             second["resseq"], u2, ad.resname, second["atom_cof"],
             second["atom_res"])
    return ([plan, plan2],
            {key: fused,
             reskey.make(plan2["chain"], plan2["resseq"]): res2},
            [bond])


def _model_loops_if_asked(ctx: Ctx) -> dict | None:
    """--on-gaps model: rebuilds the short internal gaps over full.pdb.

    It is done over full.pdb (the gemmi conversion, which keeps the sequence of
    the original file) and not over protein_raw.pdb: without SEQRES /
    _entity_poly_seq there is no way of knowing WHAT is missing.

    F555: the loop of a system is modelled ONCE. The model is kept in the work
    dir (`paths.loops_model_pdb`) with its provenance
    (`paths.loops_model_json`, also in state.json); a later run with the same
    input and the same gap parameters reuses it instead of re-modelling. A
    changed input or --max-gap re-models and says so; --remodel-loops forces
    a new model.
    """
    if (getattr(ctx.args, "on_gaps", None) or "").lower() != "model":
        return None
    from . import loops

    p = ctx.paths
    max_len = getattr(ctx.args, "max_gap", None)
    max_len = loops.DEFAULT_MAX_GAP if max_len is None else int(max_len)
    spec = getattr(ctx.args, "chains", None)
    chains = {c.strip() for c in str(spec).replace(" ", ",").split(",")
               if c.strip()} if spec else None
    key = loops.reuse_key(p.full_pdb, max_len)
    prov = loops.reusable_model(p.loops_model_pdb, p.loops_model_json, key,
                                remodel=bool(getattr(ctx.args,
                                                     "remodel_loops", False)))
    pre_loops = p.full_pdb.with_suffix(".pdb.pre-loops")
    if prov is not None:
        info = dict(prov.get("info") or {})
        # F557: --chains is not in the reuse key, so the long-gap check of
        # the modelling is run again against the chains of THIS run
        loops.abort_on_open_gaps(info.get("open_gaps") or [], max_len, chains)
        p.full_pdb.replace(pre_loops)
        copy_file(p.loops_model_pdb, p.full_pdb)
        info["reused"] = True
        info["provenance"] = {k: v for k, v in prov.items() if k != "info"}
        # F559: the versions are not in the key either; say when they differ
        diff = loops.stack_differences(prov)
        LOG.warning("loops: the loop model made for this system on %s is "
                    "REUSED (%s residue(s), %s sha256 %s...); --remodel-loops "
                    "makes a new one.%s", prov.get("created", "?"),
                    info.get("n_residuos", "?"), p.loops_model_pdb.name,
                    prov["model_sha256"][:12],
                    (" It was made with a different stack: "
                     + "; ".join(diff) + ". It is reused as it is; a new "
                     "model here would not be the same loop.") if diff else "")
        return info

    info = loops.model_missing_loops(p.full_pdb, p.full_fixed_pdb,
                                     max_len=max_len, chains=chains or None,
                                     seed=key["seed"])
    if info["n_residuos"]:
        info["provenance"] = loops.keep_model(
            p.full_fixed_pdb, p.loops_model_pdb, p.loops_model_json, key,
            info)
        # from here on the work is done over the rebuilt structure
        p.full_pdb.replace(pre_loops)
        p.full_fixed_pdb.replace(p.full_pdb)
        LOG.info("separate: carrying on with the rebuilt structure (the "
                 "original was left in full.pdb.pre-loops; the loop model of "
                 "this system is kept in %s)", p.loops_model_pdb.name)
    else:
        loops.drop_model(p.loops_model_pdb, p.loops_model_json)
    return info


def _one_char_chains(structure: Path) -> None:
    """The PDB format has ONE column for the chain. An mmCIF with long names
    (AA, AB... in cryo-microscopy and large complexes) comes out of `gemmi
    convert` shifted by a column ('ALAAB'), and when reading it 'AA' and 'BA'
    both ended up as 'A': two chains merged into one, without a warning. It is
    stopped."""
    try:
        import gemmi
        st = gemmi.read_structure(str(structure))
    except Exception:                           # noqa: BLE001 - without gemmi py
        return
    long_names = sorted({ch.name for m in st for ch in m if len(ch.name) > 1})
    if long_names:
        raise PreflightError(
            f"[separate] the structure uses chain names of more than one "
            f"character ({', '.join(long_names[:8])}"
            f"{'...' if len(long_names) > 8 else ''}), and the PDB format the "
            "pipeline uses has a single column: chains would be mixed up.\n"
            "  Extract the chains you need first and rename them, e.g.:\n"
            f"    gemmi convert --shorten {structure.name} short.cif\n"
            "  (write down the name mapping it prints) and use short.cif.")


def _het_resnames(full_pdb: Path) -> set[str]:
    return {a.resname for a in pdbio.iter_atoms(full_pdb) if a.record == "HETATM"}


#: waters: dropping them is the normal thing, no loud warning (resnames.WATER;
#: it adds T3P to the old list, a name no crystal writes)
WATER_RESNAMES = WATER

#: metal ions that are usually CATALYTIC or structurally essential. If they turn
#: up, molechestra stands its ground: removing them gives an incorrect system and the
#: checks of 'validate' do NOT detect it (tleap neutralises the charge with
#: Na+).
#: This is the net by NAME; the backstop is by ELEMENT (METAL_ELEMENTS), which
#: catches any resname that is not in this list.
METAL_RESNAMES = {
    "ZN", "MG", "MN", "FE", "FE2", "FE3", "CU", "CU1", "CU2", "NI", "CO",
    "CA", "CD", "HG", "MO", "W", "V",
    # clusters and prosthetic groups with a metal (see CLUSTER_RESNAMES)
    "SF4", "FES", "F3S", "HEM", "HEC", "HEB", "HEA", "HEO", "SRM", "MOS",
    "CLF", "ICS", "CUA", "B12", "COB",
}

#: Metallic elements that cannot be dropped without a warning. The alkalis
#: (Na+, K+... of the buffer: tleap puts its own in) are deliberately left out.
#: F5 (2026-09-30): only the resname used to be looked at, and an F3S, an HEB or
#: a metal with a code that was not in the list was dropped with a mere warning.
#: The element does not depend on what the residue is called.
METAL_ELEMENTS = {
    "BE", "MG", "AL", "CA", "SC", "TI", "V", "CR", "MN", "FE", "CO", "NI",
    "CU", "ZN", "GA", "SR", "Y", "ZR", "MO", "RU", "RH", "PD", "AG", "CD",
    "IN", "SN", "BA", "LA", "CE", "PR", "ND", "SM", "EU", "GD", "TB", "DY",
    "HO", "ER", "TM", "YB", "LU", "HF", "TA", "W", "RE", "OS", "IR", "PT",
    "AU", "HG", "TL", "PB", "BI", "U",
}


def is_metal(atom) -> bool:
    """Is the atom of a (non-alkali) metallic element?"""
    return (getattr(atom, "element", "") or "").strip().upper() in METAL_ELEMENTS


def _filter_chains(ctx: Ctx, protein_atoms: list, cof_by_chain: dict):
    """--chains A[,B]: keep only those protein chains.

    What it is for: an asymmetric unit usually carries several copies of the
    protein (2 dimers, 4 monomers...) and one is almost always enough. In 3ZDN,
    keeping chain A brings the system down from ~300k atoms to ~61k, that is,
    from 17 h per replica to 4.5 h. It used to be necessary to trim the file by
    hand with gemmi, taking care not to lose the _chem_comp_bond block of the
    mmCIF.

    The cofactor is filtered with the SAME criterion, unless --cofactor-chains
    was asked for explicitly: leaving the cofactor of a chain whose protein was
    dropped is leaving it floating in water."""
    a = ctx.args
    spec = getattr(a, "chains", None)
    if not spec:
        return protein_atoms, cof_by_chain

    asked = [c.strip() for c in str(spec).replace(" ", ",").split(",")
             if c.strip()]
    if not asked:
        return protein_atoms, cof_by_chain

    present = sorted({x.chain for x in protein_atoms})
    missing = [c for c in asked if c not in present]
    if missing:
        raise PreflightError(
            f"[separate] --chains asked for {missing}, which are not in the "
            f"structure.\n  Protein chains present: {present}")

    kept = [x for x in protein_atoms if x.chain in asked]
    dropped = [c for c in present if c not in asked]
    LOG.info("separate: --chains %s -> keeping %d of %d protein chain(s), "
             "%d of %d atoms%s", ",".join(asked), len(asked),
             len(present), len(kept), len(protein_atoms),
             f" (dropping {', '.join(dropped)})" if dropped else "")

    if not cof_by_chain:
        return kept, cof_by_chain

    asked_cof = getattr(a, "cofactor_chains", None)
    if asked_cof:
        # the user said so by hand: it is honoured, but it warns if it does not
        # add up
        outside = [c.strip() for c in str(asked_cof).split(",")
                   if c.strip() and c.strip() not in asked]
        if outside:
            LOG.warning("separate: --cofactor-chains asks for %s but those "
                        "protein chains are not in --chains. The cofactor is "
                        "going to be left without its protein around it.",
                        ", ".join(outside))
        return kept, cof_by_chain

    outside = sorted(c for c in cof_by_chain if c not in asked)
    if outside:
        LOG.info("separate: the cofactor of chain(s) %s is dropped as well "
                 "(its protein is not there; it would be left floating in "
                 "water)", ", ".join(outside))
    filtered = {c: v for c, v in cof_by_chain.items() if c in asked}
    if not filtered:
        LOG.warning("separate: no copy of the cofactor falls in the chains "
                    "that were asked for (%s). If the cofactor carries another "
                    "chain identifier, pass it with --cofactor-chains.",
                    ", ".join(asked))
    return kept, filtered


#: Monoatomic ions Amber knows how to treat with the NON-BONDED model, with the
#: unit name of atomic_ions.lib, the atom name it expects and the formal charge.
#: Verified against $AMBERHOME/dat/leap/lib/atomic_ions.lib (2026-09-18).
#:
#: Careful with CU1 (Cu+): the unit is called CU1 but its atom is called CU.
SUPPORTED_IONS: dict[str, dict] = {
    "ZN":  {"atom": "ZN", "charge": 2, "type": "Zn2+"},
    "MG":  {"atom": "MG", "charge": 2, "type": "Mg2+"},
    "MN":  {"atom": "MN", "charge": 2, "type": "Mn2+"},
    "FE":  {"atom": "FE", "charge": 3, "type": "Fe3+"},
    "FE2": {"atom": "FE2", "charge": 2, "type": "Fe2+"},
    "CU":  {"atom": "CU", "charge": 2, "type": "Cu2+"},
    "CU1": {"atom": "CU", "charge": 1, "type": "Cu+"},
    "NI":  {"atom": "NI", "charge": 2, "type": "Ni2+"},
    "CO":  {"atom": "CO", "charge": 2, "type": "Co2+"},
    "CA":  {"atom": "CA", "charge": 2, "type": "Ca2+"},
    "CD":  {"atom": "CD", "charge": 2, "type": "Cd2+"},
    "HG":  {"atom": "HG", "charge": 2, "type": "Hg2+"},
    "K":   {"atom": "K",  "charge": 1, "type": "K+"},
    "NA":  {"atom": "NA", "charge": 1, "type": "Na+"},
}

#: Groups that are NOT monoatomic ions: iron-sulfur clusters and prosthetic
#: groups. The non-bonded model is no use for these; parameters of their own or
#: a bonded model (MCPB.py) are needed.
CLUSTER_RESNAMES = {"SF4", "FES", "F3S", "HEM", "HEC", "HEB", "HEA", "HEO",
                    "SRM", "MOS", "CLF", "ICS", "CUA", "B12", "COB"}

#: What is KNOWN about the clusters molechestra does not parameterise on its own yet.
#: Without this, they all get the same generic advice ("published parameters or
#: MCPB.py ones"), which is true but sends somebody who already has the
#: published parameters at hand off to do QM. See PROJECT.md 13.1 and 14.2.
CLUSTER_HINTS = {
    # F261: these used to say the parameters "ARE published". They are not
    # complete: Carvalho & Swart publish only the Fe-S bond constants (SI,
    # Table S1), the atom types (Table 3) and the Fe charges (Table 2).
    "FES": (
        "[Fe2S2] cluster. Carvalho & Swart (J. Chem. Inf. Model. 2014, 54, "
        "613-620, doi 10.1021/ci400718m, the same work as the Fe4S4 package) "
        "publish for [Fe2S2(SCH3)4]2+/+ only the Fe-S bond constants, the atom "
        "types and the Fe charges: no charges for the sulfides and the Cys, no "
        "angles, no LJ. molechestra builds it BONDED with --fes-state ox|red, with "
        "parameters derived by MCPB.py + Psi4 in the spin state of that paper "
        "(cofactors/published/metal/README.md); otherwise 'molechestra mcpb' with a "
        "hand-written input (key broken_symmetry)."),
    "F3S": (
        "[Fe3S4] cluster. Carvalho & Swart (J. Chem. Inf. Model. 2014, 54, "
        "613-620, doi 10.1021/ci400718m, the same work as the Fe4S4 package) "
        "publish for [Fe3S4(SCH3)3]+/0 only the Fe-S bond constants, the atom "
        "types and the Fe charges: no charges for the sulfides and the Cys, no "
        "angles, no LJ. molechestra builds it BONDED with --fes-state ox|red, with "
        "parameters derived by MCPB.py + Psi4 in the spin state of that paper "
        "(cofactors/published/metal/README.md); otherwise 'molechestra mcpb' with a "
        "hand-written input (key broken_symmetry)."),
    "HEC": (
        "heme c: it is bound to the protein through TWO thioether bonds to the "
        "Cys of the CXXCH motif, it is not a group that can be treated loose. "
        "It is a bicovalent group with no published parameters in molechestra: "
        "it is built "
        "with MCPB.py + Psi4 (--metal-sites mcpb --heme-state <state>, from "
        "the mmCIF, whose _struct_conn gives the two thioethers)."),
}


def cluster_hint(resname: str) -> str:
    """What is known about that cluster, or '' if there is nothing to add."""
    return CLUSTER_HINTS.get((resname or "").strip().upper(), "")


def hints_block(resnames) -> str:
    """The hints of the resnames that have one, ready for the message."""
    lines = []
    for rn in sorted({(r or "").strip().upper() for r in resnames}):
        hint = cluster_hint(rn)
        if hint:
            lines.append(f"    {rn}: {hint}")
    return "\n".join(lines)


#: with --chains, an ion of another chain is kept all the same if it ends up
#: within this distance (A) of some heavy atom of the protein that stays: an ion
#: at the interface. The first-shell metal-ligand distances are <= 2.8 A, except
#: for K+, which since F189 reaches 3.2 A (Harding 2006, Table 3): for K+ this
#: margin is 0.3 A, not 0.7. The new cutoffs of F190 do not change this: of the
#: five, SUPPORTED_IONS only has Ni (2.5) and Cd (2.8); Li, Sr and Ba are not
#: supported ions and never get here (they only come in through --metal-sites
#: mcpb).
ION_PROTEIN_DIST = 3.5


def _ion_of_what_remains(x, asked: set, xyz_prot) -> bool:
    if x.chain in asked:
        return True
    if xyz_prot is None or not len(xyz_prot):
        return False
    import numpy as np
    d2 = ((xyz_prot - np.array([x.x, x.y, x.z])) ** 2).sum(axis=1)
    return bool(d2.min() <= ION_PROTEIN_DIST ** 2)


def hemes_c_of_dropped_chains(all_atoms: list, chains: set | None,
                              covalent: list) -> set:
    """F271: keys (chain, resseq, icode, resname) of the hemes c whose two
    thioethers (`_struct_conn`) go to Cys of chains --chains drops. Unlike a
    loose cluster at an interface (review of F156), such a heme is covalently
    part of that protein: it goes away with it. 2CTH --chains A used to stop
    over the four hemes of chain B."""
    if not chains:
        return set()
    partners: dict[tuple, set] = {}
    for e in covalent or []:
        for me, other in (("1", "2"), ("2", "1")):
            if e[f"res{me}"] == "HEC" and e[f"atom{me}"] in ("CAB", "CAC"):
                partners.setdefault((e[f"chain{me}"], int(e[f"num{me}"])),
                                    set()).add(e[f"chain{other}"])
    import math
    kept = [a for a in all_atoms if a.record == "ATOM" and a.chain in chains
            and (a.element or a.name[:1]).strip().upper() in ("N", "S", "O")]
    hemes: dict[tuple, list] = {}
    for x in all_atoms:
        if x.record == "HETATM" and x.resname == "HEC" and x.chain not in chains:
            hemes.setdefault((*reskey.of(x),
                              x.resname), []).append(x)
    out = set()
    for k, ats in hemes.items():
        p = partners.get((k[0], k[1]))
        if not p or p & chains:
            continue
        # an axial ligand from a kept chain (domain swap) keeps it stopping:
        # any N/S/O of a kept chain within the MCPB cut_off of its Fe (review
        # of F271; the geometry only stops here, it never makes a bond)
        fe = [x for x in ats if (x.element or "").strip().upper() == "FE"]
        if any(math.dist((f.x, f.y, f.z), (a.x, a.y, a.z))
               <= metalsites.CUTOFF_MCPB for f in fe for a in kept):
            continue
        out.add(k)
    return out


def metals_of_dropped_chains(all_atoms: list, chains: set | None,
                                   cofactor: str | None = None) -> set:
    """Keys (chain, resseq, icode, resname) of the MONOATOMIC METAL IONS of the
    chains --chains drops and that do not touch the protein that stays (farther
    than ION_PROTEIN_DIST from every heavy atom of the chains that were asked
    for). They go away with their protein, the same as in keep_structural_ions:
    they are not "a metal molechestra would drop" (F156: 4AZU --chains A used to stop
    over the Cu of B-D). The clusters and prosthetic groups (SF4, HEM...) and
    the cofactor that was asked for do NOT come in: a cluster at the interface
    has to keep stopping the guard (review of F156)."""
    if not chains:
        return set()
    import numpy as np
    prot = [x for x in all_atoms if x.record == "ATOM" and x.chain in chains
            and (x.element or "").strip().upper() != "H"]
    xyz = np.array([[x.x, x.y, x.z] for x in prot]) if prot else None
    by_res: dict[tuple, list] = {}
    for x in all_atoms:
        if x.record == "HETATM":
            k = (*reskey.of(x), x.resname)
            by_res.setdefault(k, []).append(x)
    out = set()
    for k, ats in by_res.items():
        if (len(ats) != 1 or k[0] in chains or not is_metal(ats[0])
                or (cofactor and k[3] == cofactor)):
            continue
        if not _ion_of_what_remains(ats[0], chains, xyz):
            out.add(k)
    return out


def keep_structural_ions(ctx: Ctx, exclude: set | None = None,
                         protein: list | None = None) -> dict[str, int]:
    """Writes the monoatomic ions of the crystal to ions_xtal.pdb
    (--keep-ions).

    It is the NON-BONDED model: the ion is left as a particle with its formal
    charge and its Lennard-Jones parameters, without bonds to the protein. It is
    good for structural ions and for most divalent ones; it is NO use for a
    catalytic centre where the metal changes its coordination or oxidation state
    during the reaction; for that a bonded model is needed (MCPB.py, which comes
    with AmberTools and needs Gaussian).

    With --chains, the ions of the dropped chains are dropped as well (unless
    they touch the protein that stays: `protein`, the already filtered atoms).
    They all used to come in: 4AZU with --chains A carried the 4 Cu2+, three of
    them loose in the water and +6 of charge that was not the system's.

    Returns {resname: count}.
    """
    a = ctx.args
    if not getattr(a, "keep_ions", False):
        return {}

    spec = getattr(a, "chains", None)
    asked = ({c.strip() for c in str(spec).replace(" ", ",").split(",")
              if c.strip()} if spec else None)
    xyz_prot = None
    if asked and protein:
        import numpy as np
        xyz_prot = np.array([[x.x, x.y, x.z] for x in protein
                             if (getattr(x, "element", "") or "").strip().upper()
                             != "H"])

    found: dict[str, list] = {}
    outside: list[str] = []
    for x in pdbio.iter_atoms(ctx.paths.full_pdb):
        if x.record != "HETATM":
            continue
        # the metal of a BONDED site already comes in with its site: do not
        # duplicate it
        if exclude and reskey.of(x) in exclude:
            continue
        if x.resname not in SUPPORTED_IONS:
            continue
        if asked and not _ion_of_what_remains(x, asked, xyz_prot):
            outside.append(f"{x.resname} {x.chain}{x.resseq}")
            continue
        found.setdefault(x.resname, []).append(x)
    if outside:
        LOG.info("separate: --chains: %d ion(s) of the other chains are dropped "
                 "(%s): without their protein they would be left loose in the "
                 "water.", len(outside), ", ".join(outside[:8]))

    if not found:
        LOG.info("separate: --keep-ions but the structure carries none of the "
                 "supported monoatomic ions (%s).",
                 ", ".join(sorted(SUPPORTED_IONS)))
        return {}

    lines, serial, total_charge = [], 0, 0
    for resname in sorted(found):
        info = SUPPORTED_IONS[resname]
        for x in found[resname]:
            serial += 1
            at = pdbio.Atom("HETATM", serial, info["atom"], resname, "I",
                            7000 + serial, x.x, x.y, x.z, info["atom"][:2])
            lines.append(pdbio.format_atom(at, serial=serial))
            lines.append("TER")
            total_charge += info["charge"]
    ctx.paths.ions_pdb.write_text("\n".join(lines) + "\nEND\n",
                                  encoding="utf-8")

    detail = ", ".join(f"{r} x{len(v)} ({SUPPORTED_IONS[r]['type']})"
                       for r, v in sorted(found.items()))
    LOG.info("separate: %d structural ion(s) are KEPT: %s -> %s "
             "(total formal charge %+d)", serial, detail,
             ctx.paths.ions_pdb.name, total_charge)
    LOG.info("separate: NON-BONDED model (Li/Merz 12-6 by default). If any of "
             "them is a catalytic centre that changes its coordination, this is "
             "not enough: a bonded model is needed (MCPB.py).")
    return {r: len(v) for r, v in found.items()}


#: water oxygen atom names that turn up in crystallographic PDBs
WATER_O_NAMES = {"O", "OW", "OH2", "O1"}

#: default radius (A) around the site for keeping waters
DEFAULT_WATER_RADIUS = 5.0


def keep_crystal_waters(ctx: Ctx, center=None, exclude: set | None = None) -> int:
    """Writes the crystallographic waters to be kept to waters_xtal.pdb.

    `--keep-waters`:
      * none (default) : none, tleap solvates from scratch. It is the usual
                         thing.
      * site           : the ones whose oxygen is <= --water-radius from the
                         centre of the site (the same centre the docking uses).
      * all            : all the ones of the crystal.

    Only the OXYGEN is kept: the H of the crystal are almost never there and
    tleap rebuilds them from the WAT template. The resname is normalised to WAT
    and the atom to O, which is what tleap expects.

    Returns how many waters were kept. Their O is position-restrained with
    the solute in mini, heat and every eq stage with weight > 0, and released
    with everything else in the last eq stage (F383): md-inputs finds them in
    the prmtop by coordinates (xtal_waters) and adds them to the mask. They
    stay `WAT` (SETTLE, counts by WAT); the H are tleap's.
    """
    a = ctx.args
    mode = (getattr(a, "keep_waters", None) or "none").lower()
    if mode == "none":
        return 0
    if mode not in ("site", "all"):
        raise PreflightError(
            f"--keep-waters '{mode}' does not exist. Options: none, site, all.")

    radius = float(getattr(a, "water_radius", None) or DEFAULT_WATER_RADIUS)
    exclude = exclude or set()
    # the water coordinating a metal of a bonded site already comes in with the
    # site
    oxygens = [x for x in pdbio.iter_atoms(ctx.paths.full_pdb)
               if x.resname in WATER_RESNAMES and x.name in WATER_O_NAMES
               and reskey.of(x) not in exclude]
    if not oxygens:
        LOG.info("separate: --keep-waters %s but the structure carries no "
                 "crystallographic waters.", mode)
        return 0

    if mode == "site":
        if center is None:
            raise PreflightError(
                "--keep-waters site needs the centre of the site, which comes "
                "from the same option as the docking box (--center-on). Use "
                "--keep-waters all if you want to keep all of them.")
        cx, cy, cz = center
        r2 = radius * radius
        chosen = [x for x in oxygens
                  if (x.x - cx) ** 2 + (x.y - cy) ** 2 + (x.z - cz) ** 2 <= r2]
    else:
        chosen = oxygens

    if not chosen:
        LOG.warning("separate: --keep-waters site found no water closer than "
                    "%.1f A to the centre of the site (there are %d in the "
                    "structure). Raise --water-radius if you expected any.",
                    radius, len(oxygens))
        return 0

    lines = []
    for i, x in enumerate(chosen, start=1):
        at = pdbio.Atom("ATOM", i, "O", "WAT", "W", 8000 + i,
                        x.x, x.y, x.z, "O")
        lines.append(pdbio.format_atom(at, serial=i))
        lines.append("TER")
    ctx.paths.waters_pdb.write_text("\n".join(lines) + "\nEND\n",
                                    encoding="utf-8")
    LOG.info("separate: %d crystallographic water(s) of %d are KEPT "
             "(--keep-waters %s%s) -> %s. tleap rebuilds their H; their O is "
             "restrained with the solute during minimisation, heating and the "
             "equilibration until its last, unrestrained stage (F383).",
             len(chosen), len(oxygens), mode,
             f", radius {radius:.1f} A" if mode == "site" else "",
             ctx.paths.waters_pdb.name)
    return len(chosen)


def _metal_sites(ctx: Ctx, all_atoms: list) -> list:
    """Detects the bonded sites (metalsites.py) and leaves metal_sites.json.

    --metal-sites off: none is built (the metals follow the old route:
    --keep-ions or abort)."""
    a = ctx.args
    p = ctx.paths
    mode = (getattr(a, "metal_sites", None) or "auto").lower()
    if mode not in ("auto", "off", "mcpb"):
        raise PreflightError(f"--metal-sites '{mode}' does not exist: auto, "
                             "mcpb or off.")
    if mode == "off":
        metalsites.save(p.metal_sites_json, [])
        return []
    spec = getattr(a, "chains", None)
    chains = ({c.strip() for c in str(spec).replace(" ", ",").split(",")
                if c.strip()} if spec else None)
    zn_water = getattr(a, "zn_water", None)
    if zn_water and getattr(a, "keep_ions", False) and mode != "mcpb":
        # 1CA2 (2026-10-06): the ZAFF Zn with water was asked for and the
        # non-bonded Zn was obtained, without a word
        LOG.warning("separate: --zn-water %s has NO effect with --keep-ions: "
                    "--keep-ions puts the Zn in with the NON-bonded model and "
                    "the ZAFF site is not built. For the bonded Zn (3 His + "
                    "water) drop --keep-ions.", zn_water)
    cof = getattr(a, "cofactor_resname", None)
    # --metal-site-params: a site with parameters the user brings
    # (metal_external); its crystal groups are not looked at by detect
    external, ext_keys = None, set()
    if getattr(a, "metal_site_params", None):
        from . import metal_external
        manifest = metal_external.load(Path(a.metal_site_params))
        external, consumed = metal_external.build_site(manifest, all_atoms)
        external.external = metal_external.install(manifest, ctx.work)
        ext_keys = {tuple(c) for c in consumed}
        LOG.warning("separate: site %s with parameters PROVIDED BY THE USER "
                    "(%s): not distributed with molechestra; 'methods' cites it "
                    "with the sha256 of the files.", manifest["name"],
                    manifest["citation"])
    sites, site_warnings = metalsites.detect(
        all_atoms, keep_ions=bool(getattr(a, "keep_ions", False)),
        zn_water=zn_water.lower() if zn_water else None, chains=chains,
        mcpb=mode == "mcpb",
        charges=metalsites.parse_per_element(
            getattr(a, "metal_charge", None), "--metal-charge"),
        spins=metalsites.parse_per_element(
            getattr(a, "metal_spin", None), "--metal-spin"),
        exclude={cof} if cof else None,
        mcpb_elements={x.strip().upper() for x in str(
            getattr(a, "mcpb_metals", None) or "").split(",") if x.strip()}
        or None,
        heme_state=getattr(a, "heme_state", None),
        ignore_het=bool(getattr(a, "ignore_het", False)),
        fes_state=getattr(a, "fes_state", None),
        fes_cys=parse_fes_cys(getattr(a, "fes_cys", None)),
        # heme c: its two thioethers come from the _struct_conn of the mmCIF
        covalent=_covalent_bonds_of_input(a), exclude_keys=ext_keys)
    if external is not None:
        n = max((r["resseq"] for s in sites for r in s.residues),
                default=metalsites.METAL_RESSEQ - 1) + 1
        for r in external.residues:
            r["chain"], r["resseq"], r["icode"] = metalsites.METAL_CHAIN, n, ""
            n += 1
        sites.append(external)
    _check_site_force_field(a, sites)
    for x in site_warnings:
        LOG.warning("separate: metal site without a bonded package: %s.", x)
    metalsites.save(p.metal_sites_json, sites)
    if sites:
        LOG.info("separate: %d BONDED metal site(s) -> %s. The residues that "
                 "coordinate are renamed in 'protonate' and the bond is "
                 "declared in 'tleap'.", len(sites), p.metal_sites_json.name)
    return sites


def _covalent_bonds_of_input(a) -> list:
    """`_struct_conn` covalent bonds of the input mmCIF ([] for a PDB)."""
    from . import modres
    s = getattr(a, "structure", None)
    return modres.covalent_bonds(Path(s)) if s else []


def _check_site_force_field(a, sites: list) -> None:
    """A published package was derived for ONE protein force field and ONE water
    (the heme of 4ZF6: ff14SB, and the LJ of the Fe is the IOD one for TIP3P).
    With others, the site is not the published model: it is stopped before
    building it."""
    protein_ff = default(a, "protein_ff")
    water = default(a, "water").lower()
    for s in sites:
        pkg = metalsites.PACKAGES.get(s.package)
        if not pkg:
            continue
        if pkg.get("agua") and pkg["agua"] != water:
            raise PreflightError(
                f"[separate] the site '{s.description}' (package {s.package}) "
                f"was parameterised with {pkg['agua'].upper()} water (the LJ of "
                f"the metal is for that water) and the run uses --water "
                f"{water}. Use --water {pkg['agua']} or build the site with "
                f"--metal-sites mcpb.")
        if (pkg.get("mol2") and pkg.get("ff_origin")
                and pkg["ff_origin"].lower() != protein_ff.lower()):
            raise PreflightError(
                f"[separate] the site '{s.description}' (package {s.package}) "
                f"uses types and charges of {pkg['ff_origin']} in the residue "
                f"that coordinates, and the run uses --protein-ff "
                f"{protein_ff}. Use --protein-ff {pkg['ff_origin']} or "
                f"--metal-sites mcpb.")


def _report_ignored_het(ctx: Ctx, het_ignored: dict[str, int],
                        with_metal: set[str] | None = None) -> None:
    """Reports EVERY HETATM the stage drops and aborts if there are metals.

    Silently dropping a catalytic metal (or a heme) is the most expensive
    mistake of the pipeline: the system is wrong and every later check passes.
    Escape: --ignore-het.

    `with_metal` are the resnames that carry some atom of a metallic element:
    they count as a metal even if the name is not in METAL_RESNAMES.
    """
    with_metal = set(with_metal or ())
    if not het_ignored:
        return

    waters = {r: n for r, n in het_ignored.items() if r in WATER_RESNAMES}
    others = {r: n for r, n in het_ignored.items() if r not in WATER_RESNAMES}
    # what --keep-ions is going to keep is NOT being dropped: take it out of the
    # list, or the log would say the opposite of what happens. The flag is
    # looked at and not the file because this report runs BEFORE the extraction.
    if getattr(ctx.args, "keep_ions", False):
        others = {r: n for r, n in others.items() if r not in SUPPORTED_IONS}

    if waters:
        mode = (getattr(ctx.args, "keep_waters", None) or "none").lower()
        if mode == "none":
            LOG.info("separate: %d atom(s) of crystallographic water (%s) are "
                     "dropped: that is the usual thing, tleap solvates again. "
                     "With --keep-waters site the ones of the active site are "
                     "kept.",
                     sum(waters.values()), ", ".join(sorted(waters)))
        else:
            LOG.info("separate: %d atom(s) of crystallographic water (%s) do "
                     "not go to the protein; the ones that are kept come out "
                     "separately in %s (--keep-waters %s).",
                     sum(waters.values()), ", ".join(sorted(waters)),
                     ctx.paths.waters_pdb.name, mode)
    if not others:
        return

    detail = ", ".join(f"{r} ({n} atoms)" for r, n in sorted(others.items()))
    LOG.warning("separate: these HETATM are DROPPED (they are not the cofactor "
                "that was asked for): %s", detail)

    metals = {r: n for r, n in others.items()
              if r in METAL_RESNAMES or r in with_metal}
    keep_ions = getattr(ctx.args, "keep_ions", False)
    if metals and keep_ions:
        # the supported monoatomic ones were already kept separately; whatever
        # is left is not covered by the non-bonded model
        metals = {r: n for r, n in metals.items() if r not in SUPPORTED_IONS}
        if metals:
            LOG.warning("separate: --keep-ions does not cover %s: they are "
                        "clusters, prosthetic groups or ions without "
                        "parameters in atomic_ions.lib. They need parameters "
                        "of their own or a bonded model (MCPB.py).",
                        ", ".join(sorted(metals)))
    if metals and not getattr(ctx.args, "ignore_het", False):
        listed = ", ".join(f"{r} x{n}" for r, n in sorted(metals.items()))
        ions = sorted(r for r in metals if r in SUPPORTED_IONS)
        groups = sorted(r for r in metals if r not in SUPPORTED_IONS)
        options = []
        if ions and not keep_ions:
            options.append(
                f"    * {', '.join(ions)}: monoatomic ion with parameters in "
                "AMBER -> --keep-ions\n"
                "      (Li/Merz 12-6 non-bonded model; good for structural "
                "ions, not for a\n"
                "      metal that changes its coordination during the "
                "reaction)")
        if groups:
            options.append(
                f"    * {', '.join(groups)}: cluster/prosthetic group with a "
                "metal. GAFF has no types\n"
                "      for metals, so molechestra does NOT parameterise it on its "
                "own. If it is your cofactor:\n"
                "      --cofactor-resname "
                f"{groups[0]} with published parameters or MCPB.py ones\n"
                "      (--cofactor-lib/--cofactor-prep + --cofactor-frcmod, or "
                "'molechestra params --add')")
            # about some of them MORE is known than the generic advice, and what
            # is known changes what is worth doing: sending somebody who already
            # has the published parameters off to do QM costs them hours for
            # nothing
            hints = hints_block(groups)
            if hints:
                options.append("    About these in particular:\n" + hints)
        options.append("    * if it is structural/peripheral and you accept "
                       "running without it:  --ignore-het")
        raise StageError(
            f"[separate] the structure has metals or metallic groups that "
            f"molechestra would drop: {listed}.\n"
            "  Removing a catalytic metal gives a SCIENTIFICALLY INCORRECT "
            "system, and the\n"
            "  checks of 'validate' do not detect it (tleap neutralises the "
            "charge with Na+).\n"
            "  Options:\n" + "\n".join(options))
    if metals:
        LOG.warning("separate: --ignore-het is on: carrying on WITHOUT %s. "
                    "Make sure it does not take part in the reaction.",
                    ", ".join(sorted(metals)))


def _parse_box_arg(a) -> list[float] | None:
    if not getattr(a, "box", None):
        return None
    try:
        vals = [float(v) for v in str(a.box).split(",")]
        assert len(vals) == 3
    except (ValueError, AssertionError):
        raise PreflightError("--box must be 'X,Y,Z' (A), e.g. 20,20,20")
    return vals


def needs_center(a) -> bool:
    """Does the centre of the site have to be resolved? With a ligand always (it
    is the centre of the docking box). Without a ligand (--no-ligand), only if
    it was asked for by hand with --center-on or --center-xyz: there is no
    docking, and a default centre (fpocket in apo, the cofactor in holo) would
    be a site nobody chose."""
    if not getattr(a, "no_ligand", False):
        return True
    return bool(getattr(a, "center_on", None)
                or getattr(a, "center_xyz", None))


def _center_mode(a, apo: bool) -> str:
    """Mode of --center-on. Giving --center-xyz without --center-on is asking to
    centre there (the console wins); it used to be ignored silently and in apo
    mode the box went off to fpocket (F118). If it clashes with another explicit
    --center-on, it warns."""
    xyz = getattr(a, "center_xyz", None)
    if a.center_on:
        if xyz and a.center_on != "xyz":
            LOG.warning("separate: --center-xyz %s is IGNORED because you asked "
                        "for --center-on %s.", xyz, a.center_on)
        return a.center_on
    if xyz:
        LOG.info("separate: --center-xyz without --center-on -> the box is "
                 "centred on that coordinate (--center-on xyz).")
        return "xyz"
    if getattr(a, "lig_in_str", None):
        return "ligand"     # F840: the site is where the ligand already is
    return "pocket" if apo else "cofactor"


def _resolve_center(ctx: Ctx, cof_by_chain, chains, apo: bool
                    ) -> tuple[list[dict], str]:
    """Returns (candidates, mode). Each candidate: {rank, center, box, source}.

    Modes: cofactor (default with a cofactor) | pocket (default in apo, fpocket)
    | ligand (co-crystallised reference pose) | xyz (box by hand).
    """
    a = ctx.args
    mode = _center_mode(a, apo)
    box = _parse_box_arg(a)

    if mode == "xyz":
        if not a.center_xyz:
            raise PreflightError("--center-on xyz requires --center-xyz X,Y,Z")
        try:
            xyz = [float(v) for v in str(a.center_xyz).split(",")]
            assert len(xyz) == 3
        except (ValueError, AssertionError) as e:
            raise PreflightError("--center-xyz must be a numeric 'X,Y,Z'") from e
        LOG.info("separate: box defined by hand (the user already knows the "
                 "site): centre=%s box=%s", xyz, box or "20,20,20 (default)")
        return [{"rank": 1, "center": xyz, "box": box,
                 "source": "explicit xyz (--center-xyz)"}], mode

    if mode == "cofactor":
        if apo or not chains:
            raise PreflightError(
                "--center-on cofactor but there is no separated cofactor.\n"
                "  Use --center-on pocket (fpocket looks for the cavity) or "
                "--center-on xyz --center-xyz X,Y,Z.")
        first = chains[0]
        if not a.center_atom:
            # without an explicit --center-atom the default (C4N) is the
            # NADPH's: with another cofactor it falls back to the reactive atom
            # of its species or to the centroid
            return [_default_cofactor_center(cof_by_chain, chains, box)], mode
        atom_name = a.center_atom
        if atom_name not in {x.name for x in cof_by_chain[first]}:
            # the covalent adduct carries the whole cofactor: if the atom is not
            # in the first copy, it is looked for in the others before giving up
            for other in chains[1:]:
                if atom_name in {x.name for x in cof_by_chain[other]}:
                    first = other
                    break
        for atom in cof_by_chain[first]:
            if atom.name == atom_name:
                return [{"rank": 1, "center": [atom.x, atom.y, atom.z],
                         "box": box,
                         "source": f"centre atom {atom_name} of the cofactor "
                                   f"(chain {first})"}], mode
        names = sorted({x.name for x in cof_by_chain[first]})
        raise StageError(
            f"[separate] the centre atom '{atom_name}' was not found in the "
            f"cofactor (chain {first}). Atoms present: {names}.\n"
            f"  Adjust --center-atom or use --center-on pocket/xyz.")

    if mode == "ligand":
        lig_res = (getattr(a, "ligand_ref_resname", None)
                   or getattr(a, "lig_in_str", None))
        if not lig_res:
            raise PreflightError(
                "--center-on ligand requires --ligand-ref-resname RES "
                "(resname of the co-crystallised ligand / reference pose "
                "present in the input structure).")
        lig_atoms = [x for x in pdbio.iter_atoms(ctx.paths.full_pdb)
                     if x.resname.upper() == str(lig_res).upper()]
        if not lig_atoms:
            raise PreflightError(
                f"--center-on ligand: there is no ligand position "
                f"'{lig_res}' in the input structure. Precondition not met: use "
                f"--center-on cofactor/pocket or xyz.")
        # F145: with several copies, the centroid of ALL of them is no site
        label, lig_atoms = choose_ligand_copy(
            lig_atoms, lig_res, getattr(a, "ligand_ref_copy", None))
        if a.center_atom and any(x.name == a.center_atom for x in lig_atoms):
            at = next(x for x in lig_atoms if x.name == a.center_atom)
            return [{"rank": 1, "center": [at.x, at.y, at.z], "box": box,
                     "source": f"atom {a.center_atom} of the reference ligand "
                               f"'{lig_res}' ({label})"}], mode
        cx = sum(x.x for x in lig_atoms) / len(lig_atoms)
        cy = sum(x.y for x in lig_atoms) / len(lig_atoms)
        cz = sum(x.z for x in lig_atoms) / len(lig_atoms)
        return [{"rank": 1, "center": [cx, cy, cz], "box": box,
                 "source": f"centroid of the reference ligand '{lig_res}' "
                           f"({label})"}], mode

    if mode == "residues":
        return [_residues_center(ctx, box)], mode

    if mode == "pocket":
        return _pocket_candidates(ctx, box), mode

    raise PreflightError(f"--center-on invalid value: '{mode}' "
                         "(use cofactor|pocket|residues|ligand|xyz)")


def _default_cofactor_center(cof_by_chain, chains, box) -> dict:
    """Centre of the box when --center-atom was NOT passed.

    The default used to be plain C4N, and with any cofactor that was not NADPH
    (heme, Fe-S, flavin...) 'separate' aborted asking for --center-atom
    (campaign 2026-10-06: 1A70 FES and 4HHB HEM). Order: C4N (the NADPH one,
    which is the historical case and does not change), the reactive atom of the
    species according to cofactor_aliases (N5 of a flavin, FE of a heme) and, if
    there is none, the centroid of the heavy atoms of the first copy of the
    cofactor.
    """
    from . import cofactor_aliases

    candidates = ["C4N"]
    for ch in chains:
        if cof_by_chain[ch]:
            species = cofactor_aliases.lookup(cof_by_chain[ch][0].resname)
            if species is not None and species.reactive:
                candidates.append(species.reactive)
            break
    for name in candidates:
        for ch in chains:
            for atom in cof_by_chain[ch]:
                if atom.name == name:
                    if name != "C4N":
                        LOG.info("separate: without --center-atom; the "
                                 "cofactor has no C4N and it is centred on %s, "
                                 "the usual reactive atom of its species", name)
                    return {"rank": 1, "center": [atom.x, atom.y, atom.z],
                            "box": box,
                            "source": f"centre atom {name} of the cofactor "
                                      f"(chain {ch})"}
    ch = next((c for c in chains if cof_by_chain[c]), chains[0])
    heavy = [x for x in cof_by_chain[ch]
             if (x.element or x.name[:1]).strip().upper() != "H"]
    heavy = heavy or cof_by_chain[ch]
    n = len(heavy)
    centre = [sum(x.x for x in heavy) / n, sum(x.y for x in heavy) / n,
              sum(x.z for x in heavy) / n]
    LOG.warning("separate: without --center-atom and the cofactor (%s, chain "
                "%s) has neither a C4N nor a known reactive atom: the box is "
                "centred on its CENTROID. If the site is to one side of the "
                "cofactor, use --center-atom ATOM or --center-on residues/xyz.",
                heavy[0].resname, ch)
    return {"rank": 1, "center": centre, "box": box,
            "source": f"centroid of the cofactor (chain {ch})"}


def choose_ligand_copy(lig_atoms: list, lig_res: str,
                         requested: str | None,
                         context: str = "--center-on ligand"
                         ) -> tuple[str, list]:
    """F145: `--center-on ligand` with SEVERAL copies of the ligand used the
    centroid of all of them, which is the site of none (in a dimer it falls in
    the middle of the protein). With a single copy it stays the same; with
    several it has to be chosen with `--ligand-ref-copy CHAIN[:RESID]`.

    Returns (label, atoms of that copy)."""
    copies: dict[tuple, list] = {}
    for x in lig_atoms:
        copies.setdefault(reskey.of(x),
                          []).append(x)
    label = {k: f"{k[0]}:{k[1]}{k[2]}" for k in copies}
    if requested:
        p = str(requested).strip()
        cand = [k for k in copies if label[k] == p
                or (":" not in p and k[0] == p)]
        if len(cand) != 1:
            raise PreflightError(
                f"--ligand-ref-copy '{requested}' does not identify a single copy "
                f"of '{lig_res}'. Copies present: "
                f"{', '.join(sorted(label.values()))}.")
        return label[cand[0]], copies[cand[0]]
    if len(copies) > 1 and context != "--center-on ligand":
        raise PreflightError(
            f"{context}: there are {len(copies)} copies of '{lig_res}' in the "
            f"structure ({', '.join(sorted(label.values()))}). Only ONE is the "
            "pose that goes into the system (each one is in its own site).\n"
            "  Choose it with --ligand-ref-copy CHAIN[:RESID] (e.g. "
            f"--ligand-ref-copy {sorted(label.values())[0]}).")
    if len(copies) > 1:
        raise PreflightError(
            f"{context}: there are {len(copies)} copies of '{lig_res}' "
            f"in the structure ({', '.join(sorted(label.values()))}) and each "
            "one is in a different site. The centroid of all of them is none "
            "of the sites.\n"
            "  Choose one with --ligand-ref-copy CHAIN[:RESID] (e.g. "
            f"--ligand-ref-copy {sorted(label.values())[0]}), or give the box "
            "by hand with --center-on xyz --center-xyz X,Y,Z.")
    k = next(iter(copies))
    return label[k], copies[k]


def parse_fes_cys(specs) -> list | None:
    """--fes-cys (F300), one per cluster: 'A:39,A:44,A:47,A:77' -> [('A', 39),
    ...], the Cys of the structure in the order of the Cys of the derivation
    of the package. The chain is mandatory (the order is the whole point)."""
    if not specs:
        return None
    if isinstance(specs, str):
        specs = [specs]
    out = []
    for spec in specs:
        one = []
        for chunk in str(spec).split(","):
            ch, sep, num = chunk.strip().partition(":")
            try:
                if not sep or not ch.strip():
                    raise ValueError
                one.append((ch.strip(), int(num)))
            except ValueError as e:
                raise PreflightError(
                    f"--fes-cys '{spec}': I do not understand '{chunk}'. "
                    "Format: CHAIN:NUM,CHAIN:NUM,... (the Cys bound to one "
                    "cluster, in the order of the Cys of the derivation; see "
                    "the log of separate).") from e
        out.append(one)
    return out


def parse_residue_spec(spec: str) -> list[tuple[str | None, int]]:
    """'A:187,A:120-122,45' -> [('A',187), ('A',120), ('A',121), ('A',122),
    (None,45)].

    The chain is optional: without it the residue is looked for in any of them.
    """
    out: list[tuple[str | None, int]] = []
    for chunk in str(spec).replace(";", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        chain = None
        if ":" in chunk:
            chain, _, chunk = chunk.partition(":")
            chain = chain.strip() or None
            chunk = chunk.strip()
        try:
            if "-" in chunk.lstrip("-"):
                lo_s, _, hi_s = chunk.partition("-")
                lo, hi = int(lo_s), int(hi_s)
                if hi < lo:
                    raise ValueError(f"inverted range '{chunk}'")
                out.extend((chain, r) for r in range(lo, hi + 1))
            else:
                out.append((chain, int(chunk)))
        except ValueError as e:
            raise PreflightError(
                f"--center-residues: I do not understand '{chunk}'. Format: "
                f"'A:187,A:120-122,45' ([CHAIN:]RESID or a range).") from e
    if not out:
        raise PreflightError("--center-residues is empty.")
    # without duplicates, in order
    seen, unique = set(), []
    for r in out:
        if r not in seen:
            seen.add(r)
            unique.append(r)
    return unique


def _residues_center(ctx: Ctx, box: list[float] | None) -> dict:
    """Centre of the box = centroid of the heavy atoms of some residues.

    It is the way out for the case -documented in ANALISIS.md- in which the
    ranking of fpocket does not find the catalytic site: if the residues are
    already known (by homology, or by alignment with a holo structure),
    centring on them is more reliable than the Score of fpocket and more
    convenient than getting the XYZ by hand.
    """
    a = ctx.args
    spec = getattr(a, "center_residues", None)
    if not spec:
        raise PreflightError(
            "--center-on residues requires --center-residues '[CHAIN:]RESID,...'"
            "\n  E.g.: --center-on residues --center-residues A:187,A:241")
    asked = parse_residue_spec(spec)

    want_chain = {(c, r) for c, r in asked if c}
    want_any = {r for c, r in asked if not c}
    atoms, found = [], set()
    for x in pdbio.iter_atoms(ctx.paths.full_pdb):
        if x.element == "H" or x.name.startswith("H"):
            continue                      # centroid over heavy atoms
        if (x.chain, x.resseq) in want_chain:
            atoms.append(x)
            found.add((x.chain, x.resseq))
        elif x.resseq in want_any:
            atoms.append(x)
            found.add((None, x.resseq))

    missing = [f"{c}:{r}" if c else str(r)
               for c, r in asked if (c, r) not in found]
    if missing:
        # a misspelt catalytic residue moves the box silently: it stops.
        raise PreflightError(
            f"--center-residues: these residues are not in the structure: "
            f"{', '.join(missing)}.\n"
            f"  Check the numbering and the chain (--chains changes what is "
            f"kept). {len(found)} of {len(asked)} were found.")

    cx = sum(x.x for x in atoms) / len(atoms)
    cy = sum(x.y for x in atoms) / len(atoms)
    cz = sum(x.z for x in atoms) / len(atoms)

    if box is None:
        # the same rule as fpocket: extent of the set + pad, clamped
        from .pockets import DEFAULT_PAD, _suggest_box
        pad = float(getattr(a, "pocket_pad", None) or DEFAULT_PAD)
        extent = [max(getattr(x, ax) for x in atoms)
                  - min(getattr(x, ax) for x in atoms) for ax in ("x", "y", "z")]
        box = [round(v, 2) for v in _suggest_box(extent, pad)]

    label = ", ".join(f"{c}:{r}" if c else str(r) for c, r in asked)
    LOG.info("separate: centre on the residues %s (%d heavy atoms) -> "
             "centre=[%.2f, %.2f, %.2f] box=%s",
             label, len(atoms), cx, cy, cz, box)
    return {"rank": 1, "center": [round(cx, 3), round(cy, 3), round(cz, 3)],
            "box": box, "source": f"centroid of the residues {label}",
            "residues": label, "n_atoms": len(atoms)}


def _pocket_candidates(ctx: Ctx, box: list[float] | None) -> list[dict]:
    """fpocket over the protein: the most likely cavity, or the N best ones."""
    from . import pockets as pk

    a = ctx.args
    p = ctx.paths
    n_req = int(getattr(a, "pockets", None) or 1)
    if n_req < 1:
        raise PreflightError("--pockets must be >= 1")

    found = pk.find_pockets(
        p.protein_raw, ctx.work,
        pad=float(getattr(a, "pocket_pad", None) or pk.DEFAULT_PAD),
        box_override=box,
        min_score=getattr(a, "pocket_min_score", None))

    default_ranks = [q.rank for q in found[:n_req]]
    pk.log_table(found[:max(n_req, 5)], chosen=default_ranks)

    if getattr(a, "review_pocket", False):
        picks = pk.review_interactive(found[:max(n_req, 10)], default_ranks)
    else:
        picks = default_ranks
        if len(found) > 1 and n_req == 1:
            LOG.info("separate: cavity #1 (highest score) is used. To try the "
                     "#2 as well:  --pockets 2   |  to choose by hand:  "
                     "--review-pocket   |  to fix it yourself:  "
                     "--center-on xyz --center-xyz X,Y,Z")

    chosen = [q for q in found if q.rank in picks]
    if not chosen:
        raise StageError("[separate] no cavity was left selected.")
    return [q.as_candidate() for q in chosen]
