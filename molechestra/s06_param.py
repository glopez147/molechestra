"""Stage 6 - Parameterise the ligand (and the cofactor) with GAFF2 (spec §5.6).

  antechamber -i lig_ref.pdb -fi pdb -o LIG.mol2 -fo mol2 -c abcg2 -nc <Q> -at gaff2 -rn LIG -s 2
  [RESP]  Psi4 HF/6-31G(d) -> ESP -> respgen/resp -> charges in LIG.mol2
  parmchk2 -i LIG.mol2 -f mol2 -o LIG.frcmod -s gaff2
  tleap: source leaprc.gaff2; LIG=loadmol2; loadamberparams frcmod; saveoff LIG LIG.lib

CHARGES (since 2026-09-28): the default is RESP HF/6-31G(d), the level the
ff14SB charges were derived at (see resp.py). antechamber runs ALL THE SAME
with ABCG2: it gives the GAFF2 types and leaves a fallback; the RESP overwrites
the charges at the end. If Psi4 is not there or the calculation fails, the
ABCG2 ones stay and a warning is issued. `--am1bcc` keeps AM1-BCC/ABCG2 without
trying the RESP. The .mol2 fixes the atom names the .lib will use and that the
placed pose (stage 7) has to reproduce 1:1.

PARAMETER LIBRARY (paramcache.py): parameterising is the expensive part of this
stage (sqm). Every parameterised ligand/cofactor is kept in the cofactor folder
under a key that identifies the MOLECULE (InChIKey + charge + force field +
resname); if the same ligand is used in another system, the saved .mol2,
.frcmod and .lib are REUSED instead of parameterising again. It is turned off
with --no-param-cache and the recalculation is forced with --refresh-params.

Hard consistency (spec §10/§11): the formal charge of the SMILES == -nc of
antechamber.
Generalisation: -nc = formal charge; -rn = --resname; --gaff/--gaff2.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from . import cofactor_aliases, inputs, mol2io
from .context import Ctx, has_cofactor, no_ligand
from .defaults import value
from .errors import PreflightError, StageError, ValidationError
from .paramcache import ParamLibrary
from .preflight import check_files, has_content
from .shell import copy_file, run, run_script, which

#: F219: canonical name of the copy of the --ref-pdb inside the work dir. The
#: original name is deliberately not used: it could overwrite an output of this
#: very stage. The original is left in state.json (extra.ref_pdb_original).
REF_PARAM_STEM = inputs.REF_PARAM_STEM

LOG = logging.getLogger("molechestra")

#: Force field for small molecules. GAFF2 has been the recommended one for
#: years (better transferability of parameters, better conformational profiles
#: and better binding free energies than GAFF); GAFF is left for reproducing
#: old runs.
LIGAND_FFS = ("gaff2", "gaff")
DEFAULT_LIGAND_FF = value("ff_ligand")           # molechestra/defaults.py

#: Charge model of antechamber. ABCG2 is the set of BCC reparameterised for
#: GAFF2: it lowers the mean error of hydration free energies from 1.03 to
#: 0.37 kcal/mol against AM1-BCC, at the same computational cost. It needs
#: AmberTools >= 25. 'bcc' is the classic AM1-BCC.
CHARGE_MODELS = ("abcg2", "bcc")
DEFAULT_CHARGE_MODEL = value("charge_model")     # molechestra/defaults.py


def resolve_ligand_ff(a) -> tuple[str, str]:
    """(force field, charge model) for the ligand and the cofactor.

    One single source of truth: it is used by the 'param' stage (ligand and
    cofactor) and by 'tleap' (which has to source the same leaprc.gaffX). If
    the two did not match, tleap would load a different force field from the
    one antechamber used and parameters would be missing.

    --ff-ligand wins. The old --gaff2/--gaff still work.
    """
    ff = getattr(a, "ff_ligand", None)
    if ff:
        ff = ff.lower()
        if getattr(a, "gaff2", False) or getattr(a, "gaff", False):
            LOG.warning("param: --ff-ligand %s and --gaff/--gaff2 at the same "
                        "time; --ff-ligand wins.", ff)
    elif getattr(a, "gaff", False):
        ff = "gaff"
    elif getattr(a, "gaff2", False):
        ff = "gaff2"
    else:
        ff = DEFAULT_LIGAND_FF
    if ff not in LIGAND_FFS:
        raise PreflightError(
            f"[param] --ff-ligand '{ff}' does not exist. Options: "
            f"{', '.join(LIGAND_FFS)}.")

    cm = (getattr(a, "charge_model", None) or DEFAULT_CHARGE_MODEL).lower()
    if cm not in CHARGE_MODELS:
        raise PreflightError(
            f"[param] --charge-model '{cm}' does not exist. Options: "
            f"{', '.join(CHARGE_MODELS)}.")
    if cm == "abcg2" and ff != "gaff2":
        LOG.warning("param: ABCG2 was reparameterised specifically FOR GAFF2; "
                    "using it with %s mixes two things that were not fitted "
                    "together. Use --ff-ligand gaff2, or --charge-model bcc.",
                    ff)
    return ff, cm


def ff_token(ff: str, charge_model: str) -> str:
    """Force field token for the key of the library.

    Two parameterisations with the same force field and a different charge
    model are NOT the same entry. AM1-BCC carries no suffix on purpose: it is
    what was always used, and that way the entries already stored still work.
    """
    return ff if charge_model == "bcc" else f"{ff}-{charge_model}"


# --------------------------------------------------------------------------- #
# Level of the charges: RESP by default, AM1-BCC as a fallback                 #
# --------------------------------------------------------------------------- #
#: suffix for the ESP geometry in the key. The geometry changes the charges, so
#: two RESP on different geometries are not the same entry. 'none' (the input
#: one: the crystal for the cofactor, RDKit/MMFF for the ligand) carries no
#: suffix because it is the default.
_GEOM_TOKEN = {"none": "", "h-only": "-ghonly", "full": "-gfull"}


def charge_levels(a, charge_model: str) -> list[str]:
    """Levels to use for the ligand and the cofactor, from the most accurate to
    the fallback.

    ['resp', <bcc>] by default; [<bcc>] with --am1bcc. The last one is always
    the semiempirical fallback, which is computed anyway because it gives the
    GAFF2 types."""
    if getattr(a, "am1bcc", False):
        return [charge_model]
    return ["resp", charge_model]


def level_token(a, gaff: str, level: str) -> str:
    """Token for the library key of a given level."""
    tok = ff_token(gaff, level)
    if level == "resp":
        tok += _GEOM_TOKEN.get(getattr(a, "resp_geometry", None) or "none", "")
    return tok


_RESP_WARNED = False


def resp_possible(a) -> bool:
    """Can RESP be computed on this machine? It warns ONCE if not."""
    global _RESP_WARNED
    from . import resp as _resp
    ok, why = _resp.available(a)
    if not ok and not _RESP_WARNED:
        _RESP_WARNED = True
        LOG.warning("param: the default charges are RESP HF/6-31G(d), but they "
                    "cannot be computed here: %s\n  Carrying on with AM1-BCC/"
                    "ABCG2 (the fallback). Not to see this warning: --am1bcc.",
                    why)
    return ok


def find_by_levels(lookup_level, levels: list[str], a):
    """The stored (entry, level) that should be used, or (None, None).

    `lookup_level(level)` returns the entry of that level or None. The high level is
    tried first; the stored fallback is only accepted if the high one CANNOT be
    computed here (no Psi4): if it can, it is computed, because it is the
    default that was asked for."""
    e = lookup_level(levels[0])
    if e:
        return e, levels[0]
    if len(levels) > 1 and not resp_possible(a):
        e = lookup_level(levels[-1])
        if e:
            return e, levels[-1]
    return None, None


def level_to_compute(levels: list[str], a) -> str:
    """The level that is computed if there was nothing stored."""
    return "resp" if levels[0] == "resp" and resp_possible(a) else levels[-1]


def sqm_not_converged(e: Exception, work) -> bool:
    """Is the antechamber failure that sqm (AM1) did not converge?

    Two signals, either one is enough: the 'Cannot properly run .../sqm' of
    antechamber itself, and the 'No convergence in SCF' of the sqm.out left in
    the work dir (the NAP of 2J8T/4LBS, the GPU station, 2026-11-11)."""
    txt = str(e)
    if "sqm" in txt and ("Cannot properly run" in txt or "Fatal Error" in txt):
        return True
    try:
        out = (Path(work) / "sqm.out").read_text(encoding="utf-8",
                                                 errors="replace")
    except OSError:
        return False
    return "No convergence in SCF" in out or "QMMM: ERROR" in out


def _antechamber_hint(e: Exception, charge_model: str, work) -> Exception:
    """F146: the hint that goes with an antechamber that failed.

    Before, `--charge-model bcc` was suggested for ANY failure with abcg2. But
    AM1-BCC and ABCG2 compute the same AM1 wave function with the same sqm:
    faced with an sqm that does not converge, changing the model repeats the
    error."""
    if sqm_not_converged(e, work):
        return StageError(
            f"{e}\n\n"
            "  WHAT HAPPENED: sqm (the AM1 of antechamber) did NOT converge "
            "(look at sqm.out in the work dir). The AM1 charges are the input "
            "of abcg2 and of bcc alike, so changing the charge model (BCC "
            "instead of ABCG2) is NOT a way out: it runs the same AM1 and "
            "fails the same.\n"
            "  WHAT TO DO, in order:\n"
            "    * published parameters, if there are any for this species: "
            "--cofactor NAME (`molechestra cofactors` lists the packages), or "
            "--cofactor-prep/--cofactor-lib + --cofactor-frcmod;\n"
            "    * check the CHARGE and the protonation (a -nc that does not "
            "describe the molecule is the usual reason for the SCF not coming "
            "down);\n"
            "    * check the input geometry: the one of the crystal may carry "
            "impossible contacts or badly placed H.")
    if charge_model == "abcg2":
        return StageError(
            f"{e}\n"
            "  If the error is that antechamber does not recognise "
            "'-c abcg2': that charge model needs AmberTools >= 25.\n"
            "  With an earlier version, run with --charge-model bcc "
            "(AM1-BCC)."
        )
    return e


def param(ctx: Ctx) -> None:
    a = ctx.args
    p = ctx.paths
    if no_ligand(ctx):
        _param_no_ligand(ctx)
        return
    from . import multilig
    multilig.check_main_resname(a)          # F366: -rn of antechamber
    resname = a.resname or "LIG"

    # reference geometry: --ref-pdb or lig_ref.pdb of ligprep
    ref = Path(a.ref_pdb) if getattr(a, "ref_pdb", None) else p.lig_ref_pdb
    check_files([(ref, ("3D ligand with H and unique names (lig_ref.pdb of "
                        "'ligprep', or --ref-pdb)"))])
    # F219: with --ref-pdb the geometry the CHARGES are computed with came from
    # a path outside and nothing was left of it (not even the path: it was not
    # in STAGE_ARGS). It is copied to the work dir and the charges are computed
    # against the copy, which is the one that can be audited afterwards.
    # Without --ref-pdb, `ref` is already lig_ref.pdb of the work dir and there
    # is nothing to persist.
    ref_original = None
    if getattr(a, "ref_pdb", None):
        ref_original = ref.name
        ref = inputs.persist(
            p.work, ref, REF_PARAM_STEM, stage="param",
            what="the 3D reference geometry of the ligand (--ref-pdb), the one "
                "the charges are computed with")

    # charge: --charge, else the one ligprep recorded in state.meta
    charge = _resolve_charge(ctx)

    gaff, charge_model = resolve_ligand_ff(a)
    levels = charge_levels(a, charge_model)
    LOG.info("param: resname=%s charge(-nc)=%+d forcefield=%s charges=%s ref=%s",
             resname, charge, gaff, levels[0], ref.name)

    # ---- library: have we parameterised this molecule before? ---- #
    lib, keys = _library_keys(ctx, resname, charge,
                              {n: level_token(a, gaff, n) for n in levels},
                              ref)
    if lib and keys and not getattr(a, "refresh_params", False):
        entry, level = find_by_levels(
            lambda n: lib.find_ligand(keys[n]), levels, a)
        if entry:
            _check_same_species(entry, keys[level])
            lib.restore_ligand(entry, mol2=p.lig_mol2, frcmod=p.lig_frcmod,
                               lib=p.lig_lib)
            LOG.info("param: REUSED from the library (%s), charges '%s'",
                     entry.dir, level)
            LOG.info("param: parameterised on %s | %d atoms | "
                     "antechamber/sqm is not run again. To force the "
                     "recalculation: --refresh-params",
                     entry.meta.get("stored_at", "?"),
                     entry.meta.get("n_atoms", 0))
            ctx.state.record("param",
                             inputs=[ref],
                             outputs=[p.lig_mol2, p.lig_frcmod, p.lig_lib],
                             extra={"charge": charge, "resname": resname,
                                    "ff": gaff, "charge_model": level,
                                    "resp_qm": entry.meta.get("resp_qm"),
                                    "reused_from": str(entry.dir),
                                    # F219: the geometry handed to the stage.
                                    # CAREFUL: the charges did NOT come out of
                                    # it but from the entry reused from the
                                    # library (with a SMILES the key is only
                                    # the InChIKey): hence the False below.
                                    "ref_pdb_copy": ref.name,
                                    "ref_pdb_original": ref_original,
                                    "charges_from_ref_pdb": False,
                                    "param_key": keys[level]})
            ctx.state.set_meta(ligand_resname=resname, ligand_charge=charge,
                               param_key=keys[level], param_reused=True,
                               ligand_charge_model=level)
            # F241: the extra ligands also have to be parameterised on THIS
            # path. Reusing the main ligand from the library used to return
            # here and leave the set without its other .lib/.frcmod, and the
            # stage said OK: 'placepose' was the one that found out.
            param_extra_ligands(ctx, gaff, charge_model, levels)
            param_cofactor(ctx)
            _param_modres(ctx)
            _param_metal_mcpb(ctx)
            return

    # ---- the real parameterisation ---- #
    # ref can be outside the work dir: _run_antechamber passes the absolute
    # path in quotes (paths with spaces, e.g. 'Saccharomyces IRED').
    actual_level, meta_resp = _run_antechamber(
        ctx, ref=ref, out_mol2=p.lig_mol2, out_frcmod=p.lig_frcmod,
        out_lib=p.lig_lib, resname=resname, charge=charge, gaff=gaff,
        charge_model=charge_model, tag=f"ligand {resname}", fmt="pdb",
        resp=level_to_compute(levels, a) == "resp")
    key = keys.get(actual_level) if keys else None
    summary = _resp_summary(meta_resp)

    # ---- store it in the library so as never to repeat this ---- #
    stored = None
    if lib and key:
        meta = dict(_key_meta(ctx, resname, charge,
                              level_token(a, gaff, actual_level), ref))
        meta["charge_model"] = actual_level
        if summary:
            meta["resp_qm"] = summary
        meta.update({"system": getattr(a, "system_name", None) or "SYS",
                     "work": str(ctx.work)})
        try:
            stored = lib.store_ligand(key, meta, mol2=p.lig_mol2,
                                      frcmod=p.lig_frcmod, lib=p.lig_lib)
        except StageError as e:
            LOG.warning("param: could not store in the library (%s). The "
                        "parameters of this run are still valid.", e)

    ctx.state.record("param",
                     inputs=[ref],
                     outputs=[p.lig_mol2, p.lig_frcmod, p.lig_lib],
                     extra={"charge": charge, "resname": resname, "ff": gaff,
                            "charge_model": actual_level, "resp_qm": summary,
                            "param_key": key,
                            # F219: the geometry these charges came out of,
                            # already inside the work dir
                            "ref_pdb_copy": ref.name,
                            "ref_pdb_original": ref_original,
                            "charges_from_ref_pdb": True,
                            "stored_in": str(stored.dir) if stored else None})
    ctx.state.set_meta(ligand_resname=resname, ligand_charge=charge,
                       param_key=key, param_reused=False,
                       ligand_charge_model=actual_level)

    # ---- --extra-ligand: every ligand of the set needs its OWN parameters -- #
    param_extra_ligands(ctx, gaff, charge_model, levels)

    # ---- the cofactor also needs .mol2/.frcmod/.lib before tleap ---- #
    param_cofactor(ctx)
    # ---- and the modified amino acids with no published parameters ---- #
    _param_modres(ctx)
    # ---- and the metal sites with no published package (MCPB.py + Psi4) ---- #
    _param_metal_mcpb(ctx)


def param_extra_ligands(ctx: Ctx, gaff: str, charge_model: str,
                        levels: list[str]) -> list[dict]:
    """--extra-ligand: .mol2/.frcmod/.lib for each of the OTHER ligands.

    Each one is a different molecule and a different residue of the complex:
    it gets its own parameters, with the same recipe and the same charge level
    as the main ligand (there is no reason for two ligands of the same system
    to be described at different levels). The charge is the formal one of its
    SMILES, which is what `--extra-ligand` declares; it is not guessed.

    F326: the parameter library IS used here, the same as for the main ligand.
    Its key is `RESNAME-InChIKey-charge-ff` (`paramcache.ligand_key`), so two
    molecules of the same set cannot share it -their resnames already have to
    differ- and an ethanol parameterised in one system is reused in the next
    instead of repeating antechamber (or the RESP QM, which costs hours).
    """
    from . import multilig
    p = ctx.paths
    a = ctx.args
    extras = multilig.wanted(a)
    if not extras:
        return []
    out: list[dict] = []
    for smiles, resname in extras:
        ref = p.extra_lig_ref_pdb(resname)
        if not ref.is_file():
            raise PreflightError(
                f"[param] {ref.name} is missing: it is 'ligprep' that builds "
                f"the geometry of the extra ligand {resname}.\n"
                "  Run 'molechestra ligprep' with the same --extra-ligand and "
                "then 'param' again.")
        charge = _smiles_charge(smiles)
        if charge is None:
            raise PreflightError(
                f"[param] the formal charge of the extra ligand {resname} "
                f"could not be read from its SMILES ({smiles}).\n"
                "  Without it antechamber would be run with the wrong -nc "
                "and the charges would be wrong: molechestra does not guess it.")
        LOG.info("param: extra ligand %s charge(-nc)=%+d forcefield=%s "
                 "charges=%s ref=%s", resname, charge, gaff, levels[0],
                 ref.name)
        mol2 = p.extra_lig_mol2(resname)
        frcmod = p.extra_lig_frcmod(resname)
        lib_file = p.extra_lig_lib(resname)

        # ---- the library, the same as for the main ligand (F326) ---- #
        lib, keys = _library_keys(ctx, resname, charge,
                                  {n: level_token(a, gaff, n) for n in levels},
                                  ref, smiles=smiles)
        entry = level = None
        if lib and keys and not getattr(a, "refresh_params", False):
            entry, level = find_by_levels(
                lambda n: lib.find_ligand(keys[n]), levels, a)
        if entry:
            _check_same_species(entry, keys[level])
            lib.restore_ligand(entry, mol2=mol2, frcmod=frcmod, lib=lib_file)
            LOG.info("param: extra ligand %s REUSED from the library (%s), "
                     "charges '%s'", resname, entry.dir, level)
            out.append({"resname": resname, "smiles": smiles,
                        "charge": charge, "ff": gaff, "charge_model": level,
                        "resp_qm": entry.meta.get("resp_qm"),
                        "param_key": keys[level],
                        "reused_from": str(entry.dir)})
            continue

        level, meta_resp = _run_antechamber(
            ctx, ref=ref, out_mol2=mol2, out_frcmod=frcmod,
            out_lib=lib_file, resname=resname, charge=charge,
            gaff=gaff, charge_model=charge_model,
            tag=f"extra ligand {resname}", fmt="pdb",
            resp=level_to_compute(levels, a) == "resp")
        summary = _resp_summary(meta_resp)
        key = keys.get(level) if keys else None
        stored = None
        if lib and key:
            meta = dict(_key_meta(ctx, resname, charge,
                                  level_token(a, gaff, level), ref,
                                  smiles=smiles))
            meta["charge_model"] = level
            if summary:
                meta["resp_qm"] = summary
            meta.update({"system": getattr(a, "system_name", None) or "SYS",
                         "work": str(ctx.work), "extra_ligand": True})
            try:
                stored = lib.store_ligand(key, meta, mol2=mol2,
                                          frcmod=frcmod, lib=lib_file)
            except StageError as e:
                LOG.warning("param: the extra ligand %s could not be stored "
                            "in the library (%s). The parameters of this run "
                            "are still valid.", resname, e)
        out.append({"resname": resname, "smiles": smiles, "charge": charge,
                    "ff": gaff, "charge_model": level,
                    "resp_qm": summary, "param_key": key,
                    "reused_from": None,
                    "stored_in": str(stored.dir) if stored else None})
    ctx.state.set_meta(extra_ligand_params=out)
    LOG.info("param: %d extra ligand(s) parameterised: %s", len(out),
             ", ".join(f"{d['resname']} ({d['charge_model']})" for d in out))
    return out


def _param_no_ligand(ctx: Ctx) -> None:
    """F165: the protein on its own. 'param' is not only the ligand: the
    cofactor, the modified residues and the MCPB sites are parameterised here
    too, and that is still needed with no ligand."""
    LOG.info("param: system with no ligand (--no-ligand): there is no ligand "
             "to parameterise; the cofactor, the modified residues and the "
             "metals follow, if there are any.")
    # F168: the recorded outputs are the ones this stage really wrote (not the
    # LIG.*): with that --skip-existing can skip it and it does not repeat the
    # QM of the cofactor or of a modified residue (with --no-param-cache).
    written = list(param_cofactor(ctx) or [])
    for done in _param_modres(ctx) or []:
        unit = done.get("unidad")
        if unit:
            written += [ctx.work / f"{unit}{s}"
                        for s in (".mol2", ".frcmod", ".lib")]
    _param_metal_mcpb(ctx)
    from .metal_mcpb import json_path
    written.append(json_path(ctx))
    outputs = [f for f in written if Path(f).is_file()]
    ctx.state.record("param", inputs=[], outputs=outputs,
                     extra={"no_ligand": True, "ligand": None,
                            "salidas": [Path(f).name for f in outputs]})


def _param_metal_mcpb(ctx: Ctx) -> None:
    """--metal-sites mcpb: the metals with no published package
    (metal_mcpb.py)."""
    from . import mcpb
    from .metal_mcpb import prepare
    data = prepare(ctx)
    if data:
        # F405: the keys of the state are English. What is READ here keeps its
        # own name: `data`/`resumen` come from metal_mcpb and from the QM
        # summary, which are not renamed (see molechestra/state_keys.py).
        resumen = data.get("resumen") or {}
        ctx.state.set_meta(mcpb_site={
            "species": data.get("especie"),
            "transferred_from": resumen.get("transferido_de"),
            "constants": mcpb.constants_step(ctx.args),
            "water_angle": mcpb.water_angle(ctx.args),
            "optimised": resumen.get("optimizado"),
            "ezaff_out_of_range": resumen.get("ezaff_fuera"),
            # F402/F403: the Mulliken of our own calculation, so that
            # `methods` can DECLARE the alternative to the unrestrained RESP
            "metal_mulliken": resumen.get("mulliken_metales"),
            # multiheme: the hemes c that received the parameters of the
            # computed one (metal_mcpb.clone_heme_c)
            "transferred_haems": data.get("hemos_transferidos"),
            "units": [u["unidad"] for u in data.get("unidades", [])]})


def _param_modres(ctx: Ctx) -> list[dict]:
    """Modified residues with the 'parametrizar' policy (see modres_param)."""
    from .modres_param import param_modres
    done = param_modres(ctx)
    if done:
        ctx.state.set_meta(modres_params=done)
    return done


# --------------------------------------------------------------------------- #
def _key_meta(ctx: Ctx, resname: str, charge: int, gaff: str, ref: Path,
              smiles: str | None = None) -> dict:
    smiles = (smiles or getattr(ctx.args, "smiles", None)
              or ctx.state.data.get("meta", {}).get("ligand_smiles"))
    _key, meta = ParamLibrary.ligand_key(resname=resname, charge=charge,
                                         ff=gaff, smiles=smiles, ref_pdb=ref)
    return meta


def _check_same_species(entry, key: str) -> None:
    """F238: the entry has to be CONSISTENT WITH ITSELF before reusing it.

    The key of the library is the InChIKey of the SMILES, so two different
    species should never share it. What failed in F238 is another thing: an
    entry stored with a badly derived key, from a SMILES that gains implicit H
    when re-read (an incomplete valence in the source structure). Then the
    SMILES the entry is indexed by describes one molecule and the parameters it
    keeps are of another, and whoever passes that SMILES takes away someone
    else's charges and atom names, silently.

    What is checked is exactly that invariant -meta['smiles'] has to describe
    the meta['n_atoms'] that are stored- and not the ligand of the run: on the
    reuse route the input geometry does not determine the charges (see
    'charges_from_ref_pdb'), so comparing it against the entry would give false
    positives (e.g. a --ref-pdb with no H). Without RDKit nothing is checked.
    """
    n_pub = entry.meta.get("n_atoms")
    smiles = entry.meta.get("smiles")
    if not n_pub or not smiles:
        return
    try:
        from rdkit import Chem
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
        m = Chem.MolFromSmiles(smiles)
        n_smiles = Chem.AddHs(m).GetNumAtoms() if m is not None else None
    except Exception as e:  # noqa: BLE001 - RDKit is optional here
        LOG.debug("param: no species check against the library (%s)", e)
        return
    if n_smiles is None or n_smiles == n_pub:
        return
    raise PreflightError(
        f"[params] the entry '{key}' of the library is not consistent: it is "
        f"indexed by a SMILES of {n_smiles} atoms and stores parameters of "
        f"{n_pub}, so its charges are of another molecule (F238). Use "
        f"--refresh-params to parameterise again, or take that entry out "
        f"({entry.dir}).")


def _library_keys(ctx: Ctx, resname: str, charge: int, tokens: dict,
                  ref: Path, smiles: str | None = None):
    """(library, {level: key}) or (None, None) if the cache is turned off or
    the molecule cannot be identified. It never aborts the stage over this.

    `tokens` is {level: ff token} (see level_token): one key per level."""
    if getattr(ctx.args, "no_param_cache", False):
        LOG.info("param: parameter library turned off (--no-param-cache)")
        return None, None
    try:
        lib = ParamLibrary(getattr(ctx.args, "params_dir", None))
        smiles = (smiles or getattr(ctx.args, "smiles", None)
                  or ctx.state.data.get("meta", {}).get("ligand_smiles"))
        keys = {n: ParamLibrary.ligand_key(resname=resname, charge=charge,
                                           ff=tok, smiles=smiles,
                                           ref_pdb=ref)[0]
                for n, tok in tokens.items()}
        LOG.debug("param: library keys = %s (in %s)", keys, lib.root)
        return lib, keys
    except (PreflightError, StageError, OSError) as e:
        LOG.warning("param: no parameter library in this run (%s)", e)
        return None, None


def _resp_summary(meta_resp: dict | None) -> dict | None:
    """What of the RESP calculation goes into the state, into the library and
    into methods (without the full geometry, which is already in the work
    dir)."""
    if not meta_resp:
        return None
    qm = meta_resp.get("resp_qm") or {}
    return {"metodo": meta_resp.get("resp_metodo"),
            "base": meta_resp.get("resp_base"),
            "qwt": meta_resp.get("resp_qwt"),
            "geometria": qm.get("geometria"), "n_puntos": qm.get("n_puntos"),
            "psi4": qm.get("psi4"), "segundos": qm.get("segundos")}


def _smiles_charge(smiles) -> int | None:
    """Formal charge of a SMILES with RDKit (None if there is no RDKit or it
    does not parse)."""
    if not smiles:
        return None
    try:
        from rdkit import Chem
    except ImportError:
        return None
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else int(Chem.GetFormalCharge(mol))


def _resolve_charge(ctx: Ctx) -> int:
    a = ctx.args
    meta = ctx.state.data.get("meta", {})
    smiles_charge = meta.get("ligand_formal_charge")
    # F109: until 2026-10-17 ligprep stored the charge FORCED with --charge
    # here; in a state.json from before it is recomputed from the stored SMILES
    recomputed = _smiles_charge(meta.get("ligand_smiles"))
    if recomputed is not None and smiles_charge is not None \
            and int(smiles_charge) != recomputed:
        raise ValidationError(
            f"[param] state.json says the charge of the ligand is "
            f"{int(smiles_charge):+d}, but its SMILES ({meta['ligand_smiles']}) "
            f"has formal charge {recomputed:+d} (a --charge forced before "
            "F109). Re-run 'molechestra ligprep --force' without --charge.")

    if a.charge not in (None, "auto"):
        try:
            charge = int(a.charge)
        except (TypeError, ValueError):
            raise PreflightError("--charge has to be an integer or 'auto'")
        if smiles_charge is not None and charge != smiles_charge:
            # hard consistency: the formal charge of the SMILES has to match
            # -nc
            raise ValidationError(
                f"[param] charge inconsistency: --charge={charge} but the "
                f"formal charge of the SMILES (ligprep stage) was "
                f"{smiles_charge:+d}. They have to match (spec §11). Fix the "
                "SMILES or --charge.")
        return charge

    if smiles_charge is not None:
        return int(smiles_charge)

    raise PreflightError(
        "param does not know the charge of the ligand. Run 'ligprep' first (it "
        "records the formal charge of the SMILES) or pass --charge N "
        "explicitly.")


# --------------------------------------------------------------------------- #
# Cofactor: look it up in the library and, if it is not there, parameterise it #
# --------------------------------------------------------------------------- #
def param_cofactor(ctx: Ctx) -> list[Path]:
    """Leaves the cofactor ready for tleap: .mol2 + .frcmod + .lib in the work
    dir.

    It returns the files it wrote ([] if it touched nothing): F168, they are
    the outputs of 'param' with no ligand for --skip-existing.

    Order:
      1. if parameters came from the console (--cofactor-prep/-lib, or
         --cofactor NAME already resolved against the library), nothing is
         touched: the console wins;
      2. if the molecule is already in the LIBRARY (the same species: resname +
         charge + force field + number of atoms), it is REUSED;
      3. if it is not there, it is parameterised (antechamber gives the GAFF2
         types and the fallback charges; RESP HF/6-31G(d) unless --am1bcc) +
         parmchk2 + tleap (saveoff) and it is STORED in the library for the
         next runs.

    It never aborts the run for not being able to store in the library.
    """
    a = ctx.args
    p = ctx.paths

    if not has_cofactor(ctx):
        return []
    if getattr(a, "cofactor_prep", None) or getattr(a, "cofactor_lib", None):
        LOG.info("param: the cofactor already carries parameters "
                 "(console/library); it is not parameterised again.")
        return []
    if getattr(a, "no_cofactor_param", False):
        LOG.info("param: --no-cofactor-param -> the cofactor is not "
                 "parameterised.")
        return []

    resname = _cofactor_resname(ctx)
    # before building the geometry: with a metal, _cofactor_geometry would
    # already give a wrong charge (or an RDKit error that explains nothing)
    _abort_if_cofactor_with_metal(ctx, resname)
    gaff, charge_model = resolve_ligand_ff(a)
    levels = charge_levels(a, charge_model)
    ref, fmt, charge_ccd, n_atoms = _cofactor_geometry(ctx, resname)
    charge = _cofactor_charge(ctx, ref, resname, charge_ccd)

    mol2 = p.cof_mol2(resname)
    frcmod = p.cof_frcmod(resname)
    lib = p.cof_lib(resname)

    keys = {n: ParamLibrary.cofactor_key(resname=resname, charge=charge,
                                         ff=level_token(a, gaff, n),
                                         n_atoms=n_atoms)
            for n in levels}
    library = None
    if not getattr(a, "no_param_cache", False):
        try:
            library = ParamLibrary(getattr(a, "params_dir", None))
        except (PreflightError, StageError, OSError) as e:
            LOG.warning("param: no parameter library (%s)", e)

    # warnings about chemical identity: charge and reactive atom expected for
    # this species according to the CCD (they correct nothing, they only give
    # away the usual mistake of having mixed up the redox state or the atom
    # that reacts)
    cofactor_aliases.warn_charge(resname, charge)
    cofactor_aliases.warn_reactive(
        resname, getattr(a, "cof_reactive", None) or getattr(a, "center_atom",
                                                            None))

    # ---- 2) do we have it already? (even if stored under another resname) -- #
    if library and not getattr(a, "refresh_params", False):
        def lookup_level(level):
            e, how = library.find_cofactor_aliased(
                resname=resname, charge=charge,
                ff=level_token(a, gaff, level), n_atoms=n_atoms)
            return (e, how) if e and not e.get("placeholder") else None

        found, level = find_by_levels(lookup_level, levels, a)
        if found:
            entry, stored_as = found
            # F381: copied under the entry lock, and only if it is still the
            # entry that was found (no lock for the published packages)
            with library.reading(Path(entry.get("dir") or library.root),
                                 entry, "resolved", "dir"):
                restored = _restore_cofactor(
                    entry, mol2=mol2, frcmod=frcmod, lib=lib,
                    stored_resname=stored_as, target_resname=resname)
            if restored:
                LOG.info("param: cofactor %s REUSED from the library (%s, "
                         "charges '%s'); antechamber is not run. To "
                         "recompute: --refresh-params", resname,
                         entry.get("dir"), level)
                _record_cofactor(ctx, resname, charge, gaff, keys[level],
                                 reused_from=entry.get("dir"), level=level)
                return [mol2, frcmod, lib]
            LOG.warning("param: the package '%s' of the library is "
                        "incomplete; it is parameterised again.", keys[level])

    # ---- 3) really parameterise it ---- #
    calc = level_to_compute(levels, a)
    LOG.info("param: cofactor %s is not in the library -> parameterising "
             "(charges %s, charge %+d, %s, %d atoms). This takes a while%s.",
             resname, calc.upper(), charge, gaff, n_atoms,
             " (RESP: from minutes to half an hour depending on the size; it "
             "is stored and not repeated)" if calc == "resp" else "")
    actual_level, _meta_resp = _run_antechamber(
        ctx, ref=ref, out_mol2=mol2, out_frcmod=frcmod, out_lib=lib,
        resname=resname, charge=charge, gaff=gaff, charge_model=charge_model,
        tag=f"cofactor {resname}", fmt=fmt, resp=calc == "resp")
    key = keys[actual_level]
    q_name = ("RESP HF/6-31G(d) (Psi4 + resp)" if actual_level == "resp"
              else f"antechamber {actual_level.upper()}")

    # ---- store it in the library ---- #
    if library:
        try:
            library.store_cofactor(
                key, lib=lib, frcmod=frcmod, mol2=mol2,
                lib_resname=resname, charge=charge,
                reactive=getattr(a, "cof_reactive", None)
                or getattr(a, "center_atom", None),
                note=(f"parameterised by molechestra: {q_name} charges + {gaff} "
                      f"from {ref.name} [{fmt}] ({n_atoms} atoms, charge "
                      f"{charge:+d}). "
                      f"They are NOT published parameters: for production "
                      f"compare them with those of the literature (e.g. the "
                      f"NADPH of Ryde)."))
            LOG.info("param: cofactor %s stored in the library as '%s' (it is "
                     "only reused in the next runs)", resname, key)
        except (PreflightError, StageError, OSError) as e:
            LOG.warning("param: could not store the cofactor in the library "
                        "(%s). The parameters of this run are still valid.", e)

    _record_cofactor(ctx, resname, charge, gaff, key, reused_from=None,
                     level=actual_level)
    return [mol2, frcmod, lib]


def _abort_if_cofactor_with_metal(ctx: Ctx, resname: str) -> None:
    """F5 (2026-09-30): a cofactor with a metal (heme, Fe-S cluster,
    cobalamin) CANNOT be auto-parameterised. GAFF/GAFF2 have no types for
    metals, and the deduction of H and charge from the CCD
    (ccd.protonation_from_bonds) does not know their valence: the Fe would come
    out with charge 0 and the heme with the wrong charge, and antechamber would
    fail or give rubbish. Only published parameters or a bonded model (MCPB.py)
    are of any use, and they come in from the console (--cofactor-lib/-prep, or
    --cofactor NAME of the library): that case already left earlier."""
    from .s01_separate import is_metal
    metals = set()
    for ch in _cof_chains(ctx) or [{"chain": "A"}]:
        raw = ctx.paths.cof_raw(ch["chain"])
        if raw.is_file():
            metals |= {(x.element or "").strip().upper()
                       for x in _iter_atoms(raw) if is_metal(x)}
    if not metals:
        return
    raise StageError(
        f"[param] the cofactor {resname} contains a metal "
        f"({', '.join(sorted(metals))}) and molechestra cannot parameterise it on "
        "its own:\n"
        "  GAFF has no types for metals and the charge of the metal is not "
        "deduced from the bonds.\n"
        "  Options:\n"
        "    * published parameters or ones from MCPB.py: "
        "--cofactor-lib/--cofactor-prep + --cofactor-frcmod,\n"
        "      or register them once with 'molechestra params --add NAME' and use "
        "--cofactor NAME;\n"
        "    * if the metal is a loose ion of the site and not part of the "
        "cofactor: --keep-ions.")


def _record_cofactor(ctx: Ctx, resname, charge, gaff, key, reused_from,
                     level: str | None = None) -> None:
    ctx.state.set_meta(cofactor_lib_resname=resname, cofactor_charge=charge,
                       cofactor_ff=gaff, cofactor_param_key=key,
                       cofactor_param_reused=bool(reused_from),
                       cofactor_charge_model=level)


def _restore_cofactor(entry: dict, *, mol2: Path, frcmod: Path, lib: Path,
                      stored_resname: str | None = None,
                      target_resname: str | None = None) -> bool:
    """Copies the .lib/.frcmod (and the .mol2 if it is there) of the stored
    package to the work dir.

    If the package is stored under a resname other than the one this run uses
    (the same species with another name: NDP / NAP / NPH / NADPH...), the unit
    is RENAMED in the copied files. That way tleap finds it under the name
    complex.pdb carries without parameterising anything again: the parameters
    are per atom type and do not depend on the name of the residue."""

    res = entry.get("resolved") or {}
    src_lib = res.get("lib")
    if not (src_lib and Path(src_lib).exists()):
        return False
    copy_file(src_lib, lib)
    for src, dst in ((res.get("frcmod"), frcmod), (res.get("mol2"), mol2)):
        if src and Path(src).exists():
            copy_file(src, dst)

    old = (stored_resname or entry.get("lib_resname") or "").upper()
    new = (target_resname or "").upper()
    if old and new and old != new:
        changed = [p.name for p in (lib, mol2)
                   if cofactor_aliases.rename_file(p, old, new)]
        if changed:
            LOG.info("param: resname of the cofactor adjusted %s -> %s in %s",
                     old, new, ", ".join(changed))
        else:
            LOG.warning(
                "param: could not rename the unit '%s' to '%s' in the files of "
                "the library. tleap is going to look for '%s' in complex.pdb "
                "and is not going to find it; pass --cofactor-lib-resname %s "
                "or use --refresh-params.",
                old, new, old, old)
            return False
    return True


def _cofactor_resname(ctx: Ctx) -> str:
    """Resname the cofactor goes into the .lib under. --cofactor-lib-resname
    wins; if not, the resname of the PDB."""
    a = ctx.args
    name = (getattr(a, "cofactor_lib_resname", None)
            or getattr(a, "cofactor_resname", None))
    if not name:
        chains = _cof_chains(ctx)
        if chains:
            name = chains[0].get("resname")
    if not name:
        raise PreflightError(
            "[param] there is no telling which cofactor this is: pass "
            "--cofactor-resname (the resname of the PDB) or --no-cofactor if "
            "the system carries none.")
    return str(name).upper()[:4]


def _cof_chains(ctx: Ctx) -> list:
    import json
    f = ctx.paths.cof_chains_json()
    if not f.exists():
        return []
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def _cofactor_geometry(ctx: Ctx, resname: str):
    """Input geometry for antechamber. It returns (path, format, charge, n).

    The preferred route: the BOND ORDERS of the chemical dictionary the mmCIF
    itself carries (`_chem_comp_bond`) + the crystallographic coordinates + the
    H put in by RDKit according to that connectivity. It is the only way of not
    depending on a tool guessing the chemistry: in 5G6R, Open Babel perceives
    the NADPH as if it were NADP+ (C4N sp2 with 1 H instead of sp3 with 2).

    If the input file carries no dictionary (e.g. it was a .pdb), it falls back
    to protonating with Open Babel and warns."""
    p = ctx.paths
    chains = _cof_chains(ctx)
    chain = chains[0]["chain"] if chains else "A"
    raw = p.cof_raw(chain)
    check_files([(raw, f"cofactor chain {chain} (output of 'separate')")])

    bonds = _cofactor_bonds(ctx, resname)
    if bonds:
        try:
            mol2, charge, n = _mol2_from_ccd(ctx, resname, raw, bonds)
            return mol2, "mol2", charge, n
        except (StageError, PreflightError):
            raise
        except Exception as e:                    # pragma: no cover - defensive  # noqa: BLE001
            LOG.warning("param: could not build the .mol2 from the dictionary "
                        "of the CIF (%s); falling back to Open Babel.", e)

    LOG.warning("param: no chemical dictionary for %s in the input: the "
                "connectivity and the protonation are going to be guessed by "
                "Open Babel. Check the GAFF types of the resulting .mol2 "
                "before using it in production (or pass published parameters "
                "with --cofactor-prep).", resname)
    ref = _cofactor_ref_pdb(ctx, resname)
    return ref, "pdb", None, sum(1 for _ in _iter_atoms(ref))


def _cofactor_bonds(ctx: Ctx, resname: str) -> list:
    """Bonds of the cofactor: the ones cached by 'separate', or read from the
    CIF."""
    import json

    from . import ccd

    cache = ctx.work / f"cof_{resname}_bonds.json"
    if cache.exists():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    src = getattr(ctx.args, "structure", None)
    if not src:
        return []
    bonds = ccd.component_bonds(Path(src), resname)
    if bonds:
        try:
            cache.write_text(json.dumps(bonds, indent=1), encoding="utf-8")
        except OSError:
            pass
    return bonds


def _mol2_from_ccd(ctx: Ctx, resname: str, raw_pdb: Path, bonds: list):
    """Builds the .mol2 (CCD bond orders + H from RDKit) and returns (path,
    formal_charge, n_atoms)."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    from . import ccd

    atoms = []
    h_crystal = 0
    for at in _iter_atoms(raw_pdb):
        el = (at.element or "").strip() or at.name.strip()[:1]
        if el.upper() in ("H", "D"):
            # F116: the H come from the protonation of the dictionary (RDKit);
            # the ones deposited in the crystal were duplicated on top of them
            h_crystal += 1
            continue
        atoms.append({"name": at.name.strip(), "element": el,
                      "x": at.x, "y": at.y, "z": at.z})
    if h_crystal:
        LOG.info("param: %d H of the crystal in %s are ignored: the H are put "
                 "in by the protonation of the dictionary.", h_crystal,
                 raw_pdb.name)
    if not atoms:
        raise StageError(f"[param] {raw_pdb.name} has no atoms.")

    present = {a["name"] for a in atoms}
    heavy_bonds = [b for b in bonds
                   if b["a1"] in present and b["a2"] in present]
    if not heavy_bonds:
        raise StageError(
            f"[param] the dictionary of the CIF describes no bond at all "
            f"between the atoms of {raw_pdb.name} (different names?).")

    connected = {n for b in heavy_bonds for n in (b["a1"], b["a2"])}
    loose = present - connected
    if loose:
        LOG.warning("param: %d atom(s) of the cofactor with no bonds in the "
                    "dictionary (%s): they are left loose and antechamber is "
                    "going to fail or give rubbish.", len(loose),
                    ", ".join(sorted(loose)[:8]))

    info, charge = ccd.protonation_from_bonds(atoms, heavy_bonds)

    # --- RDKit molecule: heavy atoms + orders + formal charge + explicit H -- #
    rw = Chem.RWMol()
    conf_xyz = []
    idx_by_name = {}
    for a in atoms:
        el = a["element"].strip().capitalize()
        atom = Chem.Atom(el)
        atom.SetNoImplicit(True)
        atom.SetFormalCharge(info[a["name"]]["charge"])
        atom.SetNumExplicitHs(info[a["name"]]["nH"])
        idx_by_name[a["name"]] = rw.AddAtom(atom)
        conf_xyz.append((a["x"], a["y"], a["z"]))
    rd_order = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
                3: Chem.BondType.TRIPLE, 4: Chem.BondType.QUADRUPLE}
    for b in heavy_bonds:
        rw.AddBond(idx_by_name[b["a1"]], idx_by_name[b["a2"]],
                   rd_order.get(b["order"], Chem.BondType.SINGLE))
    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, (x, y, z) in enumerate(conf_xyz):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:  # noqa: BLE001
        raise StageError(
            f"[param] the connectivity of the dictionary does not give a valid "
            f"molecule for {resname} ({e}).\n"
            f"  Pass published parameters with "
            f"--cofactor-prep/--cofactor-lib, or a geometry of your own with "
            f"H.")
    with_h = Chem.AddHs(mol, addCoords=True)

    # --- dump to mol2 with the names of the PDB --- #
    conf_h = with_h.GetConformer()
    hydrogens, h_bonds = [], []
    n_h = 0
    names = list(idx_by_name.keys())
    for atom in with_h.GetAtoms():
        if atom.GetAtomicNum() != 1:
            continue
        n_h += 1
        pos = conf_h.GetAtomPosition(atom.GetIdx())
        name = f"H{n_h}"
        hydrogens.append({"name": name, "element": "H",
                          "x": pos.x, "y": pos.y, "z": pos.z})
        neighbour = atom.GetNeighbors()[0].GetIdx()
        h_bonds.append({"a1": names[neighbour], "a2": name, "order": 1})

    text = ccd.mol2_from_component(atoms, heavy_bonds, resname=resname,
                                   hydrogens=hydrogens, h_bonds=h_bonds)
    dest = ctx.paths.cof_param_ref(resname).with_suffix(".mol2")
    dest.write_text(text, encoding="utf-8")
    LOG.info("param: %s built from the dictionary of the CIF: %d heavy atoms + "
             "%d H, %d bonds with an order, formal charge %+d", dest.name,
             len(atoms), n_h, len(heavy_bonds) + len(h_bonds), charge)
    return dest, charge, len(atoms) + n_h

def _cofactor_ref_pdb(ctx: Ctx, resname: str) -> Path:
    """Reference geometry WITH H for antechamber.

    The protonated cofactor that 'recprep' already leaves is preferred (obabel
    at pH 7.4); if it does not exist, it is protonated right here:
    crystallographic cofactors come with no H and AM1-BCC needs complete
    valences."""
    p = ctx.paths
    chains = _cof_chains(ctx)
    chain = chains[0]["chain"] if chains else "A"
    dest = p.cof_param_ref(resname)

    with_h = p.cof_h(chain)
    if with_h.exists() and _has_hydrogens(with_h):
        dest.write_bytes(with_h.read_bytes())
        LOG.info("param: geometry of the cofactor = %s (protonated by "
                 "'recprep')", with_h.name)
        return dest

    raw = p.cof_raw(chain)
    check_files([(raw, f"cofactor chain {chain} (output of 'separate')")])
    if which("obabel") is None:
        raise PreflightError(
            "[param] Open Babel is needed to protonate the cofactor before "
            "parameterising it (the ones of the PDB come with no H).\n"
            "  Install it:  conda install -n molechestra -c conda-forge openbabel\n"
            "  Or pass ready-made parameters with "
            "--cofactor-prep/--cofactor-lib.")
    from .s02_protonate import ph_of
    ph = ph_of(ctx.args)
    run(["obabel", str(raw), "-O", str(dest), "-h", "-p", str(ph)],
        stage="param", tag="obabel")
    if not dest.exists() or not _has_hydrogens(dest):
        raise StageError(
            f"[param] obabel did not protonate the cofactor ({dest.name} was "
            "left with no H). Pass ready-made parameters with "
            "--cofactor-prep/--cofactor-lib.")
    LOG.info("param: cofactor protonated at pH %.1f -> %s", ph, dest.name)
    return dest


def _has_hydrogens(pdb: Path) -> bool:
    for at in _iter_atoms(pdb):
        if at.element.strip().upper() == "H" or at.name.strip()[:1] == "H":
            return True
    return False


def _iter_atoms(pdb: Path):
    from . import pdbio
    return pdbio.iter_atoms(pdb)


def _cofactor_charge(ctx: Ctx, ref: Path, resname: str,
                     charge_ccd=None) -> int:
    """Formal charge of the cofactor for the -nc of antechamber.

    --cofactor-charge wins. If it did not come, it is DEDUCED from the
    protonated structure (obabel already applied its pKa model at the requested
    pH) and a loud warning is issued: that number fixes the AM1-BCC charges of
    the whole cofactor."""
    a = ctx.args
    q = getattr(a, "cofactor_charge", None)
    if q is not None:
        q = round(float(q))
        if charge_ccd is not None and q != charge_ccd:
            LOG.warning("param: --cofactor-charge %+d does NOT match the "
                        "charge that comes out of the connectivity of the "
                        "dictionary of the CIF (%+d). Yours wins, but check "
                        "it: if the protonation state is not the one you "
                        "think, ALL the AM1-BCC charges come out wrong.",
                        q, charge_ccd)
        return q

    if charge_ccd is not None:
        LOG.info("param: formal charge of the cofactor = %+d (from the bond "
                 "orders of the chemical dictionary of the CIF + protonation "
                 "at physiological pH). It is fixed with --cofactor-charge N.",
                 charge_ccd)
        return int(charge_ccd)

    deduced = _formal_charge_from_pdb(ref)
    if deduced is None:
        raise PreflightError(
            f"[param] the formal charge of the cofactor {resname} cannot be "
            f"deduced and antechamber needs it (-nc).\n"
            f"  Pass it explicitly:  --cofactor-charge N   "
            f"(NADPH at pH 7.4 = -4)\n"
            f"  or use published parameters with "
            f"--cofactor-prep/--cofactor-lib.")
    LOG.warning("param: --cofactor-charge did not come; charge DEDUCED from "
                "the protonated structure = %+d. That number fixes the AM1-BCC "
                "charges of the whole cofactor: confirm it (NADPH at pH 7.4 = "
                "-4) and if it is not, re-run with --cofactor-charge N "
                "--refresh-params.", deduced)
    return deduced


def _formal_charge_from_pdb(ref: Path):
    """Formal charge out of the protonated structure, with RDKit."""
    try:
        from rdkit import Chem
    except ImportError:
        return None
    mol = Chem.MolFromPDBFile(str(ref), removeHs=False, sanitize=False)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:  # noqa: BLE001
        try:
            mol.UpdatePropertyCache(strict=False)
        except Exception:  # noqa: BLE001
            return None
    try:
        return int(Chem.GetFormalCharge(mol))
    except Exception:  # noqa: BLE001
        return None


def _run_antechamber(ctx: Ctx, *, ref: Path, out_mol2: Path, out_frcmod: Path,
                     out_lib: Path, resname: str, charge: int, gaff: str,
                     tag: str, fmt: str = "pdb",
                     charge_model: str = DEFAULT_CHARGE_MODEL,
                     resp: bool = False) -> tuple[str, dict | None]:
    """antechamber -> [RESP] -> parmchk2 -> tleap saveoff, on `ref`.

    It returns (the charge level ACHIEVED, the metadata of the RESP or None).
    The level may not be the one asked for: if the RESP fails the antechamber
    ones stay, and whoever stores in the library has to use the key of the real
    level.

    `fmt` = "mol2" when the geometry already carries the BOND ORDERS (the route
    of the dictionary of the CIF): there `-j 5` is used (assign atom types and
    only the orders that are missing) so that antechamber does NOT perceive
    them again. It is what avoids the "best APS is not zero" of the phosphates
    and, above all, it making up a different molecule."""
    leaprc = "leaprc.gaff2" if gaff == "gaff2" else "leaprc.gaff"
    judge = " -j 5 -dr no" if fmt == "mol2" else ""

    def _antechamber(model: str) -> None:
        # the sqm.out of a previous attempt (another unit, or a re-run) would
        # make the failure be diagnosed wrongly: it is deleted before each try
        try:
            (Path(ctx.work) / "sqm.out").unlink()
        except OSError:
            pass
        run_script(
            f'antechamber -i "{ref.resolve()}" -fi {fmt} -o {out_mol2.name} '
            f"-fo mol2 -c {model} -nc {charge} -at {gaff} "
            f"-rn {resname} -s 2{judge}",
            stage="param", work=ctx.work, name=f"antechamber_{resname}",
            amber=True, tag="antechamber")

    #: F146: with the RESP level, the AM1 of antechamber is dispensable (the
    #: RESP replaces ALL the charges). If sqm does not converge it is retried
    #: with Gasteiger, which uses no QM, only to get to the GAFF2 types.
    no_am1 = False
    try:
        _antechamber(charge_model)
    except StageError as e:
        if not (resp and sqm_not_converged(e, ctx.work)):
            raise _antechamber_hint(e, charge_model, ctx.work) from e
        LOG.warning(
            "param: %s: sqm (AM1) did not converge. Since the charges asked "
            "for are RESP and the RESP replaces ALL the charges of "
            "antechamber, it is retried with '-c gas' (Gasteiger, with no QM): "
            "only the GAFF TYPES and the connectivity of antechamber are used. "
            "If the RESP does not come out, this aborts: the Gasteiger ones "
            "are not an acceptable charge model for MD.", tag)
        no_am1 = True
        try:
            _antechamber("gas")
        except StageError as e2:
            raise _antechamber_hint(e2, charge_model, ctx.work) from e2
    if not has_content(out_mol2):
        raise StageError(
            f"[param] antechamber did not generate {out_mol2.name} ({tag}).\n"
            f"  Usual causes: the charge (-nc {charge:+d}) does not match the "
            f"structure, H are missing, or sqm did not converge (look at "
            f"sqm.out).\n"
            f"  Alternative: published parameters with --cofactor-prep/"
            f"--cofactor-lib + --cofactor-frcmod.")
    if not no_am1:
        fix_mol2_charges(out_mol2, charge, tag=tag)
    else:
        # Gasteiger does NOT respect -nc: it adds up the formal charges of its
        # own types (with the NAP of 2J8T/4LBS it gives -4 with -nc -3, and
        # antechamber warns about it). Checking the charge here would abort
        # blaming --charge, which is fine. These charges are discarded right
        # away; the real charge check is the one of _aplicar_resp, on the
        # charges that DO go into the system.
        LOG.info("param: %s: the charge of the Gasteiger mol2 is not checked "
                 "(it does not respect -nc); the charge is checked on the "
                 "RESP.", tag)

    level, meta_resp = charge_model, None
    if resp:
        try:
            meta_resp = _apply_resp(ctx, unit=resname, mol2=out_mol2,
                                      ref=ref, fmt=fmt, charge=charge,
                                      gaff=gaff, tag=tag)
            level = "resp"
        except StageError as ex:
            if no_am1:
                raise StageError(
                    f"[param] {tag}: the RESP failed ({ex}) and the charges "
                    "that are in the mol2 are Gasteiger ones, from the retry "
                    "without AM1 (sqm had not converged). It does not carry "
                    "on: the Gasteiger ones are not an acceptable charge model "
                    "for MD.\n"
                    "  Options: fix the RESP (look at the Psi4 log), use "
                    "published parameters (--cofactor NAME), or check the "
                    "charge and the input geometry.") from ex
            LOG.warning("param: %s: the RESP could not be done (%s). Carrying "
                        "on with the %s charges, the FALLBACK level: the "
                        "system comes out fine, but less accurate.", tag, ex,
                        charge_model.upper())

    run_script(
        f"parmchk2 -i {out_mol2.name} -f mol2 -o {out_frcmod.name} -s {gaff}",
        stage="param", work=ctx.work, name=f"parmchk2_{resname}", amber=True,
        tag="parmchk2")
    run_script(
        "tleap -f - <<'EOF'\n"
        f"source {leaprc}\n"
        f"{resname} = loadmol2 {out_mol2.name}\n"
        f"loadamberparams {out_frcmod.name}\n"
        f"saveoff {resname} {out_lib.name}\n"
        "quit\n"
        "EOF",
        stage="param", work=ctx.work, name=f"saveoff_{resname}", amber=True,
        tag="tleap")
    for out in (out_mol2, out_frcmod, out_lib):
        if not out.exists():
            raise StageError(f"[param] {out.name} was not generated ({tag})")
    _warn_missing_params(out_frcmod, tag)
    LOG.info("param: %s -> %s, %s, %s (charges %s)", tag, out_mol2.name,
             out_frcmod.name, out_lib.name, level)
    return level, meta_resp


def _apply_resp(ctx: Ctx, *, unit: str, mol2: Path, ref: Path, fmt: str,
                  charge: int, gaff: str, tag: str) -> dict:
    """Replaces the charges of `mol2` (already typed by antechamber) with RESP.

    The ligand and the cofactor go WITHOUT restraints: the standard RESP, with
    the total charge as the only condition. The geometry is the input one (that
    of the crystal for the cofactor; that of RDKit/MMFF for the ligand) unless
    --resp-geometry. It raises StageError if something fails; the caller
    decides the fallback."""
    from . import resp as _resp

    atoms, _bonds = mol2io.read(mol2)
    elements = _elements(ref, fmt)
    for x in atoms:
        x["element"] = elements.get(x["name"], "")
    q, meta = _resp.charges(ctx, unit, atoms, charge, set(), {}, gaff, mol2)
    _rewrite_charges(mol2, [q[x["name"]] for x in atoms])
    fix_mol2_charges(mol2, charge, tag=f"{tag} (RESP)")
    LOG.info("param: %s: RESP %s/%s charges applied (%d atoms)", tag,
             str(meta.get("resp_metodo", "")).upper(), meta.get("resp_base"),
             len(atoms))
    return meta


def _elements(ref: Path, fmt: str) -> dict[str, str]:
    """{atom name: element} of the input geometry of antechamber.

    The mol2 antechamber returns carries GAFF types, not elements, and working
    out the element from the name fails with names like 'SI1' or 'NA'. The
    input does carry them: the element column of the PDB, or the SYBYL type of
    the mol2 molechestra builds from the dictionary of the CIF (the symbol,
    sometimes with '.ar')."""
    out: dict[str, str] = {}
    if fmt == "mol2":
        for x in mol2io.read(ref)[0]:
            out[x["name"]] = x["type"].split(".")[0]
        return out
    for at in _iter_atoms(ref):
        el = (at.element or "").strip()
        if el:
            out[at.name.strip()] = el
    return out


#: parmchk2 penalty above which a parameter is a weak analogy (F454). The same
#: number the modified-residue path uses since F125, read from ONE place.
def _high_penalty() -> float:
    from .defaults import value
    return float(value("parmchk2_penalty"))


_RE_PENALTY = re.compile(r"penalty score=\s*([\d.]+)")


def _warn_missing_params(frcmod: Path, tag: str) -> None:
    """What parmchk2 could not take straight from the force field.

    It marks TWO different things and they are different problems (F454):

      * `ATTN, need revision`: it found NO analogue at all;
      * `penalty score=N`: it did find one, and N says how far-fetched it is.

    Until F454 only the first was looked at here, while the modified-residue
    path looked at both since F125, so the same frcmod was reported or not
    depending on which door it came through. It showed up in the real
    multi-ligand run (PROJECT.md §12.25): the guanidinium torsions of a ligand
    came out with `penalty score=462.5`, 4.6x the threshold and the highest in
    the file, without a word.
    """
    try:
        txt = frcmod.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return

    # --- the far-fetched analogies, worst first ---
    limit = _high_penalty()
    weak = []
    for line in txt.splitlines():
        m = _RE_PENALTY.search(line)
        if m and float(m.group(1)) >= limit:
            weak.append((float(m.group(1)), line.split("same as")[0].strip()))
    if weak:
        weak.sort(reverse=True)
        LOG.warning("param: %s -> parmchk2 took %d parameter(s) from a WEAK "
                    "analogy (penalty >= %g) in %s. The highest penalty in "
                    "the file is %g: check them before production, and if "
                    "they matter, %s", tag, len(weak), limit, frcmod.name,
                    weak[0][0], "fit them and pass the file by hand")
        for pen, what in weak[:5]:
            LOG.warning("param:   %s (penalty %g)", what, pen)
        if len(weak) > 5:
            LOG.warning("param:   ... and %d more", len(weak) - 5)

    # --- the ones with no analogue at all ---
    attn = [l for l in txt.splitlines() if "ATTN" in l.upper()]
    if attn:
        LOG.warning("param: %s -> parmchk2 estimated %d parameter(s) by "
                    "analogy (ATTN lines in %s). Check them before "
                    "production:", tag, len(attn), frcmod.name)
        for l in attn[:5]:
            LOG.warning("param:   %s", l.strip())
        if len(attn) > 5:
            LOG.warning("param:   ... and %d more", len(attn) - 5)


# The largest deviation accepted as rounding of antechamber. Above this it is
# not rounding: it is that the charge (-nc) does not describe the molecule.
CHARGE_ROUNDING = 0.05


def fix_mol2_charges(mol2: Path, target: int, *, tag: str = "") -> float:
    """Fixes the rounding residue of the AM1-BCC charges of the .mol2.

    antechamber writes the charges with 6 decimals and the sum can end up at
    -4.003001 instead of -4. Amber needs an integer TOTAL charge: with two
    copies of the cofactor the system is left at -0.006 and 'validate' (rightly)
    rejects it. The residue is spread over all the atoms (4e-5 per atom: it
    changes nothing physical) and it is noted down.

    It returns the original sum. If the deviation is large it is not rounding
    and it stops: there the problem is the -nc."""
    lines = mol2.read_text(encoding="utf-8").splitlines()
    atom_idx = mol2io.atom_lines(lines)
    if not atom_idx:
        return 0.0

    charges = [float(lines[i].split()[8]) for i in atom_idx]
    total = sum(charges)
    deviation = target - total
    if abs(deviation) < 1e-6:
        return total
    if abs(deviation) > CHARGE_ROUNDING:
        raise ValidationError(
            f"[param] the charges of {mol2.name} add up to {total:+.4f} but "
            f"the declared formal charge is {target:+d} (deviation "
            f"{deviation:+.4f}).\n"
            f"  That is not rounding: the molecule antechamber parameterised "
            f"does not have the charge you told it.\n"
            f"  Check --charge/--cofactor-charge and the protonation state.")

    adjustment = deviation / len(charges)
    _rewrite_charges(mol2, [c + adjustment for c in charges])
    LOG.info("param: %s charges adjusted %+.6f -> %+d (rounding residue spread "
             "over %d atoms)", tag or mol2.name, total,
             target, len(charges))
    return total


_rewrite_charges = mol2io.rewrite_charges
