"""'export' subcommand: taking the prepared system to OpenMM or GROMACS.

The aim is that the SAME system and the SAME protocol can be run in another
engine, so that a paper can say "verified in two engines" or simply so that
whichever cluster is available can be used. What is NOT the aim is to reproduce
a run frame by frame: that does not exist between different engines and
promising it would be a lie.

**OpenMM** needs no conversion: it reads AMBER `prmtop`/`inpcrd` as they are.
What is written is a script that builds the same protocol (minimisation in
three stages, heating, stepwise equilibration, production without restraints)
with the thermostat, the barostat, the timestep and the seeds `md-inputs` used.

**GROMACS** does need conversion, and ParmEd does it on the same files. On top
of that the `.mdp` are needed, and they are generated with the equivalences
spelled out -and with the comments that say which ones are approximations-.

The protocol parameters come from `state.json` (what `md-inputs` recorded), not
from the defaults: if the run was prepared with another thermostat or with HMR,
the export respects it.
"""
from __future__ import annotations

import logging
from pathlib import Path

from .context import Ctx
from .defaults import default
from .errors import PreflightError, StageError
from .resnames import BULK_SOLVENT
from .shell import copy_file, make_executable

LOG = logging.getLogger("molechestra")

TEMPLATES = Path(__file__).parent / "templates"

FORMATS = ("openmm", "gromacs")

#: kcal/(mol A^2) -> kJ/(mol nm^2), for the restraint force constants
KCAL_A2_A_KJ_NM2 = 4.184 * 100.0


# --------------------------------------------------------------------------- #
# Entry point                                                                  #
# --------------------------------------------------------------------------- #
def export(ctx: Ctx) -> None:
    a = ctx.args
    fmt = (getattr(a, "format", None) or "").lower()
    if fmt not in FORMATS:
        raise PreflightError(
            f"--format has to be one of: {', '.join(FORMATS)}.\n"
            "  openmm  = a script that runs the same protocol (no conversion: "
            "OpenMM reads prmtop/inpcrd)\n"
            "  gromacs = topol.top + conf.gro (via ParmEd) + the .mdp files")

    prmtop, inpcrd = _topology(ctx)
    # F491: a bilayer needs the semi-isotropic barostat in the other engine
    # too; F527: and the rest of the membrane protocol of md-inputs (F520)
    is_membrane = _membrane_system(ctx, prmtop)
    prot = _protocol(ctx, membrane=is_membrane)
    # F383: the crystal waters of THE prmtop being exported, measured on it
    # (what md-inputs recorded may belong to an older prmtop)
    from . import xtal_waters
    prot["crystal_water_residues"] = xtal_waters.ensure(ctx, prmtop, inpcrd)
    prot["membrane"] = is_membrane
    prot["lipids"] = _lipids(ctx, prmtop) if is_membrane else []
    prot["amber_ntp3"] = _amber_ntp3(ctx)
    if prot["membrane"] and prot["amber_ntp3"] is None:
        # md-inputs has not run: the AMBER protocol it WOULD write for a
        # bilayer uses the membrane barostat, not the general default
        from .membrane import RECOMMENDED_BAROSTAT
        prot["barostat"] = RECOMMENDED_BAROSTAT
    _refuse_user_restraints(ctx)
    from .paths import subdir
    out = subdir(ctx.work, getattr(a, "export_dir", None), fmt)
    out.mkdir(parents=True, exist_ok=True)

    LOG.info("export: %s -> %s", fmt, out)
    LOG.info("export: protocol: T=%s K, dt=%s ps, %s, %s, production %s ns "
             "x %d replicas%s", prot["temp"], prot["dt_ps"],
             prot["thermostat"], prot["barostat"], prot["prod_ns"],
             prot["replicas"], " (HMR)" if prot["hmr"] else "")

    if fmt == "openmm":
        written = _openmm(out, prmtop, inpcrd, prot)
    else:
        written = _gromacs(out, prmtop, inpcrd, prot)

    ctx.state.record("export", inputs=[prmtop, inpcrd], outputs=written,
                     extra={"format": fmt, "dir": str(out)})
    LOG.info("export: done, %d file(s). Read %s before running: it says what "
             "is equivalent and what is not.", len(written), out / "README.md")


# --------------------------------------------------------------------------- #
# Inputs                                                                       #
# --------------------------------------------------------------------------- #
def _topology(ctx: Ctx) -> tuple[Path, Path]:
    a = ctx.args
    prmtop = Path(a.prmtop) if getattr(a, "prmtop", None) else ctx.paths.prmtop
    inpcrd = Path(a.inpcrd) if getattr(a, "inpcrd", None) else ctx.paths.inpcrd
    if not prmtop.exists():
        cand = sorted(p for p in ctx.work.glob("*.prmtop")
                      if p.name != "strip.prmtop")
        if not cand:
            raise PreflightError(
                f"[export] cannot find the prmtop ({prmtop}). Prepare the "
                "system with 'molechestra all ...' or pass it with --prmtop.")
        prmtop = cand[0]
        inpcrd = prmtop.with_suffix(".inpcrd")
    if not inpcrd.exists():
        raise PreflightError(
            f"[export] the inpcrd is missing ({inpcrd}): without coordinates "
            "there is nothing to export.")
    return prmtop.resolve(), inpcrd.resolve()


def _refuse_user_restraints(ctx: Ctx) -> None:
    """The user restraints of md-inputs (--restraint, Amber &rst) are NOT
    translated: abort instead of exporting a protocol without them.

    A translation is possible in principle (OpenMM CustomBondForce /
    CustomAngleForce / CustomTorsionForce; GROMACS needs the pull code or
    [ distance_restraints ], which have another functional form), but it has
    not been written nor checked against Amber energies, and the piecewise
    &rst form (flat bottom, parabolic walls, LINEAR tails, E = k(r-r2)^2
    without 1/2) does not map onto a stock term of either engine. An export
    that silently drops them would run a different system."""
    try:
        extra = (ctx.state.data.get("stages", {}).get("md-inputs", {})
                 .get("extra", {})) or {}
    except AttributeError:                       # pragma: no cover - defensive
        extra = {}
    items = extra.get("restraints") or []
    if not items:
        return
    desc = "; ".join(f"{r.get('type')} {' - '.join(r.get('atoms') or [])}"
                     for r in items[:5])
    raise PreflightError(
        f"[export] this system has {len(items)} user restraint(s) from "
        f"'md-inputs' ({desc}) acting in {', '.join(extra.get('restraint_stages') or [])}. "
        "export does not translate Amber &rst restraints to OpenMM/GROMACS, "
        "and exporting without them would run a different protocol.\n"
        "  Options: (1) run 'molechestra md-inputs' again WITHOUT --restraint/"
        "--restraints-file and export that protocol, then add the restraints "
        "by hand in the other engine (mind the units and that Amber's k has "
        "no 1/2 factor: in a (k/2) x^2 term, k = 2 k_Amber, then converted to "
        "kJ/mol/nm^2 or kJ/mol/rad^2); or (2) run with Amber.")


def _md_inputs_extra(ctx: Ctx) -> dict:
    data = getattr(ctx.state, "data", {}) or {}
    return ((data.get("stages", {}) or {}).get("md-inputs", {})
            or {}).get("extra", {}) or {}


def _amber_ntp3(ctx: Ctx) -> bool | None:
    """F491: did the AMBER protocol of md-inputs run semi-isotropic?
    True (ntp=3), False (md-inputs recorded ntp=1) or None (md-inputs has not
    run, or predates the record). The README says which AMBER protocol the
    export is being compared with, so it has to tell the three apart."""
    md = _md_inputs_extra(ctx)
    if "membrane" not in md and "ntp" not in md:
        return None
    return bool(md.get("membrane")) or md.get("ntp") == 3


def _membrane_system(ctx: Ctx, prmtop: Path) -> bool:
    """F491: is the exported system a lipid bilayer?

    It matters because a bilayer runs semi-isotropic (AMBER: ntp=3, F483) and
    the export has to carry that over. The sources:

    1. what `tleap` / `md-inputs` recorded in state.json (`membrane`, `ntp`)
       and the `meta.membrane` tleap sets: the same flags md-inputs and
       methods read;
    2. when none of them says "membrane" (including a state.json that says
       "soluble" while --prmtop points at a bilayer of another folder), the
       lipid residues of the prmtop, with the set of
       `membrane.lipid_residues()` (one source of truth for what a Lipid21
       residue is). It is logged, because a soluble ligand or additive whose
       code is also a Lipid21 module (PC, PA, OL, SPM, CHL ...) would trip it.

    If tleap built a bilayer but md-inputs recorded ntp=1, the AMBER run was
    isotropic: the export still uses the membrane barostat (it is what the
    system needs) and says that the two protocols differ."""
    data = getattr(ctx.state, "data", {}) or {}
    tl = ((data.get("stages", {}) or {}).get("tleap", {})
          or {}).get("extra", {}) or {}
    meta = data.get("meta", {}) or {}
    built = bool(tl.get("membrane") or meta.get("membrane"))
    ran = _amber_ntp3(ctx)
    if built and ran is False:
        LOG.warning(
            "export: tleap built a lipid bilayer but md-inputs recorded "
            "ntp=1 (isotropic): the AMBER protocol in md-inputs/ is not "
            "the one a bilayer needs (F530: the export stops on it); "
            "regenerate the AMBER inputs with "
            "'molechestra md-inputs --membrane ...' so both engines agree.")
    if built or ran:
        return True
    from . import membrane
    from . import prmtop as prmtop_io
    try:
        labels = {str(x).strip() for x in prmtop_io.residue_labels(prmtop)}
    except Exception as e:  # noqa: BLE001
        LOG.warning("export: could not read the residues of %s (%s); "
                    "treating it as a soluble system.", prmtop.name, e)
        return False
    found = sorted(labels & set(membrane.lipid_residues()))
    if found:
        LOG.warning(
            "export: state.json does not record a membrane system, but the "
            "prmtop has Lipid21 residues (%s): exporting it with the "
            "semi-isotropic membrane barostat. If those residues are not "
            "lipids, this is wrong: export from the folder molechestra prepared, "
            "where state.json records it.", ", ".join(found))
        return True
    return False


#: F527: keys md-inputs records only since the membrane protocol of F520
#: (F521/F525). A membrane record without them wrote cut=9.0 and the generic
#: heating: F530, the export aborts on it.
_F520_KEYS = ("cut", "heat_from_K", "eq1_ramp_ps")


def _lipids(ctx: Ctx, prmtop: Path) -> list[str]:
    """F527: the Lipid21 residues of THE exported prmtop, freed from mini3 on
    as md-inputs does (F511; the same `lipids_present` and the same solute
    name check)."""
    from .s11_mdinputs import check_lipid_names_against_solute, lipids_present
    lipids = lipids_present(prmtop)
    check_lipid_names_against_solute(ctx.paths.complex_pdb, lipids)
    if lipids:
        LOG.info("export: lipid bilayer -> the lipids (%s) are restrained "
                 "only in the first two minimisations, as in md-inputs (F511)",
                 ",".join(lipids))
    return lipids


def _protocol(ctx: Ctx, membrane: bool = False) -> dict:
    """What md-inputs recorded in state.json, with the defaults as a
    fallback.

    F527: for a bilayer (`membrane`) the fallbacks are the membrane constants
    of md-inputs (F520: `MEMBRANE_CUT`, `MEMBRANE_HEAT_*`,
    `MEMBRANE_NPT_RAMP_PS`, `MEMBRANE_TAUP`), read from s11_mdinputs and
    never copied, so both engines run the same protocol."""
    from . import s11_mdinputs as md

    try:
        extra = (ctx.state.data.get("stages", {}).get("md-inputs", {})
                 .get("extra", {})) or {}
    except AttributeError:                       # pragma: no cover - defensive
        extra = {}
    if not extra:
        LOG.warning("export: there is no 'md-inputs' data in state.json; "
                    "using the protocol defaults. Run 'molechestra md-inputs' "
                    "first if you want to export the real configuration.")
    if membrane and extra and (not extra.get("membrane") or not all(
            k in extra for k in _F520_KEYS)):
        # F530 (scientific review of F527): the AMBER inputs on disk are not
        # the membrane protocol of F520 (md-inputs ran without --membrane, or
        # before F521/F525: 9 A, generic heating, lipids held). Exporting the
        # current protocol would give another protocol than AMBER's while the
        # README says "as md-inputs writes it"; reproducing the old one would
        # export the 0.5 ps ramp F521 rejected. Fail early instead.
        why = ("md-inputs ran WITHOUT --membrane on this bilayer"
               if not extra.get("membrane") else
               "md-inputs recorded this bilayer before the membrane protocol "
               "of F520 (F521/F525)")
        raise PreflightError(
            f"[export] {why}: its AMBER inputs use a {md.DEFAULT_CUT:g} A "
            "cutoff and the generic heating, which is not the membrane "
            f"protocol ({md.MEMBRANE_CUT:g} A, {md.MEMBRANE_HEAT_PS:g} ps NVT "
            f"{md.MEMBRANE_HEAT_FROM:g} -> {md.MEMBRANE_HEAT_TO:g} K, rise to "
            "T in eq1, lipids free from mini3). Exporting would run a "
            "different protocol in each engine.\n"
            "  Regenerate the AMBER inputs with 'molechestra md-inputs --membrane "
            "...' and export again.")
    dt = float(extra.get("dt_ps") or md.DEFAULT_DT_PS)
    prod_ns = float(extra.get("prod_ns_real") or extra.get("prod_ns") or md.DEFAULT_PROD_NS)
    eq_stages = list(extra.get("eq_stages") or md.DEFAULT_EQ_STAGES)
    eq_ps = float(extra.get("eq_ps") or md.EQ_PS)
    heat_ps = float(extra.get("heat_ps")
                    or (md.MEMBRANE_HEAT_PS if membrane else md.HEAT_PS))
    eq_steps = round(eq_ps / len(eq_stages) / dt)
    temp = float(extra.get("temp") or md.DEFAULT_TEMP)
    cut = extra.get("cut")
    if cut is None:
        cut = md.MEMBRANE_CUT if membrane else md.DEFAULT_CUT
    if membrane:
        # F521: 0 -> 100 K in a short NVT, then 100 -> T in eq1 (NPT)
        heat_from = extra.get("heat_from_K")
        heat_from = md.MEMBRANE_HEAT_FROM if heat_from is None else heat_from
        heat_to = extra.get("heat_to_K")
        heat_to = md.MEMBRANE_HEAT_TO if heat_to is None else heat_to
        ramp_ps = extra.get("eq1_ramp_ps")
        eq1_ramp = (min(round(md.MEMBRANE_NPT_RAMP_PS / dt), eq_steps)
                    if ramp_ps is None else round(float(ramp_ps) / dt))
        taup = extra.get("taup_md") or md.MEMBRANE_TAUP
    else:
        heat_from, heat_to, eq1_ramp, taup = 100.0, temp, 0, None
    return {
        "temp": temp,
        "cutoff_nm": float(cut) / 10.0,
        # F525/F532: the minimisations use DEFAULT_CUT in every system, the
        # same constant md-inputs formats into mini.in.tmpl
        "min_cutoff_nm": md.DEFAULT_CUT / 10.0,
        "heat_from": float(heat_from),
        "heat_to": float(heat_to),
        "eq1_ramp_steps": int(eq1_ramp),
        "taup": taup,
        "dt_ps": dt,
        "gamma_ln": float(extra.get("gamma_ln") or md.DEFAULT_GAMMA_LN),
        "thermostat": extra.get("thermostat") or md.DEFAULT_THERMOSTAT,
        "barostat": extra.get("barostat") or md.DEFAULT_BAROSTAT,
        "hmr": bool(extra.get("hmr")),
        "prod_ns": prod_ns,
        "prod_steps": round(prod_ns * 1000.0 / dt),
        "heat_steps": round(heat_ps / dt),
        "eq_steps": eq_steps,
        "eq_stages": eq_stages,
        # F566: the unrestrained NPT stage of a bilayer, as md-inputs wrote
        # it (0 = none: a water system, or md-inputs before F566 / with
        # --membrane-eq-ns 0)
        "membrane_eq_steps": (
            round(float(extra.get("membrane_eq_ps") or 0.0) / dt)
            if membrane and extra.get("membrane_eq_stage") else 0),
        "membrane_eq_freq_steps": (
            max(1, round(float(extra.get("membrane_eq_freq_ps")
                               or md.MEMBRANE_EQ_FREQ_PS) / dt))
            if membrane and extra.get("membrane_eq_stage") else 0),
        "replicas": int(extra.get("replicas") or md.DEFAULT_REPLICAS),
        "seeds": list(extra.get("seeds") or md._parse_seeds(
            None, int(extra.get("replicas") or md.DEFAULT_REPLICAS))),
        "ntwx": int(extra.get("ntwx") or 1000),
        "mcbarint": md.MCBARINT,
        # F383: what the AMBER restraintmask holds besides the solute
        "salt_cation": extra.get("salt_cation") or default(
            ctx.args, "salt_cation"),
        "salt_anion": extra.get("salt_anion") or default(
            ctx.args, "salt_anion"),
        "crystal_water_residues": [int(r) for r in
                                   extra.get("crystal_water_residues") or []],
        # F421/F446: ligands of the set that md-inputs left OUT of the
        # restraint (--unrestrained-ligand). The export reproduces the
        # protocol, so it has to leave them free too, or it would be another
        # protocol.
        "unrestrained_ligands": [str(r).upper() for r in
                                 extra.get("unrestrained_ligands") or []],
    }


# --------------------------------------------------------------------------- #
# Barostat of a membrane system (F491)                                         #
# --------------------------------------------------------------------------- #
#: The AMBER side (s11_mdinputs._barostat_block, F483): ntp=3, csurften=3,
#: gamma_ten=0.0, ninterface=2 = x and y coupled, z free, zero surface
#: tension, i.e. a semi-isotropic NPT at 1 bar.
#:
#: OpenMM: `MonteCarloMembraneBarostat` (OpenMM API docs): "a Monte Carlo
#: barostat designed specifically for membrane simulations. It assumes the
#: membrane lies in the XY plane" (packmol-memgen builds it with its normal
#: along z); "The X and Y axes may be treated isotropically, in which case they
#: always scale by the same amount" (XYIsotropic); "The Z axis can be allowed to
#: vary independently of the other axes" (ZFree); surface tension "in bar*nm",
#: 0 = AMBER's gamma_ten=0.0.
#:
#: GROMACS 2026.4, mdp-options: `pcoupltype = semiisotropic` = "Pressure
#: coupling which is isotropic in the x and y direction, but different in the z
#: direction. This can be useful for membrane simulations. Two values each for
#: compressibility and ref-p are required, for x/y and z directions
#: respectively."
LIPID21_DOI = "10.1021/acs.jctc.1c01217"


NTP3_BLOCK = "ntp=3, csurften=3, gamma_ten=0.0, ninterface=2"


def _amber_side(p: dict) -> str:
    """Which AMBER protocol the bilayer export is being compared with
    (scientific review of F491): the one md-inputs ran, the one it would
    write, or an isotropic one that is not what a bilayer needs."""
    ran = p.get("amber_ntp3")
    what = f"`{NTP3_BLOCK}`: x and y coupled, z free, zero surface tension"
    if ran is True:
        return f"AMBER runs it semi-isotropic ({what})"
    if ran is False:
        return ("WARNING: md-inputs recorded ntp=1 (isotropic) for this "
                "bilayer, which is not what a bilayer needs; for a bilayer "
                f"molechestra writes {what}. Regenerate the AMBER inputs with "
                "'molechestra md-inputs --membrane ...' so both engines agree")
    return ("md-inputs has not been run here; for a bilayer it writes "
            f"{what}, with the Berendsen barostat")


def _barostat_caveat(p: dict) -> str:
    """Why the barostat ALGORITHM is an approximation for a bilayer (one
    text, used by the OpenMM script, its README and the log)."""
    if p.get("barostat") == "mc" and p.get("amber_ntp3") is True:
        return ("AMBER ran this bilayer with the Monte Carlo barostat too "
                "(--barostat mc), so the algorithm family matches; note that "
                f"the Lipid21 paper (doi {LIPID21_DOI}) measured that, in "
                "AMBER, Monte Carlo depresses the area per lipid by an average "
                "of 3.78 A^2 against Berendsen.")
    return ("this is an approximation: molechestra's AMBER protocol for a bilayer "
            "uses the Berendsen barostat (barostat=1), as the Lipid21 paper "
            f"(doi {LIPID21_DOI}) recommends after measuring that, in AMBER, "
            "the Monte Carlo barostat depresses the area per lipid by an "
            "average of 3.78 A^2. OpenMM only ships Monte Carlo barostats. "
            "Whether OpenMM's membrane barostat shows the same bias has NOT "
            "been measured by molechestra: compare the area per lipid with an AMBER "
            "run (or with experiment) before trusting it.")


def _cut_note(p: dict) -> str:
    """The cutoff is exported as AMBER runs it. F525: for a bilayer md-inputs
    writes the 10 A of the Lipid21 protocol (`MEMBRANE_CUT =
    membrane.PUBLISHED_CUT`) in heat, eq and md, and keeps 9 A in the
    minimisations; the export does the same (F527). The open item of F393
    (the AMBER inputs did not apply the 10 A) is closed by F525."""
    if not p.get("membrane"):
        return ""
    from .membrane import PUBLISHED_CUT
    md_a = p["cutoff_nm"] * 10
    min_a = p.get("min_cutoff_nm", p["cutoff_nm"]) * 10
    txt = (f"lipid bilayer: {md_a:g} A in heating, equilibration and "
           f"production, {min_a:g} A in the minimisations, as md-inputs "
           f"writes it (F525). The Lipid21 protocol (doi {LIPID21_DOI}) uses "
           f"a {PUBLISHED_CUT:g} A real-space cutoff with the long-range "
           "dispersion correction")
    if abs(md_a - PUBLISHED_CUT) > 1e-9:
        txt += (f"; this export follows the {md_a:g} A md-inputs recorded, "
                f"NOT the {PUBLISHED_CUT:g} A of Lipid21")
    return txt


def _openmm_barostat(p: dict) -> dict:
    """Template replacements for the barostat of the OpenMM script."""
    if not p.get("membrane"):
        return {
            "__BAROSTAT__":
                "system.addForce(mm.MonteCarloBarostat(PRESSURE, TEMP, "
                "MCBARINT))",
            "__BAROSTAT_MSG__": "Monte Carlo barostat",
            "__BARO_CLASS__": "mm.MonteCarloBarostat",
            "__BAROSTAT_NOTE__":
                "* The Monte Carlo barostat exists in both and does the same "
                "thing, but the\n  attempt interval is counted differently.",
        }
    caveat = _barostat_caveat(p)
    note = "\n  ".join(_wrap(
        "* The barostat. This is a lipid bilayer. "
        + _amber_side(p).replace("`", "") + ". Here it is "
        "MonteCarloMembraneBarostat with XYIsotropic + ZFree and zero surface "
        "tension: the semi-isotropic ensemble. As for the algorithm, "
        + caveat, 76))
    return {
        "__BAROSTAT__":
            "system.addForce(mm.MonteCarloMembraneBarostat(\n"
            "        PRESSURE, 0.0 * unit.bar * unit.nanometer, TEMP,\n"
            "        mm.MonteCarloMembraneBarostat.XYIsotropic,\n"
            "        mm.MonteCarloMembraneBarostat.ZFree, MCBARINT))",
        "__BARO_CLASS__": "mm.MonteCarloMembraneBarostat",
        "__BAROSTAT_MSG__":
            "semi-isotropic Monte Carlo membrane barostat (XYIsotropic + "
            "ZFree, zero tension)",
        "__BAROSTAT_NOTE__": note,
    }


#: heating of a soluble system: 100 K -> T in the first 10 % of heat.in (the
#: generic &wt ramp of md-inputs), held at T for the rest. Kept verbatim.
_HEAT_WATER = """\
    # ---- heating: NVT with a 100 -> T ramp ----
    # AMBER does it with nmropt=1 and two &wt blocks: it goes up from 100 K to
    # T in the first 10 % of the stage and then holds. Here it is replicated by
    # moving the integrator temperature in steps.
    k(5.0)
    T_FINAL = TEMP.value_in_unit(unit.kelvin)
    integrator.setTemperature(100.0 * unit.kelvin)
    sim.context.setVelocitiesToTemperature(100.0 * unit.kelvin, seed)
    sim.reporters.append(app.StateDataReporter(
        str(rep / "heat.log"), 500, step=True, temperature=True,
        potentialEnergy=True, density=True, speed=True))

    ramp_steps = max(HEAT_STEPS // 10, 1)
    n_steps = min(20, ramp_steps)
    for j in range(n_steps):
        integrator.setTemperature(
            (100.0 + (T_FINAL - 100.0) * (j + 1) / n_steps) * unit.kelvin)
        sim.step(max(ramp_steps // n_steps, 1))
    integrator.setTemperature(TEMP)
    if HEAT_STEPS > ramp_steps:
        sim.step(HEAT_STEPS - ramp_steps)
    print(f"heating: done (ramp 100 -> {T_FINAL} K in the first 10 %)")

"""

#: F527: heating of a bilayer as md-inputs writes it (F521): a short NVT
#: from HEAT_FROM (tempi) to HEAT_TO over the WHOLE stage, and the rise to T
#: in eq1 under NPT (EQ1_RAMP_STEPS, in the equilibration loop).
_HEAT_MEMBRANE = """\
    # ---- heating: NVT HEAT_FROM -> HEAT_TO (lipid bilayer) ----
    # md-inputs (F521): heat.in is NVT with tempi=HEAT_FROM and one &wt TEMP0
    # ramp HEAT_FROM -> HEAT_TO over the whole stage (Amber tutorial 38,
    # 06_nvt_initial.in); the rise to TEMP happens in eq1, under NPT.
    k(5.0)
    T_FINAL = TEMP.value_in_unit(unit.kelvin)
    if HEAT_FROM > 0:
        sim.context.setVelocitiesToTemperature(HEAT_FROM * unit.kelvin, seed)
    else:                                    # tempi=0: start from rest
        sim.context.setVelocities(
            [mm.Vec3(0.0, 0.0, 0.0)] * system.getNumParticles())
    sim.reporters.append(app.StateDataReporter(
        str(rep / "heat.log"), 500, step=True, temperature=True,
        potentialEnergy=True, density=True, speed=True))
    ramp(sim, integrator, HEAT_FROM, HEAT_TO, HEAT_STEPS)
    print(f"heating: done (NVT ramp {HEAT_FROM} -> {HEAT_TO} K; the rise to "
          f"{T_FINAL} K is in eq1)")

"""


def _wrap(text: str, width: int) -> list[str]:
    import textwrap
    return textwrap.wrap(text, width) or [""]


# --------------------------------------------------------------------------- #
# OpenMM                                                                       #
# --------------------------------------------------------------------------- #
def _openmm_membrane_eq(p: dict) -> str:
    """F566: the unrestrained NPT stage of a bilayer in the OpenMM script
    (md-inputs' eqN+1). Empty for a system without it, so the script of a
    water system does not change."""
    steps = int(p.get("membrane_eq_steps") or 0)
    if not steps:
        return ""
    return (
        "\n\n"
        "    # ---- F566: bilayer equilibration, NPT WITHOUT positional "
        "restraints ----\n"
        "    # (md-inputs' last eq stage; Amber tutorial 38, 08_npt_pbceq.in)\n"
        "    k(0.0)\n"
        f"    sim.step({steps})\n"
        f"    print(\"bilayer equilibration ({steps} steps, no restraints): "
        "done\")")


def _openmm(out: Path, prmtop: Path, inpcrd: Path, p: dict) -> list[Path]:
    tmpl = (TEMPLATES / "openmm_md.py.tmpl").read_text(encoding="utf-8")
    replacements = {
        "__PRMTOP__": prmtop.name,
        "__INPCRD__": inpcrd.name,
        "__TEMP__": repr(p["temp"]),
        "__DT__": repr(p["dt_ps"]),
        "__GAMMA__": repr(p["gamma_ln"]),
        "__MIN_CUTOFF__": repr(p.get("min_cutoff_nm", p["cutoff_nm"])),
        "__CUTOFF__": repr(p["cutoff_nm"]),
        "__MCBARINT__": str(p["mcbarint"]),
        "__HEAT_STEPS__": str(p["heat_steps"]),
        "__HEAT_FROM__": repr(float(p.get("heat_from", 100.0))),
        "__HEAT_TO__": repr(float(p.get("heat_to", p["temp"]))),
        "__EQ1_RAMP_STEPS__": str(int(p.get("eq1_ramp_steps") or 0)),
        "__RAMP_CHUNKS__": str(_RAMP_CHUNKS),
        "__HEAT_BLOCK__": (_HEAT_MEMBRANE if p.get("membrane")
                           else _HEAT_WATER),
        "__EQ_STEPS__": str(p["eq_steps"]),
        "__EQ_PESOS__": repr([float(w) for w in p["eq_stages"]]),
        "__PROD_STEPS__": str(p["prod_steps"]),
        "__NTWX__": str(p["ntwx"]),
        "__SEEDS__": repr([int(s) for s in p["seeds"]]),
        "__HMR__": "True" if p["hmr"] else "False",
        "__MEMB_EQ_BLOCK__": _openmm_membrane_eq(p),
    }
    replacements.update(_openmm_barostat(p))
    # F383: the restrained atoms, evaluated from the prmtop with the SAME
    # rule as the AMBER restraintmask (solute + O of the crystal waters)
    from .s11_mdinputs import (MINI_LIPIDS_FREE, MINI_WEIGHTS,
                               restrained_atoms, restraint_mask)
    cation, anion = p["salt_cation"], p["salt_anion"]
    xtal = p["crystal_water_residues"]
    free = p.get("unrestrained_ligands") or []
    # F527: in a bilayer the lipids leave the restraint from mini3 on (F511);
    # they get a force of their own, switched on only in mini1/mini2
    lipids = p.get("lipids") or []
    replacements["__MASK__"] = restraint_mask(cation, anion, xtal, free=free,
                                              lipids=lipids)
    held = restrained_atoms(prmtop, cation, anion, xtal, free=free)
    solute = restrained_atoms(prmtop, cation, anion, xtal, free=free,
                              lipids=lipids)
    replacements["__RESTRAINED__"] = repr(_index_ranges(solute))
    replacements["__LIPID_RANGES__"] = repr(
        _index_ranges(sorted(set(held) - set(solute))))
    replacements["__MINI_STAGES__"] = repr(
        [(float(w), bool(lipids) and n not in MINI_LIPIDS_FREE)
         for n, w in MINI_WEIGHTS])
    txt = tmpl
    for k, v in replacements.items():
        txt = txt.replace(k, v)
    script = out / "run_md.py"
    script.write_text(txt, encoding="utf-8", newline="\n")

    # the prmtop/inpcrd are copied alongside so that the folder is self-contained
    copies = _copy(out, [prmtop, inpcrd])

    if p["thermostat"] != "langevin":
        LOG.warning("export: the protocol uses the '%s' thermostat, but the "
                    "OpenMM script comes out with Langevin: it is the "
                    "reasonable equivalent. Berendsen does not sample the "
                    "canonical ensemble and OpenMM does not ship it.",
                    p["thermostat"])

    if p.get("membrane"):
        LOG.warning("export: lipid bilayer -> OpenMM MonteCarloMembraneBarostat "
                    "(XYIsotropic + ZFree, zero tension), the semi-isotropic "
                    "ensemble of AMBER's ntp=3. As for the algorithm, %s",
                    _barostat_caveat(p))

    readme = _readme_openmm(out, prmtop, inpcrd, p)
    LOG.info("export: OpenMM script in %s. It is run with 'python run_md.py "
             "--rep 1' (one replica at a time, each with its own seed).",
             script)
    return [script, readme] + copies


def _index_ranges(indices) -> list[tuple[int, int]]:
    """[0, 1, 2, 9] -> [(0, 2), (9, 9)] (inclusive)."""
    out: list[list[int]] = []
    for i in sorted(indices):
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [(a, b) for a, b in out]


def _warn_gromacs_crystal_waters(p: dict) -> None:
    """F384: GROMACS position restraints go per moleculetype, and the kept
    crystal waters share the water moleculetype with the box: their O cannot
    be held alone as the AMBER restraintmask does (F383). Say it."""
    xtal = p.get("crystal_water_residues") or []
    if not xtal:
        return
    LOG.warning(
        "export: the O of the %d kept crystal water(s) are restrained in the "
        "AMBER protocol (mini, heat and eq with weight > 0; F383) but are NOT "
        "restrained in this GROMACS export: they share the water "
        "moleculetype with the box and [ position_restraints ] would hold "
        "every water. To reproduce the AMBER protocol, give them a "
        "moleculetype of their own by hand (prmtop residues %s).",
        len(xtal), ", ".join(str(r) for r in xtal))


#: how many steps of the target temperature the OpenMM script uses for a
#: ramp (a property of the script, not of the protocol: AMBER moves TEMP0
#: every step)
_RAMP_CHUNKS = 20


def _heat_line(p: dict) -> str:
    """The heating, as md-inputs writes it (F521 for a bilayer)."""
    ps = p["heat_steps"] * p["dt_ps"]
    if not p.get("membrane"):
        return (f"- heating {ps:g} ps NVT, 100 -> {p['temp']:g} K in the first "
                "10 %, restraints 5 kcal/mol A^2")
    ramp_ps = (p.get("eq1_ramp_steps") or 0) * p["dt_ps"]
    return (f"- heating {ps:g} ps NVT, {p['heat_from']:g} -> {p['heat_to']:g} K "
            f"over the whole stage (starting from rest if {p['heat_from']:g} "
            f"= 0), restraints 5 kcal/mol A^2; the rise {p['heat_to']:g} -> "
            f"{p['temp']:g} K goes in eq1 under NPT, over {ramp_ps:g} ps "
            "(md-inputs, F521: Amber tutorial 38, 06/07)")


def _lipid_line(p: dict) -> str:
    if not p.get("lipids"):
        return _membrane_eq_line(p)
    return ("; the lipids are restrained only in the first two "
            "minimisations and are free from the third one on, as in "
            "md-inputs (F511, after Amber tutorial 38)"
            + _membrane_eq_line(p))


def _plateau_note(p: dict) -> str:
    """F605: the exported scripts do not check whether the area of the
    bilayer reached a plateau; `molechestra analyze` does (F567), on a NetCDF
    trajectory with its box, and recognises the bilayer from the prmtop
    when the folder has no md-inputs record."""
    if not p.get("membrane"):
        return ""
    return ("\n   For a bilayer, `molechestra analyze` on the converted trajectory "
            "(keep the box) also runs the plateau check of the xy area of the "
            "box (F567). Nothing in these scripts checks it: an area per "
            "lipid from a run that was not checked is not an equilibrium "
            "value.")


def _membrane_eq_line(p: dict) -> str:
    """F566: the README names the unrestrained NPT stage of a bilayer."""
    steps = int(p.get("membrane_eq_steps") or 0)
    if not steps:
        return ""
    return (f"; then {steps * p['dt_ps'] / 1000.0:g} ns of NPT WITHOUT "
            "positional restraints (the last eq stage of md-inputs, F566, "
            "Amber tutorial 38 08_npt_pbceq.in)")


def _openmm_membrane_items(p: dict) -> str:
    """F527: what of the membrane protocol has no direct OpenMM equivalent."""
    if not p.get("membrane"):
        return ""
    from .s11_mdinputs import MEMBRANE_SKINNB
    return f"""
6. **`skinnb`.** md-inputs writes `skinnb={MEMBRANE_SKINNB:g}` in the `&ewald` of
   the MD stages of a bilayer (F521): it is the pair-list buffer of pmemd, so
   that the GPU code does not halt when the box changes size. It does not
   change the model. OpenMM's `NonbondedForce` has no pair-list buffer
   parameter (OpenMM API: only the cutoff, the switching distance, the Ewald
   tolerance and the dispersion correction): it manages the list itself.
7. **The cutoff changes between stages** as in AMBER ({p.get('min_cutoff_nm', p['cutoff_nm']) * 10:g} A in
   the minimisations, {p['cutoff_nm'] * 10:g} A afterwards): the script calls
   `setCutoffDistance` and `Context.reinitialize(preserveState=True)` once,
   after the minimisations."""


def _readme_openmm(out: Path, prmtop: Path, inpcrd: Path, p: dict) -> Path:
    if p.get("membrane"):
        baro_line = ("**semi-isotropic** Monte Carlo membrane barostat at 1 bar "
                     "(`MonteCarloMembraneBarostat`, XYIsotropic + ZFree, zero "
                     "surface tension): this is a lipid bilayer")
        baro_item = ("**The barostat of the bilayer.** " + _amber_side(p)
                     + ". `MonteCarloMembraneBarostat` with XYIsotropic + "
                     "ZFree and zero tension is the semi-isotropic ensemble. "
                     "As for the algorithm, " + _barostat_caveat(p))
    else:
        baro_line = "Monte Carlo barostat at 1 bar"
        baro_item = ("**The Monte Carlo barostat** exists in both and does the "
                     "same thing, but it counts the attempt interval "
                     "differently.")
    txt = f"""# Export to OpenMM

Generated by `molechestra export --format openmm`.

```bash
conda install -c conda-forge openmm     # if you do not have it
python run_md.py --rep 1                # and then --rep 2, --rep 3
```

## What is here

| file | what it is |
|---|---|
| `run_md.py` | the full protocol: minimisation, heating, stepwise equilibration and production |
| `{prmtop.name}` / `{inpcrd.name}` | the SAME AMBER files; OpenMM reads them directly, without conversion |

## The protocol it reproduces

- T = {p['temp']} K, dt = {p['dt_ps']} ps{' (with HMR: the masses already come repartitioned in the prmtop)' if p['hmr'] else ''}
- Langevin with friction {p['gamma_ln']} ps^-1, {baro_line}
- {p['cutoff_nm'] * 10:.0f} A cutoff with PME and dispersion correction{' (' + _cut_note(p) + ')' if p.get('membrane') else ''}
- SHAKE on the H (`constraints=HBonds`)
{_heat_line(p)}
- equilibration in {len(p['eq_stages'])} stages, restraints {' -> '.join(str(w) for w in p['eq_stages'])} kcal/mol A^2{_lipid_line(p)}
- production {p['prod_ns']} ns per replica, {p['replicas']} replicas, seeds {p['seeds']}

## What is NOT identical to AMBER

This reproduces the **protocol**, not the **run**. Do not compare trajectories
frame by frame or energies in the last digit:

1. **The integrator is another one.** `LangevinMiddleIntegrator` (BAOAB) is not
   AMBER's `ntt=3`. Both sample the canonical ensemble at the same temperature;
   the trajectories diverge from the first step.
2. **The PME tolerance** differs by default between the two engines.
3. {baro_item}
4. The trajectory comes out in **DCD**, not in NetCDF. `cpptraj` and MDAnalysis
   read it with the same prmtop; `molechestra analyze` expects `.nc`, so if you are
   going to analyse it with molechestra convert it first:
   `cpptraj -p {prmtop.name} -y rep1/md.dcd -x rep1/md.nc`{_plateau_note(p)}
5. **The temperature ramps** go in {_RAMP_CHUNKS} steps of the target
   temperature (AMBER's `&wt TEMP0` moves it every step).{_openmm_membrane_items(p)}

If you publish results from both engines, declare both.
"""
    dst = out / "README.md"
    dst.write_text(txt, encoding="utf-8", newline="\n")
    return dst


# --------------------------------------------------------------------------- #
# GROMACS                                                                      #
# --------------------------------------------------------------------------- #
def _no_c4_for_gromacs(prmtop: Path) -> None:
    """GROMACS does not represent the C4 of the 12-6-4, and ParmEd drops it
    without warning when writing the .top (there is nothing about CCOEF in
    parmed/gromacs): it stops here (F105). OpenMM does read it
    (amber_file_parser, has_1264)."""
    from .s09_tleap import has_c4
    if has_c4(prmtop):
        raise PreflightError(
            f"[export] {prmtop.name} uses the 12-6-4 (it carries "
            "LENNARD_JONES_CCOEF) and GROMACS cannot represent the C4 term: "
            "the .top would come out with another ion model without warning.\n"
            "  Export to OpenMM (it supports it), or build the system with "
            "--ion-model 126 (the default) if you need it in GROMACS.")


def _gromacs(out: Path, prmtop: Path, inpcrd: Path, p: dict) -> list[Path]:
    _warn_gromacs_crystal_waters(p)
    try:
        import parmed
    except ImportError:
        raise PreflightError(
            "[export] ParmEd is missing, and it is what converts the system "
            "from AMBER to GROMACS.\n"
            "  It comes with AmberTools: activate the env ('conda activate "
            "molechestra').")

    _no_c4_for_gromacs(prmtop)
    LOG.info("export: converting with ParmEd (it can take a while on a big "
             "system)...")
    try:
        system = parmed.load_file(str(prmtop), xyz=str(inpcrd))
    except Exception as e:  # noqa: BLE001
        raise StageError(f"[export] ParmEd could not read the system: {e}")

    top = out / "topol.top"
    gro = out / "conf.gro"
    try:
        system.save(str(top), overwrite=True)
        system.save(str(gro), overwrite=True)
    except Exception as e:  # noqa: BLE001
        raise StageError(f"[export] ParmEd could not write the system: {e}")
    LOG.info("export: %s and %s written (%d atoms)", top.name, gro.name,
             len(system.atoms))

    written = [top, gro]
    from .s11_mdinputs import MINI_WEIGHTS
    weights = sorted({float(w) for w in p["eq_stages"] if w > 0}
                     | {float(w) for _, w in MINI_WEIGHTS}, reverse=True)
    written += _restraints(out, top, system, weights,
                           p.get("unrestrained_ligands") or [],
                           lipids=p.get("lipids") or [])

    # ---- .mdp ----
    written += _mdps(out, p, weights)
    written.append(_run_sh(out, p, weights))
    written.append(_readme_gromacs(out, p, weights, len(system.atoms)))
    return written


#: resnames that are never restrained: the same exclusion as AMBER's
#: `restraint_mask` ('!:WAT,<cation>,<anion>'). F363: it has to be the whole
#: `BULK_SOLVENT`; with only Na+/Cl-/K+ a --salt-cation Li+ / --salt-anion Br-
#: system got its salt ions position-restrained in GROMACS.
SOLVENT = BULK_SOLVENT


def _split_lipid_atoms(atom_resnames, lipids) -> tuple[list[int], list[int]]:
    """F531: the LOCAL (1-based) atoms of a moleculetype that belong to
    Lipid21 residues, and the rest. AMBER frees the lipids BY RESIDUE
    (restraint_mask adds the Lipid21 names to the exclusion), so a molecule
    that mixes Lipid21 residues with others (a PIP2 of lipid_ext: a P2E/P2F
    head outside lipid21.lib bonded to Lipid21 tails) keeps the head held in
    every stage and frees the tails from mini3 on. The same rule as
    `restrained_atoms(..., lipids=)`, per atom."""
    lipids = set(lipids or ())
    lip, other = [], []
    for i, rn in enumerate(atom_resnames, 1):
        (lip if rn in lipids else other).append(i)
    return lip, other


def _lipid_weights() -> list[float]:
    """F527: the minimisation weights in which md-inputs still holds the
    lipids (F511: `MINI_WEIGHTS` minus `MINI_LIPIDS_FREE`)."""
    from .s11_mdinputs import MINI_LIPIDS_FREE, MINI_WEIGHTS
    return [float(w) for n, w in MINI_WEIGHTS if n not in MINI_LIPIDS_FREE]


def _restraints(out: Path, top: Path, system, weights: list[float],
                free=(), lipids=()) -> list[Path]:
    """One restraint .itp per solute molecule and per weight, plus the
    #include lines.

    Two things that have to be done right or the equilibration runs without
    restraints and nobody notices:

    1. The indices of `[ position_restraints ]` are **local to each
       moleculetype**, not global. A system like ours is split into several
       molecules (protein, cofactor, ligand, ions, water), so numbering 1..N
       over the whole system would point at the wrong atoms. `Structure.split()`
       is used, which returns the molecules in the SAME order ParmEd writes
       them in the topol.top.
    2. The `#include` goes INSIDE the moleculetype it belongs to. It is
       inserted here and not by hand: the topol.top of a solvated system has
       tens of thousands of lines and editing it by eye is where it breaks."""
    # F421/F446: a ligand left out of the AMBER restraintmask
    # (--unrestrained-ligand) is its own moleculetype here, so it is skipped
    # the same way the solvent is: the export has to reproduce the protocol.
    never = SOLVENT | {str(r).upper() for r in (free or ())}
    lipid_w = _lipid_weights()
    parts = system.split()
    written: list[Path] = []
    blocks: dict[int, str] = {}       # moleculetype index -> text to insert
    n_restr = 0

    for k, (sub, _instances) in enumerate(parts):
        resnames = {r.name for r in sub.residues}
        if resnames <= never:
            continue        # water, ions or an --unrestrained-ligand one
        mol_label = min(resnames) if len(resnames) <= 2 else f"mol{k + 1}"
        # F527/F511: the lipid atoms are held only in mini1/mini2, under a
        # define of their own (POSRES_LIP_<w>) that only those .mdp switch
        # on. F531: split PER ATOM (by residue, as AMBER's restraint_mask), so
        # a molecule mixing Lipid21 residues with others keeps the rest held.
        if lipids:
            lip, other = _split_lipid_atoms(
                [a.residue.name for a in sub.atoms], lipids)
        else:                       # a soluble system: everything as before
            lip, other = [], list(range(1, len(sub.atoms) + 1))
        pieces = []
        groups = [("POSRES_", "", other, weights),
                  ("POSRES_LIP_", "lip_", lip, lipid_w)]
        for prefix, tag, idx, ws in groups:
            if not idx:
                continue
            for w in ws:
                kc = w * KCAL_A2_A_KJ_NM2
                itp = out / f"posre_{mol_label}_{tag}{_label(w)}.itp"
                lines = [
                    (f"; positional restraints of '{mol_label}' "
                     f"({len(idx)} of {len(sub.atoms)} atoms"
                     + (", Lipid21 residues" if tag else "") + ")"),
                    f"; {w} kcal/(mol A^2) = {kc:.1f} kJ/(mol nm^2)",
                    "; the indices are LOCAL to this moleculetype",
                    "[ position_restraints ]",
                    ";  i funct       fcx       fcy       fcz"]
                lines += [f"{i:6d}     1 {kc:9.1f} {kc:9.1f} {kc:9.1f}"
                          for i in idx]
                itp.write_text("\n".join(lines) + "\n", encoding="utf-8",
                               newline="\n")
                written.append(itp)
                pieces.append(f'#ifdef {prefix}{_label(w).upper()}\n'
                              f'#include "{itp.name}"\n#endif')
        blocks[k] = "\n".join(pieces)
        n_restr += len(sub.atoms)

    _insert_includes(top, blocks)
    LOG.info("export: restraints for %d solute molecule(s) (%d atoms) x "
             "%d weights; the #include lines are already in place in %s",
             len(blocks), n_restr, len(weights), top.name)
    return written


def _insert_includes(top: Path, blocks: dict[int, str]) -> None:
    """Puts each #include block at the end of its `[ moleculetype ]`.

    The order of the moleculetypes in the topol.top is the same as that of
    `Structure.split()`, which is how ParmEd writes it."""
    if not blocks:
        return
    lines = top.read_text(encoding="utf-8").splitlines()
    # where each moleculetype starts, and where the last one ends
    starts = [i for i, ln in enumerate(lines)
              if ln.strip().startswith("[ moleculetype ]")]
    end_all = next((i for i, ln in enumerate(lines)
                    if ln.strip().startswith("[ system ]")), len(lines))
    out, k = [], 0
    for i, ln in enumerate(lines):
        # before opening the next moleculetype (or the [ system ] section),
        # close the previous one with its block
        if (i in starts or i == end_all) and k - 1 in blocks:
            out.append("")
            out.append("; --- positional restraints (molechestra) ---")
            out.append(blocks[k - 1])
            out.append("")
        if i in starts:
            k += 1
        out.append(ln)
    if k - 1 in blocks and end_all >= len(lines):
        out.append(blocks[k - 1])
    top.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")


def _label(w: float) -> str:
    """5.0 -> '5', 0.5 -> '0p5' (so that it works as a file name)."""
    s = f"{w:g}".replace(".", "p")
    return s


def _mdp(lines: dict) -> str:
    """A readable .mdp. The keys that start with ';' are comments and do not
    count towards the column width (if they did, a long comment would push
    every '=' to the right-hand edge)."""
    keys = [k for k in lines if not k.startswith(";")]
    width = max((len(k) for k in keys), default=1)
    return "\n".join(
        k if k.startswith(";") else f"{k:<{width}} = {v}"
        for k, v in lines.items()) + "\n"


def _base_mdp(p: dict, minimisation: bool = False) -> dict:
    """What is common to every .mdp, with the equivalences commented.

    F527: the cutoff of each stage is the one md-inputs writes in it (F525:
    a bilayer uses 10 A in heat/eq/md and 9 A in the minimisations)."""
    cut = (p.get("min_cutoff_nm", p["cutoff_nm"]) if minimisation
           else p["cutoff_nm"])
    return {
        f"; --- cutoff and electrostatics (AMBER: cut={cut * 10:g}, PME) ---": "",
        "cutoff-scheme": "Verlet",
        "coulombtype": "PME",
        "rcoulomb": f"{cut}",
        "rvdw": f"{cut}",
        "vdwtype": "Cut-off",
        # F148. By default GROMACS SHIFTS the potentials so that they are zero
        # at the cutoff (vdw-modifier / coulomb-modifier = Potential-shift).
        # The manual (mdp-options, GROMACS 2026.4) says of 'None': "Use an
        # unmodified Van der Waals potential. This can be useful when comparing
        # energies with those computed with other software", and of
        # 'Potential-shift': "Note that this does not affect the forces or the
        # sampling". That is, setting it to 'none' does NOT change the dynamics
        # and leaves the potential energy on the same reference as AMBER, which
        # cuts without shifting. Both keys are explicit so that they do not
        # depend on the default of the GROMACS version.
        "; energy on the same reference as AMBER (it does not change the forces)": "",
        "vdw-modifier": "none",
        "coulomb-modifier": "none",
        # AMBER ALWAYS applies the analytic long-range dispersion correction;
        # GROMACS does not, unless it is asked to. Without this line the
        # pressure and the density come out different.
        "DispCorr": "EnerPres",
        "; --- constraints (AMBER: ntc=2, ntf=2 = SHAKE on the H) ---": "",
        "constraints": "h-bonds",
        "constraint-algorithm": "lincs",
        "lincs-iter": "1",
        "lincs-order": "4",
    }


def _pcoupl(p: dict) -> dict:
    """Pressure coupling of the NPT .mdp (equilibration and production).

    C-rescale in both cases: GROMACS 2026.4 mdp-options describes it as
    "Exponential relaxation pressure coupling with time constant tau-p,
    including a stochastic term to enforce correct volume fluctuations ... It
    can be used for both equilibration and production", while of Berendsen it
    says "This barostat does not yield a correct thermodynamic ensemble; it is
    only included to be able to reproduce previous runs, we strongly recommend
    against using it for new simulations". So C-rescale is also the closest
    honest match for a bilayer that AMBER runs with Berendsen: the same
    exponential relaxation plus the noise term.

    F491: a bilayer goes `semiisotropic` (AMBER ntp=3 + csurften=3 +
    gamma_ten=0.0 = x-y coupled, z free, lateral pressure = normal pressure),
    with the two values per key that pcoupltype asks for (x/y and z). The
    reference pressure and the compressibility are the same ones as the
    isotropic case, repeated for each direction.

    The numbers: ref-p 1.0 bar = AMBER's pres0 default; compressibility
    4.5e-5 bar^-1 = mdp-options: "For water at 1 atm and 300 K the
    compressibility is 4.5e-5 bar-1" (AMBER uses comp=44.6e-6). tau-p 1.0 ps
    is NOT AMBER's Berendsen taup (BERENDSEN_TAU: 0.2 ps eq, 5.0 ps md): it
    changes how fast the box relaxes, not the ensemble C-rescale samples. It
    is declared in the README instead of copied, because a 0.2 ps tau-p has
    not been checked against grompp's tau-p / (nstpcouple * dt) warnings, and
    run_gromacs.sh stops on any warning."""
    if p.get("membrane"):
        # F527: tau-p = the Berendsen taup md-inputs writes for a bilayer
        # (F521, MEMBRANE_TAUP)
        from .s11_mdinputs import MEMBRANE_TAUP
        return {"pcoupl": "C-rescale", "pcoupltype": "semiisotropic",
                "tau-p": f"{float(p.get('taup') or MEMBRANE_TAUP)}",
                "ref-p": "1.0 1.0",
                "compressibility": "4.5e-5 4.5e-5"}
    return {"pcoupl": "C-rescale", "pcoupltype": "isotropic",
            "tau-p": "1.0", "ref-p": "1.0", "compressibility": "4.5e-5"}


def _annealing(why: str, times: list[float], temps: list[float]) -> dict:
    """F527: a linear TEMP0 ramp of AMBER (&wt type='TEMP0') as GROMACS
    simulated annealing. mdp-options (GROMACS 2026.4): annealing = single "A
    single sequence of annealing points"; the reference manual: annealing
    works "by changing the current reference temperature for each group in
    the temperature coupling", and after the last point it holds the last
    temperature. With integrator = sd the update of the reference temperature
    also refreshes the SD constants (GROMACS source, mdlib/coupling.cpp,
    update_annealing_target_temp -> update_temperature_constants). The times
    count from the tinit of the .mdp (0): grompp -t takes coordinates and
    velocities from the .cpt, not the time (gmxpreprocess/grompp.cpp,
    cont_status, only logs ir->init_t)."""
    return {f"; {why}": "",
            "annealing": "single",
            "annealing-npoints": f"{len(times)}",
            "annealing-time": " ".join(f"{t:g}" for t in times),
            "annealing-temp": " ".join(f"{t:g}" for t in temps)}


def _membrane_heat(p: dict) -> dict:
    """F527: heat.mdp of a bilayer as md-inputs' heat.in (F521): NVT from
    heat_from (tempi) to heat_to over the whole stage. tempi=0 = start from
    rest: gen-vel = no, and the velocities of min_*.gro (none: EM writes no
    velocities) are zero (grompp.cpp, new_status: "all components in v are
    set to zero when no v is present in confin")."""
    ps = p["heat_steps"] * p["dt_ps"]
    d = {"ref-t": f"{p['heat_to']:g}"}
    if p["heat_from"] > 0:
        d.update({"gen-vel": "yes", "gen-temp": f"{p['heat_from']:g}"})
    else:
        d["gen-vel"] = "no"
    d.update(_annealing(
        f"NVT {p['heat_from']:g} -> {p['heat_to']:g} K over the whole stage, "
        "as md-inputs' heat.in of a bilayer (F521)", [0.0, ps],
        [p["heat_from"], p["heat_to"]]))
    return d


def _mdps(out: Path, p: dict, weights: list[float]) -> list[Path]:
    dt = p["dt_ps"]
    temp = p["temp"]
    # sd = stochastic dynamics = Langevin. tau-t is the INVERSE of gamma_ln:
    # AMBER asks for the collision frequency (ps^-1) and GROMACS for the time
    # (ps).
    tau_t = 1.0 / p["gamma_ln"] if p["gamma_ln"] else 1.0
    written = []

    # minimisation, three stages like mini1/2/3
    from .s11_mdinputs import MINI_WEIGHTS
    lipid_w = _lipid_weights() if p.get("membrane") else []
    for _, w in MINI_WEIGHTS:
        define = f"-DPOSRES_{_label(w).upper()}"
        if w in lipid_w:
            # F527/F511: mini1/mini2 of a bilayer hold the lipids too
            define += f" -DPOSRES_LIP_{_label(w).upper()}"
        d = {"; minimisation with restraints " + f"{w} kcal/mol A^2": "",
             "define": define,
             "integrator": "steep", "emtol": "100.0", "emstep": "0.01",
             "nsteps": "2500", "nstlog": "50"}
        d.update(_base_mdp(p, minimisation=True))
        dst = out / f"min_{_label(w)}.mdp"
        dst.write_text(_mdp(d), encoding="utf-8", newline="\n")
        written.append(dst)

    # heating: NVT with generated velocities
    d = {"; NVT heating (AMBER: heat.in)": "",
         "define": "-DPOSRES_5",
         "integrator": "sd", "dt": f"{dt}", "nsteps": f"{p['heat_steps']}",
         "nstlog": "500", "nstenergy": "500",
         "tc-grps": "System", "tau-t": f"{tau_t}", "ref-t": f"{temp}",
         "tcoupl": "no",          # the sd integrator already thermostats
         "pcoupl": "no",
         "gen-vel": "yes", "gen-temp": f"{temp}", "gen-seed": "-1",
         "continuation": "no"}
    if p.get("membrane"):
        d.update(_membrane_heat(p))
        if d["gen-vel"] == "no":
            d.pop("gen-temp")
            d.pop("gen-seed")
    d.update(_base_mdp(p))
    dst = out / "heat.mdp"
    dst.write_text(_mdp(d), encoding="utf-8", newline="\n")
    written.append(dst)

    # stepwise equilibration, NPT
    for i, w in enumerate(p["eq_stages"], 1):
        d = {f"; equilibration {i}/{len(p['eq_stages'])} NPT "
             f"(restraints {w} kcal/mol A^2)": ""}
        if w > 0:
            d["define"] = f"-DPOSRES_{_label(float(w)).upper()}"
            # F513. NPT + absolute position restraints is a grompp WARNING
            # ("Use the refcoord_scaling option", measured with GROMACS
            # 2026.3) and run_gromacs.sh has no -maxwarn: eq1 never started.
            # 'all' (mdp-options: "The reference coordinates are scaled with
            # the scaling matrix of the pressure coupling"). pmemd scales the
            # restraint references by the centre of mass of EACH molecule
            # (pbc.F90 pressure_scale_restraint_crds, CPU path); GROMACS has
            # no per-molecule option. 'com' uses ONE centre of mass for every
            # restrained molecule, and on a bilayer (hundreds of restrained
            # lipids filling the box) it blew up eq1 in 2 of 2 runs (x-y
            # scaling 0.97 -> 1.11 -> 0.73 in 120 steps), while 'all' ran
            # 20 ps stable (GROMACS 2026.3, the GPU station, 66511 atoms). And
            # mdp-options warns "the virial and pressure might be ill
            # defined" for 'no' and 'com', not for 'all'.
            d["refcoord-scaling"] = "all"
        d.update({
            "integrator": "sd", "dt": f"{dt}", "nsteps": f"{p['eq_steps']}",
            "nstlog": "500", "nstenergy": "500",
            "tc-grps": "System", "tau-t": f"{tau_t}", "ref-t": f"{temp}",
            "tcoupl": "no",
            # C-rescale is the only GROMACS barostat that samples the correct
            # NPT ensemble, which is what AMBER's Monte Carlo one does.
            # Parrinello-Rahman does not do it during the equilibration.
            **_pcoupl(p),
            "gen-vel": "no", "continuation": "yes"})
        if i == 1 and p.get("membrane") and p.get("eq1_ramp_steps"):
            d.update(_annealing(
                "eq1: rise to T under NPT, as md-inputs' &wt TEMP0 in eq1 "
                "(F521)", [0.0, p["eq1_ramp_steps"] * dt],
                [p["heat_to"], temp]))
        d.update(_base_mdp(p))
        dst = out / f"eq{i}.mdp"
        dst.write_text(_mdp(d), encoding="utf-8", newline="\n")
        written.append(dst)

    # F566: the unrestrained NPT stage of a bilayer (md-inputs' eqN+1)
    if p.get("membrane_eq_steps"):
        n = len(p["eq_stages"]) + 1
        freq = str(p.get("membrane_eq_freq_steps") or 500)
        d = {f"; equilibration {n}/{n} NPT: bilayer, no restraints "
             "(F566, Amber tutorial 38 08_npt_pbceq.in)": "",
             "integrator": "sd", "dt": f"{dt}",
             "nsteps": f"{p['membrane_eq_steps']}",
             "nstlog": freq, "nstenergy": freq,
             "tc-grps": "System", "tau-t": f"{tau_t}", "ref-t": f"{temp}",
             "tcoupl": "no",
             **_pcoupl(p),
             "gen-vel": "no", "continuation": "yes"}
        d.update(_base_mdp(p))
        dst = out / f"eq{n}.mdp"
        dst.write_text(_mdp(d), encoding="utf-8", newline="\n")
        written.append(dst)

    # production
    d = {"; NPT production without restraints": "",
         "integrator": "sd", "dt": f"{dt}", "nsteps": f"{p['prod_steps']}",
         "nstlog": f"{p['ntwx']}", "nstenergy": f"{p['ntwx']}",
         "nstxout-compressed": f"{p['ntwx']}", "compressed-x-precision": "1000",
         "tc-grps": "System", "tau-t": f"{tau_t}", "ref-t": f"{temp}",
         "tcoupl": "no",
         **_pcoupl(p),
         "gen-vel": "no", "continuation": "yes",
         "comm-mode": "Linear", "nstcomm": "100"}
    d.update(_base_mdp(p))
    dst = out / "md.mdp"
    dst.write_text(_mdp(d), encoding="utf-8", newline="\n")
    written.append(dst)
    return written


def _run_sh(out: Path, p: dict, weights: list[float]) -> Path:
    steps = ["#!/usr/bin/env bash",
             "# molechestra protocol in GROMACS (generated by 'molechestra export').",
             "set -euo pipefail",
             'REP="${1:-1}"',
             'mkdir -p "rep$REP"; cd "rep$REP"',
             'T=..', ""]
    prev = "$T/conf.gro"
    from .s11_mdinputs import MINI_WEIGHTS
    for _, w in MINI_WEIGHTS:
        e = _label(w)
        steps.append(
            f'gmx grompp -f $T/min_{e}.mdp -c {prev} -r $T/conf.gro '
            f'-p $T/topol.top -o min_{e}.tpr')
        steps.append(f"gmx mdrun -deffnm min_{e}")
        prev = f"min_{e}.gro"
    steps.append("")
    steps.append(f'gmx grompp -f $T/heat.mdp -c {prev} -r $T/conf.gro '
                 f'-p $T/topol.top -o heat.tpr')
    steps.append("gmx mdrun -deffnm heat")
    prev = "heat.gro"
    n_eq = len(p["eq_stages"]) + (1 if p.get("membrane_eq_steps") else 0)
    for i in range(1, n_eq + 1):
        steps.append(f'gmx grompp -f $T/eq{i}.mdp -c {prev} -r $T/conf.gro '
                     f'-t {prev.replace(".gro", ".cpt")} '
                     f'-p $T/topol.top -o eq{i}.tpr')
        steps.append(f"gmx mdrun -deffnm eq{i}")
        prev = f"eq{i}.gro"
    steps.append("")
    steps.append(f'gmx grompp -f $T/md.mdp -c {prev} '
                 f'-t {prev.replace(".gro", ".cpt")} '
                 f'-p $T/topol.top -o md.tpr')
    steps.append("gmx mdrun -deffnm md")
    steps.append('echo "done: rep$REP/md.xtc"')

    dst = out / "run_gromacs.sh"
    dst.write_text("\n".join(steps) + "\n", encoding="utf-8", newline="\n")
    make_executable(dst)
    return dst


def _cut_row(p: dict) -> str:
    """The cutoff row of the GROMACS README (F525/F527: per stage)."""
    md_a = p["cutoff_nm"] * 10
    min_a = p.get("min_cutoff_nm", p["cutoff_nm"]) * 10
    if abs(md_a - min_a) < 1e-9:
        return (f"| `cut={md_a:.1f}` + PME | `rvdw = rcoulomb = "
                f"{p['cutoff_nm']}`, `coulombtype = PME` | {_cut_note(p)} |")
    return (f"| `cut={min_a:.1f}` in `mini*.in`, `cut={md_a:.1f}` in heat, eq "
            f"and md + PME | `rvdw = rcoulomb = {min_a / 10:g}` in `min_*.mdp`, "
            f"`{md_a / 10:g}` in the rest; `coulombtype = PME` | "
            f"{_cut_note(p)} |")


def _gromacs_membrane_rows(p: dict) -> str:
    """F527: the rest of the membrane protocol of md-inputs (F520) and how it
    is translated, or why it is not."""
    if not p.get("membrane"):
        return ""
    from .s11_mdinputs import MEMBRANE_SKINNB
    dt = p["dt_ps"]
    heat_ps = p["heat_steps"] * dt
    ramp_ps = (p.get("eq1_ramp_steps") or 0) * dt
    rows = [
        f"| heat.in of a bilayer: NVT {heat_ps:g} ps, `tempi={p['heat_from']:g}`, "
        f"`&wt TEMP0` {p['heat_from']:g} -> {p['heat_to']:g} K over the whole "
        "stage (F521) | `annealing = single`, `annealing-time = 0 "
        f"{heat_ps:g}`, `annealing-temp = {p['heat_from']:g} {p['heat_to']:g}`"
        + (", `gen-vel = no`" if p["heat_from"] <= 0 else "")
        + " | the same linear ramp of the reference temperature (GROMACS "
        "reference manual, simulated annealing; with `sd` the SD constants "
        "follow it). "
        + ("`tempi=0` = start from rest: the minimised `.gro` has no "
           "velocities and grompp sets them to zero. " if p["heat_from"] <= 0
           else "")
        + "AMBER moves TEMP0 every step; GROMACS interpolates it every "
        "step too |",
    ]
    if ramp_ps:
        rows.append(
            f"| eq1 of a bilayer: `&wt TEMP0` {p['heat_to']:g} -> "
            f"{p['temp']:g} K over {ramp_ps:g} ps, under NPT (F521) | "
            f"`annealing-time = 0 {ramp_ps:g}`, `annealing-temp = "
            f"{p['heat_to']:g} {p['temp']:g}` in `eq1.mdp` | the times count "
            "from 0 in each stage: `grompp -t` takes coordinates and "
            "velocities from the `.cpt`, not the time |")
    if p.get("lipids"):
        lw = ", ".join(f"{w:g}" for w in _lipid_weights())
        rows.append(
            "| lipids restrained in mini1/mini2 only, free from mini3 on "
            "(F511, after Amber tutorial 38) | `posre_*_lip_<w>.itp` with the "
            f"atoms of Lipid21 residues, under `POSRES_LIP_<w>` (w = {lw}), "
            "switched on only by those `min_*.mdp` | the same atoms and "
            "weights: the split is per atom, by residue name, as AMBER's "
            "restraintmask (a residue outside lipid21.lib, e.g. a lipid_ext "
            "head, stays held like the solute) |")
    rows.append(
        f"| `&ewald skinnb={MEMBRANE_SKINNB:g}` in the MD stages (F521) | "
        "nothing: the pair-list buffer is set by `verlet-buffer-tolerance` "
        "(default) | `skinnb` is pmemd's pair-list skin, so that the GPU code "
        "does not halt when the box changes size; it does not change the "
        "model. GROMACS sizes its buffer itself: verlet-buffer-tolerance "
        "\"sets the maximum allowed error for pair interactions per particle "
        "caused by the Verlet buffer, which indirectly sets rlist\" "
        "(mdp-options) |")
    return "\n".join(rows) + "\n"


def _readme_gromacs(out: Path, p: dict, weights: list[float],
                    n_atoms: int) -> Path:
    if p.get("membrane"):
        from .s11_mdinputs import MEMBRANE_TAUP
        tau_p = f"{float(p.get('taup') or MEMBRANE_TAUP)}"
        if p.get("barostat") == "mc":
            tau_note = (f"`tau-p = {tau_p}` ps: AMBER ran Monte Carlo, which "
                        "has no relaxation time; it changes how fast the box "
                        "relaxes, not the ensemble.")
        else:
            tau_note = (f"`tau-p = {tau_p}` ps = the Berendsen `taup` "
                        "md-inputs writes for a bilayer in eq and md (F521, "
                        "Amber 26 manual and Lipid21).")
        ran = p.get("amber_ntp3")
        if ran is True:
            amber = (f"`{NTP3_BLOCK}`, "
                     + ("`barostat=2` (Monte Carlo)" if p.get("barostat") == "mc"
                        else "`barostat=1` (Berendsen)"))
        elif ran is False:
            amber = ("**`ntp=1`** recorded by md-inputs for this bilayer "
                     "(**not** what a bilayer needs: regenerate the AMBER "
                     f"inputs with `--membrane`, which writes `{NTP3_BLOCK}`)")
        else:
            amber = (f"md-inputs not run; for a bilayer it writes "
                     f"`{NTP3_BLOCK}`, `barostat=1` (Berendsen)")
        baro_row = (
            f"| {amber} (lipid bilayer) | `pcoupl = C-rescale`, `pcoupltype = "
            "semiisotropic`, `ref-p = 1.0 1.0`, `compressibility = 4.5e-5 "
            f"4.5e-5`, `tau-p = {tau_p}` | the **ensemble** is the same as AMBER's "
            "ntp=3 with zero tension: x and y coupled, z free = semiisotropic "
            "at 1 bar. The **algorithm** is an **approximation**: C-rescale "
            "is Berendsen's exponential relaxation plus a stochastic term "
            "that gives the correct volume fluctuations; GROMACS' own "
            "Berendsen \"does not yield a correct thermodynamic ensemble\" "
            f"(mdp-options). {tau_note} 4.5e-5 bar^-1 is the water "
            "compressibility of mdp-options (AMBER: `comp=44.6`, x 1e-6) |")
    else:
        baro_row = (
            "| `ntp=1, barostat=2` (Monte Carlo) | `pcoupl = C-rescale` | "
            "**approximation**: it is not the same algorithm, but it is the "
            "only GROMACS barostat that samples the correct NPT. "
            "Parrinello-Rahman is no good for equilibrating |")
    txt = f"""# Export to GROMACS

Generated by `molechestra export --format gromacs`. System of **{n_atoms} atoms**
converted with ParmEd from the same AMBER `prmtop`/`inpcrd`.

The `#include` lines of the restraints are **already in place** inside each
solute `[ moleculetype ]` of the `topol.top`, with the local indices GROMACS
asks for. Nothing has to be edited by hand.

## Running it

```bash
bash run_gromacs.sh 1      # replica 1; then 2 and 3
```

`run_gromacs.sh` calls `gmx grompp` **without `-maxwarn`**: if grompp warns
about something, the run stops and the warning has to be read. Add `-maxwarn N`
by hand only after understanding each one.

## Equivalences, and which ones are approximations

| AMBER | GROMACS | note |
|---|---|---|
| `ntt=3, gamma_ln={p['gamma_ln']}` | `integrator = sd`, `tau-t = {1.0 / p['gamma_ln'] if p['gamma_ln'] else 1.0:g}` | `tau_t` is the **inverse** of `gamma_ln`: AMBER asks for a frequency (ps^-1), GROMACS for a time (ps) |
{baro_row}
| `ntc=2, ntf=2` (SHAKE on H) | `constraints = h-bonds` + LINCS | LINCS is not SHAKE, but it constrains the same thing |
{_cut_row(p)}
| **plain** cutoff (AMBER does not shift the potential) | `vdw-modifier = none`, `coulomb-modifier = none` | by default GROMACS shifts both potentials so that they are 0 at the cutoff: that **does not change the forces or the sampling**, but it shifts the potential energy. With `none` the energy stays on the same reference as AMBER (GROMACS manual, mdp-options) |
| dispersion correction (implicit in AMBER) | `DispCorr = EnerPres` | **essential**: without this line the density and the pressure do not match |
| `ntr=1, restraint_wt=W` | `posre_*.itp` with `k = W x {KCAL_A2_A_KJ_NM2:.1f}` | kcal/(mol A^2) -> kJ/(mol nm^2) |
| restraint references scaled with the box under NPT (pmemd: by the centre of mass of each molecule) | `refcoord-scaling = all` in the restrained NPT stages | **approximation**: GROMACS has no per-molecule option; `all` scales every reference coordinate. `com` (ONE centre of mass for every restrained molecule) blew up the equilibration of a bilayer. Without the key grompp stops with a warning (pressure coupling + absolute position restraints) |
| `ig` per replica | `gen-seed = -1` | GROMACS draws the seed; take it from the `.log` if you need to reproduce it |
{_gromacs_membrane_rows(p)}
The trajectory comes out in **XTC** (compressed). `gmx trjconv` does not write
NetCDF; `cpptraj` reads XTC, so to analyse it with `molechestra analyze`, convert it
with the AMBER topology this export came from (F606):
`cpptraj -p SYS.prmtop -y rep1/md.xtc -x rep1/md.nc`.{_plateau_note(p)}

This reproduces the **protocol**, not the **run**: between different engines the
trajectories diverge from the first step. If you publish both, declare both.
"""
    dst = out / "README.md"
    dst.write_text(txt, encoding="utf-8", newline="\n")
    return dst


def _copy(out: Path, files: list[Path]) -> list[Path]:
    copies = []
    for f in files:
        dst = out / f.name
        if dst.resolve() != f.resolve():
            copy_file(f, dst, metadata=True)
            copies.append(dst)
    return copies
