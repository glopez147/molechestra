"""Stage 11 - MD inputs and replica orchestrator (spec §5.11 / §9).

It writes the 6 .in files (mini1/2/3, heat, eq, md) and an orchestrator
run_replicas.sh. Exposed parameters:
  --prod-ns (default 50 -> nstlim = prod_ns*1000/dt), --replicas (default 3),
  --ntpr/--ntwr/--ntwx/--ntwe (default 1000, ONLY in md.in),
  --engine (pmemd.cuda by default; sander for CPU tests), --seeds,
  --thermostat/--gamma-ln/--barostat/--temp (see below).

The standard is 3 replicas x 50 ns, but both things are changed from the
console: the number of replicas is propagated to the orchestrator (each with
its own ig seed) and the ns are converted into steps, which is the only thing
that changes in md.in.

THERMOSTAT AND BAROSTAT (change of default, 2026-09-18)
-------------------------------------------------------
Up to this version the three dynamic .in files used ntt=1 (Berendsen) and ntp=1
with taup (Berendsen barostat). The Berendsen thermostat does NOT sample the
canonical ensemble: it suppresses the kinetic energy fluctuations and produces
the "flying ice cube" artefact (a violation of the equipartition theorem),
which is why the published recommendation is to discontinue it except to
reproduce previous runs. The default is now:

  * Langevin thermostat   -> ntt=3, gamma_ln=2.0 ps^-1  (--thermostat langevin)
  * Monte Carlo barostat  -> ntp=1, barostat=2          (--barostat mc)

`--thermostat berendsen` + `--barostat berendsen` reproduces the old behaviour
(ntt=1 with tautp, ntp=1 with taup) so that previous runs can be repeated.

A direct consequence: with Langevin there is a stochastic term, so `ig` stops
being decorative and goes into heat, eq AND production, different per replica.
The orchestrator substitutes IG_PLACEHOLDER in the three files (before, only in
heat). With Berendsen `ig` only affected the initial velocities of heat (ntx=1
+ tempi), which is how the replicas diverged; now they diverge continuously as
well.

Adaptive restraints: restraintmask='!:WAT,<cation>,<anion>' (not ranges :1-N),
plus the O of the kept crystallographic waters when there are any (F383):
'!:WAT,<cation>,<anion>|(:<their residues>&@O)'. The ions come from
--salt-cation/--salt-anion (default Na+/Cl-): if the salt is changed, the
restraint mask follows it, or the ions would be left frozen. The mask is built
ONLY by `restraint_mask` (the templates receive it ready).
mini1/2/3 = restraint_wt 25/15/5. heat/eq carry -ref (ntr=1); md without -ref.

This stage only WRITES files; it does not run MD (that is the 'run'
subcommand).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from . import membrane
from . import restraints as user_rst
from . import seeds as seed_rule
from .context import Ctx
from .defaults import value
from .errors import PreflightError
from .resnames import BULK_SOLVENT
from .shell import make_executable

LOG = logging.getLogger("molechestra")

TEMPLATES = Path(__file__).parent / "templates"

#: restraint_wt (kcal/mol A^2) of the three minimisations (the protocol of the
#: spec, Protocolo_pipeline_MD_generalizable.docx; see the docstring). They are
#: read by `methods` and by the setup table too: one single place.
MINI_WEIGHTS = (("mini1.in", 25.0), ("mini2.in", 15.0), ("mini3.in", 5.0))
#: F511: the minimisations of a MEMBRANE system that already leave the lipids
#: free (tutorial 38: 01/02 hold ':PROTEIN+LIPID', 03 on hold only the solute).
#: The export (F527) reads it too, so both engines release them at the same
#: stage.
MINI_LIPIDS_FREE = frozenset({"mini3.in"})

#: time step in ps. 0.002 = 2 fs with SHAKE on the H (ntc=2/ntf=2).
DEFAULT_DT_PS = value("dt")          # molechestra/defaults.py (F370)
#: production per replica (ns) and independent replicas (PROJECT.md §2)
DEFAULT_PROD_NS = value("prod_ns")
DEFAULT_REPLICAS = value("replicas")

#: time step with hydrogen mass repartitioning (tleap --hmr): 4 fs. It doubles
#: the sampling per GPU hour. It is only stable on a repartitioned prmtop.
HMR_DT_PS = value("dt_hmr")

#: production temperature (K).
DEFAULT_TEMP = value("temp")

#: collision frequency of the Langevin thermostat, in ps^-1. 1-2 is the usual
#: range: enough to thermostat without damping the dynamics too much.
DEFAULT_GAMMA_LN = value("gamma_ln")

#: how many steps apart the Monte Carlo barostat tries a change of volume.
MCBARINT = 100

#: Berendsen coupling constants per stage (only if --thermostat/--barostat
#: berendsen is asked for): they are the historical values of spec §9.
BERENDSEN_TAU = {"heat": 0.2, "eq": 0.2, "md": 5.0}

#: F521: Berendsen taup (ps) of a MEMBRANE system, in eq and production. Amber
#: 26 manual, pressure regulation: taup "The recommended value is between 1.0
#: and 5.0 ps. Default value is 1.0"; Lipid21 (doi 10.1021/acs.jctc.1c01217):
#: "a semi-isotropic Berendsen barostat ... and a pressure relaxation time of
#: 1 ps"; tutorial 38 (07_npt_initial.in) sets none (= the default). The 0.2 ps
#: of BERENDSEN_TAU['eq'] is below the recommended range and no membrane source
#: uses it. (Whether it contributed to the box collapse of F511 was not
#: measured.)
MEMBRANE_TAUP = 1.0

#: F521: nonbonded skin (A) of the MD stages of a membrane system. Tutorial 38
#: writes `&ewald skinnb = 5` in 06, 07 and 08 (NVT, NPT and the 5 ns NPT
#: equilibration) and tutorial 16 does it in 04_Hold.in "to avoid skinnb
#: errors" ("the GPU code does not recalculate the non-bond list cells during
#: a simulation. If these cells change size, due to the box changing size, by
#: too much then it will cause the code to halt"). The prod.in of Lipid21 uses
#: 3.0, but on a bilayer that was already equilibrated for 100 ns; molechestra's
#: production starts after 5.5 ns (F566), and the box may still be relaxing
#: (F567 measures it), so the
#: tutorial value is kept in production too. Default of the engine: 2.0.
MEMBRANE_SKINNB = 5.0

#: F525: real-space cutoff (A) of the MD stages of a membrane. Lipid21
#: (doi 10.1021/acs.jctc.1c01217): "PME was used to treat all electrostatic
#: interactions with a real space cutoff of 10 A; a long-range analytical
#: dispersion correction was applied to the energy and pressure"; its official
#: prod.in writes cut=10.0. The dispersion correction is vdwmeth=1, which is
#: the engine default (Amber 26 manual, &ewald: "the default value of 1 uses
#: a continuum model correction for energy and pressure"), so it is not
#: written. The minimisations keep molechestra's historical 9 A (not from a source:
#: tutorial 38 sets no cut there, i.e. the engine default of 8 A).
MEMBRANE_CUT = membrane.PUBLISHED_CUT
#: cutoff of every other system (the historical one of the templates)
DEFAULT_CUT = 9.0

#: F536: how many times run_replicas.sh restarts ONE eq stage of a membrane
#: after pmemd.cuda halts with "Periodic box dimensions have changed too much
#: from their initial values" (the message itself says to restart from the
#: previous restart file, "multiple times" if needed). ONLY A ROBUSTNESS CAP,
#: with no effect on the protocol: every stage still covers its nstlim steps,
#: split into stretches; the cap only decides when to give up. 0 for any other
#: system (F536 is membrane-only).
MEMBRANE_BOX_RESTARTS = 10

#: F521: initial NVT of a membrane: 5 ps from 0 to 100 K. Tutorial 38
#: 06_nvt_initial.in (nstlim=2500, dt=0.002, TEMP0 0.0 -> 100.0: "Very short
#: (5 ps) NVT heating from 0 to 100K"; short because setBox vdw leaves "a very
#: low initial density ... rapidly solved as long as we do not simulate too
#: long using the NVT ensemble"); Lipid14 ("heated from 0 K to 100 K ... for
#: 5 ps at constant volume") and Lipid21 ("Heating to 100 K was performed in a
#: 5 ps NVT simulation").
MEMBRANE_HEAT_PS = 5.0
MEMBRANE_HEAT_FROM = 0.0
MEMBRANE_HEAT_TO = 100.0
#: ...and the heating to the target temperature goes into the FIRST NPT stage,
#: over 100 ps: tutorial 38 07_npt_initial.in ramps TEMP0 100 -> 300 K over
#: istep2=50000 x dt 0.002 = 100 ps; Lipid21 "The same restraints were
#: maintained during a 100 ps NPT simulation and systems heated to the target
#: temperature".
MEMBRANE_NPT_RAMP_PS = 100.0

#: F566: the NPT stage WITHOUT positional restraints a bilayer runs after the
#: restrained ramp and before production (ns; the source is in the registry,
#: defaults.DEFAULTS["membrane_eq_ns"]: Amber tutorial 38, 08_npt_pbceq.in).
#: It is one more eq stage (eqN+1) with the barostat block of md.in.
MEMBRANE_EQ_NS = value("membrane_eq_ns")
#: F566: energy / trajectory / restart writing interval of that stage, in ps:
#: tutorial 38 08_npt_pbceq.in writes ntpr = ntwx = 10000 steps x dt 0.002 ps
#: = 20 ps (its ntwr is 250000; molechestra writes the restart as often as the
#: frames, so a box-change halt, F536, loses at most 20 ps). 250 frames over
#: 5 ns are what the plateau check of `analyze` (F567) reads the box from.
MEMBRANE_EQ_FREQ_PS = 20.0

#: length (ps) and writing frequency of the short stages. They are fixed by
#: design: their output does not grow with --prod-ns.
HEAT_PS = 100.0
EQ_PS = 500.0
SHORT_FREQ = 500

#: stepwise release of the restraints during the equilibration (kcal/mol A^2).
#: Going from 1 to 0 in one jump -which is what was done until 2026-09-18-
#: gives the solute a shove right as production starts. The ramp spreads the
#: same total EQ_PS over the stages and ends with a stretch WITHOUT restraints,
#: so that the volume and the density settle outside the data that is measured.
DEFAULT_EQ_STAGES = value("eq_stages")

#: resnames of the solvent and of the salt tleap adds (`resnames.BULK_SOLVENT`,
#: re-exported here). Everything that comes BEFORE the first of these in the
#: prmtop is the solute (verified on 3ZDN and 5G6R: tleap writes complex.pdb
#: first and only afterwards addions/solvateoct).

THERMOSTATS = ("langevin", "berendsen")
BAROSTATS = ("mc", "berendsen")

DEFAULT_THERMOSTAT = value("thermostat")
DEFAULT_BAROSTAT = value("barostat")


#: longest restraintmask every engine reads whole. sander (AmberTools 26)
#: keeps it in a `character(len=256)` (src/include/md.h:99) and findmask
#: appends a ';' after the last non-blank character (sander/findmask.F90:146-
#: 147), so 255 is what fits; a longer string is cut by the namelist read
#: without a word. pmemd 26 allows 1024 (pmemd/src/mdin_ctrl_dat.F90:294,
#: findmask.F90 BUFLEN), but `--mini1-engine auto` can run mini1 with sander.
MAX_RESTRAINTMASK = 255


def restraint_mask(cation: str, anion: str, xtal=(), free=(),
                   lipids=()) -> str:
    """The positional-restraint mask of the minimisations, heat and eq.

    It is written by EXCLUSION ('everything that is not solvent or box ion')
    and not as a range of residues: that way every solute of the system is held
    -protein, cofactor, ligand, the OTHER ligands of a `--extra-ligand` set,
    crystal metals, and the waters of bonded metal sites (ZAFF WT1/OH1, MCPB),
    which carry their own resname- without anyone having to update a list.
    Whoever changes the salt (--salt-cation/--salt-anion) changes this mask
    too, or the ions would be left frozen.

    The kept crystallographic waters (--keep-waters) are `WAT` like the box,
    so the exclusion alone leaves them free (F383, until 2026-11-24). `xtal`
    are their 1-based prmtop residue numbers (`xtal_waters.ensure`): their O
    is added back, '!:WAT,<c>,<a>|(:306-308&@O)'. Only the O: tleap builds
    the H from the WAT template without looking at the metal, and the water
    stays rigid (SETTLE). Without crystal waters the mask is the historical
    one, byte for byte. AMBER mask precedence is ! > & > | (findmask.F90,
    `priority`), so the ! applies to the first operand only; the parentheses
    are for whoever reads it.

    `free` (F421; F446 renamed the flag to --unrestrained-ligand) are resnames
    left OUT of the restraint although they are solute: a ligand of a
    `--extra-ligand` set that is meant to relax on its own. It is then FREE to
    move during minimisation, heating and equilibration while the rest of the
    solute is held, so it can relax -or leave the site- before production
    starts. Opt-in and loud: without it the mask is the historical one, and
    nothing is ever removed from the system.

    `lipids` (F511) are the Lipid21 residues of a MEMBRANE system, left out
    of the restraint in the stages where the bilayer has to move (mini3, heat
    and the NPT stages): tutorial 38 holds only ':PROTEIN' in 06/07, and
    holding every lipid atom pins the xy area so that the only way the low
    initial density can relax is by shrinking z (measured in F511). Empty =
    the historical mask, byte for byte.
    """
    from .xtal_waters import ranges

    loose = ",".join(str(r).upper() for r in (free or ()))
    lip = ",".join(str(r) for r in (lipids or ()))
    base = (f"!:WAT,{cation},{anion}" + (f",{loose}" if loose else "")
            + (f",{lip}" if lip else ""))
    xtal = list(xtal or ())
    if not xtal:
        if len(base) > MAX_RESTRAINTMASK:
            raise PreflightError(
                f"[md-inputs] the restraint mask is {len(base)} characters "
                f"long and sander reads at most {MAX_RESTRAINTMASK}: a longer "
                f"one would be cut without a word ('{base[:80]}...').")
        return base
    # no blanks: cpptraj splits its command lines on them (a `select` of
    # the spaced mask kept only '!:WAT,...' on 1CA2); pmemd/sander skip them
    mask = f"{base}|(:{ranges(xtal)}&@O)"
    if len(mask) > MAX_RESTRAINTMASK:
        raise PreflightError(
            f"[md-inputs] the restraint mask with the {len(xtal)} crystal "
            f"water(s) is {len(mask)} characters long and sander reads at "
            f"most {MAX_RESTRAINTMASK} (character(len=256) plus the ';' "
            "findmask appends): a longer one would be cut without a word. "
            "They are only this long when the crystal waters are scattered in "
            "the prmtop; keep fewer (--keep-waters site, a smaller "
            "--water-radius) or check why tleap did not leave them together.")
    return mask


def _prmtop_path(ctx) -> Path:
    """Where the prmtop of this system is (a seam for the tests)."""
    return Path(ctx.paths.prmtop)


def membrane_lipids(ctx) -> list[str]:
    """F511: the Lipid21 residue names to leave out of the restraint of a
    membrane system, sorted.

    The set is `membrane.lipid_residues()` (the one source of truth, read
    from `lipid21.lib`), cut down to the residues that ARE in this prmtop so
    the mask names what it frees; without a prmtop yet, the whole set (a name
    that is not in the system frees nothing). Residues of the BETA extension
    `lipid_ext` are not in `lipid21.lib`, so they stay restrained like the
    solute: `md_inputs` says so.
    """
    return lipids_present(_prmtop_path(ctx))


def lipids_present(prmtop: Path) -> list[str]:
    """The Lipid21 residues (`membrane.lipid_residues()`) that are in this
    prmtop, sorted; the whole set if the prmtop cannot be read. Shared by
    md-inputs and the export (F527), so both free the same residues."""
    lipids = membrane.lipid_residues()
    prmtop = Path(prmtop)
    if prmtop.is_file():
        from . import prmtop as prmtop_io
        try:
            present = set(prmtop_io.residue_labels(prmtop))
        except (OSError, ValueError):
            present = None
        if present is not None:
            return sorted(lipids & present)
    return sorted(lipids)


def check_lipid_names_against_solute(complex_pdb: Path, lipids) -> None:
    """F511: aborts if a residue of the SOLUTE carries the name of a Lipid21
    residue (a ligand called 'PC' or 'PA'): the mask frees by name, so that
    solute would be left unrestrained with the lipids without a word."""
    if not lipids or not Path(complex_pdb).is_file():
        return
    clash = sorted(set(membrane.residue_sequence(Path(complex_pdb)))
                   & {str(x).upper() for x in lipids})
    if clash:
        raise PreflightError(
            f"[md-inputs] the solute ({Path(complex_pdb).name}) has residues "
            f"named {', '.join(clash)}, which are also Lipid21 residue names. "
            "In a membrane system the lipids are left out of the positional "
            "restraint BY NAME, so those solute residues would be freed with "
            "them. Rename the ligand/cofactor residue (--resname or the "
            "cofactor resname) and prepare again.")


def restrained_atoms(prmtop: Path, cation: str, anion: str, xtal=(), free=(),
                     lipids=()) -> list[int]:
    """0-based atoms `restraint_mask(cation, anion, xtal, free, lipids)`
    selects in this prmtop: the same rule, evaluated here for the engines that
    do not read AMBER masks (the OpenMM export). Checked against cpptraj on a
    real prmtop (F383, 1CA2)."""
    from . import prmtop as prmtop_io

    labels = prmtop_io.residue_labels(prmtop)
    pointers = prmtop_io.residue_pointers(prmtop)
    names = prmtop_io.field(prmtop, "ATOM_NAME")
    natom = prmtop_io.natom(prmtop)
    free = ({"WAT", cation, anion} | {str(r).upper() for r in (free or ())}
            | {str(r) for r in (lipids or ())})
    held = {int(r) for r in (xtal or ())}
    bounds = pointers + [natom + 1]
    out = []
    for r, lab in enumerate(labels):
        for i in range(bounds[r] - 1, bounds[r + 1] - 1):
            if lab not in free or (r + 1 in held
                                   and names[i].strip() == "O"):
                out.append(i)
    return out


def _num(v: float) -> str:
    """A real number for a &cntrl.

    Always with a decimal point (300 -> '300.0'): a Fortran namelist takes the
    integer, but having it read as a real in the .in avoids doubts when
    reviewing it.
    """
    f = float(v)
    return f"{f:.1f}" if f == int(f) else f"{f:g}"


def _thermostat_block(name: str, gamma_ln: float, tautp: float) -> str:
    """Fragment of &cntrl that sets the thermostat (it ends in a comma)."""
    if name == "langevin":
        return f"ntt=3, gamma_ln={_num(gamma_ln)},"
    return f"ntt=1, tautp={_num(tautp)},"


def _barostat_block(name: str, taup: float, *, membrane: bool = False) -> str:
    """Fragment of &cntrl that sets the NPT barostat (it ends in a comma).

    `membrane=True` switches to ntp=3 (semi-isotropic: x and y coupled, z
    free), which is how a bilayer is simulated. With the ntp=1 of the rest of
    the pipeline the box scales equally along the three axes and the bilayer
    deforms: it is not a difference in efficiency, it is another system. The
    Lipid21 paper describes it like this: "x- and y- box vectors were coupled,
    with the z-vector allowed to change freely" (doi 10.1021/acs.jctc.1c01217).

    F483: pmemd refuses ntp=3 on its own ('ERROR: ntp=3 may only be used with
    csurften>0!', measured with pmemd.cuda 26). Amber 26 manual, sec. 23.6.8
    (pp. 441-442): ntp=3 "is only available with constant surface tension
    (csurften > 0)"; csurften=3 = "interfaces in the xy plane" (packmol-memgen
    builds the bilayer with its normal along z); gamma_ten "Default value is
    0.0 dyne/cm" (zero tension: lateral pressure = normal pressure, i.e. a
    semi-isotropic NPT at 1 bar; the x-y coupling itself comes from ntp=3);
    and
    ninterface "Two interfaces is appropriate for a lipid bilayer system and is
    the default value". The two defaults are written out so the .in says what
    it does.
    """
    ntp = 3 if membrane else 1
    tension = (" csurften=3, gamma_ten=0.0, ninterface=2," if membrane
               else "")
    if name == "mc":
        return f"ntp={ntp}, barostat=2, mcbarint={MCBARINT},{tension}"
    return f"ntp={ntp}, barostat=1, taup={_num(taup)},{tension}"


def _steps(ps: float, dt_ps: float) -> int:
    """Steps needed to simulate `ps` picoseconds with a step of `dt_ps`."""
    return round(ps / dt_ps)


def md_inputs(ctx: Ctx) -> None:
    a = ctx.args
    out = Path(a.output) if getattr(a, "output", None) else ctx.work
    out.mkdir(parents=True, exist_ok=True)

    prod_ns = a.prod_ns if a.prod_ns is not None else DEFAULT_PROD_NS
    replicas = a.replicas if a.replicas is not None else DEFAULT_REPLICAS
    # Writing frequencies of md.in. 1000 steps = one record every 2 ps.
    # ntwx is the one that sets the size of the .nc: at 50 ns that is 25,000
    # frames per replica (~26 GB on a system of ~87k atoms).
    ntpr = a.ntpr if getattr(a, "ntpr", None) is not None else 1000
    ntwr = a.ntwr if getattr(a, "ntwr", None) is not None else 1000
    ntwx = a.ntwx if getattr(a, "ntwx", None) is not None else 1000
    ntwe = a.ntwe if getattr(a, "ntwe", None) is not None else 1000
    engine = a.engine or "pmemd.cuda"
    mini1_engine = getattr(a, "mini1_engine", None) or "auto"
    seeds = _parse_seeds(getattr(a, "seeds", None), replicas)

    thermostat, barostat, gamma_ln, temp = _ensemble_opts(a)
    # membrane system: it changes the barostat to semi-isotropic (ntp=3)
    membrane_system = bool(getattr(a, "membrane", None))

    dt_ps, hmr = _timestep(a, ctx)

    # ions of the restraint mask: they have to be the ones tleap put in, or a
    # different salt would be left FROZEN during minimisation/heat/eq.
    from .s09_tleap import DEFAULT_ANION, DEFAULT_CATION
    cation = getattr(a, "salt_cation", None) or DEFAULT_CATION
    anion = getattr(a, "salt_anion", None) or DEFAULT_ANION
    # F383: the O of the kept crystal waters are held with the solute; where
    # they are in the prmtop is measured by coordinates (aborts if unsure)
    from . import sitecheck, xtal_waters
    xtal = xtal_waters.ensure(ctx)
    # F421/F446: --unrestrained-ligand leaves a ligand of the set out of the
    # restraint. It is NOT removed from the system: it is in the prmtop, in
    # the box and in the trajectory; what changes is that it is not held.
    free, n_free = _unrestrained_ligands(ctx)
    mask = restraint_mask(cation, anion, xtal, free=free)
    # F511: in a membrane the lipids are held only in mini1/mini2 (`mask_held`,
    # the historical mask: tutorial 38 01/02 minimise the water with
    # :PROTEIN+LIPID held) and are free from mini3 on (tutorial 38 03/04 hold
    # protein+ligand and let the membrane move; 06/07 hold ':PROTEIN').
    mask_held = mask
    if membrane_system:
        lipids = membrane_lipids(ctx)
        check_lipid_names_against_solute(ctx.paths.complex_pdb, lipids)
        mask = restraint_mask(cation, anion, xtal, free=free, lipids=lipids)
        LOG.info(
            "md-inputs: membrane system -> the lipids (%s) are held only in "
            "mini1/mini2 and are FREE from mini3 on (mini3, heat and every "
            "eq stage hold the rest of the solute: restraintmask='%s'). "
            "Source: Amber tutorial 38 (packmol-memgen + Lipid21), whose NVT "
            "and NPT stages restrain only ':PROTEIN'.",
            ",".join(lipids), mask)
        ext = (ctx.state.data.get("stages", {}).get("tleap", {})
               .get("extra", {}).get("lipid_extension"))
        if ext:
            LOG.warning(
                "md-inputs: the bilayer uses lipids of the BETA extension "
                "lipid_ext (%s). Their residues are not in lipid21.lib, so "
                "they are NOT in the list above and stay restrained like the "
                "solute in mini3, heat and eq.", ", ".join(map(str, ext)))
    if free:
        LOG.warning(
            "md-inputs: --unrestrained-ligand %s: %s is NOT positionally "
            "restrained in the minimisations, the heating or the "
            "equilibration (restraintmask='%s'), while the rest of the solute "
            "is held. It is free to move -and it can leave the site- before "
            "production starts. It stays in the system: in the prmtop, in the "
            "box and in the trajectory.",
            " ".join(free), ", ".join(f"{rn} ({n_free[rn]} residue(s))"
                                      if rn in n_free else rn
                                      for rn in free), mask)
        LOG.warning(
            "md-inputs: the receptor does NOT relax with it: the pocket is "
            "held, so this is the docking's rigid-receptor approximation "
            "prolonged, not induced fit. And it can move a long way while "
            "everything else is held: in the 1CA2 control of F383 an "
            "unrestrained water went from 2.087 A to 6.4 / 4.3 / 3.07 A from "
            "the Zn during the second equilibration stage, in all three "
            "replicas, with the solute still at 2 kcal/mol A^2 (F461: that "
            "is losing the coordination, not leaving the site).")
        if getattr(a, "no_site_gate", False):
            LOG.warning(
                "md-inputs: --no-site-gate: run_replicas.sh does NOT stop "
                "between the equilibration and the production - it runs mini, "
                "heat, eq and md in one go - so a replica whose free ligand "
                "left the site goes into production anyway (F595 turned off "
                "on purpose; each replica writes 'skipped' in "
                "rep*/site_gate.json). F461 still measures it afterwards: "
                "'molechestra site-check -o <system>' (and 'analyze', which runs it "
                "on its own) leaves the verdict in site_check.json and at the "
                "top of SUMMARY.md.")
        else:
            LOG.warning(
                "md-inputs: site gate (F595): run_replicas.sh measures where "
                "%s is after the last eq stage of each replica, with the F461 "
                "criterion (it left if it keeps <= %.0f %% of the residues it "
                "was in contact with in the starting geometry; threshold: %s), "
                "and does NOT run the production of a replica whose free "
                "ligand left, or could not be measured. The other replicas "
                "carry on and the script exits %d at the end; the verdict "
                "stays in rep*/site_gate.json. To run them anyway, on "
                "purpose: SKIP_SITE_GATE=1 in the environment of the script, "
                "or --no-site-gate here. The site check of every ligand "
                "('molechestra site-check', and 'analyze' on its own) still "
                "leaves its verdict in site_check.json and at the top of "
                "SUMMARY.md.",
                " ".join(free), 100 * sitecheck.RETAINED_MIN,
                sitecheck.SOURCE, sitecheck.GATE_EXIT)
        LOG.warning(
            "md-inputs: if this ligand is also in the receptor of an "
            "MM/GBSA, that dG is only defined while it stays where it was "
            "put.")
    if xtal:
        LOG.info("md-inputs: the O of the %d kept crystal water(s) (prmtop "
                 "residue(s) %s) are restrained with the solute in mini, heat "
                 "and every eq stage with weight > 0: restraintmask='%s'",
                 len(xtal), xtal_waters.ranges(xtal), mask)

    # user restraints (--restraint / --restraints-file): validated and
    # resolved against the prmtop BEFORE writing anything, so that a wrong
    # mask leaves no half-written set of .in files behind
    rst_items, rst_stages = user_rst.requested(a)
    user_rst.check_compatible(a, rst_stages)
    rst_sha = ""
    if rst_items:
        rst_items = user_rst.resolve(rst_items, ctx.paths.prmtop)
        import hashlib

        from . import prmtop as prmtop_io
        # the masses are what a group position needs: ir6=0 is a CENTRE OF
        # MASS, not a plain centroid (F415)
        user_rst.initial_values(rst_items, ctx.paths.inpcrd,
                                prmtop_io.natom(ctx.paths.prmtop),
                                prmtop_io.masses(ctx.paths.prmtop))
        _warn_initial(rst_items, rst_stages, mask)
        # F252: the iat= are atom numbers of THIS prmtop; the orchestrator
        # refuses to use the .disang with any other topology (full sha256 of
        # the whole file, the same `sha256sum` gives in the script)
        rst_sha = hashlib.sha256(ctx.paths.prmtop.read_bytes()).hexdigest()

    def _rst(text: str, stage: str) -> str:
        return user_rst.inject(text) if stage in rst_stages else text
    # nstlim = time / step. prod_ns in ns, dt = 0.002 ps -> steps = ns*1000/dt.
    # 50 ns => nstlim 25 000 000.
    nstlim = _steps(prod_ns * 1000.0, dt_ps)

    mini_tmpl = (TEMPLATES / "mini.in.tmpl").read_text(encoding="utf-8")
    for name, wt in MINI_WEIGHTS:
        mini_mask = mask if name in MINI_LIPIDS_FREE else mask_held  # F511
        (out / name).write_text(
            _rst(mini_tmpl.format(restraint_wt=wt, mask=mini_mask,
                                  cut=_num(DEFAULT_CUT)), "min"),
            encoding="utf-8", newline="\n")

    # F521: the &ewald of the MD stages of a membrane (skinnb) and the Berendsen
    # taup of its NPT stages. A water system keeps both as they were.
    ewald = (f" &ewald\n  skinnb={_num(MEMBRANE_SKINNB)},\n &end\n"
             if membrane_system else "")
    taup_eq = MEMBRANE_TAUP if membrane_system else BERENDSEN_TAU["eq"]
    taup_md = MEMBRANE_TAUP if membrane_system else BERENDSEN_TAU["md"]
    cut = _num(MEMBRANE_CUT if membrane_system else DEFAULT_CUT)   # F525

    # heat.in and eq.in keep the length and the frequencies of §9 (100 ps /
    # 500 ps, one record every 500 steps); only md.in is parameterised.
    # F521: a membrane heats for 5 ps from 0 to 100 K (NVT) and reaches T in
    # the first NPT stage; --heat-ps from the console still wins.
    heat_ps = _heat_ps(a, membrane_system)
    heat_steps = _steps(heat_ps, dt_ps)
    if membrane_system:
        t_from, t_to = MEMBRANE_HEAT_FROM, MEMBRANE_HEAT_TO
        heat_wt = (f" &wt type='TEMP0', istep1=0, istep2={heat_steps}, "
                   f"value1={_num(t_from)}, value2={_num(t_to)}, &end\n")
    else:
        t_from, t_to = 100.0, temp
        ramp_end = heat_steps // 10      # 10% of the stage to go from 100 to T
        heat_wt = (f" &wt type='TEMP0', istep1=0, istep2={ramp_end}, "
                   f"value1=100.0, value2={_num(temp)}, &end\n"
                   f" &wt type='TEMP0', istep1={ramp_end + 1}, "
                   f"istep2={heat_steps}, value1={_num(temp)}, "
                   f"value2={_num(temp)}, &end\n")
    heat = (TEMPLATES / "heat.in.tmpl").read_text(encoding="utf-8").format(
        # the header of a water system keeps its historical '100->T'
        restraint_wt=_num(5.0),
        t_from=_num(t_from) if membrane_system else "100",
        t_to=_num(t_to),
        tempi=_num(t_from), freq=SHORT_FREQ,
        nstlim=heat_steps, dt=_num(dt_ps),
        thermostat=_thermostat_block(thermostat, gamma_ln,
                                     BERENDSEN_TAU["heat"]),
        mask=mask, ewald=ewald, wt=heat_wt, cut=cut)
    (out / "heat.in").write_text(_rst(heat, "heat"), encoding="utf-8",
                                 newline="\n")

    eq_stages = _eq_stages(a)
    eq_ps_total = _eq_ps(a)
    eq_steps = _steps(eq_ps_total / len(eq_stages), dt_ps)
    eq_tmpl = (TEMPLATES / "eq.in.tmpl").read_text(encoding="utf-8")
    eq_names = []
    # F566: a bilayer adds one unrestrained NPT stage after the ramp
    memb_eq_ps = _membrane_eq_ps(a, membrane_system)
    n_eq_total = len(eq_stages) + (1 if memb_eq_ps else 0)
    # F521: in a membrane the first NPT stage carries the heating from 100 K
    # to T, over MEMBRANE_NPT_RAMP_PS (or the whole stage if it is shorter)
    eq_ramp = min(_steps(MEMBRANE_NPT_RAMP_PS, dt_ps), eq_steps)
    for i, wt in enumerate(eq_stages, start=1):
        if wt > 0:
            restraints = (f"ntr=1, restraintmask='{mask}', "
                          f"restraint_wt={_num(wt)},")
            # the label goes into the header line of eq.in.tmpl
            label = f"restraints {_num(wt)} kcal/mol"
        else:
            # ntr=0: last free stretch. Without it, the solute starts
            # production just as the restraints are released.
            restraints = "ntr=0,"
            label = "no restraints"
        name = f"eq{i}.in"
        ramp = membrane_system and i == 1
        eq_wt = ""
        if ramp:
            label += f"; ramp {_num(MEMBRANE_HEAT_TO)}->{_num(temp)} K"
            eq_wt = (f" &wt type='TEMP0', istep1=0, istep2={eq_ramp}, "
                     f"value1={_num(MEMBRANE_HEAT_TO)}, value2={_num(temp)}, "
                     "&end\n")
            if eq_ramp < eq_steps:
                eq_wt += (f" &wt type='TEMP0', istep1={eq_ramp + 1}, "
                          f"istep2={eq_steps}, value1={_num(temp)}, "
                          f"value2={_num(temp)}, &end\n")
            eq_wt += " &wt type='END' &end\n"
        (out / name).write_text(_rst(eq_tmpl.format(
            idx=i, n=n_eq_total, label=label, temp=_num(temp),
            freq=SHORT_FREQ, nstlim=eq_steps, dt=_num(dt_ps),
            thermostat=_thermostat_block(thermostat, gamma_ln,
                                         BERENDSEN_TAU["eq"]),
            barostat=_barostat_block(barostat, taup_eq,
                                     membrane=membrane_system),
            restraints=restraints, nmropt=1 if ramp else 0,
            ewald=ewald, wt=eq_wt, cut=cut), "eq"),
            encoding="utf-8", newline="\n")
        eq_names.append(name)

    # F566: the bilayer equilibration. ntr=0 and the barostat block of md.in
    # (ntp=3, csurften=3: Lipid21, F483/F521); its own writing interval
    # (MEMBRANE_EQ_FREQ_PS, tutorial 38 08_npt_pbceq.in). It is one more eq
    # stage, so its ig, its restarts after a box-change halt (F536/F537) and
    # its -ref (F545, unused with ntr=0) come from the same machinery.
    memb_stage = None
    if memb_eq_ps:
        memb_stage = f"eq{len(eq_stages) + 1}"
        memb_steps = _steps(memb_eq_ps, dt_ps)
        memb_freq = max(1, _steps(MEMBRANE_EQ_FREQ_PS, dt_ps))
        (out / f"{memb_stage}.in").write_text(_rst(eq_tmpl.format(
            idx=n_eq_total, n=n_eq_total,
            label=(f"bilayer equilibration {_fmt_ns(memb_eq_ps / 1000.0)} ns, "
                   "no restraints (F566, Amber tutorial 38 08_npt_pbceq)"),
            temp=_num(temp), freq=memb_freq, nstlim=memb_steps,
            dt=_num(dt_ps),
            thermostat=_thermostat_block(thermostat, gamma_ln,
                                         BERENDSEN_TAU["eq"]),
            barostat=_barostat_block(barostat, taup_md, membrane=True),
            restraints="ntr=0,", nmropt=0, ewald=ewald, wt="", cut=cut),
            "eq"), encoding="utf-8", newline="\n")
        eq_names.append(f"{memb_stage}.in")
        LOG.info(
            "md-inputs: membrane system -> %s.in: %s ns of NPT WITHOUT "
            "positional restraints before production (nstlim=%d, a frame "
            "every %s ps), with the barostat of md.in. Source: Amber tutorial "
            "38, 08_npt_pbceq.in ('completing 5 ns of simulation in NPT'). "
            "Mixed bilayers can need far longer (LiveCoMS: 100+ ns; Lipid21: "
            "100 ns); 'molechestra analyze' checks whether the xy area reached a "
            "plateau (F567). Change it with --membrane-eq-ns.",
            memb_stage, _fmt_ns(memb_eq_ps / 1000.0), memb_steps,
            _fmt_ns(memb_freq * dt_ps))

    # ntwprt: write only the first N atoms into the trajectory. Since tleap
    # puts the solute first, N = atoms of the solute leaves a solute-only
    # trajectory. On 3ZDN that is 7483 out of 60903 (12 %), i.e. 8x less disk.
    n_prt, origin = _ntwprt(a, ctx.paths.prmtop)
    # production in chunks: md.in carries the steps of ONE chunk and the
    # orchestrator runs it n_chunks times chaining the .rst files
    n_chunks, chunk_steps, prod_real = _chunks(a, nstlim, prod_ns, dt_ps)
    chunk_ns = chunk_steps * dt_ps / 1000.0
    _guard_finished_chunks(ctx, chunk_steps, chunk_ns, n_chunks, dt_ps)
    # prod_label goes into the header line of md.in.tmpl
    prod_label = (
        f"{_fmt_ns(prod_real)} ns" if n_chunks == 1 else
        f"{_fmt_ns(chunk_ns)} ns per chunk x {n_chunks} chunks = "
        f"{_fmt_ns(prod_real)} ns")
    md_tmpl = (TEMPLATES / "md.in.tmpl").read_text(encoding="utf-8")
    # iwrap=1 wraps the coordinates pmemd WRITES (restart and trajectory:
    # wrap_molecules is called on a copy, runfiles.F90), while an &rst
    # distance is computed from raw coordinate differences, without imaging
    # (disnrg in nmr_lib.F90). Within one run that is harmless, but the next
    # production chunk starts from a wrapped restart, where the restrained
    # atoms may sit in different periodic images: the restraint would see a
    # distance of the order of the box and kick the system. With restraints
    # in production the restart is left unwrapped (iwrap=0); the analysis
    # already re-images (autoimage).
    iwrap = 0 if "prod" in rst_stages else 1
    (out / "md.in").write_text(_rst(
        md_tmpl.format(nstlim=chunk_steps, prod_label=prod_label, iwrap=iwrap,
                       dt=_num(dt_ps),
                       temp=_num(temp),
                       thermostat=_thermostat_block(thermostat, gamma_ln,
                                                    BERENDSEN_TAU["md"]),
                       barostat=_barostat_block(barostat, taup_md,
                                                membrane=membrane_system),
                       ntpr=ntpr, ntwr=ntwr, ntwx=ntwx, ntwe=ntwe,
                       skinnb=_num(MEMBRANE_SKINNB if membrane_system
                                   else 1.0),
                       cut=cut,
                       ntwprt=f" ntwprt={n_prt}," if n_prt else ""),
        "prod"), encoding="utf-8", newline="\n")

    rst_outputs, rst_inputs, rst_info = _write_restraints(
        ctx, out, rst_items, rst_stages, rst_sha)

    # orchestrator
    orch_tmpl = (TEMPLATES / "run_replicas.sh.tmpl").read_text(encoding="utf-8")
    clean = "0" if getattr(a, "no_clean", False) else "1"
    if n_chunks > 1 and clean == "1":
        # CLEAN deletes rep*/ at startup, which means it would delete the
        # chunks already done. With production in chunks that is not an option:
        # relaunching the script -which is exactly what the chunks are for-
        # would start from scratch every time, and in a SLURM chain it would
        # never finish.
        clean = "0"
        LOG.info("md-inputs: with --chunk-ns the orchestrator does NOT clean "
                 "up previous runs (CLEAN=0): being able to resume is the "
                 "whole point. To start from scratch, delete rep*/ by hand.")
    # F486: one ig per heat/eq stage, the same rule module (molechestra/seeds.py):
    # heat keeps the seed of the replica, eq stage n gets s_r + EQUIL_OFFSET +
    # n. Stages that already ran under finished production chunks keep the ig
    # they ran with (they are never redone there, F490).
    rep_names = [f"rep{i}" for i in range(1, replicas + 1)]
    stage_names = ["heat"] + [n[:-3] for n in eq_names]
    equil_fixed, equil_kept = _finished_equil_seeds(
        ctx, rep_names, stage_names, seeds, clean)
    equil_rec, equil_raised = seed_rule.equil_seeds(
        rep_names, seeds, stage_names, used=set(seeds), fixed=equil_fixed)
    # F585: the kept stages are those of the rep*/ of THIS work dir. The
    # orchestrator also runs other system folders (run --systems A B), whose
    # stages never ran here: they take the table of the rule, with nothing
    # kept (identical to equil_rec when nothing is kept).
    equil_fresh, _ = seed_rule.equil_seeds(
        rep_names, seeds, stage_names, used=set(seeds))
    LOG.info("md-inputs: heat/eq ig per stage (%s): %s%s", seed_rule.EQUIL_RULE,
             "; ".join(f"{rep} {', '.join(str(v) for v in row.values())}"
                       for rep, row in equil_rec.items()),
             f" ({equil_raised} raised to avoid a repeat)"
             if equil_raised else "")
    if equil_fresh != equil_rec:
        LOG.info("md-inputs: those kept ig are only for the rep*/ of %s; any "
                 "other system folder run by run_replicas.sh takes the rule "
                 "(F585): %s", ctx.work,
                 "; ".join(f"{rep} {', '.join(str(v) for v in row.values())}"
                           for rep, row in equil_fresh.items()))
    equil_all = (seed_rule.recorded(equil_rec)
                 | seed_rule.recorded(equil_fresh))
    # F485: one ig per production chunk (molechestra/seeds.py has the rule). The
    # table is written into the script, so a relaunch hands every chunk the
    # same ig again. It avoids every heat/eq ig as well (F486).
    # A GaMD run already done here keeps its ig, and production avoids it
    # (F493 second pass: with more chunks, chunk k could land on it).
    gamd_ran = _finished_gamd_seeds(ctx)
    prod_chunks = [list(range(1, n_chunks + 1)) for _ in seeds]
    # F537: the restart stretches of the eq stages of a membrane (F536) get
    # their own ig, from the same rule module; production avoids them too.
    box_restarts = MEMBRANE_BOX_RESTARTS if membrane_system else 0
    eq_stage_names = [n[:-3] for n in eq_names]
    restart_rec, restart_raised = seed_rule.restart_seeds(
        rep_names, seeds, eq_stage_names, box_restarts,
        used=set(seeds) | equil_all | set(gamd_ran.values()))
    if box_restarts:
        LOG.info("md-inputs: membrane system -> run_replicas.sh restarts an "
                 "eq stage up to %d times when pmemd.cuda halts on a box "
                 "change (F536); each restart stretch has its own ig (%s)%s",
                 box_restarts, seed_rule.RESTART_RULE,
                 f" ({restart_raised} raised to avoid a repeat)"
                 if restart_raised else "")
        LOG.info("md-inputs: membrane system -> the whole minimisation "
                 "(mini1-3) runs on the CPU engine (F535, Amber tutorial 38)")
    chunk_table, chunk_raised = seed_rule.chunk_seeds(
        seeds, prod_chunks,
        used=set(seeds) | equil_all
        | set(gamd_ran.values())
        | seed_rule.recorded_restarts(restart_rec))
    chunk_rec = seed_rule.as_record(
        [f"rep{i}" for i in range(1, replicas + 1)], prod_chunks, chunk_table)
    # F585: the script runs chunk_table in every folder (a finished chunk is
    # skipped, never rerun); the record of THIS work dir says what its
    # finished chunks ran with, and chunk_seeds_fresh what a folder that
    # never ran gets, when the two differ.
    chunk_fresh = seed_rule.as_record(
        [f"rep{i}" for i in range(1, replicas + 1)], prod_chunks, chunk_table)
    chunk_reused = _finished_chunk_seeds(ctx, chunk_rec)
    LOG.info("md-inputs: production ig per chunk (%s): %s%s",
             seed_rule.RULE,
             "; ".join(f"{rep} {', '.join(str(v) for v in row.values())}"
                       for rep, row in chunk_rec.items()),
             f" ({chunk_raised} raised to avoid a repeat)"
             if chunk_raised else "")
    # F595: the site gate of the orchestrator. ON only for a ligand left out
    # of the restraints; its config is written next to the .in files, so the
    # gate classifies the prmtop the way the F461 check does even on a
    # machine with no state.json.
    gate_conf = out / sitecheck.GATE_CONFIG
    if not free:
        site_gate = "none"
        gate_conf.unlink(missing_ok=True)
    elif getattr(a, "no_site_gate", False):
        site_gate = "off"
        gate_conf.unlink(missing_ok=True)
    else:
        from .analysis.config import topology_names
        site_gate = "on"
        names = topology_names(ctx)
        built_with = (ctx.state.data.get("stages", {}).get("assemble", {})
                      .get("extra", {}).get("cofactor_lib_resname"))
        if built_with and not names["cof_resname"]:
            # scientific review of 2026-12-09: the gate would count contacts
            # against the protein only, and 'analyze' run with --cofactor
            # against protein + cofactor. Said, not guessed.
            LOG.warning(
                "md-inputs: site gate (F595): the system was assembled with "
                "the cofactor %s, but this command does not name it "
                "(--cofactor / --cof-resname), so the gate counts the "
                "contacts of the free ligand against the protein ONLY. Pass "
                "the cofactor here, and the same to 'site-check'/'analyze', "
                "so that both measure against protein + cofactor.",
                built_with)
        gate_conf.write_text(json.dumps(
            sitecheck.gate_config(names, free), indent=2)
            + "\n", encoding="utf-8", newline="\n")
    # replace (not .format): the bash script has ${...} braces that would break
    # format
    orch = (orch_tmpl
            .replace("__SITE_GATE__", site_gate)
            .replace("__SITE_GATE_CONF__", str(gate_conf.resolve()))
            .replace("__ENGINE__", engine)
            .replace("__MINI1_ENGINE__", mini1_engine)
            .replace("__NREP__", str(replicas))
            .replace("__SEEDS__", " ".join(str(s) for s in seeds))
            .replace("__CHUNK_SEEDS__",
                     " ".join(str(v) for row in chunk_table for v in row))
            .replace("__EQ_SEEDS__",
                     " ".join(str(equil_rec[rep][st]) for rep in rep_names
                              for st in stage_names))
            .replace("__EQ_SEEDS_FRESH__",
                     " ".join(str(equil_fresh[rep][st]) for rep in rep_names
                              for st in stage_names))
            .replace("__WORK_DIR__", str(ctx.work.resolve()))
            .replace("__CLEAN__", clean)
            .replace("__MINI_CPU__", "1" if membrane_system else "0")
            .replace("__REF_PREV__", "1" if membrane_system else "0")
            .replace("__MOLECHESTRA_ROOT__", str(Path(__file__).resolve().parents[1]))
            .replace("__BOX_RESTARTS__", str(box_restarts))
            .replace("__RESTART_SEEDS__",
                     " ".join(str(v) for rep in rep_names
                              for st in eq_stage_names
                              for v in restart_rec[rep][st]))
            .replace("__EQ_STAGES__", " ".join(n[:-3] for n in eq_names))
            .replace("__NCHUNK__", str(n_chunks))
            .replace("__DISANG__", user_rst.DISANG_NAME if rst_items else "")
            .replace("__DISANG_PRMTOP_SHA__", rst_sha)
            .replace("__IN_DIR__", str(out.resolve())))
    run_path = out / "run_replicas.sh"
    run_path.write_text(orch, encoding="utf-8", newline="\n")
    make_executable(run_path)

    frames = chunk_steps // ntwx * n_chunks
    LOG.info("md-inputs: written mini1/2/3.in, heat.in, %s, md.in (prod=%s "
             "ns, nstlim=%d, md.in ntpr=%d ntwr=%d ntwx=%d ntwe=%d) + "
             "run_replicas.sh (engine=%s, %d replicas, seeds=%s)",
             "/".join(n[:-3] for n in eq_names),
             _fmt_ns(prod_ns), nstlim, ntpr, ntwr, ntwx, ntwe, engine,
             replicas, seeds)
    LOG.info("md-inputs: equilibration in %d stretches of %s ps, restraints %s "
             "kcal/mol (%s ps in total)", len(eq_stages),
             _fmt_ns(eq_ps_total / len(eq_stages)),
             " -> ".join(_num(w) for w in eq_stages), _fmt_ns(eq_ps_total))
    if memb_eq_ps:
        LOG.info("md-inputs: then eq%d = %s ps of bilayer equilibration without "
                 "restraints (F566)", len(eq_stages) + 1, _fmt_ns(memb_eq_ps))
    LOG.info("md-inputs: thermostat=%s%s, barostat=%s, T=%s K, dt=%s ps",
             thermostat,
             f" (gamma_ln={_num(gamma_ln)} ps^-1)" if thermostat == "langevin"
             else "",
             barostat, _num(temp), _num(dt_ps))
    LOG.info("md-inputs: %d replicas x %s ns = %s ns of sampling; %d frames "
             "per replica (one every %s ps)", replicas, _fmt_ns(prod_ns),
             _fmt_ns(prod_ns * replicas), frames, _fmt_ns(ntwx * dt_ps))
    if n_chunks > 1:
        LOG.info("md-inputs: production in %d chunks of %s ns (%d steps each) "
                 "-> rep*/md.001.nc ... md.%03d.nc. Each chunk is skipped if "
                 "it is already done, so the script can be relaunched after an "
                 "interruption.",
                 n_chunks, _fmt_ns(chunk_ns), chunk_steps, n_chunks)
        if abs(prod_real - prod_ns) > 1e-6:
            LOG.info("md-inputs: the real total comes to %s ns (the chunks are "
                     "all made equal and the steps are rounded).",
                     _fmt_ns(prod_real))

    # F493: the GaMD run of a replica is one more engine call from its last
    # eq restart, so it gets its own ig by the same rule: k = the chunk right
    # after the last production chunk of this md-inputs (a GaMD work dir is
    # never extended with 'continue', which refuses it), raised past every
    # ig already in this table (heat/eq seeds and production chunks).
    gamd_seeds = None
    if getattr(a, "gamd", False):
        g_table, _ = seed_rule.chunk_seeds(
            seeds, [[n_chunks + 1] for _ in seeds],
            used=set(seeds) | seed_rule.recorded(chunk_rec)
            | seed_rule.recorded(chunk_fresh)
            | equil_all | set(gamd_ran.values()))
        gamd_seeds = {f"rep{i}": gamd_ran.get(f"rep{i}", row[0])
                      for i, row in enumerate(g_table, start=1)}
    gamd_info = _gamd(a, out, chunk_steps, dt_ps, temp, thermostat,
                      barostat, gamma_ln, ntpr, n_prt,
                      seeds_by_rep=gamd_seeds, last_eq=eq_names[-1][:-3],
                      prmtop_name=ctx.paths.prmtop.name,
                      membrane_ntp3=membrane_system)

    systems = [str(s) for s in (getattr(a, "systems", None) or ["."])]
    slurm_path = _slurm(a, out, systems, n_chunks)

    if n_prt:
        total = _natom_prmtop(ctx.paths.prmtop)
        detail = (f" out of {total} ({100.0 * n_prt / total:.0f} %), "
                  f"the trajectory takes up {total / n_prt:.0f}x less"
                  if total else "")
        LOG.info("md-inputs: ntwprt=%d (%s) -> the production trajectory "
                 "carries only the first %d atoms%s. The .rst files still have "
                 "the whole system, so resuming works just the same.",
                 n_prt, origin, n_prt, detail)
        LOG.warning("md-inputs: with ntwprt the waters are NOT left in the "
                    "production trajectory. If you are going to need them "
                    "afterwards (hydrogen bonds with the solvent, waters of "
                    "the site), run with --ntwprt off.")
    if engine == "pmemd.cuda":
        LOG.info("md-inputs: note - pmemd.cuda is not in the free AmberTools; "
                 "use --engine sander for CPU tests.")

    ctx.state.record("md-inputs",
                     outputs=[out / n for n in
                              ("mini1.in", "mini2.in", "mini3.in", "heat.in",
                               *eq_names, "md.in", "run_replicas.sh")]
                     + ([slurm_path] if slurm_path else []) + rst_outputs
                     + ([gate_conf] if site_gate == "on" else []),
                     inputs=rst_inputs + ([ctx.paths.crystal_waters_json]
                                          if xtal else []),
                     extra={"prod_ns": prod_ns, "nstlim": nstlim,
                            "replicas": replicas, "engine": engine,
                            "mini1_engine": mini1_engine,
                            "seeds": seeds,
                            # F485: the ig each production chunk runs with
                            "chunk_seeds": chunk_rec,
                            "chunk_seed_rule": seed_rule.RULE,
                            "chunk_seeds_raised": chunk_raised,
                            "chunk_seeds_reused": chunk_reused,
                            # F486: the ig each heat/eq stage runs with
                            "equil_seeds": equil_rec,
                            "equil_seed_rule": seed_rule.EQUIL_RULE,
                            "equil_seeds_raised": equil_raised,
                            "equil_seeds_kept": equil_kept,
                            # F585: what any OTHER system folder of the
                            # orchestrator runs with, when it differs
                            **({"equil_seeds_fresh": equil_fresh}
                               if equil_fresh != equil_rec else {}),
                            **({"chunk_seeds_fresh": chunk_fresh}
                               if chunk_fresh != chunk_rec else {}),
                            # F535/F536/F537: membrane robustness of the
                            # orchestrator
                            "minimisation_cpu": membrane_system,
                            "box_restarts_max": box_restarts,
                            # F545: -ref of the restrained stages
                            "ref_coords": ("previous_stage" if membrane_system
                                           else "inpcrd"),
                            "restart_seeds": (restart_rec if box_restarts
                                              else None),
                            "restart_seed_rule": (seed_rule.RESTART_RULE
                                                  if box_restarts else None),
                            "restart_seeds_raised": restart_raised,
                            "ntpr": ntpr, "ntwr": ntwr,
                            "ntwx": ntwx, "ntwe": ntwe,
                            "salt_cation": cation, "salt_anion": anion,
                            "restraintmask": mask,
                            # F511: mini1/mini2 of a membrane hold the lipids
                            # too (equal to restraintmask without membrane)
                            "restraintmask_lipids_held": mask_held,
                            # F521: what the membrane protocol changed
                            "taup_eq": taup_eq if barostat == "berendsen"
                            else None,
                            "taup_md": taup_md if barostat == "berendsen"
                            else None,
                            "skinnb": MEMBRANE_SKINNB if membrane_system
                            else None,
                            "cut": MEMBRANE_CUT if membrane_system
                            else DEFAULT_CUT,
                            "heat_from_K": t_from, "heat_to_K": t_to,
                            "eq1_ramp_ps": (eq_ramp * dt_ps if membrane_system
                                            else None),
                            # F421: which ligand of the set was left free
                            "unrestrained_ligands": free,
                            # F595: on | off (--no-site-gate) | none
                            "site_gate": site_gate,
                            "crystal_water_residues": xtal,
                            "thermostat": thermostat, "gamma_ln": gamma_ln,
                            "barostat": barostat, "temp": temp, "dt_ps": dt_ps,
                            # F392: semi-isotropic coupling is what makes a
                            # bilayer run a bilayer; methods has to declare it
                            # without depending on md.in still being there
                            "ntp": 3 if membrane_system else 1,
                            "membrane": membrane_system,
                            "heat_ps": heat_ps, "eq_ps": eq_ps_total,
                            "eq_stages": list(eq_stages), "hmr": hmr,
                            # F566: the unrestrained NPT stage of a bilayer
                            # (None in water, 0.0 if turned off)
                            "membrane_eq_ps": memb_eq_ps,
                            "membrane_eq_stage": memb_stage,
                            "membrane_eq_freq_ps": (
                                memb_freq * dt_ps if memb_stage else None),
                            "frames_per_replica": frames,
                            "ntwprt": n_prt, "gamd": gamd_info,
                            "chunks": n_chunks,
                            "chunk_steps": chunk_steps,
                            "prod_ns_real": prod_real,
                            "iwrap": iwrap,
                            **rst_info})


def _record_measurement_choice(ctx, ligands: list[str]) -> None:
    """`--exclude-ligand` validated and written to `meta` (F446, scientific
    review of 2026-11-28).

    Two things that the split had broken, both here because this is the only
    place of the PREPARATION that still looks at the flag:

    * it is **validated** (`multilig.excluded`), so a typo, or a name that is
      not a ligand of this system, or one that leaves nothing to measure,
      aborts during the preparation and not hours later in `analyze`, after
      the GPU. Until 2026-11-27 `md-inputs` validated it as a side effect of
      using it; now it has to be done on purpose.
    * it is **persisted**. Before the split it reached `state.json` through
      `STAGE_ARGS['md-inputs']`; that is gone (it no longer changes a single
      .in file, F449), so the choice goes to `meta`, where it is not part of
      the identity of any stage and cannot re-run anything.
    """
    from . import multilig
    if not getattr(ctx.args, "exclude_ligand", None):
        return          # not asked here: an older value is left alone
    left_out = multilig.excluded(ctx.args, ligands)
    multilig.record_excluded(ctx, left_out)
    LOG.info("md-inputs: --exclude-ligand %s recorded in state.json: "
             "'analyze' will leave it out of what it MEASURES without the "
             "flag having to be repeated. It changes nothing of the MD.",
             " ".join(left_out) or "none")


def _unrestrained_ligands(ctx) -> tuple[list[str], dict[str, int]]:
    """`--unrestrained-ligand`: ligands of the set that are NOT held by the
    positional restraints, validated against the ligands of THIS system AND
    against the prmtop. Returns (resnames, {resname: residues in the prmtop}).

    F446: until 2026-11-27 this was `--exclude-ligand`, the SAME flag that
    chooses what `analyze` measures. The scientific review was right that a
    choice of analysis must not change the ensemble that is sampled, so the
    two were split. The old flag is still valid and still means something -it
    just does not reach the restraints any more- and saying so is the only way
    an old command line cannot change the protocol in silence.

    The count is not decoration: the mask only frees what it names, so a
    resname that is not in the prmtop would free NOTHING while the log said
    the opposite. It aborts instead (same criterion as F383, which measures
    the crystal waters against the prmtop instead of assuming them)."""
    from . import multilig
    a = ctx.args
    main = (getattr(a, "resname", None)
            or ctx.state.data.get("meta", {}).get("ligand_resname") or "LIG")
    ligands = multilig.ligands_of(main, multilig.resnames_in_system(ctx))
    free = multilig.unrestrained(a, ligands)
    _record_measurement_choice(ctx, ligands)
    if not free and getattr(a, "exclude_ligand", None):
        named = " ".join(str(x).upper() for x in a.exclude_ligand)
        LOG.warning(
            "md-inputs: --exclude-ligand %s no longer takes that ligand out "
            "of the positional restraints (F446, 2026-11-27): it only decides "
            "what 'analyze' MEASURES, because a choice of analysis must not "
            "change the ensemble that is sampled. Every solute is restrained "
            "in this run, as in a run without the flag. If you wanted it free "
            "during minimisation, heating and equilibration, that is now "
            "--unrestrained-ligand %s.", named, named)
    if not free:
        return [], {}
    prmtop = ctx.paths.prmtop
    if not Path(prmtop).exists():
        LOG.warning(
            "md-inputs: --unrestrained-ligand %s: %s has not been written "
            "yet, so it cannot be checked that those residues exist with that "
            "name. The mask only frees what it names.",
            " ".join(free), Path(prmtop).name)
        return free, {}
    from . import prmtop as prmtop_io
    labels = prmtop_io.residue_labels(prmtop)
    found = {rn: sum(1 for lab in labels if lab.upper() == rn) for rn in free}
    missing = [rn for rn, n in found.items() if not n]
    if missing:
        raise PreflightError(
            f"[md-inputs] --unrestrained-ligand {' '.join(missing)}: there is "
            f"no residue with that name in {Path(prmtop).name}, so the "
            "restraint mask would free NOTHING and the log would say the "
            "opposite.\n  Non-standard resnames in the topology: "
            + ", ".join(sorted(set(labels) - {"WAT"}))[:200]
            + "\n  Check the resname, or that this is the prmtop of this "
              "system.")
    return free, found


def _warn_initial(items: list[dict], stages: tuple[str, ...],
                  mask: str) -> None:
    """Logs where each restraint starts and warns when it starts outside its
    window in stages that also carry the positional restraints (ntr=1 on
    everything but the solvent): those hold the solute near the starting
    structure, so the restraint may not reach its window before they are
    released."""
    positional = [s for s in stages if s in ("min", "heat", "eq")]
    for n, r in enumerate(items, 1):
        v = r.get("initial")
        if v is None:
            continue
        unit = user_rst.UNITS[r["type"]][0]
        if r["type"] == "torsion":
            # the same shift tornrg does: to within +-180 of the centre
            centre = (r["r2"] + r["r3"]) / 2.0
            v = v + 360.0 * round((centre - v) / 360.0)
        inside = r["r2"] <= v <= r["r3"]
        LOG.info("md-inputs: restraint %d starts at %s %s (window %s-%s)%s.",
                 n, _num(v), unit, _num(r["r2"]), _num(r["r3"]),
                 "" if inside else ", OUTSIDE it")
        if not inside and positional:
            LOG.warning(
                "md-inputs: restraint %d starts outside its window and acts "
                "in %s, where the positional restraints hold the solute near "
                "the starting structure: if its atoms are in the "
                "restraintmask of this run ('%s'), the two pull against each "
                "other and the window may not be reached before the "
                "positional ones are released. Check the restraint energy in "
                "the .out files.",
                n, ", ".join(positional), mask)


def _write_restraints(ctx, out: Path, items: list[dict],
                      stages: tuple[str, ...], prmtop_sha: str = ""):
    """Writes restraints.disang (or removes a stale one) and keeps a copy of
    --restraints-file in the work dir. Returns (outputs, inputs, state
    extra)."""
    a = ctx.args
    dst = out / user_rst.DISANG_NAME
    if not items:
        if dst.is_file():
            # a DISANG left from an earlier run with restraints: no .in names
            # it any more, but in the folder it would look as if it applied
            dst.unlink()
            LOG.info("md-inputs: %s removed (this run has no user "
                     "restraints).", dst.name)
        return [], [], {"restraints": [], "restraint_stages": []}

    dst.write_text(user_rst.disang_text(items, prmtop_sha), encoding="utf-8",
                   newline="\n")
    inputs_rec = []
    f = getattr(a, "restraints_file", None)
    if f:
        from . import inputs
        inputs_rec.append(inputs.persist(
            ctx.work, Path(f), inputs.RESTRAINTS_STEM, stage="md-inputs",
            what="the restraints file (--restraints-file)"))
    for n, r in enumerate(items, 1):
        length, force = user_rst.UNITS[r["type"]]
        LOG.info("md-inputs: restraint %d (%s): %s; flat %s-%s %s, walls "
                 "r1=%s r4=%s %s, rk2=%s rk3=%s %s", n, r["type"],
                 " - ".join(r["atom_labels"]), _num(r["r2"]), _num(r["r3"]),
                 length, _num(r["r1"]), _num(r["r4"]), length,
                 _num(r["rk2"]), _num(r["rk3"]), force)
    LOG.info("md-inputs: %d user restraint(s) in %s (nmropt=1 + DISANG) "
             "applied in: %s. Amber convention: E = k (r - r2)^2, WITHOUT a "
             "1/2 factor.", len(items), dst.name, ", ".join(stages))
    grouped = [r for r in items if any(r.get("groups") or [])]
    if grouped:
        # F415: declared, not assumed. The GPU chapter of the Amber 26 manual
        # (24.6.1) refuses nmropt > 1 and allows nmropt = 1 for features that
        # do not change the force-field parameters (it names umbrella sampling
        # and Jarzynski); it says nothing about GROUP restraints, and molechestra
        # has not run one on pmemd.cuda.
        LOG.warning(
            "md-inputs: this set has GROUP (centre-of-mass) restraints "
            "(iat < 0 + igr). The Amber 26 manual does NOT say whether "
            "pmemd.cuda supports them and molechestra has not verified it on a "
            "GPU: check the 'NMR restraints' energy of the first .out "
            "against the step-0 value of a short sander run before trusting "
            "a long pmemd.cuda run.")
        # ... and the manual lists groups in angles and torsions next to two
        # restraint types it marks 'sander only', so pmemd is not covered
        # there either (F415 review)
        bent = sorted({r["type"] for r in grouped if r["type"] != "dist"})
        if bent:
            LOG.warning(
                "md-inputs: and there is a group in a %s: the sentence that "
                "allows groups in angles and torsions (manual 31.1, p. 673) "
                "lists them beside restraint types marked 'sander only'. A "
                "group in a DISTANCE is the manual's own worked example; in "
                "an angle or a torsion it is not verified in pmemd either. "
                "The same step-0 comparison against sander settles it.",
                " and a ".join(bent))
    if "prod" in stages:
        LOG.warning("md-inputs: the restraints also act in PRODUCTION: what "
                    "is sampled is the RESTRAINED ensemble. md.in goes with "
                    "iwrap=0 (a wrapped restart can split the restrained "
                    "atoms across periodic images, and &rst distances are "
                    "not imaged).")
    return ([dst], inputs_rec,
            {"restraints": user_rst.summary(items, stages),
             "restraint_stages": list(stages),
             "restraints_prmtop_sha256": prmtop_sha,
             "restraints_source": user_rst.SOURCE})


def _gamd(a, out: Path, prod_steps: int, dt_ps: float, temp: float,
          thermostat: str, barostat: str, gamma_ln: float,
          ntpr: int, n_prt: int, membrane_ntp3: bool = False, *,
          seeds_by_rep: dict[str, int] | None = None, last_eq: str = "eq5",
          prmtop_name: str = "SYS.prmtop"):
    """--gamd: writes gamd.in (production with a boost) and the warning beside
    it.

    It is a SEPARATE file from md.in, not a replacement: a GaMD run and a
    conventional one answer different questions and it is handy to be able to
    do both on the same system. The orchestrator still uses md.in; gamd.in is
    run by hand, which is the right thing for something that needs reweighting
    afterwards.

    F493: nothing substitutes IG_PLACEHOLDER in gamd.in (run_replicas.sh does
    not use it), and the README told the user to run it as it is. sander 26
    aborts on an `ig=IG_PLACEHOLDER` line with "error in reading namelist
    cntrl" and reads the same input with an integer there (measured on
    md.in; pmemd was not tried). So each replica gets
    its own runnable input, gamd.repN.in, with the concrete ig of
    `seeds_by_rep` (computed by md_inputs with the rule of molechestra/seeds.py and
    recorded); gamd.in stays as the template, with the placeholder, and says
    so in its first line."""
    if not getattr(a, "gamd", False):
        return None
    if not seeds_by_rep:
        raise ValueError("_gamd: one ig per replica (seeds_by_rep) is needed")
    from . import gamd as G

    p = G.parameters(a, dt_ps, prod_steps, temp)
    tmpl = (TEMPLATES / "gamd.in.tmpl").read_text(encoding="utf-8")
    # `etapa` and `descripcion` are the placeholders of the header line of
    # the template
    fields = dict(
        etapa="production",
        descripcion=(f"cMD {p['cmd_ns']:g} ns + boost {p['eq_ns']:g} ns + "
                     "production"),
        freq=ntpr, nstlim=p["ntcmd"] + p["nteb"] + prod_steps,
        dt=_num(dt_ps), temp=_num(temp),
        thermostat=_thermostat_block(thermostat, gamma_ln,
                                     BERENDSEN_TAU["md"]),
        barostat=_barostat_block(barostat, MEMBRANE_TAUP if membrane_ntp3
                                 else BERENDSEN_TAU["md"],
                                 membrane=membrane_ntp3),
        # F521: the same skin as md.in of a membrane
        skinnb=_num(MEMBRANE_SKINNB if membrane_ntp3 else 1.0),
        cut=_num(MEMBRANE_CUT if membrane_ntp3 else DEFAULT_CUT),
        ntwprt=f" ntwprt={n_prt}," if n_prt else "",
        igamd=p["igamd"], ie=p["ie"],
        # irest_gamd=0: the boost parameters are computed in this very run. To
        # CONTINUE a GaMD one it has to be set to 1 and the gamd_restart.dat
        # kept, or the boost would be recomputed from scratch.
        irest_gamd=0,
        ntcmd=p["ntcmd"], nteb=p["nteb"], ntave=p["ntave"],
        ntcmdprep=p["ntcmdprep"], ntebprep=p["ntebprep"],
        sigma0p=_num(p["sigma0p"]), sigma0d=_num(p["sigma0d"]))
    (out / "gamd.in").write_text(tmpl.format(
        **fields, ig="IG_PLACEHOLDER",
        ig_note="TEMPLATE, do not run it: ig is a placeholder; run "
                "gamd.repN.in, one per replica, see GAMD_README.md"),
        encoding="utf-8", newline="\n")
    for rep, ig in seeds_by_rep.items():
        (out / f"gamd.{rep}.in").write_text(tmpl.format(
            **fields, ig=ig,
            ig_note=f"{rep}, ig={ig} (molechestra/seeds.py, recorded in "
                    "state.json)"),
            encoding="utf-8", newline="\n")

    warnings = G.warning(p)
    how_to_run = [
        "## How to run it",
        "",
        "One input per replica, `gamd.repN.in`, each with its own `ig` "
        "(recorded in state.json, `md-inputs` -> `gamd.seeds`). `gamd.in` "
        "is the template: its `ig=IG_PLACEHOLDER` is not a number (sander "
        "26 aborts on such a line with 'error in reading namelist cntrl').",
        "",
        "```bash",
        f"# from the .rst of the last equilibration stage ({last_eq}) of "
        "each replica",
    ]
    for rep in seeds_by_rep:
        how_to_run += [
            f"pmemd.cuda -O -i gamd.{rep}.in -o {rep}/gamd.out "
            f"-p {prmtop_name} \\",
            f"           -c {rep}/{last_eq}.rst -r {rep}/gamd.rst "
            f"-x {rep}/gamd.nc \\",
            f"           -gamd {rep}/gamd.log",
        ]
    how_to_run.append("```")
    (out / "GAMD_README.md").write_text(
        "# GaMD: read before interpreting anything\n\n"
        + "\n\n".join(warnings) + "\n\n"
        + "\n".join(how_to_run) + "\n",
        encoding="utf-8", newline="\n")

    for line in warnings:
        LOG.warning("md-inputs: %s", line)
    LOG.info("md-inputs: gamd.in and GAMD_README.md written (separate from "
             "md.in: a conventional run and a GaMD one answer different "
             "questions)")
    return {"igamd": p["igamd"], "ie": p["ie"], "sigma0": p["sigma0p"],
            "ntcmd": p["ntcmd"], "nteb": p["nteb"], "ntave": p["ntave"],
            "cmd_ns": p["cmd_ns"], "eq_ns": p["eq_ns"],
            # F493: the ig of the GaMD run of each replica
            "seeds": dict(seeds_by_rep),
            "seed_rule": seed_rule.RULE + "; the GaMD run of a replica takes "
                         "k = its last production chunk + 1"}


def _chunks(a, nstlim: int, prod_ns: float, dt_ps: float
            ) -> tuple[int, int, float]:
    """--chunk-ns -> (n_chunks, steps per chunk, real ns of production).

    The chunks are ALL MADE EQUAL: instead of N full chunks plus a short tail,
    the total is spread over ceil(prod/chunk) chunks. That way there is one
    single `md.in` and not a special one for the last piece.

    Since the steps per chunk are rounded up, the real production can overshoot
    what was asked for by less than `n_chunks` steps (tenths of a fs): the real
    total is returned so that it can be reported without lying."""
    chunk_ns = getattr(a, "chunk_ns", None)
    if not chunk_ns:
        return 1, nstlim, prod_ns
    chunk_ns = float(chunk_ns)
    if chunk_ns <= 0:
        raise PreflightError("--chunk-ns has to be > 0 (or be left out).")
    if chunk_ns >= prod_ns:
        LOG.info("md-inputs: --chunk-ns %s >= --prod-ns %s: a single chunk.",
                 _fmt_ns(chunk_ns), _fmt_ns(prod_ns))
        return 1, nstlim, prod_ns
    n = int(-(-prod_ns // chunk_ns))            # ceil
    steps = -(-nstlim // n)                     # ceil, so as not to fall short
    return n, steps, steps * n * dt_ps / 1000.0


def _finished_chunk_seeds(ctx, chunk_rec: dict) -> int:
    """F485: the record has to say the ig a chunk RAN with, not the one the
    new script would give it. Chunks already finished in this work dir are
    skipped by the orchestrator (CLEAN=0), so their entry is taken from the
    previous record: its chunk_seeds if it had them, and otherwise the seed of
    the replica, which is what every chunk ran with before F485. Corrects
    `chunk_rec` in place and returns how many chunks ran with the replica
    seed (0 = every chunk has its own ig)."""
    prev = (ctx.state.data.get("stages", {}).get("md-inputs", {})
            .get("extra", {}) or {})
    prev_rec = prev.get("chunk_seeds") or {}
    prev_seeds = prev.get("seeds") or []
    reused = 0
    for rep, done in _finished_chunks(ctx.work).items():
        row = chunk_rec.get(rep)
        if row is None:
            continue
        i = int(rep[3:]) - 1 if rep[3:].isdigit() else -1
        for k in done:
            tag = f"{k:03d}"
            if tag not in row:
                continue
            if tag in (prev_rec.get(rep) or {}):
                row[tag] = int(prev_rec[rep][tag])
                if 0 <= i < len(prev_seeds) and row[tag] == int(prev_seeds[i]):
                    reused += 1
            elif 0 <= i < len(prev_seeds):
                row[tag] = int(prev_seeds[i])
                reused += 1
    if reused:
        LOG.warning(
            "md-inputs: %d production chunk(s) already finished here ran with "
            "the seed of their replica (script older than F485, one ig per "
            "replica and not per chunk). state.json records that, and "
            "'methods' says so; the chunks still to run get their own ig.",
            reused)
    return reused


def _finished_gamd_seeds(ctx) -> dict[str, int]:
    """F493: {rep: ig} of the GaMD runs already done in the work dir
    (rep*/gamd.log, .out or .nc present), taken from the previous record, or
    from the effective input gamd.repN.in if the record has none. Regenerating
    md-inputs must neither change the ig recorded for them nor hand it to a
    production chunk."""
    prev = (ctx.state.data.get("stages", {}).get("md-inputs", {})
            .get("extra", {}) or {})
    prev_g = ((prev.get("gamd") or {}).get("seeds") or {})
    out: dict[str, int] = {}
    for d in sorted(ctx.work.glob("rep*")):
        if not d.is_dir() or not any((d / f"gamd.{x}").is_file()
                                     for x in ("log", "out", "nc")):
            continue
        ig = prev_g.get(d.name)
        if ig is None:
            ig = _ig_of(ctx.work / f"gamd.{d.name}.in")
        if ig is not None:
            out[d.name] = int(ig)
    return out


def _ig_of(path: Path) -> int | None:
    """The ig written in an effective input (rep*/heat.in, rep*/eqN.in), or
    None if there is no such file or no concrete ig in it."""
    import re as _re
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = _re.search(r"(?:^|[\s,])ig\s*=\s*(-?\d+)", text)
    return int(m.group(1)) if m else None


def _finished_equil_seeds(ctx, reps: list[str], stages: list[str],
                          seeds: list[int], clean: str
                          ) -> tuple[dict[str, dict[str, int]], int]:
    """F486: the ig of the heat/eq stages that already ran and will NOT be
    redone, so the record (and the script) keep the ig they ran with.

    Only for replicas with finished production chunks in the work dir and
    with CLEAN=0: there a stage is skipped or the script aborts (F490), never
    redone, so a new ig would be a false record (and would make the .prov of
    F490 stop matching). Without chunks a stage that has to be redone takes
    the new rule; with CLEAN=1 everything is redone anyway.

    The ig a stage ran with is read from its effective input, rep*/<stage>.in
    (the file the engine was given with -i); failing that, from the previous
    record (equil_seeds); failing that, the seed of the replica, which is what
    every script before F486 used. Returns {rep: {stage: ig}} and how many of
    those ig differ from what the rule would give now (0 = none)."""
    if clean != "0":
        return {}, 0
    prev = (ctx.state.data.get("stages", {}).get("md-inputs", {})
            .get("extra", {}) or {})
    prev_rec = prev.get("equil_seeds") or {}
    fixed: dict[str, dict[str, int]] = {}
    finished = _finished_chunks(ctx.work)
    for i, rep in enumerate(reps):
        if not finished.get(rep):
            continue
        d = ctx.work / rep
        for stage in stages:
            if not (d / f"{stage}.rst").is_file():
                continue
            ig = _ig_of(d / f"{stage}.in")
            if ig is None:
                ig = (prev_rec.get(rep) or {}).get(stage)
            if ig is None:
                ig = seeds[i]
            fixed.setdefault(rep, {})[stage] = int(ig)
    fresh, _ = seed_rule.equil_seeds(reps, seeds, stages, used=set(seeds))
    kept = sum(1 for rep, row in fixed.items() for st, ig in row.items()
               if fresh[rep][st] != ig)
    if kept:
        LOG.warning(
            "md-inputs: %d heat/eq stage(s) under production chunks already "
            "finished here ran with an ig other than the one of the per-stage "
            "rule (before F486 every stage used the seed of its replica). "
            "state.json records the ig they ran with, and 'methods' says so.",
            kept)
    return fixed, kept


def _finished_chunks(work: Path) -> dict[str, list[int]]:
    """{replica: numbers of the production chunks already finished}.

    The criterion is the orchestrator's own one: `rep*/md.NNN.rst` exists =
    that chunk finished (it is renamed from .tmp only when the engine ends).
    """
    import re as _re
    pattern = _re.compile(r"^md\.(\d+)\.rst$")
    out: dict[str, list[int]] = {}
    for rep in sorted(p for p in work.glob("rep*") if p.is_dir()):
        done = sorted(int(m.group(1)) for m in
                      (pattern.match(f.name) for f in rep.glob("md.*.rst"))
                      if m)
        if done:
            out[rep.name] = done
    return out


def _guard_finished_chunks(ctx, chunk_steps: int, chunk_ns: float,
                           n_chunks: int, dt_ps: float) -> None:
    """F470: aborts if this md.in would change the LENGTH of a chunk on a
    production that already has chunks finished.

    `_chunks` spreads `--prod-ns` over equal chunks, so the length of a chunk
    is `prod/ceil(prod/chunk)` and not `--chunk-ns` unless one divides the
    other. Extending a run (`--prod-ns 100` -> `200` with the same
    `--chunk-ns 30`) therefore went from 4 chunks of 25 ns to 7 of 28.57: the
    orchestrator skips the 4 that are already done -they exist- and runs 3 of
    the new length, so the production ends up at 185.7 ns while `state.json`,
    `methods` and the report say 200. Nothing warns, because every piece is
    doing what it was told.

    The guard only fires when there ARE finished chunks: preparing a system
    that has not run yet is not an extension.
    """
    done = _finished_chunks(ctx.work)
    if not done:
        return
    previous = (ctx.state.data.get("stages", {}).get("md-inputs", {})
                .get("extra", {}) or {}).get("chunk_steps")
    if previous is None:
        md_in = ctx.work / "md.in"
        if md_in.is_file():
            import re as _re
            m = _re.search(r"\bnstlim\s*=\s*(\d+)", md_in.read_text())
            previous = int(m.group(1)) if m else None
    highest = max(max(v) for v in done.values())
    if previous is not None and int(previous) != int(chunk_steps):
        old_ns = int(previous) * dt_ps / 1000.0
        raise PreflightError(
            f"[md-inputs] this would change the LENGTH of a production chunk "
            f"({_fmt_ns(old_ns)} ns -> {_fmt_ns(chunk_ns)} ns, nstlim "
            f"{previous} -> {chunk_steps}) on a production that already has "
            f"chunks finished ({', '.join(f'{k}: {len(v)}' for k, v in done.items())}).\n"
            "  The orchestrator skips the chunks that are already there, so "
            "the run would end up mixing two chunk lengths and the total ns "
            "recorded would not be the one that was simulated.\n"
            "  To ADD ns to a production that has already run, use "
            "'molechestra continue --add-ns N': it keeps the chunk that is in use "
            "and writes down where the new segment starts.\n"
            "  To re-prepare from scratch, move rep*/ out of the way first.")
    if n_chunks < highest:
        LOG.warning(
            "md-inputs: there are production chunks up to md.%03d and this "
            "configuration only asks for %d: the ones beyond that are left on "
            "disk and nothing is going to use them. 'analyze' DOES read them "
            "(it takes every rep*/md.*.nc).", highest, n_chunks)


def _slurm(a, out: Path, systems: list[str], n_chunks: int) -> Path | None:
    """Writes submit.slurm if --slurm was asked for."""
    if not getattr(a, "slurm", False):
        return None
    import os

    conda_sh = ""
    prefix = os.environ.get("CONDA_PREFIX", "")
    if prefix:
        # .../envs/<name>/ -> .../etc/profile.d/conda.sh of the installation
        base = Path(prefix)
        root = base.parent.parent if base.parent.name == "envs" else base
        conda_sh = str(root / "etc" / "profile.d" / "conda.sh")
    env = os.environ.get("CONDA_DEFAULT_ENV", "molechestra")

    account = getattr(a, "slurm_account", None)
    tmpl = (TEMPLATES / "submit.slurm.tmpl").read_text(encoding="utf-8")
    txt = (tmpl
           .replace("__JOBNAME__", getattr(a, "system_name", None) or "molechestra")
           .replace("__PARTITION__", getattr(a, "slurm_partition", None) or "gpu")
           .replace("__GRES__", getattr(a, "slurm_gres", None) or "gpu:1")
           .replace("__CPUS__", str(getattr(a, "slurm_cpus", None) or 4))
           .replace("__TIME__", getattr(a, "slurm_time", None) or "24:00:00")
           .replace("__ACCOUNT__",
                    f"#SBATCH --account={account}" if account else
                    "# #SBATCH --account=YOUR_ACCOUNT   # uncomment if your queue asks for it")
           .replace("__CHAIN__", str(getattr(a, "slurm_chain", None) or 0))
           .replace("__SYSTEMS__", " ".join(f'"{s}"' for s in systems))
           .replace("__CONDA_SH__", conda_sh)
           .replace("__ENV__", env))
    dst = out / "submit.slurm"
    dst.write_text(txt, encoding="utf-8", newline="\n")

    chain = int(getattr(a, "slurm_chain", None) or 0)
    if n_chunks <= 1 and chain > 0:
        LOG.warning(
            "md-inputs: you asked for --slurm-chain %d but the production is a "
            "single chunk. Without --chunk-ns, a job cut off by the walltime "
            "STARTS AGAIN from scratch and the chain never moves forward.",
            chain)
    LOG.info("md-inputs: %s written (partition=%s, gres=%s, time=%s, "
             "chain=%d). Send it with 'sbatch submit.slurm' from %s.",
             dst.name, getattr(a, "slurm_partition", None) or "gpu",
             getattr(a, "slurm_gres", None) or "gpu:1",
             getattr(a, "slurm_time", None) or "24:00:00", chain, out)
    LOG.warning("md-inputs: check the #SBATCH headers of %s before sending it: "
                "partition, account and GPU resource change from cluster to "
                "cluster.", dst.name)
    return dst


def _natom_prmtop(prmtop: Path) -> int | None:
    """NATOM of the prmtop, only to be able to say how much ntwprt saves."""
    try:
        from .s10_validate import _natom_prmtop as read_natom
        return read_natom(Path(prmtop))
    except Exception:                            # pragma: no cover - cosmetic  # noqa: BLE001
        return None


def solute_atoms(prmtop: Path) -> int | None:
    """How many atoms of the prmtop are solute (everything before the solvent).

    It is what `ntwprt` needs, which writes **only the first N atoms** of the
    prmtop into the trajectory. It works because tleap builds the system in
    this order: `loadpdb complex.pdb` (protein, cofactor, ligand, structural
    ions), then `addions`, then `solvateoct` and finally the salt (ions that
    replace waters). That is, the solute is ALWAYS the initial block. Verified
    on 3ZDN (7483 of 60903 atoms) and 5G6R (8795 of 87337): after the cut only
    WAT, Na+ and Cl- are left. The kept crystallographic waters are NOT in that
    block: tleap moves every WAT after the salt (measured on 1CA2: the Zn water
    is residue 306, after the salt 258-305; F383), so with `--ntwprt auto`
    they are not written to the trajectory: use `--ntwprt off` to follow them.

    It returns None if it finds no solvent (a system in vacuum) or if the
    prmtop cannot be read: in both cases trimming would be guessing."""
    from . import prmtop as prmtop_io
    try:
        labels = prmtop_io.residue_labels(prmtop)
        pointers = prmtop_io.residue_pointers(prmtop)
    except (OSError, ValueError):
        return None
    if not labels or len(pointers) != len(labels):
        return None
    first = next((i for i, r in enumerate(labels) if r in BULK_SOLVENT),
                 None)
    if first is None or first == 0:
        return None
    # RESIDUE_POINTER is 1-based and points at the FIRST atom of each residue
    return pointers[first] - 1


def _ntwprt(a, prmtop: Path, natom_total: int | None = None) -> tuple[int, str]:
    """--ntwprt auto|off|N -> (value for md.in, explanation for the log).

    `ntwprt=0` is the AMBER default and means "write every atom".
    """
    spec = getattr(a, "ntwprt", None)
    if spec is None or str(spec).lower() in ("off", "no", "0", "todos", "all"):
        return 0, ""
    if str(spec).lower() == "auto":
        n = solute_atoms(prmtop)
        if n is None:
            LOG.warning(
                "md-inputs: --ntwprt auto could not work out how many atoms "
                "are solute in %s (the solvent block was not found). The "
                "trajectory is going to carry the whole system; use "
                "--ntwprt N if you know the number.", prmtop.name)
            return 0, ""
        return n, "auto"
    try:
        n = int(spec)
    except (TypeError, ValueError):
        raise PreflightError(
            f"--ntwprt '{spec}' is not valid. Use 'auto' (it works out the "
            "solute from the prmtop), 'off' (every atom) or a number of "
            "atoms.")
    if n < 1:
        raise PreflightError("--ntwprt has to be >= 1 (or 'off').")
    return n, "by hand"


def _eq_stages(a) -> tuple[float, ...]:
    """Restraint weights of each equilibration stretch, in kcal/mol A^2."""
    spec = getattr(a, "eq_stages", None)
    if not spec:
        return DEFAULT_EQ_STAGES
    try:
        weights = tuple(float(x) for x in str(spec).replace(",", " ").split())
    except ValueError as e:
        raise PreflightError(
            f"[md-inputs] --eq-stages '{spec}' is not a list of numbers "
            f"(e.g. '5,2,1,0.5,0'): {e}") from e
    if not weights:
        raise PreflightError("[md-inputs] --eq-stages is empty.")
    if any(w < 0 for w in weights):
        raise PreflightError(
            f"[md-inputs] --eq-stages has negative weights: {weights}")
    if list(weights) != sorted(weights, reverse=True):
        LOG.warning("md-inputs: --eq-stages %s is not decreasing. The point of "
                    "the ramp is to RELEASE the solute bit by bit; what you "
                    "asked for is respected.", list(weights))
    if weights[-1] > 0:
        LOG.warning("md-inputs: the equilibration ends with restraints of %s "
                    "kcal/mol. Production starts with no restraints, so the "
                    "solute is going to get the shove anyway; add a 0 at the "
                    "end of --eq-stages.", _num(weights[-1]))
    return weights


def _eq_ps(a) -> float:
    """TOTAL length of the equilibration in ps (spread over the stretches)."""
    return _positive_ps(getattr(a, "eq_ps", None), EQ_PS, "--eq-ps")


def _membrane_eq_ps(a, membrane_system: bool) -> float | None:
    """F566: length (ps) of the unrestrained NPT stage of a bilayer.

    None for a water system (the flag is ignored there: nothing changes);
    0.0 if --membrane-eq-ns 0 turned it off, with a WARNING."""
    v = getattr(a, "membrane_eq_ns", None)
    if not membrane_system:
        if v is not None:
            LOG.warning("md-inputs: --membrane-eq-ns %s ignored: this is not "
                        "a --membrane system.", _num(float(v)))
        return None
    ns = MEMBRANE_EQ_NS if v is None else float(v)
    if ns < 0:
        raise PreflightError(
            f"[md-inputs] --membrane-eq-ns has to be >= 0 ({_num(ns)} was "
            "asked for).")
    if ns == 0:
        LOG.warning(
            "md-inputs: --membrane-eq-ns 0: the bilayer goes into production "
            "right after the restrained ramp (%s ps of NPT). F546 measured "
            "the xy area still falling through a whole 2 ns production after "
            "that; Amber tutorial 38 runs 5 ns of NPT before production.",
            _fmt_ns(_eq_ps(a)))
        return 0.0
    return ns * 1000.0


def _heat_ps(a, membrane_system: bool = False) -> float:
    """Length of the heating in ps (F521: 5 ps by default for a membrane)."""
    return _positive_ps(getattr(a, "heat_ps", None),
                        MEMBRANE_HEAT_PS if membrane_system else HEAT_PS,
                        "--heat-ps")


def _positive_ps(v, default: float, flag: str) -> float:
    if v is None:
        return default
    v = float(v)
    if v <= 0:
        raise PreflightError(
            f"[md-inputs] {flag} has to be > 0 ({v} was asked for).")
    return v


def _timestep(a, ctx):
    """Time step (ps) and whether the topology is repartitioned (HMR).

    Order: --dt wins; if not, 4 fs when the prmtop comes repartitioned and 2 fs
    otherwise. Whether the topology is repartitioned is known from --hmr or
    from what 'tleap' noted down in state.json, which is the source of truth
    when md-inputs is run on its own.
    """
    tleap_extra = (ctx.state.data.get("stages", {}).get("tleap", {})
                   .get("extra", {}))
    hmr_state = tleap_extra.get("hmr")
    hmr = bool(getattr(a, "hmr", False)) or bool(hmr_state)

    if getattr(a, "hmr", False) and hmr_state is False:
        LOG.warning("md-inputs: --hmr was asked for but 'tleap' ran WITHOUT "
                    "repartitioning masses in this work dir. If the prmtop is "
                    "not repartitioned, dt=0.004 is going to blow it up: run "
                    "'tleap --hmr' again or drop --hmr from here.")

    dt = getattr(a, "dt", None)
    if dt is None:
        return (HMR_DT_PS if hmr else DEFAULT_DT_PS), hmr

    dt = float(dt)
    if dt <= 0:
        raise PreflightError(
            f"[md-inputs] --dt has to be > 0 ps ({dt} was asked for).")
    if dt > DEFAULT_DT_PS and not hmr:
        LOG.warning("md-inputs: --dt %g ps without repartitioned masses. With "
                    "SHAKE on the H the stable limit is 0.002; above that "
                    "'tleap --hmr' is needed. What you asked for is "
                    "respected.", dt)
    if dt > HMR_DT_PS:
        LOG.warning("md-inputs: --dt %g ps is higher than the 0.004 that HMR "
                    "enables. Check it before burning GPU time.", dt)
    return dt, hmr


def _ensemble_opts(a):
    """Thermostat, barostat, gamma_ln and temperature, validated.

    They are validated here (and not in preflight) because a misspelt name has
    to stop BEFORE writing an .in with an ntt that is not the one asked for.
    """
    membrane_system = bool(getattr(a, "membrane", None))
    thermostat = (getattr(a, "thermostat", None) or DEFAULT_THERMOSTAT).lower()
    # In a bilayer the general default is turned around: the Lipid21 paper ran
    # the 20 lipids of its Table 1 with both barostats and measured that Monte
    # Carlo depresses the area per lipid ("dropping by an average of
    # 3.78 A^2"), which is why it recommends Berendsen for bilayers. See
    # molechestra/membrane.py.
    default_barostat = (membrane.RECOMMENDED_BAROSTAT if membrane_system
                        else DEFAULT_BAROSTAT)
    barostat = (getattr(a, "barostat", None) or default_barostat).lower()
    if thermostat not in THERMOSTATS:
        raise PreflightError(
            f"[md-inputs] --thermostat '{thermostat}' does not exist. "
            f"Options: {', '.join(THERMOSTATS)}.")
    if barostat not in BAROSTATS:
        raise PreflightError(
            f"[md-inputs] --barostat '{barostat}' does not exist. Options: "
            f"{', '.join(BAROSTATS)}.")

    gamma = getattr(a, "gamma_ln", None)
    gamma_ln = DEFAULT_GAMMA_LN if gamma is None else float(gamma)
    if gamma_ln <= 0:
        raise PreflightError(
            f"[md-inputs] --gamma-ln has to be > 0 ({gamma_ln} was asked "
            f"for).")
    t = getattr(a, "temp", None)
    temp = DEFAULT_TEMP if t is None else float(t)
    if temp <= 0:
        raise PreflightError(
            f"[md-inputs] --temp has to be > 0 K ({temp} was asked for).")

    if thermostat == "berendsen":
        LOG.warning("md-inputs: --thermostat berendsen (ntt=1) does NOT sample "
                    "the canonical ensemble ('flying ice cube' effect). It is "
                    "generated because you asked for it, to reproduce old "
                    "runs; do not use it for new results.")
    if barostat == "berendsen" and not membrane_system:
        LOG.warning("md-inputs: --barostat berendsen (barostat=1) is left only "
                    "for reproducing old runs; the default is the Monte Carlo "
                    "one (barostat=2).")
    if barostat == "mc" and membrane_system:
        LOG.warning(
            "md-inputs: --barostat mc on a membrane system. The Lipid21 paper "
            "ran the 20 lipid types with both barostats and measured that "
            "Monte Carlo depresses the area per lipid by 3.78 A^2 on average, "
            "which is why it recommends Berendsen for bilayers "
            "(doi 10.1021/acs.jctc.1c01217). It is generated because you asked "
            "for it.")
    if membrane_system:
        LOG.info("md-inputs: membrane system -> SEMI-ISOTROPIC barostat "
                 "(ntp=3, x-y coupled and z free).")
    return thermostat, barostat, gamma_ln, temp


def _parse_seeds(spec, replicas) -> list[int]:
    """'ig' seeds per replica. It never generates duplicates: two replicas with
    the same ig produce IDENTICAL trajectories (twice the GPU time is paid for
    a single sample and the average over replicas would be false)."""
    if spec:
        seeds = [int(s) for s in str(spec).replace(",", " ").split()]
        negative = [s for s in seeds if s < 0]
        if negative:
            # ig=-1 is Amber's "seed from the clock": not reproducible, and the
            # per-chunk rule (s_r + k, F485) would turn it into 0, 1, ...
            # (verified: pmemd mdin_ctrl_dat.F90, `if( ig==-1 )`). What the
            # engine does with any OTHER negative ig is not relied on: the CPU
            # generator of pmemd seeds RANMAR with abs(ig) (random.F90), and
            # what pmemd.cuda does when it seeds cuRAND (gpu_amrset_) was not
            # checked (F492).
            raise PreflightError(
                f"--seeds {negative}: negative seeds are not accepted. ig=-1 "
                "means a seed taken from the clock, which makes the run "
                "impossible to reproduce, and the per-chunk rule (s_r + k) "
                "would turn it into fixed seeds that nobody asked for. Give "
                "positive integers.")
        repeated = {s for s in seeds if seeds.count(s) > 1}
        if repeated:
            LOG.warning("md-inputs: --seeds carries repeated seeds %s: the "
                        "heating of those replicas runs with the same ig "
                        "from the same minimised structure (their eq stages "
                        "and production chunks still get different ig, "
                        "F485/F486). What you asked for is respected, but "
                        "check it.",
                        sorted(repeated))
    else:
        seeds = [11111, 22222, 33333]

    used = set(seeds)
    k = 1
    while len(seeds) < replicas:
        cand = 11111 * k
        if cand not in used:
            seeds.append(cand)
            used.add(cand)
        k += 1
    return seeds[:replicas]


def _fmt_ns(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else str(v)
