"""pipeline.py - what `molechestra` RUNS: stages, order, skipping and resumption.

F409: this used to live in `cli.py`, which had 1907 lines and a fan-out of 25,
the highest in the package, because it was two things at once: the argparse
parser (1431 lines, linear and NOT debt) and the orchestration of the stages.
Here is the second one, which is what has the decisions in it:

  * `STAGE_FUNCS`: the stage -> function table (the single source of truth
    for what each subcommand runs).
  * the layers of precedence (flags > state.json > --config > library >
    defaults, F342) and the provenance of each value.
  * `should_skip` / `primary_outputs`: what is already computed and can be
    skipped (--skip-existing), and with what evidence.
  * `inherit_args`: what a re-entry takes from state.json.
  * `run_all`: the chain `all`, with its --from/--to and its progress.

`cli.py` keeps the parser and `main`: it translates the console into a `Ctx`
and hands it over here.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from . import STAGES
from .config import coerce, parser_actions
from .context import (LIGAND_STAGES, Ctx, check_no_ligand,
                      no_ligand)
from .errors import MolechestraError, PreflightError
from .paths import Paths
from .preflight import for_stage
from .s01_separate import separate
from .s02_protonate import protonate
from .s03_ligprep import ligprep
from .s04_recprep import check_dock_waters, recprep
from .s05_dock import dock
from .s06_param import param
from .s07_placepose import placepose
from .s08_assemble import assemble
from .s09_tleap import tleap
from .s10_validate import validate
from .s11_mdinputs import md_inputs
from .state import REQUESTED, State

LOG = logging.getLogger("molechestra")

STAGE_FUNCS = {
    "separate": separate, "protonate": protonate, "ligprep": ligprep,
    "recprep": recprep, "dock": dock, "param": param, "placepose": placepose,
    "assemble": assemble, "tleap": tleap, "validate": validate,
    "md-inputs": md_inputs,
}

def primary_outputs(stage: str, p: Paths):
    return {
        "separate":  [p.protein_raw, p.center_json],
        "protonate": [p.protein_amber, p.protein_amber_H],
        "ligprep":   [p.lig_pdbqt, p.lig_ref_pdb],
        "recprep":   [p.receptor_pdbqt],
        "dock":      [p.dock_out, p.dock_energies],
        "param":     [p.lig_lib, p.lig_frcmod, p.lig_mol2],
        "placepose": [p.lig_pose],
        "assemble":  [p.complex_pdb],
        "tleap":     [p.prmtop, p.inpcrd],
        "validate":  [p.validation_json],
        "md-inputs": [p.run_replicas],
    }.get(stage, [])


# --------------------------------------------------------------------------- #
# Parser                                                                       #

# --------------------------------------------------------------------------- #
# Dispatch                                                                     #
# --------------------------------------------------------------------------- #
def paths_for(args, work: Path) -> Paths:
    """F343: the file names depend on --system-name and --resname, which may
    be INHERITED from state.json. Call it again after `inherit_args`."""
    return Paths(work,
                 system_name=getattr(args, "system_name", None) or "SYS",
                 resname_lib=getattr(args, "resname", None) or "LIG")


def make_ctx(args, *, mkdir: bool = True) -> Ctx:
    work = Path(args.output or "work")
    if mkdir:
        work.mkdir(parents=True, exist_ok=True)
    state = State(work)
    state.args = args           # F7: each stage is recorded with its flags
    return Ctx(args=args, paths=paths_for(args, work), state=state, work=work)


# --------------------------------------------------------------------------- #
# F342: precedence of the layers (PROJECT.md §2.6)                             #
#   flags > state.json > --config > library (--cofactor) > defaults            #
# --------------------------------------------------------------------------- #
#: attribute of `args` with {dest: layer} for what a layer OTHER than the
#: command line filled in. Every layer only fills what is still None, so the
#: one that runs first wins; --config and the library run in `main` before
#: there is a work dir to read state.json from. Recording who filled what lets
#: `inherit_args` put state.json above them, also inside batch/pool.
PROVENANCE = "_molechestra_provenance"
LAYER_CONFIG = "--config"
LAYER_LIBRARY = "library (--cofactor)"
LAYER_STATE = "state.json"
#: layers that state.json beats when re-entering
_BELOW_STATE = (LAYER_CONFIG, LAYER_LIBRARY)


def apply_layer(args, layer: str, fill) -> None:
    """Run `fill()` and note in PROVENANCE every dest it changed."""
    before = dict(vars(args))
    fill()
    prov = dict(getattr(args, PROVENANCE, None) or {})
    for key, value in vars(args).items():
        if key != PROVENANCE and before.get(key, PROVENANCE) != value:
            prov[key] = layer
    setattr(args, PROVENANCE, prov)


def provenance(args) -> dict:
    return dict(getattr(args, PROVENANCE, None) or {})


def log_provenance(args) -> None:
    """DEBUG: where each value that did not come from the command line (or
    from the parser default) came from."""
    prov = provenance(args)
    for key in sorted(prov):
        LOG.debug("precedence: --%s = %r  <- %s", key.replace("_", "-"),
                  getattr(args, key, None), prov[key])


def note_system_name(ctx: Ctx) -> None:
    """F344: --system-name names the prmtop/inpcrd/rst7 but was not stored
    anywhere, so a later `molechestra md-inputs -o X` looked for SYS.prmtop. It
    goes to meta (it is not a stage argument: it says WHERE, not WHAT)."""
    name = getattr(ctx.args, "system_name", None)
    if name and ctx.state.data.get("meta", {}).get("system_name") != name:
        ctx.state.set_meta(system_name=name)


def should_skip(stage: str, ctx: Ctx) -> bool:
    """F7: --skip-existing skips a stage only if its result is still the
    same. It is not enough for the file to exist: it has to have the content
    the stage left (state.json hash) and have been made with the same
    arguments. Otherwise the stage is re-run and the reason is given."""
    if ctx.args.force:
        return False
    if not ctx.args.skip_existing:
        return False
    from . import lig_in_str
    if stage in lig_in_str.SKIPPED_STAGES and lig_in_str.active(ctx):
        # F840: a dock_out.pdbqt left by an earlier docking of this work dir
        # must not count as "done": run_stage records the skip instead
        return False
    if stage == "param" and no_ligand(ctx):
        # F168: without a ligand 'param' does not write the LIG.*; its outputs
        # are the ones it recorded (cofactor, modified residues, MCPB). If it
        # wrote nothing there is nothing to check: it is re-run, at no cost.
        recorded = (ctx.state.data["stages"].get("param") or {}).get(
            "outputs") or {}
        outs = [ctx.work / name for name in recorded]
    elif stage == "ligprep" and lig_in_str.active(ctx):
        # F840: no docking PDBQT; the pose on the structure instead
        outs = [ctx.paths.lig_ref_pdb, ctx.paths.lig_struct_sdf]
    else:
        outs = primary_outputs(stage, ctx.paths)
    if not outs or not ctx.state.outputs_exist(outs):
        return False
    if not ctx.state.is_done(stage):
        LOG.info("skip-existing: '%s' has outputs but was not recorded as "
                 "complete; re-running it.", stage)
        return False
    if not ctx.state.outputs_unchanged(stage, outs):
        LOG.info("skip-existing: the outputs of '%s' changed since it ran; "
                 "re-running it.", stage)
        return False
    same, detail = ctx.state.args_unchanged(stage, ctx.args)
    if not same:
        LOG.info("skip-existing: re-running '%s' because the arguments "
                 "changed (%s).", stage, detail)
        return False
    # F224: 'structure' is a path, and the same path can hold another file.
    # What decides is the hash of the copy left in the work dir.
    if stage == "separate" and ctx.state.input_changed(
            stage, getattr(ctx.args, "structure", None)):
        LOG.info("skip-existing: re-running 'separate' because the input "
                 "structure is not the one the system was built with (the "
                 "content changed, not the path).")
        return False
    # F187: the checks above only look at the stage itself. If a stage it
    # reads from was redone afterwards (in this run or another), its outputs
    # were made with old inputs even if they are intact and the flags match.
    redone = ctx.state.dependency_redone(stage)
    if redone:
        LOG.info("skip-existing: re-running '%s' because '%s', which it "
                 "depends on, was redone afterwards.", stage, redone)
        return False
    return True


def run_stage(stage: str, ctx: Ctx) -> None:
    from . import lig_in_str
    if stage in lig_in_str.SKIPPED_STAGES and lig_in_str.active(ctx):
        # F840: the pose is the input structure's; before the preflight,
        # because Vina/obabel are not needed for it
        mark_skipped(stage, ctx, lig_in_str.SKIP_REASON)
        return
    if no_ligand(ctx):
        _note_no_ligand(ctx)
        if stage in LIGAND_STAGES:
            # before the preflight: without a ligand Vina, meeko and obabel
            # are not needed, and a missing one must not stop a bare protein
            mark_skipped(stage, ctx, NO_LIGAND_REASON)
            return
    for_stage(stage, strict_env=ctx.args.strict_env, args=ctx.args)
    STAGE_FUNCS[stage](ctx)


def _note_no_ligand(ctx: Ctx) -> None:
    """Record the mode in state.json (meta), so that re-entering without the
    flag does not change the system and so that 'analyze'/'methods' know."""
    if not ctx.state.data.get("meta", {}).get("no_ligand"):
        ctx.state.set_meta(no_ligand=True)


#: `meta` key of `state.json` with the stages that did NOT run, and why.
#: F854: it was `etapas_omitidas`; `state_keys` translates the old one on load.
SKIPPED_STAGES_KEY = "skipped_stages"

#: why a ligand stage does not run on a bare protein (F165)
NO_LIGAND_REASON = "system without a ligand (--no-ligand)"


def mark_skipped(stage: str, ctx: Ctx, reason: str) -> None:
    """A stage that does not run in this mode: said in the log, the pending
    request dropped (F496) and the stage noted in `meta`, NEVER recorded as a
    completed stage — `methods` reads the completed stages and would say there
    was a docking.

    F852: F165 (bare protein, `--no-ligand`) and F840 (the pose comes in the
    input structure, `--lig-in-str`) each had their own copy of these four
    lines, differing only in the reason. The reason is the caller's; the rule
    about not recording it as done belongs here, once.
    """
    LOG.info("%s: stage skipped, %s.", stage, reason)
    ctx.state.drop_request(stage)
    skipped = dict(ctx.state.data.get("meta", {}).get(SKIPPED_STAGES_KEY) or {})
    skipped[stage] = reason
    ctx.state.set_meta(**{SKIPPED_STAGES_KEY: skipped})


def persist_config(ctx: Ctx) -> None:
    """F219: the --config file is kept in the work dir.

    Of the --config, only the values that fall in some STAGE_ARGS survived;
    without the file, the deposit does not show what configuration the system
    was prepared with. Only for the PREPARATION ('all' and the stages): a
    later `analyze --config other.yaml` must not overwrite the copy and end up
    presented in the deposit as the configuration of the run."""
    a = ctx.args
    cmd = getattr(a, "command", None)
    if not getattr(a, "config", None) or (cmd != "all" and cmd not in STAGES):
        return
    from . import inputs
    inputs.persist(ctx.work, Path(a.config), inputs.CONFIG_STEM,
                      stage=cmd, what="the configuration file (--config)")


#: F232: inherited flags whose copy takes the place of the previous stage's
#: output -> (stage that reads it, output it replaces)
_REPLACES_PREVIOUS_STAGE = {
    "protein": ("protonate", "protein_raw.pdb of 'separate'"),
    "protein_h": ("recprep", "protein_amber_H.pdb of 'protonate'"),
}


def _inherit_orientation(a, used: str, who: str) -> bool:
    """F745: may the method a membrane was oriented with be inherited?

    Not without --membrane (it would be an orphan flag, F497), and not over
    a `--membrane-preoriented` asked for now (the console wins: it means
    `preoriented`, and the recorded method would override it). When the
    method is not today's default it is said, because it is the one place
    where re-running a stage does NOT follow the current default."""
    if not getattr(a, "membrane", None):
        return False
    if getattr(a, "membrane_preoriented", False) and used != "preoriented":
        return False
    from .defaults import value
    if used == "memembed" and value("membrane_orient") != "memembed":
        LOG.warning(
            "%s: this membrane was oriented with MEMEMBED (the default "
            "before F745); the method is kept so that re-running a stage "
            "does not silently change the orientation method (a repack "
            "orients it with molechestra's seeded pymemembed, F747, which need "
            "not reproduce an orientation packmol-memgen drew unseeded "
            "before that fix). "
            "The default is now %s: pass "
            "--membrane-orient %s to re-orient it (the bilayer is "
            "repacked).", who, value("membrane_orient"),
            value("membrane_orient"))
    return True


def inherit_args(ctx: Ctx, plan: list, who: str = "all") -> None:
    """Recover from state.json the arguments this system already ran with,
    for the stages that are about to be re-run.

    WHY (F46, 2026-09-27): when re-entering at an intermediate stage
    (`--from placepose`) one passes only the flags one remembers, and the rest
    silently go back to their DEFAULT. That broke the MD of the 3ZDN binding
    modes: `correr_modos.sh` did not repeat `--on-gaps ter`, tleap went back
    to the default 'warn' and joined the two edges of the chain gap with a
    12.8 A peptide bond. All six systems ended up with that bond and 26 h of
    GPU were wasted.

    Only what the command line did NOT set is filled in: for an argument with
    a value, that is `None`; for a `store_true` flag, it is `False` (argparse
    does not distinguish "not passed" from "passed switched off", because
    there is no way to switch it off). Hence a boolean stored as True is
    inherited: otherwise `--hmr` was lost on re-entry and the system came out
    with dt=0.002 without anything saying so. Mind the flip side: a flag that
    already ran switched ON cannot be switched off by re-entering; for that
    the system has to be prepared from scratch.

    The values arrive from state.json as STRINGS: `state.stage_args()`
    normalises them with `str()` so that they can be compared between runs.
    When giving them back the type has to be rebuilt, or a string slips in
    where the code expects a number: `--replicas` came back as "3" and
    `md-inputs` died with
    *"'<' not supported between instances of 'int' and 'str'"*. The type is
    given by the parser itself (`action.type`), so there is no table to
    maintain.

    It also runs with a ONE-stage subcommand (`molechestra md-inputs -o SYS`):
    before, it did not, and regenerating the inputs of the 3ZDN modes to add
    mini1 on CPU (2026-10-08) silently lost --chunk-ns 10 and --ntwprt auto (a
    single 50 ns segment, trajectory with waters, CLEAN=1).
    """
    done = ctx.state.data.get("stages") or {}
    # F496: what an earlier run ASKED a stage for and did not complete (the
    # stage failed, or never started because an earlier one failed). Before,
    # only completed stages left their arguments: `all --from tleap` after a
    # failed tleap rebuilt a membrane system as a water box, 3 x 50 ns instead
    # of the 1 x 0.1 ns asked for, without a word (the GPU station, 2026-12-06).
    # (read from `data`, not through State methods: callers and tests hand in
    # light stand-ins that only carry `data`)
    # Only for the stages ABOUT TO RUN: outside the plan, what is on disk was
    # made with the completed arguments, and those are the ones that hold
    # (a stage that consumes an unfinished upstream request is stopped by
    # `check_unfinished_upstream`).
    pending = {s: e for s, e in (ctx.state.data.get(REQUESTED) or {}).items()
               if s in plan}
    if REQUESTED not in ctx.state.data and done:
        # a state.json written before F496 recorded nothing for a stage that
        # failed: say it, instead of silently going back to the defaults
        bare = [s for s in plan if s in STAGES and not
                (done.get(s) or {}).get("args")]
        if bare:
            LOG.warning(
                "%s: no arguments recorded in state.json for %s (this "
                "state.json predates 2026-12-06, F496: a stage that FAILED "
                "back then left nothing). They run with what you pass on the "
                "command line and the defaults: if an earlier attempt of "
                "them failed, repeat its flags (e.g. --membrane, --replicas).",
                who, ", ".join(bare))
    if not done and not pending:
        return
    a = ctx.args
    acts = parser_actions()
    applied = []
    # F342: a value that --config or the library filled in is NOT a decision
    # of the command line: what this system already ran with wins over it
    prov = provenance(a)
    overridden = []
    # ALL the stages that already ran are looked at, not only those in the
    # plan: an argument of an earlier stage may be needed anyway (e.g. 'param'
    # needs --structure, recorded by 'separate', to read the CCD).
    # F496: for a stage with a pending request, that request is more recent
    # than whatever completed before it (e.g. a water box that completed,
    # then a --membrane that failed): the LAST thing asked for is repeated.
    order = [x for x in STAGES if x in done or x in pending]
    from_request = [x for x in order if x in pending]
    for stage in order:
        if stage in pending:
            stored = pending[stage].get("args") or {}
        else:
            stored = (done.get(stage) or {}).get("args") or {}
        for key, value in stored.items():
            if value is None or value == "None":
                continue
            current = getattr(a, key, "missing")
            if current is False:
                # store_true flag: False means "not passed", like None
                if value is True or value == "True":
                    setattr(a, key, True)
                    applied.append(f"--{key.replace('_', '-')}")
                continue
            below = prov.get(key) in _BELOW_STATE
            if current is not None and not below:
                continue            # the command line decided
            # F219: a persisted input is inherited as its COPY in the work
            # dir. The stored path is the one typed on the command line: if
            # it was relative, re-entering from another directory would
            # resolve against ANOTHER file with the same name (the F230
            # pattern).
            from . import inputs
            if key in inputs.BY_FLAG:
                c = inputs.stored_copy(ctx.work, inputs.BY_FLAG[key])
                if c is not None:
                    value = str(c)
                    if key in _REPLACES_PREVIOUS_STAGE:
                        # F232 (scientific review): the copy REPLACES the
                        # output of the previous stage on every re-entry. If
                        # that stage is redone (another structure, other
                        # --chains), this one is redone on the OLD protein
                        # and nothing downstream notices the mix.
                        reader, replaced = _REPLACES_PREVIOUS_STAGE[key]
                        LOG.warning(
                            "%s: --%s is inherited from state.json: '%s' "
                            "will use %s (copy of %s), NOT %s. If you redid "
                            "an earlier stage on purpose, prepare the system "
                            "from scratch in a new -o.", who,
                            key.replace("_", "-"), reader, c.name,
                            inputs.original_name(ctx.work,
                                                 inputs.BY_FLAG[key]) or "?",
                            replaced)
            if key in acts:
                # F374: the same coercer as --config and pool
                value = coerce(acts[key], value, origin=(
                    f"{who}: state.json of {getattr(ctx, 'work', '?')} "
                    f"(pass --"
                    f"{key.replace('_', '-')} explicitly to override it)"))
            if below and current != value:
                overridden.append(f"--{key.replace('_', '-')} {value} "
                                  f"(not {current!r} from {prov[key]})")
            prov[key] = LAYER_STATE
            setattr(a, key, value)
            applied.append(f"--{key.replace('_', '-')} {value}")
    # F344: --system-name names the topology files; it lives in meta
    if (getattr(a, "system_name", "missing") is None
            or prov.get("system_name") in _BELOW_STATE):
        used = (ctx.state.data.get("meta") or {}).get("system_name")
        if used and used != a.system_name:
            if a.system_name is not None:
                overridden.append(f"--system-name {used} (not "
                                  f"{a.system_name!r} from "
                                  f"{prov['system_name']})")
            a.system_name = used
            prov["system_name"] = LAYER_STATE
            applied.append(f"--system-name {used}")
    # F99: a flag whose DEFAULT depends on others (the water angle follows the
    # MCPB mode since the F87 amendment) was stored raw, as None; what was
    # USED was resolved in meta. Re-entering has to repeat that, not today's
    # default.
    # F745: the same for a flag whose default CHANGED: a membrane built
    # with the old default (MEMEMBED) keeps it when a stage is re-run,
    # instead of being re-oriented with PPM3 without a word.
    from .state import RESOLVED_IN_EXTRA, resolved_from_meta
    for key in ("mcpb_water_angle", *RESOLVED_IN_EXTRA):
        if (getattr(a, key, "missing") is None
                or prov.get(key) in _BELOW_STATE):
            used = resolved_from_meta(ctx.state.data, key)
            if used is None:
                continue
            if key == "membrane_orient" and not _inherit_orientation(
                    a, used, who):
                continue
            current = getattr(a, key, None)
            if prov.get(key) in _BELOW_STATE and current != used:
                # F745 (review R3): say which --config value lost
                overridden.append(f"--{key.replace('_', '-')} {used} "
                                  f"(not {current!r} from {prov[key]})")
            setattr(a, key, used)
            prov[key] = LAYER_STATE
            applied.append(f"--{key.replace('_', '-')} {used}")
    setattr(a, PROVENANCE, prov)
    if overridden:
        LOG.warning("%s: state.json wins over --config and the library "
                    "(precedence: flags > state.json > --config > library > "
                    "defaults): %s", who, "; ".join(overridden))
    if applied:
        LOG.info("%s: reusing the arguments this system already ran with: "
                 "%s", who, "; ".join(sorted(set(applied))))
        LOG.info("%s: (they come from state.json; any flag you pass on the "
                 "command line wins)", who)
    if from_request:
        failed = [s for s in from_request if pending[s].get("failed")]
        LOG.info("%s: %s did not complete in an earlier run%s: for %s the "
                 "arguments are the ones that run ASKED for (state.json "
                 "'requested', F496), not those of an older completed run.",
                 who, ", ".join(from_request),
                 f" ({', '.join(failed)} failed)" if failed else "",
                 "it" if len(from_request) == 1 else "them")


def check_unfinished_upstream(ctx: Ctx, plan: list, who: str) -> None:
    """F496: a stage of the plan must not consume the outputs of a stage it
    reads from (DEPENDS_ON, transitively) whose LAST request did not complete
    and that is not going to run now.

    Example: a water box completed, then `all --from tleap --membrane POPC`
    failed in tleap. `molechestra md-inputs` alone would write the inputs with the
    request's --membrane (ntp=3) and --replicas for the topology of the OLDER
    tleap. Re-running from the unfinished stage is the way out.
    """
    from .state import upstream
    requested = ctx.state.data.get(REQUESTED) or {}
    for stage in plan:
        for dep in upstream(stage):
            if dep in plan or dep not in requested:
                continue
            what = "failed" if requested[dep].get("failed") else \
                "did not complete"
            raise PreflightError(
                f"{who}: the last request for '{dep}' {what} "
                f"({requested[dep].get('command', '?')}, "
                f"{requested[dep].get('timestamp', '?')}), and '{stage}' "
                f"reads what '{dep}' writes: it would be built on the "
                f"outputs of an EARLIER '{dep}' run with the arguments of "
                "the request that did not complete.\n"
                f"    Resume from it:  molechestra all --from {dep} -o "
                f"{ctx.work}  (the arguments of that request are kept in "
                "state.json; pass only the ones you change). To go back to "
                "the system that completed, prepare it again in a new -o.")


def check_membrane_options(ctx: Ctx) -> None:
    """F497: --membrane-* without --membrane aborts, after the inheritance
    (a resumed bilayer gets its --membrane back from state.json first). An
    orphan that came FROM state.json only warns: the console cannot take it
    back."""
    from . import membrane
    prov = provenance(ctx.args)
    membrane.check_orphan_options(
        ctx.args, from_state={k for k, v in prov.items() if v == LAYER_STATE})


def run_all(ctx: Ctx, *, stages: list | None = None,
             checked_for: list | None = None) -> None:
    """Run the stages --from..--to with the checks of the whole plan first.

    F376: pool runs the protein stages of each protein ONCE (`stages`, a
    piece of the plan) and the rest per substrate; `checked_for` is the WHOLE
    plan, so that what would abort later (restraints, missing --smiles, dock
    waters) aborts before separate/protonate/recprep, as in `all`.
    """
    a = ctx.args
    if stages is None:
        start = a.from_stage or STAGES[0]
        end = a.to_stage or STAGES[-1]
        i0, i1 = STAGES.index(start), STAGES.index(end)
        if i0 > i1:
            raise PreflightError(f"--from '{start}' comes after --to '{end}'.")
        plan = STAGES[i0:i1 + 1]
    else:
        plan = list(stages)
    whole = list(checked_for or plan)
    LOG.info("all: %d stages -> %s", len(plan), " -> ".join(plan))
    if a.from_stage:
        inherit_args(ctx, plan)
    ctx.paths = paths_for(a, ctx.work)     # F343: with what was inherited
    note_system_name(ctx)                  # F344
    log_provenance(a)
    check_membrane_options(ctx)   # F497: with what was inherited
    check_no_ligand(ctx)    # F165/F168: with what was inherited, before running
    from . import lig_in_str
    lig_in_str.check_options(ctx)   # F840: with what was inherited
    from_structure = lig_in_str.active(ctx)
    if not no_ligand(ctx) and not from_structure:
        check_dock_waters(ctx)    # F157: before spending separate/protonate
    # F166: without this, separate and protonate ran (minutes of pdb2pqr and
    # PDBFixer) and only ligprep said that --smiles was missing
    # F841: with --lig-in-str the chemistry may come from the CCD or be
    # asked for, AFTER 'separate' has read the ligand
    if "ligprep" in whole and not no_ligand(ctx) and not from_structure \
            and not getattr(a, "smiles", None):
        raise PreflightError(
            "all: the ligand is missing. Pass --smiles \"...\" (the reactive "
            "species, with its formal charge), or --no-ligand to build the "
            "protein alone (+ cofactor if there is one).")
    # user restraints: the syntax, the numbers and the stages are checked NOW,
    # not after hours of docking and charges (the masks need the prmtop and
    # are resolved in md-inputs itself)
    if "md-inputs" in whole:
        from . import restraints as user_rst
        _, rst_stages = user_rst.requested(a)
        user_rst.check_compatible(a, rst_stages)
    # F496: what this run asks every stage of its plan for, BEFORE running
    # them: a stage that fails (and the ones after it) leaves it in state.json
    check_unfinished_upstream(ctx, plan, "all")
    ctx.state.request(plan, a, command="all")

    from . import progress
    t_total = time.time()
    for i, stage in enumerate(plan, 1):
        if should_skip(stage, ctx):
            LOG.info("[%d/%d] %s - already done (skipped)", i, len(plan),
                     stage)
            ctx.state.drop_request(stage)
            continue
        progress.header(i, len(plan), stage)
        t0 = time.time()
        try:
            run_stage(stage, ctx)
        except MolechestraError as e:
            ctx.state.request_failed(stage)
            LOG.error("all: FAILED at stage '%s' (%d/%d) after %s.\n%s",
                      stage, i, len(plan), progress.duration(time.time() - t0),
                      e)
            if stages is None:      # a piece of pool resumes with pool
                # F496: true since the request is recorded before running
                LOG.error("all: after fixing it, resume with:  "
                          "molechestra all --from %s -o %s\n"
                          "    The options of this run that define the "
                          "system are kept in state.json ('requested'): pass "
                          "only the ones you change; a flag you pass wins.",
                          stage, ctx.work)
            raise
        progress.footer(stage, time.time() - t0)
    LOG.info("")
    LOG.info("Done: %d stages (%s .. %s) in %s.", len(plan), plan[0], plan[-1],
             progress.duration(time.time() - t_total))
