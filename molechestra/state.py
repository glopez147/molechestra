"""state.py - JSON state manifest (state.json) in the work dir.

Records which stages completed, with which inputs/hashes and which outputs, for:
  * resuming safely (all --from/--to).
  * --skip-existing (skip stages whose outputs already exist and are valid).
  * --force (recompute even if there is previous state).

It is deliberately simple: a flat JSON. It is not a database.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime
from pathlib import Path

from .errors import PreflightError
from .shell import copy_file

LOG = logging.getLogger("molechestra")

STATE_FILE = "state.json"


def _sha256(path: Path, limit: int = 8_000_000) -> str:
    """Hash of the content (up to `limit` bytes, enough to detect changes in
    PDBs/inputs without reading huge trajectories)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(limit))
    return h.hexdigest()[:16]


#: F497/F499: the options that only shape a bilayer and mean nothing without
#: --membrane. The single source of truth: `STAGE_ARGS['tleap']` takes them
#: from here and `membrane.check_orphan_options` aborts when one comes without
#: --membrane. It lives here and not in membrane.py because this module must
#: not import numpy; tests/test_f497_membrane_orphan_flags.py checks that it is
#: exactly the set of `membrane_*` options of the parser.
MEMBRANE_OPTIONS: tuple[str, ...] = (
    "membrane_ratio", "membrane_count", "membrane_preoriented",
    "membrane_dist", "membrane_dist_wat", "membrane_nloop",
    "membrane_lip_offset", "membrane_pbc",
    # F652: which method orients the protein (memembed | ppm3 | preoriented)
    "membrane_orient",
    # F730: which side of the bilayer its N-terminus goes to (in | out)
    "membrane_nter",
    # F665, F667
    "membrane_allow_unvalidated_water", "membrane_dims")

#: F668: --membrane-* options that only govern HOW the packing runs (a time
#: limit), not what is built. Orphans without --membrane too, but NOT stage
#: args: changing them must not rebuild the bilayer under --skip-existing.
MEMBRANE_RUN_OPTIONS: tuple[str, ...] = ("membrane_time_limit",)

#: F566: the --membrane-* options that do not shape the bilayer but the MD
#: protocol of one (md-inputs). Orphans without --membrane as well (F497), but
#: a stage arg of md-inputs, NOT of tleap: changing them must not rebuild the
#: box.
MEMBRANE_MD_OPTIONS: tuple[str, ...] = ("membrane_eq_ns",)

#: F650: --membrane-* options that only change what is REPORTED about the
#: bilayer (the comparison with OPM). Orphans without --membrane (F497), but
#: in no STAGE_ARGS: changing them must not repack the bilayer.
MEMBRANE_REPORT_OPTIONS: tuple[str, ...] = ("membrane_opm",)

#: F496: key of state.json with what the LAST run asked each stage of its plan
#: for, recorded BEFORE running it. A stage that completes moves to
#: `stages.<stage>.args` and leaves this table; one that failed (or never
#: started because an earlier one failed) stays, and a re-entry inherits from
#: here. Its absence marks a state.json written before F496.
REQUESTED = "requested"

# Flags that define the result of each stage. If they change, --skip-existing
# CANNOT skip it: the output on disk was made with something else.
STAGE_ARGS: dict[str, tuple[str, ...]] = {
    "separate":  ("structure", "chains", "cofactor_resname", "cofactor_chains",
                  "center_on", "center_atom", "center_xyz", "center_residues",
                  "box", "pockets",
                  "pocket_pad", "pocket_min_score", "no_cofactor",
                  "ignore_het", "ligand_ref_resname", "ligand_ref_copy",
                  "keep_waters",
                  "water_radius", "keep_ions", "on_gaps", "max_gap",
                  "mse", "modres_revert", "modres_keep", "modres_variant",
                  "reaction", "catalytic_residue", "no_covalent",
                  "covalent_link", "covalent_fuse", "metal_sites",
                  "zn_water", "heme_state", "fes_state", "fes_cys",
                  "metal_site_params",
                  "metal_charge", "metal_spin", "mcpb_metals",
                  # F165: protein alone (no docking box and no ligand)
                  "no_ligand",
                  # F840: the ligand copy taken from the structure
                  "lig_in_str"),
    "protonate": ("ph", "his_override", "res_state", "titration",
                  "his_default", "ss_cutoff", "pdb2pqr_extra",
                  # F232: the raw protein that goes into pdb2pqr when it is
                  # not protein_raw.pdb of 'separate'. It was missing: not
                  # even its path was kept, and changing it did NOT re-run
                  # the stage.
                  "protein"),
    # --extra-ligand: more molecules in the same box; each one changes the
    # docking, the parameters and the complex
    "ligprep":   ("smiles", "resname", "charge", "seed", "extra_ligand",
                  # F840: the chemistry is put on the structure's heavy atoms
                  "lig_in_str", "ligand_ref_copy"),
    # F157: the waters that go into the receptor change the receptor and
    # therefore the docking (dock does not check whether its receptor.pdbqt
    # changed)
    # F191: --metal-water changes how many H a metal's water carries, i.e. the
    # receptor that Vina sees (OA + 2 HD versus OA + 1 HD)
    # --flex-residues changes HOW the receptor is built (meeko instead of
    # obabel) and which atoms are left out of the rigid part: it is part of
    # the identity of the receptor, so the stage has to be re-run
    "recprep":   ("ph", "dock_waters", "metal_water", "flex_residues",
                  "flex_templates",
                  # F232: the protonated protein the receptor is built from
                  # when it is not protein_amber_H.pdb of 'protonate'
                  "protein_h"),
    # the ENGINE (--dock-engine) is part of the docking's identity: changing
    # it changes the sampling, so the stage has to be re-run (dockengines.py)
    "dock":      ("box", "dock_preset", "dock_engine", "gpu_thread",
                  "gpu_search_depth", "gpu_box_limit",
                  "exhaustiveness", "poses",
                  "energy_range", "min_rmsd", "dock_runs", "spacing",
                  "max_evals", "seed", "sf", "pockets", "dock_waters",
                  "metal_water", "flex_residues", "extra_ligand"),
    # 'structure' is here because 'param' READS from it the _chem_comp_bond of
    # the cofactor and of the modified residues: if it changes, re-parameterise
    "param":     ("structure", "charge", "resname", "gaff2", "gaff", "ff_ligand",
                  "charge_model", "smiles", "cofactor_charge",
                  "cofactor_resname", "cofactor_lib_resname",
                  "modres_variant", "protein_ff", "modres_sqm_maxcyc",
                  # the precision level and the ESP geometry change the
                  # charges: they are part of the stage's identity (F48)
                  "modres_charges", "resp_geometry", "resp_density",
                  "extra_ligand",
                  # F219: --ref-pdb is the geometry the charges are computed
                  # on. It was missing: not even its path was kept, and
                  # changing it did NOT re-run 'param'.
                  "ref_pdb",
                  "am1bcc", "mcpb_reuse_similar",
                  # F88: they change the QM of the metal site (opt, metal
                  # constants, water angle) and were not inherited
                  "mcpb_no_opt", "mcpb_fc", "mcpb_water_angle", "no_ligand",
                  # F296: limit of the stability-analysis Davidson; it does not
                  # change a converged result, it is recorded and inherited
                  "mcpb_stability_maxiter",
                  # F307: the ladder of SCF convergence aids turned off
                  "mcpb_no_scf_aids",
                  # multiheme: which heme c gets the QM (the others receive
                  # its parameters)
                  "heme_reference"),
    "placepose": ("select_by", "lig_reactive", "cof_reactive", "resname",
                  "use_pose", "reaction", "extra_ligand",
                  # F328: it can decide WHICH pose is chosen, so it is part of
                  # the identity of the stage
                  "extra_lig_reactive",
                  # F840: the pose is the structure's instead of a docked one
                  "lig_in_str"),
    "assemble":  ("resname", "cofactor_lib_resname", "cofactor_map",
                  "n_lig_copies", "allow_clashes", "no_ligand",
                  # the moved side chains travel to the complex here
                  "flex_residues", "extra_ligand"),
    "tleap":     ("protein_ff", "water", "buffer", "box_shape", "salt_mM",
                  "salt_cation", "salt_anion", "on_gaps", "extra_ligand",
                  # membrane systems: the bilayer is built in this stage
                  # (packmol-memgen) and defines the whole box
                  # F499: from MEMBRANE_OPTIONS, so none is left out (the
                  # hand-written list had lost --membrane-count)
                  "membrane", *MEMBRANE_OPTIONS,
                  "gaff2", "gaff", "ff_ligand", "charge_model",
                  "cofactor_prep", "cofactor_lib", "cofactor_frcmod", "hmr",
                  "ion_model", "modres_frcmod", "no_ligand"),
    "validate":  ("no_ligand", "extra_ligand"),
    # F48: 'ntwprt' and 'chunk_ns' were MISSING and are among the ones that
    # change the output the most (without ntwprt the trajectory weighs 8x
    # more; without chunk_ns production is a single block and an interruption
    # costs hours). The same goes for GaMD and Slurm: md-inputs writes gamd.in
    # and the .sbatch from those flags.
    "md-inputs": ("prod_ns", "replicas", "ntpr", "ntwr", "ntwx", "ntwe",
                  # decides ntp=3 (semi-isotropic) and the default barostat:
                  # with the wrong value the bilayer deforms
                  "membrane",
                  # F421/F446: --unrestrained-ligand takes a ligand of the set
                  # out of the restraintmask of mini/heat/eq, so it changes
                  # the .in files. `resname` comes with it: it is what says
                  # which molecule of the set the flag is naming.
                  # --exclude-ligand is NOT here any more: since F446 it only
                  # decides what `analyze` MEASURES, and re-deciding that must
                  # neither re-run `md-inputs` nor rewrite the protocol.
                  "unrestrained_ligand", "resname",
                  # F595: whether run_replicas.sh gates the production of a
                  # replica on where that free ligand is (it changes the script)
                  "no_site_gate",
                  "engine", "mini1_engine", "seeds", "no_clean", "salt_cation", "salt_anion",
                  "thermostat", "gamma_ln", "barostat", "temp", "dt", "hmr",
                  "eq_stages", "eq_ps", "heat_ps", "ntwprt", "chunk_ns",
                  # F566: the unrestrained NPT stage of a bilayer
                  *MEMBRANE_MD_OPTIONS,
                  "gamd", "igamd", "gamd_ie", "gamd_sigma0", "gamd_cmd_ns",
                  "gamd_eq_ns",
                  # user restraints: they change the .in files and, in
                  # production, the ensemble that is sampled
                  "restraint", "restraints_file", "restraint_stages",
                  "slurm", "slurm_partition", "slurm_time",
                  "slurm_gres", "slurm_cpus", "slurm_account", "slurm_chain"),
}

#: F187: which stages each one READS from (its input files, checked in the
#: code of each sNN_*.py: which `paths.*` it opens). If one of these was redone
#: after the stage, --skip-existing cannot skip it: what is on disk was made
#: with old inputs. Followed transitively (protonate -> recprep -> dock).
#: Better one dependency too many (it is re-run) than one too few (it is
#: silently skipped).
DEPENDS_ON: dict[str, tuple[str, ...]] = {
    "separate":  (),
    "protonate": ("separate",),
    "ligprep":   (),                       # only the SMILES
    "recprep":   ("separate", "protonate"),
    "dock":      ("separate", "ligprep", "recprep"),   # center.json, pdbqt
    # cof_h from recprep, lig_ref from ligprep, cofactor/modres from separate
    "param":     ("separate", "ligprep", "recprep"),
    "placepose": ("separate", "protonate", "dock", "param"),
    "assemble":  ("separate", "protonate", "placepose"),
    "tleap":     ("separate", "param", "assemble"),
    "validate":  ("separate", "assemble", "tleap"),
    "md-inputs": ("tleap",),
}


def upstream(stage: str) -> list[str]:
    """Every stage `stage` reads from, transitively (DEPENDS_ON), nearest
    first (F496)."""
    out: list[str] = []
    todo = list(DEPENDS_ON.get(stage, ()))
    while todo:
        dep = todo.pop(0)
        if dep not in out:
            out.append(dep)
            todo.extend(DEPENDS_ON.get(dep, ()))
    return out


#: F94: keys that were not recorded before F88 but whose truth ended up in
#: `meta.mcpb_sitio`: that is where to look, instead of assuming the flag was
#: at its default. Each entry is key -> (meta field, {meta value: equivalent
#: flag value}). Only the NON-default value is mapped: if meta says the
#: default, or does not know, the F88 rule applies.
_META_MCPB = {
    "mcpb_fc": ("constantes", {"2e": "empirical"}),
    "mcpb_no_opt": ("optimizado", {False: "True"}),
    "mcpb_water_angle": ("angulo_agua", {"gaff2": "gaff2"}),
}


#: F99: flags whose default depends on other flags and are therefore stored
#: raw (None) even if a concrete value was used: key -> (field of
#: `meta.mcpb_sitio` with what was USED, value if the field is missing). An
#: MCPB site older than F87 has no 'angulo_agua': back then only Seminario
#: existed.
_RESOLVED_IN_META = {
    "mcpb_water_angle": ("angulo_agua", "seminario"),
}

#: F745: flags stored raw (None) whose default CHANGED, so "None" no longer
#: says what was used. The truth is in the extra of the stage that used it.
#: `--membrane-orient`: its default went from memembed to ppm3; `tleap`
#: records `orientation_method` since F652 (2026-12-10) and `preoriented`
#: since --membrane exists (2026-11-20), when MEMEMBED was the only method
#: that oriented.
RESOLVED_IN_EXTRA = ("membrane_orient",)


def _membrane_orient_used(data: dict):
    extra = ((data.get("stages") or {}).get("tleap") or {}).get("extra") or {}
    if not extra.get("membrane"):
        return None             # not a membrane system: nothing was oriented
    used = extra.get("orientation_method")
    if used:
        return str(used)
    return "preoriented" if extra.get("preoriented") else "memembed"


def resolved_from_meta(data: dict, key: str):
    """The value that was USED for `key` according to `meta.mcpb_sitio` (or,
    for the keys of RESOLVED_IN_EXTRA, the extra of the stage that used it),
    or None if nothing records it (there is nowhere to learn it from)."""
    if key == "membrane_orient":
        return _membrane_orient_used(data)
    meta_field, if_missing = _RESOLVED_IN_META.get(key, (None, None))
    info = (data.get("meta") or {}).get("mcpb_sitio")
    if not meta_field or not info:
        return None
    return info.get(meta_field) or if_missing


def _later(a: dict, b: dict) -> bool:
    """Was state.json entry `a` recorded after `b`?"""
    if a.get("seq") is not None and b.get("seq") is not None:
        return int(a["seq"]) > int(b["seq"])
    try:
        return (datetime.fromisoformat(a["timestamp"])
                > datetime.fromisoformat(b["timestamp"]))
    except (KeyError, TypeError, ValueError):
        return False            # nothing to compare with: as before F187


def stage_args(stage: str, args) -> dict:
    """The arguments that matter to `stage`, normalised to text."""
    out = {}
    for name in STAGE_ARGS.get(stage, ()):
        v = getattr(args, name, None)
        if v is None:
            out[name] = None
        elif isinstance(v, (list, tuple)):
            # F243: a repeatable flag (action='append', nargs='+') is a LIST.
            # With str() it was stored as "['CCO:ETH']" and came back from
            # state.json as that very string, which is not a list of
            # anything: the first stage that re-read it aborted saying the
            # value was malformed. JSON round-trips.
            out[name] = json.dumps([str(x) for x in v])
        else:
            out[name] = str(v)
    return out


class State:
    def __init__(self, work: Path):
        self.work = Path(work)
        # arguments of the current run: set by the CLI and used by record()
        # to note what each stage was done with (F7).
        self.args = None
        self.path = self.work / STATE_FILE
        self.data: dict = {"version": 1, "stages": {}, "meta": {}}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
                # F405: the keys of a state written before 2026-11-25 were
                # Spanish in the metal-site, membrane and QM parts. Everything
                # downstream only knows the English ones; translating here
                # (idempotent, keys only) migrates the file on the next save.
                from . import state_keys
                if state_keys.has_old_keys(self.data):
                    LOG.info("state.json: keys of a previous version "
                             "translated to the current ones (F405).")
                    self.data = state_keys.translate(self.data)
                self.data.setdefault("stages", {})
                self.data.setdefault("meta", {})
                self._announce_split_flags(state_keys.split_flags(self.data))
            except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
                # F347: going on "from a clean state" meant that the next
                # save() wiped the history of every stage. The broken file is
                # kept aside and the run stops: nothing is overwritten.
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                kept = self.path.with_name(f"{STATE_FILE}.corrupt.{stamp}")
                try:
                    copy_file(self.path, kept, metadata=True)
                    where = f"A copy was kept as {kept.name}."
                except OSError as ce:
                    where = f"(It could not even be copied aside: {ce}.)"
                raise PreflightError(
                    f"{self.path} is unreadable ({e}). {where} The run "
                    "stops instead of starting from a clean state, which "
                    "would overwrite the history of the stages already done. "
                    "Repair the JSON by hand (or restore it with git / a "
                    "backup) and run again; delete it only if you really want "
                    "to redo the pipeline from scratch.") from e

    @staticmethod
    def _announce_split_flags(moved) -> None:
        """F446: a flag that was SPLIT IN TWO is not a spelling change.

        `state_keys.split_flags` carries BOTH halves of the old meaning: the
        restraints to the flag that owns them now (so a re-entry writes the
        same .in files the run was made with) and the measurement to `meta`
        (so `analyze` goes on measuring what it measured). The migration is
        destructive -the next save() rewrites the file- so it is said out
        loud once, and nothing depends on anyone having read it.
        """
        for stage, _old, _new, value, kept in moved:
            try:
                names = " ".join(json.loads(value))
            except (TypeError, ValueError):
                names = str(value)
            if kept:
                LOG.warning(
                    "state.json: this system was prepared when "
                    "--exclude-ligand did TWO things at once. Since "
                    "2026-11-27 (F446) they are two flags, and the entry of "
                    "'%s' is migrated so that BOTH halves survive: the "
                    "restraints become --unrestrained-ligand %s (a re-entry "
                    "writes the SAME restraintmask this run was made with) "
                    "and the measurement is kept as meta.excluded_ligands "
                    "(so 'analyze' goes on leaving %s out of what it "
                    "MEASURES). Nothing is lost and nothing changes; pass "
                    "--unrestrained-ligand or --exclude-ligand on the "
                    "command line to decide otherwise.",
                    stage, names, names)
            else:
                # the other half could NOT be carried: say so, instead of
                # claiming nothing was lost right after losing it
                LOG.warning(
                    "state.json: this system was prepared when "
                    "--exclude-ligand did TWO things at once. Since "
                    "2026-11-27 (F446) they are two flags; the restraints "
                    "half of '%s' became --unrestrained-ligand %s, but the "
                    "MEASUREMENT half could NOT be recovered from the stored "
                    "value (%r). If that run also left a ligand out of what "
                    "'analyze' measures, pass --exclude-ligand explicitly.",
                    stage, names, value)

    # ---- persistence --------------------------------------------------- #
    def save(self) -> None:
        """Write state.json ATOMICALLY (F347): to a temporary file in the same
        folder and then os.replace. A save cut short (disk full, process
        killed) leaves the previous state.json whole, not a truncated JSON."""
        self.work.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            text = json.dumps(self.data, indent=2)
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:                    # pragma: no cover
                    pass

    # ---- queries ------------------------------------------------------- #
    def is_done(self, stage: str) -> bool:
        return self.data["stages"].get(stage, {}).get("status") == "done"

    def outputs_exist(self, outputs: list[Path]) -> bool:
        return all(Path(o).exists() and Path(o).stat().st_size > 0
                   for o in outputs)

    def outputs_unchanged(self, stage: str, outputs: list[Path]) -> bool:
        """Do the recorded outputs still have the same content?

        `outputs_exist` only checks that the file is there; this compares the
        hash with the one stored when the stage ran. A file touched by hand, a
        truncated `.pdb` or an output from ANOTHER run no longer count as
        done."""
        entry = self.data["stages"].get(stage) or {}
        stored = entry.get("outputs") or {}
        if not stored:
            return False
        for o in outputs:
            o = Path(o)
            if not o.exists() or o.stat().st_size == 0:
                return False
            previous = stored.get(o.name)
            if previous is None:
                return False
            if _sha256(o) != previous:
                LOG.info("state: '%s' changed since '%s' ran", o.name,
                         stage)
                return False
        return True

    def input_changed(self, stage: str, src) -> bool:
        """F224: is the structure the command line passes today (`src`) a
        DIFFERENT one from the one `stage` used?

        It is compared against the copy the stage left in the work dir, which
        is the only proof of what the system was built with: the
        `--structure` flag only stores the PATH, and the same name can hold
        other content (a re-downloaded structure, a hand-edited .cif). It also
        returns True if the copy in the work dir is no longer the recorded
        one.

        False when there is nothing to compare with: a system built before
        F224 (no copy) or a path that no longer exists. Then the usual rule
        applies, which is not to re-run: re-running 'separate' without the
        structure aborts the run.
        """
        entry = self.data["stages"].get(stage) or {}
        name = (entry.get("extra") or {}).get("structure_copy")
        previous = (entry.get("outputs") or {}).get(name or "")
        copy = self.work / name if name else None
        if not previous or copy is None or not copy.is_file():
            return False
        if _sha256(copy) != previous:
            return True
        src = Path(src) if src else None
        if src is None or not src.is_file():
            return False
        return _sha256(src) != previous

    def _previous_value(self, k: str, previous: dict, current: dict):
        """The value the stage was run with for key `k`.

        F88: a key the old state does not have (the flag did not exist yet)
        and that is at its default today is not a change. F94: that only holds
        if there is no other source, because it hid the converse (a site built
        with `--mcpb-fc empirical` when the flag was not recorded, re-entered
        today without flags, came out "unchanged"). For those keys the truth
        ended up in `meta.mcpb_sitio` and is looked up there first."""
        if k in previous:
            # F99: stored raw (None) but explicit today: compare with what was
            # USED, not with "the flag was not passed"
            if (previous[k] in (None, "None") and current.get(k) is not None
                    and (k in _RESOLVED_IN_META
                         or k in RESOLVED_IN_EXTRA)):
                used = resolved_from_meta(self.data, k)
                if used is not None:
                    return used
            return previous[k]
        if k in RESOLVED_IN_EXTRA and current.get(k) is not None:
            # F745 (review B1): a state.json older than the key (before
            # F652 for --membrane-orient) did not record it at all; what
            # was USED is in the stage's extra
            used = resolved_from_meta(self.data, k)
            if used is not None:
                return used
        meta_field, mapping = _META_MCPB.get(k, (None, {}))
        if meta_field:
            info = self.data.get("meta", {}).get("mcpb_sitio") or {}
            if meta_field in info and info[meta_field] in mapping:
                return mapping[info[meta_field]]
        return (current.get(k) if current.get(k) in (None, "False")
                else None)

    def args_unchanged(self, stage: str, args) -> tuple[bool, str]:
        """Was the stage run with the same arguments as now?

        Returns (same, reason). Only the flags that matter to that stage
        (STAGE_ARGS) are compared: changing --exhaustiveness has to re-run
        'dock', but not 'protonate'."""
        entry = self.data["stages"].get(stage) or {}
        previous = entry.get("args")
        current = stage_args(stage, args)
        if previous is None:
            return True, ""          # old state, nothing recorded: do not re-run
        # F219: the flags that name a persisted input are compared by CONTENT
        # against the copy in the work dir. By text, the same path with other
        # content did not re-run the stage, and 'lig.pdb' against its absolute
        # path re-ran it for no reason.
        # The comparison is against the hash the stage RECORDED in its inputs,
        # not against whatever copy is on disk today: that one may come from a
        # run that failed after copying, or be left over from an earlier run
        # made with the flag when the last one was made without it (revision 2
        # of F219).
        from . import inputs
        recorded = entry.get("inputs") or {}
        by_content = {}
        for k, stem in inputs.BY_FLAG.items():
            now, before = current.get(k), previous.get(k)
            if now in (None, "None") or before in (None, "None"):
                continue            # flag that appears or disappears: by text
            h = next((v for n, v in recorded.items()
                      if n.startswith(stem + ".")), None)
            if h is not None and Path(now).is_file():
                by_content[k] = _sha256(Path(now)) == h
        if not by_content and previous == current:
            return True, ""
        different = [k for k in set(previous) | set(current)
                     if (not by_content[k] if k in by_content
                         else self._previous_value(k, previous, current)
                         != current.get(k))]
        if not different:
            return True, ""
        detail = ", ".join(
            f"{k}: {previous.get(k)!r} -> {current.get(k)!r}"
            for k in sorted(different)[:4])
        return False, detail

    def dependency_redone(self, stage: str) -> str | None:
        """F187: the first stage `stage` depends on (DEPENDS_ON, transitively)
        that was recorded AFTER `stage`; None if there is none.

        The order comes from 'seq', a counter that goes up on every record().
        A state.json older than F187 does not have it: then the timestamps are
        compared (to the second, strictly). A stage that recorded no outputs
        (e.g. 'param' with no ligand and nothing to parameterise) feeds nobody
        and does not invalidate."""
        stages = self.data["stages"]
        own = stages.get(stage) or {}
        seen: set[str] = set()
        pending = list(DEPENDS_ON.get(stage, ()))
        if stage == "ligprep" and (own.get("extra") or {}).get(
                "pose_from_structure"):
            # F840: with --lig-in-str ligprep also reads lig_struct_raw.pdb
            # of 'separate'
            pending.append("separate")
        while pending:
            dep = pending.pop(0)
            if dep in seen:
                continue
            seen.add(dep)
            pending.extend(DEPENDS_ON.get(dep, ()))
            entry = stages.get(dep) or {}
            if entry.get("status") != "done" or not entry.get("outputs"):
                continue
            if _later(entry, own):
                return dep
        return None

    def record(self, stage: str, *, inputs: list[Path] | None = None,
               outputs: list[Path] | None = None, extra: dict | None = None,
               args=None) -> None:
        """Mark a stage as completed, with hashes of its outputs."""
        entry = {
            "status": "done",
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "inputs": {},
            "outputs": {},
        }
        for p in inputs or []:
            p = Path(p)
            if p.exists():
                entry["inputs"][p.name] = _sha256(p)
        for p in outputs or []:
            p = Path(p)
            if p.exists():
                entry["outputs"][p.name] = _sha256(p)
        # F187: recording order, to know whether a stage this one depends on
        # was redone afterwards (the timestamp is to the second)
        self.data["seq"] = int(self.data.get("seq") or 0) + 1
        entry["seq"] = self.data["seq"]
        if extra:
            entry["extra"] = extra
        args = args if args is not None else self.args
        if args is not None:
            entry["args"] = stage_args(stage, args)
        self.data["stages"][stage] = entry
        # F496: done; what it was asked for is now in its own entry
        (self.data.get(REQUESTED) or {}).pop(stage, None)
        self.save()
        LOG.debug("state: stage '%s' recorded as done", stage)

    # ---- F496: what a run asked for, before running it ----------------- #
    def request(self, stages, args, *, command: str) -> None:
        """Record, BEFORE running them, the arguments `command` is about to
        run each of `stages` with. Without this a stage that failed (and every
        stage after it, which never started) left nothing in state.json, and
        `all --from <it>` rebuilt it with the defaults: a membrane system came
        back as a water box (F496)."""
        table = self.data.setdefault(REQUESTED, {})
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        for stage in stages:
            table[stage] = {"command": command, "timestamp": stamp,
                            "args": stage_args(stage, args)}
        self.save()

    def request_failed(self, stage: str) -> None:
        """The requested `stage` started and failed (said in the log of the
        re-entry; the arguments are inherited the same way)."""
        entry = (self.data.get(REQUESTED) or {}).get(stage)
        if entry is not None:
            entry["failed"] = True
            self.save()

    def drop_request(self, stage: str) -> None:
        """The requested `stage` did not need to run (skipped because it was
        already done with the same arguments, or a ligand stage of a system
        without a ligand): nothing is pending for it."""
        if (self.data.get(REQUESTED) or {}).pop(stage, None) is not None:
            self.save()

    def set_meta(self, **kw) -> None:
        self.data["meta"].update(kw)
        self.save()
