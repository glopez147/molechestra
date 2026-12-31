"""'gui' subcommand: a VERY basic window that builds the CLI command.

For people who do not want to type flags. The window has NO logic of its own:
it is built from the cli.py parser (every option of every subcommand, one
section per group), shows the program's defaults and, on "Run", runs
`molechestra <subcommand> <flags>` in THIS same process and terminal, exactly as if
it had been typed by hand. The CLI does not change at all.

The rule that guarantees "the same as the CLI": an option is passed only if
its value is DIFFERENT from the one the window showed when it opened. Leaving
everything as it is means running the subcommand with no flags (the program
still resolves the defaults, including --config, the library and the F46
argument inheritance).

Linux (X11/Wayland with XWayland): tkinter, which already ships with the conda
env's python; in X11 the mouse wheel arrives as Button-4/5. Without DISPLAY
(ssh without -X) it warns and exits.

The model part (fields, shown defaults, building the command) does not import
tkinter, so it can be tested without a screen.
"""
from __future__ import annotations

import argparse
import os
import re
import shlex
import sys
from dataclasses import dataclass, field

from .defaults import DEFAULTS, shown as _shown
from .defaults import value as _value

#: subcommands in the order they appear in the window (the rest, at the end)
ORDER = ["all", "batch", "run", "analyze", "site-check", "pockets", "modes",
         "redock", "crossdock", "export", "mcpb", "methods", "env", "bundle",
         "params", "doctor", "install"]
#: what goes in the "Essentials" section (if the subcommand has it)
ESSENTIALS = ["structure", "smiles", "smiles_file", "proteins_file",
              "proteins_dir", "output", "chains", "no_cofactor", "cofactor",
              "cofactor_resname", "cof_reactive", "lig_reactive", "from_stage",
              "to_stage", "run"]
#: options that are a FOLDER ("..." folder button)
FOLDERS = {"output", "proteins_dir", "params_dir"}
#: metavars / dests that are a FILE ("..." file button)
_FILE_DEST = re.compile(
    r"(^structure$|^config$|_file$|_prep$|_lib$|_frcmod$|_map$|^prmtop$|"
    r"^inpcrd$|^protein(_h)?$|^ref_pdb$|^mcpb_input$|^redock_ref$|^traj$|"
    r"^cross_structure$|^modres_frcmod$|^ref$)")
NEW_SUB = "gui"
#: the help DESCRIBES the default instead of giving a value ('all', '+2' when
#: the format is EL=Q): they are not preloaded, they are read in the help
#: dests whose help mentions a default that is NOT the one the run uses
#: (membrane_nloop: PACKMOL's 50 vs packmol-memgen's 20, F239)
NO_PRELOAD = {"chains", "metal_charge", "membrane_nloop"}
#: parser group titles too long for the section list
TITLES = {"Global / working directory": "Global / directory",
          "Modified amino acids in the chain": "Modified amino acids"}
#: CLI options that still exist for compatibility but are no longer
#: recommended (their help starts like this): the window does NOT show them
OBSOLETE = re.compile(r"^\s*(\(obsolete\)|\(historical\)|\[old name)",
                      re.IGNORECASE)
#: shortcuts that repeat another option of the window (--gaff = --ff-ligand gaff)
REDUNDANT = {"gaff"}
#: file types the "..." dialog offers, per option
FILE_TYPES = {
    "smiles_file": [("SMILES (.smi)", "*.smi *.smiles *.txt *.csv")],
    "structure": [("Structure", "*.cif *.mmcif *.pdb *.ent")],
    "proteins_file": [("Table", "*.tsv *.txt *.csv")],
    "config": [("Configuration", "*.yaml *.yml *.toml")],
}


def _lists() -> dict:
    """{dest: (values, closed)} of the options the parser leaves as text but
    that have known values. The values come from the CODE that validates them
    (not from a copy): if a water model or a reaction is added, it shows up
    by itself. closed=True: only those (selection list); False: suggestions,
    something else can be typed (a binary, an integer)."""
    from . import reactions
    from .s09_tleap import WATER_MODELS
    from .resnames import BULK_SOLVENT
    ions = sorted(x for x in BULK_SOLVENT if x[-1] in "+-")
    return {
        "water": (sorted(WATER_MODELS), True),
        "reaction": ([r.name for r in reactions.CATALOGUE], True),
        "salt_cation": ([x for x in ions if x.endswith("+")], True),
        "salt_anion": ([x for x in ions if x.endswith("-")], True),
        "conda": (["mamba", "conda", "micromamba"], True),
        # leaprc.protein.<ff>: tleap accepts any that exists
        "protein_ff": (["ff14SB", "ff19SB"], False),
        "engine": (["pmemd.cuda", "pmemd", "sander"], False),
        "mini1_engine": (["auto", "same"], False),
        "charge": (["auto", "-2", "-1", "0", "1", "2"], False),
        "ntwprt": (["off", "auto"], False),
        "stop_frame": (["last"], False),
        "ref": (["first"], False),
        "analyses": (["all", "rmsd", "rmsf", "pca", "cluster", "dist",
                      "hbonds", "contacts", "mmgbsa", "natcontacts",
                      "all,mmgbsa"], False),
        "mcpb_steps": (["1,qm,2,3,4", "1", "qm", "2", "3", "4"], False),
    }


# --------------------------------------------------------------------------- #
# Relations between options                                                    #
# --------------------------------------------------------------------------- #
# The three tables below repeat what the CODE of each stage does with the
# options (the source is cited in each one): the window does not invent rules,
# it only shows the ones that already exist so that no incoherent command is
# built.
def _is_set(x) -> bool:
    return bool(x) if isinstance(x, bool) else bool(str(x or "").strip())


def _apo(v) -> bool:
    return bool(v.get("no_cofactor"))


def _box_mode(v) -> str:
    # the same rule as s01_separate._center_mode (F118: --center-xyz alone = xyz)
    import types

    from .s01_separate import _center_mode
    a = types.SimpleNamespace(
        center_on=str(v.get("center_on") or "").strip() or None,
        center_xyz=str(v.get("center_xyz") or "").strip() or None)
    return _center_mode(a, _apo(v))


def _number(x, default: float) -> float:
    try:
        return float(str(x).replace(",", "."))
    except ValueError:
        return default


#: cofactor options: without a cofactor (--no-cofactor) there is nothing to
#: apply them to
_COFACTOR_DESTS = ("cofactor", "cofactor_resname", "cofactor_chains",
                 "cofactor_lib_resname", "cofactor_prep", "cofactor_lib",
                 "cofactor_frcmod", "cofactor_map", "no_cofactor_param",
                 "cofactor_charge", "cof_reactive", "no_covalent",
                 "covalent_fuse", "lig_reactive")
_POCKET_DESTS = ("pockets", "pocket_pad", "pocket_min_score", "review_pocket")
_RESP_DESTS = ("resp_geometry", "resp_python", "resp_cores", "resp_memory",
             "resp_density")


def _rule(cond, reason):
    return (cond, reason)


#: dest -> [(condition(values, sub) for it to be ACTIVE, why not)]. An
#: inactive option is greyed out and does NOT go into the command.
RULES: dict[str, list] = {}


def _add(dests, cond, reason):
    for d in dests:
        RULES.setdefault(d, []).append(_rule(cond, reason))


_add(_COFACTOR_DESTS, lambda v, s: not _apo(v), "with --no-cofactor")
_add(["center_xyz"], lambda v, s: _box_mode(v) == "xyz",
         "needs --center-on xyz")
_add(["center_residues"], lambda v, s: _box_mode(v) == "residues",
         "needs --center-on residues")
_add(["ligand_ref_resname"],
         lambda v, s: _box_mode(v) == "ligand",
         "needs --center-on ligand")
# F840: with --lig-in-str it chooses which copy of the ligand is the pose
_add(["ligand_ref_copy"],
         lambda v, s: _box_mode(v) == "ligand"
         or bool(str(v.get("lig_in_str") or "").strip()),
         "needs --center-on ligand or --lig-in-str")
# s01_separate: center_atom is looked up in the cofactor or in the ref ligand.
_add(["center_atom"],
         lambda v, s: _box_mode(v) in ("cofactor", "ligand"),
         "only with the box on the cofactor or on the ligand")
_add(_POCKET_DESTS, lambda v, s: _box_mode(v) == "pocket",
         "only with the box on an fpocket pocket")
_add(["mcpb_metals", "mcpb_reuse_similar", "metal_charge", "metal_spin"],
         lambda v, s: str(v.get("metal_sites")) == "mcpb",
         "needs --metal-sites mcpb")
_add(["max_gap", "remodel_loops"], lambda v, s: str(v.get("on_gaps")) == "model",
         "needs --on-gaps model")
_add(["water_radius", "dock_waters"],
         lambda v, s: str(v.get("keep_waters")) in ("site", "all"),
         "needs --keep-waters site or all")
# F191: the species of the first-shell water only decides anything if some
# water goes into the docking receptor
_add(["metal_water"],
         lambda v, s: str(v.get("dock_waters")) in ("metal", "all"),
         "needs --dock-waters metal or all")
# its help: "only applies if there are metals kept with --keep-ions"
_add(["ion_model"], lambda v, s: bool(v.get("keep_ions")),
         "needs --keep-ions")
_add(["gamma_ln"],
         lambda v, s: str(v.get("thermostat") or "langevin") == "langevin",
         "only with --thermostat langevin")
_add(["igamd", "gamd_ie", "gamd_sigma0", "gamd_cmd_ns", "gamd_eq_ns"],
         lambda v, s: bool(v.get("gamd")), "needs --gamd")
_add(["slurm_partition", "slurm_time", "slurm_gres", "slurm_cpus",
          "slurm_account", "slurm_chain"],
         lambda v, s: bool(v.get("slurm")), "needs --slurm")
_add(["refresh_params", "no_struct_cache", "refresh_struct"],
         lambda v, s: not v.get("no_param_cache"),
         "with --no-param-cache there is no library")
_add(["refresh_struct"], lambda v, s: not v.get("no_struct_cache"),
         "with --no-struct-cache the geometry is not stored")
# --am1bcc switches ligand, cofactor and residues to AM1-BCC: RESP only runs
# if --modres-charges resp asks for it anyway
_add(_RESP_DESTS,
         lambda v, s: not v.get("am1bcc")
         or str(v.get("modres_charges")) == "resp",
         "with --am1bcc no RESP is computed")
_add(["salt_cation", "salt_anion"],
         lambda v, s: _number(v.get("salt_mM") or _value("salt_mM"),
                                 _value("salt_mM")) != 0,
         "with --salt-mM 0 there is no background salt")
# s07_placepose: --use-pose N skips the criterion and the review
_add(["select_by", "review_pose"],
         lambda v, s: not _is_set(v.get("use_pose")),
         "with --use-pose that pose is used")
# batch.py: each substrate comes from --smiles-file
_add(["smiles"], lambda v, s: s != "batch",
         "batch reads the SMILES from --smiles-file")
_add(["structure"],
         lambda v, s: not (_is_set(v.get("proteins_file"))
                           or _is_set(v.get("proteins_dir"))),
         "the structures come from --proteins-file/--proteins-dir")
_add(["control"],
         lambda v, s: _is_set(v.get("proteins_file"))
         or _is_set(v.get("proteins_dir")),
         "only with several proteins")


# --------------------------------------------------------------------------- #
# F387: what was added to the program after the window was written             #
# --------------------------------------------------------------------------- #
#: everything the bridge to MCPB.py steers ("with --metal-sites mcpb" in their
#: help); --heme-reference is "multiheme with --metal-sites mcpb"
_MCPB_DESTS = ("mcpb_no_opt", "mcpb_fc", "mcpb_water_angle",
             "mcpb_no_scf_aids", "mcpb_stability_maxiter", "heme_reference")
_add(_MCPB_DESTS, lambda v, s: str(v.get("metal_sites")) == "mcpb",
         "needs --metal-sites mcpb")


def _engine(v) -> str:
    """The docking engine that WILL be used (dockengines.DEFAULT_ENGINE is the
    single source of truth for the default)."""
    from .dockengines import DEFAULT_ENGINE
    return str(v.get("dock_engine") or DEFAULT_ENGINE).lower()


def _can(v, capability: str) -> bool:
    """F411: does the engine that WILL be used have this capability?

    The window asks the registry the same question the CLI asks it. When these
    rules repeated the comparison by name, the window and the CLI could
    disagree about the same flag."""
    from . import dockengines
    try:
        return dockengines.supports(_engine(v), capability)
    except KeyError:                  # an engine nobody knows: do not hide it
        return True


# the GPU options only make sense on the engine that takes the GPU
_add(["gpu_thread", "gpu_search_depth", "gpu_box_limit"],
         lambda v, s: _can(v, "gpu"),
         "needs --dock-engine vina-gpu")
# the GPU binary has its own search (--gpu-search-depth): it does not read the
# exhaustiveness (F221)
_add(["exhaustiveness"], lambda v, s: _can(v, "exhaustiveness"),
         "--dock-engine vina-gpu does not read it")
# multi-ligand and the flexible receptor only exist in the python API of
# Vina 1.2.7
_add(["flex_residues"], lambda v, s: _can(v, "flex_residues"),
         "only with --dock-engine vina-cpu")
_add(["extra_ligand"], lambda v, s: _can(v, "multi_ligand"),
         "only with --dock-engine vina-cpu")
# F450: the thread cap is a parameter of the python API of Vina. The GPU
# binary has --gpu-thread, which is another thing (lanes on the GPU)
_add(["dock_cpu"], lambda v, s: not _can(v, "gpu"),
         "only with --dock-engine vina-cpu")
# "only with --flex-residues": templates for the flexible receptor of meeko
_add(["flex_templates"], lambda v, s: _is_set(v.get("flex_residues")),
         "needs --flex-residues")
# they describe the OTHER ligands of the set: without a set there are none.
# F420/F421/F446: which one is measured, which one is left out of the
# measurement and which one is left unrestrained are choices that only exist
# once there is a set
_add(["extra_lig_reactive", "mmgbsa_extra_ligand", "exclude_ligand",
      "unrestrained_ligand", "analyze_ligand"],
         lambda v, s: _is_set(v.get("extra_ligand")),
         "needs --extra-ligand")
# "proportion of each --membrane lipid, in the same order" / F394: the exact
# number per leaflet; the two are mutually exclusive
_add(["membrane_ratio", "membrane_count", "membrane_eq_ns"],
         lambda v, s: _is_set(v.get("membrane")), "needs --membrane")
_add(["membrane_ratio"], lambda v, s: not _is_set(v.get("membrane_count")),
         "with --membrane-count the proportion is not used")
_add(["membrane_count"], lambda v, s: not _is_set(v.get("membrane_ratio")),
         "with --membrane-ratio the exact number is not used")
# "Required with --restraint/--restraints-file (no default: restraining
# production changes the ensemble)"
_add(["restraint_stages"],
         lambda v, s: _is_set(v.get("restraint"))
         or _is_set(v.get("restraints_file")),
         "needs --restraint or --restraints-file")
# "Needs --nac-triplet" (the angle is measured on the triplet)
_add(["nac_angle"], lambda v, s: _is_set(v.get("nac_triplet")),
         "needs --nac-triplet")
# "with --publish-residues: do NOT retire the superseded entries"
_add(["keep_superseded"], lambda v, s: _is_set(v.get("publish_residues")),
         "needs --publish-residues")


# F940: each clustering algorithm takes its OWN parameters. cpptraj silently
# ignores a keyword its algorithm does not use, so `analyze` aborts when one
# is passed (analysis/clustering.py) and the window greys it out instead of
# offering a field that would make the run fail.
def _cluster_algorithm(v) -> str:
    from .analysis.clustering import DEFAULT_ALGORITHM
    return str(v.get("cluster_algorithm") or DEFAULT_ALGORITHM).lower()


_add(["cluster_linkage", "cluster_epsilonplot"],
         lambda v, s: _cluster_algorithm(v) == "hieragglo",
         "needs --cluster-algorithm hieragglo")
_add(["cluster_randompoint", "cluster_kseed", "cluster_maxit"],
         lambda v, s: _cluster_algorithm(v) == "kmeans",
         "needs --cluster-algorithm kmeans")
_add(["cluster_minpoints", "cluster_kdist"],
         lambda v, s: _cluster_algorithm(v) == "dbscan",
         "needs --cluster-algorithm dbscan")
_add(["cluster_noise", "cluster_choosepoints", "cluster_distancecut",
          "cluster_densitycut", "cluster_gauss"],
         lambda v, s: _cluster_algorithm(v) == "dpeaks",
         "needs --cluster-algorithm dpeaks")
_add(["cluster_epsilon"],
         lambda v, s: _cluster_algorithm(v) != "kmeans",
         "kmeans takes no epsilon")
_add(["clusters"],
         lambda v, s: _cluster_algorithm(v) in ("hieragglo", "kmeans"),
         "dbscan and dpeaks find the number of clusters on their own")
_add(["cluster_kseed"], lambda v, s: bool(v.get("cluster_randompoint")),
         "needs --cluster-randompoint")
_add(["cluster_distancecut", "cluster_densitycut"],
         lambda v, s: str(v.get("cluster_choosepoints") or "") == "manual",
         "needs --cluster-choosepoints manual")
_add(["cluster_bb_mask"], lambda v, s: bool(v.get("cluster_backbone")),
         "needs --cluster-backbone")
_add(["cluster_sieve_seed"],
         lambda v, s: bool(v.get("cluster_sieve_random")),
         "needs --cluster-sieve-random")
_add(["cluster_repsilon"],
         lambda v, s: str(v.get("cluster_sieve_restore") or "")
         in ("sievetoframe", "sievetocentroid"),
         "needs --cluster-sieve-restore sievetoframe or sievetocentroid")


def _seeds_for(v) -> str | None:
    from .s11_mdinputs import DEFAULT_REPLICAS, _parse_seeds
    try:
        n = int(str(v.get("replicas") or DEFAULT_REPLICAS))
    except ValueError:
        return None
    if n < 1:
        return None
    return ",".join(map(str, _parse_seeds(None, n)))


def _preset(v, key):
    from .dockparams import DEFAULT_PRESET, PRESETS
    p = PRESETS.get(str(v.get("dock_preset") or DEFAULT_PRESET))
    return None if p is None else str(p[key])


#: dest -> f(values, sub): the default the program will use DEPENDING on other
#: options. The window shows it and keeps it updated as long as you do not
#: touch it; if it stays the same, it does not go into the command (the
#: program resolves it anyway).
DYNAMIC_DEFAULTS = {
    # s11_mdinputs._parse_seeds: a different seed per replica
    "seeds": lambda v, s: _seeds_for(v),
    # s11_mdinputs: DEFAULT_DT_PS, or HMR_DT_PS if the topology is --hmr
    "dt": lambda v, s: _dt(v),
    # s07_placepose: affinity in apo, distance with a cofactor
    "select_by": lambda v, s: "affinity" if _apo(v) else "distance",
    # s01_separate: pocket in apo, cofactor with a cofactor
    "center_on": lambda v, s: "pocket" if _apo(v) else "cofactor",
    # s01_separate: with fpocket the box comes from the pocket size
    "box": lambda v, s: "" if _box_mode(v) == "pocket" else None,
    # dockparams.PRESETS
    "exhaustiveness": lambda v, s: _preset(v, "exhaustiveness"),
    "poses": lambda v, s: _preset(v, "n_poses"),
    "energy_range": lambda v, s: _preset(v, "energy_range"),
    "dock_runs": lambda v, s: _preset(v, "runs"),
    # batch.py / pool.py: Path(a.output or "systems")
    "output": lambda v, s: "systems" if s == "batch" else None,
}


def _dt(v) -> str:
    from .s11_mdinputs import DEFAULT_DT_PS, HMR_DT_PS
    return str(HMR_DT_PS if v.get("hmr") else DEFAULT_DT_PS)


#: combinations the program rejects or that contradict each other
def cross_errors(cs: list[Field], values: dict, sub: str) -> list[str]:
    from . import STAGES
    v, present = values, {c.dest for c in cs}
    act = active(cs, values, sub)

    def is_given(d):
        return d in present and act.get(d, True) and _is_set(v.get(d))
    out = []
    for c in cs:
        if c.required and not _is_set(v.get(c.dest)):
            out.append(f"{c.flag}: it is required in '{sub}'")
    pairs = [("verbose", "quiet", "contradict each other"),
             ("skip_existing", "force", "contradict each other"),
             ("cofactor_prep", "cofactor_lib", "are alternatives: one or the other"),
             ("proteins_file", "proteins_dir", "are alternatives: one or the other"),
             ("review_pose", "use_pose", "contradict each other")]
    for a, b, why in pairs:
        if is_given(a) and is_given(b):
            out.append(f"--{a.replace('_', '-')} and --{b.replace('_', '-')} "
                       f"{why}")
    start, end = v.get("from_stage") or "", v.get("to_stage") or ""
    if start in STAGES and end in STAGES and \
            STAGES.index(start) > STAGES.index(end):
        out.append(f"--from {start} comes after --to {end}")
    if _apo(v) and str(v.get("center_on")) == "cofactor":
        out.append("--center-on cofactor is not possible with --no-cofactor")
    if _apo(v) and is_given("select_by") and str(v.get("select_by")) == "distance":
        out.append("--select-by distance needs a cofactor (with "
                   "--no-cofactor the criterion is affinity)")
    if _box_mode(v) == "xyz" and "center_xyz" in present and \
            not _is_set(v.get("center_xyz")):
        out.append("--center-on xyz needs --center-xyz")
    if _box_mode(v) == "residues" and "center_residues" in present and \
            not _is_set(v.get("center_residues")):
        out.append("--center-on residues needs --center-residues")
    if is_given("slurm_chain") and not _is_set(v.get("chunk_ns")):
        out.append("--slurm-chain needs --chunk-ns")
    # F387: no default on purpose (restraining production changes the ensemble)
    if (is_given("restraint") or is_given("restraints_file")) \
            and "restraint_stages" in present \
            and not _is_set(v.get("restraint_stages")):
        out.append("--restraint/--restraints-file need --restraint-stages "
                   "(min, heat, eq, prod or all)")
    # F387: membrane.lipid_names splits on ':'; with more than one lipid the
    # proportion is not guessed
    if is_given("membrane") and "membrane_ratio" in present \
            and not _is_set(v.get("membrane_ratio")) \
            and len([x for x in str(v.get("membrane")).split(":") if x.strip()]) > 1:
        out.append("--membrane with more than one lipid needs --membrane-ratio")
    return out


@dataclass
class Field:
    flag: str                       # the long form, the one that is typed
    dest: str
    kind: str                       # bool | choice | int | float | text
    group: str
    help: str = ""
    choices: list = field(default_factory=list)
    initial: str | bool = ""        # what the window shows when it opens
    multi: bool = False             # nargs '+'/'*': several values
    is_file: str | None = None      # 'file' | 'dir' | None
    own: bool = False            # the subcommand's own (not from the common ones)
    closed: bool = True            # choices: only those (False = suggestions)
    required: bool = False         # argparse required=True


# --------------------------------------------------------------------------- #
# Model                                                                        #
# --------------------------------------------------------------------------- #
def subparsers(parser: argparse.ArgumentParser) -> dict:
    sp = next(a for a in parser._actions
              if isinstance(a, argparse._SubParsersAction))
    return dict(sp.choices)


def subcommands(parser: argparse.ArgumentParser) -> list[str]:
    every = [s for s in subparsers(parser) if s != NEW_SUB]
    return ([s for s in ORDER if s in every]
            + [s for s in every if s not in ORDER])


def _type(a: argparse.Action) -> str:
    if isinstance(a, argparse._StoreTrueAction):
        return "bool"
    if a.choices:
        return "choice"
    if a.type is int:
        return "int"
    if a.type is float:
        return "float"
    return "text"


def _valid(kind: str, choices, text: str) -> bool:
    if kind == "choice":
        return text in [str(c) for c in choices]
    if kind == "int":
        try:
            int(text)
            return True
        except ValueError:
            return False
    if kind == "float":
        try:
            float(text.replace(",", "."))
            return True
        except ValueError:
            return False
    return bool(text) and not re.search(r"\s", text)


def default_from_help(help_text: str) -> str:
    """The default the help declares ('(default 2.0)', 'default: work'). Only
    the raw text; the caller decides whether it is a value or a
    description."""
    m = re.search(r"default:?\s+([^)]*)", help_text or "", re.IGNORECASE)
    if not m:
        return ""
    t = m.group(1).strip()
    t = re.split(r";|\s-\s|, which |\. |\s=\s|\s\(", t)[0].strip()
    return t.strip("'\"`.,").strip()


def shown_default(a: argparse.Action, kind: str) -> str | bool:
    """What the field shows when it opens: the argparse default if there is
    one; otherwise the one the help declares, ONLY if it is a valid value for
    the field (not a description such as 'the machine's cores minus two')."""
    if kind == "bool":
        return bool(a.default)
    if a.dest in NO_PRELOAD:
        return ""
    if a.default is None and a.dest in DEFAULTS:   # F371: the registry
        return _shown(a.dest)
    if a.default is not None:
        if isinstance(a.default, (list, tuple)):
            return " ".join(map(str, a.default))
        return str(a.default)
    t = default_from_help(a.help or "")
    if "<" in t:                      # '<output>/analysis': a template, not a value
        return ""
    # 'langevin, ntt=3' / '0.002, or 0.004 if...': the value and a remark.
    # A TEXT is only preloaded if the help gives a one-word value: otherwise
    # bits of the help were shown, such as '8' (from '8 GB') or 'CPU' (from
    # 'auto (default: CPU ...)', when the real default is auto)
    for cand in (t, re.split(r",\s|\s", t)[0].strip("'\"`:")):
        if not cand or not _valid(kind, a.choices, cand):
            continue
        if kind == "text" and re.search(r"\s", t):
            continue
        return cand
    return ""


def _group_of(sp: argparse.ArgumentParser, a: argparse.Action) -> str:
    for g in sp._action_groups:
        if a in g._group_actions:
            return g.title or "options"
    return "options"


def fields(parser: argparse.ArgumentParser, sub: str) -> list[Field]:
    sps = subparsers(parser)
    common = {a.dest for a in sps["separate"]._actions}
    lists = _lists()
    out = []
    for a in sps[sub]._actions:
        if not a.option_strings or a.dest in ("help", "command"):
            continue
        if a.dest in REDUNDANT or OBSOLETE.search(a.help or ""):
            continue                    # still in the CLI, not in the window
        kind = _type(a)
        choices, closed = [str(c) for c in (a.choices or [])], True
        if not choices and a.dest in lists:
            choices, closed = lists[a.dest]
            if closed:
                kind = "choice"
        longest = max(a.option_strings, key=len)
        # F387: the parser already says it with metavar=DIR / metavar=FILE;
        # the lists below only cover the options that do not declare one
        mv = a.metavar if isinstance(a.metavar, str) else ""
        file_kind = ("dir" if mv == "DIR" or a.dest in FOLDERS else
                     "file" if mv == "FILE" or _FILE_DEST.search(a.dest)
                     else None)
        own = a.dest not in common
        out.append(Field(
            flag=longest, dest=a.dest, kind=kind,
            group=(f"{sub} options" if own else _group_of(sps[sub], a)),
            help=(a.help or "").replace("%%", "%"),
            choices=list(choices),
            initial=shown_default(a, kind) if not (
                kind == "choice" and not a.choices) else _initial_list(
                    a, choices),
            multi=a.nargs in ("+", "*"), is_file=file_kind, own=own,
            closed=closed, required=bool(a.required)))
    # what is shown on opening is the default the program will use with the
    # other options as they are (batch: 'systems'; with fpocket: no box)
    initials = {c.dest: c.initial for c in out}
    for c in out:
        d = dynamic_default(c.dest, initials, sub)
        if d is not None:
            c.initial = d
    return out


def dynamic_default(dest: str, values: dict, sub: str) -> str | None:
    """The default that applies given the other options (DYNAMIC_DEFAULTS), or
    None if that option does not depend on anything."""
    f = DYNAMIC_DEFAULTS.get(dest)
    return None if f is None else f(values, sub)


def synchronise(cs: list[Field], values: dict, sub: str,
                auto: dict) -> dict:
    """Recompute the dynamic defaults in the fields the user did not touch.
    `auto` = {dest: last default shown} (updated in place): if the field still
    has that value, it was not touched. Returns the new values."""
    v = dict(values)
    initials = {c.dest: str(c.initial) for c in cs}
    for _ in range(3):              # short chains: no_cofactor -> center_on
        changed = False
        for d in list(auto):
            new = dynamic_default(d, v, sub)
            new = initials[d] if new is None else str(new)
            if str(v.get(d, "")) == auto[d] and new != auto[d]:
                v[d] = new
                changed = True
            if str(v.get(d, "")) == new:
                auto[d] = new
        if not changed:
            break
    return v


def reference(c: Field, values: dict, sub: str):
    """What a value is compared against to know whether the user changed it."""
    d = dynamic_default(c.dest, values, sub)
    return c.initial if d is None else d


def _initial_list(a: argparse.Action, choices: list) -> str:
    """The default of a list that comes from the code: only if the help names
    it and it is in the list. The registry first (F371): from the help,
    'tip3p (default)' does not name it and --water opened empty."""
    if a.default is None and a.dest in DEFAULTS:
        t = _shown(a.dest)
        return t if t in choices else ""
    t = default_from_help(a.help or "")
    return t if t in choices else ""


def reasons(cs: list[Field], values: dict, sub: str = "all") -> dict:
    """{dest: why it is inactive} for the options that do not apply now."""
    out = {}
    for c in cs:
        for cond, reason in RULES.get(c.dest, ()):
            if not cond(values, sub):
                out[c.dest] = reason
                break
    return out


def active(cs: list[Field], values: dict, sub: str = "all") -> dict:
    """{dest: bool} for the fields that have some rule (RULES)."""
    inactive = reasons(cs, values, sub)
    return {c.dest: c.dest not in inactive for c in cs if c.dest in RULES}


def error_of(c: Field, value) -> str:
    """'' if the value is fine (empty = not passed)."""
    if c.kind == "bool":
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if c.kind == "choice" and c.closed and text not in c.choices:
        return f"must be one of: {', '.join(c.choices)}"
    if c.kind in ("int", "float"):
        for v in (shlex.split(text) if c.multi else [text]):
            try:
                int(v) if c.kind == "int" else float(
                    v if c.multi else v.replace(",", "."))
            except ValueError:
                return ("must be an integer" if c.kind == "int"
                        else "must be a number")
    if c.multi:
        try:
            shlex.split(text)
        except ValueError as e:
            return f"unclosed quotes ({e})"
    return ""


def argv_of(sub: str, cs: list[Field], values: dict) -> list[str]:
    """The command, WITHOUT 'molechestra'. Only what changed with respect to what
    the window showed goes in; an emptied field does not go in either (= the
    default)."""
    argv = [sub]
    act = active(cs, values, sub)
    for c in cs:
        if c.dest not in values or not act.get(c.dest, True):
            continue
        v = values[c.dest]
        if c.kind == "bool":
            if bool(v) and not c.initial:
                argv.append(c.flag)
            continue
        text = str(v).strip()
        if not text or text == str(reference(c, values, sub)).strip():
            continue
        if c.kind == "float":
            text = text.replace(",", ".") if not c.multi else text
        if c.multi:
            argv += [c.flag, *shlex.split(text)]
        elif text.startswith("-"):
            argv.append(f"{c.flag}={text}")   # '-1.5,2,3' is not an option
        else:
            argv += [c.flag, text]
    return argv


def command(argv: list[str]) -> str:
    return "molechestra " + shlex.join(argv)


def tabs(sub: str, cs: list[Field]) -> list[tuple[str, list[Field]]]:
    """[(title, fields)]: Essentials (+ the subcommand's own options) first,
    then one group per section in the parser's order."""
    essentials = [c for d in ESSENTIALS for c in cs if c.dest == d]
    own = [c for c in cs if c.own and c not in essentials]
    used = {c.dest for c in essentials + own}
    out = [("Essentials", essentials + own)] if essentials or own else []
    groups: dict[str, list[Field]] = {}
    for c in cs:
        if c.dest not in used:
            groups.setdefault(c.group, []).append(c)
    for g, members in groups.items():
        title = g.split("(")[0].strip()
        title = title[:1].upper() + title[1:]
        title = TITLES.get(title, title)       # so that it fits in the list
        out.append((title, members))
    return out


# --------------------------------------------------------------------------- #
# Window                                                                       #
# --------------------------------------------------------------------------- #
BLUE, GREY, RED, RED_BACKGROUND = "#1565c0", "#607d8b", "#d9534f", "#fdf1f0"
#: window font: the first one that exists (Carlito = the free Linux Calibri);
#: if none does, the system one
FAMILIES = ("Calibri", "Carlito", "Segoe UI", "Liberation Sans", "DejaVu Sans")
FONT_POINTS = 11


def _friendly_family(available) -> str | None:
    present = {f.lower(): f for f in available}
    return next((present[f.lower()] for f in FAMILIES if f.lower() in present), None)
#: inactive field (depends on another option): lighter than GREY, which was
#: confused with the "changed" blue
GREYED = "#b0bec5"


class Window:
    def __init__(self, parser, initial_sub: str = "all"):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.parser = parser
        self.subs = subcommands(parser)
        self.result: list[str] | None = None
        self.root = tk.Tk()
        self.root.title("molechestra")
        self.root.geometry("1040x760")
        self.root.minsize(760, 480)
        st = ttk.Style(self.root)
        if "clam" in st.theme_names():
            st.theme_use("clam")
        from tkinter import font as tkfont
        family = _friendly_family(tkfont.families(self.root))
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont",
                     "TkHeadingFont", "TkTooltipFont"):
            f = tkfont.nametofont(name)
            if family:
                f.configure(family=family)
            f.configure(size=FONT_POINTS)
        self._font = tkfont.nametofont("TkDefaultFont").copy()
        large = self._font.copy()
        large.configure(size=16, weight="bold")   # in X11 a tuple with
        self._title_font = large                   # 'TkDefaultFont' does not work
        st.configure("Title.TLabel", font=large, foreground="#263238")
        changed = self._font.copy()
        changed.configure(weight="bold")
        self._changed_font = changed
        self._sync = False
        st.configure("Grey.TLabel", foreground=GREY)
        st.configure("Run.TButton", foreground="white", background=BLUE)
        st.map("Run.TButton", background=[("disabled", "#90a4ae"),
                                          ("active", "#0d47a1")])

        top = ttk.Frame(self.root, padding=(12, 10, 12, 4))
        top.pack(fill="x")
        ttk.Label(top, text="molechestra", style="Title.TLabel").pack(side="left")
        ttk.Label(top, text="  subcommand:").pack(side="left")
        self.sub = tk.StringVar(value=initial_sub if initial_sub in self.subs
                                else self.subs[0])
        cb = ttk.Combobox(top, textvariable=self.sub, values=self.subs,
                          state="readonly", width=12)
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self._build())
        self.desc = ttk.Label(top, style="Grey.TLabel")
        self.desc.pack(side="left", padx=8)
        self.search = tk.StringVar()
        ttk.Entry(top, textvariable=self.search, width=22).pack(
            side="right", padx=4)
        ttk.Label(top, text="search option:").pack(side="right")
        self.search.trace_add("write", lambda *_: self._filter())

        # sections on the left (there are 13 in 'all': as tabs they do not fit)
        body = ttk.Frame(self.root, padding=(12, 0))
        body.pack(fill="both", expand=True)
        self.section_list = tk.Listbox(body, width=36, exportselection=False,
                                       activestyle="none", relief="solid",
                                       borderwidth=1, selectbackground=BLUE,
                                       font=self._font)
        self.section_list.pack(side="left", fill="y")
        self.section_list.bind("<<ListboxSelect>>", lambda e: self._select(
            (self.section_list.curselection() or (0,))[0]))
        self.panel = ttk.Frame(body)
        self.panel.pack(side="left", fill="both", expand=True, padx=(8, 0))

        bottom = ttk.Frame(self.root, padding=(12, 6, 12, 10))
        bottom.pack(fill="x")
        ttk.Label(bottom, text="Command that will run (only what you changed "
                  "goes in, in blue; what is grey does not apply with the "
                  "other options as they are):",
                  style="Grey.TLabel").pack(anchor="w")
        self.cmd = tk.Text(bottom, height=3, wrap="word", font="TkFixedFont",
                           relief="solid", borderwidth=1, background="#f5f7f8")
        self.cmd.pack(fill="x", pady=(2, 6))
        buttons = ttk.Frame(bottom)
        buttons.pack(fill="x")
        self.status = ttk.Label(buttons, foreground=RED)
        self.status.pack(side="left")
        self.counter = ttk.Label(buttons, style="Grey.TLabel")
        self.counter.pack(side="left", padx=10)
        self.run_button = ttk.Button(buttons, text="Run", style="Run.TButton",
                                     command=self._run)
        self.run_button.pack(side="right")
        ttk.Button(buttons, text="Cancel", command=self._cancel).pack(
            side="right", padx=6)
        ttk.Button(buttons, text="Copy command", command=self._copy).pack(
            side="right")
        ttk.Button(buttons, text="Reset defaults",
                   command=self._build).pack(side="right", padx=6)
        self.root.protocol("WM_DELETE_WINDOW", self._cancel)
        self.root.bind("<Escape>", lambda e: self._cancel())
        self._build()

    # ---- construction ----------------------------------------------------- #
    def _build(self):
        for w in self.panel.winfo_children():
            w.destroy()
        self.section_list.delete(0, "end")
        sub = self.sub.get()
        sp = subparsers(self.parser)[sub]
        self.desc.configure(text=(sp.description or "").split(".")[0][:90])
        self.cs = fields(self.parser, sub)
        self.vars, self.rows, self.entries, self.labels = {}, [], {}, {}
        self.helps = {}
        # last dynamic default shown: if the field still has that value, the
        # user did not touch it and it can be recomputed (seeds <- replicas)
        self._auto = {c.dest: str(c.initial) for c in self.cs
                      if c.dest in DYNAMIC_DEFAULTS}
        self.tabs = []
        for title, members in tabs(sub, self.cs):
            frame, inner = self._scrolled_tab()
            self.section_list.insert("end", f"  {title}  ({len(members)})")
            self.tabs.append((frame, title, []))
            inner.columnconfigure(2, weight=1)
            for i, c in enumerate(members):
                self._row(inner, i, c)
        self._current = None
        self._select(0)
        self._refresh()

    def _select(self, i: int):
        if not self.tabs:
            return
        if self._current is not None:
            self.tabs[self._current][0].pack_forget()
        self.tabs[i][0].pack(fill="both", expand=True)
        self._current = i
        self.section_list.selection_clear(0, "end")
        self.section_list.selection_set(i)

    def _scrolled_tab(self):
        tk, ttk = self.tk, self.ttk
        frame = ttk.Frame(self.panel)
        canvas = tk.Canvas(frame, highlightthickness=0, background="#ffffff")
        bar = ttk.Scrollbar(frame, orient="vertical", command=canvas.yview)
        inner = tk.Frame(canvas, background="#ffffff", padx=8, pady=6)
        inner.bind("<Configure>", lambda e: canvas.configure(
            scrollregion=canvas.bbox("all")))
        win = canvas.create_window((0, 0), window=inner, anchor="nw")
        def on_resize(e):
            canvas.itemconfigure(win, width=e.width)
            # the help wraps at the width that is left (not at a fixed one)
            free = max(220, e.width - 470)
            for w in inner.grid_slaves(column=2):
                w.configure(wraplength=free)
        canvas.bind("<Configure>", on_resize)
        canvas.configure(yscrollcommand=bar.set)
        canvas.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")

        def on_wheel(ev):
            step = -1 if (getattr(ev, "num", 0) == 4 or ev.delta > 0) else 1
            canvas.yview_scroll(step * 2, "units")
        # X11 sends Button-4/5; Windows/macOS, MouseWheel
        for w in (canvas, inner):
            w.bind("<Enter>", lambda e: (
                self.root.bind_all("<Button-4>", on_wheel),
                self.root.bind_all("<Button-5>", on_wheel),
                self.root.bind_all("<MouseWheel>", on_wheel)))
        return frame, inner

    def _row(self, parent, i, c: Field):
        tk, ttk = self.tk, self.ttk
        bg = "#ffffff"
        lab = tk.Label(parent, text=c.flag, font=self._font, background=bg,
                       anchor="w", foreground="black")
        self.labels[c.dest] = lab
        lab.grid(row=2 * i, column=0, sticky="w", padx=(0, 10), pady=(6, 0))
        if c.kind == "bool":
            v = tk.BooleanVar(value=bool(c.initial))
            w = tk.Checkbutton(parent, variable=v, background=bg,
                               activebackground=bg)
            w.grid(row=2 * i, column=1, sticky="w", pady=(6, 0))
            box = w
        else:
            v = tk.StringVar(value=str(c.initial))
            box = tk.Frame(parent, background=bg)
            box.grid(row=2 * i, column=1, sticky="w", pady=(6, 0))
            if c.choices:
                # closed: ONLY those values (nothing else can be typed);
                # open: suggestions, and something can be typed (a binary, an N)
                vals = c.choices if c.initial else ["", *c.choices]
                w = ttk.Combobox(box, textvariable=v, values=vals, width=26,
                                 state="readonly" if c.closed else "normal")
            else:
                w = tk.Entry(box, textvariable=v, width=30, relief="solid",
                             borderwidth=1)
            w.pack(side="left")
            if c.is_file:
                ttk.Button(box, text="...", width=3,
                           command=lambda c=c, v=v: self._choose(c, v)).pack(
                    side="left", padx=2)
            if c.dest == "smiles" and self.sub.get() != "batch" \
                    and "batch" in self.subs:
                # several SMILES = screening: that is what 'batch' does
                ttk.Button(box, text="several (.smi)...",
                           command=self._to_batch).pack(side="left", padx=2)
            self.entries[c.dest] = w
        if c.kind == "bool":
            self.entries[c.dest] = w
        v.trace_add("write", lambda *_: self._refresh())
        self.vars[c.dest] = v
        txt = tk.Label(parent, text=c.help, foreground=GREY, background=bg,
                       justify="left", anchor="w", wraplength=560)
        self.helps[c.dest] = txt
        txt.grid(row=2 * i, column=2, rowspan=2, sticky="nw", padx=(10, 0),
                 pady=(6, 0))
        sep = tk.Frame(parent, height=1, background="#eceff1")
        sep.grid(row=2 * i + 1, column=0, columnspan=2, sticky="ew",
                 pady=(4, 0))
        row = (c, [lab, box, txt, sep])
        self.rows.append(row)
        self.tabs[-1][2].append(row)

    def _choose(self, c: Field, v):
        from tkinter import filedialog
        if c.is_file == "dir":
            r = filedialog.askdirectory(parent=self.root, title=c.flag,
                                        initialdir=os.getcwd())
        elif c.multi:
            r = filedialog.askopenfilenames(parent=self.root, title=c.flag,
                                            initialdir=os.getcwd())
            r = shlex.join(_relative(x) for x in r) if r else ""
            if r:
                v.set(r)
            return
        else:
            kinds = FILE_TYPES.get(c.dest, [])
            r = filedialog.askopenfilename(
                parent=self.root, title=c.flag, initialdir=os.getcwd(),
                filetypes=[*kinds, ("All files", "*.*")])
        if r:
            v.set(_relative(r))

    def _to_batch(self):
        """'several (.smi)': pick the file and switch to 'batch', carrying
        over what was already changed (structure, cofactor, output...)."""
        from tkinter import filedialog
        r = filedialog.askopenfilename(
            parent=self.root, title="SMILES file (one per line)",
            initialdir=os.getcwd(),
            filetypes=[*FILE_TYPES["smiles_file"], ("All files", "*.*")])
        if not r:
            return
        sub = self.sub.get()
        vals = self.values()
        changed = {c.dest: vals[c.dest] for c in self.cs
                   if c.dest in vals and c.dest != "smiles"
                   and _is_set(vals[c.dest])
                   and str(vals[c.dest]).strip()
                   != str(reference(c, vals, sub)).strip()}
        self.sub.set("batch")
        self._build()
        for d, x in changed.items():
            if d in self.vars:
                self.vars[d].set(x)
        self.vars["smiles_file"].set(_relative(r))

    # ---- state ------------------------------------------------------------ #
    def values(self) -> dict:
        return {d: v.get() for d, v in self.vars.items()}

    def _synchronise(self) -> None:
        """Recompute the defaults that depend on another option
        (DYNAMIC_DEFAULTS) in the fields the user did not touch."""
        vals = self.values()
        new = synchronise(self.cs, vals, self.sub.get(), self._auto)
        for d, x in new.items():
            if x != vals[d]:
                self.vars[d].set(x)

    def _refresh(self):
        if self._sync:
            return
        self._sync = True
        try:
            self._synchronise()
        finally:
            self._sync = False
        sub = self.sub.get()
        vals = self.values()
        errors = []
        why = reasons(self.cs, vals, sub)
        n_changed = 0
        for c in self.cs:
            if c.dest not in self.vars:
                continue
            is_active = c.dest not in why
            self._field_state(c, is_active)
            value = vals[c.dest]
            ref = reference(c, vals, sub)
            changed = is_active and (bool(value) != bool(ref) if c.kind == "bool"
                                     else str(value).strip() not in
                                     ("", str(ref).strip()))
            n_changed += changed
            lab = self.labels.get(c.dest)
            if lab is not None:
                lab.configure(foreground=(BLUE if changed else
                                          GREYED if not is_active
                                          else "black"),
                              font=self._changed_font if changed
                              else self._font)
            txt = self.helps.get(c.dest)
            if txt is not None:
                txt.configure(text=(f"[does not apply: {why[c.dest]}] "
                                    if not is_active else "") + c.help,
                              foreground=GREYED if not is_active else GREY)
            if not is_active:
                continue
            err = error_of(c, value)
            w = self.entries.get(c.dest)
            if w is not None and w.winfo_class() == "Entry":   # not a Combobox
                w.configure(background=RED_BACKGROUND if err else "white",
                            highlightcolor=RED if err else BLUE)
            if err:
                errors.append(f"{c.flag}: {err}")
        errors += cross_errors(self.cs, vals, sub)
        argv = argv_of(sub, self.cs, vals)
        self.cmd.configure(state="normal")
        self.cmd.delete("1.0", "end")
        self.cmd.insert("1.0", command(argv))
        self.cmd.configure(state="disabled")
        self.status.configure(
            text=errors[0] if errors else "",
            foreground=RED)
        self.counter.configure(text=(f"{n_changed} option(s) changed"
                                     if n_changed else "no changes: runs with "
                                     "the program's defaults"))
        self.run_button.state(["disabled"] if errors else ["!disabled"])
        self._argv, self._errors = argv, errors

    def _field_state(self, c: Field, is_active: bool):
        """Grey and not editable if it depends on another option that is not
        set."""
        w = self.entries.get(c.dest)
        if w is None:
            return
        widget_class = w.winfo_class()
        if widget_class == "TCombobox":
            w.state(["!disabled"] if is_active else ["disabled"])
            if is_active and c.closed:
                w.state(["readonly"])
        else:
            w.configure(state="normal" if is_active else "disabled")

    def _filter(self):
        q = self.search.get().strip().lower()
        first = None
        for k, (frame, title, rows) in enumerate(self.tabs):
            n = 0
            for i, (c, ws) in enumerate(rows):
                ok = (not q or q in c.flag.lower() or q in c.help.lower())
                for w in ws:
                    (w.grid if ok else w.grid_remove)()
                n += ok
            self.section_list.delete(k)
            self.section_list.insert(k, f"  {title}  ({n if q else len(rows)})")
            self.section_list.itemconfigure(k, foreground=GREY if q and not n
                                            else "black")
            if q and n and first is None:
                first = k
        self._select(first if first is not None else
                     (self._current or 0))

    # ---- buttons ---------------------------------------------------------- #
    def _copy(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(command(self._argv))

    def _run(self):
        self._refresh()
        if self._errors:
            return
        self.result = self._argv
        self.root.destroy()

    def _cancel(self):
        self.result = None
        self._cancelled = command(self._argv)
        self.root.destroy()

    def show(self) -> list[str] | None:
        self.root.mainloop()
        return self.result


def _relative(path: str) -> str:
    try:
        r = os.path.relpath(path)
        return r if not r.startswith("..") else path
    except ValueError:
        return path


def gui_cmd(argv_sub: str | None = None) -> int:
    """`molechestra gui [subcommand]`. Returns the exit code of the command run."""
    from .cli import build_parser, main
    subs = subcommands(build_parser())
    if argv_sub and argv_sub not in subs:
        print(f"ERROR: '{argv_sub}' is not a subcommand. Options: "
              f"{', '.join(subs)}", file=sys.stderr)
        return 2
    if sys.platform.startswith("linux") and not (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("ERROR: 'molechestra gui' needs a screen and there is no DISPLAY.\n"
              "  - From the machine's desktop: open a terminal there.\n"
              "  - Over ssh: connect with 'ssh -X' (or -Y).\n"
              "  - Without a screen: use the CLI as usual (molechestra all ...).",
              file=sys.stderr)
        return 2
    import importlib.util
    if importlib.util.find_spec("tkinter") is None:
        print("ERROR: tkinter is missing. In the conda env: 'conda install -c "
              "conda-forge tk'. The CLI works the same without it.",
              file=sys.stderr)
        return 2
    try:
        v = Window(build_parser(), argv_sub or "all")
    except Exception as e:  # TclError: the screen could not be opened  # noqa: BLE001
        print(f"ERROR: the window could not be opened ({e}). The CLI works "
              "the same: molechestra all ...", file=sys.stderr)
        return 2
    argv = v.show()
    if argv is None:
        built = getattr(v, "_cancelled", "")
        print("Cancelled: nothing was run."
              + (f"\nThe command built was:\n  {built}" if built else ""))
        return 0
    print(f"$ {command(argv)}", flush=True)
    return main(argv)
