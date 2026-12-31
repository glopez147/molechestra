"""F387: the window did not know the dependencies of the options added after
it was written (metal sites, the GPU engine, flexible docking, multi-ligand,
membrane, user restraints, the NAC angle, publishing residues), so it offered
them enabled and let them into the command where the program ignores them or
aborts."""
from __future__ import annotations

import pytest

from molechestra import gui
from molechestra.cli import build_parser


@pytest.fixture(scope="module")
def parser():
    return build_parser()


def _values(cs):
    return {c.dest: c.initial for c in cs}


#: (dest to check, values that make it INACTIVE, values that ACTIVATE it)
CASES = [
    # "with --metal-sites mcpb" (the help of each one)
    ("mcpb_no_opt", {"metal_sites": "auto"}, {"metal_sites": "mcpb"}),
    ("mcpb_fc", {"metal_sites": "auto"}, {"metal_sites": "mcpb"}),
    ("mcpb_water_angle", {"metal_sites": None}, {"metal_sites": "mcpb"}),
    ("mcpb_no_scf_aids", {"metal_sites": "off"}, {"metal_sites": "mcpb"}),
    ("mcpb_stability_maxiter", {"metal_sites": "auto"}, {"metal_sites": "mcpb"}),
    # "multiheme with --metal-sites mcpb"
    ("heme_reference", {"metal_sites": "auto"}, {"metal_sites": "mcpb"}),
    # "only --dock-engine vina-gpu"
    ("gpu_thread", {"dock_engine": "vina-cpu"}, {"dock_engine": "vina-gpu"}),
    ("gpu_search_depth", {"dock_engine": None}, {"dock_engine": "vina-gpu"}),
    ("gpu_box_limit", {"dock_engine": "vina-cpu"}, {"dock_engine": "vina-gpu"}),
    # "Does NOT apply with --dock-engine vina-gpu" (the other way round)
    ("exhaustiveness", {"dock_engine": "vina-gpu"}, {"dock_engine": "vina-cpu"}),
    # "Only with --dock-engine vina-cpu"
    ("flex_residues", {"dock_engine": "vina-gpu"}, {"dock_engine": None}),
    ("extra_ligand", {"dock_engine": "vina-gpu"}, {"dock_engine": "vina-cpu"}),
    # "only with --flex-residues"
    ("flex_templates", {"flex_residues": None}, {"flex_residues": "A:69"}),
    # --extra-ligand: they describe the rest of the set
    ("extra_lig_reactive", {"extra_ligand": None}, {"extra_ligand": "CCO:ETH"}),
    # F1012 added the second half: energy.py is only reached through the
    # mmgbsa analysis, which is outside 'all'
    ("mmgbsa_extra_ligand", {"extra_ligand": None},
     {"extra_ligand": "CCO:ETH", "analyses": "all,mmgbsa"}),
    # "proportion of each --membrane lipid"
    ("membrane_ratio", {"membrane": None}, {"membrane": "POPC:POPE"}),
    # "Required with --restraint/--restraints-file"
    ("restraint_stages", {"restraint": None, "restraints_file": None},
     {"restraint": "d :1@CA :2@CA 3.0"}),
    # "Needs --nac-triplet"
    ("nac_angle", {"nac_triplet": None}, {"nac_triplet": "NDP@C4N:LIG@H1:LIG@C1"}),
    # "with --publish-residues"
    ("keep_superseded", {"publish_residues": None}, {"publish_residues": "out"}),
]


@pytest.mark.parametrize("dest,off,on", CASES)
def test_f387_the_window_knows_the_dependency(parser, dest, off, on):
    sub = next(s for s in gui.subcommands(parser)
               if any(c.dest == dest for c in gui.fields(parser, s)))
    cs = gui.fields(parser, sub)
    base = _values(cs)
    assert dest in base, f"{dest} is not in the window of '{sub}'"

    v = dict(base, **off)
    assert not gui.active(cs, v)[dest], f"{dest} should be greyed out with {off}"
    assert dest in gui.reasons(cs, v), f"{dest} has no reason with {off}"

    v = dict(base, **on)
    assert gui.active(cs, v)[dest], f"{dest} should be enabled with {on}"


def test_f387_an_inactive_option_does_not_go_into_the_command(parser):
    """The point of the rule: what is greyed out is not passed either (the
    program would ignore it, or abort)."""
    cs = gui.fields(parser, "all")
    v = _values(cs)
    # a value that is NOT the default: the window only passes what changed
    v.update(dock_engine="vina-gpu", gpu_thread="4000", exhaustiveness="64",
             flex_residues="A:69")
    argv = gui.argv_of("all", cs, v)
    assert "--gpu-thread" in argv
    assert "--exhaustiveness" not in argv and "--flex-residues" not in argv

    v.update(dock_engine="vina-cpu")
    argv = gui.argv_of("all", cs, v)
    assert "--gpu-thread" not in argv
    assert "--exhaustiveness" in argv and "--flex-residues" in argv


def test_f387_every_option_whose_help_names_another_one_was_looked_at(parser):
    """Guard for what comes next: a new option whose help says 'only with
    --x' / 'needs --x' has to declare its rule (or be listed here as
    deliberately free)."""
    import re

    subs = gui.subparsers(parser)
    # F1010: it used to name '--dock-engine' and nothing else, so the help of
    # --gpu-batch-size ("only --gpu-screen: ...") went past the guard. Any
    # 'only --<flag>' counts now.
    pattern = re.compile(r"(?:only with|needs|requires|required with|"
                         r"with --metal-sites|only --[a-z0-9-]+)", re.I)
    #: their help names another option, but they do NOT depend on it being set
    FREE = {
        "center_on", "keep_waters", "dock_engine", "no_ligand", "chains",
        "no_cofactor", "metal_sites", "heme_state", "reaction", "modres_variant",
        "modres_charges", "am1bcc", "gaff", "gaff2", "use_pose", "titration",
        "his_override", "on_gaps", "membrane", "eq_ps", "mini1_engine",
        "restraints_file", "slurm", "analyses", "reactive_pair", "nc_groups",
        "add", "smiles", "structure", "control", "select_by", "review_pose",
        # its "needs" is AmberTools >= 25, not another option
        "charge_model",
        # F902: its help names --metal-sites to send the reader there for the
        # centres it does NOT cover (the Fe-S clusters, the prosthetic
        # groups). That is a pointer, not a dependency: --keep-ions works on
        # its own and `metalsites._Detector._fes` never reads it.
        "keep_ions",
        # F943: its "only with one ligand in the site" is a condition of the
        # SYSTEM (how many ligands the prmtop has), not of another flag: the
        # window has no prmtop to ask. `analyze` aborts when it is passed to
        # a system with more than one ligand
        # (test_f943_an_explicit_ligand_mask_with_two_ligands_aborts).
        "cluster_mask",
    }
    missing = []
    for s in gui.subcommands(parser):
        for a in subs[s]._actions:
            if not a.option_strings or a.dest in ("help",):
                continue
            if a.dest in gui.RULES or a.dest in FREE:
                continue
            if pattern.search(a.help or ""):
                missing.append((s, a.option_strings[0]))
    assert not missing, (
        "options whose help names a dependency and have no rule in the "
        f"window: {sorted({f for _, f in missing})}")


def test_f387_the_window_takes_dir_and_file_from_the_parser(parser):
    """F387: the '...' button was decided by a hand-written list of dests, so
    every option added later came out without one. The parser already declares
    it with metavar=DIR / metavar=FILE: that is the single source of truth."""
    subs = gui.subparsers(parser)
    wrong = []
    for s in gui.subcommands(parser):
        by_dest = {c.dest: c for c in gui.fields(parser, s)}
        for a in subs[s]._actions:
            c = by_dest.get(a.dest) if a.option_strings else None
            if c is None or not isinstance(a.metavar, str):
                continue
            if a.metavar == "DIR" and c.is_file != "dir":
                wrong.append((a.option_strings[0], "dir", c.is_file))
            if a.metavar == "FILE" and c.is_file != "file":
                wrong.append((a.option_strings[0], "file", c.is_file))
    assert not wrong, f"options with the wrong '...' button: {sorted(set(wrong))}"


def test_f387_cross_errors_of_the_new_features(parser):
    """F387: combinations the program rejects and the window let through:
    user restraints without --restraint-stages (no default: restraining
    production changes the ensemble) and --membrane with several lipids
    without --membrane-ratio (it is not guessed)."""
    cs = gui.fields(parser, "all")
    v = _values(cs)

    v.update(restraint=["d :1@CA :2@CA 3.0"], restraint_stages="")
    assert any("--restraint-stages" in e for e in gui.cross_errors(cs, v, "all"))
    v.update(restraint_stages="eq")
    assert not any("--restraint-stages" in e
                   for e in gui.cross_errors(cs, v, "all"))

    v = dict(_values(cs), membrane="POPC:POPE", membrane_ratio="")
    assert any("--membrane-ratio" in e for e in gui.cross_errors(cs, v, "all"))
    v["membrane_ratio"] = "9:1"
    assert not any("--membrane-ratio" in e
                   for e in gui.cross_errors(cs, v, "all"))
    # one lipid alone needs no ratio
    v = dict(_values(cs), membrane="POPC", membrane_ratio="")
    assert not any("--membrane-ratio" in e
                   for e in gui.cross_errors(cs, v, "all"))
