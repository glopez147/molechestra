"""molechestra gui: the model part (no display). The window only shows what comes
out of here and runs cli.main with the argv built by argv_of()."""
from __future__ import annotations

import shlex

import pytest

from molechestra import gui
from molechestra.cli import build_parser


@pytest.fixture(scope="module")
def parser():
    return build_parser()


def _values(cs):
    return {c.dest: c.initial for c in cs}


def test_all_options_of_all_subcommands_are_present(parser):
    subs = gui.subparsers(parser)
    assert "gui" not in gui.subcommands(parser)
    for s in gui.subcommands(parser):
        expected = {a.dest for a in subs[s]._actions
                     if a.option_strings and a.dest != "help"
                     and a.dest not in gui.REDUNDANT
                     and not gui.OBSOLETE.search(a.help or "")}
        cs = gui.fields(parser, s)
        assert {c.dest for c in cs} == expected, s
        in_tabs = [c.dest for _, l in gui.tabs(s, cs) for c in l]
        assert sorted(in_tabs) == sorted(expected), s   # no duplicates


@pytest.mark.parametrize("sub", ["all", "batch", "analyze", "mcpb", "dock"])
def test_untouched_gives_the_bare_subcommand(parser, sub):
    """The 'same as the CLI' guarantee: what is shown is not passed."""
    cs = gui.fields(parser, sub)
    assert gui.argv_of(sub, cs, _values(cs)) == [sub]


def test_changed_values_go_in_and_argparse_reads_them_the_same(parser):
    cs = gui.fields(parser, "all")
    v = _values(cs)
    v.update(structure="5G6R.cif", smiles="O=C1CCCC1", output="systems/x",
             box="22,22,22", ph="7,0", replicas="5", no_cofactor=True,
             center_on="xyz", center_xyz="-1.5,2,3", pdb2pqr_extra="--noopt --drop-water",
             on_gaps="ter", seed="")                 # emptied = default
    argv = gui.argv_of("all", cs, v)
    ns = parser.parse_args(argv)
    assert ns.structure == "5G6R.cif" and ns.output == "systems/x"
    assert ns.box == "22,22,22" and ns.ph == pytest.approx(7.0)
    assert ns.replicas == 5 and ns.no_cofactor is True
    assert ns.center_xyz == "-1.5,2,3"               # goes as --center-xyz=...
    assert ns.pdb2pqr_extra == "--noopt --drop-water"
    assert ns.on_gaps == "ter" and ns.seed is None
    assert "--seed" not in argv
    # the printed command can be pasted into the terminal as is
    assert parser.parse_args(shlex.split(gui.command(argv))[1:]) == ns


def test_lists(parser):
    cs = gui.fields(parser, "run")
    v = _values(cs)
    v["systems"] = "sysA 'sys B'"
    argv = gui.argv_of("run", cs, v)
    assert parser.parse_args(argv).systems == ["sysA", "sys B"]


def test_shown_defaults(parser):
    cs = {c.flag: c for c in gui.fields(parser, "all")}
    assert cs["--output"].initial == "work"
    assert cs["--engine"].initial == "pmemd.cuda"
    assert cs["--cof-reactive"].initial == "C4N"         # from the help
    assert cs["--chains"].initial == ""                  # 'all' is not a value
    assert cs["--metal-charge"].initial == ""            # '+2' is not EL=Q
    assert cs["--resp-cores"].initial == ""              # description
    assert cs["--thermostat"].initial == "langevin"      # 'langevin, ntt=3'
    assert cs["--dt"].initial == "0.002"                 # '0.002, or 0.004 if'
    assert cs["--ntwx"].initial == "1000"                # '1000 = every 2 ps'
    assert cs["--eq-stages"].initial == "5,2,1,0.5,0"
    assert cs["--no-cofactor"].kind == "bool"
    assert cs["--structure"].is_file == "file"
    assert cs["--output"].is_file == "dir"
    mc = {c.flag: c for c in gui.fields(parser, "mcpb")}
    assert mc["--mcpb-steps"].initial == "1,qm,2,3,4"


def test_validation(parser):
    cs = {c.flag: c for c in gui.fields(parser, "all")}
    assert gui.error_of(cs["--replicas"], "3") == ""
    assert "integer" in gui.error_of(cs["--replicas"], "3.5")
    assert gui.error_of(cs["--ph"], "7,4") == ""        # decimal comma
    assert "number" in gui.error_of(cs["--ph"], "siete")
    assert gui.error_of(cs["--replicas"], "") == ""     # empty = default
    assert "one of" in gui.error_of(cs["--on-gaps"], "x")


def test_default_from_help():
    assert gui.default_from_help("RMSD (default 2.0)") == "2.0"
    assert gui.default_from_help("directorio (default: work)") == "work"
    assert gui.default_from_help("pasos (default 1,qm,2,3,4)") == "1,qm,2,3,4"
    assert gui.default_from_help("sin nada") == ""


def test_without_display_warns_and_does_not_crash(monkeypatch, capsys):
    monkeypatch.setattr(gui.sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert gui.gui_cmd("all") == 2
    assert "ssh -X" in capsys.readouterr().err
    assert gui.gui_cmd("noexiste") == 2


def test_the_cli_does_not_change(parser):
    ns = parser.parse_args(["gui"])
    assert ns.command == "gui" and ns.cual == "all"
    assert parser.parse_args(["all", "--structure", "x.cif"]).command == "all"


# --------------------------------------------------------------------------- #
# Audit 2026-10-13                                                             #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("sub,flag", [
    ("all", "--modres-keep"), ("all", "--params-dir"), ("all", "--metal-spin"),
    ("all", "--mini1-engine"), ("all", "--resp-memory"), ("analyze", "--ref"),
    ("analyze", "--lig-resname"), ("analyze", "--cof-resname"),
    ("crossdock", "--cross-resname"), ("install", "--conda"),
    ("mcpb", "--mcpb-memoria"), ("analyze", "--analysis-dir")])
def test_no_fragment_of_the_help_is_preloaded(parser, sub, flag):
    """It showed 'se', 'la', 'el', 'CPU' (when the default is auto), '8'
    without 'GB' or '<output>/analysis': words of the help that are not values."""
    cs = {c.flag: c for c in gui.fields(parser, sub)}
    assert cs[flag].initial == "", (flag, cs[flag].initial)


def test_closed_values_are_lists_taken_from_the_code(parser):
    from molechestra import reactions
    from molechestra.s09_tleap import WATER_MODELS
    cs = {c.flag: c for c in gui.fields(parser, "all")}
    assert cs["--water"].kind == "choice" and cs["--water"].closed
    assert set(cs["--water"].choices) == set(WATER_MODELS)
    assert set(cs["--reaction"].choices) == {r.name for r in reactions.CATALOGUE}
    assert "Na+" in cs["--salt-cation"].choices and "K+" in cs["--salt-cation"].choices
    assert "Cl-" in cs["--salt-anion"].choices
    assert not [x for x in cs["--salt-cation"].choices if x.endswith("-")]
    inst = {c.flag: c for c in gui.fields(parser, "install")}
    assert inst["--conda"].choices == ["mamba", "conda", "micromamba"]


def test_suggested_values_can_be_typed(parser):
    """--engine accepts any binary; --charge, 'auto' or an integer: a drop-down
    list, but editable."""
    cs = {c.flag: c for c in gui.fields(parser, "all")}
    for flag, suggested in (("--engine", "sander"), ("--mini1-engine", "same"),
                           ("--charge", "auto"), ("--ntwprt", "auto"),
                           ("--protein-ff", "ff19SB")):
        assert suggested in cs[flag].choices and not cs[flag].closed, flag
    assert gui.error_of(cs["--engine"], "/opt/amber/bin/pmemd.cuda_DPFP") == ""


def test_a_hand_typed_closed_value_does_not_pass(parser):
    cs = {c.flag: c for c in gui.fields(parser, "all")}
    assert "one of" in gui.error_of(cs["--water"], "tip5p")


def test_inactive_dependants_do_not_go_into_the_command(parser):
    """--center-residues only makes sense with --center-on residues;
    --mcpb-* with --metal-sites mcpb; --gamd-* with --gamd."""
    cs = gui.fields(parser, "all")
    v = _values(cs)
    v.update(center_residues="A:69,A:72", mcpb_reuse_similar=True,
             gamd_sigma0="5.0")
    argv = gui.argv_of("all", cs, v)
    assert "--center-residues" not in argv and "--mcpb-reuse-similar" not in argv
    assert "--gamd-sigma0" not in argv
    v.update(center_on="residues", metal_sites="mcpb", gamd=True)
    argv = gui.argv_of("all", cs, v)
    assert "--center-residues" in argv and "--mcpb-reuse-similar" in argv
    assert "--gamd-sigma0" in argv
    active_map = gui.active(cs, v)
    assert active_map["center_residues"] and not active_map["center_xyz"]


def test_obsolete_and_redundant_options_are_not_in_the_window(parser):
    """They are still in the CLI (compatibility), but the window does not offer them."""
    dests = {c.dest for c in gui.fields(parser, "all")}
    assert not dests & {"covalent_link", "his_override", "gaff2", "gaff"}
    assert "ff_ligand" in dests and "res_state" in dests
    ns = parser.parse_args(["all", "--gaff"])         # the CLI does not change
    assert ns.gaff is True


def _sync(cs, v, sub="all"):
    auto = {c.dest: str(c.initial) for c in cs if c.dest in gui.DYNAMIC_DEFAULTS}
    return gui.synchronise(cs, v, sub, auto), auto


def test_the_seeds_follow_the_replicas(parser):
    """With 5 replicas the window showed 3 seeds."""
    cs = gui.fields(parser, "all")
    v, auto = _sync(cs, {**_values(cs), "replicas": "5"})
    assert v["seeds"] == "11111,22222,33333,44444,55555"
    from molechestra.s11_mdinputs import _parse_seeds
    assert v["seeds"] == ",".join(map(str, _parse_seeds(None, 5)))
    # it is what the program would do on its own: it does not go into the command
    assert "--seeds" not in gui.argv_of("all", cs, v)
    v = gui.synchronise(cs, {**v, "replicas": "2"}, "all", auto)
    assert v["seeds"] == "11111,22222"
    # hand-written seeds are not overwritten
    v = gui.synchronise(cs, {**v, "seeds": "7,8"}, "all", auto)
    v = gui.synchronise(cs, {**v, "replicas": "4"}, "all", auto)
    assert v["seeds"] == "7,8"
    assert gui.argv_of("all", cs, v)[-2:] == ["--seeds", "7,8"]


def test_hmr_shows_4_fs(parser):
    cs = gui.fields(parser, "all")
    v, _ = _sync(cs, {**_values(cs), "hmr": True})
    assert v["dt"] == "0.004"
    assert "--dt" not in gui.argv_of("all", cs, v)


def test_no_cofactor_disables_the_cofactor_options(parser):
    cs = gui.fields(parser, "all")
    v, _ = _sync(cs, {**_values(cs), "no_cofactor": True,
                      "cofactor_resname": "NDP", "cof_reactive": "N5"})
    inactive = gui.reasons(cs, v)
    for d in ("cofactor", "cofactor_resname", "cofactor_prep", "cof_reactive",
              "center_atom", "lig_reactive", "no_covalent"):
        assert d in inactive, d
    # the box switches to fpocket and the pose to affinity, as the program does
    assert v["center_on"] == "pocket" and v["select_by"] == "affinity"
    assert "pockets" not in inactive and "box" in v and v["box"] == ""
    argv = gui.argv_of("all", cs, v)
    assert argv == ["all", "--no-cofactor"]
    assert gui.cross_errors(cs, v, "all") == []


def test_docking_preset_shows_its_values(parser):
    from molechestra.dockparams import PRESETS
    cs = gui.fields(parser, "all")
    ini = {c.dest: c.initial for c in cs}
    assert ini["exhaustiveness"] == str(PRESETS["publication"]["exhaustiveness"])
    v, _ = _sync(cs, {**_values(cs), "dock_preset": "screen"})
    assert v["exhaustiveness"] == "8" and v["dock_runs"] == "1"
    assert gui.argv_of("all", cs, v) == ["all", "--dock-preset", "screen"]


@pytest.mark.parametrize("change, error", [
    ({"verbose": True, "quiet": True}, "contradict each other"),
    ({"from_stage": "dock", "to_stage": "separate"}, "comes after"),
    ({"cofactor_prep": "a.prep", "cofactor_lib": "a.lib"}, "alternatives"),
    ({"center_on": "xyz"}, "needs --center-xyz"),
    ({"slurm": True, "slurm_chain": "3"}, "--chunk-ns"),
])
def test_inconsistent_combinations(parser, change, error):
    cs = gui.fields(parser, "all")
    errs = gui.cross_errors(cs, {**_values(cs), **change}, "all")
    assert any(error in e for e in errs), errs


def test_batch_requires_the_smiles_file(parser):
    cs = gui.fields(parser, "batch")
    c = next(c for c in cs if c.dest == "smiles_file")
    assert c.is_file == "file" and c.required
    assert "smiles_file" in gui.FILE_TYPES
    v = _values(cs)
    assert any("--smiles-file" in e for e in gui.cross_errors(cs, v, "batch"))
    assert "smiles" in gui.reasons(cs, v, "batch")      # --smiles does not apply
    # the default output of batch is 'systems', not 'work'
    assert next(c for c in cs if c.dest == "output").initial == "systems"
    v["smiles_file"] = "sustratos.smi"
    assert gui.cross_errors(cs, v, "batch") == []
    assert gui.argv_of("batch", cs, v) == ["batch", "--smiles-file",
                                           "sustratos.smi"]


def test_f239_membrane_nloop_does_not_preload_another_programs_default(parser):
    """F239: the --membrane-nloop help mentions the PACKMOL default (50), but
    without the flag packmol-memgen decides (20). The window preloaded 50: a
    value the run does not use."""
    f = {c.dest: c for c in gui.fields(parser, "all")}["membrane_nloop"]
    assert f.initial == ""
