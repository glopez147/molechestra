"""--extra-ligand: OPT-IN docking of several DIFFERENT ligands at once.

Vina 1.2.7 takes a LIST in `set_ligand_from_file` and docks them together in
the same box. What is pinned down here:
  * the default does not move: with no --extra-ligand nothing changes;
  * the specification ('SMILES:RESNAME') is validated before anything runs;
  * the output is split per ligand, with the score of the SET kept in every
    file (Vina does not decompose it and molechestra does not invent it);
  * what cannot be done aborts with instructions (vina-gpu; a resname that
    collides with the main ligand's; --n-lig-copies).

vina is not installed on every machine: everything here runs on a real but
captured output. The end-to-end run is on the GPU station.
"""

from __future__ import annotations

import argparse

import pytest

from molechestra import multilig
from molechestra.errors import PreflightError, StageError

#: VERBATIM output of vina 1.2.7 docking TWO different ligands in one box,
#: measured on the GPU station on 2026-11-23 (5G6R_apo receptor, its own ligand +
#: ethanol). Trimmed in the number of atoms, not in structure.
REAL_TWO_LIGANDS = """\
MODEL 1
REMARK VINA RESULT:    -7.407      0.000      0.000
REMARK INTER + INTRA:          -7.623
REMARK INTER:                  -7.623
REMARK INTRA:                   0.000
REMARK UNBOUND:                 0.000
REMARK SMILES C1=[NH+]CCc2c1[nH]c1ccccc21
REMARK H PARENT 2 14 7 15
ROOT
ATOM      1  C   UNL     1       0.861  13.380 -16.334  1.00  0.00     0.327 C
ATOM      2  N   UNL     1      -0.217  13.149 -17.005  1.00  0.00    -0.246 N
ENDROOT
TORSDOF 0
REMARK SMILES CCO
REMARK H PARENT 3 4
ROOT
ATOM      1  C   UNL     1       3.957   5.328 -17.512  1.00  0.00     0.034 C
ATOM      2  C   UNL     1       3.445   5.891 -18.822  1.00  0.00     0.152 C
ENDROOT
BRANCH   2   3
ATOM      3  O   UNL     1       2.516   4.989 -19.406  1.00  0.00    -0.397 OA
ENDBRANCH   2   3
TORSDOF 1
ENDMDL
MODEL 2
REMARK VINA RESULT:    -7.355      5.371      6.976
REMARK SMILES C1=[NH+]CCc2c1[nH]c1ccccc21
ROOT
ATOM      1  C   UNL     1       2.722   8.063 -17.079  1.00  0.00     0.327 C
ATOM      2  N   UNL     1       3.739   7.466 -17.604  1.00  0.00    -0.246 N
ENDROOT
TORSDOF 0
REMARK SMILES CCO
ROOT
ATOM      1  C   UNL     1       4.100   6.000 -17.000  1.00  0.00     0.034 C
ATOM      2  C   UNL     1       3.500   6.500 -18.000  1.00  0.00     0.152 C
ENDROOT
BRANCH   2   3
ATOM      3  O   UNL     1       2.600   5.600 -19.000  1.00  0.00    -0.397 OA
ENDBRANCH   2   3
TORSDOF 1
ENDMDL
"""


def _args(**kw):
    base = {"extra_ligand": None, "resname": None}
    base.update(kw)
    return argparse.Namespace(**base)


# --------------------------------------------------------------------------- #
# The specification                                                            #
# --------------------------------------------------------------------------- #
def test_the_spec_carries_the_resname():
    assert multilig.parse_one("CCO:ETH") == ("CCO", "ETH")
    assert multilig.parse_one(" CC(=O)O : ac ") == ("CC(=O)O", "AC")


def test_without_a_resname_it_aborts_instead_of_inventing_one():
    with pytest.raises(PreflightError) as e:
        multilig.parse_one("CCO")
    assert "SMILES:RESNAME" in str(e.value)
    assert "does not invent" in str(e.value)


@pytest.mark.parametrize("bad", ["CCO:", "CCO:TOOLONG", "CCO:1AB", ":ETH"])
def test_a_bad_spec_aborts(bad):
    with pytest.raises(PreflightError):
        multilig.parse_one(bad)


def test_a_resname_colliding_with_the_main_ligand_aborts():
    with pytest.raises(PreflightError) as e:
        multilig.wanted(_args(extra_ligand=["CCO:LIG"], resname=None))
    assert "main ligand" in str(e.value)
    with pytest.raises(PreflightError):
        multilig.wanted(_args(extra_ligand=["CCO:SUB"], resname="SUB"))


def test_a_repeated_resname_aborts():
    with pytest.raises(PreflightError) as e:
        multilig.wanted(_args(extra_ligand=["CCO:ETH", "CCC:ETH"]))
    assert "repeated" in str(e.value)


def test_without_the_flag_nothing_changes():
    assert multilig.wanted(_args()) == []
    assert multilig.wanted(_args(extra_ligand=[])) == []


# --------------------------------------------------------------------------- #
# Splitting what Vina really writes                                            #
# --------------------------------------------------------------------------- #
def test_the_output_is_split_into_one_file_per_ligand():
    assert multilig.count_ligands_per_model(REAL_TWO_LIGANDS) == 2
    first, second = multilig.split_ligands(REAL_TWO_LIGANDS, 2)
    # each file keeps its own ligand and only its own
    assert "C1=[NH+]CCc2c1[nH]c1ccccc21" in first
    assert "REMARK SMILES CCO" not in first
    assert "REMARK SMILES CCO" in second
    assert "C1=[NH+]CC" not in second
    # one TORSDOF per model in each
    assert first.count("TORSDOF") == 2
    assert second.count("TORSDOF") == 2
    assert first.count("MODEL") == second.count("MODEL") == 2
    assert first.count("ENDMDL") == second.count("ENDMDL") == 2


def test_the_score_of_the_set_is_kept_in_every_ligands_file():
    """Vina writes ONE affinity per pose, of the whole set. Each file has to
    carry it so it can be read on its own, and nobody has to pretend it is a
    per-ligand score."""
    first, second = multilig.split_ligands(REAL_TWO_LIGANDS, 2)
    for text in (first, second):
        assert text.count("REMARK VINA RESULT") == 2
        assert "-7.407" in text and "-7.355" in text


def test_the_atoms_of_each_ligand_go_to_its_own_file():
    first, second = multilig.split_ligands(REAL_TWO_LIGANDS, 2)
    assert "0.861  13.380 -16.334" in first      # ligand 1, pose 1
    assert "0.861  13.380 -16.334" not in second
    assert "2.516   4.989 -19.406" in second     # ligand 2, pose 1
    assert "2.516   4.989 -19.406" not in first


def test_a_single_ligand_output_is_returned_whole():
    one = REAL_TWO_LIGANDS.split("REMARK SMILES CCO")[0] + "ENDMDL\n"
    assert multilig.count_ligands_per_model(one) == 1
    out = multilig.split_ligands(one, 1)
    assert len(out) == 1
    assert out[0].count("TORSDOF") == 1


def test_an_output_with_more_ligands_than_asked_for_aborts():
    with pytest.raises(StageError) as e:
        multilig.split_ligands(REAL_TWO_LIGANDS, 1)
    assert "more ligands" in str(e.value)


def test_a_truncated_output_aborts():
    cut = REAL_TWO_LIGANDS.replace("TORSDOF 1\nENDMDL\n", "ENDMDL\n")
    with pytest.raises(StageError) as e:
        multilig.split_ligands(cut, 2)
    assert "truncated" in str(e.value)


# --------------------------------------------------------------------------- #
# The stage                                                                    #
# --------------------------------------------------------------------------- #
def test_with_the_gpu_engine_it_aborts_with_the_alternative():
    from molechestra import s05_dock

    class _Ctx:
        args = _args(extra_ligand=["CCO:ETH"])
        paths = None

    with pytest.raises(PreflightError) as e:
        s05_dock._extra_ligands(_Ctx(), argparse.Namespace(engine="vina-gpu"))
    assert "vina-cpu" in str(e.value)


def test_the_cli_offers_the_repeatable_flag_and_it_is_part_of_the_identity():
    from molechestra import cli, state
    parser = cli.build_parser()
    a = parser.parse_args(["dock", "-o", "x",
                           "--extra-ligand", "CCO:ETH",
                           "--extra-ligand", "CC(=O)O:AC"])
    assert a.extra_ligand == ["CCO:ETH", "CC(=O)O:AC"]
    for stage in ("ligprep", "dock", "param", "placepose", "assemble",
                  "tleap"):
        assert "extra_ligand" in state.STAGE_ARGS[stage], stage


def test_every_ligand_of_the_set_gets_its_own_files(tmp_path):
    from molechestra import paths
    p = paths.Paths(tmp_path)
    names = {p.extra_lig_pdbqt("ETH").name, p.extra_lig_mol2("ETH").name,
             p.extra_lig_frcmod("ETH").name, p.extra_lig_lib("ETH").name,
             p.extra_dock_out("ETH").name, p.extra_lig_pose("ETH").name,
             p.lig_pdbqt.name, p.dock_out.name, p.lig_pose.name}
    assert len(names) == 9                 # nothing collides with the main one
    assert p.extra_lig_lib("eth") == p.extra_lig_lib("ETH")


def test_tleap_loads_the_parameters_of_every_ligand(tmp_path):
    """Without its .lib and its .frcmod, tleap would not know the extra
    ligand and would leave it out or die."""
    from molechestra import paths, s09_tleap

    class _Ctx:
        args = _args(extra_ligand=["CCO:ETH"], resname="LIG")

    ctx = _Ctx()
    ctx.paths = paths.Paths(tmp_path)
    wanted = [str(f) for f, _why in s09_tleap.input_files(ctx)]
    assert any(w.endswith("ETH.lib") for w in wanted)
    assert any(w.endswith("ETH.frcmod") for w in wanted)


# --------------------------------------------------------------------------- #
# Findings of the real run on the GPU station (2026-11-23)                            #
# --------------------------------------------------------------------------- #
def test_f240_the_canonical_sidecar_is_the_canonical_file_itself(tmp_path):
    """With a single candidate box and a single run, the per-run file of an
    extra ligand IS dock_out_<RESNAME>.pdbqt. Copying a file onto itself is
    not a no-op: shutil raises SameFileError, and 'dock' died AFTER docking."""
    import shutil

    from molechestra import paths, s05_dock
    p = paths.Paths(tmp_path)
    assert s05_dock._extra_sidecar(p.dock_out, "ETH") == p.extra_dock_out("ETH")
    # and that is exactly what used to blow up
    f = p.extra_dock_out("ETH")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("x", encoding="utf-8")
    with pytest.raises(shutil.SameFileError):
        shutil.copyfile(f, f)
    # with more than one box the names DO differ and the copy is real
    assert (s05_dock._extra_sidecar(p.dock_out_rank(1), "ETH")
            != p.extra_dock_out("ETH"))


def test_f243_a_repeatable_flag_survives_state_json():
    """--extra-ligand is a LIST. Stored with str() it came back as the string
    "['CCO:ETH']", and the next stage aborted saying '[' had no resname."""
    from molechestra import state
    from molechestra.config import coerce, parser_actions

    args = argparse.Namespace(smiles="CCO", resname="LIG", charge=None,
                              seed=None, extra_ligand=["CCO:ETH", "CC:ETA"])
    stored = state.stage_args("ligprep", args)
    assert isinstance(stored["extra_ligand"], str)       # json, for comparing
    back = coerce(parser_actions()["extra_ligand"], stored["extra_ligand"],
                  origin="state.json")
    assert back == ["CCO:ETH", "CC:ETA"]
    assert multilig.wanted(argparse.Namespace(extra_ligand=back,
                                              resname="LIG")) == \
        [("CCO", "ETH"), ("CC", "ETA")]


def test_f243_a_plain_string_is_still_a_plain_string():
    """Whether a value is a list is decided by the parser, not the text."""
    from molechestra.config import coerce, parser_actions
    acts = parser_actions()
    assert coerce(acts["replicas"], "3", origin="t") == 3
    assert coerce(acts["center_residues"], "A:45", origin="t") == "A:45"
    assert coerce(acts["resname"], "[not json", origin="t") == "[not json"


def test_f241_reusing_the_main_ligand_still_parameterises_the_extra_ones(
        tmp_path, monkeypatch):
    """When the main ligand came out of the parameter library, 'param'
    returned early and left the set without the .lib/.frcmod of the other
    ligands -- and said OK. 'placepose' was the one that found out."""
    from molechestra import paths, s06_param, state as state_mod

    class _Entry:
        dir = tmp_path / "entry"
        meta = {"stored_at": "2026-11-23", "n_atoms": 9, "resp_qm": None}

    class _Lib:
        def find_ligand(self, _key):
            return _Entry()

        def restore_ligand(self, _entry, *, mol2, frcmod, lib):
            for f in (mol2, frcmod, lib):
                f.write_text("reused\n", encoding="utf-8")

    seen = {"extra": 0}
    monkeypatch.setattr(s06_param, "_library_keys",
                        lambda *a, **k: (_Lib(), {"abcg2": "key"}))
    monkeypatch.setattr(s06_param, "find_by_levels",
                        lambda _f, _levels, _a: (_Entry(), "abcg2"))
    monkeypatch.setattr(s06_param, "_check_same_species", lambda *a, **k: None)
    monkeypatch.setattr(s06_param, "param_cofactor", lambda _c: [])
    monkeypatch.setattr(s06_param, "_param_modres", lambda _c: [])
    monkeypatch.setattr(s06_param, "_param_metal_mcpb", lambda _c: None)
    monkeypatch.setattr(
        s06_param, "param_extra_ligands",
        lambda *a, **k: seen.__setitem__("extra", seen["extra"] + 1))

    work = tmp_path / "sys"
    work.mkdir()
    (work / "lig_ref.pdb").write_text("END\n", encoding="utf-8")

    class _Ctx:
        work = None
        paths = None
        state = None
        args = argparse.Namespace(
            resname="LIG", charge=0, smiles="CCO", gaff2=None, gaff=None,
            ff_ligand=None, charge_model=None, am1bcc=True, ref_pdb=None,
            refresh_params=False, no_ligand=False, extra_ligand=["CC:ETH"],
            system_name="SYS", mcpb_metals=None, metal_sites=None)

    ctx = _Ctx()
    ctx.work = work
    ctx.paths = paths.Paths(work)
    ctx.state = state_mod.State(work)
    ctx.state.args = ctx.args
    s06_param.param(ctx)
    assert seen["extra"] == 1, ("the library path of 'param' did not "
                                "parameterise the extra ligands")


def test_extra_ligand_and_flex_residues_together_abort(tmp_path, monkeypatch):
    """Both read the same pdbqt Vina writes, and where the BEGIN_RES blocks
    land relative to the second ligand was NOT measured: splitting it by
    guesswork would mix a side chain with a ligand."""
    from molechestra import paths, s05_dock
    monkeypatch.setattr(s05_dock, "_flex_pair",
                        lambda _ctx, _dp: ("rigid.pdbqt", "flex.pdbqt"))
    monkeypatch.setattr(s05_dock, "_extra_ligands",
                        lambda _ctx, _dp: [("CCO", "ETH")])

    class _Ctx:
        args = argparse.Namespace(
            extra_ligand=["CCO:ETH"], resname="LIG", box=None,
            dock_preset="screen", exhaustiveness=None, poses=None,
            energy_range=None, min_rmsd=None, dock_runs=None, spacing=None,
            max_evals=None, seed=None, sf=None, dock_engine=None,
            vina_gpu_bin=None, gpu_thread=None, gpu_search_depth=None,
            gpu_box_limit=None, flex_residues="A:45")
        paths = None

    ctx = _Ctx()
    ctx.paths = paths.Paths(tmp_path)
    work = ctx.paths.work
    work.mkdir(parents=True, exist_ok=True)
    for f in (ctx.paths.receptor_pdbqt, ctx.paths.lig_pdbqt):
        f.write_text("ATOM\n", encoding="utf-8")
    ctx.paths.center_json.write_text(
        '{"center": [0, 0, 0], "box": [20, 20, 20]}', encoding="utf-8")
    with pytest.raises(PreflightError) as e:
        s05_dock.dock(ctx)
    assert "not supported" in str(e.value)


def test_a_resname_amber_already_uses_is_rejected():
    """Two different things with the same resname cannot be told apart in the
    topology, and the residue count of 'validate' would count the wrong ones."""
    for bad in ("CCO:WAT", "[Na+]:NA", "CC:HIS", "CCO:HEM"):
        with pytest.raises(PreflightError) as e:
            multilig.parse_one(bad)
        assert "AMBER already uses" in str(e.value)
    assert multilig.parse_one("CCO:ETH") == ("CCO", "ETH")


def test_extra_ligand_with_several_copies_aborts_in_dock_not_in_assemble(
        tmp_path, monkeypatch):
    """It used to abort in 'assemble', after docking AND after the RESP of
    every ligand: hours of GPU and QM for something never assembled."""
    from molechestra import s05_dock
    monkeypatch.setattr("molechestra.context.ligand_copies", lambda _c: 2)

    class _Ctx:
        args = _args(extra_ligand=["CCO:ETH"], resname="LIG")
        paths = None

    with pytest.raises(PreflightError) as e:
        s05_dock._extra_ligands(_Ctx(), argparse.Namespace(engine="vina-cpu"))
    assert "--n-lig-copies" in str(e.value)
