"""Protein-only mode (--no-ligand): F165-F167.

Previously, molechestra required a ligand end to end: 'ligprep' asked for --smiles,
'assemble' and 'validate' silently turned --n-lig-copies 0 into 1 and
'analyze' aborted if the prmtop had no LIG. The P7 validation (ubiquitin and
GB3) worked around it by building with a filler ethanol and removing it before
tleap (tools/validation/nmr/prep_nmr.sh).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from molechestra import cli, pipeline
from molechestra.errors import PreflightError, StageError


def _ctx(tmp_path: Path, *argv: str, cmd: str = "all"):
    args = cli.build_parser().parse_args([cmd, "-o", str(tmp_path), *argv])
    return pipeline.make_ctx(args)


# --------------------------------------------------------------------------- #
# The flag and its incompatibilities                                           #
# --------------------------------------------------------------------------- #
def test_f165_cli_has_no_ligand():
    args = cli.build_parser().parse_args(["all", "--no-ligand"])
    assert args.no_ligand is True
    args = cli.build_parser().parse_args(["analyze", "--no-ligand"])
    assert args.no_ligand is True


def test_f165_no_ligand_with_smiles_aborts(tmp_path):
    from molechestra.context import no_ligand
    ctx = _ctx(tmp_path, "--no-ligand", "--smiles", "CCO")
    with pytest.raises(PreflightError, match="--no-ligand.*--smiles"):
        no_ligand(ctx)


@pytest.mark.parametrize("flags, name", [
    (["--reaction", "hydride-nadph"], "--reaction"),
    (["--lig-reactive", "C1"], "--lig-reactive"),
    (["--use-pose", "2"], "--use-pose"),
    (["--ref-pdb", "x.pdb"], "--ref-pdb"),
    (["--charge", "1"], "--charge"),
    (["--n-lig-copies", "2"], "--n-lig-copies"),
    (["--select-by", "affinity"], "--select-by"),
])
def test_f165_no_ligand_with_flags_that_need_a_ligand_aborts(tmp_path, flags,
                                                               name):
    from molechestra.context import check_no_ligand
    ctx = _ctx(tmp_path, "--no-ligand", *flags)
    with pytest.raises(PreflightError, match=name):
        check_no_ligand(ctx)


def test_f165_no_ligand_with_docking_parameters_only_warns(tmp_path, caplog):
    from molechestra.context import check_no_ligand
    ctx = _ctx(tmp_path, "--no-ligand", "--exhaustiveness", "8")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        check_no_ligand(ctx)
    assert "--exhaustiveness" in caplog.text and "ignoring" in caplog.text


def test_f165_mode_is_read_from_state_json_on_reentry(tmp_path):
    from molechestra.context import no_ligand
    ctx = _ctx(tmp_path)
    assert not no_ligand(ctx)
    ctx.state.set_meta(no_ligand=True)
    assert no_ligand(ctx)


def test_f165_n_lig_copies_zero_no_longer_becomes_one(tmp_path):
    """assemble and validate did `n_lig_copies or 1`: 0 silently became 1."""
    from molechestra.context import ligand_copies
    with pytest.raises(PreflightError, match="--no-ligand"):
        ligand_copies(_ctx(tmp_path, "--n-lig-copies", "0"))
    assert ligand_copies(_ctx(tmp_path)) == 1
    assert ligand_copies(_ctx(tmp_path, "--n-lig-copies", "2")) == 2
    assert ligand_copies(_ctx(tmp_path, "--no-ligand")) == 0


# --------------------------------------------------------------------------- #
# Orchestration: ligand stages are skipped and that is recorded                #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("stage", ["ligprep", "recprep", "dock", "placepose"])
def test_f165_ligand_stages_are_skipped_with_warning_and_record(
        tmp_path, monkeypatch, caplog, stage):
    ctx = _ctx(tmp_path, "--no-ligand")
    monkeypatch.setitem(pipeline.STAGE_FUNCS, stage,
                        lambda c: pytest.fail(f"{stage} should not run"))
    monkeypatch.setattr(pipeline, "for_stage", lambda *a, **k: pytest.fail(
        "without a ligand the preflight is not needed for " + stage))
    with caplog.at_level(logging.INFO, logger="molechestra"):
        pipeline.run_stage(stage, ctx)
    assert "skipped" in caplog.text and stage in caplog.text
    meta = json.loads((tmp_path / "state.json").read_text())["meta"]
    assert meta["no_ligand"] is True
    assert stage in meta["skipped_stages"]
    # not recorded as a DONE stage: 'methods' would say there was docking
    assert stage not in ctx.state.data["stages"]


def test_f165_other_stages_still_run(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, "--no-ligand")
    ran = []
    monkeypatch.setitem(pipeline.STAGE_FUNCS, "protonate",
                        lambda c: ran.append("protonate"))
    monkeypatch.setattr(pipeline, "for_stage", lambda *a, **k: None)
    pipeline.run_stage("protonate", ctx)
    assert ran == ["protonate"]


def test_f166_all_without_smiles_or_no_ligand_aborts_before_separate(
        tmp_path, monkeypatch):
    """Previously separate and protonate ran (minutes of pdb2pqr/PDBFixer) and
    only then did ligprep say --smiles was missing."""
    ctx = _ctx(tmp_path, "--structure", "x.cif")
    monkeypatch.setattr(pipeline, "run_stage", lambda s, c: pytest.fail(
        f"should not run {s}"))
    with pytest.raises(PreflightError, match="--smiles.*--no-ligand"):
        pipeline.run_all(ctx)


def test_f166_all_from_tleap_does_not_ask_for_smiles(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, "--from", "tleap", "--to", "tleap")
    ran = []
    monkeypatch.setattr(pipeline, "run_stage", lambda s, c: ran.append(s))
    pipeline.run_all(ctx)
    assert ran == ["tleap"]


def test_f165_separate_without_ligand_does_not_need_fpocket(tmp_path):
    from molechestra.preflight import needs_fpocket
    assert needs_fpocket(_ctx(tmp_path, "--no-cofactor").args)
    assert not needs_fpocket(_ctx(tmp_path, "--no-cofactor",
                                  "--no-ligand").args)
    # requested by hand, it is honoured
    assert needs_fpocket(_ctx(tmp_path, "--no-cofactor", "--no-ligand",
                              "--center-on", "pocket").args)


def test_f165_separate_without_ligand_does_not_resolve_centre_unasked(tmp_path):
    from molechestra.s01_separate import needs_center
    assert needs_center(_ctx(tmp_path).args)
    assert not needs_center(_ctx(tmp_path, "--no-ligand").args)
    assert needs_center(_ctx(tmp_path, "--no-ligand", "--center-on",
                                "residues", "--center-residues", "A:8").args)
    assert needs_center(_ctx(tmp_path, "--no-ligand", "--center-xyz",
                                "1,2,3").args)


# --------------------------------------------------------------------------- #
# param, assemble, tleap, validate                                             #
# --------------------------------------------------------------------------- #
def test_f165_param_without_ligand_parameterises_only_the_rest(tmp_path,
                                                         monkeypatch):
    from molechestra import s06_param
    ctx = _ctx(tmp_path, "--no-ligand", cmd="param")
    done = []
    monkeypatch.setattr(s06_param, "param_cofactor",
                        lambda c: done.append("cofactor"))
    monkeypatch.setattr(s06_param, "_param_modres",
                        lambda c: done.append("modres"))
    monkeypatch.setattr(s06_param, "_param_metal_mcpb",
                        lambda c: done.append("mcpb"))
    monkeypatch.setattr(s06_param, "_run_antechamber", lambda *a, **k:
                        pytest.fail("without a ligand there is no antechamber for LIG"))
    s06_param.param(ctx)
    assert done == ["cofactor", "modres", "mcpb"]
    extra = ctx.state.data["stages"]["param"]["extra"]
    assert extra["no_ligand"] is True
    assert "ligand_resname" not in ctx.state.data["meta"]


def test_f168_without_ligand_skip_existing_skips_param(tmp_path, monkeypatch):
    """F168: without a ligand, `primary_outputs["param"]` were the LIG.* files,
    which this stage does not write: with --skip-existing, 'param' was never
    skipped and with --no-param-cache + RESP it repeated the cofactor QM on
    re-entry. Now the outputs of 'param' without a ligand are the ones it wrote
    (here, the cofactor)."""
    from molechestra import s06_param

    def fake_cofactor(c):
        written = []
        for f in (c.paths.cof_mol2("NDP"), c.paths.cof_frcmod("NDP"),
                  c.paths.cof_lib("NDP")):
            f.write_text(f"parameters for {f.name}\n")
            written.append(f)
        return written

    monkeypatch.setattr(s06_param, "param_cofactor", fake_cofactor)
    monkeypatch.setattr(s06_param, "_param_modres", lambda c: [])
    monkeypatch.setattr(s06_param, "_param_metal_mcpb", lambda c: None)
    s06_param.param(_ctx(tmp_path, "--no-ligand", cmd="param"))

    ctx = _ctx(tmp_path, "--no-ligand", "--skip-existing", cmd="param")
    assert pipeline.should_skip("param", ctx)
    # an output edited by hand no longer counts as done
    ctx.paths.cof_lib("NDP").write_text("something else\n")
    assert not pipeline.should_skip("param", ctx)


def test_f168_without_ligand_and_nothing_to_parameterise_param_reruns(
        tmp_path, monkeypatch):
    """If 'param' wrote nothing (no cofactor, no modres, no MCPB) there is no
    output to check: it reruns, which costs nothing."""
    from molechestra import s06_param
    monkeypatch.setattr(s06_param, "param_cofactor", lambda c: [])
    monkeypatch.setattr(s06_param, "_param_modres", lambda c: [])
    monkeypatch.setattr(s06_param, "_param_metal_mcpb", lambda c: None)
    s06_param.param(_ctx(tmp_path, "--no-ligand", cmd="param"))
    assert not pipeline.should_skip("param", _ctx(tmp_path, "--no-ligand",
                                              "--skip-existing", cmd="param"))


PROT = """\
ATOM      1  N   ALA A   1      0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
END
"""


def test_f165_assemble_without_ligand_builds_only_the_protein(tmp_path):
    from molechestra.s08_assemble import assemble
    ctx = _ctx(tmp_path, "--no-ligand", "--no-cofactor", cmd="assemble")
    (tmp_path / "protein_amber.pdb").write_text(PROT)
    (tmp_path / "cof_chains.json").write_text("[]")
    assemble(ctx)                       # does not ask for LIG_pose.pdb
    txt = (tmp_path / "complex.pdb").read_text()
    assert " LIG " not in txt and txt.count("ATOM") == 4
    extra = ctx.state.data["stages"]["assemble"]["extra"]
    assert extra["lig_copies"] == 0


def test_f165_cofactor_clash_without_ligand_does_not_blame_the_pose(tmp_path):
    from molechestra.errors import ValidationError
    from molechestra.s08_assemble import report_clashes
    pdb = tmp_path / "c.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00"
        "           C\n"
        "HETATM    2  C1  NDP A 901       0.500   0.000   0.000  1.00  0.00"
        "           C\nEND\n")
    ctx = _ctx(tmp_path, "--no-ligand", cmd="assemble")
    with pytest.raises(ValidationError) as e:
        report_clashes(ctx, pdb, {"NDP"}, lig_resname=None)
    assert "COFACTOR" in str(e.value) and "the pose is overlapping" not in str(e.value)


def test_f165_tleap_without_ligand_neither_loads_nor_requires_the_ligand_lib(tmp_path):
    from molechestra import s09_tleap
    ctx = _ctx(tmp_path, "--no-ligand", "--no-cofactor", cmd="tleap")
    head = s09_tleap._build_header(ctx, "ff14SB", "tip3p", "gaff2", [])
    assert "LIG.lib" not in head and "LIG.frcmod" not in head
    req = [str(p.name) for p, _ in s09_tleap.input_files(ctx)]
    assert req == ["complex.pdb"]
    # with a ligand, it still requires them
    ctx = _ctx(tmp_path, "--no-cofactor", cmd="tleap")
    req = [str(p.name) for p, _ in s09_tleap.input_files(ctx)]
    assert req == ["complex.pdb", "LIG.lib", "LIG.frcmod"]
    head = s09_tleap._build_header(ctx, "ff14SB", "tip3p", "gaff2", [])
    assert "loadoff LIG.lib" in head


# --------------------------------------------------------------------------- #
# analyze (F167)                                                               #
# --------------------------------------------------------------------------- #
def _prmtop(work: Path, resnames, name="SYS.prmtop") -> Path:
    p = work / name
    lines = ["%VERSION  VERSION_STAMP = V0001.000",
              "%FLAG POINTERS", "%FORMAT(10I8)", "       1",
              "%FLAG RESIDUE_LABEL", "%FORMAT(20a4)",
              "".join(f"{r:<4}" for r in resnames)]
    p.write_text("\n".join(lines) + "\n")
    return p


def _system(tmp_path, resnames=("ALA",) * 4 + ("WAT",)):
    work = tmp_path / "S"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, list(resnames))
    (work / "rep1" / "md.nc").write_text("x")
    return work


def _cfg(work, *argv):
    from molechestra.s12_analyze import _build_cfg
    args = cli.build_parser().parse_args(
        ["analyze", "-o", str(work), "--ref", "first", "--cpptraj", "cpptraj",
         *argv])
    return _build_cfg(pipeline.make_ctx(args))


def test_f167_analyze_without_ligand_does_not_abort_and_skips_ligand_analyses(
        tmp_path, caplog):
    work = _system(tmp_path)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        cfg = _cfg(work, "--no-ligand")
    assert cfg.analyses == ["rmsd", "rmsf", "pca"]
    assert set(cfg.skipped) == {"cluster", "dist", "hbonds", "contacts"}
    assert "without a ligand" in caplog.text
    assert "no ligand" in cfg.topo.describe()


def test_f167_mode_comes_from_state_json(tmp_path):
    from molechestra.state import State
    work = _system(tmp_path)
    State(work).set_meta(no_ligand=True)
    cfg = _cfg(work)
    assert cfg.no_ligand and "cluster" not in cfg.analyses


def test_f167_with_cofactor_its_hbonds_remain(tmp_path):
    work = _system(tmp_path, ("ALA",) * 4 + ("NDP", "WAT"))
    cfg = _cfg(work, "--no-ligand", "--cof-resname", "NDP")
    assert "hbonds" in cfg.analyses and "hbonds" not in cfg.skipped


def test_f167_backbone_cluster_still_runs(tmp_path):
    work = _system(tmp_path)
    cfg = _cfg(work, "--no-ligand", "--cluster-backbone")
    assert "cluster" in cfg.analyses


@pytest.mark.parametrize("requested", ["contacts", "dist", "mmgbsa", "cluster"])
def test_f167_requesting_a_ligand_analysis_by_name_without_ligand_aborts(tmp_path,
                                                                  requested):
    work = _system(tmp_path)
    with pytest.raises(PreflightError, match="without a ligand"):
        _cfg(work, "--no-ligand", "--analyses", requested)


def test_f167_dist_with_explicit_pair_is_measured_without_ligand(tmp_path):
    """A cofactor-protein pair is a legitimate distance without a ligand."""
    work = _system(tmp_path, ("ALA",) * 4 + ("NDP", "WAT"))
    cfg = _cfg(work, "--no-ligand", "--cof-resname", "NDP", "--analyses",
               "dist", "--reactive-pair", "NDP@C4N:ALA@CA",
               "--nac-cutoff", "5")
    assert cfg.analyses == ["dist"]


def test_f167_lig_reactive_without_ligand_aborts(tmp_path):
    work = _system(tmp_path)
    with pytest.raises(PreflightError, match="--lig-reactive"):
        _cfg(work, "--no-ligand", "--lig-reactive", "C1")


def test_f167_without_no_ligand_a_prmtop_without_lig_still_aborts(tmp_path):
    """Without the declaration, a missing ligand is an error (wrong resname)."""
    work = _system(tmp_path)
    with pytest.raises(StageError, match="LIG"):
        _cfg(work)


def test_f167_declared_without_ligand_but_prmtop_has_lig_aborts(tmp_path):
    work = _system(tmp_path, ("ALA",) * 4 + ("LIG", "WAT"))
    with pytest.raises(StageError, match="without a ligand"):
        _cfg(work, "--no-ligand")


def test_f167_cpptraj_scripts_carry_no_empty_masks(tmp_path,
                                                                monkeypatch):
    from molechestra.analysis import calculations
    work = _system(tmp_path, ("ALA",) * 4 + ("NDP", "WAT"))
    cfg = _cfg(work, "--no-ligand", "--cof-resname", "NDP",
               "--cluster-backbone")
    cfg.trajs = [[work / "rep1" / "md.nc"]]
    scripts = {}
    monkeypatch.setattr(calculations._cp, "_cpptraj",
                        lambda c, name, s, tag=None: scripts.update({name: s}))
    calculations._ana_cluster(cfg)
    calculations._ana_hbonds(cfg)
    calculations._ana_rmsd(cfg)
    everything = "\n".join(scripts.values())
    assert "CLIG" not in everything and "hb_lig" not in everything
    assert "CBB" in everything and "hb_cof_don" in everything
    assert " &!@/H" not in everything and " @N*,O*" not in everything


def test_f167_summary_states_no_ligand_and_what_was_skipped(tmp_path):
    from molechestra.analysis.report import _summarize
    from molechestra.s12_analyze import AnaCfg, TopoMap
    out = tmp_path / "analysis"
    (out / "data").mkdir(parents=True)
    rows = "".join(f"{k + 1:8d} {1.0 + 0.01 * (k % 7):10.4f}\n"
                    for k in range(60))
    (out / "data" / "rep1_rmsd_bb.dat").write_text("#Frame bb\n" + rows)
    cfg = AnaCfg(
        work=tmp_path, outdir=out, prmtop=tmp_path / "x.prmtop",
        trajs=[tmp_path / "r1.nc"], ref=None, analyses=["rmsd"], stride=1,
        start=1, stop="last",
        topo=TopoMap(resnames=["ALA"] * 4, protein=[1, 2, 3, 4]),
        cof_reactive=None, lig_reactive=None, nac_cutoff=4.0, clusters=5,
        pca_modes=2, cluster_bb=False, sieve=10, cpptraj="cpptraj",
        force=False, n_boot=200, no_html=True, no_ligand=True,
        skipped={"contacts": "contacts are those of the ligand"})
    _summarize(cfg, ["rmsd"])
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["no_ligand"] is True
    assert s["omitted_no_ligand"] == {"contacts":
                                      "contacts are those of the ligand"}
    md = (out / "SUMMARY.md").read_text(encoding="utf-8")
    assert "Ligand: none" in md and "`contacts` left out" in md


@pytest.mark.parametrize("lang", ["es", "en"])
def test_f165_methods_invents_neither_ligand_nor_docking(tmp_path, lang):
    """'param' still runs without a ligand (cofactor/residues): 'methods' must not
    say the ligand was parameterised with GAFF2 or that there was docking."""
    from molechestra.methods import Data, _text
    # the key is deliberately the pre-F854 one: an old run must still
    # produce its methods (state_keys translates it on load)
    state = {"meta": {"no_ligand": True,
                      "etapas_omitidas": {"dock": "sin ligando"}},
             "stages": {"param": {"args": {}, "extra": {"no_ligand": True,
                                                         "ligand": None}},
                        "tleap": {"args": {}, "extra": {"protein_ff": "ff14SB",
                                                        "water": "tip3p"}}}}
    text = " ".join(_text(Data(tmp_path, state, lang), lang)[0])
    assert "GAFF" not in text and "Vina" not in text
    assert ("sin ligando" in text) if lang == "es" else (
        "without a ligand" in text)


def _fake_validate(monkeypatch, labels):
    """validate() with the prmtop readers replaced: what is tested is the
    ligand copy count, not the readers (they have their own tests)."""
    from molechestra import s10_validate as v
    monkeypatch.setattr(v.prmtop_io, "verify", lambda p: None)
    monkeypatch.setattr(v.prmtop_io, "h_bonds_without_shake", lambda p: [])
    monkeypatch.setattr(v, "_residue_labels", lambda p: list(labels))
    monkeypatch.setattr(v, "_natom_prmtop", lambda p: 10)
    monkeypatch.setattr(v, "_natom_inpcrd", lambda p: 10)
    monkeypatch.setattr(v, "_net_charge", lambda *a, **k: 0.0)
    monkeypatch.setattr(v, "check_hmr", lambda p, e: (False, 0, 1.0))
    monkeypatch.setattr(v, "_box_from_inpcrd", lambda p: None)
    monkeypatch.setattr(v, "_stretched_bonds", lambda *a, **k: [])
    monkeypatch.setattr(v, "_protein_geometry", lambda *a, **k: None)
    monkeypatch.setattr(v, "_missing_declared_bonds", lambda *a, **k: [])
    monkeypatch.setattr(v, "_labels", lambda p: {})
    return v


def test_f165_validate_without_ligand_expects_zero_copies(tmp_path, monkeypatch):
    v = _fake_validate(monkeypatch, ["ALA", "ALA", "WAT", "WAT"])
    for f in ("SYS.prmtop", "SYS.inpcrd"):
        (tmp_path / f).write_text("x")
    ctx = _ctx(tmp_path, "--no-ligand", "--no-cofactor", "--salt-mM", "0",
               cmd="validate")
    v.validate(ctx)
    rep = json.loads((tmp_path / "validation.json").read_text())
    assert rep["expected_lig"] == 0 and rep["no_ligand"] is True
    # the same prmtop declared WITH a ligand fails, as before
    ctx = _ctx(tmp_path, "--no-cofactor", "--salt-mM", "0", cmd="validate")
    with pytest.raises(Exception, match="ligand copies LIG=0"):
        v.validate(ctx)


def test_f165_validate_without_ligand_with_a_lig_in_the_prmtop_fails(tmp_path,
                                                                 monkeypatch):
    v = _fake_validate(monkeypatch, ["ALA", "LIG", "WAT"])
    for f in ("SYS.prmtop", "SYS.inpcrd"):
        (tmp_path / f).write_text("x")
    ctx = _ctx(tmp_path, "--no-ligand", "--no-cofactor", "--salt-mM", "0",
               cmd="validate")
    with pytest.raises(Exception, match="LIG=1 != expected 0.*--no-ligand"):
        v.validate(ctx)


def test_f165_md_inputs_without_ligand_has_no_ligand_masks(tmp_path):
    """The restraints go on the solute by exclusion (!:WAT,ions): without a
    ligand they stay the same and no LIG appears in the .in files."""
    from molechestra.s11_mdinputs import md_inputs
    ctx = _ctx(tmp_path, "--no-ligand", "--prod-ns", "1", "--replicas", "1",
               "--engine", "sander", cmd="md-inputs")
    md_inputs(ctx)
    ins = sorted(tmp_path.glob("*.in"))
    assert ins
    for f in ins:
        txt = f.read_text()
        assert "LIG" not in txt, f.name
    assert "restraintmask='!:WAT,Na+,Cl-'" in (tmp_path / "mini1.in").read_text()


# --------------------------------------------------------------------------- #
# Scientific review of 2e71a0c (F168)                                          #
# --------------------------------------------------------------------------- #
def _methods_text(tmp_path, state, lang="es"):
    from molechestra.methods import Data, _text
    return " ".join(_text(Data(tmp_path, state, lang), lang)[0])


def test_f168_methods_sees_the_published_cofactor_without_ligand(tmp_path):
    """With --cofactor nadph-ryde, param_cofactor does not write
    meta.cofactor_lib_resname: the text just said 'proteina sola'."""
    state = {"meta": {"no_ligand": True},
             "stages": {"separate": {"args": {"structure": "x.cif",
                                              "cofactor_resname": "NDP"},
                                     "extra": {"apo": False}},
                        "param": {"args": {}, "extra": {"no_ligand": True}}}}
    assert "proteina sola con su cofactor" in _methods_text(tmp_path, state)


def test_f168_methods_without_ligand_mentions_neither_complex_nor_binding_modes(tmp_path):
    state = {"meta": {"no_ligand": True},
             "stages": {"tleap": {"args": {}, "extra": {"protein_ff": "ff14SB",
                                                        "water": "tip3p"}},
                        "analyze": {}}}
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis" / "summary.json").write_text(json.dumps(
        {"analyses": ["rmsd", "cluster"], "no_ligand": True,
         "topology": {"site_residues": []}}))
    txt = _methods_text(tmp_path, state)
    assert "El complejo" not in txt and "modos de union" not in txt
    assert "backbone" in txt


def test_f168_without_ligand_site_residues_is_ignored_with_warning(tmp_path, caplog):
    work = _system(tmp_path)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        cfg = _cfg(work, "--no-ligand", "--site-residues", "1-3")
    assert cfg.site_residues == [] and "--site-residues" in caplog.text


def test_f168_dist_without_ligand_requires_explicit_nac_cutoff(tmp_path):
    """The default 4.0 A is the cofactor-substrate hydride NAC: for a
    cofactor-protein pair it has no source."""
    work = _system(tmp_path, ("ALA",) * 4 + ("NDP", "WAT"))
    base = ["--no-ligand", "--cof-resname", "NDP", "--analyses", "dist",
            "--reactive-pair", "NDP@C4N:ALA@CA"]
    with pytest.raises(PreflightError, match="--nac-cutoff"):
        _cfg(work, *base)
    assert _cfg(work, *base, "--nac-cutoff", "5").nac_cutoff == 5.0


def test_f168_with_center_on_pocket_the_cavity_flags_are_not_ignored(
        tmp_path, caplog):
    from molechestra.context import check_no_ligand
    ctx = _ctx(tmp_path, "--no-ligand", "--center-on", "pocket",
               "--pockets", "2")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        check_no_ligand(ctx)
    assert "--pockets" not in caplog.text


def test_f168_cof_reactive_without_ligand_warns(tmp_path, caplog):
    from molechestra.context import check_no_ligand
    ctx = _ctx(tmp_path, "--no-ligand", "--cof-reactive", "C4N")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        check_no_ligand(ctx)
    assert "--cof-reactive" in caplog.text


def test_f168_check_uses_the_mode_from_state_json(tmp_path):
    """Re-entering without --no-ligand with --n-lig-copies 2 on a system
    without a ligand silently returned 0 copies."""
    from molechestra.context import check_no_ligand
    ctx = _ctx(tmp_path, "--n-lig-copies", "2", cmd="assemble")
    ctx.state.set_meta(no_ligand=True)
    with pytest.raises(PreflightError, match="--n-lig-copies"):
        check_no_ligand(ctx)


def test_f168_smiles_on_a_system_without_ligand_aborts(tmp_path):
    from molechestra.context import no_ligand
    ctx = _ctx(tmp_path, "--smiles", "CCO")
    ctx.state.set_meta(no_ligand=True)
    with pytest.raises(PreflightError, match="another -o"):
        no_ligand(ctx)
