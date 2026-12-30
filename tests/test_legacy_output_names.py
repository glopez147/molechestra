"""The files the pipeline produces were renamed from Spanish to English
(2026-11-22). Owner's decision: they are renamed, and the code keeps reading
the old names.

Two things are checked here:

* a work dir made BEFORE the rename (old names on disk) is still read: the
  skip of stages, the persisted input copy, the inter-residue bonds in a later
  stage, the analysis data, and what `bundle` picks up;
* a NEW run writes only the new names, and never deletes or renames the old
  files of the work dir.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

from molechestra import bonds, inputs, pipeline
from molechestra.paths import Paths, legacy, legacy_glob, legacy_names, modern_name

# helpers of the F224 tests (separate on a one-residue PDB)
from test_f224_persisted_input import PDB, _args, _run_separate, _input_structure
from test_f224_persisted_input import fake_gemmi  # noqa: F401  (fixture)


# --------------------------------------------------------------------------- #
# The helper                                                                  #
# --------------------------------------------------------------------------- #
def test_legacy_prefers_the_new_name_and_falls_back_to_the_old(tmp_path):
    new = tmp_path / "bonds.json"
    assert legacy(new) == new                    # neither exists: the new one
    (tmp_path / "enlaces.json").write_text("[]")
    assert legacy(new) == tmp_path / "enlaces.json"
    new.write_text("[]")
    assert legacy(new) == new                    # both: the new one wins


def test_legacy_names_cover_the_names_built_from_a_variable_part():
    assert "rep2_rmsd_sitio.dat" in legacy_names("rep2_rmsd_site.dat")
    assert "rep1_rmsd_complejo.dat" in legacy_names("rep1_rmsd_complex.dat")
    assert "SYS.sin_c4.parm7" in legacy_names("SYS.no_c4.parm7")
    assert "config.origen" in legacy_names("config.origin")
    assert "METODOS.es.md" in legacy_names("METHODS.es.md")
    assert "METODOS.*.md" in legacy_names("METHODS.*.md")
    assert modern_name("METODOS.en.md") == "METHODS.en.md"
    assert modern_name("RESUMEN.md") == "SUMMARY.md"
    assert modern_name("full.pdb") == "full.pdb"


def test_legacy_glob_takes_an_old_file_only_if_its_new_twin_is_missing(
        tmp_path):
    (tmp_path / "METODOS.es.md").write_text("old es")
    (tmp_path / "METODOS.en.md").write_text("old en")
    (tmp_path / "METHODS.en.md").write_text("new en")
    names = sorted(p.name for p in legacy_glob(tmp_path, "METHODS.*.md"))
    assert names == ["METHODS.en.md", "METODOS.es.md"]


# --------------------------------------------------------------------------- #
# The persisted input structure (entrada.<ext>) and the skip of 'separate'    #
# --------------------------------------------------------------------------- #
def _make_old_separate(work: Path) -> None:
    """Turns a fresh 'separate' into what a pre-rename run left on disk."""
    (work / "input.pdb").rename(work / "entrada.pdb")
    st = json.loads((work / "state.json").read_text(encoding="utf-8"))
    sep = st["stages"]["separate"]
    sep["outputs"]["entrada.pdb"] = sep["outputs"].pop("input.pdb")
    sep["extra"]["structure_copy"] = "entrada.pdb"
    (work / "state.json").write_text(json.dumps(st), encoding="utf-8")


def test_old_input_copy_is_still_found_and_skip_existing_still_skips(
        tmp_path, fake_gemmi):  # noqa: F811
    work = tmp_path / "work"
    src = _input_structure(tmp_path)
    _run_separate(work, src)
    _make_old_separate(work)

    assert Paths(work).input_structure_copy() == work / "entrada.pdb"
    ctx = pipeline.make_ctx(_args(work, src, "--skip-existing"))
    assert pipeline.should_skip("separate", ctx) is True
    # and the hash of the OLD copy still tells a different structure apart
    src.write_text(PDB.replace("-14.834", "-14.934"), encoding="utf-8")
    ctx = pipeline.make_ctx(_args(work, src, "--skip-existing"))
    assert pipeline.should_skip("separate", ctx) is False


def test_rerunning_separate_on_an_old_work_dir_writes_input_and_keeps_entrada(
        tmp_path, fake_gemmi):  # noqa: F811
    work = tmp_path / "work"
    src = _input_structure(tmp_path)
    _run_separate(work, src)
    _make_old_separate(work)
    ctx = _run_separate(work, src)
    assert (work / "input.pdb").is_file()
    assert (work / "entrada.pdb").is_file()      # never deleted
    assert ctx.paths.input_structure_copy() == work / "input.pdb"


def test_old_origin_marker_and_copy_are_still_read_on_reentry(tmp_path):
    (tmp_path / "config.yaml").write_text("a: 1\n")
    (tmp_path / "config.origen").write_text("mine.yaml\n")
    assert inputs.stored_copy(tmp_path, "config") == tmp_path / "config.yaml"
    assert inputs.original_name(tmp_path, "config") == "mine.yaml"
    # re-persisting the copy onto itself keeps the original name
    inputs.persist(tmp_path, tmp_path / "config.yaml", "config", stage="t",
                   what="t")
    assert inputs.original_name(tmp_path, "config") == "mine.yaml"


def test_a_new_persist_writes_the_origin_marker(tmp_path):
    src = tmp_path / "mine.yaml"
    src.write_text("a: 1\n")
    work = tmp_path / "work"
    inputs.persist(work, src, "config", stage="t", what="t")
    assert (work / "config.origin").read_text().strip() == "mine.yaml"
    assert not (work / "config.origen").exists()


# --------------------------------------------------------------------------- #
# Inter-residue bonds: enlaces.json read by a later stage                     #
# --------------------------------------------------------------------------- #
_BOND = {"tipo": "disulfuro",
         "a": {"chain": "A", "resseq": 3, "icode": "", "resname": "CYX",
               "atom": "SG"},
         "b": {"chain": "A", "resseq": 40, "icode": "", "resname": "CYX",
               "atom": "SG"}, "dist": 2.03}


def test_tleap_declares_the_bonds_of_an_old_enlaces_json(tmp_path,
                                                         monkeypatch):
    from molechestra import s09_tleap

    (tmp_path / "enlaces.json").write_text(json.dumps([_BOND]))
    monkeypatch.setattr(bonds, "resolve", lambda lst, pdb: [
        dict(e, ia=3, ib=40) for e in lst])
    monkeypatch.setattr(bonds, "commands", lambda res, mol="mol": [
        f"bond mol.{e['ia']}.SG mol.{e['ib']}.SG" for e in res])
    ctx = SimpleNamespace(paths=Paths(tmp_path))
    txt = s09_tleap._bond_commands(ctx)
    assert "bond mol.3.SG mol.40.SG" in txt
    # what tleap resolved goes to the NEW name; the old files stay
    assert (tmp_path / "bonds_tleap.json").is_file()
    assert (tmp_path / "enlaces.json").is_file()
    assert not (tmp_path / "enlaces_tleap.json").exists()


def test_validate_reads_an_old_enlaces_tleap_json(tmp_path, monkeypatch):
    from molechestra import s10_validate

    (tmp_path / "enlaces_tleap.json").write_text(json.dumps([_BOND]))
    seen = []
    monkeypatch.setattr(bonds, "missing_in_topology",
                        lambda res, prmtop, inpcrd, **_k: seen.append(res) or [])
    ctx = SimpleNamespace(paths=Paths(tmp_path))
    assert s10_validate._missing_declared_bonds(ctx, tmp_path / "x.prmtop",
                                                tmp_path / "x.inpcrd") == []
    assert seen and seen[0][0]["tipo"] == "disulfuro"


def test_replace_type_on_an_old_work_dir_writes_bonds_json(tmp_path):
    old = tmp_path / "enlaces.json"
    old.write_text(json.dumps([_BOND]))
    new = Paths(tmp_path).bonds_json
    bonds.replace_type(new, "metal", [])          # another type: kept
    assert [e["tipo"] for e in bonds.load(new)] == ["disulfuro"]
    assert new.is_file() and old.is_file()
    # the only bond is dropped: the old file must not come back through the
    # fallback
    bonds.replace_type(new, "disulfuro", [])
    assert bonds.load(new) == []
    assert old.is_file()


# --------------------------------------------------------------------------- #
# analyze: data and caches of an earlier analysis                             #
# --------------------------------------------------------------------------- #
def test_analysis_reads_old_dat_names(tmp_path):
    from molechestra.analysis.summary import _series

    (tmp_path / "rep1_rmsd_sitio.dat").write_text(
        "#Frame sitio ligando_sitio\n1 0.5 0.8\n2 0.6 0.9\n")
    s = _series(tmp_path / "rep1_rmsd_site.dat")
    assert s == {"sitio": [0.5, 0.6], "ligando_sitio": [0.8, 0.9]}


def test_the_no_c4_copy_of_an_old_analysis_is_reused(tmp_path):
    from molechestra.analysis.cpptraj import _parm_for_cpptraj

    prmtop = tmp_path / "SYS.prmtop"
    prmtop.write_text("%FLAG LENNARD_JONES_CCOEF\n1\n")
    old = tmp_path / "analysis" / "SYS.sin_c4.parm7"
    old.parent.mkdir()
    old.write_text("old copy\n")
    t = prmtop.stat().st_mtime
    os.utime(old, (t + 10, t + 10))
    cfg = SimpleNamespace(prmtop=prmtop, outdir=tmp_path / "analysis")
    assert _parm_for_cpptraj(cfg) == old
    old.unlink()
    new = _parm_for_cpptraj(cfg)
    assert new.name == "SYS.no_c4.parm7" and new.is_file()


def test_mmgbsa_summary_reads_an_old_energias_por_frame_csv(tmp_path):
    from molechestra.s12_analyze import _summarise_mmgbsa
    from test_mmgbsa import CSV, OUTPUT, _cfg_mmgbsa

    cfg = _cfg_mmgbsa(tmp_path)
    rep = cfg.outdir / "mmgbsa" / "rep1"
    rep.mkdir(parents=True)
    (rep / "FINAL_RESULTS_MMPBSA.dat").write_text(OUTPUT)
    (rep / "energias_por_frame.csv").write_text(CSV)
    r = _summarise_mmgbsa(cfg)
    assert "per_frame" in r["replicas"]["rep1"]


def test_mmgbsa_reuses_the_old_topologies_and_writes_new_csv_names(
        tmp_path, monkeypatch):
    from molechestra import s12_analyze
    from test_mmgbsa import _cfg_mmgbsa

    cfg = _cfg_mmgbsa(tmp_path)
    out = cfg.outdir / "mmgbsa"
    out.mkdir(parents=True)
    for n in ("complejo.prmtop", "receptor.prmtop", "ligando.prmtop"):
        (out / n).write_text("x")
    # F294: topologies are reused only with the fingerprint of their source;
    # without it they are rebuilt (test_f294_analysis_cache_source.py)
    from molechestra.analysis import energy
    from molechestra.analysis.fingerprint import write_fingerprint
    write_fingerprint(out / "complex.prmtop", energy.topologies_source(cfg))
    scripts = []
    monkeypatch.setattr("molechestra.analysis.energy.which",
                        lambda b: f"/usr/bin/{b}")
    monkeypatch.setattr("molechestra.analysis.energy.run_script",
                        lambda sh, **kw: scripts.append(sh))
    try:
        s12_analyze._ana_mmgbsa(cfg)
    except Exception:  # noqa: BLE001 - MMPBSA.py did not run: no results
        pass
    # no topology was rebuilt: the first script is already the per-replica
    # MMPBSA.py, on the OLD complex and with the NEW per-frame name
    assert scripts and "ante-MMPBSA.py" not in scripts[0]
    assert "complejo.prmtop" in scripts[0]
    assert "energies_per_frame.csv" in scripts[0]


# --------------------------------------------------------------------------- #
# bundle / methods                                                            #
# --------------------------------------------------------------------------- #
def test_bundle_of_an_old_work_dir_takes_the_old_methods_and_summary(
        tmp_path):
    from molechestra.bundle import bundle_cmd
    from test_assembly import _ctx, _system

    _system(tmp_path)
    (tmp_path / "METODOS.es.md").write_text("# Metodos\n", encoding="utf-8")
    ana = tmp_path / "analysis"
    ana.mkdir()
    (ana / "RESUMEN.md").write_text("# MD analysis\n", encoding="utf-8")
    (tmp_path / "config.yaml").write_text("a: 1\n")
    (tmp_path / "config.origen").write_text("mine.yaml\n")
    bundle_cmd(_ctx(tmp_path, system_name="X"))
    b = tmp_path / "bundle_X"
    assert (b / "METODOS.es.md").is_file()
    assert (b / "analysis" / "RESUMEN.md").is_file()
    assert (b / "preparation" / "config.origen").is_file()
    assert (b / "preparation" / "config.yaml").is_file()
    # what bundle writes itself goes with the new names
    for name in ("ASSEMBLY.json", "ASSEMBLY.md", "CONTENTS.md"):
        assert (b / name).is_file(), name
    for name in ("ARMADO.json", "ARMADO.md", "CONTENIDO.md"):
        assert not (b / name).exists(), name


def test_methods_on_an_old_work_dir_writes_the_new_names_and_keeps_the_old(
        tmp_path):
    from molechestra.methods import methods_cmd
    from test_assembly import _ctx, _system

    state_data = _system(tmp_path)
    (tmp_path / "METODOS.en.md").write_text("old\n")
    (tmp_path / "ARMADO.json").write_text("{}")
    ctx = _ctx(tmp_path, lang="en")
    ctx.state.data.update(state_data)
    methods_cmd(ctx)
    assert "System setup table" in (tmp_path / "METHODS.en.md").read_text(
        encoding="utf-8")
    assert json.loads((tmp_path / "ASSEMBLY.json").read_text())["sistema"]
    assert (tmp_path / "METODOS.en.md").read_text() == "old\n"
    assert (tmp_path / "ARMADO.json").read_text() == "{}"
