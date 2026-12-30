"""Block E tests: environment fingerprint, methods and the Zenodo bundle.

What is protected:
  * that `methods` **only states what is recorded**. The case behind half of
    these tests is real: `state.json` stores the arguments as STRINGS, so a
    flag that is off arrives as `"False"` -and `bool("False")` is `True`-.
    The text once claimed GAFF2 for a run done with GAFF;
  * that the code digest changes when the code changes (otherwise it is
    useless as a version identifier in a repo without git);
  * that the bundle leaves OUT the trajectories and the MMPBSA.py leftovers,
    and that the checksums match what is there;
  * that the fields the program cannot know stay visible instead of getting
    an invented default.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from molechestra.errors import PreflightError


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def _ctx(tmp_path, **extra):
    import argparse

    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    base = {"output": str(tmp_path), "lang": None, "methods_out": None,
                "env_dir": None, "no_conda_export": True, "bundle_dir": None,
                "include_trajectories": False, "zip": False, "force": False,
                "system_name": None}
    base.update(extra)
    st = State(tmp_path)
    return Ctx(args=argparse.Namespace(**base), paths=Paths(tmp_path),
               state=st, work=tmp_path)


def _state(tmp_path, stages=None, meta=None):
    d = {"version": 1, "stages": stages or {}, "meta": meta or {}}
    (tmp_path / "state.json").write_text(json.dumps(d), encoding="utf-8")
    return d


# --------------------------------------------------------------------------- #
# E#23: environment fingerprint                                                #
# --------------------------------------------------------------------------- #
def test_code_digest_changes_when_the_code_changes(tmp_path):
    """Without git there is no commit to cite: the digest takes its place, and
    it is only useful if it really tells one version from another."""
    from molechestra.envinfo import code_fingerprint

    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "templates").mkdir()
    (tmp_path / "templates" / "t.tmpl").write_text("hola\n")
    first = code_fingerprint(tmp_path)
    assert first["n_archivos"] == 2
    assert len(first["digest"]) == 64
    # same content -> same digest
    assert code_fingerprint(tmp_path)["digest"] == first["digest"]
    # one byte changes -> the digest changes
    (tmp_path / "a.py").write_text("x = 2\n")
    assert code_fingerprint(tmp_path)["digest"] != first["digest"]


def test_digest_also_depends_on_the_file_NAMES(tmp_path):
    """Renaming a file is a code change."""
    from molechestra.envinfo import code_fingerprint

    (tmp_path / "a.py").write_text("x = 1\n")
    before = code_fingerprint(tmp_path)["digest"]
    (tmp_path / "a.py").rename(tmp_path / "b.py")
    assert code_fingerprint(tmp_path)["digest"] != before


def test_pycache_is_excluded(tmp_path):
    from molechestra.envinfo import code_fingerprint

    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.py").write_text("basura\n")
    assert code_fingerprint(tmp_path)["n_archivos"] == 1


def test_each_file_hash_is_the_real_sha256(tmp_path):
    from molechestra.envinfo import code_fingerprint

    (tmp_path / "a.py").write_bytes(b"contenido\n")
    r = code_fingerprint(tmp_path)
    assert r["archivos"]["a.py"] == hashlib.sha256(b"contenido\n").hexdigest()


def test_fingerprint_carries_what_must_be_declared():
    from molechestra.envinfo import fingerprint

    h = fingerprint(Path(__file__).parent.parent / "molechestra")
    for key in ("mdprep", "python", "sistema", "conda", "binarios",
                  "modulos", "gpu"):
        assert key in h
    assert h["mdprep"]["codigo"]["n_archivos"] > 20
    # the modules that are always present in the test environment
    assert "numpy" in h["modulos"] or "rdkit" in h["modulos"]


def test_each_binary_carries_its_PATH_not_only_the_version():
    """The path is the information: it shows whether pmemd.cuda came from the
    conda env or from a separate Amber installation."""
    from molechestra.envinfo import binary_versions

    for v in binary_versions().values():
        assert "ruta" in v and "version" in v
        assert v["ruta"]


def test_container_recipe_says_amber_cannot_go_inside(tmp_path):
    """Amber has a paid licence: putting it in an image that gets distributed
    is a violation, and the file has to say so."""
    from molechestra.envinfo import apptainer_def

    txt = apptainer_def(tmp_path, None).read_text(encoding="utf-8")
    assert "licence" in txt.lower()
    assert "pmemd.cuda" in txt
    assert "-B" in txt and "amber26" in txt        # how to mount it from outside
    assert "AmberTools" in txt                     # the free part does go in


def test_env_writes_versions_json(tmp_path):
    from molechestra.envinfo import env_cmd

    env_cmd(_ctx(tmp_path))
    d = json.loads((tmp_path / "environment" / "versions.json").read_text(
        encoding="utf-8"))
    assert d["mdprep"]["codigo"]["digest"]
    assert (tmp_path / "environment" / "Apptainer.def").exists()


def test_env_dir_is_not_duplicated(tmp_path):
    """The usual gotcha: with a relative -o, joining the default with work
    twice gives 'systems/X/systems/X/environment'."""
    from molechestra.paths import subdir

    assert subdir(Path("systems/X"), None, "environment").name == "environment"
    assert "systems" not in str(
        subdir(Path("systems/X"), None, "environment").parent.name)
    # what comes from the command line IS joined to work
    r = subdir(Path("systems/X"), "otra", "environment")
    assert r.parent.name == "X" and r.name == "otra"


# --------------------------------------------------------------------------- #
# E#22: methods section                                                        #
# --------------------------------------------------------------------------- #
def test_off_flag_stored_as_STRING_is_not_read_as_on(tmp_path):
    """The real bug: state.json stores `"gaff2": "False"` and `bool("False")`
    is `True`, so the text claimed GAFF2 for a run done with GAFF."""
    from molechestra.methods import Data

    d = Data(tmp_path, {"stages": {"param": {"args": {"gaff2": "False",
                                                       "otro": "True"}}}})
    assert d.arg("param", "gaff2") is False
    assert d.arg("param", "otro") is True


def test_force_field_comes_from_what_the_stage_RESOLVED(tmp_path):
    from molechestra.methods import Data, _text

    _state(tmp_path, {"param": {"args": {"gaff2": "False"},
                                "extra": {"ff": "gaff"}}})
    d = Data(tmp_path, json.loads((tmp_path / "state.json").read_text()))
    text = " ".join(_text(d, "en")[0])
    assert "GAFF and" in text and "GAFF2" not in text


def test_with_real_gaff2_it_says_so(tmp_path):
    from molechestra.methods import Data, _text

    _state(tmp_path, {"param": {"args": {}, "extra": {"ff": "gaff2"}}})
    d = Data(tmp_path, json.loads((tmp_path / "state.json").read_text()))
    assert "GAFF2" in " ".join(_text(d, "en")[0])


def test_unrecorded_items_stay_visible_not_invented(tmp_path):
    """A methods text that says 'Langevin' because it is the default, when the
    run used Berendsen, is worse than a gap."""
    from molechestra.methods import Data, _text

    _state(tmp_path, {"md-inputs": {"extra": {"replicas": 3, "prod_ns": 50}}})
    d = Data(tmp_path, json.loads((tmp_path / "state.json").read_text()),
              "en")
    text = " ".join(_text(d, "en")[0])
    assert "TO BE COMPLETED: thermostat" in text
    assert "TO BE COMPLETED: temperature" in text
    assert "Langevin" not in text
    assert set(d.missing_items) >= {"thermostat", "temperature"}


def test_placeholders_follow_the_language(tmp_path):
    """A '[COMPLETAR: heating length]' in the middle of an English paragraph
    looks like what it is: carelessness."""
    from molechestra.methods import Data, _text

    st = {"md-inputs": {"extra": {"replicas": 1}}}
    _state(tmp_path, st)
    en = Data(tmp_path, {"stages": st}, "en")
    _text(en, "en")
    es = Data(tmp_path, {"stages": st}, "es")
    _text(es, "es")
    assert "thermostat" in en.missing_items and "termostato" not in en.missing_items
    assert "termostato" in es.missing_items and "thermostat" not in es.missing_items


def test_recorded_items_are_stated(tmp_path):
    from molechestra.methods import Data, _text

    st = {"md-inputs": {"extra": {
        "temp": 310.0, "dt_ps": 0.004, "thermostat": "langevin",
        "barostat": "mc", "gamma_ln": 1.5, "hmr": True, "replicas": 4,
        "prod_ns": 100.0, "seeds": [1, 2, 3, 4], "eq_stages": [5.0, 0.0],
        "eq_ps": 400.0, "heat_ps": 60.0, "ntwx": 2500}}}
    _state(tmp_path, st)
    d = Data(tmp_path, {"stages": st}, "en")
    text, cites = _text(d, "en")
    t = " ".join(text)
    assert "310" in t and "Langevin" in t and "Monte Carlo" in t
    assert "1.5 ps^-1" in t
    assert "4 fs timestep" in t and "hydrogen mass repartitioning" in t.lower()
    assert "4 independent replicas of 100 ns" in t and "400 ns in total" in t
    assert "1, 2, 3, 4" in t
    assert d.missing_items == []
    assert {"langevin", "mcbarostat", "hmr", "shake", "pme"} <= set(cites)


def test_only_references_for_what_was_used_are_cited(tmp_path):
    from molechestra.methods import Data, _text

    st = {"tleap": {"extra": {"protein_ff": "ff14SB", "water": "tip3p",
                              "buffer": 10.0}}}
    _state(tmp_path, st)
    _, cites = _text(Data(tmp_path, {"stages": st}), "en")
    assert "ff14SB" in cites and "tip3p" in cites
    assert "mmgbsa" not in cites and "opc" not in cites and "hmr" not in cites


def test_force_field_citation_is_not_lost_to_case(tmp_path):
    """tleap writes 'ff14SB'; the table has that key. A plain lower-case
    lookup would silently lose the citation."""
    from molechestra.methods import Data, _text

    for spelled in ("ff14SB", "ff14sb", "FF14SB"):
        st = {"tleap": {"extra": {"protein_ff": spelled, "buffer": 10}}}
        _, cites = _text(Data(tmp_path, {"stages": st}), "en")
        assert "ff14SB" in cites, spelled


def test_with_nothing_recorded_no_text_is_invented(tmp_path):
    from molechestra.methods import Data, _text

    with pytest.raises(PreflightError, match="state.json"):
        _text(Data(tmp_path, {}), "en")


def test_mmgbsa_is_declared_as_what_it_is(tmp_path):
    from molechestra.methods import Data, _text

    _state(tmp_path, {"analyze": {"extra": {}}})
    an = tmp_path / "analysis"
    an.mkdir()
    (an / "summary.json").write_text(json.dumps({
        "analyses": ["mmgbsa"], "replicas": {},
        "mmgbsa": {"igb": 2, "radii": "mbondi2", "saltcon": 0.15}}))
    d = Data(tmp_path, {"stages": {"analyze": {}}})
    t = " ".join(_text(d, "en")[0])
    assert "NOT binding free energies" in t
    assert "igb=2" in t and "mbondi2" in t


def test_invalid_language_aborts(tmp_path):
    from molechestra.methods import methods_cmd

    with pytest.raises(PreflightError, match="lang"):
        methods_cmd(_ctx(tmp_path, lang="fr"))


def test_methods_writes_the_file_with_the_language_in_the_name(tmp_path):
    from molechestra.methods import methods_cmd

    _state(tmp_path, {"tleap": {"extra": {"protein_ff": "ff14SB",
                                          "buffer": 10}}})
    ctx = _ctx(tmp_path, lang="es")
    ctx.state.data.update(json.loads((tmp_path / "state.json").read_text()))
    methods_cmd(ctx)
    txt = (tmp_path / "METHODS.es.md").read_text(encoding="utf-8")
    assert txt.startswith("# Metodos")
    assert "ff14SB" in txt
    assert "## Referencias" in txt


# --------------------------------------------------------------------------- #
# E#24: Zenodo bundle                                                          #
# --------------------------------------------------------------------------- #
def _complete_system(tmp_path):
    (tmp_path / "SYS.prmtop").write_text("topologia\n")
    (tmp_path / "SYS.inpcrd").write_text("coords\n")
    (tmp_path / "complex.pdb").write_text("ATOM\n")
    (tmp_path / "md.in").write_text("&cntrl\n")
    (tmp_path / "validation.json").write_text("{}")
    (tmp_path / "rep1").mkdir()
    (tmp_path / "rep1" / "md.nc").write_text("x" * 5000)
    (tmp_path / "rep1" / "md.rst").write_text("y" * 500)
    (tmp_path / "rep1" / "md.in").write_text("&cntrl ig=1\n")
    an = tmp_path / "analysis"
    (an / "mmgbsa" / "rep1").mkdir(parents=True)
    (an / "summary.json").write_text("{}")
    (an / "rep1_strip.nc").write_text("z" * 9000)
    (an / "mmgbsa" / "rep1" / "reference.frc").write_text("q" * 9000)
    (an / "mmgbsa" / "rep1" / "FINAL_RESULTS_MMPBSA.dat").write_text("res\n")
    _state(tmp_path, {"md-inputs": {"extra": {"replicas": 3, "prod_ns": 50}}},
           {"ligand_smiles": "CCO"})


def test_bundle_leaves_out_the_trajectories(tmp_path, caplog):
    from molechestra.bundle import bundle_cmd

    _complete_system(tmp_path)
    with caplog.at_level("INFO"):
        bundle_cmd(_ctx(tmp_path, system_name="X"))
    b = tmp_path / "bundle_X"
    assert not list(b.rglob("md.nc"))
    # of the restarts only the final one of each replica goes in (the
    # Commun. Biol. 6:268 checklist asks for it), never as a trajectory
    assert [p.relative_to(b).as_posix() for p in b.rglob("*.rst")] == [
        "final_coordinates/rep1/md.rst"]
    assert any("are left out" in r.getMessage() for r in caplog.records)
    # but what is needed to repeat the run DOES go in
    assert (b / "topology" / "SYS.prmtop").exists()
    assert (b / "inputs" / "md.in").exists()
    assert (b / "inputs" / "rep1" / "md.in").exists()
    assert (b / "state.json").exists()


def test_with_the_flag_trajectories_go_in(tmp_path):
    from molechestra.bundle import bundle_cmd

    _complete_system(tmp_path)
    bundle_cmd(_ctx(tmp_path, system_name="X", include_trajectories=True))
    assert (tmp_path / "bundle_X" / "trajectories" / "rep1" / "md.nc").exists()


def test_MMPBSA_junk_does_not_go_into_the_deposit(tmp_path):
    """`reference.frc` is 152 MB of scaffolding per replica: it was 88 % of
    the bundle size."""
    from molechestra.bundle import bundle_cmd

    _complete_system(tmp_path)
    bundle_cmd(_ctx(tmp_path, system_name="X"))
    b = tmp_path / "bundle_X"
    assert not list(b.rglob("reference.frc"))
    assert not list(b.rglob("*_strip.nc"))
    # the mmgbsa RESULTS do go in
    assert (b / "analysis" / "mmgbsa" / "rep1"
            / "FINAL_RESULTS_MMPBSA.dat").exists()


def test_checksums_match_what_is_there(tmp_path):
    from molechestra.bundle import bundle_cmd

    _complete_system(tmp_path)
    bundle_cmd(_ctx(tmp_path, system_name="X"))
    b = tmp_path / "bundle_X"
    lines = (b / "CHECKSUMS.sha256").read_text(encoding="utf-8").splitlines()
    assert lines
    for ln in lines:
        h, rel = ln.split("  ", 1)
        f = b / rel
        assert f.exists(), rel
        assert hashlib.sha256(f.read_bytes()).hexdigest() == h, rel
    # and ALL the files are there, except the checksum file itself
    present = {str(f.relative_to(b)).replace("\\", "/")
           for f in b.rglob("*") if f.is_file()}
    assert present - {ln.split("  ", 1)[1] for ln in lines} == {
        "CHECKSUMS.sha256"}


def test_zenodo_json_leaves_the_gaps_visible(tmp_path):
    from molechestra.bundle import bundle_cmd

    _complete_system(tmp_path)
    bundle_cmd(_ctx(tmp_path, system_name="X"))
    z = json.loads((tmp_path / "bundle_X" / "zenodo.json").read_text(
        encoding="utf-8"))
    m = z["metadata"]
    assert "TO BE COMPLETED" in m["title"] and "TO BE COMPLETED" in m["license"]
    assert "TO BE COMPLETED" in m["creators"][0]["name"]
    # and what is known is there
    assert "3 replicas of 50 ns" in m["description"]
    assert "CCO" in m["description"]
    assert "molecular dynamics" in m["keywords"]


def test_does_not_overwrite_a_previous_bundle_unless_asked(tmp_path):
    from molechestra.bundle import bundle_cmd

    _complete_system(tmp_path)
    bundle_cmd(_ctx(tmp_path, system_name="X"))
    with pytest.raises(PreflightError, match="--force"):
        bundle_cmd(_ctx(tmp_path, system_name="X"))
    bundle_cmd(_ctx(tmp_path, system_name="X", force=True))   # with --force it does


def test_with_nothing_to_package_it_says_so(tmp_path):
    from molechestra.bundle import bundle_cmd

    with pytest.raises(PreflightError, match="found nothing to package"):
        bundle_cmd(_ctx(tmp_path, system_name="X"))


def test_contents_explain_how_to_verify_and_how_to_redo(tmp_path):
    """A zip with 40 unexplained files is not a reproducible deposit."""
    from molechestra.bundle import bundle_cmd

    _complete_system(tmp_path)
    bundle_cmd(_ctx(tmp_path, system_name="X"))
    txt = (tmp_path / "bundle_X" / "CONTENTS.md").read_text(encoding="utf-8")
    assert "sha256sum -c CHECKSUMS.sha256" in txt
    assert "conda env create" in txt
    assert "conda-explicit.txt" in txt
    assert "What is NOT here" in txt


def test_zip_is_built_and_opens(tmp_path):
    import zipfile

    from molechestra.bundle import bundle_cmd

    _complete_system(tmp_path)
    bundle_cmd(_ctx(tmp_path, system_name="X", zip=True))
    z = tmp_path / "bundle_X.zip"
    assert z.exists()
    with zipfile.ZipFile(z) as f:
        assert f.testzip() is None
        # everything hangs from a single folder, nothing spills out on unzip
        assert all(n.startswith("bundle_X/") for n in f.namelist())
