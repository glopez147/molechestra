"""F388: three `except Exception: pass` swallowed the failure without a word,
against the invariant 'nothing silent' (PROJECT.md 2). None of them should
change the control flow: what is missing is saying why."""
from __future__ import annotations

import logging

import pytest


def test_f388_prmtop_info_says_why_it_could_not_read_natom(tmp_path, caplog,
                                                          monkeypatch):
    from molechestra import assembly
    from molechestra import prmtop as pt
    from molechestra.errors import StageError

    p = tmp_path / "SYS.prmtop"
    p.write_text("%FLAG POINTERS\n", encoding="utf-8")

    def boom(_):
        raise StageError("no %FLAG POINTERS")

    monkeypatch.setattr(pt, "natom", boom)
    monkeypatch.setattr(pt, "field", lambda *a, **k: [])
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        out = assembly._prmtop_info(p)
    assert "natom" not in out                      # control flow unchanged
    assert any("natom" in r.message and "SYS.prmtop" in r.message
               for r in caplog.records), caplog.text


def test_f388_doctor_says_the_library_could_not_be_read(capsys, monkeypatch,
                                                        tmp_path):
    from molechestra import install, paramcache

    def boom(*a, **k):
        raise OSError("broken index.json")

    monkeypatch.setattr(paramcache, "ParamLibrary", boom)
    install._library_counts(tmp_path)
    out = capsys.readouterr().out
    assert "could not" in out.lower() or "no se pudo" in out.lower()
    assert "broken index.json" in out


def test_f388_the_docking_template_says_the_sanitisation_failed(caplog,
                                                               monkeypatch):
    """s07_placepose builds a 'flat' molecule to match atoms by graph; if
    RDKit cannot sanitise it, the match runs on an unsanitised molecule and
    nobody knew."""
    Chem = pytest.importorskip("rdkit.Chem")
    from molechestra import s07_placepose as pp

    mol = Chem.MolFromSmiles("CCO")
    calls = {"n": 0}

    def boom(*a, **k):
        calls["n"] += 1
        raise Chem.rdchem.MolSanitizeException("cannot kekulize")

    monkeypatch.setattr(Chem, "SanitizeMol", boom)
    with caplog.at_level(logging.DEBUG, logger="molechestra"):
        out = pp._flatten(mol)
    assert calls["n"] == 1 and out is not None     # control flow unchanged
    assert any("saniti" in r.message.lower() for r in caplog.records), \
        caplog.text


def test_f389_each_mode_option_still_names_its_own_flag():
    """F389: _dock_waters_mode and _metal_water_mode had the same body with
    another flag, another default and another set of options. Unified: what
    must NOT be lost is that the error names the flag the user typed."""
    from types import SimpleNamespace

    from molechestra import s04_recprep as rp
    from molechestra.errors import PreflightError

    assert rp._dock_waters_mode(SimpleNamespace(dock_waters=None)) == "none"
    assert rp._metal_water_mode(SimpleNamespace(metal_water=None)) == "auto"
    assert rp._dock_waters_mode(SimpleNamespace(dock_waters="ALL")) == "all"

    with pytest.raises(PreflightError, match="--dock-waters"):
        rp._dock_waters_mode(SimpleNamespace(dock_waters="algunas"))
    with pytest.raises(PreflightError, match="--metal-water"):
        rp._metal_water_mode(SimpleNamespace(metal_water="algunas"))


def test_f389_published_and_retired_read_their_own_key(tmp_path, monkeypatch):
    """F389: published() and retired() had the same body with another key of
    index.json ('residues' / 'superseded')."""
    import json

    from molechestra import modres_param as mp

    (tmp_path / "index.json").write_text(json.dumps(
        {"residues": [{"code": "SEP"}], "superseded": [{"code": "TPO"}]}),
        encoding="utf-8")
    monkeypatch.setattr(mp, "published_dir", lambda: tmp_path)
    assert [r["code"] for r in mp.published()] == ["SEP"]
    assert [r["code"] for r in mp.retired()] == ["TPO"]

    # a broken or missing index.json gives an empty list, it does not explode
    (tmp_path / "index.json").write_text("{not json", encoding="utf-8")
    assert mp.published() == [] and mp.retired() == []
    (tmp_path / "index.json").unlink()
    assert mp.published() == [] and mp.retired() == []
