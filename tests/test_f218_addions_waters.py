"""F218: `addions` (the counterions of pass 1) may delete crystallographic waters,
even those of a metal's first shell, which every other stage protects.

The waters it deleted are identified by comparing the waters of
complex_tleap.pdb against those of ions_p1.pdb (saved right after addions),
named in the log, and the stage ABORTS if one of them was inside the published
first-shell M-O cutoff of a (non-alkali) metal (metalsites.CUTOFF_O_GENERIC,
Harding 2006 / MESPEUS 2024: the cutoff of F189/F190)."""
from __future__ import annotations

import logging
import math

import pytest

from molechestra import pdbio
from molechestra.errors import StageError


def _atom(serial, name, resname, chain, resseq, xyz, element, record="ATOM"):
    return pdbio.format_atom(pdbio.Atom(record, serial, name, resname, chain,
                                        resseq, *xyz, element)) + "\n"


def _complex(tmp_path, waters, ions=(), lig=((30.0, 0.0, 0.0),)):
    """complex_tleap.pdb: one protein atom, the ligand, the crystal ions and the
    crystal waters (chain W, 8001...), in the order 'assemble' writes them."""
    lines = [_atom(1, "CA", "ALA", "A", 1, (0.0, 0.0, 0.0), "C"), "TER\n"]
    s = 1
    for xyz in lig:
        s += 1
        lines.append(_atom(s, "C1", "LIG", "L", 1, xyz, "C", "HETATM"))
    lines.append("TER\n")
    for k, (resname, el, xyz) in enumerate(ions, 1):
        s += 1
        lines += [_atom(s, resname, resname, "I", 7000 + k, xyz, el,
                        "HETATM"), "TER\n"]
    for k, xyz in enumerate(waters, 1):
        s += 1
        lines += [_atom(s, "O", "WAT", "W", 8000 + k, xyz, "O"), "TER\n"]
    f = tmp_path / "complex_tleap.pdb"
    f.write_text("".join(lines) + "END\n")
    return f


def _ions_p1(tmp_path, waters, counterions=((50.0, 50.0, 50.0),)):
    """What tleap saves after addions (reorder_residues off): consecutive
    numbering, H added to the waters, counterions after the solute."""
    lines, s, r = [], 0, 0
    for xyz in waters:
        r += 1
        for name, dx in (("O", 0.0), ("H1", 0.957), ("H2", -0.24)):
            s += 1
            lines.append(_atom(s, name, "WAT", " ", r,
                               (xyz[0] + dx, xyz[1], xyz[2]), name[0]))
        lines.append("TER\n")
    for xyz in counterions:
        r += 1
        s += 1
        lines += [_atom(s, "Cl-", "Cl-", " ", r, xyz, "Cl"), "TER\n"]
    f = tmp_path / "ions_p1.pdb"
    f.write_text("".join(lines) + "END\n")
    return f


ZN = (10.0, 10.0, 10.0)
W_SHELL = (12.05, 10.0, 10.0)      # 2.05 A from the Zn: inside 2.5 (Harding)
W_FAR = (-20.0, 5.0, 3.0)
W_OTHER = (-25.0, 5.0, 3.0)


def test_f218_a_first_shell_water_deleted_by_addions_is_named_and_aborts(
        tmp_path, caplog):
    """Reserved name in ANALISIS (before the translation):
    test_f218_si_addions_borra_un_agua_de_primera_esfera_se_nombra_y_aborta."""
    from molechestra.s09_tleap import (check_deleted_waters, describe_deleted_waters,
                                  waters_deleted_by_addions)
    cpx = _complex(tmp_path, [W_FAR, W_SHELL, W_OTHER],
                   ions=[("ZN", "ZN", ZN)])
    ip1 = _ions_p1(tmp_path, [W_FAR, W_OTHER])
    deleted = waters_deleted_by_addions(cpx, ip1)
    assert [(w.chain, w.resseq) for w in deleted] == [("W", 8002)]
    report = describe_deleted_waters(deleted, cpx, {"LIG"})
    (r,) = report
    assert r["agua"] == "WAT W8002"
    assert r["primera_esfera"][0]["ion"] == "ZN I7001"
    assert r["primera_esfera"][0]["d"] == pytest.approx(2.05, abs=1e-3)
    assert r["primera_esfera"][0]["corte"] == 2.5          # Harding 2006, Zn
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        with pytest.raises(StageError, match="first shell") as e:
            check_deleted_waters(report)
    assert "WAT W8002" in str(e.value) and "ZN I7001" in str(e.value)
    assert "WAT W8002" in caplog.text


def test_f218_surface_waters_deleted_are_named_but_do_not_abort(tmp_path,
                                                                caplog):
    """The n = 3 measured case (3BOB / 1F9Z / 1HZY): surface waters, far from
    the metal. It goes on, but the log says WHICH ones, with their distance to
    the nearest crystal ion and to the ligand."""
    from molechestra.s09_tleap import (check_deleted_waters, describe_deleted_waters,
                                  waters_deleted_by_addions)
    cpx = _complex(tmp_path, [W_FAR, W_SHELL, W_OTHER],
                   ions=[("ZN", "ZN", ZN)])
    ip1 = _ions_p1(tmp_path, [W_SHELL, W_OTHER])
    deleted = waters_deleted_by_addions(cpx, ip1)
    report = describe_deleted_waters(deleted, cpx, {"LIG"})
    assert [r["agua"] for r in report] == ["WAT W8001"]
    assert report[0]["primera_esfera"] == []
    assert report[0]["ion_mas_cercano"]["ion"] == "ZN I7001"
    assert report[0]["d_ligando"] == pytest.approx(
        math.dist(W_FAR, (30.0, 0.0, 0.0)), abs=1e-3)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        check_deleted_waters(report)
    assert "WAT W8001" in caplog.text


def test_f218_an_alkali_first_shell_water_warns_but_does_not_abort(tmp_path,
                                                                   caplog):
    """Same split as F192: the first shell of a crystal Na+/K+ (Harding cutoff)
    is not a metal site. Loud warning, no abort."""
    from molechestra.s09_tleap import (check_deleted_waters, describe_deleted_waters,
                                  waters_deleted_by_addions)
    na = (0.0, 20.0, 0.0)
    w = (0.0, 22.4, 0.0)                    # 2.4 A: inside Na-O 2.8
    cpx = _complex(tmp_path, [w, W_FAR], ions=[("NA", "NA", na)])
    ip1 = _ions_p1(tmp_path, [W_FAR])
    report = describe_deleted_waters(waters_deleted_by_addions(cpx, ip1),
                                     cpx, {"LIG"})
    assert report[0]["primera_esfera"][0]["tipo"] == "alcalino"
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        check_deleted_waters(report)
    assert "alkali" in caplog.text and "WAT W8001" in caplog.text


def test_f218_a_metal_without_published_cutoff_uses_the_widest_one(tmp_path):
    """No new number: a metal with no published cutoff gets
    MAX_PUBLISHED_CUTOFF (the widest of the table), the conservative side."""
    from molechestra import metalsites
    from molechestra.s09_tleap import (check_deleted_waters, describe_deleted_waters,
                                  waters_deleted_by_addions)
    pt = (0.0, 0.0, 40.0)
    w = (0.0, 0.0, 43.0)                    # 3.0 A
    cpx = _complex(tmp_path, [w], ions=[("PT", "PT", pt)])
    ip1 = _ions_p1(tmp_path, [])
    report = describe_deleted_waters(waters_deleted_by_addions(cpx, ip1),
                                     cpx, set())
    s = report[0]["primera_esfera"][0]
    assert s["corte"] == metalsites.MAX_PUBLISHED_CUTOFF
    assert s["corte_publicado"] is False
    with pytest.raises(StageError, match="first shell"):
        check_deleted_waters(report)


def test_f218_protein_atom_named_like_a_metal_is_not_a_metal(tmp_path):
    """A protein C-alpha ('CA') without element column is not calcium."""
    from molechestra.s09_tleap import describe_deleted_waters
    from molechestra.s09_tleap import waters_deleted_by_addions
    cpx = tmp_path / "complex_tleap.pdb"
    cpx.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00\n"
        "TER\n"
        + _atom(2, "O", "WAT", "W", 8001, (2.0, 0.0, 0.0), "O") + "TER\nEND\n")
    ip1 = _ions_p1(tmp_path, [])
    report = describe_deleted_waters(waters_deleted_by_addions(cpx, ip1),
                                     cpx, set())
    assert report[0]["primera_esfera"] == []
    assert report[0]["ion_mas_cercano"] is None


def test_f218_waters_that_cannot_be_matched_abort(tmp_path):
    """If ions_p1.pdb has a water that is not in the complex (or in another
    order), the comparison is not measuring what we think: abort."""
    from molechestra.s09_tleap import waters_deleted_by_addions
    cpx = _complex(tmp_path, [W_FAR, W_OTHER])
    ip1 = _ions_p1(tmp_path, [W_OTHER, W_FAR])
    with pytest.raises(StageError, match="F218"):
        waters_deleted_by_addions(cpx, ip1)


def test_f218_the_stage_runs_the_guard_and_saves_the_names(tmp_path,
                                                          monkeypatch):
    """tleap() names the deleted waters and keeps them in
    salt_placement.json. F925: by running the stage (faked tleap), not by
    reading its source."""
    import json

    from tleap_stage_harness import run_water

    run = run_water(tmp_path, monkeypatch, crystal_waters=3, after_addions=2)
    salt = json.loads(run.salt_json.read_text(encoding="utf-8"))
    assert [w["agua"] for w in salt["aguas_borradas_addions"]] == ["WAT 4"]
    assert salt["contraiones_junto_a_metal"] == []


def test_f218_the_guard_runs_after_the_json_and_before_pass_2(tmp_path,
                                                             monkeypatch):
    """The guard goes after the json is written (it is the evidence) and
    before pass 2, with what the json records."""
    import json

    from tleap_stage_harness import run_water

    from molechestra import s09_tleap

    class _Guard(Exception):
        pass

    seen = {}

    def guard(report, near):
        seen["json"] = json.loads((tmp_path / "salt_placement.json")
                                  .read_text(encoding="utf-8"))
        seen["args"] = (report, near)
        raise _Guard

    monkeypatch.setattr(s09_tleap, "check_deleted_waters", guard)
    sink: dict = {}
    with pytest.raises(_Guard):
        run_water(tmp_path, monkeypatch, crystal_waters=3, after_addions=2,
                  sink=sink)
    assert seen["args"] == (seen["json"]["aguas_borradas_addions"],
                            seen["json"]["contraiones_junto_a_metal"])
    assert [c for c in sink["calls"] if c[0] == "run_script"] == [
        ("run_script", "tleap_pass1")]


def test_f218_names_that_do_not_add_up_to_the_offset_abort(tmp_path,
                                                          monkeypatch):
    """The names have to add up to the offset that leap.log and the water
    count gave (F206/F218)."""
    from tleap_stage_harness import run_water

    from molechestra import s09_tleap
    monkeypatch.setattr(s09_tleap, "waters_deleted_by_addions",
                        lambda cpx, ip1: [])
    sink: dict = {}
    with pytest.raises(StageError, match="F206/F218"):
        run_water(tmp_path, monkeypatch, crystal_waters=3, after_addions=2,
                  sink=sink)
    assert len(sink["scripts"]) == 1                    # no pass 2


def test_f218_a_counterion_inside_the_metal_cutoff_aborts_without_deleting(
        tmp_path):
    """Scientific review: addions places the counterions almost by the solute
    alone, so with --keep-waters none it can put one next to the metal with no
    water to delete. That is measured directly in ions_p1.pdb. A crystal ion
    (same coordinates as in the complex) is not a counterion."""
    from molechestra.s09_tleap import check_deleted_waters, counterions_near_metals
    cpx = _complex(tmp_path, [], ions=[("ZN", "ZN", ZN),
                                       ("NA", "NA", (10.0, 12.2, 10.0))])
    ip1 = _ions_p1(tmp_path, [], counterions=[(12.3, 10.0, 10.0),
                                              (60.0, 0.0, 0.0)])
    near = counterions_near_metals(cpx, ip1, ("Na+", "Cl-"))
    assert [(c["ion"], c["d"]) for c in near] == [("ZN I7001", 2.3)]
    with pytest.raises(StageError, match="NOT a fix"):
        check_deleted_waters([], near)
    # far counterions: nothing to say
    ip1 = _ions_p1(tmp_path, [], counterions=[(60.0, 0.0, 0.0)])
    assert counterions_near_metals(cpx, ip1, ("Na+", "Cl-")) == []
    check_deleted_waters([], [])
