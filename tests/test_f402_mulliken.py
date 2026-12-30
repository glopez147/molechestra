"""F402: the ESP step did not record the Mulliken population analysis.

Henriques et al. 2013 (doi 10.1021/jp3082134) impose Mulliken charges inside the
RESP fit because the ESP determines buried atoms poorly; F400 measured it on our
haem c (moving the Fe by 1.14 e changes the fit by 1 %). To be able to follow
that protocol the Mulliken of OUR OWN calculation is needed, and it was not left
on disk.

It is free: the wavefunction is already converged in memory when the GRID_ESP is
asked for, so it is one more property in the same `oeprop`.
"""
from __future__ import annotations

import json

import pytest


def test_f402_the_esp_step_asks_psi4_for_mulliken(tmp_path, monkeypatch):
    """It is asked for in the SAME oeprop as the GRID_ESP (it costs no new
    SCF) and comes back in the worker's result. F925: on a faked Psi4 (the
    one of test_f297), not by reading the source of task_esp."""
    import sys

    pytest.importorskip("numpy")
    from test_f295_stability_davidson import _psi4_with_stability
    from test_mcpb import _REF_FE3

    from molechestra import mcpb_worker

    _psi4_with_stability(tmp_path, monkeypatch, done=True)
    psi4 = sys.modules["psi4"]
    asked: list = []

    def oeprop(wfn, *what):
        asked.append(what)
        (tmp_path / "grid_esp.dat").write_text(
            "\n".join("0.1" for _ in (tmp_path / "grid.dat").read_text()
                      .splitlines()) + "\n")

    energy = psi4.energy

    def energy_with_variables(method, molecule, return_wfn):
        e, wfn = energy(method, molecule, return_wfn)
        scf_variable = wfn.variable

        def variable(key):
            # like Psi4: MULLIKEN_CHARGES exists only once an oeprop asked
            # for it
            if key == "MULLIKEN_CHARGES":
                if any(key in w for w in asked):
                    return [[1.05]]
                raise KeyError(key)
            return scf_variable(key)

        wfn.variable = variable
        return e, wfn

    monkeypatch.setattr(psi4, "oeprop", oeprop, raising=False)
    monkeypatch.setattr(psi4, "energy", energy_with_variables)
    r = mcpb_worker.task_esp(dict(_REF_FE3, radios={}, puntos=[[3, 0, 0]]),
                             tmp_path)
    # one property call, with both: no second pass over the wavefunction
    assert asked == [("GRID_ESP", "MULLIKEN_CHARGES")]
    assert r["mulliken"] == [1.05]
    assert r["esp"] == [0.1]


def _qm_with_large_esp(tmp_path, monkeypatch, esp_result):
    """`mcpb.qm` with the small model skipped (the F87 route of
    test_mcpb.test_empirical_with_gaff2_skips_the_small_model_qm) and
    `large_esp` returning `esp_result`."""
    from types import SimpleNamespace

    from molechestra import mcpb

    tmp_path.mkdir()
    (tmp_path / "SITE_small_opt.com").write_text("x")
    (tmp_path / "SITE_large_mk.com").write_text("x")
    input_file = tmp_path / "SITE.in"
    input_file.write_text("group_name SITE\nion_ids 1\ncut_off 2.8\n")
    model = {"simbolos": ["FE", "S", "C"], "xyz": [[0, 0, 0]] * 3,
             "opt": False, "metodo": "B3LYP", "base": "6-31G*"}
    monkeypatch.setattr("molechestra.resp.interpreter", lambda a: "py")
    monkeypatch.setattr("molechestra.resp.available", lambda a: (True, ""))
    monkeypatch.setattr(mcpb, "read_com", lambda p: dict(model))
    monkeypatch.setattr(mcpb, "check_columns", lambda x: None)
    monkeypatch.setattr(mcpb, "large_esp", lambda *a, **k: dict(esp_result))
    monkeypatch.setattr(mcpb, "write_esp_log", lambda *a, **k: None)
    args = SimpleNamespace(mcpb_fc="empirical", mcpb_water_angle="gaff2",
                           resp_cores=4)
    return mcpb.qm(tmp_path, input_file, args=args, opt=False,
                   small_model=False)


def test_f402_the_summary_keeps_the_metal_mulliken(tmp_path, monkeypatch):
    """mcpb.large_esp -> the state/methods summary keeps the Mulliken of the
    metals, which is the value that could be imposed with a source. F925: on
    the summary `mcpb.qm` returns, not on the text of the module."""
    r = _qm_with_large_esp(tmp_path / "a", monkeypatch, {
        "puntos": [1], "esp": [0.0], "mulliken": [1.05, -0.4, 0.1]})
    assert r["mulliken_metales"] == {"FE": [1.05]}
    # an ESP without Mulliken (an older worker): no key, not an empty one
    r = _qm_with_large_esp(tmp_path / "b", monkeypatch,
                           {"puntos": [1], "esp": [0.0]})
    assert "mulliken_metales" not in r


def test_f402_mulliken_of_the_metals_is_extracted():
    """The helper that picks, out of the Mulliken vector, the atoms that are
    metals: it is the only thing needed to impose the charge."""
    from molechestra.mcpb import metal_mulliken

    symbols = ["C", "H", "FE", "N", "ZN"]
    charges = [-0.12, 0.08, 1.05, -0.40, 0.72]
    got = metal_mulliken(symbols, charges)
    assert got == {"FE": [1.05], "ZN": [0.72]}

    # with no metals, an empty dict (not None, so the json stays stable)
    assert metal_mulliken(["C", "H"], [-0.1, 0.1]) == {}
    # several of the same element, in the order of the model
    assert metal_mulliken(["FE", "S", "FE"], [0.8, -0.5, 0.6]) == \
        {"FE": [0.8, 0.6]}


def test_f402_a_mismatch_in_length_aborts():
    """If Psi4 returned fewer charges than atoms, keeping quiet would be
    worse than failing: the value is used to impose a charge."""
    import pytest

    from molechestra.errors import StageError
    from molechestra.mcpb import metal_mulliken

    with pytest.raises((StageError, ValueError, AssertionError)):
        metal_mulliken(["FE", "S"], [0.8])


def test_f402_the_state_of_a_run_without_mulliken_still_reads(tmp_path):
    """An old run does not have the key: it cannot break anything."""
    from molechestra.methods import Data, _text

    state = {"version": 1, "stages": {"tleap": {"status": "done", "args": {},
             "extra": {"n_waters": 10, "water": "tip3p",
                       "protein_ff": "ff14SB", "box_shape": "oct",
                       "buffer": 10.0}}}}
    assert _text(Data(tmp_path, state, "en"), "en")[0]
    json.dumps(state)
