"""F297: the net of F295/F296 also for the ESP of the large model and for the
broken-symmetry SCF of F260.

F295 kept the converged orbitals of the REFERENCE when the Davidson of its
stability analysis did not converge, and resumed from them. The ESP of the
large model (larger than the reference: in 1HRC_s it is the next likely point
of failure) did not: it repeated its whole SCF. Its orbitals cannot come from
the reference (other atoms, another basis, F132), but they can come from its
OWN converged SCF. And `_bs_guess` ran its analysis with the Davidson of Psi4
untouched (fixed 60 iterations, and the TypeError of Psi4 1.11).
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from test_f295_stability_davidson import _psi4_with_stability
from test_mcpb import _REF_FE3

from molechestra import mcpb


def _with_oeprop(tmp_path):
    psi4 = sys.modules["psi4"]
    psi4.oeprop = lambda wfn, *what: (tmp_path / "grid_esp.dat").write_text(
        "\n".join("0.1" for _ in (tmp_path / "grid.dat").read_text()
                  .splitlines()) + "\n")


def test_f297_esp_davidson_failure_saves_the_converged_orbitals(tmp_path,
                                                                monkeypatch):
    """F297: the SCF of the ESP converged and its Davidson did not: its
    orbitals are kept (with the limit that failed) and the message says how
    to resume from them."""
    pytest.importorskip("numpy")
    from molechestra import mcpb_worker
    _psi4_with_stability(tmp_path, monkeypatch, done=False)
    with pytest.raises(SystemExit) as e:
        mcpb_worker.task_esp(dict(_REF_FE3, radios={}), tmp_path)
    aside = tmp_path / "esp_orbitales_sin_estabilidad.npy"
    assert aside.read_bytes() == b"orbitales-ref"
    meta = json.loads((tmp_path / "esp_orbitales_sin_estabilidad.json")
                      .read_text())
    assert meta == {"energia": -1.0, "maxiter": 100, "residuo": [3.2e-05]}
    msg = str(e.value)
    assert "ESP" in msg and "did not converge" in msg
    assert str(aside) in msg and "--from param" in msg
    assert "F297" in msg
    assert not (tmp_path / "grid.dat").exists()


def test_f297_esp_a_finished_analysis_leaves_no_orbitals_aside(tmp_path,
                                                               monkeypatch):
    pytest.importorskip("numpy")
    from molechestra import mcpb_worker
    _psi4_with_stability(tmp_path, monkeypatch, done=True)
    _with_oeprop(tmp_path)
    r = mcpb_worker.task_esp(dict(_REF_FE3, radios={}, puntos=[[3, 0, 0]]),
                             tmp_path)
    assert r["estabilidad"] == [0.1]
    assert not (tmp_path / "esp_orbitales_sin_estabilidad.npy").exists()
    assert not (tmp_path / "esp_orbitales_sin_estabilidad.json").exists()


def test_f297_esp_starts_from_the_given_orbitals(tmp_path, monkeypatch):
    """F297: with `guess` (its own orbitals left aside) the ESP reads them
    and does not rebuild the broken-symmetry guess."""
    pytest.importorskip("numpy")
    from molechestra import mcpb_worker
    seen, _ = _psi4_with_stability(tmp_path, monkeypatch, done=True)
    _with_oeprop(tmp_path)

    def no_bs(*a, **k):
        raise AssertionError("_bs_guess must not run with a guess")
    monkeypatch.setattr(mcpb_worker, "_bs_guess", no_bs)
    # the fake wavefunction has no basis for the Fe spin check of F260:
    # record that it still runs on the resumed SCF (revisor, F297)
    checked = []
    monkeypatch.setattr(mcpb_worker, "_bs_check",
                        lambda *a, **k: checked.append(a))
    guess = tmp_path / "esp_guess.npy"
    guess.write_bytes(b"convergido")
    mcpb_worker.task_esp(dict(_REF_FE3, radios={}, puntos=[[3, 0, 0]],
                              bs={"hs_mult": 11, "flip": [2]},
                              guess=str(guess)), tmp_path)
    assert seen["opciones"].get("guess") == "read"
    assert seen["energias"] == [b"convergido"]
    assert len(checked) == 1, "the Fe spin check must run on a resumed ESP"


def _esp_folder(tmp_path, mod):
    d = tmp_path / "esp"
    d.mkdir()
    (d / "esp.json").write_text(json.dumps({"tarea": "esp", **mod}))
    (d / "esp_orbitales_sin_estabilidad.npy").write_bytes(b"convergido")
    return d


def _esp_launch_recorder(monkeypatch):
    launched = []

    def fake_launch(py, job, folder, name):
        launched.append(job)
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / f"{name}.json").write_text(json.dumps(job))
        return {"puntos": [], "esp": [], "energia": -5.0,
                "segundos": {"scf": 1}, "estabilidad": [0.1]}, None
    monkeypatch.setattr(mcpb, "_launch", fake_launch)
    monkeypatch.setattr(mcpb, "_wait", lambda procs: [r for r, _ in procs])
    return launched


_ESP_MOD = dict(_REF_FE3, radios={})


def test_f297_resume_starts_the_esp_from_its_saved_orbitals(monkeypatch,
                                                            tmp_path):
    launched = _esp_launch_recorder(monkeypatch)
    d = _esp_folder(tmp_path, _ESP_MOD)
    mcpb.large_esp(Path("py"), _ESP_MOD, tmp_path, cores=1, memory="1 GB",
                   density=1.0)
    assert launched[0]["guess"] == str(d / "esp_guess.npy")
    assert (d / "esp_guess.npy").read_bytes() == b"convergido"


def test_f297_esp_orbitals_of_another_model_are_not_resumed_from(monkeypatch,
                                                                 tmp_path):
    launched = _esp_launch_recorder(monkeypatch)
    d = _esp_folder(tmp_path, dict(_ESP_MOD, xyz=[[0.1, 0, 0]]))
    mcpb.large_esp(Path("py"), _ESP_MOD, tmp_path, cores=1, memory="1 GB",
                   density=1.0)
    assert "guess" not in launched[0]
    assert not (d / "esp_orbitales_sin_estabilidad.npy").exists()


def test_f297_esp_resume_with_the_same_limit_is_refused(monkeypatch,
                                                        tmp_path):
    from molechestra.errors import StageError
    launched = _esp_launch_recorder(monkeypatch)
    d = _esp_folder(tmp_path, _ESP_MOD)
    (d / "esp_orbitales_sin_estabilidad.json").write_text(json.dumps(
        {"energia": -5.0, "maxiter": 100, "residuo": [3e-5]}))
    for limit in (None, 100):
        with pytest.raises(StageError, match="larger than 100"):
            mcpb.large_esp(Path("py"), _ESP_MOD, tmp_path, cores=1,
                           memory="1 GB", density=1.0,
                           stability_maxiter=limit)
    assert launched == []
    mcpb.large_esp(Path("py"), _ESP_MOD, tmp_path, cores=1, memory="1 GB",
                   density=1.0, stability_maxiter=200)
    assert launched[0]["guess"] == str(d / "esp_guess.npy")
    assert launched[0]["estabilidad_maxiter"] == 200


def _bs_psi4(tmp_path, monkeypatch, *, done):
    seen, _ = _psi4_with_stability(tmp_path, monkeypatch, done=done)
    psi4 = sys.modules["psi4"]
    psi4.core.set_global_option = lambda k, v: None    # _following_instability
    return seen, psi4


_BS_T = dict(_REF_FE3, simbolos=["Fe", "Fe"], xyz=[[0, 0, 0], [2.7, 0, 0]],
             mult=1, bs={"hs_mult": 11, "flip": [2]})


def test_f297_the_bs_scf_davidson_gets_the_limit(tmp_path, monkeypatch):
    """F297/F296: the analysis that the broken-symmetry SCF follows ran with
    the fixed 60 of Psi4 1.11; it gets SOLVER_MAXITER or the user limit."""
    from molechestra import mcpb_worker
    seen, psi4 = _bs_psi4(tmp_path, monkeypatch, done=True)
    mol = types.SimpleNamespace(name=lambda: "default")
    mcpb_worker._bs_scf(psi4, dict(_BS_T, estabilidad_maxiter=250), tmp_path,
                        "ref", mol, str(tmp_path / "raw.npy"))
    assert seen["davidson"] == [{"maxiter": 250, "verbose": 2}]
    solvers = sys.modules["psi4.driver.p4util.solvers"]
    assert solvers.davidson_solver.__name__ == "davidson_solver"


def test_f297_an_unconverged_bs_davidson_says_so(tmp_path, monkeypatch):
    """F297/F295: with the Psi4 TypeError (or the worker's own error) the
    broken-symmetry step says it was its stability analysis and how to raise
    the limit, instead of a bare traceback."""
    from molechestra import mcpb_worker
    _bs_psi4(tmp_path, monkeypatch, done=False)
    psi4 = sys.modules["psi4"]
    mol = types.SimpleNamespace(name=lambda: "default")
    with pytest.raises(SystemExit) as e:
        mcpb_worker._bs_scf(psi4, _BS_T, tmp_path, "ref", mol,
                            str(tmp_path / "raw.npy"))
    msg = str(e.value)
    assert "broken-symmetry" in msg and "stability analysis" in msg
    assert "--mcpb-stability-maxiter" in msg and "100 iterations" in msg
    assert "F297" in msg


def test_f297_wait_mentions_the_esp(tmp_path):
    """F297: the message of `_wait` said only the reference resumes from its
    converged orbitals."""
    from molechestra.errors import StageError
    job_file = tmp_path / "esp.json"
    job_file.write_text("{}")
    (tmp_path / "esp.stdout").write_text(
        "[mcpb] the SCF of the ESP of the large model converged but the "
        "Davidson of its stability analysis did not converge (...)\n")
    proc = types.SimpleNamespace(poll=lambda: 1)  # F360: _wait polls
    with pytest.raises(StageError) as e:
        mcpb._wait([(proc, job_file)])
    assert "ESP" in str(e.value) and "F297" in str(e.value)
