"""F295 / F296: the Davidson of the Psi4 stability analysis (1HRC with the
thioether Cys in the QM, the GPU station, RTX 5080, 2026-11-23).

The UKS SCF of the reference converged (72 iterations, 1 h 24 min) and the
Davidson of `stability_analysis check` stopped at the 60 iterations that Psi4
1.11 fixes (`davidson_solver(maxiter=60)`: `_UHF_stability_analysis` does not
pass SOLVER_MAXITER). Psi4 then crashed building its own exception
(`TypeError: SCFConvergenceError.__init__() missing ... 'd_conv'`), so the
worker neither saved the converged orbitals nor said what had happened, and
resuming repeated the 3 h.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from test_mcpb import _PSI4_SCF_DEFAULTS, _REF_FE3, _fake_psi4_grads

from molechestra import mcpb

#: what Psi4 1.11 raises when the Davidson does not converge (measured,
#: ~/scratch_hemoc/pipe/w_1HRC_s/mcpb/psi4/ref/ref.stdout)
PSI4_TYPEERROR = ("SCFConvergenceError.__init__() missing 1 required "
                  "positional argument: 'd_conv'")


def _psi4_with_stability(tmp_path, monkeypatch, *, done, eigenvalues=(0.1,),
                         solver_maxiter=100, with_solvers=True):
    """The fake psi4 of test_mcpb plus what F295/F296 touch: core.UHF with a
    stability_analysis that calls solvers.davidson_solver and, if it did not
    converge, fails like Psi4 1.11 (TypeError), and an energy() that runs
    that analysis on its converged wavefunction."""
    seen, dest = _fake_psi4_grads(tmp_path, monkeypatch,
                                  eigenvalues=list(eigenvalues))
    psi4 = sys.modules["psi4"]
    seen["davidson"] = []

    def davidson_solver(engine=None, guess=None, *, nroot, r_convergence=1e-4,
                        max_ss_size=100, maxiter=60, verbose=1):
        seen["davidson"].append({"maxiter": maxiter, "verbose": verbose})
        stats = {"count": maxiter, "done": done, "res_norm": [3.2e-5],
                 "val": [0.0049], "nvec": maxiter + 3}
        return {"eigvals": [0.0049], "eigvecs": [], "stats": [stats]}

    solvers = types.ModuleType("psi4.driver.p4util.solvers")
    solvers.davidson_solver = davidson_solver
    if with_solvers:
        monkeypatch.setitem(sys.modules, "psi4.driver.p4util.solvers",
                            solvers)

    def stability_analysis(self):
        # what subclass_methods.py does: look the solver up in its module
        ret = solvers.davidson_solver(None, [], nroot=1, r_convergence=1e-6,
                                      max_ss_size=300, verbose=0)
        if not ret["stats"][-1]["done"]:
            raise TypeError(PSI4_TYPEERROR)
        return False

    uhf = types.SimpleNamespace(stability_analysis=stability_analysis)
    psi4.core.UHF = uhf
    psi4.core.get_option = lambda module, key: {
        **{("SCF", k): v for k, v in _PSI4_SCF_DEFAULTS.items()},
        ("SCF", "SOLVER_MAXITER"): solver_maxiter}[(module, key)]
    psi4.SCFConvergenceError = type("SCFConvergenceError", (Exception,), {})
    energy_fake = psi4.energy

    def energy(method, molecule, return_wfn):
        e, wfn = energy_fake(method, molecule, return_wfn)
        # the SCF converged: Psi4 calls the analysis on the wavefunction
        psi4.core.UHF.stability_analysis(wfn)
        return e, wfn
    monkeypatch.setattr(psi4, "energy", energy)
    return seen, dest


def test_f295_davidson_failure_saves_the_converged_orbitals(tmp_path,
                                                             monkeypatch):
    """F295: with the Psi4 1.11 TypeError the converged orbitals were lost
    (only an SCFConvergenceError was caught) and the message did not say what
    failed. Now they are saved BEFORE the Davidson and the error says the
    analysis did not converge, after how many iterations and with which
    residual."""
    from molechestra import mcpb_worker
    _psi4_with_stability(tmp_path, monkeypatch, done=False)
    orb = tmp_path / "ref_orbitales.npy"
    with pytest.raises(SystemExit) as e:
        mcpb_worker.task_ref(dict(_REF_FE3, orbitales=str(orb)), tmp_path)
    aside = tmp_path / "ref_orbitales_sin_estabilidad.npy"
    assert aside.read_bytes() == b"orbitales-ref"
    assert not orb.exists()
    msg = str(e.value)
    assert "stability analysis" in msg and "did not converge" in msg
    assert str(aside) in msg and "--from param" in msg
    assert "100 iterations" in msg and "3.2e-05" in msg
    assert "F295" in msg
    # F295 (review): what failed is recorded next to the orbitals
    meta = json.loads((tmp_path / "ref_orbitales_sin_estabilidad.json")
                      .read_text())
    assert meta == {"energia": -1.0, "maxiter": 100, "residuo": [3.2e-05]}


def test_f295_the_psi4_typeerror_is_reported_even_without_the_wrapper(
        tmp_path, monkeypatch):
    """F295: if the Davidson cannot be wrapped (another Psi4 layout), the
    Psi4 1.11 TypeError is still read as a failure of the analysis and the
    orbitals saved before it are kept."""
    from molechestra import mcpb_worker
    _psi4_with_stability(tmp_path, monkeypatch, done=False,
                         with_solvers=False)
    orb = tmp_path / "ref_orbitales.npy"
    with pytest.raises(SystemExit) as e:
        mcpb_worker.task_ref(dict(_REF_FE3, orbitales=str(orb)), tmp_path)
    aside = tmp_path / "ref_orbitales_sin_estabilidad.npy"
    assert aside.exists()
    assert "stability analysis" in str(e.value)
    assert "d_conv" in str(e.value)


def test_f295_a_finished_analysis_leaves_no_orbitals_aside(tmp_path,
                                                           monkeypatch):
    """F295: the copy saved before the Davidson is only for an analysis that
    did not finish. A stable reference goes to `orbitales`; an UNSTABLE one
    must not be resumed from (F132: it is redone from SAD)."""
    from molechestra import mcpb_worker
    orb = tmp_path / "ref_orbitales.npy"
    aside = tmp_path / "ref_orbitales_sin_estabilidad.npy"
    _psi4_with_stability(tmp_path, monkeypatch, done=True)
    mcpb_worker.task_ref(dict(_REF_FE3, orbitales=str(orb)), tmp_path)
    assert orb.exists() and not aside.exists()


def test_f295_an_unstable_reference_leaves_no_orbitals_aside(tmp_path,
                                                             monkeypatch):
    from molechestra import mcpb_worker
    orb = tmp_path / "ref_orbitales.npy"
    aside = tmp_path / "ref_orbitales_sin_estabilidad.npy"
    _psi4_with_stability(tmp_path, monkeypatch, done=True,
                         eigenvalues=(-0.01,))
    with pytest.raises(SystemExit, match="UNSTABLE"):
        mcpb_worker.task_ref(dict(_REF_FE3, orbitales=str(orb)), tmp_path)
    assert not orb.exists() and not aside.exists()


def _ref_folder(tmp_path, mod):
    d = tmp_path / "ref"
    d.mkdir()
    (d / "ref.json").write_text(json.dumps(
        {"tarea": "ref", **mod, "orbitales": str(d / "ref_orbitales.npy")}))
    (d / "ref_orbitales_sin_estabilidad.npy").write_bytes(b"convergido")
    return d


def _launch_recorder(monkeypatch):
    launched = []

    def fake_launch(py, job, folder, name):
        launched.append(job)
        res = {"energia": -5.0, "iteraciones": 3, "estabilidad": [0.1]}
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / f"{name}_res.json").write_text(json.dumps(res))
        # what the worker leaves behind for a stable reference
        (Path(folder) / f"{name}.json").write_text(json.dumps(job))
        Path(job["orbitales"]).write_bytes(b"o")
        return res, None
    monkeypatch.setattr(mcpb, "_launch", fake_launch)
    monkeypatch.setattr(mcpb, "_wait", lambda procs: [r for r, _ in procs])
    return launched


def test_f295_resume_starts_the_reference_from_the_saved_orbitals(
        monkeypatch, tmp_path):
    """F295: on resuming, a reference whose analysis did not finish starts
    from its converged orbitals (a few iterations) instead of SAD (1 h 24 min
    in 1HRC), and the analysis is done again on it."""
    launched = _launch_recorder(monkeypatch)
    d = _ref_folder(tmp_path, _REF_FE3)
    r = mcpb.scf_reference(Path("py"), _REF_FE3, tmp_path, cores=4,
                           memory="1 GB")
    assert len(launched) == 1
    assert launched[0]["guess"] == str(d / "ref_guess.npy")
    assert (d / "ref_guess.npy").read_bytes() == b"convergido"
    assert r["estabilidad"] == [0.1]


def test_f295_orbitals_of_another_model_are_not_resumed_from(monkeypatch,
                                                             tmp_path):
    launched = _launch_recorder(monkeypatch)
    _ref_folder(tmp_path, dict(_REF_FE3, xyz=[[0.1, 0, 0]]))
    mcpb.scf_reference(Path("py"), _REF_FE3, tmp_path, cores=4,
                       memory="1 GB")
    assert len(launched) == 1 and "guess" not in launched[0]


def test_f295_wait_recognises_the_psi4_typeerror(tmp_path):
    """F295: the log of the run said "missing 1 required positional argument:
    'd_conv'" and nothing else useful; molechestra says it was the analysis, that
    SOLVER_MAXITER does not reach the Psi4 1.11 Davidson unless molechestra passes
    it, and that resuming starts from the saved orbitals."""
    from molechestra.errors import StageError
    job_file = tmp_path / "ref.json"
    job_file.write_text("{}")
    (tmp_path / "ref.stdout").write_text(
        "Traceback...\n    raise SCFConvergenceError(core.get_option(\"SCF\", "
        "\"SOLVER_MAXITER\"), self, f\"hessian eigenvectors in irrep {h}\", "
        "ret[\"stats\"][-1])\nTypeError: " + PSI4_TYPEERROR + "\n")
    proc = types.SimpleNamespace(poll=lambda: 1)  # F360: _wait polls
    with pytest.raises(StageError) as e:
        mcpb._wait([(proc, job_file)])
    msg = str(e.value)
    assert "stability analysis" in msg and "--mcpb-stability-maxiter" in msg
    assert "F295" in msg
    assert "It was the SCF, which did not converge" not in msg


# --------------------------------------------------------------------------- #
# F296: SOLVER_MAXITER does not reach the Davidson in Psi4 1.11                #
# --------------------------------------------------------------------------- #
def test_f296_the_davidson_gets_solver_maxiter(tmp_path, monkeypatch):
    """F296: `_UHF_stability_analysis` calls davidson_solver without maxiter
    (fixed 60) although Psi4 reports SOLVER_MAXITER as the limit. The worker
    passes SOLVER_MAXITER (its Psi4 default, 100, if the user gave none) and
    asks for the iteration table in the .out."""
    from molechestra import mcpb_worker
    seen, _ = _psi4_with_stability(tmp_path, monkeypatch, done=True)
    mcpb_worker.task_ref(dict(_REF_FE3, orbitales=str(tmp_path / "o.npy")),
                         tmp_path)
    assert seen["davidson"] == [{"maxiter": 100, "verbose": 2}]


def test_f296_the_user_limit_reaches_the_davidson(tmp_path, monkeypatch):
    from molechestra import mcpb_worker
    seen, _ = _psi4_with_stability(tmp_path, monkeypatch, done=True)
    mcpb_worker.task_ref(dict(_REF_FE3, orbitales=str(tmp_path / "o.npy"),
                              estabilidad_maxiter=250), tmp_path)
    assert seen["davidson"][0]["maxiter"] == 250


def test_f296_the_davidson_is_restored_afterwards(tmp_path, monkeypatch):
    from molechestra import mcpb_worker
    _psi4_with_stability(tmp_path, monkeypatch, done=True)
    solvers = sys.modules["psi4.driver.p4util.solvers"]
    original = solvers.davidson_solver
    mcpb_worker.task_ref(dict(_REF_FE3, orbitales=str(tmp_path / "o.npy")),
                         tmp_path)
    assert solvers.davidson_solver is original


def test_f296_unconverged_large_model_esp_says_so(tmp_path, monkeypatch):
    """F296: the ESP of the large model has the same analysis; its failure
    is reported as such (it has no orbitals to resume from)."""
    pytest.importorskip("numpy")
    from molechestra import mcpb_worker
    _psi4_with_stability(tmp_path, monkeypatch, done=False)
    with pytest.raises(SystemExit) as e:
        mcpb_worker.task_esp(dict(_REF_FE3, radios={}), tmp_path)
    assert "ESP" in str(e.value) and "did not converge" in str(e.value)
    assert not (tmp_path / "grid.dat").exists()


def test_f296_the_flag_reaches_the_reference_and_esp_jobs(monkeypatch,
                                                          tmp_path):
    from molechestra.cli import build_parser
    for stage_name in ("all", "param", "mcpb"):
        a = build_parser().parse_args(
            [stage_name, "-o", "x", "--mcpb-stability-maxiter", "250"])
        assert a.mcpb_stability_maxiter == 250
    with pytest.raises(SystemExit):
        build_parser().parse_args(["all", "-o", "x",
                                   "--mcpb-stability-maxiter", "0"])
    launched = _launch_recorder(monkeypatch)
    mcpb.scf_reference(Path("py"), _REF_FE3, tmp_path, cores=4,
                       memory="1 GB", stability_maxiter=250)
    assert launched[-1]["estabilidad_maxiter"] == 250
    # changing it does not invalidate a converged reference
    launched.clear()
    mcpb.scf_reference(Path("py"), _REF_FE3, tmp_path, cores=4,
                       memory="1 GB", stability_maxiter=400)
    assert launched == []


def test_f295_resume_with_the_same_limit_is_refused(monkeypatch, tmp_path):
    """F295 (review): the Davidson guess is deterministic, so resuming from
    the saved orbitals with the limit that already failed repeats ~3 h for
    nothing: it stops and asks for a larger --mcpb-stability-maxiter."""
    from molechestra.errors import StageError
    launched = _launch_recorder(monkeypatch)
    d = _ref_folder(tmp_path, _REF_FE3)
    (d / "ref_orbitales_sin_estabilidad.json").write_text(json.dumps(
        {"energia": -5.0, "maxiter": 100, "residuo": [3e-5]}))
    for limit in (None, 100):
        with pytest.raises(StageError, match="larger than 100"):
            mcpb.scf_reference(Path("py"), _REF_FE3, tmp_path, cores=4,
                               memory="1 GB", stability_maxiter=limit)
    assert launched == []
    mcpb.scf_reference(Path("py"), _REF_FE3, tmp_path, cores=4,
                       memory="1 GB", stability_maxiter=200)
    assert launched[0]["guess"] == str(d / "ref_guess.npy")
    assert launched[0]["estabilidad_maxiter"] == 200
