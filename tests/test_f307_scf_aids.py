"""F307 / F308: convergence aids of the Psi4 SCF of MCPB.py (project decision,
2026-11-23: "use SCF convergence aids if necessary").

Before F307 an SCF of the QM of MCPB (reference, Hessian displacement, ESP,
broken-symmetry SCF) that did not converge in MAXITER killed `param` after
hours of QM, although Psi4 has aids (SOSCF, damping, level shift) that change
the TRAJECTORY of the SCF, not its fixed point. Now the worker retries with a
ladder of aids, starting from the last orbitals, logs every step and checks
the converged state like any other SCF (stability, broken-symmetry signs, the
silent fall back to SAD). `--mcpb-no-scf-aids` turns it off and
`psi4_scf_options` of the user wins over the values of the ladder.

F308: `psi4_scf_options` was only read with `broken_symmetry`; without that key
it was ignored in silence.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from test_mcpb import _REF_FE3, _fake_psi4_grads

from molechestra import mcpb

#: defaults of Psi4 1.11 for the options the ladder touches (measured in the
#: molechestra-qm env of the GPU station with psi4.core.get_option, 2026-11-23)
PSI4_DEFAULTS = {"SOSCF": 0, "DAMPING_PERCENTAGE": 0.0,
                 "DAMPING_CONVERGENCE": 1e-18, "LEVEL_SHIFT": 0.0,
                 "LEVEL_SHIFT_CUTOFF": 0.01, "GUESS": "AUTO",
                 "STABILITY_ANALYSIS": "NONE", "D_CONVERGENCE": 1e-06,
                 "E_CONVERGENCE": 1e-06}


class SCFConvergenceError(Exception):
    """Like psi4.driver.p4util.exceptions.SCFConvergenceError: carries the
    wavefunction of the last iteration."""

    def __init__(self, wfn):
        super().__init__("Could not converge SCF iterations in 200 iterations.")
        self.wfn = wfn


class _Options:
    """The global and SCF-local options of Psi4 1.11 as the worker sees them
    (measured in molechestra-qm): get_option gives the local value if it was set,
    else the global one if it was set, else the local (default) value;
    revoke_local_option_changed only clears the mark."""

    def __init__(self):
        self.glob, self.loc = {}, dict(PSI4_DEFAULTS)
        self.glob_set, self.loc_set = set(), set()

    def get(self, key):
        if key in self.loc_set:
            return self.loc[key]
        return self.glob[key] if key in self.glob_set else self.loc[key]

    def effective(self):
        return {k: self.get(k) for k in PSI4_DEFAULTS}


def _psi4_failing(tmp_path, monkeypatch, *, fails, eigenvalues=(0.1,),
                  on_call=None, out_name="ref"):
    """The fake psi4 of test_mcpb with an energy()/gradient() that raises
    SCFConvergenceError the first `fails` times. `seen['llamadas']` records,
    per call, the options in force and the orbitals in the file 180. Like
    Psi4 1.11 (F309), a failed SCF that started with GUESS AUTO leaves a LOCAL
    GUESS SAD behind; an SCF that reads the file 180 says so in the .out."""
    seen, dest = _fake_psi4_grads(tmp_path, monkeypatch,
                                  eigenvalues=list(eigenvalues))
    psi4 = sys.modules["psi4"]
    o = _Options()
    seen["opts"] = o

    def set_options(d):
        seen["opciones"].update(d)
        for k, v in d.items():
            o.glob[k.upper()] = v
            o.glob_set.add(k.upper())

    def set_local_option(module, key, value):
        assert module == "SCF"
        o.loc[key] = value
        o.loc_set.add(key)
    psi4.set_options = set_options
    psi4.core.get_option = lambda module, key: o.get(key)
    psi4.core.get_local_option = lambda module, key: o.loc[key]
    psi4.core.set_local_option = set_local_option
    psi4.core.has_local_option_changed = lambda module, key: key in o.loc_set
    psi4.core.revoke_local_option_changed = \
        lambda module, key: o.loc_set.discard(key)
    psi4.SCFConvergenceError = SCFConvergenceError
    seen["llamadas"] = []
    wfn_class = type(psi4.energy("x", None, True)[1])
    seen["energias"].clear()

    class Unconverged(wfn_class):
        def to_file(self, f):
            Path(f).write_bytes(b"ultimos-%d" % len(seen["llamadas"]))

    def call(kind, original):
        def run(method, molecule, return_wfn):
            seen["llamadas"].append({
                "tipo": kind, "opciones": o.effective(),
                "orbitales": dest.read_bytes() if dest.exists() else None})
            guess = str(o.get("GUESS")).upper()
            if guess == "READ" and dest.exists():
                with open(tmp_path / f"{out_name}.psi4.out", "a") as f:
                    f.write(f"  Reading orbitals from file {dest}, no "
                            "projection.\n")
            if on_call:
                on_call(len(seen["llamadas"]))
            if len(seen["llamadas"]) <= fails:
                if guess == "AUTO":                      # F309
                    set_local_option("SCF", "GUESS", "SAD")
                # F309 (review, leak3.py): the convergence thresholds are
                # left as local options too (here a looser value, to see it)
                if "D_CONVERGENCE" not in o.glob_set:
                    set_local_option("SCF", "D_CONVERGENCE", 1e-4)
                raise SCFConvergenceError(Unconverged())
            return original(method, molecule, return_wfn)
        return run
    psi4.energy = call("energy", psi4.energy)
    psi4.gradient = call("gradient", psi4.gradient)
    return seen, dest


def _ref(tmp_path, **kw):
    return dict(_REF_FE3, orbitales=str(tmp_path / "o.npy"), **kw)


def test_f307_unconverged_reference_is_rescued_from_its_last_orbitals(
        tmp_path, monkeypatch):
    """F307: the reference SCF fails in MAXITER; the first step of the ladder
    (SOSCF, Psi4 defaults) restarts from the orbitals of its last iteration
    (GUESS READ, not SAD) and converges. The step is in the result and the
    options go back to what they were (the next SCF of the worker runs
    without aids)."""
    from molechestra import mcpb_worker
    seen, _ = _psi4_failing(tmp_path, monkeypatch, fails=1)
    r = mcpb_worker.task_ref(_ref(tmp_path), tmp_path)
    first, second = seen["llamadas"]
    assert first["opciones"]["SOSCF"] == 0
    assert second["opciones"]["SOSCF"] is True
    assert second["opciones"]["GUESS"] == "READ"
    assert second["orbitales"] == b"ultimos-1"
    assert [a["escalon"] for a in r["ayudas_scf"]] == ["soscf"]
    assert r["ayudas_scf"][0]["convergio"] is True
    assert sys.modules["psi4"].core.get_option("SCF", "SOSCF") == 0
    # the state of the rescued SCF is checked like any other (F132)
    assert r["estabilidad"] == [0.1]
    assert (tmp_path / "o.npy").exists()


def test_f307_the_ladder_goes_step_by_step_and_then_gives_up(tmp_path,
                                                             monkeypatch):
    """F307: every step that fails hands its last orbitals to the next one;
    level shift starts from the ORIGINAL start (it only acts while the DIIS
    error is above LEVEL_SHIFT_CUTOFF, Psi4 manual). If everything fails, the
    original SCFConvergenceError goes up (mcpb._wait turns it into the F131
    message) and every step is in the worker output."""
    from molechestra import mcpb_worker
    seen, _ = _psi4_failing(tmp_path, monkeypatch, fails=99)
    with pytest.raises(SCFConvergenceError):
        mcpb_worker.task_ref(_ref(tmp_path), tmp_path)
    steps = [s["nombre"] for s in mcpb_worker.SCF_AIDS]
    assert len(seen["llamadas"]) == 1 + len(steps)
    calls = seen["llamadas"][1:]
    by_name = dict(zip(steps, calls))
    assert by_name["soscf"]["orbitales"] == b"ultimos-1"
    assert by_name["damping"]["orbitales"] == b"ultimos-2"
    assert by_name["damping"]["opciones"]["DAMPING_PERCENTAGE"] == 20.0
    # each step carries only its own aid
    assert by_name["damping"]["opciones"]["SOSCF"] == 0
    ls = by_name["level_shift"]
    assert ls["opciones"]["LEVEL_SHIFT"] == 5.0
    assert ls["opciones"]["LEVEL_SHIFT_CUTOFF"] == 0.01
    # the reference started from SAD: so does its level-shift step
    assert ls["opciones"]["GUESS"] == "AUTO" and ls["orbitales"] is None
    assert not (tmp_path / "o.npy").exists()
    assert sys.modules["psi4"].core.get_option("SCF", "LEVEL_SHIFT") == 0.0


def test_f307_every_step_is_logged(tmp_path, monkeypatch, capsys):
    from molechestra import mcpb_worker
    _psi4_failing(tmp_path, monkeypatch, fails=2)
    mcpb_worker.task_ref(_ref(tmp_path), tmp_path)
    out = capsys.readouterr().out
    assert "did not converge" in out and "F307" in out
    assert "soscf" in out and "damping" in out
    assert "converged with" in out


def test_f307_no_scf_aids_turns_the_ladder_off(tmp_path, monkeypatch):
    from molechestra import mcpb_worker
    seen, _ = _psi4_failing(tmp_path, monkeypatch, fails=1)
    with pytest.raises(SCFConvergenceError):
        mcpb_worker.task_ref(_ref(tmp_path, ayudas_scf=False), tmp_path)
    assert len(seen["llamadas"]) == 1


def test_f307_the_user_options_win(tmp_path, monkeypatch):
    """The console always wins: a key of `psi4_scf_options` overrides the
    value of the ladder in every step."""
    from molechestra import mcpb_worker
    seen, _ = _psi4_failing(tmp_path, monkeypatch, fails=2)
    mcpb_worker.task_ref(_ref(tmp_path, scf={"damping_percentage": 50.0}),
                         tmp_path)
    assert seen["llamadas"][2]["opciones"]["DAMPING_PERCENTAGE"] == 50.0


def test_f307_a_failed_stability_davidson_is_not_an_scf_to_rescue(
        tmp_path, monkeypatch):
    """The Davidson of the stability analysis also raises SCFConvergenceError
    ("hessian eigenvectors") with the SCF already converged (F132/F295): that
    is not retried with aids."""
    from molechestra import mcpb_worker
    _psi4_failing(tmp_path, monkeypatch, fails=0)
    psi4 = sys.modules["psi4"]
    seen_msgs = []

    def davidson_fails(method, molecule, return_wfn):
        seen_msgs.append(1)
        err = SCFConvergenceError(None)
        err.args = ("Could not converge hessian eigenvectors in irrep 0",)
        raise err
    psi4.energy = davidson_fails
    with pytest.raises(SystemExit, match="Davidson"):
        mcpb_worker.task_ref(_ref(tmp_path), tmp_path)
    assert len(seen_msgs) == 1


def test_f307_a_rescued_reference_that_is_unstable_still_aborts(
        tmp_path, monkeypatch):
    """The aids change the trajectory, not the fixed point; if the rescued SCF
    is a saddle, the Psi4 criterion of F132 aborts as always."""
    from molechestra import mcpb_worker
    _psi4_failing(tmp_path, monkeypatch, fails=1, eigenvalues=(-0.02,))
    with pytest.raises(SystemExit, match="UNSTABLE"):
        mcpb_worker.task_ref(_ref(tmp_path), tmp_path)


def test_f307_a_rescue_that_silently_falls_back_to_sad_aborts(tmp_path,
                                                              monkeypatch):
    """If Psi4 does not find the last orbitals it starts from SAD with only a
    warning (F131): the rescued SCF would not have started where the log says.
    """
    from molechestra import mcpb_worker

    def sad(n):
        if n == 2:
            with open(tmp_path / "ref.psi4.out", "a") as f:
                f.write(" Unable to find file 180, defaulting to SAD guess.\n")
    _psi4_failing(tmp_path, monkeypatch, fails=1, on_call=sad)
    with pytest.raises(SystemExit, match="SAD"):
        mcpb_worker.task_ref(_ref(tmp_path), tmp_path)


_GRADS = {"simbolos": ["Fe"], "carga": 0, "mult": 6, "metodo": "b3lyp",
          "nombre": "g", "geometrias": [[[0, 0, 0]], [[0, 0, 0.01]]],
          "indices": [[0, 1], [0, -1]]}


def test_f307_a_rescued_displacement_gets_the_stability_analysis(
        tmp_path, monkeypatch):
    """A Hessian displacement starts from the reference orbitals; if its SCF
    needed aids, it is the one that could have slid to another state, so it
    gets the Psi4 stability analysis (only that one) and the result says
    which aid rescued it."""
    from molechestra import mcpb_worker
    seen, _ = _psi4_failing(tmp_path, monkeypatch, fails=1, out_name="g")
    ref = tmp_path / "ref.npy"
    ref.write_bytes(b"orbitales-ref")
    r = mcpb_worker.task_grads(dict(_GRADS, orbitales=str(ref)), tmp_path)
    calls = seen["llamadas"]
    assert [c["tipo"] for c in calls] == ["gradient"] * 3
    assert calls[1]["opciones"]["STABILITY_ANALYSIS"] == "CHECK"
    assert calls[1]["orbitales"] == b"ultimos-1"
    # the next displacement starts as before: reference orbitals, no aids,
    # no analysis
    assert calls[2]["opciones"]["STABILITY_ANALYSIS"] == "NONE"
    assert calls[2]["opciones"]["SOSCF"] == 0
    assert calls[2]["orbitales"] == b"orbitales-ref"
    assert calls[2]["opciones"]["GUESS"] == "read"
    first, second = r["resultados"]
    assert first["ayudas_scf"][0]["escalon"] == "soscf"
    assert first["estabilidad"] == [0.1]
    assert "ayudas_scf" not in second


def test_f307_an_unstable_rescued_displacement_aborts(tmp_path, monkeypatch):
    from molechestra import mcpb_worker
    _psi4_failing(tmp_path, monkeypatch, fails=1, eigenvalues=(-0.01,),
                  out_name="g")
    ref = tmp_path / "ref.npy"
    ref.write_bytes(b"orbitales-ref")
    with pytest.raises(SystemExit, match="UNSTABLE"):
        mcpb_worker.task_grads(dict(_GRADS, orbitales=str(ref)), tmp_path)


def test_f307_rescued_esp(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    from molechestra import mcpb_worker
    seen, _ = _psi4_failing(tmp_path, monkeypatch, fails=1, out_name="esp")
    psi4 = sys.modules["psi4"]
    psi4.oeprop = lambda wfn, *what: (tmp_path / "grid_esp.dat").write_text(
        "\n".join("0.1" for _ in (tmp_path / "grid.dat").read_text()
                  .splitlines()) + "\n")
    r = mcpb_worker.task_esp(dict(_REF_FE3, radios={}, puntos=[[3, 0, 0]]),
                             tmp_path)
    assert r["ayudas_scf"][0]["escalon"] == "soscf"
    assert len(seen["llamadas"]) == 2


def test_f307_the_high_spin_scf_of_the_bs_guess_goes_through_the_ladder(
        tmp_path, monkeypatch):
    """F260/F307: the SCFs of the broken-symmetry guess (high spin from SAD,
    then the BS one) are SCFs of the QM too."""
    pytest.importorskip("numpy")
    from molechestra import mcpb_worker

    def stop(n):
        if n == 2:
            raise RuntimeError("second call reached")
    seen, _ = _psi4_failing(tmp_path, monkeypatch, fails=1, on_call=stop)
    t = dict(_REF_FE3, simbolos=["Fe", "Fe"], xyz=[[0, 0, 0], [2.7, 0, 0]],
             mult=1, bs={"hs_mult": 11, "flip": [2]},
             orbitales=str(tmp_path / "o.npy"))
    with pytest.raises(RuntimeError, match="second call"):
        mcpb_worker.task_ref(t, tmp_path)
    assert seen["llamadas"][1]["opciones"]["SOSCF"] is True


# --------------------------------------------------------------------------- #
# mcpb.py: the flag and the user options reach every job                       #
# --------------------------------------------------------------------------- #
def test_f307_the_flag_reaches_every_job(monkeypatch, tmp_path):
    jobs = []

    def fake_launch(py, job, folder, name):
        jobs.append(job)
        Path(folder).mkdir(parents=True, exist_ok=True)
        if job["tarea"] == "ref":
            Path(job["orbitales"]).write_bytes(b"o")
            res = {"energia": -1.0, "estabilidad": [0.1]}
        elif job["tarea"] == "grads":
            res = {"resultados": [{"i": i, "grad": [0.0] * 3, "energia": -1.0}
                                  for i in job["indices"]]}
        elif job["tarea"] == "opt":
            res = {"xyz": job["xyz"], "energia": -1.0, "segundos": 1}
        else:
            res = {"puntos": [], "esp": [], "segundos": {"scf": 1}}
        return res, None
    monkeypatch.setattr(mcpb, "_launch", fake_launch)
    monkeypatch.setattr(mcpb, "_wait", lambda procs: [r for r, _ in procs])
    mod = dict(_REF_FE3, xyz=[[0.0, 0.0, 0.0]], ayudas_scf=False,
               scf={"soscf": True}, radios={})
    mcpb.optimise(Path("py"), mod, tmp_path / "q", cores=1, memory="1 GB")
    mcpb.partial_hessian(Path("py"), mod, [0], tmp_path / "q", processes=1,
                         cores=1, memory="1 GB")
    mcpb.large_esp(Path("py"), mod, tmp_path / "q", cores=1, memory="1 GB",
                   density=1.0)
    assert {j["tarea"] for j in jobs} == {"opt", "ref", "grads", "esp"}
    for j in jobs:
        assert j["ayudas_scf"] is False, j["tarea"]
        assert j["scf"] == {"soscf": True}, j["tarea"]


def test_f307_jobs_without_the_flag_are_unchanged(monkeypatch, tmp_path):
    """Without the flag and without psi4_scf_options the jobs carry neither
    key (ref.json of earlier runs keeps matching)."""
    assert mcpb._scf_keys(dict(_REF_FE3)) == {}


def test_f308_psi4_scf_options_without_broken_symmetry_are_read():
    """F308: `psi4_scf_options` was parsed only inside the broken_symmetry
    key; without it the options were ignored in silence."""
    from molechestra.errors import StageError
    assert mcpb.scf_user_options(
        {"psi4_scf_options": ["soscf=true", "level_shift=0.2"]}) == {
        "soscf": True, "level_shift": 0.2}
    assert mcpb.scf_user_options({}) == {}
    with pytest.raises(StageError, match="psi4_scf_options"):
        mcpb.scf_user_options({"psi4_scf_options": ["basis=sto-3g"]})


def test_f307_wait_mentions_the_aids(tmp_path):
    from molechestra.errors import StageError
    job_file = tmp_path / "ref.json"
    job_file.write_text("{}")
    (tmp_path / "ref.stdout").write_text(
        "[mcpb] F307: SCF did not converge; ladder of aids ...\n"
        "psi4.driver.p4util.exceptions.SCFConvergenceError: Could not "
        "converge SCF iterations in 200 iterations.\n")
    proc = types.SimpleNamespace(poll=lambda: 1)  # F360: _wait polls
    with pytest.raises(StageError) as e:
        mcpb._wait([(proc, job_file)])
    msg = str(e.value)
    assert "F307" in msg and "--mcpb-no-scf-aids" not in msg
    assert "convergence aids" in msg


def test_f307_the_cli_flag_exists_and_is_inherited():
    from molechestra import cli, state
    p = cli.build_parser()
    a = p.parse_args(["param", "--mcpb-no-scf-aids"])
    assert a.mcpb_no_scf_aids is True
    assert "mcpb_no_scf_aids" in state.STAGE_ARGS["param"]


def test_f307_ladder_values_and_order():
    """The values of the ladder, each with its source (ANALISIS F307):
    SOSCF with the Psi4 defaults; damping 20 % (our decision, no source);
    level shift 5.0 / 1e-2 (Psi4 manual, SCF > Level Shifting)."""
    from molechestra import mcpb_worker
    assert [(s["nombre"], s["opciones"], s["desde"])
            for s in mcpb_worker.SCF_AIDS] == [
        ("soscf", {"soscf": True}, "ultimos"),
        ("damping", {"damping_percentage": 20.0}, "ultimos"),
        ("level_shift", {"level_shift": 5.0, "level_shift_cutoff": 1e-2},
         "inicio")]
    json.dumps(mcpb_worker.SCF_AIDS)


# --------------------------------------------------------------------------- #
# F309: Psi4 1.11 leaves a LOCAL GUESS SAD behind after a failed SCF           #
# --------------------------------------------------------------------------- #
def test_f309_the_step_reads_the_orbitals_despite_the_local_sad(tmp_path,
                                                                monkeypatch):
    """F309 (measured with Psi4 1.11 on the GPU station, O2 triplet): after an SCF
    that did not converge, GUESS is SAD as a LOCAL option of the SCF module,
    so a global `guess read` was ignored: every step of the ladder started
    from SAD, without the "defaulting to SAD" warning. The steps set their
    options as SCF-local options and check that the .out says the orbitals
    were read."""
    from molechestra import mcpb_worker
    seen, _ = _psi4_failing(tmp_path, monkeypatch, fails=1)
    mcpb_worker.task_ref(_ref(tmp_path), tmp_path)
    assert seen["llamadas"][1]["opciones"]["GUESS"] == "READ"
    assert "Reading orbitals" in (tmp_path / "ref.psi4.out").read_text()


def test_f309_a_step_that_did_not_read_the_orbitals_aborts(tmp_path,
                                                           monkeypatch):
    """No "Reading orbitals" in the .out: the step did not start where the log
    says, whatever the reason (the local SAD of F309 skips both messages)."""
    from molechestra import mcpb_worker
    _psi4_failing(tmp_path, monkeypatch, fails=1, out_name="otro")
    with pytest.raises(SystemExit, match="did not read the orbitals"):
        mcpb_worker.task_ref(_ref(tmp_path), tmp_path)


def test_f309_after_the_ladder_a_global_guess_applies_again(tmp_path,
                                                            monkeypatch):
    """After the ladder the SCF-local options go back as they were (Psi4's
    OptionState.restore): the leaked local SAD does not stay, and a later
    global `guess read` of the worker (the BS SCF after the high-spin one)
    is the one in force."""
    from molechestra import mcpb_worker
    seen, _ = _psi4_failing(tmp_path, monkeypatch, fails=1)
    mcpb_worker.task_ref(_ref(tmp_path), tmp_path)
    o = seen["opts"]
    assert o.get("GUESS") == "AUTO" and "GUESS" not in o.loc_set
    sys.modules["psi4"].set_options({"guess": "read"})
    assert o.get("GUESS") == "read"
    assert o.get("SOSCF") == 0 and "SOSCF" not in o.loc_set


# --------------------------------------------------------------------------- #
# Review of F307 (revisor-cientifico)                                          #
# --------------------------------------------------------------------------- #
def test_f307_review_level_shift_is_skipped_from_converged_orbitals(
        tmp_path, monkeypatch):
    """From the reference orbitals the error starts far below
    LEVEL_SHIFT_CUTOFF: Psi4 would never apply the shift and the step would
    repeat the failed SCF. It is skipped and that is recorded."""
    from molechestra import mcpb_worker
    seen, _ = _psi4_failing(tmp_path, monkeypatch, fails=99, out_name="g")
    ref = tmp_path / "ref.npy"
    ref.write_bytes(b"orbitales-ref")
    with pytest.raises(SCFConvergenceError):
        mcpb_worker.task_grads(dict(_GRADS, orbitales=str(ref)), tmp_path)
    # the plain SCF, soscf and damping; no level shift
    assert len(seen["llamadas"]) == 3
    assert all(c["opciones"]["LEVEL_SHIFT"] == 0.0 for c in seen["llamadas"])


def test_f307_review_the_steps_keep_the_convergence_thresholds(
        tmp_path, monkeypatch):
    """F309 (review): a failed SCF also leaves D_CONVERGENCE as a local
    option when it was not set globally; the steps use the value in force
    before the plain SCF, never a looser one."""
    from molechestra import mcpb_worker
    seen, _ = _psi4_failing(tmp_path, monkeypatch, fails=1)
    mcpb_worker.task_ref(_ref(tmp_path), tmp_path)
    assert seen["llamadas"][1]["opciones"]["D_CONVERGENCE"] == 1e-06
    assert seen["opts"].get("D_CONVERGENCE") == 1e-06


def test_f307_review_a_rescued_displacement_keeps_the_valences(
        tmp_path, monkeypatch):
    """Review: _bs_check only looks at signs; an electron that moved to the
    other Fe of a mixed-valence pair keeps them. The Fe with the smallest and
    largest |spin| of a rescued displacement must be those of the reference."""
    from molechestra import mcpb_worker
    _psi4_failing(tmp_path, monkeypatch, fails=1, out_name="g")
    monkeypatch.setattr(mcpb_worker, "_bs_check",
                        lambda wfn, t, what: {"1": 3.5, "2": -3.9})
    ref = tmp_path / "ref.npy"
    ref.write_bytes(b"orbitales-ref")
    t = dict(_GRADS, orbitales=str(ref), mult=2,
             espines_ref={"1": 3.88, "2": -3.52})
    with pytest.raises(SystemExit, match="another valence state"):
        mcpb_worker.task_grads(t, tmp_path)
    monkeypatch.setattr(mcpb_worker, "_bs_check",
                        lambda wfn, t, what: {"1": 3.9, "2": -3.5})
    (tmp_path / "x").mkdir()
    _psi4_failing(tmp_path / "x", monkeypatch, fails=1, out_name="g")
    r = mcpb_worker.task_grads(t, tmp_path / "x")
    assert r["resultados"][0]["espines_fe"] == {"1": 3.9, "2": -3.5}


def _pair(c, ep, em, gp, gm, rescued=False):
    x = {"i": [c, 1], "energia": ep, "grad": [0.0] * 3}
    y = {"i": [c, -1], "energia": em, "grad": [0.0] * 3}
    x["grad"][c], y["grad"][c] = gp, gm
    if rescued:
        x["ayudas_scf"] = [{"escalon": "soscf", "convergio": True}]
    return [x, y]


def test_f307_review_energy_gradient_consistency_of_rescued_pairs():
    """Review: E(+h) - E(-h) ~ h (g+ + g-) within O(h^3) on one surface; a
    rescued displacement on another state breaks it. Compared with the
    largest residual of the pairs without aids (our decision, no factor)."""
    from molechestra.errors import StageError
    h = 0.005
    ok = _pair(0, -1.0 + h * 0.1, -1.0 - h * 0.1, 0.1, 0.1)
    noisy = _pair(1, -1.0 + 1e-9, -1.0, 0.0, 0.0)
    good = _pair(2, -1.0 + h * 0.2, -1.0 - h * 0.2, 0.2, 0.2, rescued=True)
    res = [{"resultados": ok + noisy + good}]
    pairs = mcpb.pair_residuals(res, h)
    assert pairs[0][0] == pytest.approx(0.0, abs=1e-15)
    assert pairs[2][1] is True
    mcpb._check_rescued_pairs(res, h)          # within the noise: goes on
    other_state = _pair(2, -1.0 + h * 0.2 + 4e-3, -1.0 - h * 0.2, 0.2, 0.2,
                        rescued=True)
    with pytest.raises(StageError, match="another state"):
        mcpb._check_rescued_pairs([{"resultados": ok + noisy + other_state}],
                                  h)


def test_f307_review_a_rescued_opt_is_flagged_for_the_reference(
        monkeypatch, tmp_path):
    def fake_launch(py, job, folder, name):
        return {"xyz": job["xyz"], "energia": -1.0, "segundos": 1,
                "ayudas_scf": [[{"escalon": "soscf", "convergio": True}]]}, None
    monkeypatch.setattr(mcpb, "_launch", fake_launch)
    monkeypatch.setattr(mcpb, "_wait", lambda procs: [r for r, _ in procs])
    mod = mcpb.optimise(Path("py"), dict(_REF_FE3), tmp_path, cores=1,
                        memory="1 GB")
    assert mod["opt_ayudas"] is True
