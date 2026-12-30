"""Regressions for findings F175 onwards (branch wt/bugsparam, 2026-11-16)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

SQM_FAILURE = (
    "[param] el comando externo fallo con exit code 1.\n"
    "    .../antechamber: Fatal Error!\n"
    '    Cannot properly run ".../sqm -O -i sqm.in -o sqm.out".')
SQM_OUT = ("QMMM: ERROR!\n"
           "QMMM: No convergence in SCF after   1000 steps.\n")


def _built():
    from molechestra.modres_param import Built
    return Built(
        heavy=[{"name": "CA", "element": "C", "x": 0.0, "y": 0.0, "z": 0.0,
                  "tapa": False}],
        bonds=[], hydrogens=[], charge=0)


def _parameterise_with_failing_antechamber(tmp_path, monkeypatch, error):
    from molechestra import modres_param as M
    from molechestra import shell
    from molechestra.errors import StageError

    def fake_run(script, **kw):
        raise StageError(error)

    monkeypatch.setattr(shell, "run_script", fake_run)
    ctx = SimpleNamespace(work=tmp_path, args=SimpleNamespace())
    plan = {"esqueleto_estandar": False, "padre": None}
    return lambda: M._parameterise(ctx, "XYZ", _built(), plan, "gaff2",
                                   "abcg2", "ff14SB", {})


def test_modres_antechamber_failure_gives_stageerror_with_the_hint_f175(
        tmp_path, monkeypatch):
    """F146 renamed `_abcg2_hint` to `_pista_antechamber`, but
    `modres_param._parameterise` still imported the old name: any antechamber
    failure of a modified amino acid ended in ImportError and the message (and
    the hint) of the real failure was lost."""
    from molechestra.errors import StageError
    run = _parameterise_with_failing_antechamber(tmp_path, monkeypatch,
                                                     SQM_FAILURE)
    with pytest.raises(StageError) as ei:
        run()
    msg = str(ei.value)
    assert "did not converge" in msg.lower()
    assert "--charge-model bcc" not in msg


def test_modres_old_sqm_out_does_not_diagnose_the_next_failure_f175(
        tmp_path, monkeypatch):
    """As in s06_param (F146): an sqm.out from another unit in the same work
    dir must not pass off any failure as 'sqm did not converge'."""
    from molechestra.errors import StageError
    (tmp_path / "sqm.out").write_text(SQM_OUT, encoding="utf-8")
    other = ("[param] el comando externo fallo con exit code 1.\n"
            "    Error: cannot recognize -c abcg2")
    run = _parameterise_with_failing_antechamber(tmp_path, monkeypatch,
                                                     other)
    with pytest.raises(StageError) as ei:
        run()
    msg = str(ei.value)
    assert "did not converge" not in msg.lower()
    assert "AmberTools >= 25" in msg


# --------------------------------------------------------------------------- #
# F176: in modres, a non-converging sqm aborted even when RESP was requested  #
# --------------------------------------------------------------------------- #
class _Cut(Exception):
    """Cuts _parameterise after the point the test cares about."""


def _modres_with_non_converging_sqm(tmp_path, monkeypatch, resp_fails):
    from molechestra import modres_param as M
    from molechestra import resp as R
    from molechestra import shell
    from molechestra.errors import StageError

    scripts_run = []

    def fake_run(script, **kw):
        scripts_run.append(script)
        if "-c abcg2" in script:
            (tmp_path / "sqm.out").write_text(SQM_OUT, encoding="utf-8")
            raise StageError(SQM_FAILURE)
        (tmp_path / "XYZ_capped_gaff2.mol2").write_text("x", encoding="utf-8")

    atoms = [{"name": "CA", "type": "c3", "charge": 0.1}]
    calls = {}

    def fake_resp(ctx, unit, atoms_, net_charge, cap, fixed, gaff, typed, **k):
        calls["resp"] = True
        if resp_fails:
            raise StageError("psi4 ran out of memory")
        return {"CA": 0.0}, {"resp_base": "x"}

    def cut(*a, **k):
        raise _Cut

    monkeypatch.setattr(shell, "run_script", fake_run)
    monkeypatch.setattr(M, "read_mol2", lambda p: (atoms, []))
    monkeypatch.setattr(R, "charges", fake_resp)
    monkeypatch.setattr(M, "write_mol2", cut)
    ctx = SimpleNamespace(work=tmp_path, args=SimpleNamespace())
    plan = {"esqueleto_estandar": False, "padre": None}

    def run():
        return M._parameterise(ctx, "XYZ", _built(), plan, "gaff2",
                               "abcg2", "ff14SB", {}, level="resp")
    return run, scripts_run, calls, atoms


def test_modres_with_resp_requested_non_converging_sqm_retries_without_am1_f176(
        tmp_path, monkeypatch):
    """At the RESP level the antechamber charges are discarded (RESP replaces
    them all): as in F146, if sqm does not converge it retries with `-c gas`
    only for the GAFF2 types, and the charges are the RESP ones."""
    run, scripts_run, calls, atoms = _modres_with_non_converging_sqm(
        tmp_path, monkeypatch, resp_fails=False)
    with pytest.raises(_Cut):
        run()
    gas = [s for s in scripts_run if "-c gas" in s]
    assert gas, scripts_run
    assert "-j 5 -dr no" in gas[0]
    assert "-ek" not in gas[0]          # without sqm there are no sqm options
    assert calls.get("resp")
    assert atoms[0]["charge"] == 0.0   # the RESP one, not Gasteiger


def test_modres_if_resp_then_fails_no_gasteiger_charges_remain_f176(
        tmp_path, monkeypatch):
    """The modres fallback (antechamber charges + backbone correction) is not
    valid on this path: they would be Gasteiger. It has to abort."""
    from molechestra.errors import StageError
    run, _, calls, _ = _modres_with_non_converging_sqm(
        tmp_path, monkeypatch, resp_fails=True)
    with pytest.raises(StageError) as ei:
        run()
    assert calls.get("resp")
    assert "Gasteiger" in str(ei.value)


def test_modres_without_resp_requested_non_converging_sqm_still_aborts_f176(
        tmp_path, monkeypatch):
    """Without RESP the antechamber charges ARE the system's: there is no
    Gasteiger retry, it aborts with the F146/F175 hint."""
    from molechestra import modres_param as M
    from molechestra.errors import StageError
    run, scripts_run, _, _ = _modres_with_non_converging_sqm(
        tmp_path, monkeypatch, resp_fails=False)
    ctx = SimpleNamespace(work=tmp_path, args=SimpleNamespace())
    plan = {"esqueleto_estandar": False, "padre": None}
    with pytest.raises(StageError):
        M._parameterise(ctx, "XYZ", _built(), plan, "gaff2", "abcg2",
                        "ff14SB", {}, level="abcg2")
    assert not any("-c gas" in s for s in scripts_run)
