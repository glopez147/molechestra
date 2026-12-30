"""F630: the statistics of the 1DZ8 tie-break (tools/heme_metal/desempate_1dz8/stats.py).

An observable that is constant in every arm (the water shell around the O2, which is 0 in all
nine branches because no water comes within 5 A) gave t = 0/0 -> +inf and was reported as
"ABOVE noise (survives Bonferroni)". Zero pooled variance means the design cannot estimate the
noise: the t is undefined and the observable is not testable, never an effect.
"""
import importlib.util
import math
from pathlib import Path

import pytest

TOOL = (Path(__file__).resolve().parent.parent / "tools" / "heme_metal" / "desempate_1dz8"
        / "stats.py")


def _load():
    pytest.importorskip("numpy")
    spec = importlib.util.spec_from_file_location("desempate_stats", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_f630_zero_variance_observable_is_not_an_effect():
    st = _load()
    zero = [0.0, 0.0, 0.0]
    t2 = st.two_sample_t(zero, zero)
    t1 = st.one_sample_t(zero)
    assert math.isnan(t2) and math.isnan(t1)
    v = st.verdict(t2, tc2=2.776, tcb=6.138, in_family=True)
    assert "ABOVE" not in v and "Bonferroni" not in v
    assert "not testable" in v


def test_f630_constant_shift_without_noise_is_not_testable_either():
    # d constant and different from p, both without spread: no noise estimate, no t.
    st = _load()
    assert math.isnan(st.two_sample_t([1.0, 1.0, 1.0], [0.0, 0.0, 0.0]))
    assert math.isnan(st.one_sample_t([1.0, 1.0, 1.0]))


def test_f630_t_reproduces_the_harvested_fe_sg_control():
    # Per-origin values printed in RESULT.txt for the dFeSG control (rounded to 3 decimals, so the
    # t is not the printed +6.51 / +11.80 to the digit). Hand computation on the rounded values:
    # mean d - mean p = 0.026667, pooled SD = sqrt((1.7333e-5 + 3.6333e-5) / 2) = 0.0051801,
    # t2 = 0.026667 / (0.0051801 * sqrt(2/3)) = 6.305; t1 = 0.029333 / (0.0041633 / sqrt 3) = 12.20.
    st = _load()
    d = [0.028, 0.026, 0.034]
    p = [0.002, -0.003, 0.009]
    assert st.two_sample_t(d, p) == pytest.approx(6.305, abs=0.002)
    assert st.one_sample_t(d) == pytest.approx(12.20, abs=0.01)
    assert st.verdict(6.5, tc2=2.776, tcb=6.138, in_family=False) == "ABOVE noise"
    assert st.verdict(6.5, tc2=2.776, tcb=6.138, in_family=True) == (
        "ABOVE noise (survives Bonferroni)")
    assert st.verdict(-1.0, tc2=2.776, tcb=6.138, in_family=True) == "within noise"


def test_f630_unevaluable_negative_control_triggers_rule_1():
    # Decision of 2026-12-10 (ANALISIS F630, "Untestable negative control"): a negative control
    # that cannot be evaluated does not validate the design, so it triggers rule (1) like a
    # control above the noise; a deterministic shift with zero variance is a FAIL, not "untestable".
    st = _load()
    ok = ([0.008, -0.001, 0.002], [0.001, 0.003, -0.004])   # t ~ 0.89, within noise
    frozen = ([0.0] * 3, [0.0] * 3)
    shifted = ([0.03] * 3, [0.0] * 3)
    nan = float("nan")
    broken = ([0.01, nan, 0.02], [0.0, 0.001, -0.002])
    assert st.control_verdict(*ok, tc2=2.776) == "pass"
    assert st.control_verdict([0.028, 0.026, 0.034], [0.002, -0.003, 0.009],
                              tc2=2.776) == "FAIL (above noise)"
    assert st.control_verdict(*shifted, tc2=2.776) == "FAIL (deterministic shift, zero variance)"
    assert st.control_verdict(*frozen, tc2=2.776) == "not evaluable (frozen)"
    assert st.control_verdict(*broken, tc2=2.776) == "not evaluable (missing/NaN data)"
    assert st.rule1_triggered({"dFeO1": ok}, tc2=2.776) is False
    for bad in (frozen, shifted, broken):
        assert st.rule1_triggered({"dFeO1": ok, "dX": bad}, tc2=2.776) is True


def test_f630_nan_in_family_is_not_labelled_zero_variance():
    st = _load()
    d, p = [0.01, float("nan"), 0.02], [0.0, 0.001, -0.002]
    v = st.verdict(st.two_sample_t(d, p), tc2=2.776, tcb=6.138, in_family=True, d=d, p=p)
    assert v == "not testable (missing/NaN data)"


def test_f630_deterministic_difference_in_family_is_flagged_not_null():
    st = _load()
    d, p = [0.5] * 3, [0.0] * 3
    v = st.verdict(st.two_sample_t(d, p), tc2=2.776, tcb=6.138, in_family=True, d=d, p=p)
    assert "deterministic difference" in v and "ABOVE" not in v and "within" not in v


def test_f630_stats_module_imports_without_running_the_analysis():
    # The script used to run at import time (argv, br/ files): the functions must be importable.
    st = _load()
    assert callable(st.main)
