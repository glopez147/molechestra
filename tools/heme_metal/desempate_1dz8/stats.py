"""F625: A (Shahrokh charges) vs B (our MCPB RESP) on 1DZ8, against a PLACEBO with the same
paired design (P = topology A, other ig, same origin). usage: python stats.py T0_PS

Per observable and origin r (1 frame = 1 ps, frames with t > T0):
  m[X][r]  replica mean (circular mean for dihedrals, names starting with 'x')
  d_r = m[B][r] - m[A][r]   effect of the charge set (paired: same origin, same ig)
  p_r = m[P][r] - m[A][r]   placebo: same topology, other ig -> noise of THIS design
  floor = RMS(p_r)          self-calibrated noise floor
  primary test: Welch-free two-sample t of {d_r} vs {p_r} (pooled SD, df = 2n-2)
  secondary: one-sample t of {d_r} (df = n-1)
Negative controls (1-2 / 1-3 terms, set by identical bonded terms) are reported apart and
are not counted in the Bonferroni family; the 'upper' water shell (3.5-5 A) is reported as
context only.
"""
import sys

import numpy as np

REPS = [1, 2, 3]
CONTROLS = {"dFeO1", "dO1O2", "aFeO1O2", "dFeSG", "dFeN4"}


def load(arm, rep, t0):
    with open(f"br/{arm}{rep}/obs.dat") as fh:
        head = fh.readline().split()[1:]
        data = np.atleast_2d(np.loadtxt(fh))
    keep = data[:, 0] > t0
    return {h: data[keep, i + 1] for i, h in enumerate(head)}, int(keep.sum())


def wrap(x):
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def rmean(o, v):
    if o.startswith("x"):
        r = np.deg2rad(v)
        return np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360.0
    return v.mean()


def two_sample_t(d, p):
    """Pooled-SD t of {d} vs {p} (equal n). NaN when the pooled SD is 0 (F630): with no
    spread the design cannot estimate the noise, so the t is undefined, not infinite."""
    d, p = np.asarray(d, float), np.asarray(p, float)
    sp = np.sqrt((d.var(ddof=1) + p.var(ddof=1)) / 2)
    if not sp > 0:
        return float("nan")
    return float((d.mean() - p.mean()) / (sp * np.sqrt(2 / len(d))))


def one_sample_t(d):
    """One-sample t of {d}; NaN when its SD is 0 (F630)."""
    d = np.asarray(d, float)
    s = d.std(ddof=1)
    if not s > 0:
        return float("nan")
    return float(d.mean() / (s / np.sqrt(len(d))))


def degenerate(d, p):
    """Why the t of {d} vs {p} cannot be computed, or None if it can (F630).

    'missing' : NaN in the data (a broken column or an empty branch), not a variance of 0;
    'frozen'  : zero pooled variance and mean(d) == mean(p) (observable constant in every arm);
    'shift'   : zero pooled variance and mean(d) != mean(p) (a deterministic difference)."""
    d, p = np.asarray(d, float), np.asarray(p, float)
    if np.isnan(d).any() or np.isnan(p).any():
        return "missing"
    if np.sqrt((d.var(ddof=1) + p.var(ddof=1)) / 2) > 0:
        return None
    return "frozen" if d.mean() == p.mean() else "shift"


def verdict(t2, tc2, tcb, in_family, d=None, p=None):
    """Verdict of a test-family (or context) observable. A NaN t is never an effect; with d and
    p given, the reason is named (missing data / zero variance / deterministic difference)."""
    if np.isnan(t2):
        why = degenerate(d, p) if d is not None and p is not None else "frozen"
        return {"missing": "not testable (missing/NaN data)",
                "frozen": "not testable (zero variance)",
                "shift": "not testable by t (deterministic difference, zero variance): "
                         "needs a human look"}[why]
    v = "ABOVE noise" if abs(t2) > tc2 else "within noise"
    if in_family and abs(t2) > tcb:
        v += " (survives Bonferroni)"
    return v


def control_verdict(d, p, tc2):
    """Verdict of a NEGATIVE CONTROL (decision of 2026-12-10, ANALISIS F630). Anything other
    than 'pass' triggers rule (1): a control that cannot be evaluated does not show that the
    design could fail and did not, and a deterministic shift is exactly the failure a control
    exists to catch."""
    why = degenerate(d, p)
    if why == "missing":
        return "not evaluable (missing/NaN data)"
    if why == "frozen":
        return "not evaluable (frozen)"
    if why == "shift":
        return "FAIL (deterministic shift, zero variance)"
    return "FAIL (above noise)" if abs(two_sample_t(d, p)) > tc2 else "pass"


def rule1_triggered(controls, tc2):
    """True if any negative control ({name: (d, p)}) is not 'pass' (rule (1) of F625)."""
    return any(control_verdict(d, p, tc2) != "pass" for d, p in controls.values())


def main(argv):
    from scipy import stats

    t0 = float(argv[1])
    D = {a: {r: load(a, r, t0) for r in REPS} for a in "ABP"}
    obs = list(D["A"][1][0].keys())
    print(f"T0 = {t0} ps; frames kept:", {f"{a}{r}": D[a][r][1] for a in "ABP" for r in REPS})
    family = [o for o in obs if o not in CONTROLS and "[upper]" not in o]
    n = len(REPS)
    tc2 = stats.t.ppf(0.975, 2 * n - 2)
    tcb = stats.t.ppf(1 - 0.025 / len(family), 2 * n - 2)
    tc1 = stats.t.ppf(0.975, n - 1)
    print(f"n = {n} origins; primary t_crit(0.975, df={2*n-2}) = {tc2:.3f}; Bonferroni over "
          f"{len(family)} observables: {tcb:.3f}; secondary t_crit(df={n-1}) = {tc1:.3f}")
    cols = ("obs", "mean_A", "mean_B", "mean_P", "d_r (B-A)", "p_r (P-A)", "floor RMS(p)",
            "mean d", "t(d vs p)", "t(d)", "frameSD_A", "verdict")
    print("\t".join(cols))
    ctrl_dp = {}
    for group, names in (("TEST", family), ("CONTROL", [o for o in obs if o not in family])):
        print(f"--- {group}")
        for o in names:
            m = {a: np.array([rmean(o, D[a][r][0][o]) for r in REPS]) for a in "ABP"}
            d = m["B"] - m["A"]
            p = m["P"] - m["A"]
            if o.startswith("x"):
                d, p = wrap(d), wrap(p)
            floor = np.sqrt(np.mean(p**2))
            t2 = two_sample_t(d, p)
            t1 = one_sample_t(d)
            fsd = np.mean([D["A"][r][0][o].std(ddof=1) for r in REPS])
            if o in CONTROLS:
                ctrl_dp[o] = (d, p)
                v = control_verdict(d, p, tc2)
            else:
                v = verdict(t2, tc2, tcb, group == "TEST", d=d, p=p)

            def f(x):
                return ",".join(f"{y:+.3f}" for y in x)

            print(f"{o}\t{m['A'].mean():.3f}\t{m['B'].mean():.3f}\t{m['P'].mean():.3f}\t{f(d)}\t"
                  f"{f(p)}\t{floor:.3f}\t{d.mean():+.3f}\t{t2:+.2f}\t{t1:+.2f}\t{fsd:.3f}\t{v}")
    bad = {o: control_verdict(d, p, tc2) for o, (d, p) in ctrl_dp.items()}
    bad = {o: v for o, v in bad.items() if v != "pass"}
    if rule1_triggered(ctrl_dp, tc2):
        print("RULE (1): TRIGGERED by " + "; ".join(f"{o}: {v}" for o, v in bad.items()))
    else:
        print("RULE (1): not triggered (all negative controls pass)")


if __name__ == "__main__":
    main(sys.argv)
