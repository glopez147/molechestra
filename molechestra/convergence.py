"""Convergence and uncertainty of the MD observables.

An average without an error bar cannot be published or compared against another
system. This module answers THREE different questions, which do not replace one
another:

  1. **Block averaging** within each replica. The frames of an MD are
     correlated: 5000 consecutive frames are not 5000 independent data points.
     By splitting the series into longer and longer blocks and watching how the
     error of the mean GROWS, the statistical inefficiency ``g`` and the
     EFFECTIVE number of samples ``n/g`` are obtained. The naive error
     ``sd/sqrt(n)`` underestimates the uncertainty, sometimes by an order of
     magnitude.

  2. **Bootstrap between replicas**. The spread between independent replicas is
     the error that matters for comparing two systems (e.g. two enantiomers),
     and it is usually MUCH larger than the error within one replica: a replica
     can be very well converged inside its own minimum and still not represent
     the system.

  3. **Cosine content** of the principal components. Hess (2000, 2002) showed
     that a pure random diffusion -that is, insufficient sampling- produces
     principal components that are literally cosines. If the cosine content of
     PC1 is high, the "collective motion" the PCA shows is an artefact of the
     sampling and not a conformational transition.

Everything is pure Python over the .dat files cpptraj already wrote: the
trajectories do not have to be touched again, and the functions are testable
without AmberTools.

References
----------
* Flyvbjerg and Petersen, J. Chem. Phys. 91, 461 (1989)  - block averaging.
* Grossfield and Zuckerman, Annu. Rep. Comput. Chem. 5, 23 (2009) - what
  "converged" means in an MD and why replicas are not optional.
* Hess, Phys. Rev. E 62, 8438 (2000) and 65, 031910 (2002) - cosine content.
"""
from __future__ import annotations

import math
import random

#: how many blocks are needed at least for the sd between blocks to mean
#: anything. With fewer than 10 blocks the error of the error is huge and the
#: block averaging curve turns into noise.
MIN_BLOCKS = 10
#: F139, our own choice (it is not from Flyvbjerg and Petersen): the plateau is
#: judged by comparing the last point of the curve against the one 2 doublings
#: earlier.
PLATEAU_JUMPS = 2

#: bootstrap resamplings. 10000 is cheap (they are sums of N numbers) and keeps
#: the percentiles stable in the second digit.
N_BOOT = 10000

#: fixed seed: the whole project is reproducible, and a confidence interval that
#: changes between runs is unacceptable in a paper.
SEED = 20260919

#: two-tailed Student's t at 95 %, by degrees of freedom. With 3 replicas
#: (df=2) it is 4.303, not 1.96: using the normal with 3 points halves the
#: interval.
_T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
    14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
    20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}

#: above this, the PC is basically a cosine = random diffusion
COSINE_SUSPICIOUS = 0.5


def t_critical(df: int) -> float:
    """Two-tailed Student's t at 95 % with `df` degrees of freedom."""
    if df < 1:
        return float("nan")
    return _T95.get(df, 1.960)


def mean_sd(xs: list[float], ddof: int = 1) -> tuple[float, float]:
    """Mean and sample standard deviation (ddof=1 by default).

    ddof=1 and not 0 because here the standard deviation of a population is
    almost always estimated from few samples (3 replicas, 10 blocks), and there
    the difference is not cosmetic."""
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    mean = sum(xs) / n
    if n - ddof <= 0:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in xs) / (n - ddof)
    return mean, math.sqrt(var)


# --------------------------------------------------------------------------- #
# 1. block averaging: how many INDEPENDENT data points a series has            #
# --------------------------------------------------------------------------- #
def block_averages(series: list[float], size: int) -> list[float]:
    """Means of consecutive blocks of `size` points.

    The tail that does not complete a block is DISCARDED, which is the right
    thing to do: a shorter block has more variance and would contaminate the
    estimate."""
    if size < 1:
        raise ValueError("the block size has to be >= 1")
    n_blocks = len(series) // size
    return [sum(series[k * size:(k + 1) * size]) / size for k in range(n_blocks)]


def block_analysis(series: list[float], min_blocks: int = MIN_BLOCKS) -> dict:
    """Error of the mean corrected for correlation, via block averaging.

    The idea: if the data were independent, the error of the mean estimated
    from blocks of size b would be the same for any b. Since they are
    correlated, the error GROWS with b until the block is longer than the
    correlation time, and there it settles ("plateau"). That value is the real
    error.

    The **maximum** of the curve is taken as the estimator of the plateau. It is
    slightly conservative -it overestimates the error a little when the curve is
    noisy- and that is precisely the direction it is best to be wrong in.

    It also returns the statistical inefficiency ``g = (sem/naive_sem)^2``,
    which is how many frames have to be discarded per independent sample, and
    ``n_effective = n/g``. An n_effective of 8 out of 5000 frames means that the
    trajectory, as far as this observable goes, is 8 data points."""
    n = len(series)
    if n < 2:
        return {}
    mean, sd = mean_sd(series)
    if sd == 0.0:
        # constant series: the observable did not move (e.g. %NAC = 0 always)
        return {"n": n, "mean": round(mean, 4), "sd": 0.0,
                "naive_sem": 0.0, "sem": 0.0, "g": 1.0,
                "n_effective": float(n), "curve": [], "plateau": True}

    naive_sem = sd / math.sqrt(n)
    curve = []
    size = 1
    while n // size >= min_blocks:
        blocks = block_averages(series, size)
        _, sd_b = mean_sd(blocks)
        sem_b = sd_b / math.sqrt(len(blocks))
        curve.append({"block_size": size, "n_blocks": len(blocks),
                      "sem": round(sem_b, 6)})
        size *= 2

    if not curve:
        # fewer than min_blocks points: there is nothing to estimate with
        return {"n": n, "mean": round(mean, 4), "sd": round(sd, 4),
                "naive_sem": round(naive_sem, 6),
                "sem": round(naive_sem, 6), "g": 1.0,
                "n_effective": float(n), "curve": [], "plateau": None,
                "warning": (f"only {n} points: not enough for {min_blocks} "
                          "blocks, the error is left UNCORRECTED for "
                          "correlation (that is, underestimated)")}

    sem = max(c["sem"] for c in curve)
    g = max((sem / naive_sem) ** 2, 1.0) if naive_sem else 1.0
    n_ef = n / g
    out = {
        "n": n,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "naive_sem": round(naive_sem, 6),
        "sem": round(sem, 6),
        "g": round(g, 2),
        "n_effective": round(n_ef, 1),
        "correlation_time_frames": round(g / 2.0, 1),
        "curve": curve,
        "plateau": None,
    }
    # Plateau (F139). The error bar of each point, sem/sqrt(2(m-1)) with m
    # blocks, is the one of Flyvbjerg and Petersen (1989); the decision RULE is
    # not in the paper (they look at the plot) and is molechestra's own choice:
    # plateau if the last sem does not exceed the one of PLATEAU_JUMPS
    # doublings earlier by more than their two errors added in quadrature.
    # Comparing against the immediately previous point let through curves that
    # keep rising (AR(1) with real g 199: 135/200 series "flattened"). Measured
    # rates of this rule in tests/test_convergence.py. Without a plateau, or
    # without points to evaluate it (plateau None), g, n/g and the correlation
    # time are BOUNDS: g a lower one, n/g an upper one.
    if len(curve) > PLATEAU_JUMPS:
        last, before = curve[-1], curve[-1 - PLATEAU_JUMPS]
        err = math.hypot(
            last["sem"] / math.sqrt(2 * (last["n_blocks"] - 1)),
            before["sem"] / math.sqrt(2 * (before["n_blocks"] - 1)))
        out["plateau"] = (last["sem"] - before["sem"]) <= err
    if out["plateau"] is False:
        out["warning"] = ("the block averaging curve was still rising at the "
                        "largest block that fits: g is a lower bound and n/g "
                        "an upper bound; the real error can be LARGER than "
                        "this one. More sampling is needed.")
    elif out["plateau"] is None:
        out["warning"] = (f"with {n} points the curve has {len(curve)} block "
                        "sizes: not enough to evaluate the plateau; g is a "
                        "lower bound and n/g an upper one.")
    if n_ef < 10:
        out.setdefault("warning", "")
        out["warning"] = (out["warning"] + " " if out["warning"] else "") + (
            f"n_effective = {n_ef:.1f}: this observable has fewer than 10 "
            "independent samples in the whole replica.")
    return out


# --------------------------------------------------------------------------- #
# 2. bootstrap between replicas                                                #
# --------------------------------------------------------------------------- #
def bootstrap_ci(values: list[float], n_boot: int = N_BOOT,
                 level: float = 0.95, seed: int = SEED) -> dict:
    """Percentile confidence interval of the MEAN, resampling with replacement.

    With few replicas the percentile bootstrap is poor by construction: if there
    are 3 values, every resampled mean falls inside their convex hull and the
    interval can never be wider than the observed range. That is why the t
    interval is ALSO reported (which does widen with few data points) and a
    warning is given. The two together give the right idea: the bootstrap marks
    where the replicas fall, the t marks how much we do not know."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n < 2:
        return {}
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    alpha = (1.0 - level) / 2.0
    lo = means[min(int(alpha * n_boot), n_boot - 1)]
    hi = means[min(int((1.0 - alpha) * n_boot), n_boot - 1)]
    _, sd_boot = mean_sd(means)
    return {"ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "sem_bootstrap": round(sd_boot, 4), "n_boot": n_boot,
            "level": level}


def summary_across_replicas(per_replica: dict, n_boot: int = N_BOOT,
                           seed: int = SEED) -> dict:
    """One observable measured in several replicas -> mean with an error bar.

    `per_replica` is {'rep1': value, 'rep2': value, ...}."""
    items = [(k, float(v)) for k, v in per_replica.items() if v is not None]
    if len(items) < 2:
        return {}
    vals = [v for _, v in items]
    n = len(vals)
    mean, sd = mean_sd(vals)
    sem = sd / math.sqrt(n)
    t = t_critical(n - 1)
    out = {
        "per_replica": {k: round(v, 4) for k, v in items},
        "n_replicas": n,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "sem": round(sem, 4),
        "ci95_t": [round(mean - t * sem, 4), round(mean + t * sem, 4)],
        "range": [round(min(vals), 4), round(max(vals), 4)],
        "spread": round(max(vals) - min(vals), 4),
    }
    if abs(mean) > 1e-12:
        out["cv_pct"] = round(100.0 * sd / abs(mean), 1)
    out.update(bootstrap_ci(vals, n_boot=n_boot, seed=seed))
    if n < 5:
        out["warning"] = (
            f"only {n} replicas: the interval is indicative. The percentile "
            "bootstrap cannot go outside the observed range, so the t95 is the "
            "honest reading.")
    return out


#: How each uncertainty number was computed, with its source. It goes into
#: summary.json as it is: a CI without the method that produced it cannot be
#: compared with another one. There are no thresholds here: what is reported is
#: the number.
UNCERTAINTY_METHOD = {
    "within_replica": (
        "block averaging (Flyvbjerg and Petersen, J. Chem. Phys. 91, 461, "
        "1989): blocks of 1, 2, 4, ... frames while at least "
        f"{MIN_BLOCKS} blocks are left; the sem is the maximum of the curve. "
        "Plateau (molechestra's own criterion, not the paper's): the last sem does "
        f"not exceed the one of {PLATEAU_JUMPS} doublings earlier by more "
        "than their errors sem/sqrt(2(m-1)) (Flyvbjerg and Petersen) added in "
        "quadrature. Without a plateau, or with too few points to evaluate it, "
        "g is a lower bound and n/g an upper bound (marked >= and <=); the "
        "criterion can also accept a curve that did not flatten out, so a g "
        "without a mark is not exact either"),
    "g": ("statistical inefficiency g = (sem_blocks / naive_sem)^2, with "
          "naive_sem = sd/sqrt(n)"),
    "n_effective": (
        "number of independent samples n/g (Grossfield et al., LiveCoMS "
        "1:5067, 2019, doi 10.33011/livecoms.1.1.5067)"),
    "across_replicas": (
        "mean of the per-replica means; CI95 with Student's t of n-1 degrees "
        f"of freedom and percentile bootstrap with a fixed seed ({SEED})"),
}


def _base_observable(name: str) -> str:
    """'bb (mean, A)' -> 'bb': the key of the time series that produced it.
    The '% NAC' have their own series under the same name. (A summary.json
    written before F281 says ' (media, A)': analysis.legacy_keys translates
    it on reading.)"""
    suffix = " (mean, A)"
    return name[:-len(suffix)] if name.endswith(suffix) else name


def per_observable(across: dict, within: dict) -> dict:
    """Puts together, per observable, the between-replica CI (with its n) and
    the independent samples of each replica (g and n/g of the block averaging).

    It is the table Grossfield et al. (2019) ask for: the average with its
    interval, how many replicas hold it up and how many independent data points
    there are inside each one. The observables that have no time series of their
    own (% below threshold, mean RMSF) are left without a g: nothing is made
    up."""
    out = {}
    for name, e in across.items():
        base = _base_observable(name)
        g, nef, n, no_plateau = {}, {}, {}, []
        for rep, obs in sorted(within.items()):
            r = obs.get(base)
            if r and "g" in r:
                g[rep] = r["g"]
                nef[rep] = r.get("n_effective")
                n[rep] = r.get("n")
                if "plateau" in r and r["plateau"] is not True:
                    no_plateau.append(rep)
        valid = [v for v in nef.values() if v is not None]
        out[name] = {
            "n_replicas": e.get("n_replicas"),
            "mean": e.get("mean"),
            "sd": e.get("sd"),
            "sem": e.get("sem"),
            "ci95_t": e.get("ci95_t"),
            "frames_per_replica": n,
            "g_per_replica": g,
            "n_effective_per_replica": nef,
            "n_effective_total": round(sum(valid), 1) if valid else None,
            # F139: replicas whose block curve did not flatten out; there g is
            # a lower bound and n/g an upper bound (the total too)
            "no_plateau": no_plateau,
        }
    return out


# --------------------------------------------------------------------------- #
# 3. cosine content: is PC1 a transition or is it diffusion?                   #
# --------------------------------------------------------------------------- #
def cosine_content(series: list[float], mode: int = 1) -> float | None:
    """Hess's cosine content of a projection onto a principal component.

        c_k = (2/T) * [ integral of cos(k*pi*t/T) * p(t) dt ]^2
                    / [ integral of p(t)^2 dt ]

    Discretised with dt = 1 frame and T = n frames. It lies between 0 and 1.

    Interpretation (this is the important part): a random diffusion in a flat
    potential produces, in the limit, PCs that are exactly cosines, with c -> 1.
    That is, a high c does NOT say that there is a nice collective motion: it
    says that the trajectory is too short and that the PCA is describing the
    random walk, not the physics. Above 0.5 the mode cannot be interpreted as a
    conformational transition.

    The series is centred before integrating: cos(k*pi*t/T) is orthogonal to a
    constant, so the offset does not contribute to the numerator but does
    inflate the denominator, and without centring the c comes out artificially
    low."""
    n = len(series)
    if n < 2 or mode < 1:
        return None
    mean = sum(series) / n
    p = [x - mean for x in series]
    den = sum(x * x for x in p)
    if den <= 0.0:
        return 0.0
    num = sum(math.cos(mode * math.pi * i / n) * p[i] for i in range(n))
    return (2.0 / n) * num * num / den
