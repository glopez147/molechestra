"""GaMD reweighting: from the biased trajectory to Boltzmann populations.

GaMD (Miao, Feher and McCammon 2015) adds a boost potential dV >= 0 that
flattens the landscape. The production trajectory is NOT in the Boltzmann
ensemble: a frame with a lot of boost is over-represented. To go back, each
state is weighted with <exp(beta dV)>, and since that exponential average is
extremely noisy it is approximated by the second-order CUMULANT EXPANSION
(Miao et al. 2014, J. Chem. Theory Comput. 10, 2677), which is what the
PyReweighting script does and what the literature cites:

    ln <exp(beta dV)>_j  ~  beta <dV>_j  +  beta^2 / 2 * var(dV)_j

within each bin j of the reaction coordinate. The reweighted PMF is

    F_j = -kT [ ln p*_j + ln <exp(beta dV)>_j ]    (shifted to min 0)

with p*_j the BIASED population of the bin. Bins with few frames
(< min_frames) do not give a reliable average and are left without a value, as
in PyReweighting.

The expansion is good if dV is approximately GAUSSIAN; that is why the
diagnostic is reported (standard deviation, skewness, kurtosis and Miao's
anharmonicity gamma): with sigma(dV) above ~10 kT (~6 kcal/mol at 300 K) the
reweighting stops being reliable, and a warning is given.

gamd.log of pmemd (AMBER): one line per written frame (every ntwx steps):
    ntwx total_nstep U_pot U_dih w_pot w_dih dV_pot dV_dih
dV = dV_pot + dV_dih, in kcal/mol.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

LOG = logging.getLogger("molechestra")

KB = 0.0019872041          # kcal/(mol K)
MIN_FRAMES = 10            # per bin, as in PyReweighting
SIGMA_MAX_KT = 10.0        # Miao et al.: sigma(dV) <~ 10 kT


# --------------------------------------------------------------------------- #
# gamd.log                                                                     #
# --------------------------------------------------------------------------- #
def read_log(path: Path) -> tuple[list[int], list[float]]:
    """(steps, dV in kcal/mol) of a pmemd gamd.log."""
    steps, dv = [], []
    for line in Path(path).read_text(errors="replace").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        p = line.split()
        if len(p) < 8:
            continue
        try:
            steps.append(int(float(p[1])))
            dv.append(float(p[6]) + float(p[7]))
        except ValueError:
            continue
    return steps, dv


def dv_per_row(steps: list[int], dv: list[float], n_rows: int,
                start: int, stride: int, ntwx: int
                ) -> tuple[list[float | None], int]:
    """dV of each row of a cpptraj .dat. Row r is the frame
    start + r*stride, which was written at step frame*ntwx. Returns the list
    (None where the log does not have that step) and how many are missing."""
    by_step = dict(zip(steps, dv))
    out, missing = [], 0
    for r in range(n_rows):
        v = by_step.get((start + r * stride) * ntwx)
        if v is None:
            missing += 1
        out.append(v)
    return out, missing


# --------------------------------------------------------------------------- #
# Statistics                                                                   #
# --------------------------------------------------------------------------- #
def diagnostics(dv: list[float], temp: float) -> dict:
    """How gaussian dV is: if it is not, the 2nd cumulant is not enough."""
    import numpy as np
    x = np.asarray(dv, float)
    n = len(x)
    if n < 10:
        return {"n": n}
    kt = KB * temp
    mu, sd = float(x.mean()), float(x.std())
    z = (x - mu) / sd if sd > 0 else np.zeros(n)
    skew = float((z ** 3).mean())
    kurt = float((z ** 4).mean() - 3.0)
    # anharmonicity (Miao 2014): entropy of the gaussian with that standard
    # deviation minus the entropy of the measured distribution
    gamma = None
    if sd > 0:
        h, edges = np.histogram(x, bins=50, density=True)
        w = np.diff(edges)
        p = h * w
        p = p[p > 0]
        s_measured = float(-(p * np.log(p / w[h > 0])).sum())
        s_max = 0.5 * math.log(2 * math.pi * math.e * sd * sd)
        gamma = round(s_max - s_measured, 4)
    return {"n": n, "mean_kcal": round(mu, 3), "sd_kcal": round(sd, 3),
            "sd_kT": round(sd / kt, 2), "skewness": round(skew, 3),
            "excess_kurtosis": round(kurt, 3), "anharmonicity": gamma,
            "reliable": sd / kt <= SIGMA_MAX_KT}


def _bin_weight(dvs, beta) -> float:
    """ln <exp(beta dV)> of the bin, by 2nd-order cumulants."""
    n = len(dvs)
    m = sum(dvs) / n
    var = sum((v - m) ** 2 for v in dvs) / n
    return beta * m + 0.5 * beta * beta * var


def _bin_edges(x, width, anchor=None):
    """Bin edges of fixed width; with `anchor`, one of the edges falls exactly
    there (so that the NAC cut-off does not split a bin in half)."""
    lo, hi = min(x), max(x)
    a = anchor if anchor is not None else lo
    k0 = math.floor((lo - a) / width)
    k1 = math.ceil((hi - a) / width) + 1
    return [a + k * width for k in range(k0, k1 + 1)]


def _bin_index(v, edges) -> int:
    import bisect
    return min(max(bisect.bisect_right(edges, v) - 1, 0), len(edges) - 2)


def pmf(coords: list[list[float]], dv: list[float], temp: float,
        widths: list[float], anchors: list | None = None,
        min_frames: int = MIN_FRAMES) -> dict:
    """Reweighted PMF in 1 or 2 dimensions.

    Returns {'bordes': [...per dim], 'pmf': {(i,j..): kcal/mol}, 'n': {...}}
    with only the bins that have >= min_frames frames."""
    beta = 1.0 / (KB * temp)
    dims = len(coords)
    anchors = anchors or [None] * dims
    edges = [_bin_edges(c, w, a) for c, w, a in zip(coords, widths, anchors)]
    groups: dict[tuple, list[float]] = {}
    for k in range(len(dv)):
        if dv[k] is None:
            continue
        key = tuple(_bin_index(coords[d][k], edges[d]) for d in range(dims))
        groups.setdefault(key, []).append(dv[k])
    total = sum(len(v) for v in groups.values())
    ln_p = {}
    for key, dvs in groups.items():
        if len(dvs) < min_frames:
            continue
        ln_p[key] = math.log(len(dvs) / total) + _bin_weight(dvs, beta)
    if not ln_p:
        return {"bordes": edges, "pmf": {}, "n": {}}
    ref = max(ln_p.values())
    kt = KB * temp
    return {"bordes": edges,
            "pmf": {c: -kt * (v - ref) for c, v in ln_p.items()},
            "n": {c: len(groups[c]) for c in ln_p}}


def fraction(inside: list[bool], coords: list[list[float]], dv: list[float],
             temp: float, widths: list[float], anchors: list | None = None,
             min_frames: int = MIN_FRAMES) -> float | None:
    """REWEIGHTED population of a region (e.g. the NAC), in %.

    The reweighted populations of the bins of the region are added up. The
    edges are anchored at the limits of the region (`anchors`), so each bin falls
    entirely inside or outside. Bins with few frames use the weight of the
    nearest populated bin (discarding them would bias the fraction towards the
    populated bins, and the global mean weight mixes states with different
    boosts)."""
    beta = 1.0 / (KB * temp)
    dims = len(coords)
    anchors = anchors or [None] * dims
    edges = [_bin_edges(c, w, a) for c, w, a in zip(coords, widths, anchors)]
    groups: dict[tuple, list] = {}
    for k in range(len(dv)):
        if dv[k] is None:
            continue
        key = tuple(_bin_index(coords[d][k], edges[d]) for d in range(dims))
        g = groups.setdefault(key, [[], 0])
        g[0].append(dv[k])
        g[1] += 1 if inside[k] else 0
    if not groups:
        return None
    populated = {c: _bin_weight(v[0], beta) for c, v in groups.items()
                 if len(v[0]) >= min_frames}
    if not populated:
        populated = {c: _bin_weight(v[0], beta) for c, v in groups.items()}
    num = den = 0.0
    ref = None
    lnw = {}
    for key, (dvs, n_in) in groups.items():
        if key in populated:
            w = populated[key]
        else:
            # bin with few frames: the weight of the NEAREST populated bin. The
            # global average would mix states with very different boosts
            # (measured: it biased the minority population by 17 %)
            neighbour = min(populated, key=lambda c: sum(
                (a - b) ** 2 for a, b in zip(c, key)))
            w = populated[neighbour]
        lnw[key] = math.log(len(dvs)) + w
        ref = lnw[key] if ref is None else max(ref, lnw[key])
    for key, (dvs, n_in) in groups.items():
        p = math.exp(lnw[key] - ref)
        den += p
        # an anchored bin falls entirely on one side; if not (no anchor), it is
        # split
        num += p * (n_in / len(dvs))
    return round(100.0 * num / den, 3) if den > 0 else None


def write_pmf(path: Path, res: dict, names: list[str]) -> None:
    lines = ["# Reweighted PMF (GaMD, 2nd-order cumulants) kcal/mol",
             "# " + " ".join(f"{n}_centre" for n in names) + " pmf n"]
    for key in sorted(res["pmf"]):
        centres = [0.5 * (res["bordes"][d][i] + res["bordes"][d][i + 1])
                   for d, i in enumerate(key)]
        lines.append(" ".join(f"{c:.3f}" for c in centres)
                     + f" {res['pmf'][key]:.3f} {res['n'][key]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Inside analyze                                                               #
# --------------------------------------------------------------------------- #
def reweight(cfg) -> dict:
    """dV diagnostic, reweighted %NAC per pair and replica, PMF along the
    reactive distance and PC1-PC2 PMF. Writes data/gamd_*.dat."""
    from .. import convergence as cv
    from .summary import _frames_per_replica, _series, nac_indicator

    g = cfg.gamd
    temp, ntwx = g["temp"], g["ntwx"]
    out: dict = {"temperature_K": temp, "ntwx": ntwx,
                 "production_first_frame": cfg.start, "replicas": {},
                 "warnings": []}
    nac_by_pair: dict[str, dict] = {}
    dv_concat = []
    for i in range(1, cfg.n_reps + 1):
        log = g["logs"][i - 1]
        steps, dv = read_log(log)
        prod = [v for p, v in zip(steps, dv) if p > g["prod_start_step"]]
        rep = {"log": str(log), "dV": diagnostics(prod, temp)}
        if not rep["dV"].get("reliable", True):
            out["warnings"].append(
                f"rep{i}: sigma(dV) = {rep['dV']['sd_kT']} kT (> "
                f"{SIGMA_MAX_KT:g}): the cumulant reweighting is NOT reliable; "
                "lower sigma0 or lengthen the production.")
        d = cfg.data / f"rep{i}"
        dists = _series(Path(f"{d}_dist.dat"))
        angles = list(_series(Path(f"{d}_angle.dat")).values())
        n_rows = max((len(v) for v in dists.values()), default=0)
        if not n_rows:
            n_rows = _frames_per_replica(cfg)[i - 1] if cfg.n_reps else 0
        dvr, missing = dv_per_row(steps, dv, n_rows, cfg.start, cfg.stride,
                                   ntwx)
        dv_concat += dvr
        if missing:
            out["warnings"].append(
                f"rep{i}: {missing} of {n_rows} frames with no dV in the "
                "gamd.log (another ntwx, or is the log not from this "
                "trajectory?).")
        rep["nac"] = {}
        for j, (pair, dist) in enumerate(dists.items()):
            ang = angles[j] if j < len(angles) else (
                angles[0] if len(angles) == 1 else None)
            rng = cfg.nac_angle if ang is not None else None
            inside = nac_indicator(dist, ang, cfg.nac_cutoff, rng)
            coords = [dist] + ([ang] if rng else [])
            widths = [0.1] + ([5.0] if rng else [])
            anchors = [cfg.nac_cutoff] + ([rng[0]] if rng else [])
            n = len(inside)
            raw = round(100.0 * sum(inside) / n, 3) if n else None
            rw = fraction(inside, [c[:n] for c in coords], dvr[:n], temp,
                          widths, anchors)
            rep["nac"][pair] = {"pct_nac_biased": raw,
                                "pct_nac_reweighted": rw}
            nac_by_pair.setdefault(pair, {})[f"rep{i}"] = rw
            p1 = pmf([dist[:n]], dvr[:n], temp, [0.1])
            if p1["pmf"]:
                write_pmf(cfg.data / f"gamd_pmf_{pair}_rep{i}.dat", p1,
                             ["dist"])
        out["replicas"][f"rep{i}"] = rep

    across = {}
    for pair, per_rep in nac_by_pair.items():
        vals = {k: v for k, v in per_rep.items() if v is not None}
        if len(vals) >= 2:
            r = cv.summary_across_replicas(vals, n_boot=cfg.n_boot)
            if r:
                across[pair] = r
    if across:
        out["nac_reweighted_across_replicas"] = across

    proj = _series(cfg.data / "pca_projection.dat")
    pcs = list(proj.values())
    if len(pcs) >= 2 and dv_concat and len(pcs[0]) != len(dv_concat):
        # F359: PCs and dV are paired BY POSITION over the concatenated
        # replicas. With different lengths, truncating to the shorter one
        # shifts every replica after the first mismatch: the PMF would give
        # one replica's PCs the boost of another. Not built.
        out["warnings"].append(
            f"PC1-PC2 PMF not built: the PCA projection has {len(pcs[0])} "
            f"frames and the dV rows of the replicas add up to "
            f"{len(dv_concat)}; they cannot be paired frame by frame.")
    elif len(pcs) >= 2 and dv_concat:
        p2 = pmf([pcs[0], pcs[1]], dv_concat, temp, [0.5, 0.5])
        if p2["pmf"]:
            write_pmf(cfg.data / "gamd_pmf_pc1_pc2.dat", p2, ["PC1", "PC2"])
            out["pmf_pca"] = "data/gamd_pmf_pc1_pc2.dat"
    for a in out["warnings"]:
        LOG.warning("analyze[GaMD]: %s", a)
    return out
