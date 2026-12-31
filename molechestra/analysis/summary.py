"""analysis/summary.py

From the .dat files to numbers: series, statistics, NAC fractions, block
convergence, PCA, clusters, contacts and hydrogen bonds.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from .. import convergence as cv
from ..paths import legacy
from .topology import _res_name, _sanitise

if TYPE_CHECKING:  # only for the type annotations
    from .config import AnaCfg

LOG = logging.getLogger("molechestra")


def _read_dat(path: Path) -> tuple[list[str], list[list[float]]]:
    """Reads a cpptraj .dat -> (column names, rows).

    It is parsed in Python and not with awk on purpose: on a machine with an
    es_AR locale, awk reads the decimal comma and truncates the values (a real
    gotcha, already seen on the GPU station).

    An analysis made before 2026-11-22 left some of them with Spanish names
    (`rep1_rmsd_sitio.dat`...): `legacy` finds them."""
    path = legacy(path)
    if not path.exists():
        return [], []
    cols: list[str] = []
    rows: list[list[float]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if not cols:
                cols = line.lstrip("#").split()
            continue
        try:
            rows.append([float(x) for x in line.split()])
        except ValueError:
            continue
    return cols, rows


def _percentile(ordered: list[float], q: float) -> float:
    """Percentile q (0-100) of an ALREADY sorted series, by linear
    interpolation.

    Same criterion as numpy.percentile by default, but without numpy: the
    summary is also written on machines where the scientific stack is not
    there.
    """
    n = len(ordered)
    if n == 1:
        return ordered[0]
    pos = (n - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _stats(values: list[float]) -> dict:
    if not values:
        return {}
    import math
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    ordered = sorted(values)
    out = {
        "n": n,
        "mean": round(mean, 3),
        "sd": round(math.sqrt(var), 3),
        "min": round(ordered[0], 3),
        "max": round(ordered[-1], 3),
        "median": round(ordered[n // 2], 3),
        "final": round(values[-1], 3),
    }
    # The DISTRIBUTION, not only the mean: with a pass/fail criterion the
    # conclusion depends on where the threshold was put. The percentiles let the
    # reactive tail be seen even if the threshold was badly chosen.
    for q in (5, 25, 50, 75, 95):
        out[f"p{q}"] = round(_percentile(ordered, q), 3)
    return out


def _series(path: Path) -> dict[str, list[float]]:
    """Data columns of a .dat (the first column is the frame)."""
    cols, rows = _read_dat(path)
    if not rows:
        return {}
    ncol = len(rows[0])
    names = cols[1:ncol] if len(cols) >= ncol else [
        f"col{j}" for j in range(1, ncol)]
    out: dict[str, list[float]] = {}
    for j, name in enumerate(names, 1):
        out[name] = [f[j] for f in rows if len(f) > j]
    return out


def nac_indicator(dist: list[float], ang: list[float] | None,
                  cutoff: float,
                  rng: tuple[float, float] | None) -> list[int]:
    """The NAC criterion frame by frame, as a 0/1 series.

    It is exactly what `pct_nac` averages, but returned as a time series. It is
    needed this way to be able to estimate its error: consecutive frames enter
    and leave the productive geometry TOGETHER, so the error of pct_nac is not
    the binomial sqrt(p(1-p)/n) -which would give a ridiculously small error-
    but the one that comes from block averaging this series."""
    n = len(dist) if ang is None else min(len(dist), len(ang))
    if ang is not None and rng:
        lo, hi = rng
        return [1 if (dist[i] < cutoff and lo <= ang[i] <= hi) else 0
                for i in range(n)]
    return [1 if dist[i] < cutoff else 0 for i in range(n)]


def nac_fractions(dist: list[float], ang: list[float] | None,
                  face: list[float] | None, cutoff: float,
                  rng: tuple[float, float] | None) -> dict:
    """Combines distance, angle and face FRAME BY FRAME.

    A frame is NAC if the distance is below the threshold **and** the angle
    falls in the range. If no angle was asked for, the criterion is the distance
    alone (what it used to be), and that is said explicitly in the output.

    The face is given by the SIGN of the dihedral: positive and negative are the
    two faces of the prochiral centre. molechestra does NOT label them pro-R/pro-S
    -that depends on the CIP priorities and on the atom order that was passed-,
    but the RATIO between the two NAC populations is what predicts the
    stereoselectivity.
    """
    n = len(dist)
    if not n:
        return {}
    if ang is not None and len(ang) != n:
        n = min(n, len(ang))
    if face is not None and len(face) < n:
        n = min(n, len(face))

    ok_d = [dist[i] < cutoff for i in range(n)]
    if ang is not None and rng:
        lo, hi = rng
        ok_a = [lo <= ang[i] <= hi for i in range(n)]
    else:
        ok_a = None
    ok = [bool(x) for x in nac_indicator(
        dist[:n], ang[:n] if ang is not None else None, cutoff, rng)]

    out = {
        "n_frames": n,
        "criterion": ("distance + angle" if ok_a is not None
                     else "distance only"),
        "cutoff_dist": cutoff,
        "pct_dist_ok": round(100.0 * sum(ok_d) / n, 2),
        "pct_nac": round(100.0 * sum(ok) / n, 2),
    }
    if ok_a is not None:
        out["angle_range"] = list(rng)
        out["pct_angle_ok"] = round(100.0 * sum(ok_a) / n, 2)
        # how much looking at the distance alone overestimated
        out["distance_only_overestimate"] = round(
            out["pct_dist_ok"] - out["pct_nac"], 2)

    if face is not None:
        pos = sum(1 for i in range(n) if ok[i] and face[i] > 0)
        neg = sum(1 for i in range(n) if ok[i] and face[i] < 0)
        out["nac_positive_face"] = pos
        out["nac_negative_face"] = neg
        out["pct_nac_positive_face"] = round(100.0 * pos / n, 2)
        out["pct_nac_negative_face"] = round(100.0 * neg / n, 2)
        if pos + neg:
            larger, smaller = max(pos, neg), min(pos, neg)
            out["face_ratio"] = (round(larger / smaller, 2) if smaller
                                     else f">{larger}")
            out["face_excess_pct"] = round(
                100.0 * (larger - smaller) / (larger + smaller), 1)
    return out


def _summarise_nac(cfg: AnaCfg, dist_dat: Path, ang_dat: Path,
                 face_dat: Path) -> dict:
    """nac_fractions over the .dat files of one replica, for each reactive
    pair."""
    if not dist_dat.exists():
        return {}
    dists = _series(dist_dat)
    angs = _series(ang_dat) if ang_dat.exists() else {}
    faces = _series(face_dat) if face_dat.exists() else {}
    if not dists:
        return {}
    # with an angle or a face, they are paired in order: cpptraj writes one
    # column per command and the order of the commands is that of cfg.triplets
    # / cfg.faces
    ang_cols = list(angs.values())
    face_cols = list(faces.values())

    out = {}
    for j, (k, v) in enumerate(dists.items()):
        a = ang_cols[j] if j < len(ang_cols) else (
            ang_cols[0] if len(ang_cols) == 1 else None)
        f = face_cols[j] if j < len(face_cols) else (
            face_cols[0] if len(face_cols) == 1 else None)
        r = nac_fractions(v, a, f, cfg.nac_cutoff, cfg.nac_angle)
        if r:
            out[k] = r
    return out


# --------------------------------------------------------------------------- #
# Convergence and uncertainty                                                  #
# --------------------------------------------------------------------------- #
#: raw series that get block averaging within each replica. Not all of them: the
#: RMSF is already an averaged fluctuation and the contacts are cumulative
#: fractions, neither of them is a time series.
BLOCK_SERIES = ("rmsd_bb", "rmsd_lig", "rmsd_site", "rmsd_complex",
                  "radgyr", "dist")


def _frames_per_replica(cfg: AnaCfg) -> list[int]:
    """How many frames were left in each replica, read from the .dat files
    already written.

    It is needed to split the PCA projection -which is computed with ALL the
    replicas concatenated- into the stretch of each one. They are not assumed to
    be equal: one replica may have been cut short."""
    return frames_per_replica(cfg.data, cfg.n_reps)


def frames_per_replica(data: Path, n_reps: int) -> list[int]:
    """`_frames_per_replica` without an AnaCfg: the report (F357) only has the
    data folder and the number of replicas."""
    out = []
    for i in range(1, n_reps + 1):
        n = 0
        for suf in ("rmsd_bb", "dist", "rmsd_complex", "radgyr", "rmsd_lig"):
            s = _series(data / f"rep{i}_{suf}.dat")
            if s:
                n = max(len(v) for v in s.values())
                break
        out.append(n)
    return out


def _observables_across_replicas(res: dict) -> dict[str, dict]:
    """{observable: {rep1: value, ...}} with the comparable scalars."""
    obs: dict[str, dict] = {}

    def note(name, rep, value):
        if value is not None:
            obs.setdefault(name, {})[rep] = value

    # keys of summary.json; convergence._base_observable matches the
    # ' (mean, A)' suffix on them. Old (Spanish) labels: legacy_keys.LABELS
    for rep, data in res.get("replicas", {}).items():
        for block in ("rmsd_bb", "rmsd_complex", "rmsd_lig",
                      "rmsd_site", "radgyr"):
            for k, v in (data.get(block) or {}).items():
                if v:
                    note(f"{k} (mean, A)", rep, v.get("mean"))
        if data.get("rmsf"):
            note("mean RMSF (A)", rep, data["rmsf"].get("mean"))
        for k, v in (data.get("dist") or {}).items():
            if v:
                note(f"{k} (mean, A)", rep, v.get("mean"))
                note(f"{k} (% < threshold)", rep, v.get("pct_below_cutoff"))
        q = (data.get("natcont") or {}).get("q")
        # with --ref first each replica defines ITS OWN native contacts: the Q
        # are not the same observable and are not compared between replicas
        if q and not res.get("natcontacts", {}).get("ref_first_frame"):
            note("native contacts Q (mean)", rep, q.get("mean"))
        for k, v in (data.get("nac") or {}).items():
            note(f"{k} (% NAC)", rep, v.get("pct_nac"))
            note(f"{k} (% angle ok)", rep, v.get("pct_angle_ok"))
    return obs


def _blocks_of_one_replica(cfg: AnaCfg, i: int, done: list[str]) -> dict:
    """block averaging of the raw series of replica i."""
    out = {}
    for suf in BLOCK_SERIES:
        if suf.startswith("rmsd") or suf == "radgyr":
            if "rmsd" not in done:
                continue
        elif suf == "dist" and "dist" not in done:
            continue
        for k, series in _series(cfg.data / f"rep{i}_{suf}.dat").items():
            r = cv.block_analysis(series)
            if r:
                out[k] = r

    if "natcontacts" in done:
        q = q_series(cfg.data / f"rep{i}")
        r = cv.block_analysis(q) if q else None
        if r:
            # key of summary.json, matched by convergence._base_observable
            out["native contacts Q"] = r

    # the %NAC is the observable that matters most and the one that behaves
    # worst: its error is estimated on the 0/1 series of the criterion, scaled
    # to % so that the mean and the error come out in the same units as the
    # table
    if "dist" in done:
        dists = _series(cfg.data / f"rep{i}_dist.dat")
        angs = list(_series(cfg.data / f"rep{i}_angle.dat").values())
        for j, (k, series) in enumerate(dists.items()):
            a = angs[j] if j < len(angs) else (
                angs[0] if len(angs) == 1 else None)
            ind = nac_indicator(series, a, cfg.nac_cutoff, cfg.nac_angle)
            r = cv.block_analysis([100.0 * x for x in ind])
            if not r:
                continue
            events = sum(ind)
            r["frames_nac"] = events
            # n_effective counts independent FRAMES, and with a rare observable
            # that is not the same as data: 5000 frames with 7 hits are 7 data
            # points, however little correlated the frames are with each other
            if 0 < events < 100:
                r["warning"] = (
                    (r.get("warning", "") + " " if r.get("warning") else "")
                    + f"only {events} frames out of {r['n']} meet the "
                      "criterion: n_effective counts independent frames, not "
                      "events. Look at the sem, which does reflect how little "
                      "there is.")
            out[f"{k} (% NAC)"] = r
    return out


def _cosine_content(cfg: AnaCfg, frames: list[int]) -> dict:
    """Cosine content of each PC, PER REPLICA.

    Per replica and not over the whole projection: the cosine content measures
    whether a time series looks like a cosine, and the concatenation of three
    replicas is not a time series (there are artificial jumps at the joins)."""
    proj = _series(cfg.data / "pca_projection.dat")
    if not proj:
        return {}
    modes = list(proj.items())
    total = len(modes[0][1])
    if sum(frames) != total or any(f <= 0 for f in frames):
        LOG.warning(
            "analyze: the PCA projection has %d frames and the replicas add up "
            "to %s: they cannot be split, skipping the cosine content.",
            total, sum(frames))
        return {}

    out: dict[str, dict] = {}
    start = 0
    for i, n in enumerate(frames, 1):
        end = start + n
        rep: dict[str, float] = {}
        for k, (name, series) in enumerate(modes[:cfg.pca_modes], 1):
            c = cv.cosine_content(series[start:end], k)
            if c is not None:
                rep[f"PC{k}"] = round(c, 3)
        if rep:
            out[f"rep{i}"] = rep
        start = end
    return out


def _write_block_curve(cfg: AnaCfg, within: dict) -> None:
    """The block averaging curve to a .dat, so that it can be plotted.

    It is the standard figure to justify an error bar: the sem as a function of
    the block size has to flatten out. If it is still rising at the right-hand
    edge, the sampling is not enough. It does not go into summary.json because
    there are hundreds of points and the json is meant to be read."""
    lines = ["#replica observable block_size n_blocks sem"]
    for rep, obs in within.items():
        for name, r in obs.items():
            for c in r.get("curve", []):
                lines.append(f"{rep} {_sanitise(name)} {c['block_size']} "
                             f"{c['n_blocks']} {c['sem']:.6f}")
    if len(lines) > 1:
        (cfg.data / "block_averaging.dat").write_text(
            "\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _convergence(cfg: AnaCfg, res: dict, done: list[str]) -> dict:
    """C#15: error bars, effective samples and cosine content.

    It is pure post-processing of the .dat files, it does not touch the
    trajectories again, so it is always computed."""
    out: dict = {}

    across = {}
    for name, per_rep in _observables_across_replicas(res).items():
        r = cv.summary_across_replicas(per_rep, n_boot=cfg.n_boot)
        if r:
            across[name] = r
    if across:
        out["across_replicas"] = across
    elif cfg.n_reps < 2:
        out["replicas_warning"] = (
            "a single replica: there is no between-replica error to estimate. "
            "A mean without independent replicas cannot be compared against "
            "another system.")

    within = {}
    for i in range(1, cfg.n_reps + 1):
        b = _blocks_of_one_replica(cfg, i, done)
        if b:
            within[f"rep{i}"] = b
    if within:
        _write_block_curve(cfg, within)
        # the curve goes to the .dat, not to the json
        out["within_replica"] = {
            rep: {k: {kk: vv for kk, vv in r.items() if kk != "curve"}
                  for k, r in obs.items()}
            for rep, obs in within.items()}

    if across:
        out["per_observable"] = cv.per_observable(
            across, out.get("within_replica") or {})
    if across or within:
        out["method"] = dict(cv.UNCERTAINTY_METHOD)

    if "pca" in done:
        cc = _cosine_content(cfg, _frames_per_replica(cfg))
        if cc:
            out["cosine_content"] = cc
    return out


def read_eigenvalues(path: Path) -> list[float]:
    """Eigenvalues of an AMBER eigenvector file (output of diagmatrix).

    Mind the format, because it is easy to read what it is not: the file starts
    with a header line, then the number of coordinates, and then come the
    AVERAGE COORDINATES (7 per line). The eigenvalues only appear from there on,
    each one preceded by a '****' line:

        ****
           1    18.76193        <- index and eigenvalue
           0.01886  0.03554 ... <- the eigenvector
        ****
           2    18.15048
        ...

    Taking the first numbers of the file returns the average coordinates
    (values of ~50, which are angstroms), not eigenvalues."""
    path = legacy(path)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    vals: list[float] = []
    for i, line in enumerate(lines):
        if line.strip() != "****" or i + 1 >= len(lines):
            continue
        parts = lines[i + 1].split()
        if len(parts) != 2:
            continue
        try:
            vals.append(float(parts[1]))
        except ValueError:
            continue
    return vals


def total_variance(path: Path) -> float:
    """Total variance of the set = trace of the covariance matrix.

    It comes from the 'byatom' atomicfluct over the SAME atoms and with the same
    fitting: the trace is the sum of the squared RMSF. It is needed because
    'diagmatrix vecs N' only returns N of the 3*Natom eigenvalues, and
    normalising by the sum of those N would inflate the percentages (with 5
    modes out of 1434 it would give almost 100 % of variance explained, which is
    false)."""
    path = legacy(path)
    if not path.exists():
        return 0.0
    total = 0.0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            total += float(parts[1]) ** 2
        except ValueError:
            continue
    return total


def _summarise_pca(cfg: AnaCfg) -> dict:
    """Eigenvalues -> % of the TOTAL variance each mode explains."""
    vals = read_eigenvalues(cfg.data / "pca_eigenvalues.dat")
    if not vals:
        return {}
    total = total_variance(cfg.data / "pca_variance.dat")
    out: dict = {"eigenvalues": [round(v, 4) for v in vals[:10]],
                 "n_eigenvalues_computed": len(vals)}
    if not total:
        LOG.warning("analyze: could not compute the total variance; the PCA "
                    "eigenvalues are left unnormalised.")
        return out
    out["total_variance"] = round(total, 3)
    modes, cumulative = [], 0.0
    for k, v in enumerate(vals[:max(cfg.pca_modes, 1)], 1):
        frac = 100.0 * v / total
        cumulative += frac
        modes.append({"mode": k, "eigenvalue": round(v, 4),
                      "pct_variance": round(frac, 2),
                      "pct_cumulative": round(cumulative, 2)})
    out["modes"] = modes
    out["pct_covered_by_computed"] = round(
        100.0 * sum(vals) / total, 2)
    return out


def _cluster_noise(path: Path) -> int | None:
    """Frames that ended up in NO cluster, from `clust_*_info.dat`.

    F947 (scientific review of 2026-12-30): DBSCAN and DPeaks label as NOISE
    whatever does not reach the density they need, and those frames are NOT
    in the summary (they come out as cluster -1 in `clust_*.dat`). Measured on
    cpptraj V7.6.2 with 8 frames: the summary showed one cluster with
    `Frac 0.625` and the info file `#Number_of_noise_frames: 3`. Without
    reading this, the report printed fractions adding up to 0.625 under a
    table that with hieragglo/kmeans always added up to 1, and said nothing.

    None = there is no info file (nothing can be said). 0 = there is one and
    it reports no noise, which is the normal case for hieragglo/kmeans."""
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8",
                               errors="replace").splitlines():
        if line.startswith("#Number_of_noise_frames:"):
            try:
                return int(line.split(":", 1)[1])
            except ValueError:
                return None
    return 0


def _summarise_clusters(path: Path) -> list[dict]:
    """clust_*_summary.dat -> population and internal RMSD of each cluster."""
    if not path.exists():
        return []
    _cols, rows = _read_dat(path)
    out = []
    for f in rows:
        if len(f) < 3:
            continue
        out.append({"cluster": int(f[0]), "frames": int(f[1]),
                    "fraction": round(f[2], 4),
                    "avg_dist": round(f[3], 3) if len(f) > 3 else None})
    return out


def _top_contacts(cfg: AnaCfg, path: Path, n: int = 15) -> list[dict]:
    """Most contacted residues, from the resout of nativecontacts.

    The format is '#Res1 #Res2 TotalFrac Contacts'. It is sorted by TotalFrac,
    which is the measure of how much contact there is.

    Mind what TotalFrac means: it is NOT a fraction of time, it is the SUM over
    the atom pairs of the fraction of frames in which each pair is in contact.
    That is why it can be larger than 1 (in 3ZDN it reaches ~19): it mixes how
    much time and how many atoms. 'Contacts' is another thing: how many
    different pairs were in contact at some point.

    The residue numbers are translated into name+number with the topology: a
    table of '480 - 206' says nothing to anybody."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            r1, r2 = int(parts[0]), int(parts[1])
            frac, n_pairs = float(parts[2]), int(parts[3])
        except ValueError:
            continue
        rows.append((r1, r2, frac, n_pairs))
    rows.sort(key=lambda x: x[2], reverse=True)
    # Res1 comes from the first mask (the ligand) and Res2 from the second (the
    # environment): the residue worth reporting is Res2.
    return [{"residue": _res_name(cfg, r2),
             "ligand_residue": _res_name(cfg, r1),
             "frac_total": round(frac, 3),
             "pairs_in_contact": n_pairs}
            for r1, r2, frac, n_pairs in rows[:n]]


def _top_hbonds(path: Path, n: int = 12) -> list[dict]:
    """avgout of hbond -> the bonds with the highest occupancy.

    Columns: '#Acceptor DonorH Donor Frames Frac AvgDist AvgAng'. Two things to
    watch: the ACCEPTOR comes first (not the donor), and 'Frac' is a FRACTION
    from 0 to 1, not a percentage: without multiplying by 100, an occupancy of
    94 % is reported as '0.94 %'."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        try:
            frac = float(parts[4])
            dist = float(parts[5])
            ang = float(parts[6])
        except ValueError:
            continue
        out.append({"acceptor": parts[0], "donor_H": parts[1],
                    "donor": parts[2],
                    "occupancy_pct": round(100.0 * frac, 2),
                    "mean_dist": round(dist, 3),
                    "mean_angle": round(ang, 1)})
    out.sort(key=lambda x: x["occupancy_pct"], reverse=True)
    return out[:n]


# --------------------------------------------------------------------------- #
# Native contacts                                                              #
# --------------------------------------------------------------------------- #
_RE_CONTACT = re.compile(r"^:(\d+)@\S*?_:(\d+)@")


def _read_natives(path: Path) -> list[tuple[int, int, float]]:
    """writecontacts of nativecontacts -> [(res1, res2, frac), ...].

    One line per NATIVE contact (those of the reference), including the ones
    that do not appear in any frame (Frac 0): that is why their count is
    N_native. Format: '#  Contact  Nframes  Frac.  Avg  Stdev', with the contact
    written as ':2@O_:64@N'."""
    path = legacy(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.lstrip().startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        m = _RE_CONTACT.match(parts[1])
        if not m:
            continue
        try:
            frac = float(parts[3])
        except ValueError:
            continue
        out.append((int(m.group(1)), int(m.group(2)), frac))
    return out


def q_series(d: Path) -> list[float]:
    """Q(t) = native(t) / N_native of one replica (d = data/repN)."""
    n = len(_read_natives(Path(f"{d}_natcont_natives.dat")))
    if not n:
        return []
    for k, v in _series(Path(f"{d}_natcont.dat")).items():
        if k.endswith("[native]"):
            return [x / n for x in v]
    return []


def _summarise_natcontacts(cfg: AnaCfg, d: Path, n_pairs: int = 10) -> dict:
    """Q, non-native contacts and the residue pairs that are lost the most.

    Per residue pair, 'retention' = the fraction of frames in contact, averaged
    over the native contacts (atom pairs) of the pair: 1 = the pair is kept as
    in the reference, 0 = it was lost completely."""
    natives = _read_natives(Path(f"{d}_natcont_natives.dat"))
    series = _series(Path(f"{d}_natcont.dat"))
    non_native = next((v for k, v in series.items()
                       if k.endswith("[nonnative]")), [])
    out: dict = {"n_native": len(natives)}
    if non_native:
        out["non_native"] = _stats(non_native)
    if not natives:
        out["warning"] = ("the reference has no contact at all between the "
                        "groups with that cut-off: Q is not defined. Check "
                        "--nc-groups and --nc-distance.")
        return out
    out["q"] = _stats(q_series(d))
    per_pair: dict[tuple[int, int], list[float]] = {}
    for r1, r2, frac in natives:
        per_pair.setdefault((r1, r2), []).append(frac)
    rows = sorted(((sum(v) / len(v), len(v), r1, r2)
                   for (r1, r2), v in per_pair.items()),
                  key=lambda x: (x[0], -x[1]))
    out["n_residue_pairs"] = len(per_pair)
    out["pairs"] = [{"res1": _res_name(cfg, r1), "res2": _res_name(cfg, r2),
                     "retention": round(ret, 3), "native_contacts": n}
                    for ret, n, r1, r2 in rows[:n_pairs]]
    return out
