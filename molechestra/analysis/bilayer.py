"""F567: has the area of the bilayer stopped moving?

F546 measured, on two real runs of 1AFO in an asymmetric bilayer, the xy area
still falling through the whole production (-459 and -138 A^2/ns), and nothing
in molechestra said so. This module reads the box of every frame (`cell_lengths`
of the NetCDF trajectories, pure Python, no netCDF4) of the bilayer
equilibration stage (F566) and of the production, and judges whether the xy
area reached a plateau.

Criterion of the literature (cited, not ours): LiveCoMS best practices for
lipid membranes, Smith, Klauda & Sodt 2019, doi 10.33011/livecoms.1.1.5966,
sec. 3.3.2: "A typical first order method to determine equilibration is to
track surface area per lipid as a function of time and verify that this has
reached equilibrium via block averages and autocorrelation analysis", citing
Venable, Brown & Pastor 2015, doi 10.1016/j.chemphyslip.2015.07.014.

The DECISION RULE is molechestra's own: no numerical threshold of drift is
published (ANALISIS F546, bibliography block). It is a two-sample comparison
whose error bars already carry the autocorrelation:

* the window is split into two halves of equal length;
* the noise is the residual around the least-squares line of the window
  (so a drift does not inflate its own error bar); its statistical
  inefficiency g = 2 tau_int comes from the autocorrelation function
  (Sokal's automatic window), and each half has n/2/g independent samples;
* d = mean(second) - mean(first), sigma_d = s_res sqrt(2 g / (n/2));
* |d| > t * sigma_d -> DRIFT, with t the 95 % two-sided Student quantile at
  2 n_eff - 2 degrees of freedom (never below PLATEAU_Z = 2, its normal
  limit); |d| <= t * sigma_d with at least MIN_EFFECTIVE independent samples
  per half -> PLATEAU; anything else -> UNDETERMINED (a correlation time
  too long for the window: it cannot be told);
* the block averaging of each half (`convergence.block_analysis`, Flyvbjerg
  & Petersen 1989) is reported next to it, as the criterion asks.

The rates of the rule were measured on synthetic AR(1) series
(tests/test_f567_bilayer_plateau.py, table in ANALISIS F567), not assumed. The least-squares slope of the window is reported too (A^2/ns and
%/ns, the number F546 quoted), but the verdict does not depend on it.

Windows: for the bilayer equilibration, its SECOND half (the question is
whether it ended on a plateau, not whether it started on one); for the
production, all of it (the question is whether the data that is averaged is
stationary). Lipids per leaflet: the head of each phospholipid (P31, the atom
every Lipid21 head residue has) and the O1 of each sterol, assigned by the
sign of z relative to the centre of the bilayer (the circular mean of the
lipid atoms along z, so a bilayer that straddles the face of the box is still
split right).
"""
from __future__ import annotations

import logging
import math
import re
import struct
from pathlib import Path

from .. import convergence as cv

LOG = logging.getLogger("molechestra")

#: the quantile of the decision rule (molechestra's own, see the module doc)
PLATEAU_Z = 2.0
#: fewer independent samples per half than this and no plateau is claimed:
#: the same 10 below which convergence.block_analysis already warns that an
#: observable "has fewer than 10 independent samples" (molechestra's own, F139)
MIN_EFFECTIVE = 10
#: window constant of the automatic window of the integrated autocorrelation
#: time (Sokal 1997; c = 5 is the default of emcee's `integrated_time`, which
#: implements it). molechestra's choice, declared: not a physical parameter.
SOKAL_C = 5.0

CRITERION_SOURCE = (
    "LiveCoMS best practices for lipid membranes (Smith, Klauda & Sodt 2019, "
    "doi 10.33011/livecoms.1.1.5966, sec. 3.3.2): track the area per lipid "
    "against time and verify equilibrium with block averages and "
    "autocorrelation analysis (Venable, Brown & Pastor 2015, doi "
    "10.1016/j.chemphyslip.2015.07.014)")

RULE = (
    "molechestra's own rule (no published threshold of drift exists): the window "
    "is split in two halves; the error of their difference comes from the "
    "noise around the linear trend and its integrated autocorrelation time; "
    "DRIFT if the difference exceeds the 95 % two-sided Student quantile "
    f"(>= {PLATEAU_Z:g}) times that error, PLATEAU if it does not and each "
    f"half has >= {MIN_EFFECTIVE} independent samples, UNDETERMINED "
    "otherwise")

#: what the rule costs, MEASURED (ANALISIS F567: synthetic AR(1) series, 400
#: per case, n = 125/250, phi 0.5-0.9): a stationary series is called drift in
#: 6-18 % of the windows; with several windows (replicas x 2) one false alarm
#: is likely, so the report gives how many windows drift, not one verdict only
FALSE_ALARM = ("A stationary series is called drift in 6-18 % of the windows "
               "(false alarm measured on synthetic series, ANALISIS F567).")

#: head atom of each phospholipid (every Lipid21 head residue has one P31:
#: PC, PE, PS, PGR, PGS, PH-, SPM in lipid21.lib of AmberTools 26) and of each
#: sterol (CHL: O1, the hydroxyl). PH- and the lipid_ext heads are not in
#: membrane.lipid_residues(): they are not counted, and `uncounted_heads`
#: reports them
PHOSPHOLIPID_HEAD = "P31"
STEROL_HEAD = "O1"

_NC_TYPES = {1: ("b", 1), 2: ("c", 1), 3: ("h", 2), 4: ("i", 4),
             5: ("f", 4), 6: ("d", 8)}

#: worst first
_ORDER = {"drift": 0, "undetermined": 1, "plateau": 2}


# --------------------------------------------------------------------------- #
# reading the box of every frame                                               #
# --------------------------------------------------------------------------- #
def read_box_series(nc: Path) -> tuple[list[float], list[tuple]]:
    """(time in ps, (a, b, c) in A) of every COMPLETE frame of an Amber
    NetCDF trajectory. Record variables of NetCDF classic are interleaved
    frame by frame, so only `time` and `cell_lengths` of each record are
    read, whatever the size of the file."""
    from ..restart import netcdf_header
    nc = Path(nc)
    head = netcdf_header(nc)
    if not head:
        raise ValueError(f"{nc} is not a NetCDF classic file")
    vs = head["vars"]
    if "cell_lengths" not in vs or "time" not in vs:
        raise ValueError(f"{nc} has no time/cell_lengths: not a periodic "
                         "Amber trajectory")
    rec_dim = next((n for n, s in head["dims"].items() if s == 0), None)
    rec = [v for v in vs.values() if v["dims"] and v["dims"][0] == rec_dim]
    recsize = sum(v["size"] for v in rec)
    if len(rec) == 1:                 # the one case without padding
        recsize = rec[0]["size"]
    first = min(v["begin"] for v in rec)
    size = nc.stat().st_size
    with open(nc, "rb") as fh:
        fh.seek(4)
        (numrecs,) = struct.unpack(">I", fh.read(4))
    whole = max(0, (size - first) // recsize) if recsize else 0
    # a file still being written (or cut) may declare more than it has
    n = whole if numrecs == 0xFFFFFFFF else min(numrecs, whole)
    t_var, b_var = vs["time"], vs["cell_lengths"]
    tc, tw = _NC_TYPES[t_var["type"]]
    bc, bw = _NC_TYPES[b_var["type"]]
    times, boxes = [], []
    with open(nc, "rb") as fh:
        for i in range(n):
            fh.seek(t_var["begin"] + i * recsize)
            (t,) = struct.unpack(f">{tc}", fh.read(tw))
            fh.seek(b_var["begin"] + i * recsize)
            box = struct.unpack(f">3{bc}", fh.read(3 * bw))
            times.append(float(t))
            boxes.append(tuple(float(x) for x in box))
    return times, boxes


def stage_files(repdir: Path, stage: str) -> list[Path]:
    """The trajectory of an eq stage: `<stage>.nc`, or its restart stretches
    (F536: `<stage>.t01.nc`, `<stage>.t02.nc`, ...) in order."""
    repdir = Path(repdir)
    parts = sorted(repdir.glob(f"{stage}.t[0-9][0-9].nc"),
                   key=lambda p: int(re.search(r"\.t(\d+)\.nc$", p.name)
                                     .group(1)))
    if parts:
        return parts
    one = repdir / f"{stage}.nc"
    return [one] if one.is_file() else []


def series(files: list[Path]) -> tuple[list[float], list[float]]:
    """(time ps, xy area A^2) of several trajectories in order. A stretch
    that restarts from the restart of the one before repeats the frames
    written after that restart: the earlier copies are dropped (every frame
    of a file at or after the first time of the next file goes)."""
    per = [read_box_series(f) for f in files]
    t_all: list[float] = []
    a_all: list[float] = []
    for k, (t, b) in enumerate(per):
        nxt = next((pp[0][0] for pp in per[k + 1:] if pp[0]), None)
        for ti, bi in zip(t, b):
            if nxt is not None and ti >= nxt - 1e-6:
                break
            if t_all and ti <= t_all[-1] + 1e-6:
                continue
            t_all.append(ti)
            a_all.append(bi[0] * bi[1])
    return t_all, a_all


# --------------------------------------------------------------------------- #
# the rule                                                                     #
# --------------------------------------------------------------------------- #
def _slope(t_ns: list[float], v: list[float]) -> float | None:
    n = len(t_ns)
    if n < 2:
        return None
    mt, mv = sum(t_ns) / n, sum(v) / n
    sxx = sum((x - mt) ** 2 for x in t_ns)
    if sxx == 0:
        return None
    return sum((x - mt) * (y - mv) for x, y in zip(t_ns, v)) / sxx


def plateau(times_ps: list[float], values: list[float]) -> dict:
    """The verdict of the two-halves rule on ONE window (see the module)."""
    n = len(values)
    out: dict = {"n": n, "rule": RULE, "z_threshold": PLATEAU_Z}
    if n:
        out["window_ps"] = [round(times_ps[0], 3), round(times_ps[-1], 3)]
    t_ns = [t / 1000.0 for t in times_ps]
    s = _slope(t_ns, values)
    if s is not None:
        mean = sum(values) / n
        out["slope_A2_per_ns"] = round(s, 2)
        out["slope_pct_per_ns"] = round(100.0 * s / mean, 3) if mean else None
    half = n // 2
    if half < cv.MIN_BLOCKS:
        out.update(verdict="undetermined",
                   reason=f"{n} frames: fewer than {cv.MIN_BLOCKS} per half, "
                          "the error of a half cannot be estimated")
        return out
    a_vals, b_vals = values[:half], values[n - half:]
    ma, mb = sum(a_vals) / half, sum(b_vals) / half
    d = mb - ma
    # the noise around the trend: residuals of the least-squares line, so a
    # drift does not inflate its own error bar
    resid = _detrended(t_ns, values)
    g, tau = statistical_inefficiency(resid)
    s_res = math.sqrt(sum(r * r for r in resid) / max(1, n - 2))
    sig = s_res * math.sqrt(g / half) * math.sqrt(2.0)
    n_eff = half / g
    # block averaging of each half, reported (the criterion of LiveCoMS asks
    # for block averages AND autocorrelation)
    ba, bb = cv.block_analysis(a_vals), cv.block_analysis(b_vals)
    out["first_half"] = {"mean": round(ma, 3), "sem": ba.get("sem"),
                         "plateau": ba.get("plateau")}
    out["second_half"] = {"mean": round(mb, 3), "sem": bb.get("sem"),
                          "plateau": bb.get("plateau")}
    out["difference"] = round(d, 3)
    out["sigma"] = round(sig, 3)
    out["g"] = round(g, 2)
    out["tau_int_frames"] = round(tau, 2)
    out["n_effective_per_half"] = round(n_eff, 1)
    out["z"] = round(d / sig, 2) if sig else (0.0 if d == 0 else math.inf)
    # small samples: Student's t at 95 % two-sided with the effective
    # degrees of freedom of the two halves (2 n_eff - 2); PLATEAU_Z is its
    # large-sample limit
    df = max(1, int(round(2.0 * n_eff)) - 2)
    thr = max(PLATEAU_Z, cv.t_critical(df))
    out["threshold"] = round(thr, 3)
    if (sig == 0 and d != 0) or (sig and abs(d) > thr * sig):
        out["verdict"] = "drift"
        out["reason"] = (f"the two halves differ by {d:+.1f} A^2, "
                         f"{abs(out['z']):.1f} times their error")
    elif n_eff >= MIN_EFFECTIVE:
        out["verdict"] = "plateau"
        out["reason"] = (f"the two halves differ by {d:+.1f} A^2, within "
                         f"{thr:.2f} times their error ({sig:.1f})")
    else:
        out["verdict"] = "undetermined"
        out["reason"] = (f"the halves agree, but each has only {n_eff:.1f} "
                         f"independent samples (fewer than {MIN_EFFECTIVE}): "
                         "the window is too short for its correlation time "
                         "to prove a plateau")
    return out


def _detrended(t: list[float], v: list[float]) -> list[float]:
    s = _slope(t, v) or 0.0
    mt, mv = sum(t) / len(t), sum(v) / len(v)
    return [y - (mv + s * (x - mt)) for x, y in zip(t, v)]


def statistical_inefficiency(x: list[float]) -> tuple[float, float]:
    """(g = 2 tau_int, tau_int in frames) of a series, from its
    autocorrelation function with Sokal's automatic window (sum up to the
    first lag M >= SOKAL_C * tau_int(M); Sokal 1997, "Monte Carlo methods in
    statistical mechanics", in Functional Integration, NATO ASI Series B 361,
    pp. 131-192, sec. 3). g >= 1."""
    n = len(x)
    if n < 3:
        return 1.0, 0.5
    m = sum(x) / n
    y = [v - m for v in x]
    c0 = sum(v * v for v in y) / n
    if c0 == 0:
        return 1.0, 0.5
    tau = 0.5
    for k in range(1, n // 2):
        rho = sum(y[i] * y[i + k] for i in range(n - k)) / (n * c0)
        tau += rho
        if k >= SOKAL_C * tau:
            break
    tau = max(tau, 0.5)
    return max(2.0 * tau, 1.0), tau


# --------------------------------------------------------------------------- #
# lipids per leaflet                                                           #
# --------------------------------------------------------------------------- #
def head_atoms(names: list[str], resnames: list[str], lipids) -> list[int]:
    """Indices of the head atom of every lipid MOLECULE: the P31 of each
    phospholipid head residue and the O1 of each sterol residue. Lipid21 is
    modular (a POPC is PC + PA + OL, F392): only the head residue carries
    P31, so a molecule is counted once."""
    from ..membrane import STEROLS
    lipids = {x.upper() for x in lipids}
    out = []
    for i, (nm, rn) in enumerate(zip(names, resnames)):
        rn, nm = rn.strip().upper(), nm.strip().upper()
        if rn not in lipids and rn not in STEROLS:
            continue
        if rn in STEROLS:
            if nm == STEROL_HEAD:
                out.append(i)
        elif nm == PHOSPHOLIPID_HEAD:
            out.append(i)
    return out


def uncounted_heads(names: list[str], resnames: list[str],
                    lipids) -> list[str]:
    """Residues with a phosphate head atom (P31) that `head_atoms` does NOT
    count because they are not in `lipids` (heads of the lipid_ext extension,
    or PH-, which `membrane.lipid_residues()` does not list). Their molecules
    are missing from the leaflet counts, so the area per molecule of their
    leaflet comes out too large."""
    from ..membrane import STEROLS
    lipids = {x.strip().upper() for x in lipids} | set(STEROLS)
    return sorted({rn.strip().upper() for nm, rn in zip(names, resnames)
                   if nm.strip().upper() == PHOSPHOLIPID_HEAD
                   and rn.strip().upper() not in lipids})


def _centre(zs: list[float], c: float) -> float:
    """Circular mean along z (period c): the centre of a slab that may
    straddle the face of the box."""
    s = sum(math.sin(2 * math.pi * z / c) for z in zs)
    co = sum(math.cos(2 * math.pi * z / c) for z in zs)
    ang = math.atan2(s, co)
    return (ang / (2 * math.pi) * c) % c


def leaflet_counts(head_z: list[float], lipid_z: list[float],
                   c: float) -> tuple[int, int]:
    """(upper, lower): heads above / below the centre of the bilayer, by the
    sign of the minimum-image z distance to it."""
    mid = _centre(lipid_z, c)
    up = low = 0
    for z in head_z:
        dz = (z - mid) - c * round((z - mid) / c)
        if dz > 0:
            up += 1
        else:
            low += 1
    return up, low


def count_from_restart(prmtop: Path, rst: Path) -> dict | None:
    """Lipid molecules per leaflet in a restart (full system)."""
    from .. import prmtop as prmtop_io
    from .. import restart
    from ..membrane import lipid_residues
    try:
        names = prmtop_io.field(prmtop, "ATOM_NAME")
        labels = prmtop_io.residue_labels(prmtop)
        ptrs = prmtop_io.residue_pointers(prmtop)
        r = restart.read(rst)
    except Exception as e:                            # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    if not r.box or r.truncated or r.natom != len(names):
        return {"error": f"{rst.name} has no box, is truncated or does not "
                         f"have the {len(names)} atoms of the prmtop"}
    resn = []
    bounds = list(ptrs) + [len(names) + 1]
    for k, lab in enumerate(labels):
        resn += [lab] * (bounds[k + 1] - bounds[k])
    lipids = set(lipid_residues())
    heads = head_atoms(names, resn, lipids)
    lip_z = [r.coords[3 * i + 2] for i, rn in enumerate(resn)
             if rn.strip().upper() in lipids]
    if not heads or not lip_z:
        return {"error": "no lipid head atoms found in the prmtop"}
    up, low = leaflet_counts([r.coords[3 * i + 2] for i in heads], lip_z,
                             float(r.box[2]))
    return {"upper": up, "lower": low, "restart": rst.name,
            "uncounted": uncounted_heads(names, resn, lipids)}


# --------------------------------------------------------------------------- #
# the check                                                                    #
# --------------------------------------------------------------------------- #
def _prmtop_is_bilayer(prmtop: Path) -> bool:
    from .. import membrane
    try:
        return membrane.is_bilayer(membrane.lipid_codes_in_prmtop(prmtop))
    except (OSError, ValueError) as e:
        LOG.warning("analyze: could not read the residues of %s to tell "
                    "whether it is a bilayer (%s): the area check of F567 "
                    "is skipped", Path(prmtop).name, e)
        return False


def _md_extra(work: Path) -> dict:
    import json
    st = Path(work) / "state.json"
    if not st.is_file():
        return {}
    data = json.loads(st.read_text(encoding="utf-8"))
    return ((data.get("stages") or {}).get("md-inputs") or {}).get(
        "extra") or {}


def _write_dat(path: Path, t_ps, area, counts) -> None:
    up = (counts or {}).get("upper")
    low = (counts or {}).get("lower")
    t0 = t_ps[0] if t_ps else 0.0
    lines = ["# F567: xy area of the box and area per molecule of each "
             "leaflet (box xy / molecules; the protein cross-section is "
             "included)",
             f"# molecules per leaflet: upper {up}, lower {low}",
             "# time_ns_from_start  area_xy_A2  A_per_molecule_upper  "
             "A_per_molecule_lower"]
    for t, a in zip(t_ps, area):
        lines.append(f"{(t - t0) / 1000.0:.4f} {a:.2f} "
                     f"{a / up if up else float('nan'):.3f} "
                     f"{a / low if low else float('nan'):.3f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8",
                    newline="\n")


def _per_leaflet(res: dict, area: list[float], counts: dict | None) -> None:
    """Mean area per molecule of each leaflet over the second half of the
    window (with the block error of that half)."""
    if not counts or "upper" not in counts or not area:
        return
    sh = res.get("second_half")
    if not sh:
        return
    for side in ("upper", "lower"):
        nmol = counts[side]
        if nmol:
            res[f"area_per_molecule_{side}"] = {
                "mean": round(sh["mean"] / nmol, 2),
                "sem": round(sh["sem"] / nmol, 3), "molecules": nmol}


def check_work(work: Path, *, prmtop: Path | None, trajs: list,
               data_dir: Path | None = None) -> dict | None:
    """The check of a work dir; None if it is not a bilayer.

    `trajs`: the production trajectories of each replica (AnaCfg.trajs),
    `prmtop`: for the lipids per leaflet (None: only the xy area)."""
    work = Path(work)
    extra = _md_extra(work)
    if "membrane" not in extra:
        # F605: no md-inputs record here (a 'continue --rst' segment, an
        # exported run converted to .nc, trajectories from anywhere): the
        # topology decides, with the rule of 'continue' (F482).
        if prmtop is None or not _prmtop_is_bilayer(Path(prmtop)):
            return None
        stage = None
        note = ("there is no md-inputs record in this folder (a 'continue "
                "--prmtop/--rst' segment, an export, or trajectories from "
                "elsewhere), so molechestra did not run the equilibration of this "
                "bilayer: only the production is checked")
    elif not extra.get("membrane"):
        return None
    else:
        stage = extra.get("membrane_eq_stage")
        note = None
        if not stage:
            n = len(extra.get("eq_stages") or [])
            stage = f"eq{n}" if n else None
            note = ("md-inputs ran without the bilayer equilibration stage "
                    "(F566: before it, or --membrane-eq-ns 0); the last eq "
                    "stage is checked instead")
    if note:
        LOG.warning("analyze: bilayer area check (F567): %s.", note)
    res: dict = {"finding": "F567", "criterion": CRITERION_SOURCE,
                 "rule": RULE, "stage": stage, "note": note, "replicas": {}}
    reps = sorted((p for p in work.glob("rep*") if p.is_dir()),
                  key=lambda p: int(re.sub(r"\D", "", p.name) or 0))
    prod_by_rep = {}
    for group in trajs or []:
        if group:
            prod_by_rep[Path(group[0]).parent.name] = [Path(x) for x in group]
    if data_dir is not None:
        Path(data_dir).mkdir(parents=True, exist_ok=True)
    for rep in reps:
        row: dict = {}
        counts = None
        if prmtop is not None and stage and (rep / f"{stage}.rst").is_file():
            counts = count_from_restart(Path(prmtop), rep / f"{stage}.rst")
        row["leaflets"] = counts
        files = stage_files(rep, stage) if stage else []
        if files:
            try:
                t, a = series(files)
            except (OSError, ValueError, struct.error) as e:
                row["equilibration"] = {"verdict": "undetermined",
                                        "reason": f"unreadable: {e}"}
            else:
                h = len(t) // 2
                r = plateau(t[h:], a[h:])
                r["window"] = f"second half of {stage}"
                r["frames_in_stage"] = len(t)
                _per_leaflet(r, a[h:], counts)
                row["equilibration"] = r
                if data_dir is not None and t:
                    _write_dat(Path(data_dir) / f"bilayer_area_{rep.name}_"
                               f"{stage}.dat", t, a, counts)
        prod = [f for f in prod_by_rep.get(rep.name, []) if f.is_file()]
        if prod:
            try:
                t, a = series(prod)
            except (OSError, ValueError, struct.error) as e:
                row["production"] = {"verdict": "undetermined",
                                     "reason": f"unreadable: {e}"}
            else:
                r = plateau(t, a)
                r["window"] = "whole production"
                _per_leaflet(r, a, counts)
                row["production"] = r
                if data_dir is not None and t:
                    _write_dat(Path(data_dir) / f"bilayer_area_{rep.name}_"
                               "production.dat", t, a, counts)
        if row.get("equilibration") or row.get("production"):
            res["replicas"][rep.name] = row
    verdicts = [w["verdict"] for row in res["replicas"].values()
                for k, w in row.items()
                if k in ("equilibration", "production") and w]
    res["verdict"] = (min(verdicts, key=_ORDER.get) if verdicts
                      else "undetermined")
    res["windows"] = len(verdicts)
    res["windows_drift"] = verdicts.count("drift")
    res["windows_plateau"] = verdicts.count("plateau")
    unc = sorted({x for row in res["replicas"].values()
                  for x in ((row.get("leaflets") or {}).get("uncounted")
                            or [])})
    if unc:
        res["uncounted_heads"] = unc
        LOG.warning("analyze: WARNING the lipid heads of %s (P31, not in "
                    "lipid21.lib) are NOT in the leaflet counts: the area "
                    "per molecule of their leaflet is too large",
                    ",".join(unc))
    if not verdicts:
        res["reason"] = "no trajectory of the bilayer equilibration or of " \
                        "the production was found"
    log(res)
    return res


def log(res: dict | None) -> None:
    if not res:
        return
    for rep, row in res["replicas"].items():
        for key in ("equilibration", "production"):
            w = row.get(key)
            if not w:
                continue
            slope = w.get("slope_A2_per_ns")
            txt = (f"bilayer area ({rep}, {w.get('window', key)}): "
                   f"{w['verdict'].upper()} - {w.get('reason', '')}"
                   + (f"; slope {slope:+.1f} A^2/ns "
                      f"({w.get('slope_pct_per_ns'):+.2f} %/ns)"
                      if slope is not None
                      and w.get("slope_pct_per_ns") is not None else ""))
            if w["verdict"] == "plateau":
                LOG.info("analyze: %s", txt)
            else:
                LOG.warning(
                    "analyze: WARNING %s. The xy area has NO demonstrated "
                    "plateau in this window, so an area per lipid (or "
                    "anything that depends on the bilayer being "
                    "equilibrated) from it cannot be taken as an equilibrium "
                    "value. Look at the series (data/bilayer_area_*.dat); "
                    "if it still trends, a longer --membrane-eq-ns or "
                    "discarding this stretch. %s Criterion: %s. Rule: %s.",
                    txt, FALSE_ALARM, CRITERION_SOURCE, RULE)


def report_lines(res: dict | None) -> list[str]:
    """The block of SUMMARY.md."""
    if not res:
        return []
    L = ["## Bilayer area: plateau check (F567)", ""]
    v = res.get("verdict")
    if v == "plateau":
        L.append("The xy area of the box reached a **plateau** in every "
                 "window checked.")
    elif v == "drift":
        L.append(f"**WARNING: no plateau.** The two halves of the xy area "
                 f"differ beyond molechestra's threshold in "
                 f"{res.get('windows_drift', '?')} of "
                 f"{res.get('windows', '?')} window(s): areas per lipid from "
                 f"those windows cannot be taken as equilibrium values. "
                 f"{FALSE_ALARM} One drifting window among several is "
                 f"therefore not proof on its own: look at the slope and at "
                 f"the series (data/bilayer_area_*.dat).")
    else:
        L.append("**WARNING: no plateau could be demonstrated** (too few "
                 "frames, or a correlation time as long as the window).")
    L.append("")
    if res.get("note"):
        L += [f"Note: {res['note']}.", ""]
    if res.get("uncounted_heads"):
        L += [f"Note: the heads of {', '.join(res['uncounted_heads'])} (P31, "
              f"not in lipid21.lib) are NOT counted in any leaflet: the area "
              f"per molecule of their leaflet is too large.", ""]
    L += ["Limitation: with periodic boundaries both leaflets share the xy "
          "of the box, so the area per molecule of a leaflet is the box area "
          "over its number of molecules; it carries no information of its "
          "own, and a plateau of the total area does not rule out a "
          "differential stress between the leaflets of an asymmetric "
          "bilayer.", ""]
    L += [f"- Criterion: {res['criterion']}.",
          f"- Decision rule: {res['rule']}.", ""]
    L += ["| replica | window | frames | verdict | halves (A^2) | z | "
          "slope (A^2/ns, %/ns) | A/molecule upper | A/molecule lower |",
          "|---|---|---|---|---|---|---|---|---|"]
    for rep, row in res["replicas"].items():
        for key in ("equilibration", "production"):
            w = row.get(key)
            if not w:
                continue
            a, b = w.get("first_half"), w.get("second_half")
            halves = (f"{a['mean']:.0f} +- {a['sem']:.0f} -> "
                      f"{b['mean']:.0f} +- {b['sem']:.0f}" if a and b else "")
            sl = (f"{w['slope_A2_per_ns']:+.1f}, "
                  f"{w.get('slope_pct_per_ns') or 0:+.2f}"
                  if w.get("slope_A2_per_ns") is not None else "")

            def apm(side):
                x = w.get(f"area_per_molecule_{side}")
                return (f"{x['mean']:.1f} +- {x['sem']:.1f} "
                        f"({x['molecules']})" if x else "")
            L.append(f"| {rep} | {w.get('window', key)} | {w.get('n', '')} | "
                     f"{w['verdict']} | {halves} | {w.get('z', '')} | {sl} | "
                     f"{apm('upper')} | {apm('lower')} |")
    L.append("")
    L.append("Series (time, xy area, area per molecule per leaflet) in "
             "`data/bilayer_area_rep*_*.dat`. The area per molecule is box "
             "xy / molecules of the leaflet, so it includes the protein "
             "cross-section (an upper bound of the area per lipid).")
    L.append("")
    return L
