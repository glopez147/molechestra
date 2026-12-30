#!/usr/bin/env python
"""Physical validation of the integrator, the thermostat/barostat and HMR for molechestra.

Runs in the separate `physval` env (physical_validation 1.0.5, pymbar 4, scipy).

Subcommands (the old Spanish names `estimar`/`analizar` and `--descartar-ps` are kept as aliases)
  estimate --ens NVT|NPT --mdout X.out [--discard-ps 1000]
           prints 'T2=<K>' at the end (T1 + dT from ensemble.estimate_interval)
  analyse  --dir <fisica_integrador>  -> writes <dir>/RESUMEN.txt

Sources of the methods (not of thresholds):
  - Merz & Shirts, PLoS One 13:e0202764 (2018); Merz et al., JOSS 7:3981 (2022):
    fluctuation of the constant of motion ~ dt^2 (integrator.convergence),
    kinetic energy distribution (kinetic_energy.distribution) and ensemble test
    with two temperatures (ensemble.check).
  - Braun et al., LiveCoMS 1:5957 (2019): check dt with NVE / energy conservation.
  - Hopkins et al., JCTC 11:1864 (2015): HMR 4 fs vs 2 fs.
kB = 8.31441e-3 kJ/mol/K: the value pmemd 26 uses (gbl_constants.F90:26,
dynamics.F90:994, barostats.F90:454), so that T(EKtot) and the test use the same constant.
"""
import argparse
import contextlib
import glob
import io
import itertools
import os
import re
import sys

import numpy as np
from scipy import stats

KB_KJ = 8.31441e-3            # kJ/mol/K (pmemd26 gbl_constants.F90:26)
KCAL = 4.184                  # kJ/kcal (pmemd26 dynamics.F90:994)
KB = KB_KJ / KCAL             # kcal/mol/K

_KV = re.compile(r"([A-Za-z][\w()\-.]*)\s*=\s*(-?\d+\.?\d*(?:[eE][-+]?\d+)?)")


def read_mdout(path):
    """Series of the NSTEP blocks of a pmemd mdout (stops at the averages)."""
    rows, block = [], None
    with open(path) as f:
        for ln in f:
            if "A V E R A G E S" in ln or "F L U C T U A T I O N S" in ln:
                break
            if ln.lstrip().startswith("NSTEP"):
                if block:
                    rows.append(block)
                block = {}
            if block is not None:
                if ln.strip().startswith("---") and block:
                    rows.append(block)
                    block = None
                    continue
                for k, v in _KV.findall(ln):
                    block[k] = float(v)
    if block:
        rows.append(block)
    keys = set.intersection(*(set(b) for b in rows)) if rows else set()
    return {k: np.array([b[k] for b in rows]) for k in keys}


def ndof_of(d):
    """Degrees of freedom the engine uses: TEMP = 2 EKtot / (ndf kB)."""
    m = d["TEMP(K)"] > 1
    return float(np.median(2 * d["EKtot"][m] / (KB * d["TEMP(K)"][m])))


def units():
    import physical_validation as pv
    # factors to GROMACS units (kJ/mol, nm, nm^3, K, bar, ps)
    return pv.data.UnitData(kb=KB, energy_conversion=KCAL, length_conversion=0.1,
                            volume_conversion=1e-3, temperature_conversion=1.0,
                            pressure_conversion=1.0, time_conversion=1.0,
                            energy_str="kcal/mol", length_str="A", volume_str="A^3",
                            temperature_str="K", pressure_str="bar", time_str="ps")


def trim(d, discard_ps):
    t = d["TIME(PS)"]
    m = t >= t[0] + discard_ps
    return {k: v[m] for k, v in d.items()}


def sim_ens(d, ens, T, natoms, pres=1.0):
    """SimulationData of an NVT or NPT run (pres0 = 1 bar, the pmemd default)."""
    import physical_validation as pv
    ndf = ndof_of(d)
    system = pv.data.SystemData(natoms=natoms, nconstraints=3 * natoms - ndf,
                                ndof_reduction_tra=0, ndof_reduction_rot=0)
    if ens == "NVT":
        vol = float(np.mean(d["VOLUME"])) if "VOLUME" in d else 1.0  # ntb=1: pmemd does not print VOLUME; physval only compares it between the two NVT runs
        e = pv.data.EnsembleData("NVT", natoms=natoms, volume=vol,
                                 temperature=T)
        obs = pv.data.ObservableData(kinetic_energy=d["EKtot"], potential_energy=d["EPtot"],
                                     total_energy=d["Etot"])
    else:
        e = pv.data.EnsembleData("NPT", natoms=natoms, pressure=pres, temperature=T)
        obs = pv.data.ObservableData(kinetic_energy=d["EKtot"], potential_energy=d["EPtot"],
                                     total_energy=d["Etot"], volume=d["VOLUME"])
    return pv.data.SimulationData(units=units(), ensemble=e, system=system,
                                  observables=obs), ndf


def natoms_of(mdout):
    with open(mdout) as f:
        for ln in f:
            m = re.search(r"NATOM\s*=\s*(\d+)", ln)
            if m:
                return int(m.group(1))
    raise SystemExit(f"no NATOM in {mdout}")


def temp0_of(mdout):
    with open(mdout) as f:
        for ln in f:
            m = re.search(r"temp0\s*=\s*([\d.]+)", ln)
            if m:
                return float(m.group(1))
    raise SystemExit(f"no temp0 in {mdout}")


def cmd_estimate(a):
    import physical_validation as pv
    d = trim(read_mdout(a.mdout), a.discard_ps)
    T1 = temp0_of(a.mdout)
    sim, ndf = sim_ens(d, a.ens, T1, natoms_of(a.mdout))
    iv = pv.ensemble.estimate_interval(sim, verbosity=2)
    print("intervals:", iv, "ndf:", ndf, "n samples:", len(d["EPtot"]))
    print(f"T2={T1 + iv['dT']:.2f}")


# ------------------------------------------------------------------ analysis --
def stat_ineff(x):
    from pymbar import timeseries
    try:
        return max(1.0, float(timeseries.statistical_inefficiency(np.asarray(x))))
    except Exception:  # noqa: BLE001 - no estimate, nan is reported
        return float("nan")


def drift(t_ps, e, ndf, T):
    """Linear slope of Etot (kcal/mol/ns) with its SE corrected for correlation."""
    t = t_ps / 1000.0
    p = np.polyfit(t, e, 1)
    res = e - np.polyval(p, t)
    g = stat_ineff(res)
    n_ef = len(e) / g
    se = np.sqrt(np.sum(res ** 2) / (len(e) - 2) / np.sum((t - t.mean()) ** 2)) * np.sqrt(g)
    kt = KB * T
    return p[0], se, p[0] / (ndf * kt), se / (ndf * kt), float(np.std(res)), float(np.std(e)), n_ef


def capture(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            r = fn(*a, **k)
        except Exception as ex:  # noqa: BLE001 - reported in the summary
            r = f"ERROR: {type(ex).__name__}: {ex}"
    return r, buf.getvalue()


def section_nve(W, out):
    import physical_validation as pv
    out.append("== 1. NVE 100 ps from rep1/md.rst (pmemd.cuda SPFP unless stated) ==")
    out.append("Method: Braun 2019 (NVE / conservation); Merz & Shirts 2018 (dE ~ dt^2, "
               "integrator.convergence).")
    out.append("drift = linear slope of Etot (kcal/mol/ns, SE corrected for statistical "
               "inefficiency); per dof in kT/ns. sd_raw = standard deviation of Etot (what physval "
               "uses); sd_det = standard deviation without the linear trend.")
    out.append(f"{'run':34s} {'ndf':>7s} {'mean T':>7s} {'drift kcal/mol/ns':>22s} "
               f"{'kT/ns/dof':>20s} {'sd_raw':>8s} {'sd_det':>8s}")
    groups = {}
    for f in sorted(glob.glob(os.path.join(W, "nve", "nve_*.out"))):
        tag = os.path.basename(f)[:-4]
        d = read_mdout(f)
        if "Etot" not in d or len(d["Etot"]) < 10:
            out.append(f"{tag:34s} no data")
            continue
        ndf = ndof_of(d)
        T = float(np.mean(d["TEMP(K)"]))
        s, se, sk, sek, sd_det, sd_raw, _ = drift(d["TIME(PS)"], d["Etot"], ndf, T)
        out.append(f"{tag:34s} {ndf:7.0f} {T:7.2f} {s:+10.3f} +- {se:8.3f} "
                   f"{sk:+9.2e} +- {sek:7.1e} {sd_raw:8.4f} {sd_det:8.4f}")
        if tag.endswith("DPFP"):
            continue
        m = re.match(r"nve_(sin_hmr|con_hmr)_([\d.]+)$", tag)
        if m:
            groups.setdefault(m.group(1), []).append((float(m.group(2)), d, sd_det))
    for sysname, lst in groups.items():
        lst.sort(key=lambda x: x[0])
        if len(lst) < 2:
            continue
        out.append(f"-- dt^2: {sysname} (dt in ps; expected ratio (dt_i/dt_j)^2) --")
        for (d1, _, s1), (d2, _, s2) in itertools.pairwise(lst):
            out.append(f"   {d2:.4f}/{d1:.4f}: expected {(d2 / d1) ** 2:.2f}; "
                       f"sd_det {s2 / s1:.2f}")
        sims = []
        for dt, d, _ in lst:
            sims.append(pv.data.SimulationData(
                units=units(), dt=dt,
                observables=pv.data.ObservableData(constant_of_motion=d["Etot"])))
        r, txt = capture(pv.integrator.convergence, sims, verbose=True)
        out.append("   physical_validation integrator.convergence (on sd_raw):")
        out.extend("     " + x for x in txt.strip().splitlines())
        out.append(f"   max |1 - ratio/expected| = {r}")
        # log-log fit of sd_det vs dt (expected exponent 2)
        x = np.log([e[0] for e in lst])
        y = np.log([e[2] for e in lst])
        if len(lst) >= 3:
            fit = stats.linregress(x, y)
            out.append(f"   exponent of sd_det vs dt (log-log, n={len(lst)} dt): "
                       f"{fit.slope:.2f} +- {fit.stderr:.2f} (expected 2)")
        else:
            out.append(f"   exponent (2 points): {(y[1] - y[0]) / (x[1] - x[0]):.2f}")
    out.append("No acceptance threshold of our own: physval sets no default tolerance; "
               "the deviation is reported for the reader to judge.")
    out.append("")


def section_ens(W, out, discard_ps=1000.0):
    import physical_validation as pv
    out.append("== 2. Ensemble (physical_validation 1.0.5; Langevin gamma_ln 2, MC barostat 1 bar) ==")
    out.append(f"The first {discard_ps:.0f} ps of each 10 ns run are discarded; physval "
               "also detects equilibration and decorrelates (pymbar).")
    out.append("kinetic_energy.distribution (non-strict): distance of T(mu) and T(sigma) to the "
               "thermostat T, in standard deviations of each estimate.")
    out.append("ensemble.check: quantiles (standard deviations) between the estimated and the "
               "analytical slope.")
    for sysname, ens in (("sin_hmr", "NVT"), ("con_hmr", "NVT"), ("sin_hmr", "NPT")):
        f1 = os.path.join(W, "ens", f"ens_{sysname}_{ens}_T1.out")
        f2 = os.path.join(W, "ens", f"ens_{sysname}_{ens}_T2.out")
        out.append(f"-- {sysname} {ens} --")
        sims = []
        for f in (f1, f2):
            if not os.path.exists(f):
                out.append(f"   missing {os.path.basename(f)}")
                continue
            d = trim(read_mdout(f), discard_ps)
            T = temp0_of(f)
            sim, ndf = sim_ens(d, ens, T, natoms_of(f))
            sims.append(sim)
            r, _ = capture(pv.kinetic_energy.distribution, sim, strict=False, verbosity=0)
            rs, _ = capture(pv.kinetic_energy.distribution, sim, strict=True, verbosity=0)
            tm = float(np.mean(d["TEMP(K)"]))
            extra = ""
            if ens == "NPT":
                extra = (f" dens {np.mean(d['Density']):.4f} g/cc (sd {np.std(d['Density']):.4f})")
            out.append(f"   {os.path.basename(f)}: T0={T:.2f} <T>={tm:.3f} n={len(d['EPtot'])} "
                       f"ndf={ndf:.0f}{extra}")
            out.append(f"     KE non-strict [T(mu), T(sigma)] in standard deviations: {r}; KE strict "
                       f"(K-S) p = {rs}")
        if len(sims) == 2:
            r, txt = capture(pv.ensemble.check, sims[0], sims[1], total_energy=False,
                             verbosity=2, bootstrap_error=True, bootstrap_repetitions=200,
                             bootstrap_seed=42)
            out.append(f"   ensemble.check -> quantiles: {r}")
            out.extend("     " + x for x in txt.strip().splitlines()[-12:])
    out.append("Reading: physval reports the result as 'how many standard deviations' the "
               "estimate is from the analytical value; no threshold of our own is set here.")
    out.append("")


def read_dat(path):
    a = np.loadtxt(path, comments="#")
    return a if a.ndim == 2 else a[None, :]


def section_hmr(W, out, discard_ns=2.0):
    out.append("== 3. 2 fs vs 4 fs + HMR (3 replicas x 20 ns each, molechestra NPT ensemble) ==")
    out.append(f"The first {discard_ns} ns of production of each replica are discarded. "
               "Comparison method: Hopkins 2015 (no significant differences expected).")
    out.append("Per observable: mean of each replica; mean of the 3 +- SD (n=3); Welch t on "
               "the replica means (n=3 vs 3); K-S on pooled decorrelated samples (pymbar). "
               "alpha = 0.05 is the usual convention, not a cited criterion.")
    obs = {}
    for sysname in ("sin_hmr", "con_hmr"):
        for i in (1, 2, 3):
            rep = os.path.join(W, sysname, f"rep{i}")
            a = os.path.join(W, "analisis", f"{sysname}_rep{i}.dat")
            mdo = os.path.join(rep, "md.out")
            if not (os.path.exists(a) and os.path.exists(mdo)):
                out.append(f"   missing {sysname} rep{i}")
                continue
            c = read_dat(a)              # frame rmsd_ca rg lie_eel lie_vdw dist_lig
            dtf = 0.002 * 1000 if sysname == "sin_hmr" else 0.004 * 1000   # ps per frame (ntwx 1000)
            t = c[:, 0] * dtf / 1000.0
            m = t > discard_ns
            d = read_mdout(mdo)
            tm = d["TIME(PS)"] / 1000.0 - d["TIME(PS)"][0] / 1000.0
            mm = tm > discard_ns
            series = {"RMSD CA (A)": c[m, 1], "Rg prot (A)": c[m, 2],
                      "E LIG-prot elec (kcal/mol)": c[m, 3], "E LIG-prot vdW (kcal/mol)": c[m, 4],
                      "d COM LIG-prot (A)": c[m, 5],
                      "EPtot (kcal/mol)": d["EPtot"][mm], "Density (g/cc)": d["Density"][mm],
                      "T (K)": d["TEMP(K)"][mm]}
            for k, v in series.items():
                obs.setdefault(k, {}).setdefault(sysname, []).append(v)
    out.append(f"{'observable':28s} {'2 fs (mean+-SD)':>24s} {'4 fs HMR':>24s} "
               f"{'Welch p':>8s} {'KS D':>6s} {'KS p':>8s} {'n_ef':>11s}")
    for k, g in obs.items():
        if len(g.get("sin_hmr", [])) < 2 or len(g.get("con_hmr", [])) < 2:
            continue
        ma = np.array([np.mean(x) for x in g["sin_hmr"]])
        mb = np.array([np.mean(x) for x in g["con_hmr"]])
        tt = stats.ttest_ind(ma, mb, equal_var=False)
        sub = {}
        for s in ("sin_hmr", "con_hmr"):
            sub[s] = np.concatenate([x[::max(1, int(np.ceil(stat_ineff(x))))] for x in g[s]])
        ks = stats.ks_2samp(sub["sin_hmr"], sub["con_hmr"])
        out.append(f"{k:28s} {ma.mean():11.4f} +- {ma.std(ddof=1):8.4f} "
                   f"{mb.mean():11.4f} +- {mb.std(ddof=1):8.4f} {tt.pvalue:8.3f} "
                   f"{ks.statistic:6.3f} {ks.pvalue:8.2g} {len(sub['sin_hmr']):5d}/{len(sub['con_hmr']):<5d}")
        out.append(f"{'':28s} replicas 2fs {np.round(ma, 4).tolist()}  4fs {np.round(mb, 4).tolist()}")
    # RMSF per residue
    rf = {}
    for sysname in ("sin_hmr", "con_hmr"):
        lst = [read_dat(p)[:, 1] for p in sorted(glob.glob(os.path.join(W, "analisis", f"{sysname}_rep*_rmsf.dat")))]
        if lst:
            rf[sysname] = np.array(lst)
    if len(rf) == 2 and rf["sin_hmr"].shape[1] == rf["con_hmr"].shape[1]:
        a, b = rf["sin_hmr"].mean(0), rf["con_hmr"].mean(0)
        sa = rf["sin_hmr"].std(0, ddof=1) if len(rf["sin_hmr"]) > 1 else np.zeros_like(a)
        sb = rf["con_hmr"].std(0, ddof=1) if len(rf["con_hmr"]) > 1 else np.zeros_like(b)
        z = np.abs(a - b) / np.sqrt(sa ** 2 / len(rf["sin_hmr"]) + sb ** 2 / len(rf["con_hmr"]) + 1e-12)
        r = stats.pearsonr(a, b)
        out.append(f"CA RMSF per residue (46 res., mean over replicas): Pearson r = {r.statistic:.3f}; "
                   f"mean |dRMSF| {np.mean(np.abs(a - b)):.3f} A, max {np.max(np.abs(a - b)):.3f} A "
                   f"(res {int(np.argmax(np.abs(a - b))) + 1}); residues with |diff|/SE > 2: "
                   f"{int(np.sum(z > 2))}/{len(a)} (no multiple-comparison correction)")
    out.append("Note: kinetics are NOT compared (HMR alters them on purpose); only distributions.")
    out.append("")


def cmd_analyse(a):
    W = a.dir
    out = ["SUMMARY fisica_integrador (molechestra, 1CRN + ethanol, the lab server (RTX 2080 SUPER), pmemd.cuda 26)",
           "Generated by pv_physics.py analyse. See README.md in tools/validation/physics_integrator/.",
           ""]
    # discards (only changed for the miniature test)
    d_ens = float(os.environ.get("PV_DESC_ENS_PS", "1000"))
    d_hmr = float(os.environ.get("PV_DESC_HMR_NS", "2"))
    for fn, kw in ((section_nve, {}), (section_ens, {"discard_ps": d_ens}),
                   (section_hmr, {"discard_ns": d_hmr})):
        try:
            fn(W, out, **kw)
        except Exception as ex:  # noqa: BLE001
            out.append(f"!! {fn.__name__} failed: {type(ex).__name__}: {ex}")
            out.append("")
    txt = "\n".join(out) + "\n"
    with open(os.path.join(W, "RESUMEN.txt.tmp"), "w") as f:
        f.write(txt)
    os.replace(os.path.join(W, "RESUMEN.txt.tmp"), os.path.join(W, "RESUMEN.txt"))
    print(txt)


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    # the Spanish names stay as aliases: the remote copies of the .sh call them that way
    e = sp.add_parser("estimate", aliases=["estimar"])
    e.set_defaults(func=cmd_estimate)
    e.add_argument("--ens", choices=["NVT", "NPT"], required=True)
    e.add_argument("--mdout", required=True)
    e.add_argument("--discard-ps", "--descartar-ps", dest="discard_ps", type=float, default=1000.0)
    z = sp.add_parser("analyse", aliases=["analizar"])
    z.set_defaults(func=cmd_analyse)
    z.add_argument("--dir", required=True)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    sys.exit(main())
