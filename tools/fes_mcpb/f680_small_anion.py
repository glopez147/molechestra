"""f680_small_anion.py - F680 R3: an arbiter for the ddCOSMO solute operator,
on a molecule small enough that the arbiter still works.

F680 (d) left R1 open: on fe3s4-red (charge -3) the ddCOSMO charges move as
much when the solute operator changes (Psi4 1.11's integration over the whole
Becke cell, eqs. 19-20 of Stamm et al., Int. J. Quantum Chem. 2019, 119,
e25669, against the cavity-restricted eqs. 16-18 of f680_ddx_eq18.py) as they
do when the solvent is switched on at all. Neither side is a reference there:
Psi4's psi does not converge in lmax (F640) and the third model, PCMSolver's
C-PCM, fails its own checks on that cavity (F516: indefinite S, Gauss' law off
by more than 1 %). The plan agreed with `revisor-cientifico` on 2026-12-16
(ANALISIS, F680 (d), R3) replaces the missing reference by a case where
C-PCM does work: a small anion with an appreciable charge outside the cavity.

C-PCM is the arbiter because it integrates the WHOLE solute density against
the apparent surface charge (no (d/r_j)^l weight, nothing dropped), so it is
blind to the choice the two ddCOSMO operators disagree about. It only counts
if its cavity passes the two F516 checks, which is why every C-PCM case here
is followed by f516_cavity_check.py on the cavity PCMSolver built.

What it runs, per species (default: HS- and CH3S-), B3LYP/6-31G*, eps 4.0:

  * a gas-phase optimisation (the geometry is computed here, not taken from
    anywhere) and a gas-phase SCF, the common reference;
  * `eq18` and `psi` (the two ddCOSMO operators) at every radii scaling, with
    identical ddX options otherwise;
  * `cpcm` at the scalings asked for, with the cavity given as EXPLICIT
    spheres whose radii are ddX's own UFF radii times that scaling, so the
    three models share one cavity, and `cpcm_uff`, the implicit UFF cavity of
    F341 (PCMSolver's own radii and its 1.2 scaling) as a control of the
    explicit input.

Per case it reports the total energy, the solvation energy Psi4 publishes,
dE = E(solvent) - E(gas) on the same geometry, the Merz-Singh-Kollman ESP
charges on the grid of molechestra.resp_worker (Singh & Kollman, J. Comput. Chem.
5 (1984) 129; Besler, Merz & Kollman, J. Comput. Chem. 11 (1990) 431; no
restraint: MK charges, not RESP), the RMS of the ESP against gas, and, for
the ddX models, the electrons of the solute grid lying outside their own
sphere and outside the cavity (f680_ddx_escaped_charge.py).

    python f680_small_anion.py OUT_DIR [--species hs,ch3s]
        [--scalings 1.1,1.2,1.3,1.5,2.0] [--cpcm-scalings 1.1,1.2]
        [--eps 4.0] [--threads 4]

Each case runs in its own process (`--case`), because install() of
f680_ddx_eq18 patches Psi4 for the whole process and PCMSolver keeps the
cavity of the previous run in the working directory. A case that fails leaves
its error in OUT_DIR/<species>/<case>/result.json and does not stop the rest.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BOHR = 0.52917721067
METHOD = "b3lyp"
BASIS = "6-31G*"
#: lmax adopted for eq18 in F680 (d) (Stamm et al. 2019, Table 1: lmax 10)
LMAX = 10

#: Starting Z-matrices of the optimisation. These are INITIAL GUESSES, not
#: results: ordinary single-bond distances and a tetrahedral carbon. What is
#: reported is the optimised geometry, written to geom.json.
SPECIES = {
    "hs": {"zmat": ["S", "H 1 1.35"], "charge": -1, "mult": 1},
    "ch3s": {"zmat": ["S", "C 1 1.82", "H 2 1.09 1 109.5",
                      "H 2 1.09 1 109.5 3 120.0",
                      "H 2 1.09 1 109.5 3 -120.0"],
             "charge": -1, "mult": 1},
}


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x]


def case_tag(model: str, scaling, lmax: int = LMAX) -> str:
    """`eq18_r110`; with an lmax other than the adopted 10, `psi_l12_r110`
    (F680 (e) control: the psi of Psi4 at lmax 8/12/14)."""
    if scaling is None:
        return model
    lpart = "" if lmax == LMAX else f"_l{lmax}"
    return f"{model}{lpart}_r{round(scaling * 100):03d}"


TAG_RE = re.compile(r"^(eq18|psi)(?:_l(\d+))?_r(\d{3})$")


def parse_tag(tag: str):
    """(model, lmax, radii tag) of a ddX case tag, None for the others."""
    m = TAG_RE.match(tag)
    if m is None:
        return None
    return m.group(1), int(m.group(2) or LMAX), f"r{m.group(3)}"


# --------------------------------------------------------------------------- #
# ESP charges                                                                  #
# --------------------------------------------------------------------------- #
def mk_charges(xyz_ang, points_ang, esp_au, q_total: float) -> np.ndarray:
    """Merz-Singh-Kollman ESP charges: least squares of the ESP at the grid
    points with the total charge constrained by a Lagrange multiplier (Singh
    & Kollman 1984, eqs. 4-6). No hyperbolic restraint and no equivalencing:
    this is the MK fit, not RESP."""
    x = np.asarray(xyz_ang, float) / BOHR
    r = np.asarray(points_ang, float) / BOHR
    inv = 1.0 / np.linalg.norm(r[:, None, :] - x[None, :, :], axis=2)
    n = len(x)
    a = np.zeros((n + 1, n + 1))
    a[:n, :n] = inv.T @ inv
    a[n, :n] = a[:n, n] = 1.0
    b = np.zeros(n + 1)
    b[:n] = inv.T @ np.asarray(esp_au, float)
    b[n] = q_total
    return np.linalg.solve(a, b)[:n]


# --------------------------------------------------------------------------- #
# Psi4 pieces                                                                  #
# --------------------------------------------------------------------------- #
def _psi4_start(work: Path, threads: int, memory: str = "8 GB"):
    import psi4
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)                     # oeprop reads grid.dat from the cwd
    psi4.core.set_output_file(str(work / "psi4.out"), False)
    psi4.set_memory(memory)
    psi4.set_num_threads(threads)
    psi4.core.IOManager.shared_object().set_default_path(str(work))
    return psi4


def _geometry(psi4, geom: dict):
    body = [f"{geom['charge']} {geom['mult']}"]
    body += [f"{s} {x:.10f} {y:.10f} {z:.10f}"
             for s, (x, y, z) in zip(geom["simbolos"], geom["xyz"])]
    body += ["units angstrom", "symmetry c1", "no_reorient", "no_com"]
    return psi4.geometry("\n".join(body))


def ddx_options(pcm, scaling: float, eps: float, lmax: int = LMAX) -> dict:
    """ddX options shared by `eq18` and `psi`: the eq18 configuration adopted
    in F680 (d) (lmax 10, cavity 590 points, Psi4's default solute grid) with
    the radii scaling of this case. Only the operator changes between the two
    models."""
    # the cavity grid stays at 590 points (Lebedev degree 41) for every
    # lmax: above 2 lmax up to lmax 14, the criterion of f341_pcm_esp
    # (EQ18_VARIANTS), so only lmax moves
    return {**pcm.DDX_BASE, "ddx_lmax": lmax, "ddx_n_lebedev": 590,
            "ddx_radii_scaling": scaling, "ddx_solvent_epsilon": eps}


def ddx_spheres(psi4, mol, pcm, scaling: float, eps: float):
    """Centres and radii (angstrom) of the ddX cavity, read from ddX itself so
    the C-PCM cavity can be given the SAME spheres."""
    from psi4.driver.procrouting.solvent import ddx as ddx_mod
    psi4.core.clean_options()
    psi4.set_options({"basis": BASIS, **ddx_options(pcm, scaling, eps)})
    opts = ddx_mod.get_ddx_options(mol)
    centres = np.asarray(opts["model"]["sphere_centres"]).T * BOHR
    radii = np.asarray(opts["model"]["sphere_radii"]) * BOHR
    psi4.core.clean_options()
    return centres, radii


def cpcm_explicit_input(centres, radii, eps: float, area: float = 0.3) -> str:
    """PCMSolver input with the cavity given as explicit spheres (Mode =
    Explicit), everything else as in F341's `eps4` (C-PCM, vacuum inside, a
    uniform dielectric outside, PCMSolver's water probe radius)."""
    spheres = ",\n              ".join(
        f"{x:.8f}, {y:.8f}, {z:.8f}, {r:.8f}"
        for (x, y, z), r in zip(centres, radii))
    return "\n".join([
        "Units = Angstrom", "Medium {", "  SolverType = CPCM",
        "  Solvent = Explicit", "  Green<inside> { Type = Vacuum }",
        f"  Green<outside> {{ Type = UniformDielectric  Eps = {eps}"
        f"  EpsDyn = {eps} }}", "  ProbeRadius = 1.385", "}",
        "Cavity {", "  Type = GePol", "  Mode = Explicit",
        f"  Spheres = [ {spheres} ]", f"  Area = {area}", "}"]) + "\n"


def escaped_charge(psi4, mol, wfn, pcm) -> dict:
    """Electrons of the ddX solute grid outside their own sphere and outside
    the cavity, with the converged density (f680_ddx_escaped_charge.py)."""
    from psi4.driver.procrouting.solvent import ddx as ddx_mod
    esc = _load("f680_ddx_escaped_charge")
    d = wfn.Da().clone()
    d.add(wfn.Db())
    basis = wfn.basisset()
    opts = ddx_mod.get_ddx_options(mol)
    centres = np.asarray(opts["model"]["sphere_centres"]).T
    radii = np.asarray(opts["model"]["sphere_radii"])
    blocks = esc._grid(mol, basis, d, opts)
    pts = np.concatenate([b[1] for b in blocks])
    par = np.concatenate([[b[0]] * len(b[1]) for b in blocks]).astype(int)
    wr = np.concatenate([b[2] for b in blocks])
    rep = esc.charge_report(pts, par, wr, centres, radii,
                            labels=[mol.symbol(i) for i in range(mol.natom())])
    return {k: rep[k] for k in ("n_electrons", "outside_own", "outside_union",
                                "max_ratio")}


# --------------------------------------------------------------------------- #
# One case                                                                     #
# --------------------------------------------------------------------------- #
def run_case(sp_dir: Path, model: str, scaling, eps: float,
             threads: int, lmax: int = LMAX) -> int:
    geom = json.loads((sp_dir / "geom.json").read_text())
    pts = np.asarray(json.loads((sp_dir / "grid.json").read_text()), float)
    work = sp_dir / case_tag(model, scaling, lmax)
    psi4 = _psi4_start(work, threads)
    pcm = _load("f341_pcm_esp")

    result = {"model": model, "scaling": scaling, "eps": eps,
              "species": sp_dir.name, "method": METHOD, "basis": BASIS}
    mol = _geometry(psi4, geom)
    opts = {"basis": BASIS, "scf_type": "df", "maxiter": 300,
            "d_convergence": 1e-8, "e_convergence": 1e-10}
    eq18 = None
    if model in ("eq18", "psi"):
        opts.update(ddx_options(pcm, scaling, eps, lmax))
        result["ddx_options"] = ddx_options(pcm, scaling, eps, lmax)
        if model == "eq18":
            eq18 = _load("f680_ddx_eq18")
            eq18.install()
    elif model in ("cpcm", "cpcm_uff"):
        opts.update({"pcm": True, "pcm_scf_type": "total"})
    elif model != "gas":
        raise SystemExit(f"unknown model {model}")

    pcm_text = None
    if model == "cpcm":
        centres, radii = ddx_spheres(psi4, mol, pcm, scaling, eps)
        result["cavity_radii_angstrom"] = [round(float(r), 6) for r in radii]
        pcm_text = cpcm_explicit_input(centres, radii, eps)
    elif model == "cpcm_uff":
        if eps != 4.0:
            raise SystemExit("cpcm_uff is F341's eps4 input: eps must be 4.0")
        pcm_text = pcm.pcm_input("eps4")
    psi4.set_options(opts)
    if pcm_text is not None:
        (work / "pcmsolver.inp").write_text(pcm_text)
        psi4.pcm_helper(pcm_text)

    t0 = time.time()
    e, wfn = psi4.energy(METHOD, molecule=mol, return_wfn=True)
    result["energy"] = float(e)
    result["seconds_scf"] = round(time.time() - t0, 1)
    result["psi4"] = psi4.__version__

    (work / "grid.dat").write_text(
        "\n".join("{:.10f} {:.10f} {:.10f}".format(*p) for p in pts) + "\n")
    psi4.oeprop(wfn, "GRID_ESP")
    esp = np.loadtxt(work / "grid_esp.dat").reshape(-1)
    if len(esp) != len(pts):
        raise SystemExit(f"{len(esp)} ESP values for {len(pts)} points")
    np.save(work / "esp.npy", esp)
    q = mk_charges(geom["xyz"], pts, esp, float(geom["charge"]))
    result["mk_charges"] = [round(float(x), 6) for x in q]
    result["npoints"] = int(len(pts))

    for key, var in (("pcm_polarization_energy", "PCM POLARIZATION ENERGY"),
                     ("dd_solvation_energy", "DD SOLVATION ENERGY")):
        if psi4.core.has_scalar_variable(var):
            result[key] = float(psi4.core.variable(var))
    if model in ("eq18", "psi"):
        result["pyddx"] = __import__("pyddx").__version__
        try:
            result["escaped"] = escaped_charge(psi4, mol, wfn, pcm)
        except Exception as exc:                        # noqa: BLE001
            result["escaped_error"] = f"{type(exc).__name__}: {exc}"
    if eq18 is not None:
        from psi4.driver.procrouting.solvent import ddx as _ddx
        result["f680_eq18"] = _ddx.DdxInterface.__name__
    if model.startswith("cpcm"):
        result["cavity_check"] = cavity_check(work, geom, eps)
    (work / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1), flush=True)
    return 0


def cavity_check(work: Path, geom: dict, eps: float) -> dict:
    """f516_cavity_check.py on the cavity PCMSolver just wrote (cavity.npz in
    the working directory). The two F516 checks decide whether this C-PCM run
    can be used as an arbiter at all."""
    npz = work / "cavity.npz"
    if not npz.exists():
        return {"error": "PCMSolver wrote no cavity.npz"}
    (work / "geom.json").write_text(json.dumps(
        {"simbolos": geom["simbolos"], "xyz": geom["xyz"]}))
    out = subprocess.run(
        [sys.executable, str(HERE / "f516_cavity_check.py"), str(npz),
         str(work / "geom.json"), str(eps)],
        capture_output=True, text=True)
    if out.returncode != 0:
        return {"error": out.stderr.strip()[-400:]}
    c = json.loads(out.stdout)
    c["pass_positive_definite"] = c["S_n_negative"] == 0 \
        and c["llt_failed_pivot"] < 0
    c["pass_gauss"] = c["rel_diff_llt"] <= c["gauss_threshold"]
    return {k: c[k] for k in
            ("n_tesserae", "S_lowest_eigenvalues", "S_n_negative",
             "llt_failed_pivot", "rel_diff_lu", "rel_diff_llt",
             "gauss_threshold", "pass_positive_definite", "pass_gauss")}


# --------------------------------------------------------------------------- #
# Geometry and grid (once per species)                                         #
# --------------------------------------------------------------------------- #
def optimise(sp_dir: Path, name: str, threads: int) -> dict:
    """Gas-phase optimisation at the same level as the single points. Written
    to geom.json so every case runs on exactly the same nuclei."""
    from molechestra.resp_worker import mk_grid
    spec = SPECIES[name]
    psi4 = _psi4_start(sp_dir / "opt", threads)
    psi4.core.clean_options()
    psi4.set_options({"basis": BASIS, "scf_type": "df", "g_convergence": "gau",
                      "d_convergence": 1e-8, "e_convergence": 1e-10})
    mol = psi4.geometry("\n".join(
        [f"{spec['charge']} {spec['mult']}", *spec["zmat"],
         "units angstrom", "symmetry c1"]))
    t0 = time.time()
    energy = psi4.optimize(METHOD, molecule=mol)
    xyz = np.asarray(mol.geometry()) * BOHR
    symbols = [mol.symbol(i) for i in range(mol.natom())]
    geom = {"simbolos": symbols, "xyz": [[float(v) for v in p] for p in xyz],
            "charge": spec["charge"], "mult": spec["mult"],
            "energy_opt": float(energy), "method": METHOD, "basis": BASIS,
            "seconds_opt": round(time.time() - t0, 1)}
    (sp_dir / "geom.json").write_text(json.dumps(geom, indent=1))
    pts = mk_grid(symbols, geom["xyz"])
    (sp_dir / "grid.json").write_text(json.dumps([list(p) for p in pts]))
    psi4.core.clean()
    return geom


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #
def compare(sp_dir: Path, results: dict) -> dict:
    """What R3 asks for: at equal radii, how far each ddCOSMO operator is from
    the arbiter, in the solvation energy and in the MK charges."""
    gas = results.get("gas")
    out = {}
    if gas is None:
        return out
    esp_gas = np.load(sp_dir / "gas" / "esp.npy")
    for tag, r in results.items():
        if tag == "gas" or "energy" not in r:
            continue
        esp = np.load(sp_dir / tag / "esp.npy")
        r["de_vs_gas"] = r["energy"] - gas["energy"]
        r["esp_rms_vs_gas"] = float(np.sqrt(((esp - esp_gas) ** 2).mean()))
        r["dq_vs_gas_max"] = float(np.abs(
            np.array(r["mk_charges"]) - np.array(gas["mk_charges"])).max())
    for tag, r in results.items():
        if not tag.startswith("cpcm_r") or "energy" not in r:
            continue
        for model in ("eq18", "psi"):
            o = results.get(tag.replace("cpcm_", f"{model}_"))
            if o is None or "energy" not in o:
                continue
            out[f"{model}_vs_cpcm_{tag[5:]}"] = {
                "d_de_vs_gas_hartree": o["de_vs_gas"] - r["de_vs_gas"],
                "max_dq_e": float(np.abs(np.array(o["mk_charges"])
                                         - np.array(r["mk_charges"])).max()),
                "rms_dq_e": float(np.sqrt(((np.array(o["mk_charges"])
                                            - np.array(r["mk_charges"])) ** 2
                                           ).mean())),
                "cpcm_usable": bool(r.get("cavity_check", {})
                                    .get("pass_positive_definite")
                                    and r.get("cavity_check", {})
                                    .get("pass_gauss"))}
    for tag, r in results.items():
        if not tag.startswith("eq18_r") or "energy" not in r:
            continue
        o = results.get(tag.replace("eq18_", "psi_"))
        if o is None or "energy" not in o:
            continue
        out[f"eq18_vs_psi_{tag[5:]}"] = {
            "d_de_vs_gas_hartree": r["de_vs_gas"] - o["de_vs_gas"],
            "max_dq_e": float(np.abs(np.array(r["mk_charges"])
                                     - np.array(o["mk_charges"])).max()),
            "escaped_own_e": r.get("escaped", {}).get("outside_own"),
            "escaped_union_e": r.get("escaped", {}).get("outside_union")}
    # F680 (e) control: the same operators at another lmax against the C-PCM
    # of the same radii (the cavity of C-PCM does not depend on lmax)
    for tag, r in results.items():
        parsed = parse_tag(tag)
        if parsed is None or parsed[1] == LMAX or "energy" not in r:
            continue
        model, lmax, rtag = parsed
        c = results.get(f"cpcm_{rtag}")
        if c is None or "energy" not in c:
            continue
        out[f"{model}_l{lmax}_vs_cpcm_{rtag}"] = {
            "d_de_vs_gas_hartree": r["de_vs_gas"] - c["de_vs_gas"],
            "max_dq_e": float(np.abs(np.array(r["mk_charges"])
                                     - np.array(c["mk_charges"])).max()),
            "cpcm_usable": bool(c.get("cavity_check", {})
                                .get("pass_positive_definite")
                                and c.get("cavity_check", {})
                                .get("pass_gauss"))}
    return out


def plan_cases(scalings: str, cpcm_scalings: str, lmaxes: str = str(LMAX),
               models: str = "eq18,psi") -> list[tuple]:
    """(model, scaling, lmax) of every case, in the order they run: the gas
    reference, the ddX operators per scaling and lmax, the C-PCM arbiters."""
    cases = [("gas", None, LMAX)]
    for s in parse_floats(scalings):
        for lmax in (int(x) for x in lmaxes.split(",") if x):
            cases += [(m, s, lmax) for m in models.split(",") if m]
    cases += [("cpcm", s, LMAX) for s in parse_floats(cpcm_scalings)]
    cases += [("cpcm_uff", None, LMAX)]
    return cases


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir")
    ap.add_argument("--species", default="hs,ch3s")
    ap.add_argument("--scalings", default="1.1,1.2,1.3,1.5,2.0")
    ap.add_argument("--cpcm-scalings", default="1.1,1.2")
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--lmaxes", default=str(LMAX),
                    help="lmax of the eq18/psi cases (cavity grid fixed at "
                         "590 points)")
    ap.add_argument("--models", default="eq18,psi",
                    help="ddX operators to run at each scaling and lmax")
    ap.add_argument("--reuse", action="store_true",
                    help="keep geom.json/grid.json and every case whose "
                         "result.json has an energy (the gas reference and "
                         "the C-PCM of an earlier run in the same OUT_DIR)")
    ap.add_argument("--case", nargs=3, metavar=("SP_DIR", "MODEL", "SCALING"),
                    help="internal: run one case in this process")
    ap.add_argument("--case-lmax", type=int, default=LMAX,
                    help="internal: lmax of --case")
    a = ap.parse_args(argv)

    if a.case:
        sp_dir, model, scaling = a.case
        return run_case(Path(sp_dir).resolve(), model,
                        None if scaling == "none" else float(scaling),
                        a.eps, a.threads, a.case_lmax)

    out = Path(a.out_dir).resolve()
    rc = 0
    for name in a.species.split(","):
        if name not in SPECIES:
            raise SystemExit(f"unknown species {name}")
        sp_dir = out / name
        sp_dir.mkdir(parents=True, exist_ok=True)
        if a.reuse and (sp_dir / "geom.json").exists():
            print(f"=== {name}: geometry reused", flush=True)
            geom = json.loads((sp_dir / "geom.json").read_text())
        else:
            print(f"=== {name}: optimisation", flush=True)
            geom = optimise(sp_dir, name, a.threads)
        print(json.dumps(geom), flush=True)
        results = {}
        for model, s, lmax in plan_cases(a.scalings, a.cpcm_scalings,
                                         a.lmaxes, a.models):
            tag = case_tag(model, s, lmax)
            f = sp_dir / tag / "result.json"
            if a.reuse and f.exists():
                old = json.loads(f.read_text())
                if "energy" in old:
                    print(f"--- {name} {tag} reused", flush=True)
                    results[tag] = old
                    continue
            print(f"--- {name} {tag} {time.strftime('%F %T')}", flush=True)
            r = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), str(out),
                 "--eps", str(a.eps), "--threads", str(a.threads),
                 "--case", str(sp_dir), model,
                 "none" if s is None else str(s), "--case-lmax", str(lmax)],
                cwd=str(out))
            print(f"case {name} {tag} rc={r.returncode}", flush=True)
            if r.returncode != 0:
                rc = r.returncode
                if not f.exists():
                    (sp_dir / tag).mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps({"model": model, "scaling": s,
                                             "rc": r.returncode}))
                continue
            results[tag] = json.loads(f.read_text())
        summary = {"species": name, "geom": geom, "eps": a.eps,
                   "results": results, "comparison": compare(sp_dir, results)}
        (sp_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary["comparison"], indent=1), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
