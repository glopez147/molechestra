"""f341_pcm_esp.py - F341: the ESP of a harvested Fe-S MCPB run, redone with a
continuum dielectric on the SAME geometry and the SAME grid points.

Runs in the Psi4 environment (`molechestra-qm`), with the `molechestra` package on
PYTHONPATH (for broken_symmetry.spin_populations):

    python f341_pcm_esp.py RUN_DIR OUT_DIR VARIANT

RUN_DIR is a finished `molechestra mcpb` run (it reads psi4/esp/esp.json, the job of
the large-model ESP; psi4/esp/esp_res.json, its grid and gas-phase ESP;
psi4/esp/esp_bs_guess.npy, its converged broken-symmetry orbitals; and
SITE_large_mk.esp, the file MCPB fed to `resp`).

VARIANT:
  gas    control: the same SCF without solvent, from the converged orbitals.
         Its ESP must reproduce esp_res.json (checks the script, not the
         physics).
  eps4   C-PCM with a uniform dielectric of eps = 4.0, the value of the source
         of the Fe-S levels: Carvalho & Swart, J. Chem. Inf. Model. 54 (2014)
         613, p. 614: "with the COSMO model with a dielectric constant of 4.0
         (a lower estimate for the value found in proteins)".
  water  C-PCM with the built-in "Water" solvent of PCMSolver (its own
         tabulated eps); an upper bracket, not a protein value.
  eps4_fine, water_fine  the same with tesserae of 0.1 A^2 instead of 0.3
         (discretisation check).
  ddx_eps4, ddx_eps4_fine, ddx_eps4_r12  (F516) ddCOSMO, eps 4.0, through
         Psi4's ddX interface (needs `pyddx` importable): the PCMSolver
         cavity of the variants above fails its own checks (F516).

The ESP is the solute's own potential (nuclei + polarised density), the usual
input of a RESP fit in solution; the reaction-field charges are NOT added.
Writes OUT_DIR/VARIANT/{site.esp, summary.json, psi4.out}. site.esp has the
layout of SITE_large_mk.esp (header and atoms copied verbatim, the points in
the same order) so `resp` can be run with MCPB's own resp1.in / resp2.in.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

BOHR = 0.52917721067

# PCMSolver input. C-PCM is the conductor-like model of the COSMO family the
# source used (ADF COSMO); the cavity radii are PCMSolver's UFF set because it
# covers Fe (the code default, Bondi, is a main-group set). Neither the radii
# nor the C-PCM correction factor reproduce ADF's COSMO exactly: declared.
# An explicit medium needs a probe radius: 1.385 A is the one PCMSolver uses
# for its built-in Water (printed by the `water` variant: "Solvent probe
# radius = 1.385 Ang"), so both variants share the same cavity and differ only
# in eps. C-PCM here runs with PCMSolver's default Correction = 0.00, i.e. the
# (eps - 1)/eps scaling. The parser also demands EpsDyn for an explicit
# uniform dielectric; PCMSolver uses it only with Nonequilibrium = True ("To be
# used in response calculations", input manual), which is off here, so it is
# set equal to Eps and does not enter the SCF or the ESP.
def pcm_input(variant: str) -> str:
    """PCMSolver input of a variant: eps4 / water with the default tessera
    area of PCMSolver (0.3 A^2), and `_fine` with 0.1 A^2 to check that the
    ESP does not depend on the discretisation of the cavity."""
    base, _, fine = variant.partition("_")
    area = 0.1 if fine == "fine" else 0.3
    if fine not in ("", "fine"):
        raise SystemExit(f"unknown variant {variant}")
    if base == "eps4":
        medium = ["  Solvent = Explicit",
                  "  Green<inside> { Type = Vacuum }",
                  "  Green<outside> { Type = UniformDielectric  Eps = 4.0"
                  "  EpsDyn = 4.0 }",
                  "  ProbeRadius = 1.385"]
    elif base == "water":
        medium = ["  Solvent = Water"]
    else:
        raise SystemExit(f"unknown variant {variant}")
    lines = (["Units = Angstrom", "Medium {", "  SolverType = CPCM"]
             + medium
             + ["}", "Cavity {", "  RadiiSet = UFF", "  Type = GePol",
                "  Scaling = True", f"  Area = {area}", "  Mode = Implicit",
                "}"])
    return "\n".join(lines) + "\n"


# F516: PCMSolver's GePol cavity + collocation C-PCM gives an indefinite S
# matrix on these protein fragments (pairs of tesserae from two different
# spheres whose centres nearly coincide at the seam), its C-PCM solver uses a
# Cholesky factorisation, and the "Gauss" failure is that factorisation on an
# indefinite matrix. The ddX variants solve the SAME model (COSMO, eps 4.0)
# with the domain-decomposition discretisation of Psi4's ddX interface, which
# has no tesserae. Values: Psi4 1.11 manual, "ddx" section (defaults
# DDX_LMAX 9, DDX_N_LEBEDEV 302, DDX_RADII_SET UFF, DDX_RADII_SCALING 1.1,
# "the conventional factor is 1.1 for uff"); written out so a change of
# default in Psi4 cannot change the result silently. `_fine` raises only the
# discretisation (lmax 13, 590 Lebedev points, both valid ddX sizes) to check
# convergence; `_r12` uses only the 1.2 scaling of the F341 PCMSolver cavity.
DDX_BASE = {"ddx": True, "ddx_model": "cosmo", "ddx_solvent_epsilon": 4.0,
            "ddx_radii_set": "uff", "ddx_radii_scaling": 1.1,
            "ddx_lmax": 9, "ddx_n_lebedev": 302,
            # also Psi4 1.11 defaults (manual + core.get_option): the
            # regularisation of the overlap and the quadrature of the solute
            # potential; `_fine` does NOT raise these (not tested, declared)
            "ddx_eta": 0.1, "ddx_solute_radial_points": 35,
            "ddx_solute_spherical_points": 110}
DDX_VARIANTS = {"ddx_eps4": {},
                "ddx_eps4_fine": {"ddx_lmax": 13, "ddx_n_lebedev": 590},
                "ddx_eps4_r12": {"ddx_radii_scaling": 1.2},
                # F640: `_fine` (13/590) diverges in the SCF and the cause is
                # lmax 13 (F610 diagnosis). The fine control with a source:
                # Nottoli, Mikhalev, Stamm, Lipparini, J. Phys. Chem. B 2022,
                # 126, 8827 (ddX), "Accuracy of the Discretization": ddCOSMO
                # energies of MM point-charge solutes (not QM densities) within
                # ~1 per mille of lmax 20 need lmax 12, every
                # lmax there run with N_grid = 2030 Lebedev points. With the
                # fe3s4-red QM density it does NOT converge either (F640).
                "ddx_eps4_l12": {"ddx_lmax": 12, "ddx_n_lebedev": 2030}}
# F680, branch (a) of the project decision (2026-12-10): with UFF x 1.2 the drift
# of the charges with lmax and the solute quadrature is measured and declared
# as their uncertainty (F680 showed that no lmax converges with Psi4's psi:
# the density outside the own sphere is weighted (d/r)^l). Each variant moves
# one knob from `ddx_eps4_r12`: lmax 10 with 302 points is the QM default of
# Stamm et al., Int. J. Quantum Chem. 2019, 119, e25669, Table 1; lmax 12 /
# 2030 the control of Nottoli et al. 2022 (F640); 75/302 the solute
# quadrature of the F640/F680 scans, with the cavity grid raised to 590 so it
# stays above it (Psi4 1.11 manual, DDX_N_LEBEDEV; 9/302 -> 9/590 moved the
# fixed-density energy 0.4 %, F640).
_R12 = {"ddx_radii_scaling": 1.2}
DDX_VARIANTS.update({
    "ddx_eps4_r12_l10": {**_R12, "ddx_lmax": 10},
    "ddx_eps4_r12_l12": {**_R12, "ddx_lmax": 12, "ddx_n_lebedev": 2030},
    "ddx_eps4_r12_q75": {**_R12, "ddx_solute_radial_points": 75,
                         "ddx_solute_spherical_points": 302,
                         "ddx_n_lebedev": 590}})
# F680 (d), project decision of 2026-12-11: the same ddCOSMO with the solute term integrated
# over the cavity only (Stamm et al. 2019, eqs. 16 and 18; f680_ddx_eq18.py),
# radii of F610 (UFF x 1.1). Only lmax moves (8 / 10 / 12, the convergence
# check); the cavity grid is 590 points for all three (degree 41 of Lebedev,
# above 2 lmax for lmax 12 and above the 302 of the `_q75` solute grid), and
# `_q75` moves only the solute quadrature, as in the F680 scans.
_EQ18 = {"ddx_n_lebedev": 590}
EQ18_VARIANTS = {"ddx_eps4_eq18_l8": {**_EQ18, "ddx_lmax": 8},
                 "ddx_eps4_eq18_l10": {**_EQ18, "ddx_lmax": 10},
                 "ddx_eps4_eq18_l12": {**_EQ18, "ddx_lmax": 12},
                 "ddx_eps4_eq18_l10_q75": {**_EQ18, "ddx_lmax": 10,
                                           "ddx_solute_radial_points": 75,
                                           "ddx_solute_spherical_points": 302},
                 # solute quadrature 99/590 (revisor R2); the cavity grid
                 # goes to 974 to stay above it (Psi4 1.11 manual)
                 "ddx_eps4_eq18_l10_q99": {"ddx_n_lebedev": 974,
                                           "ddx_lmax": 10,
                                           "ddx_solute_radial_points": 99,
                                           "ddx_solute_spherical_points": 590},
                 # radii uncertainty (F610: declared, not a criterion)
                 "ddx_eps4_eq18_l10_r12": {**_EQ18, "ddx_lmax": 10,
                                           "ddx_radii_scaling": 1.2},
                 "ddx_eps4_eq18_l10_r13": {**_EQ18, "ddx_lmax": 10,
                                           "ddx_radii_scaling": 1.3},
                 # F680 (e), revisor R2 (2026-12-16): `_q99` moves the solute
                 # quadrature AND the cavity grid at once, so the +-0,02 e of
                 # the cosecha is not a one-knob bound. These two split it: both
                 # keep the cavity at 974 points and differ only in the solute
                 # quadrature. `_q35_cav974` is the adopted 35/110 with the
                 # cavity of `_q99` (isolates the cavity); `_q150_cav974` is
                 # 150/974, the first point where the charge outside the own
                 # sphere settles in the fixed-density scan of F680 (b)
                 # (6,02 / 5,43 / 4,83 / 5,39 / 5,43 e for 35/110, 75/302,
                 # 99/590, 150/974, 200/1202), so 99/590 is not "the finest".
                 "ddx_eps4_eq18_l10_q35_cav974": {"ddx_n_lebedev": 974,
                                                  "ddx_lmax": 10},
                 "ddx_eps4_eq18_l10_q150_cav974": {
                     "ddx_n_lebedev": 974, "ddx_lmax": 10,
                     "ddx_solute_radial_points": 150,
                     "ddx_solute_spherical_points": 974}}
DDX_VARIANTS.update(EQ18_VARIANTS)


def is_ddx(variant: str) -> bool:
    return variant.startswith("ddx_")


def solvent_options(variant: str) -> dict:
    """Psi4 solvent options of a variant: ddX (any `ddx_*`, eq18 included)
    or PCMSolver C-PCM; none for `gas`. F681: the two are exclusive."""
    if is_ddx(variant):
        return ddx_options(variant)
    if variant == "gas":
        return {}
    return {"pcm": True, "pcm_scf_type": "total"}


def is_eq18(variant: str) -> bool:
    """F680 (d): the variant runs with f680_ddx_eq18.Eq18DdxInterface."""
    return variant in EQ18_VARIANTS


def ddx_options(variant: str) -> dict:
    """Psi4 options of a ddX (ddCOSMO) variant."""
    if variant not in DDX_VARIANTS:
        raise SystemExit(f"unknown ddX variant {variant}")
    return {**DDX_BASE, **DDX_VARIANTS[variant]}


def read_mk_esp(path: Path):
    lines = path.read_text().splitlines()
    natom, npts = int(lines[0][0:5]), int(lines[0][5:10])
    head = lines[:1 + natom]
    pts = np.array([[float(x) for x in ln.split()] for ln in lines[1 + natom:]])
    if pts.shape != (npts, 4):
        raise SystemExit(f"{path}: {pts.shape} points, header says {npts}")
    return head, pts


def orbital_stats(eps: np.ndarray, nocc: int) -> dict:
    occ = eps[:nocc]
    return {"homo": float(occ[-1]), "lumo": float(eps[nocc]),
            "n_occ_above_zero": int((occ > 0).sum()), "n_occ": nocc}


def main(run_dir: str, out_dir: str, variant: str) -> int:
    import psi4

    from molechestra import broken_symmetry as B

    run = Path(run_dir).resolve()
    esp_dir = run / "psi4" / "esp"
    t = json.loads((esp_dir / "esp.json").read_text())
    ref = json.loads((esp_dir / "esp_res.json").read_text())
    head, mk = read_mk_esp(run / "SITE_large_mk.esp")

    pts = np.asarray(ref["puntos"])                       # angstrom
    # the grid of esp_res.json IS the grid of SITE_large_mk.esp, in order
    d_xyz = np.abs(pts / BOHR - mk[:, 1:]).max()
    d_esp = np.abs(np.asarray(ref["esp"]) - mk[:, 0]).max()
    if d_xyz > 1e-4 or d_esp > 1e-5:
        raise SystemExit(f"grid mismatch: max dxyz {d_xyz} bohr, desp {d_esp}")

    work = Path(out_dir).resolve() / variant
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    psi4.core.set_output_file(str(work / "psi4.out"), False)
    psi4.set_memory(t.get("memoria", "10 GB"))
    psi4.set_num_threads(int(os.environ.get("F341_THREADS", "10")))
    psi4.core.IOManager.shared_object().set_default_path(str(work))
    psi4.core.clean_options()
    opts = {"basis": t["base"], "scf_type": "df", "maxiter": 300,
            "reference": "uks", "guess": "read",
            "dft_radial_points": 99, "dft_spherical_points": 590,
            "d_convergence": 1e-8, "e_convergence": 1e-10,
            # stability analysis is not combined with PCM here; the state
            # is checked by the Fe spin signs below (F260 pattern)
            "stability_analysis": "none"}
    opts.update(dict((t.get("bs") or {}).get("scf") or t.get("scf") or {}))
    opts.update(solvent_options(variant))
    eq18 = None
    if is_eq18(variant):
        spec = importlib.util.spec_from_file_location(
            "f680_ddx_eq18", Path(__file__).resolve().parent / "f680_ddx_eq18.py")
        eq18 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(eq18)
        eq18.install()
    psi4.set_options(opts)
    if variant != "gas" and not is_ddx(variant):
        psi4.pcm_helper(pcm_input(variant))

    body = [f"{t['carga']} {t['mult']}"]
    body += [f"{s} {x:.10f} {y:.10f} {z:.10f}"
             for s, (x, y, z) in zip(t["simbolos"], t["xyz"])]
    body += ["units angstrom", "symmetry c1", "no_reorient", "no_com"]
    mol = psi4.geometry("\n".join(body))
    prefix = os.path.split(os.path.abspath(
        psi4.core.get_writer_file_prefix(mol.name())))[1]
    shutil.copyfile(esp_dir / "esp_bs_guess.npy", work / f"{prefix}.180.npy")

    t0 = time.time()
    e, wfn = psi4.energy(t["metodo"], molecule=mol, return_wfn=True)
    t_scf = time.time() - t0
    txt = (work / "psi4.out").read_text(errors="replace")
    if "defaulting to SAD guess" in txt:
        raise SystemExit("Psi4 did not read the guess orbitals")

    basis = wfn.basisset()
    centre = [basis.function_to_center(m) for m in range(basis.nbf())]
    spins = B.spin_populations(wfn.S().to_array(), wfn.Da().to_array(),
                               wfn.Db().to_array(), centre, len(t["simbolos"]))
    atoms = B.flip_atoms(t["simbolos"], t["bs"]["flip"])
    bad = B.check_signs(spins, t["simbolos"], atoms)
    fe = {str(i + 1): round(spins[i], 3)
          for i, s in enumerate(t["simbolos"]) if s.upper() == "FE"}
    if bad:
        raise SystemExit(f"left the broken-symmetry state: {bad}; {fe}")

    (work / "grid.dat").write_text(
        "\n".join("{:.10f} {:.10f} {:.10f}".format(*p) for p in pts) + "\n")
    psi4.oeprop(wfn, "GRID_ESP")
    esp = np.loadtxt(work / "grid_esp.dat").reshape(-1)
    if len(esp) != len(pts):
        raise SystemExit(f"{len(esp)} ESP values for {len(pts)} points")

    with open(work / "site.esp", "w") as f:
        f.write("\n".join(head) + "\n")
        for v, (x, y, z) in zip(esp, mk[:, 1:]):
            f.write(f"{v:16.7E}{x:16.7E}{y:16.7E}{z:16.7E}\n")

    ea = wfn.epsilon_a().to_array()
    eb = wfn.epsilon_b().to_array()
    s2 = None
    for ln in txt.splitlines():
        if "@S^2 Observed:" in ln:
            s2 = float(ln.split()[-1])
    diff = esp - np.asarray(ref["esp"])
    summary = {
        "variant": variant, "energy": float(e),
        "energy_gas_reference": ref["energia"],
        "fe_spins": fe, "fe_spins_gas_reference": ref["espines_fe"],
        "s2": s2, "alpha": orbital_stats(ea, wfn.nalpha()),
        "beta": orbital_stats(eb, wfn.nbeta()),
        "esp_vs_gas_rms_au": float(np.sqrt((diff ** 2).mean())),
        "esp_vs_gas_max_au": float(np.abs(diff).max()),
        "npoints": len(pts), "seconds_scf": round(t_scf, 1),
        "psi4": psi4.__version__,
    }
    for key, var in (("pcm_polarization_energy", "PCM POLARIZATION ENERGY"),
                     ("dd_solvation_energy", "DD SOLVATION ENERGY")):
        if psi4.core.has_scalar_variable(var):
            summary[key] = float(psi4.core.variable(var))
    if is_ddx(variant):
        summary["ddx_options"] = ddx_options(variant)
        summary["pyddx"] = __import__("pyddx").__version__
    if eq18 is not None:
        from psi4.driver.procrouting.solvent import ddx as _ddx
        summary["f680_eq18"] = _ddx.DdxInterface.__name__
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(*sys.argv[1:]))
