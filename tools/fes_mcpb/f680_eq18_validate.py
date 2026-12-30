"""f680_eq18_validate.py - F680 (d): the checks any new solvent operator has
to pass before it is used (criteria of the 2026-12-11 decision).

1. small system (water): the eq18 SCF reproduces Psi4's own ddCOSMO when no
   charge escapes (radii scaled 2.0: the density beyond the spheres is
   negligible) and differs only by what escapes at the usual 1.1;
2. variational consistency: (E(D + hX) - E(D - hX)) / 2h against
   sum_ij V_ij X_ij for a random symmetric X, with Psi4's operator and with
   eq18, on the water density and (optional) on the fixed fe3s4-red density
   of F640/F680.

    python f680_eq18_validate.py [RUN_DIR]

One JSON line per result.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WATER = """0 1
O 0.000000 0.000000 0.117300
H 0.000000 0.757200 -0.469200
H 0.000000 -0.757200 -0.469200
units angstrom
symmetry c1
no_reorient
no_com"""


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fd_check(iface, D, h=1e-4, seed=42):
    """Central difference of E_ddx along a random symmetric direction X,
    against <V, X> (V = dE/dD with D the total density, as Psi4 adds V to
    both Fock matrices)."""
    from psi4 import core
    rng = np.random.default_rng(seed)
    X = rng.normal(size=D.np.shape)
    X = 0.5 * (X + X.T)
    X *= 1.0 / np.abs(X).max()
    E0, V, _ = iface.get_solvation_contributions(D)

    def energy(sign):
        Dp = core.Matrix.from_array(D.np + sign * h * X)
        return iface.get_solvation_contributions(Dp)[0]

    fd = (energy(+1) - energy(-1)) / (2 * h)
    an = float((V.np * X).sum())
    return {"E": E0, "fd": fd, "analytic": an,
            "rel_err": abs(fd - an) / max(abs(an), 1e-300)}


def main(argv):
    import psi4
    from psi4.driver.procrouting.solvent import ddx

    pcm = _load("f341_pcm_esp")
    eq = _load("f680_ddx_eq18")
    std_cls = ddx.DdxInterface
    eq_cls = eq._interface_class()
    psi4.core.set_output_file("validate_psi4.out", False)
    psi4.set_num_threads(int(os.environ.get("F341_THREADS", "4")))
    psi4.set_memory("4 GB")

    # 1. water SCF, Psi4's ddCOSMO against eq18
    for scale in (1.1, 2.0):
        res = {}
        for name, cls in (("psi4", std_cls), ("eq18", eq_cls)):
            psi4.core.clean_options()
            psi4.core.clean()
            psi4.set_options({"basis": "6-31G*", "scf_type": "df",
                              "reference": "rks", "d_convergence": 1e-8,
                              "e_convergence": 1e-10,
                              **pcm.DDX_BASE, "ddx_radii_scaling": scale})
            ddx.DdxInterface = cls
            mol = psi4.geometry(WATER)
            e, wfn = psi4.energy("b3lyp", molecule=mol, return_wfn=True)
            res[name] = {"E": e, "E_ddx": psi4.core.variable(
                "DD SOLVATION ENERGY"), "iters": int(
                psi4.core.variable("SCF ITERATIONS"))}
            if name == "eq18":
                res[name]["counts"] = wfn.ddx.eq18_counts
            if name == "psi4":
                D = wfn.Da().clone()
                D.add(wfn.Db())
                opts = ddx.get_ddx_options(mol)
                fd = {}
                for n2, c2 in (("psi4", std_cls), ("eq18", eq_cls)):
                    iface = c2(molecule=mol, options=opts,
                               basisset=wfn.basisset())
                    fd[n2] = fd_check(iface, D)
                print(json.dumps({"kind": "fd", "system": "water",
                                  "scaling": scale, **fd}), flush=True)
        ddx.DdxInterface = std_cls
        print(json.dumps({"kind": "scf", "system": "water", "scaling": scale,
                          **res, "dE_eq18_minus_psi4": res["eq18"]["E"]
                          - res["psi4"]["E"]}), flush=True)

    # 2. fixed fe3s4-red density (F640/F680), FD only
    if argv:
        run = Path(argv[0]).resolve()
        esp_dir = run / "psi4" / "esp"
        t = json.loads((esp_dir / "esp.json").read_text())
        psi4.core.clean_options()
        body = [f"{t['carga']} {t['mult']}"]
        body += [f"{s} {x:.10f} {y:.10f} {z:.10f}"
                 for s, (x, y, z) in zip(t["simbolos"], t["xyz"])]
        body += ["units angstrom", "symmetry c1", "no_reorient", "no_com"]
        mol = psi4.geometry("\n".join(body))
        guess = psi4.core.Wavefunction.from_file(
            str(esp_dir / "esp_bs_guess.npy"))
        D = guess.Da().clone()
        D.add(guess.Db())
        for lmax in (8, 12):
            psi4.core.clean_options()
            psi4.set_options({"basis": t["base"],
                              **pcm.ddx_options("ddx_eps4_eq18_l10"),
                              "ddx_lmax": lmax})
            basis = psi4.core.BasisSet.build(mol, "ORBITAL", t["base"])
            opts = ddx.get_ddx_options(mol)
            fd = {}
            for n2, c2 in (("psi4", std_cls), ("eq18", eq_cls)):
                iface = c2(molecule=mol, options=opts, basisset=basis)
                fd[n2] = fd_check(iface, D)
            print(json.dumps({"kind": "fd", "system": "fe3s4-red",
                              "lmax": lmax, **fd}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
