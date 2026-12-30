"""f680_ddx_escaped_charge.py - F680: separate the two candidate mechanisms of
F640 (the ddCOSMO energy of ONE fixed fe3s4-red density does not settle with
lmax) without an SCF.

(i) escaped charge. ddX builds the solute term psi of sphere j by integrating
    the electron density over the Becke cell of atom j of a DFT grid with the
    weight (4 pi / (2l + 1)) (|x - x_j| / r_j)^l Y_lm (Stamm et al., Int. J.
    Quantum Chem. 2019, 119, e25669, eqs. 18-20; ddX `ddx_scaled_ylm` in
    pyddx-1.1.0/src/ddx_cinterface.f90). Points of the cell OUTSIDE sphere j
    weigh (d/r_j)^l, unbounded in l.
(ii) quadrature. The solute grid (Psi4 default 35 radial x 110 spherical)
    may be too coarse for l 12-13.

What it does, for each radii scaling and solute quadrature:
- `charge`: the electrons of every Becke cell that lie outside its own sphere
  and outside the union of spheres, and the moments sum w rho (d/r_j)^l
  inside / outside the own sphere (the size of what enters psi at order l);
- `series` (unless --charge-only): E_ddx of the fixed density for each lmax,
  with psi built from the full density (`none`, must reproduce Psi4's own
  DdxInterface, checked by a control case) and with the escaped points
  dropped (`own`: outside the own sphere; `union`: outside every sphere). If
  the masked series settles with lmax and the full one does not, the drift is
  the escaped charge (i); if neither settles until the quadrature is raised,
  it is (ii). The masked density is a diagnostic, not a model.

    python f680_ddx_escaped_charge.py RUN_DIR [--scalings 1.1,1.2]
        [--quads 35x110,75x302,99x590] [--lmax 6,8,10,12,14]
        [--lebedev 974] [--masks none,own,union,eq18] [--charge-only]

The density is the broken-symmetry guess of the MCPB run (esp_bs_guess.npy),
the same one F640 used (f640_ddx_fixed_density.py). One JSON line per result.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MOMENT_LS = (0, 6, 9, 12, 13, 14)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_quads(text: str) -> list[tuple[int, int]]:
    return [tuple(int(x) for x in q.split("x")) for q in text.split(",") if q]


def parse_ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x]


def parse_floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x]


def own_ratio(points, parent, centres, radii):
    """|x - x_j| / r_j of every grid point against the sphere of its own
    Becke cell j (the factor that ddX raises to the power l)."""
    d = np.linalg.norm(points - centres[parent], axis=1)
    return d / radii[parent]


def outside_union(points, centres, radii):
    """True where a point lies outside every sphere (outside the cavity)."""
    d = np.linalg.norm(points[:, None, :] - centres[None, :, :], axis=2)
    return (d > radii[None, :]).all(axis=1)


def eq18_sphere(points, parent, centres, radii):
    """Sphere each point is integrated with under Stamm et al. 2019 eqs.
    16-18 (E_s = 1/2 f sum_j int_{Omega_j} rho theta_j W_j, i.e. over the
    cavity only, with W_j used inside Omega_j): its own Becke cell if it lies
    in its own sphere; otherwise the sphere that holds it most deeply (min
    d/r; any partition of unity is allowed by eq. 18); -1 outside the union
    (dropped, eq. 16)."""
    ratio = (np.linalg.norm(points[:, None, :] - centres[None, :, :], axis=2)
             / radii[None, :])
    target = np.where(ratio.min(axis=1) <= 1.0, ratio.argmin(axis=1), -1)
    own = ratio[np.arange(len(points)), parent] <= 1.0
    return np.where(own, parent, target)


def point_mask(mode: str, ratio, union):
    """Weight (1/0) of every point in the psi integral: `none` keeps all,
    `own` drops the points outside their own sphere, `union` only those
    outside every sphere."""
    if mode == "none":
        return np.ones_like(ratio)
    if mode == "own":
        return (ratio <= 1.0).astype(float)
    if mode == "union":
        return (~union).astype(float)
    raise ValueError(f"unknown mask {mode}")


def charge_report(points, parent, w_rho, centres, radii, ls=MOMENT_LS,
                  labels=None):
    """Electrons (sum of w rho) of the grid, outside the own sphere, outside
    the union, per sphere, and the l moments inside / outside."""
    ratio = own_ratio(points, parent, centres, radii)
    out_own = ratio > 1.0
    out_uni = outside_union(points, centres, radii)
    n = len(radii)
    per = np.bincount(parent[out_own], weights=w_rho[out_own], minlength=n)
    labels = labels or [""] * n
    moments = {}
    for ell in ls:
        f = ratio ** ell
        ins = float((w_rho * f)[~out_own].sum())
        out = float((w_rho * f)[out_own].sum())
        moments[str(ell)] = {"inside": ins, "outside": out,
                             "frac_outside": out / (ins + out)}
    return {"n_electrons": float(w_rho.sum()),
            "outside_own": float(w_rho[out_own].sum()),
            "outside_union": float(w_rho[out_uni].sum()),
            "max_ratio": float(ratio.max()),
            "per_sphere_outside_own": {f"{i + 1}{labels[i]}": float(per[i])
                                       for i in range(n)},
            "moments": moments}


def _system(run: Path):
    import psi4
    esp_dir = run / "psi4" / "esp"
    t = json.loads((esp_dir / "esp.json").read_text())
    body = [f"{t['carga']} {t['mult']}"]
    body += [f"{s} {x:.10f} {y:.10f} {z:.10f}"
             for s, (x, y, z) in zip(t["simbolos"], t["xyz"])]
    body += ["units angstrom", "symmetry c1", "no_reorient", "no_com"]
    mol = psi4.geometry("\n".join(body))
    guess = psi4.core.Wavefunction.from_file(str(esp_dir / "esp_bs_guess.npy"))
    D = guess.Da().clone()
    D.add(guess.Db())
    return t, mol, D


def _grid(mol, basis, D, opts):
    """Points, weights, density and parent atom of the ddX solute grid
    (Psi4 DdxInterface: DFTGrid with the DDX grid options, ATOMIC blocks)."""
    from psi4 import core
    g = opts["grid"]
    grid = core.DFTGrid.build(mol, basis,
                              {k: v for k, v in g.items() if isinstance(v, int)},
                              {k: v for k, v in g.items() if isinstance(v, str)})
    bf = core.BasisFunctions(basis, grid.max_points(), grid.max_functions())
    Dn = D.np
    blocks = []
    for b in grid.blocks():
        bf.compute_functions(b)
        idx = np.asarray(b.functions_local_to_global())
        npt = b.npoints()
        phi = bf.basis_values()["PHI"].np[:npt, :len(idx)]
        rho = np.einsum("pi,ij,pj->p", phi, Dn[np.ix_(idx, idx)], phi)
        xyz = np.column_stack([b.x().np, b.y().np, b.z().np])
        blocks.append((b.parent_atom(), xyz, b.w().np * rho))
    return blocks


def _series(blocks, opts, mol, basis, D, lmaxes, masks, centres, radii, tag):
    import pyddx
    from psi4 import core
    mints = core.MintsHelper(basis)
    eps = opts["dielectric"]["solvent_epsilon"]
    feps = (eps - 1.0) / eps
    zq = np.array([mol.Z(i) for i in range(mol.natom())]).reshape(1, -1) \
        / np.sqrt(4 * np.pi)
    phi = cav = None
    for lmax in lmaxes:
        t0 = time.time()
        model = pyddx.Model(**{**opts["model"], "lmax": lmax},
                            solvent_epsilon=eps)
        if model.required_phi_derivative_order(compute_forces=False) != 0:
            raise SystemExit("ddCOSMO energy expected to need phi only")
        if cav is None or cav.shape != model.cavity.shape or \
                np.abs(cav - model.cavity).max() > 1e-12:
            cav = np.array(model.cavity)
            ones = core.Vector.from_array(np.ones(model.n_cav))
            phi_el = mints.electrostatic_potential_value(
                ones, core.Matrix.from_array(cav.T), D).np
            phi = phi_el + model.multipole_electrostatics(zq)["phi"]
        psi_nuc = model.multipole_psi(zq)
        psi = {m: np.zeros((model.n_basis, model.n_spheres)) for m in masks}
        for j, xyz, w_rho in blocks:
            ylm = np.empty((len(xyz), model.n_basis))
            for i, x in enumerate(xyz):
                model.scaled_ylm(x, j, out=ylm[i, :])
            ratio = np.linalg.norm(xyz - centres[j], axis=1) / radii[j]
            uni = outside_union(xyz, centres, radii)
            for m in masks:
                if m == "eq18":
                    continue
                psi[m][:, j] -= ylm.T @ (w_rho * point_mask(m, ratio, uni))
            if "eq18" in masks:
                tgt = eq18_sphere(xyz, np.full(len(xyz), j), centres, radii)
                keep = tgt == j
                psi["eq18"][:, j] -= ylm[keep].T @ w_rho[keep]
                one = np.empty(model.n_basis)
                for i in np.flatnonzero((tgt >= 0) & (tgt != j)):
                    model.scaled_ylm(xyz[i], int(tgt[i]), out=one)
                    psi["eq18"][:, tgt[i]] -= w_rho[i] * one
        for m in masks:
            state = pyddx.State(model, psi[m] + psi_nuc, phi, None)
            state.fill_guess(**opts["solver"])
            state.fill_guess_adjoint(**opts["solver"])
            state.solve(**opts["solver"])
            state.solve_adjoint(**opts["solver"])
            print(json.dumps({"kind": "series", **tag, "lmax": lmax,
                              "mask": m, "n_cav": int(model.n_cav),
                              "E_ddx": feps * state.energy(),
                              "seconds": round(time.time() - t0, 1)}),
                  flush=True)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--scalings", default="1.1,1.2")
    ap.add_argument("--quads", default="35x110,75x302,99x590")
    ap.add_argument("--lmax", default="6,8,10,12,14")
    ap.add_argument("--lebedev", type=int, default=974)
    ap.add_argument("--masks", default="none,own,union,eq18")
    ap.add_argument("--charge-only", action="store_true")
    a = ap.parse_args(argv)

    import psi4
    from psi4.driver.procrouting.solvent import ddx

    pcm = _load("f341_pcm_esp")
    t, mol, D = _system(Path(a.run_dir).resolve())
    psi4.core.set_output_file(os.devnull, False)
    psi4.set_memory(t.get("memoria", "10 GB"))
    psi4.set_num_threads(int(os.environ.get("F341_THREADS", "4")))
    labels = list(t["simbolos"])
    masks = a.masks.split(",")
    for s in parse_floats(a.scalings):
        for nr, ns in parse_quads(a.quads):
            psi4.core.clean_options()
            psi4.set_options({"basis": t["base"], **pcm.DDX_BASE,
                              "ddx_radii_scaling": s,
                              "ddx_solute_radial_points": nr,
                              "ddx_solute_spherical_points": ns,
                              "ddx_n_lebedev": a.lebedev})
            basis = psi4.core.BasisSet.build(mol, "ORBITAL", t["base"])
            if basis.nbf() != D.rows(0):
                raise SystemExit(f"basis {basis.nbf()} != density {D.rows(0)}")
            opts = ddx.get_ddx_options(mol)
            centres = np.asarray(opts["model"]["sphere_centres"]).T
            radii = np.asarray(opts["model"]["sphere_radii"])
            t0 = time.time()
            blocks = _grid(mol, basis, D, opts)
            pts = np.concatenate([b[1] for b in blocks])
            par = np.concatenate([[b[0]] * len(b[1]) for b in blocks])
            wr = np.concatenate([b[2] for b in blocks])
            tag = {"scaling": s, "quad": f"{nr}x{ns}", "lebedev": a.lebedev}
            print(json.dumps({"kind": "charge", **tag, "npoints": int(len(wr)),
                              **charge_report(pts, par.astype(int), wr,
                                              centres, radii, labels=labels),
                              "seconds": round(time.time() - t0, 1)}),
                  flush=True)
            if not a.charge_only:
                _series(blocks, opts, mol, basis, D, parse_ints(a.lmax),
                        masks, centres, radii, tag)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
