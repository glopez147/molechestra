"""f680_ddx_eq18.py - F680 (d): ddCOSMO with the solute term integrated over
the cavity only, as Stamm et al. define the energy (Int. J. Quantum Chem.
2019, 119, e25669, eqs. 16 and 18: E_s = 1/2 f(eps) sum_j int_{Omega_j}
rho theta_j W_j), instead of Psi4 1.11's DFT-grid shortcut (eqs. 19-20), which
integrates the whole Becke cell of atom j with W_j and so weights the density
outside sphere j by (d/r_j)^l, unbounded in l (F680, part b). Nottoli et al.,
WIREs Comput. Mol. Sci. 2024, 14, e1726, sec. 2.1: "any electronic charge on
the complement of Omega is lost".

Each point of Psi4's ddX solute grid is integrated with the sphere of its own
Becke cell if it lies inside it, otherwise with the sphere that holds it most
deeply, and dropped if it lies outside every sphere (`eq18_sphere` of
f680_ddx_escaped_charge.py). The same map gives psi (energy) and eta (Fock),
so the Fock term stays the derivative of the energy.

Use: `install()` before psi4.energy replaces, in this process only,
psi4.driver.procrouting.solvent.ddx.DdxInterface (the name proc.py looks up)
by Eq18DdxInterface. The installed Psi4 is not modified.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def eq18_psi(Y, tgt, wr, n_sph):
    """psi[lm, t] = -sum over points p with target t of w_p rho_p Y_p[lm]
    (electrons enter with a minus sign, as in Psi4's dd_density_integral);
    points with target -1 (outside the cavity) are dropped."""
    psi = np.zeros((Y.shape[1], n_sph))
    keep = tgt >= 0
    np.add.at(psi.T, tgt[keep], -(Y[keep] * wr[keep, None]))
    return psi


def eq18_eta(Y, tgt, x):
    """eta_p = Y_p . x[:, target(p)] (0 outside the cavity): the weight of
    the Fock integral, adjoint of eq18_psi."""
    eta = np.zeros(len(tgt))
    keep = tgt >= 0
    eta[keep] = np.einsum("pl,lp->p", Y[keep], x[:, tgt[keep]])
    return eta


def _interface_class():
    import pyddx
    from psi4 import core
    from psi4.driver.procrouting.solvent import ddx

    esc = _load("f680_ddx_escaped_charge")

    class Eq18DdxInterface(ddx.DdxInterface):
        #: F733: with the default (False) the eq18 Y of each block is
        #: written IN PLACE into Psi4's own `scaled_ylms` (nothing else reads
        #: them: get_solvation_contributions is overridden here and Psi4 1.11
        #: has no ddX gradient) and the basis functions phi are re-evaluated
        #: block by block at every call, instead of keeping a copy of Y and
        #: of phi per block. Same numbers, less memory: fe3s4-red at 150/974
        #: has 7.40e6 solute points, 7.2 GB of Y (lmax 10) and 12.6 GB of
        #: phi, which with Psi4's 7.2 GB of scaled_ylms did not fit in 31 GiB
        #: (F733). True keeps the pre-F733 storage: the reference of the
        #: equality test (tests/test_f733_eq18_memory.py).
        eq18_store = False

        def __init__(self, molecule, options, basisset):
            super().__init__(molecule, options, basisset)
            centres = np.asarray(self.model.sphere_centres).T
            radii = np.asarray(self.model.sphere_radii)
            nb = self.model.n_basis
            self.eq18_bf = core.BasisFunctions(basisset,
                                               self.dftgrid.max_points(),
                                               self.dftgrid.max_functions())
            self.eq18_blocks = []
            n_moved = n_drop = 0
            one = np.empty(nb)
            for block, ylm in zip(self.dftgrid.blocks(), self.scaled_ylms):
                j = block.parent_atom()
                xyz = np.column_stack([block.x().np, block.y().np,
                                       block.z().np])
                tgt = esc.eq18_sphere(xyz, np.full(len(xyz), j), centres,
                                      radii)
                # (npts, nb), sphere j: a copy (pre-F733) or a view of
                # Psi4's matrix, rewritten in place (F733)
                Y = np.array(ylm.np.T) if self.eq18_store else ylm.np.T
                Y[tgt < 0] = 0.0
                for i in np.flatnonzero((tgt >= 0) & (tgt != j)):
                    self.model.scaled_ylm(xyz[i], int(tgt[i]), out=one)
                    Y[i] = one
                n_moved += int(((tgt >= 0) & (tgt != j)).sum())
                n_drop += int((tgt < 0).sum())
                idx = np.asarray(block.functions_local_to_global())
                phi = self._eq18_phi(block, len(xyz), len(idx)) \
                    if self.eq18_store else None
                self.eq18_blocks.append((block, Y, tgt, idx, phi,
                                         block.w().np.copy()))
            self.eq18_counts = {"moved": n_moved, "dropped": n_drop}
            how = ("Y and phi copied" if self.eq18_store
                   else "Y in place, phi per call")
            core.print_out(f"\n  F680 eq18 integration: {n_moved} grid points "
                           f"moved to the sphere that holds them, {n_drop} "
                           f"outside the cavity dropped (F733: {how})\n")

        def _eq18_phi(self, block, npts, nloc):
            # basis functions of one block, as a contiguous copy (the same
            # array the pre-F733 code kept)
            self.eq18_bf.compute_functions(block)
            return np.array(self.eq18_bf.basis_values()["PHI"].np[:npts,
                                                                   :nloc])

        def eq18_psi_el(self, Dn):
            psi = np.zeros((self.model.n_basis, self.model.n_spheres))
            for block, Y, tgt, idx, phi, w in self.eq18_blocks:
                if phi is None:
                    phi = self._eq18_phi(block, len(tgt), len(idx))
                rho = np.einsum("pi,ij,pj->p", phi, Dn[np.ix_(idx, idx)], phi)
                psi += eq18_psi(Y, tgt, w * rho, self.model.n_spheres)
            return psi

        def get_solvation_contributions(self, density_matrix, state=None,
                                        elec_only=False, nonequilibrium=False):
            # Psi4 1.11 DdxInterface.get_solvation_contributions with psi and
            # eta from the eq18 map; everything else as in Psi4
            D = density_matrix.transpose()
            D.add(density_matrix)
            D.scale(0.5)
            psi = self.eq18_psi_el(D.np)
            dummy = core.Vector.from_array(np.ones(self.model.n_cav))
            cavcoords = core.Matrix.from_array(self.model.cavity.T)
            phi = self.mints.electrostatic_potential_value(dummy, cavcoords,
                                                           D).np
            if self.model.required_phi_derivative_order(
                    compute_forces=False) > 0:
                raise ValueError("F680 eq18: only ddCOSMO (phi only)")
            if not elec_only:
                psi += self.nuclear["psi"]
                phi += self.nuclear["phi"]
            if not nonequilibrium:
                model = self.model
            elif self.model_optical is None:
                raise ValueError("Non-equilibrium solvation not available")
            else:
                model = self.model_optical
            if state is None:
                state = pyddx.State(model, psi, phi, None)
                state.fill_guess(**self.op_solver)
                state.fill_guess_adjoint(**self.op_solver)
            else:
                state.update_problem(psi, phi, None)
            state.solve(**self.op_solver)
            state.solve_adjoint(**self.op_solver)
            fepsilon = 1.0
            if model.model == "cosmo":
                fepsilon = (model.solvent_epsilon - 1) / model.solvent_epsilon
            E_ddx = fepsilon * state.energy()
            x = np.asarray(state.x)
            eta = [core.Vector.from_array(eq18_eta(Y, tgt, x))
                   for _, Y, tgt, _, _, _ in self.eq18_blocks]
            V_ddx = self.numints.potential_integral(eta)
            extern = core.ExternalPotential()
            for xi_nj, pos_nj in zip(state.xi, model.cavity.T):
                extern.addCharge(xi_nj, pos_nj[0], pos_nj[1], pos_nj[2])
            V_ddx.add(extern.computePotentialMatrix(self.basisset))
            V_ddx.scale(-0.5 * fepsilon)
            return E_ddx, V_ddx, state

    return Eq18DdxInterface


def install():
    """Replace DdxInterface in this process; returns the class installed."""
    from psi4.driver.procrouting.solvent import ddx
    cls = _interface_class()
    ddx.DdxInterface = cls
    return cls
