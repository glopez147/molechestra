"""F733: Eq18DdxInterface without the per-block copies of Y and phi gives the
SAME numbers as the pre-F733 storage (`eq18_store = True`).

The 150/974 solute quadrature of fe3s4-red has 7.40e6 points: the copy of Y
(7.2 GB, lmax 10) and of phi (12.6 GB) on top of Psi4's own scaled_ylms
(7.2 GB) did not fit in the shared workstation's 31 GiB and the OOM killer stopped the run
before the first SCF cycle. The default now writes Y in place into Psi4's
scaled_ylms and re-evaluates phi per block at every call. Only memory and
time may change; these tests check that on a small anion where eq18 both moves
points to another sphere and drops points outside the cavity (CH3S-, UFF x 1.1,
the eq18 configuration of F680 R3).

Declared tolerance: 1e-12 Ha in the energy, 1e-12 au in every element of the
ddX Fock contribution and of the density, 1e-10 e in the MK charges. The two
storages run the same floating-point operations in the same order, so the
expected difference is exactly 0; the tolerance only allows for the last-bit
reordering a BLAS call could introduce. Psi4 runs with ONE thread so the SCF
itself is deterministic.

Needs Psi4 1.11 and pyddx (the GPU station or the shared workstation); skipped
elsewhere. pytest is not in the QM env of the shared workstation, so the file
also runs as a script:
`py.sh tests/test_f733_eq18_memory.py` prints the measured differences.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

try:
    import pytest
except ImportError:          # run as a script in the QM env (no pytest)
    pytest = None

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "fes_mcpb"

if pytest is not None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("psi4")
    pytest.importorskip("pyddx")
else:
    import numpy as np

TOL_E = 1e-12
TOL_MAT = 1e-12
TOL_Q = 1e-10

#: CH3S-, the Z-matrix guess of f680_small_anion.SPECIES (a fixed geometry,
#: not optimised: the test compares two storages, not a physical result)
CH3S = """-1 1
S
C 1 1.82
H 2 1.09 1 109.5
H 2 1.09 1 109.5 3 120.0
H 2 1.09 1 109.5 3 -120.0
symmetry c1
no_reorient
no_com"""


def _load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _setup(work):
    import psi4
    Path(work).mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    psi4.core.set_output_file(str(Path(work) / "psi4.out"), False)
    psi4.set_memory("2 GB")
    psi4.set_num_threads(1)
    psi4.core.IOManager.shared_object().set_default_path(str(work))
    psi4.core.clean_options()
    pcm = _load("f341_pcm_esp")
    sa = _load("f680_small_anion")
    mol = psi4.geometry(CH3S)
    opts = {"basis": sa.BASIS, "scf_type": "df", "maxiter": 300,
            "d_convergence": 1e-10, "e_convergence": 1e-12,
            **sa.ddx_options(pcm, 1.1, 4.0)}
    psi4.set_options(opts)
    return psi4, mol, sa


def _interfaces(psi4, mol):
    """The same molecule, basis and ddX options in the two storages."""
    from psi4.driver.procrouting.solvent import ddx
    eq = _load("f680_ddx_eq18")
    cls = eq._interface_class()
    basis = psi4.core.BasisSet.build(mol, "ORBITAL",
                                     psi4.core.get_global_option("BASIS"))
    opts = ddx.get_ddx_options(mol)
    ref = type("Eq18Stored", (cls,), {"eq18_store": True})(mol, opts, basis)
    new = cls(mol, opts, basis)
    return ref, new, basis


def operator_differences(work):
    """E_ddx and V_ddx of one density (the gas-phase SCF of the anion) from
    the two storages; the new one is called twice (phi is re-evaluated each
    time) to show nothing accumulates between calls."""
    psi4, mol, sa = _setup(work)
    from psi4.driver.procrouting.solvent import ddx
    saved = ddx.DdxInterface
    psi4.set_options({"ddx": False})
    _, wfn = psi4.energy(sa.METHOD, molecule=mol, return_wfn=True)
    psi4.set_options({"ddx": True})
    ref, new, _ = _interfaces(psi4, mol)
    assert ddx.DdxInterface is saved      # nothing installed globally
    D = wfn.Da().clone()
    D.add(wfn.Db())
    e_ref, v_ref, _ = ref.get_solvation_contributions(D)
    e_new, v_new, _ = new.get_solvation_contributions(D)
    e_new2, v_new2, _ = new.get_solvation_contributions(D)
    return {"moved": new.eq18_counts["moved"],
            "dropped": new.eq18_counts["dropped"],
            "counts_equal": ref.eq18_counts == new.eq18_counts,
            "E_ref": e_ref, "dE": abs(e_new - e_ref),
            "dE_second_call": abs(e_new2 - e_ref),
            "dV": float(np.abs(v_new.np - v_ref.np).max()),
            "dV_second_call": float(np.abs(v_new2.np - v_ref.np).max()),
            # revisor: if Psi4 ever handed out copies the numbers would not
            # change but the memory of F733 would come back
            "y_is_view_new": all(np.shares_memory(b[1], y.np) for b, y in
                                 zip(new.eq18_blocks, new.scaled_ylms)),
            "y_is_copy_ref": not any(np.shares_memory(b[1], y.np) for b, y in
                                     zip(ref.eq18_blocks, ref.scaled_ylms)),
            "phi_stored_new": sum(b[4] is not None for b in new.eq18_blocks),
            "phi_stored_ref": sum(b[4] is not None for b in ref.eq18_blocks)}


def scf_differences(work):
    """A full eq18 SCF with each storage: total energy, ddX solvation energy,
    alpha/beta densities and MK charges on the grid of molechestra.resp_worker."""
    import psi4  # noqa: F401  (imported for the side effect of _setup)
    sys.path.insert(0, str(ROOT))
    from molechestra.resp_worker import mk_grid
    from psi4.driver.procrouting.solvent import ddx
    saved = ddx.DdxInterface
    eq = _load("f680_ddx_eq18")
    out = {}
    try:
        for store in (True, False):
            psi4m, mol, sa = _setup(Path(work) / f"store_{store}")
            cls = eq._interface_class()
            ddx.DdxInterface = type("Eq18Run", (cls,), {"eq18_store": store})
            e, wfn = psi4m.energy(sa.METHOD, molecule=mol, return_wfn=True)
            xyz = np.asarray(mol.geometry().np) * sa.BOHR
            sym = [mol.symbol(i) for i in range(mol.natom())]
            pts = np.asarray(mk_grid(sym, xyz.tolist()), float)
            D = wfn.Da().clone()
            D.add(wfn.Db())
            mints = psi4m.core.MintsHelper(wfn.basisset())
            v_el = mints.electrostatic_potential_value(
                psi4m.core.Vector.from_array(np.ones(len(pts))),
                psi4m.core.Matrix.from_array(pts / sa.BOHR), D).np
            z = np.array([mol.Z(i) for i in range(mol.natom())])
            r = np.linalg.norm(pts[:, None, :] / sa.BOHR
                               - xyz[None, :, :] / sa.BOHR, axis=2)
            esp = (z / r).sum(axis=1) + v_el
            out[store] = {"E": float(e),
                          "E_ddx": float(psi4m.core.variable(
                              "DD SOLVATION ENERGY")),
                          "Da": wfn.Da().np.copy(), "Db": wfn.Db().np.copy(),
                          "q": sa.mk_charges(xyz, pts, esp, -1.0),
                          "iters": int(psi4m.core.variable(
                              "SCF ITERATIONS"))}
    finally:
        ddx.DdxInterface = saved
    a, b = out[True], out[False]
    return {"E_ref": a["E"], "dE": abs(a["E"] - b["E"]),
            "dE_ddx": abs(a["E_ddx"] - b["E_ddx"]),
            "dDa": float(np.abs(a["Da"] - b["Da"]).max()),
            "dDb": float(np.abs(a["Db"] - b["Db"]).max()),
            "dq": float(np.abs(a["q"] - b["q"]).max()),
            "iters": (a["iters"], b["iters"])}


def test_f733_operator_is_the_same_without_stored_phi(tmp_path):
    d = operator_differences(tmp_path)
    # the case exercises both branches of the eq18 map
    assert d["moved"] > 0 and d["dropped"] > 0 and d["counts_equal"]
    assert d["phi_stored_new"] == 0 and d["phi_stored_ref"] > 0
    assert d["y_is_view_new"] and d["y_is_copy_ref"]
    assert d["dE"] <= TOL_E and d["dE_second_call"] <= TOL_E
    assert d["dV"] <= TOL_MAT and d["dV_second_call"] <= TOL_MAT


def test_f733_scf_is_the_same_without_stored_phi(tmp_path):
    d = scf_differences(tmp_path)
    assert d["iters"][0] == d["iters"][1]
    assert d["dE"] <= TOL_E and d["dE_ddx"] <= TOL_E
    assert d["dDa"] <= TOL_MAT and d["dDb"] <= TOL_MAT
    assert d["dq"] <= TOL_Q


if __name__ == "__main__":
    import json
    # kept on disk: Psi4 writes timer.dat into the cwd at exit
    base = Path(tempfile.mkdtemp(prefix="f733_eq18_"))
    (base / "op").mkdir()
    op = operator_differences(base / "op")
    print("operator", json.dumps(op))
    scf = scf_differences(base / "scf")
    print("scf", json.dumps(scf))
    ok = (op["moved"] > 0 and op["dropped"] > 0 and op["counts_equal"]
          and op["phi_stored_new"] == 0 and op["y_is_view_new"]
          and op["y_is_copy_ref"] and op["dE"] <= TOL_E
          and op["dE_second_call"] <= TOL_E and op["dV"] <= TOL_MAT
          and op["dV_second_call"] <= TOL_MAT
          and scf["iters"][0] == scf["iters"][1] and scf["dE"] <= TOL_E
          and scf["dE_ddx"] <= TOL_E and scf["dDa"] <= TOL_MAT
          and scf["dDb"] <= TOL_MAT and scf["dq"] <= TOL_Q)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
