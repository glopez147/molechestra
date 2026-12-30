"""MCPB.py <-> Psi4 bridge (molechestra/mcpb.py).

What these tests CANNOT show without QM was verified on the GPU station (RTX 5080) against the
official MCPB.py tutorial (1OKL), see ANALISIS.md: with the Gaussian Hessian
trimmed to the active atoms, MCPB gives a frcmod IDENTICAL to the one from the
full Hessian.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from molechestra import mcpb

COM_SMALL = """%Chk=X_small_opt.chk
%Mem=3000MB
%NProcShared=2
# B3LYP/6-31G* Geom=PrintInputOrient Integral=(Grid=UltraFine) Opt
SCF=XQC

CLR

1  1
Zn        0.000    0.000    0.000
S         2.300    0.000    0.000
C         3.100    1.500    0.000
H         4.100    1.500    0.300
N        -2.050    0.000    0.000

"""

COM_LARGE = """%Chk=X_large_mk.chk
# B3LYP/6-31G* Integral=(Grid=UltraFine) Pop(MK,ReadRadii) SCF=XQC
IOp(6/33=2)

CLR

0  1
Zn      0    0.000    0.000    0.000
S      -1    2.300    0.000    0.000
H       0    3.000    0.700    0.000

Zn 1.456 !VDW radius of Zn2+ from Smith et al. JCTC 2023, 19, 2064

Zn 1.456 !VDW radius of Zn2+ from Smith et al. JCTC 2023, 19, 2064

"""


def test_read_com_small_model(tmp_path):
    f = tmp_path / "X_small_opt.com"
    f.write_text(COM_SMALL)
    m = mcpb.read_com(f)
    assert (m["metodo"], m["base"], m["carga"], m["mult"]) == \
        ("B3LYP", "6-31G*", 1, 1)
    assert m["simbolos"] == ["Zn", "S", "C", "H", "N"] and m["opt"]
    assert m["xyz"][4] == [-2.05, 0.0, 0.0]


def test_read_com_large_model_with_frozen_atoms_and_commented_radius(tmp_path):
    """AmberTools 26 writes 'Zn 1.456 !VDW radius ...': with the old reader
    the radius was lost and Zn was left with the default radius."""
    f = tmp_path / "X_large_mk.com"
    f.write_text(COM_LARGE)
    m = mcpb.read_com(f)
    assert m["simbolos"] == ["Zn", "S", "H"]
    assert m["xyz"][1] == [2.3, 0.0, 0.0]          # the '-1' is not a coordinate
    assert m["radios"] == {"ZN": 1.456} and not m["opt"]


def test_active_atoms_are_the_metal_and_its_surroundings():
    sim = ["Zn", "S", "C", "H", "N"]
    xyz = [[0, 0, 0], [2.3, 0, 0], [3.1, 1.5, 0], [4.1, 1.5, 0.3], [-2.05, 0, 0]]
    assert mcpb.active_atoms(sim, xyz, 2.8) == [0, 1, 4]


# --------------------------------------------------------------------------- #
# Round trip with what MCPB reads                                              #
# --------------------------------------------------------------------------- #
def _block(L, key):
    i = next(k for k, l in enumerate(L) if key in l)
    n = int(L[i].split()[-1])
    vals, j = [], i + 1
    while len(vals) < n:
        vals += [float(x) for x in L[j].split()]
        j += 1
    return vals


def test_fchk_round_trip(tmp_path):
    sim = ["Zn", "S"]
    xyz = [[0.1, 0.2, 0.3], [2.4, -0.1, 0.0]]
    n3 = 6
    H = [[(i + 1) * 0.01 + (j + 1) * 0.001 if i >= j else 0.0
          for j in range(n3)] for i in range(n3)]
    for i in range(n3):
        for j in range(i):
            H[j][i] = H[i][j]
    f = tmp_path / "X_small_opt.fchk"
    mcpb.write_fchk(f, sim, xyz, H)
    try:
        from pymsmt.mol.gauio import get_crds_from_fchk, get_matrix_from_fchk
        crds = get_crds_from_fchk(str(f), 2)
        M = get_matrix_from_fchk(str(f), n3)
    except ImportError:                       # no AmberTools on the PC
        L = f.read_text().splitlines()
        crds = _block(L, "Current cartesian coordinates")
        tri = _block(L, "Cartesian Force Constants")
        M = [[0.0] * n3 for _ in range(n3)]
        k = 0
        for a in range(n3):
            for b in range(a + 1):
                M[a][b] = M[b][a] = tri[k]
                k += 1
    assert crds[3] == pytest.approx(2.4 / mcpb.BOHR, rel=1e-7)
    assert all(M[i][j] == pytest.approx(H[i][j]) for i in range(n3)
               for j in range(n3))


def test_esp_log_round_trip(tmp_path):
    xyz = [[0.0, 0.0, 0.0], [2.3, 0.0, -1.25]]
    points = [[3.0, 1.0, 0.5], [-2.5, 0.0, 1.0], [0.0, -3.1, 0.0]]
    esp = [0.012345, -0.054321, 0.1]
    f = tmp_path / "X_large_mk.log"
    mcpb.write_esp_log(f, xyz, points, esp)
    try:
        from pymsmt.mol.gauio import get_esp_from_gau
    except ImportError:
        get_esp_from_gau = None
    if get_esp_from_gau:
        out = tmp_path / "X.esp"
        get_esp_from_gau(str(f), str(out))
        L = out.read_text().splitlines()
        assert L[0].split() == ["2", "3", "0"]
        v, x, _y, _z = (float(t) for t in L[3].split())
        assert v == pytest.approx(0.012345)
        assert x == pytest.approx(3.0 / mcpb.BOHR, rel=1e-5)
    else:
        L = f.read_text().splitlines()
        c = [l for l in L if "      Atomic Center" in l]
        assert float(c[1][52:62]) == -1.25            # MCPB columns
        # like MCPB: the potentials are read AFTER this header
        start = max(i for i, l in enumerate(L)
                  if "Electrostatic Properties (Atomic Units)" in l)
        fit = [l for l in L[start:] if " Fit " in l]
        assert [float(l.split()[-1]) for l in fit] == esp


def test_esp_log_with_more_than_9999_points(tmp_path):
    """F76: 5CPA has 47264 ESP points; with '{i:4d}' index 10000 shifted
    the coordinates by one column and MCPB (which reads them by columns
    32:42/42:52/52:62) died with "could not convert string to float"."""
    xyz = [[0.0, 0.0, 0.0], [2.3, 0.0, -1.25]]
    points = [[-10.013877, 20.497654, 2.419849 + k * 1e-6] for k in range(10050)]
    esp = [0.1] * len(points)
    f = tmp_path / "X_large_mk.log"
    mcpb.write_esp_log(f, xyz, points, esp)
    L = f.read_text().splitlines()
    for key, ref in (("      Atomic Center", xyz), ("     ESP Fit Center", points)):
        c = [l for l in L if key in l]
        assert len(c) == len(ref)
        for l, p in zip(c, ref):                     # MCPB columns
            assert (float(l[32:42]), float(l[42:52]), float(l[52:62])) == \
                pytest.approx(p, abs=1e-6)


def test_esp_log_coordinate_that_does_not_fit_the_column(tmp_path):
    """F76: a coordinate with |x| >= 100 A does not fit in F10.6 and would
    shift the columns just like a long index: abort instead of writing it
    wrong."""
    with pytest.raises(mcpb.StageError, match="column"):
        mcpb.write_esp_log(tmp_path / "X.log", [[0.0, 0.0, 0.0]],
                              [[-123.4, 0.0, 0.0]], [0.1])


def test_esp_log_positive_three_digit_coordinate_does_fit(tmp_path):
    """F76 (review): '123.400000' takes 10 characters and MCPB reads it
    fine; only negative three-digit values overflow F10.6."""
    f = tmp_path / "X.log"
    mcpb.write_esp_log(f, [[150.0, 0.0, 0.0]], [[123.4, 0.5, 0.0]], [0.1])
    c = [l for l in f.read_text().splitlines() if "     ESP Fit Center" in l]
    assert float(c[0][32:42]) == 123.4


def test_large_esp_does_not_request_more_points_than_fit_in_i5(tmp_path, monkeypatch):
    """F76 (review): the worker subsampled to 120000 points and the .log
    aborts with more than 99999 centres, AFTER hours of QM. It is given the
    cap."""
    seen = {}

    def _fake_launch(py, job, folder, name):
        seen.update(job)
        return "h"
    monkeypatch.setattr(mcpb, "_launch", _fake_launch)
    monkeypatch.setattr(mcpb, "_wait", lambda hs: [
        {"puntos": [], "esp": [], "segundos": {"scf": 0.0}}])
    mod = {"simbolos": ["Zn"] * 91, "xyz": [[0.0, 0.0, 0.0]] * 91, "carga": 0,
           "mult": 1, "metodo": "B3LYP", "base": "6-31G*", "radios": {}}
    mcpb.large_esp(Path("py"), mod, tmp_path, cores=1, memory="1 GB",
                    density=6.0)
    assert seen["max_puntos"] == 99999 - 91


def test_out_of_column_coordinates_are_detected_before_the_qm():
    """F76 (review): the large model is checked before launching the QM."""
    mcpb.check_columns([[0.0, 0.0, 0.0], [500.0, 1.0, 1.0]])
    with pytest.raises(mcpb.StageError, match="column"):
        mcpb.check_columns([[-100.5, 0.0, 0.0]])


# --------------------------------------------------------------------------- #
# Partial Hessian                                                             #
# --------------------------------------------------------------------------- #
def test_partial_hessian_rebuilds_the_active_columns(monkeypatch,
                                                           tmp_path):
    """With a known quadratic potential, central differences give the exact
    Hessian in the active columns and ZERO elsewhere."""
    import random
    random.seed(1)
    n = 4
    n3 = 3 * n
    A = [[random.uniform(-1, 1) for _ in range(n3)] for _ in range(n3)]
    Htrue = [[sum(A[i][k] * A[j][k] for k in range(n3)) for j in range(n3)]
             for i in range(n3)]
    x0 = [[0.0, 0.0, 0.0], [2.0, 0, 0], [0, 2.0, 0], [5.0, 5.0, 5.0]]

    def grad(xyz_ang):
        d = [(v - v0) / mcpb.BOHR for c, c0 in zip(xyz_ang, x0)
             for v, v0 in zip(c, c0)]
        return [sum(Htrue[i][j] * d[j] for j in range(n3)) for i in range(n3)]

    launched = []

    def fake_launch(py, job, folder, name):
        if job["tarea"] == "ref":                      # F131
            return {"energia": 0.0}, None
        res = {"resultados": [{"i": i, "grad": grad(g)}
                              for g, i in zip(job["geometrias"],
                                              job["indices"])]}
        launched.append(len(job["geometrias"]))
        return res, None

    monkeypatch.setattr(mcpb, "_launch", fake_launch)
    monkeypatch.setattr(mcpb, "_wait", lambda procs: [r for r, _ in procs])
    mod = {"simbolos": ["Zn", "S", "N", "C"], "xyz": x0, "carga": 0,
           "mult": 1, "metodo": "b3lyp", "base": "6-31g*"}
    active = [0, 1, 2]
    H = mcpb.partial_hessian(Path("py"), mod, active, tmp_path,
                              processes=2, cores=1, memory="1 GB")
    assert sum(launched) == 6 * len(active)
    act = {3 * a + k for a in active for k in range(3)}
    for i in range(n3):
        for j in range(n3):
            if i in act or j in act:
                assert H[i][j] == pytest.approx(Htrue[i][j], abs=1e-6)
            else:
                assert H[i][j] == 0.0
            assert H[i][j] == H[j][i]


def test_software_version_is_forced_to_g16(tmp_path):
    f = tmp_path / "x.in"
    f.write_text("group_name X\nsoftware_version gms\n")
    mcpb._force_g16(f)
    assert "software_version g16" in f.read_text()
    f.write_text("group_name X\n")
    mcpb._force_g16(f)
    assert f.read_text().strip().endswith("software_version g16")


def test_launch_with_relative_folder(tmp_path, monkeypatch):
    """5CPA: with a relative -o the worker (cwd=folder) received a relative
    job file and looked for w_X/mcpb/psi4/opt/w_X/mcpb/psi4/opt/opt.json."""
    import json
    import subprocess

    from molechestra import resp
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(resp, "qm_environment", dict)
    seen = {}

    def fake_popen(cmd, cwd=None, **kw):
        seen.update(cmd=cmd, cwd=cwd)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    _, _job_file = mcpb._launch(Path("py"), {"x": 1}, Path("w_X/mcpb/psi4/opt"),
                            "opt")
    arg = Path(seen["cmd"][-1])
    assert arg.is_absolute() and arg.exists()
    assert Path(seen["cwd"]).is_absolute()
    t = json.loads(arg.read_text(encoding="utf-8"))
    assert Path(t["carpeta"]).is_absolute() and Path(t["salida"]).is_absolute()


def test_opt_does_not_accept_steps_that_raise_the_energy(tmp_path, monkeypatch):
    """5CPA: with the optking defaults (no backsteps, 0.5 bohr steps) one
    step folded the Glu of the small model (+23 kcal/mol), was accepted and
    the optimisation got stuck for 200 iterations. The worker sets backsteps,
    short steps, dynamic_level and the Gaussian criterion."""
    import sys
    import types

    from molechestra import mcpb_worker
    options_set = {}
    fake = types.SimpleNamespace(
        set_options=lambda d: options_set.update(d), __version__="x",
        optimize=lambda method, molecule: -1.0)
    monkeypatch.setitem(sys.modules, "psi4", fake)
    monkeypatch.setattr(mcpb_worker, "_prepare", lambda *a, **k: None)
    mol = types.SimpleNamespace(geometry=lambda: types.SimpleNamespace(
        to_array=lambda: [[0.0, 0.0, 0.0]]))
    monkeypatch.setattr(mcpb_worker, "_molecule", lambda *a, **k: mol)
    t = {"simbolos": ["Zn"], "xyz": [[0, 0, 0]], "carga": 2, "mult": 1,
         "metodo": "b3lyp"}
    mcpb_worker.task_opt(t, tmp_path)
    assert options_set["consecutive_backsteps"] >= 1
    assert options_set["intrafrag_step_limit"] <= 0.25
    assert options_set["g_convergence"] == "gau" and options_set["dynamic_level"] >= 1
    assert options_set["opt_coordinates"] == "both"     # 5CPA, opt2 vs opt3
    mcpb_worker.task_opt(dict(t, opciones_opt={"g_convergence": "qchem"}),
                          tmp_path)
    assert options_set["g_convergence"] == "qchem"          # can be overridden


def test_unconverged_opt_restarts_from_the_last_geometry(tmp_path,
                                                              monkeypatch):
    """5CPA from scratch (2026-10-01): 200 steps with the forces already
    within 'gau' and the geometry sliding along a soft mode. It restarts (new
    Hessian) instead of throwing the run away; if the restarts run out, it
    fails."""
    import sys
    import types

    import pytest

    from molechestra import mcpb_worker

    class NoConverge(Exception):
        pass

    calls = []

    def optimize(method, molecule):
        calls.append(1)
        if len(calls) < 3:
            raise NoConverge
        return -2.0

    fake = types.SimpleNamespace(
        set_options=lambda d: None, __version__="x", optimize=optimize,
        OptimizationConvergenceError=NoConverge,
        core=types.SimpleNamespace(clean=lambda: None))
    monkeypatch.setitem(sys.modules, "psi4", fake)
    monkeypatch.setattr(mcpb_worker, "_prepare", lambda *a, **k: None)
    mol = types.SimpleNamespace(geometry=lambda: types.SimpleNamespace(
        to_array=lambda: [[0.0, 0.0, 0.0]]))
    monkeypatch.setattr(mcpb_worker, "_molecule", lambda *a, **k: mol)
    t = {"simbolos": ["Zn"], "xyz": [[0, 0, 0]], "carga": 2, "mult": 1,
         "metodo": "b3lyp"}
    r = mcpb_worker.task_opt(t, tmp_path)
    assert r["energia"] == -2.0 and r["reinicios"] == 2 and len(calls) == 3
    calls.clear()
    with pytest.raises(NoConverge):
        mcpb_worker.task_opt(dict(t, reinicios=1), tmp_path)
    assert len(calls) == 2


# --------------------------------------------------------------------------- #
# F131: the SCF of each displacement starts from the reference orbitals      #
# --------------------------------------------------------------------------- #
class _Psi4Matrix:
    """What the worker uses from a psi4.core.Matrix (one column per irrep)."""

    def __init__(self, *irreps):
        self._v = irreps

    def nirrep(self):
        return len(self._v)

    def rows(self, h):
        return len(self._v[h])

    def get(self, h, i, j):
        return self._v[h][i]


#: Psi4 1.11 defaults of the SCF options the worker reads (measured with
#: psi4.core.get_option in molechestra-qm, the GPU station, 2026-11-23)
_PSI4_SCF_DEFAULTS = {"SOSCF": 0, "DAMPING_PERCENTAGE": 0.0,
                      "LEVEL_SHIFT": 0.0, "LEVEL_SHIFT_CUTOFF": 0.01,
                      "GUESS": "AUTO", "STABILITY_ANALYSIS": "NONE",
                      "SOLVER_MAXITER": 100, "D_CONVERGENCE": 1e-06,
                      "E_CONVERGENCE": 1e-06}


def _fake_psi4_grads(tmp_path, monkeypatch, *, on_gradient=None,
                      eigenvalues=None):
    """A fake psi4 for task_grads/task_ref: records the options and the
    calls; `on_gradient(dest)` runs inside each gradient; `eigenvalues` are
    those of "SCF STABILITY EIGENVALUES" (F132)."""
    import sys
    import types

    from molechestra import mcpb_worker
    seen = {"opciones": {}, "gradientes": [], "energias": []}
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    dest = scratch / "psi.default.123.180.npy"

    class Wfn:
        def energy(self):
            return -1.0

        def to_file(self, f):
            Path(f).write_bytes(b"orbitales-ref")

        def has_variable(self, k):
            return k == "SCF STABILITY EIGENVALUES" and eigenvalues is not None

        def variable(self, k):
            assert self.has_variable(k)
            return _Psi4Matrix(eigenvalues)

    def energy(method, molecule, return_wfn):
        seen["energias"].append(dest.read_bytes() if dest.exists()
                                  else None)
        return -1.0, Wfn()

    def gradient(method, molecule, return_wfn):
        seen["gradientes"].append(dest.read_bytes() if dest.exists()
                                    else None)
        if on_gradient:
            on_gradient(dest)
        return types.SimpleNamespace(
            np=types.SimpleNamespace(reshape=lambda n: [0.0, 0.0, 0.0])), Wfn()

    core = types.SimpleNamespace(
        # F295: the worker wraps it around the reference SCF
        UHF=types.SimpleNamespace(stability_analysis=lambda self: False),
        clean=lambda: dest.unlink(missing_ok=True),
        variable=lambda k: 12.0,
        get_writer_file_prefix=lambda name: str(tmp_path / "psi.default.123"),
        IOManager=types.SimpleNamespace(shared_object=lambda: types.SimpleNamespace(
            get_default_path=lambda: str(scratch))),
        # F307/F309: what the ladder of SCF aids reads before the plain SCF
        get_option=lambda module, key: _PSI4_SCF_DEFAULTS[key],
        get_local_option=lambda module, key: _PSI4_SCF_DEFAULTS[key],
        has_local_option_changed=lambda module, key: False,
        set_local_option=lambda module, key, value: None,
        revoke_local_option_changed=lambda module, key: None)
    fake = types.SimpleNamespace(
        set_options=lambda d: seen["opciones"].update(d), __version__="x",
        gradient=gradient, core=core, energy=energy)
    monkeypatch.setitem(sys.modules, "psi4", fake)
    monkeypatch.setattr(mcpb_worker, "_prepare", lambda *a, **k: None)
    mol = types.SimpleNamespace(name=lambda: "default")
    monkeypatch.setattr(mcpb_worker, "_molecule", lambda *a, **k: mol)
    return seen, dest


def test_grads_start_from_the_reference_orbitals(tmp_path, monkeypatch):
    """F131 (1A6K, high-spin Fe(III)): each displacement started from SAD,
    took 106-197 iterations and one did not converge in 200. With `orbitales`
    the worker sets guess read and copies the reference orbitals to the
    file 180 that Psi4 reads, BEFORE each gradient."""
    from molechestra import mcpb_worker
    seen, _ = _fake_psi4_grads(tmp_path, monkeypatch, eigenvalues=[0.1])
    ref = tmp_path / "ref.npy"
    t = {"simbolos": ["Fe"], "carga": 0, "mult": 6, "metodo": "b3lyp",
         "geometrias": [[[0, 0, 0]], [[0, 0, 0.01]]], "indices": [[0, 1], [0, -1]]}
    r = mcpb_worker.task_ref(dict(t, xyz=[[0, 0, 0]], orbitales=str(ref)),
                              tmp_path)
    assert ref.read_bytes() == b"orbitales-ref" and r["energia"] == -1.0
    r = mcpb_worker.task_grads(dict(t, orbitales=str(ref)), tmp_path)
    assert seen["opciones"].get("guess") == "read"
    # both gradients saw the reference orbitals (and not those of the
    # previous displacement: clean() deletes the 180 between geometries)
    assert seen["gradientes"] == [b"orbitales-ref"] * 2
    assert [x["iteraciones"] for x in r["resultados"]] == [12, 12]


def test_grads_aborts_if_psi4_silently_falls_back_to_sad(tmp_path, monkeypatch):
    """If Psi4 does not find file 180 it falls back to SAD with only a warning
    in the .out (psi4 1.11, proc.py): the worker detects it and aborts."""
    from molechestra import mcpb_worker

    def falls_back_to_sad(dest):
        with open(tmp_path / "g.psi4.out", "a") as f:
            f.write(f" !!!  Unable to find file {dest}, defaulting to SAD "
                    "guess. !!!\n")
    _fake_psi4_grads(tmp_path, monkeypatch, on_gradient=falls_back_to_sad)
    ref = tmp_path / "ref.npy"
    ref.write_bytes(b"x")
    t = {"simbolos": ["Fe"], "carga": 0, "mult": 6, "metodo": "b3lyp",
         "nombre": "g", "geometrias": [[[0, 0, 0]]], "indices": [[0, 1]],
         "orbitales": str(ref)}
    with pytest.raises(SystemExit, match="SAD"):
        mcpb_worker.task_grads(t, tmp_path)


def test_reference_reports_the_observed_s2(tmp_path, monkeypatch):
    """F131 (review): the <S^2> of the reference is kept in its result, to
    see which state the displacements start from."""
    from molechestra import mcpb_worker
    _fake_psi4_grads(tmp_path, monkeypatch, eigenvalues=[0.1])
    (tmp_path / "ref.psi4.out").write_text(
        "   @S^2 Expected:                8.750000000E+00\n"
        "   @S^2 Observed:                8.912621986E+00\n")
    r = mcpb_worker.task_ref({"simbolos": ["Fe"], "xyz": [[0, 0, 0]],
                               "carga": 0, "mult": 6, "metodo": "b3lyp",
                               "orbitales": str(tmp_path / "o.npy")}, tmp_path)
    assert r["s2"] == pytest.approx(8.912621986)
    assert r["s2_esperado"] == pytest.approx(8.75)


def test_partial_hessian_runs_the_reference_once_and_reuses_it(monkeypatch,
                                                                tmp_path):
    """F131: one reference SCF at the undisplaced geometry (with all the
    cores), its orbitals go to every gradient worker, and resuming with the
    same geometry does not repeat it."""
    import json
    launched = []

    def fake_launch(py, job, folder, name):
        launched.append(dict(job, name_=name))
        if job["tarea"] == "ref":
            Path(folder).mkdir(parents=True, exist_ok=True)
            Path(job["orbitales"]).write_bytes(b"o")
            res = {"energia": -5.0, "iteraciones": 150, "estabilidad": [0.1]}
            (Path(folder) / f"{name}_res.json").write_text(json.dumps(res))
            (Path(folder) / f"{name}.json").write_text(json.dumps(job))
            return res, None
        return {"resultados": [{"i": i, "grad": [0.0] * 6, "energia": -5.0,
                                "iteraciones": 10}
                               for i in job["indices"]]}, None

    monkeypatch.setattr(mcpb, "_launch", fake_launch)
    monkeypatch.setattr(mcpb, "_wait", lambda procs: [r for r, _ in procs])
    mod = {"simbolos": ["Fe", "N"], "xyz": [[0.0, 0, 0], [2.0, 0, 0]],
           "carga": 0, "mult": 6, "metodo": "b3lyp", "base": "6-31g*"}
    mcpb.partial_hessian(Path("py"), mod, [0], tmp_path, processes=2,
                          cores=3, memory="1 GB")
    refs = [x for x in launched if x["tarea"] == "ref"]
    grads = [x for x in launched if x["tarea"] == "grads"]
    assert len(refs) == 1 and refs[0]["nucleos"] == 6
    assert len(grads) == 2
    assert all(g["orbitales"] == refs[0]["orbitales"] for g in grads)
    launched.clear()
    mcpb.partial_hessian(Path("py"), mod, [0], tmp_path, processes=2,
                          cores=3, memory="1 GB")
    assert [x["tarea"] for x in launched] == ["grads", "grads"]
    # another geometry: the stored reference is no good
    launched.clear()
    mod2 = dict(mod, xyz=[[0.0, 0, 0], [2.1, 0, 0]])
    mcpb.partial_hessian(Path("py"), mod2, [0], tmp_path, processes=2,
                          cores=3, memory="1 GB")
    assert [x["tarea"] for x in launched] == ["ref", "grads", "grads"]


def test_unconverged_scf_is_reported_with_instructions(tmp_path):
    """F131: the old error was the tail of the Psi4 traceback. Now it says
    it was the SCF, where the .out is and how to resume."""
    import types

    from molechestra.errors import StageError
    job_file = tmp_path / "grads0.json"
    job_file.write_text("{}")
    (tmp_path / "grads0.stdout").write_text(
        "Traceback...\npsi4.driver.p4util.exceptions.SCFConvergenceError: "
        "Could not converge SCF iterations in 200 iterations.\n")
    proc = types.SimpleNamespace(poll=lambda: 1)  # F360: _wait polls
    with pytest.raises(StageError) as e:
        mcpb._wait([(proc, job_file)])
    msg = str(e.value)
    assert "SCF" in msg and "grads0.psi4.out" in msg
    assert "--from param" in msg


# --------------------------------------------------------------------------- #
# F132: the reference is checked with the Psi4 stability analysis             #
# --------------------------------------------------------------------------- #
_REF_FE3 = {"simbolos": ["Fe"], "xyz": [[0, 0, 0]], "carga": 0, "mult": 6,
            "metodo": "b3lyp", "base": "6-31g*"}


def test_unstable_reference_aborts_with_instructions(tmp_path, monkeypatch):
    """F132: `guess read` inherits the state of the reference, whether or not
    it is a minimum. The open-shell reference requests `stability_analysis
    check` and, if Psi4 gives a negative eigenvalue (its own criterion:
    "Wavefunction unstable!"), the worker aborts before the hours of Hessian."""
    from molechestra import mcpb_worker
    seen, _ = _fake_psi4_grads(tmp_path, monkeypatch,
                                  eigenvalues=[-0.0123, 0.2])
    with pytest.raises(SystemExit) as e:
        mcpb_worker.task_ref(dict(_REF_FE3, orbitales=str(tmp_path / "o.npy")),
                              tmp_path)
    assert seen["opciones"].get("stability_analysis") == "check"
    msg = str(e.value)
    assert "-0.0123" in msg and "F132" in msg
    # the orbitals of a saddle point are not kept for the displacements
    assert not (tmp_path / "o.npy").exists()


def test_stable_reference_keeps_its_eigenvalues(tmp_path, monkeypatch):
    """F132: with all eigenvalues >= 0 the reference goes on and leaves them
    in its result (and in the mcpb log)."""
    from molechestra import mcpb_worker
    seen, _ = _fake_psi4_grads(tmp_path, monkeypatch,
                                  eigenvalues=[0.0451, 0.2])
    r = mcpb_worker.task_ref(dict(_REF_FE3, orbitales=str(tmp_path / "o.npy")),
                              tmp_path)
    assert seen["opciones"].get("stability_analysis") == "check"
    assert r["estabilidad"] == [0.0451, 0.2]
    assert (tmp_path / "o.npy").exists()


def test_reference_without_stability_eigenvalues_aborts(tmp_path,
                                                          monkeypatch):
    """F132: if the analysis was requested and Psi4 left no eigenvalues, it
    does not go on as if the state had been checked."""
    from molechestra import mcpb_worker
    _fake_psi4_grads(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="SCF STABILITY EIGENVALUES"):
        mcpb_worker.task_ref(dict(_REF_FE3, orbitales=str(tmp_path / "o.npy")),
                              tmp_path)


def test_closed_shell_reference_does_not_request_stability(tmp_path, monkeypatch):
    """F132: Psi4 1.11 rejects the analysis for RKS with an XC functional
    (scf_iterator.py: "not yet supported for XC functionals"); with
    multiplicity 1 it is not requested and the result says so (None)."""
    from molechestra import mcpb_worker
    seen, _ = _fake_psi4_grads(tmp_path, monkeypatch)
    r = mcpb_worker.task_ref(dict(_REF_FE3, mult=1,
                                   orbitales=str(tmp_path / "o.npy")), tmp_path)
    assert "stability_analysis" not in seen["opciones"]
    assert r["estabilidad"] is None


def test_old_reference_without_stability_is_redone_from_its_orbitals(
        monkeypatch, tmp_path):
    """F132: a reference converged before F132 (no eigenvalues) is not reused
    blindly: the SCF is repeated starting from ITS orbitals (few iterations)
    to run the stability analysis on it."""
    import json
    launched = []

    def fake_launch(py, job, folder, name):
        launched.append(job)
        res = {"energia": -5.0, "iteraciones": 8, "estabilidad": [0.1]}
        (Path(folder) / f"{name}_res.json").write_text(json.dumps(res))
        return res, None

    monkeypatch.setattr(mcpb, "_launch", fake_launch)
    monkeypatch.setattr(mcpb, "_wait", lambda procs: [r for r, _ in procs])
    d = tmp_path / "ref"
    d.mkdir()
    orb = d / "ref_orbitales.npy"
    orb.write_bytes(b"o")
    (d / "ref.json").write_text(json.dumps(
        {"tarea": "ref", **_REF_FE3, "orbitales": str(orb)}))
    (d / "ref_res.json").write_text(json.dumps({"energia": -5.0,
                                                "iteraciones": 107}))
    r = mcpb.scf_reference(Path("py"), _REF_FE3, tmp_path, cores=4,
                            memory="1 GB")
    assert len(launched) == 1
    assert launched[0]["guess"] == str(d / "ref_guess.npy")
    assert (d / "ref_guess.npy").read_bytes() == b"o"
    assert r["estabilidad"] == [0.1]


def test_unstable_large_model_esp_aborts(tmp_path, monkeypatch):
    """F132: the ESP of the large model (where the charges come from) is
    another UKS SCF from SAD that cannot read the small-model orbitals (other
    atoms and another basis): it is checked with the same stability analysis
    and aborts before computing the grid."""
    pytest.importorskip("numpy")
    from molechestra import mcpb_worker
    seen, _ = _fake_psi4_grads(tmp_path, monkeypatch, eigenvalues=[-0.002])
    with pytest.raises(SystemExit) as e:
        mcpb_worker.task_esp(dict(_REF_FE3, radios={}), tmp_path)
    assert seen["opciones"].get("stability_analysis") == "check"
    assert "ESP" in str(e.value) and "-0.002" in str(e.value)
    assert not (tmp_path / "grid.dat").exists()


def test_stability_davidson_failure_keeps_the_orbitals(tmp_path,
                                                                monkeypatch):
    """F132 (review): the Davidson of the analysis also raises
    SCFConvergenceError ("hessian eigenvectors", subclass_methods.py) with the
    SCF ALREADY converged: its orbitals (hours of SCF) are saved aside and the
    error says the analysis failed, not the SCF."""
    import sys

    from molechestra import mcpb_worker
    _fake_psi4_grads(tmp_path, monkeypatch, eigenvalues=[0.1])
    psi4 = sys.modules["psi4"]

    class SCFConvergenceError(Exception):
        def __init__(self, msg, wfn):
            super().__init__(msg)
            self.wfn = wfn

    class Wfn:
        def to_file(self, f):
            Path(f).write_bytes(b"scf-convergido")

    def energy(method, molecule, return_wfn):
        raise SCFConvergenceError("Could not converge hessian eigenvectors "
                                  "in irrep 0 in 100 iterations.", Wfn())
    monkeypatch.setattr(psi4, "SCFConvergenceError", SCFConvergenceError,
                        raising=False)
    monkeypatch.setattr(psi4, "energy", energy)
    orb = tmp_path / "ref_orbitales.npy"
    with pytest.raises(SystemExit) as e:
        mcpb_worker.task_ref(dict(_REF_FE3, orbitales=str(orb)), tmp_path)
    saved = tmp_path / "ref_orbitales_sin_estabilidad.npy"
    assert saved.read_bytes() == b"scf-convergido"
    assert not orb.exists()
    msg = str(e.value)
    assert "stability analysis" in msg and str(saved) in msg


def test_wait_distinguishes_the_stability_analysis_failure(tmp_path):
    """F132 (review): if what did not converge is the Davidson of the
    analysis, the message does not send you to look at the SCF (which
    converged)."""
    import types

    from molechestra.errors import StageError
    job_file = tmp_path / "ref.json"
    job_file.write_text("{}")
    (tmp_path / "ref.stdout").write_text(
        "Traceback...\npsi4.driver.p4util.exceptions.SCFConvergenceError: "
        "Could not converge hessian eigenvectors in irrep 0 in 100 "
        "iterations.\n")
    proc = types.SimpleNamespace(poll=lambda: 1)  # F360: _wait polls
    with pytest.raises(StageError) as e:
        mcpb._wait([(proc, job_file)])
    msg = str(e.value)
    assert "stability analysis" in msg and "SOLVER_MAXITER" in msg
    assert "It was the SCF, which did not converge" not in msg


def _old_reference(tmp_path, mod, res):
    import json
    d = tmp_path / "ref"
    d.mkdir(exist_ok=True)
    orb = d / "ref_orbitales.npy"
    orb.write_bytes(b"o")
    (d / "ref.json").write_text(json.dumps(
        {"tarea": "ref", **mod, "orbitales": str(orb)}))
    if res is not None:
        (d / "ref_res.json").write_text(json.dumps(res))
    return d


def _reference_launcher(launched, *, fails=False):
    import json

    def fake_launch(py, job, folder, name):
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / f"{name}.json").write_text(json.dumps(job))
        launched.append(job)
        if fails:
            raise SystemExit("unstable")
        res = {"energia": -5.0, "iteraciones": 8, "estabilidad": [0.1]}
        (Path(folder) / f"{name}_res.json").write_text(json.dumps(res))
        return res, None
    return fake_launch


def test_unstable_old_reference_is_redone_from_sad_on_resume(
        monkeypatch, tmp_path):
    """F132 (review): if the re-checked old reference turns out unstable, it
    aborts; on resume it does NOT start again from those orbitals (they would
    give the same state) but from SAD, and it is checked again."""
    launched = []
    monkeypatch.setattr(mcpb, "_wait", lambda procs: [r for r, _ in procs])
    _old_reference(tmp_path, _REF_FE3, {"energia": -5.0, "iteraciones": 107})
    monkeypatch.setattr(mcpb, "_launch", _reference_launcher(launched, fails=True))
    with pytest.raises(SystemExit):
        mcpb.scf_reference(Path("py"), _REF_FE3, tmp_path, cores=4,
                            memory="1 GB")
    assert "guess" in launched[-1]
    monkeypatch.setattr(mcpb, "_launch", _reference_launcher(launched))
    r = mcpb.scf_reference(Path("py"), _REF_FE3, tmp_path, cores=4,
                            memory="1 GB")
    assert "guess" not in launched[-1]
    assert r["estabilidad"] == [0.1]


def test_closed_shell_old_reference_is_reused_without_repeating(monkeypatch,
                                                               tmp_path):
    """F132 (review): with multiplicity 1 there is no analysis to run, so an
    old reference without `estabilidad` is reused as is."""
    launched = []
    mod = dict(_REF_FE3, mult=1)
    _old_reference(tmp_path, mod, {"energia": -5.0, "iteraciones": 20})
    monkeypatch.setattr(mcpb, "_launch", _reference_launcher(launched))
    monkeypatch.setattr(mcpb, "_wait", lambda procs: [r for r, _ in procs])
    r = mcpb.scf_reference(Path("py"), mod, tmp_path, cores=4,
                            memory="1 GB")
    assert launched == [] and r["energia"] == -5.0


def test_hessian_compares_the_opt_energy_with_the_reference(
        monkeypatch, tmp_path, caplog):
    """F132 (review): the reference after the opt starts from SAD; if it
    lands in a different state from the one optking followed, the geometry is
    not stationary for the Hessian state. With no sourced threshold, both
    energies at the same geometry are logged."""
    import logging
    monkeypatch.setattr(mcpb, "_wait", lambda procs: [r for r, _ in procs])
    monkeypatch.setattr(mcpb, "scf_reference", lambda *a, **k: {
        "energia": -5.0, "orbitales": "o", "iteraciones": 8})
    monkeypatch.setattr(mcpb, "_launch", lambda py, t, c, n: (
        {"resultados": [{"i": i, "grad": [0.0] * 6, "energia": -5.0,
                         "iteraciones": 3} for i in t["indices"]]}, None))
    mod = {"simbolos": ["Fe", "N"], "xyz": [[0.0, 0, 0], [2.0, 0, 0]],
           "carga": 0, "mult": 6, "metodo": "b3lyp", "base": "6-31g*",
           "energia_opt": -5.003}
    with caplog.at_level(logging.INFO, logger=mcpb.LOG.name):
        mcpb.partial_hessian(Path("py"), mod, [0], tmp_path, processes=1,
                              cores=1, memory="1 GB")
    assert "-5.00300000" in caplog.text and "E(reference)" in caplog.text


def test_reference_with_guess_reads_those_orbitals(tmp_path, monkeypatch):
    """F132: with `guess` the reference sets guess read and copies that file
    to the 180 before the SCF (the same mechanism as the displacements, F131)."""
    from molechestra import mcpb_worker
    seen, _ = _fake_psi4_grads(tmp_path, monkeypatch, eigenvalues=[0.1])
    previous = tmp_path / "previo.npy"
    previous.write_bytes(b"orbitales-previos")
    mcpb_worker.task_ref(dict(_REF_FE3, orbitales=str(tmp_path / "o.npy"),
                               guess=str(previous)), tmp_path)
    assert seen["opciones"].get("guess") == "read"
    assert seen["energias"] == [b"orbitales-previos"]


# --------------------------------------------------------------------------- #
# F80: the H-O-H angle of a ligand water                                      #
# --------------------------------------------------------------------------- #
FINGERPRINT_5CPA = """\
69-HIS-ND1 1018 NB -> Y1
72-GLU-OE1 1067 O2 -> Y2
308-ZN-ZN 4792 Zn -> M1
309-WAT-O 4793 OW -> Y5
309-WAT-H1 4794 HW -> HW
309-WAT-H2 4795 HW -> HW
"""

FRCMOD_WITHOUT_HOH = """\
REMARK GOES HERE, THIS FILE IS GENERATED BY MCPB.PY
MASS
M1 65.4                              Zn ion
Y5    16.0

BOND
M1-Y5   65.0    2.0197      Created by Seminario method using MCPB.py
Y5-HW  553.0    0.9572      TIP3P water

ANGL
M1-Y5-HW    44.76     108.60    Created by Seminario method using MCPB.py

DIHE
"""

PRE_5CPA = """\
REMARK GOES HERE, THIS FILE IS GENERATED BY MCPB.PY
MASS
YES M1 65.4                              Zn ion
YES Y5    16.0

BOND
NON M1-Y5 
YES Y5-HW  553.0    0.9572      TIP3P water

ANGL
NON M1-Y5-HW 

DIHE
"""


def _site_5cpa(tmp_path: Path) -> Path:
    (tmp_path / "SITE_standard.fingerprint").write_text(FINGERPRINT_5CPA)
    (tmp_path / "SITE_mcpbpy.frcmod").write_text(FRCMOD_WITHOUT_HOH)
    (tmp_path / "SITE_mcpbpy_pre.frcmod").write_text(PRE_5CPA)
    (tmp_path / "SITE_small.pdb").write_text("")
    (tmp_path / "SITE_small_opt.fchk").write_text("")
    input_file = tmp_path / "SITE.in"
    input_file.write_text("group_name SITE\nion_ids 4792\nwater_model TIP3P\n"
                       "software_version g16\n")
    return input_file


def _fake_seminario(cmd, cwd, values):
    """What gene_by_QM_fitting_sem does: writes the requested frcmod
    (argument 5) with the water angle."""
    import json as _json
    output = cwd / _json.loads(cmd[-1])[5]
    output.write_text(FRCMOD_WITHOUT_HOH.replace(
        "ANGL\n", f"ANGL\nHW-Y5-HW    {values}    "
                  "Created by Seminario method using MCPB.py\n"))


def test_mcpb_detects_the_missing_ligand_water_angle(tmp_path):
    """F80: with a water on the Zn (5CPA) MCPB retypes the O (OW -> Y5) and
    does not write HW-Y5-HW: tleap cannot build the topology even with its own
    tleap.in."""
    _site_5cpa(tmp_path)
    water_types = mcpb.ligand_water_types(tmp_path / "SITE_mcpbpy.frcmod")
    assert water_types == ["Y5"]
    assert mcpb.missing_angles(tmp_path / "SITE_mcpbpy.frcmod",
                                  water_types) == ["HW-Y5-HW"]
    with_angle = FRCMOD_WITHOUT_HOH.replace(
        "ANGL\n", "ANGL\nHW-Y5-HW    40.00     104.00    x\n")
    (tmp_path / "SITE_mcpbpy.frcmod").write_text(with_angle)
    assert mcpb.missing_angles(tmp_path / "SITE_mcpbpy.frcmod",
                                  water_types) == []


def test_mcpb_pre_frcmod_requests_the_water_angle_in_mcpb_format(
        tmp_path):
    """The NON line has to land in the columns that get_misstyps reads."""
    _site_5cpa(tmp_path)
    out = mcpb.pre_with_angles(tmp_path / "SITE_mcpbpy_pre.frcmod",
                               ["HW-Y5-HW"], tmp_path / "pre_f80.frcmod")
    lines = out.read_text().splitlines()
    new_lines = [l for l in lines if l.startswith("NON HW")]
    assert len(new_lines) == 1
    l = new_lines[0]
    assert (l[4:6], l[6], l[7:9], l[9], l[10:12]) == ("HW", "-", "Y5", "-",
                                                      "HW")
    # inside the ANGL section, not in BOND
    assert lines.index("ANGL") < lines.index(l) < lines.index("DIHE")
    # the rest, unchanged
    assert [x for x in lines if x != l] == PRE_5CPA.splitlines()


def test_mcpb_step_2_completes_the_water_angle_by_seminario(tmp_path,
                                                             monkeypatch):
    """After `MCPB.py -s 2`, the missing angle comes from the SAME pymsmt
    Seminario on the same Hessian; the final frcmod carries it."""
    input_file = _site_5cpa(tmp_path)
    calls = []

    def fake_run(cmd, *, stage, cwd=None, tag=None, **kw):
        calls.append(list(cmd))
        if cmd[0] != "MCPB.py":           # the refit with pymsmt
            assert "gene_by_QM_fitting_sem" in cmd[-2]
            _fake_seminario(cmd, cwd, "39.87     104.10")

    monkeypatch.setattr("molechestra.shell.run", fake_run)
    mcpb.run_qm(tmp_path, input_file, args=None, steps=("2",))
    assert calls[0][:2] == ["MCPB.py", "-i"]
    assert len(calls) == 2
    assert mcpb.missing_angles(tmp_path / "SITE_mcpbpy.frcmod",
                                  ["Y5"]) == []


def test_mcpb_aborts_if_seminario_does_not_give_the_water_angle(tmp_path,
                                                          monkeypatch):
    """If pymsmt does not find the angle (leaves it at 0) it does not go on
    with a water without an angle term."""
    from molechestra.errors import StageError
    input_file = _site_5cpa(tmp_path)

    def fake_run(cmd, *, stage, cwd=None, tag=None, **kw):
        if cmd[0] != "MCPB.py":
            _fake_seminario(cmd, cwd, " 0.00       0.00")

    monkeypatch.setattr("molechestra.shell.run", fake_run)
    with pytest.raises(StageError, match="HW-Y5-HW"):
        mcpb.run_qm(tmp_path, input_file, args=None, steps=("2",))


def test_stored_site_without_water_angle_or_hessian_aborts(tmp_path):
    """A library site stored before F80 has no Hessian: the angle cannot be
    completed and --refresh-params is requested, instead of letting tleap fail
    later."""
    from molechestra.errors import StageError
    input_file = _site_5cpa(tmp_path)
    (tmp_path / "SITE_small_opt.fchk").unlink()
    with pytest.raises(StageError, match="refresh-params"):
        mcpb.complete_water_angles(tmp_path, input_file)


def test_without_ligand_water_the_frcmod_is_untouched(tmp_path, monkeypatch):
    input_file = _site_5cpa(tmp_path)
    without_water = "".join(l + "\n" for l in FRCMOD_WITHOUT_HOH.splitlines()
                       if "HW" not in l)
    (tmp_path / "SITE_mcpbpy.frcmod").write_text(without_water)
    monkeypatch.setattr("molechestra.shell.run", lambda *a, **k: pytest.fail("run"))
    assert mcpb.complete_water_angles(tmp_path, input_file) == []
    assert (tmp_path / "SITE_mcpbpy.frcmod").read_text() == without_water


# --------------------------------------------------------------------------- #
# F83: a ligand that the optimisation moves away from the metal              #
# --------------------------------------------------------------------------- #
def test_active_atoms_include_the_ligand_the_opt_moves_away_from_the_metal():
    """F83: in 5CPA the opt took OE1 of Glu72 from 2.18 to 3.06 A from the
    Zn. The active atoms were chosen on the optimised geometry, OE1 was left
    out and its Hessian block was ZERO: Y2-M1 came out with k = 0.0 without a
    warning. MCPB defines the bonds on the input geometry, so that one counts
    too."""
    sim = ["Zn", "O", "C"]
    input_coords = [[0, 0, 0], [2.18, 0, 0], [3.4, 0.6, 0]]
    optimised = [[0, 0, 0], [3.06, 0, 0], [4.2, 0.6, 0]]
    assert mcpb.active_atoms(sim, optimised, 2.8) == [0]
    assert mcpb.active_atoms(sim, optimised, 2.8,
                               input_xyz=input_coords) == [0, 1]


def test_step_2_aborts_on_a_metal_bond_with_zero_force_constant(tmp_path,
                                                               monkeypatch):
    """An M-L with k = 0 is not chemistry: it is a missing Hessian block.
    The pair is excluded from the non-bonded terms with nothing holding it."""
    from molechestra.errors import StageError
    input_file = _site_5cpa(tmp_path)
    f = tmp_path / "SITE_mcpbpy.frcmod"
    f.write_text(f.read_text().replace(
        "BOND\n", "BOND\nY2-M1    0.0    3.0599      Created by Seminario "
                  "method using MCPB.py\n").replace(
        "ANGL\n", "ANGL\nHW-Y5-HW    51.63     107.83    x\n"))
    monkeypatch.setattr("molechestra.shell.run", lambda *a, **k: None)
    with pytest.raises(StageError, match="Y2-M1"):
        mcpb.run_qm(tmp_path, input_file, args=None, steps=("2",))


# --------------------------------------------------------------------------- #
# F84: --mcpb-no-opt and the cores from the pipeline                         #
# --------------------------------------------------------------------------- #
def test_pipeline_accepts_mcpb_no_opt():
    """F84: --mcpb-no-opt existed only in `molechestra mcpb`; from all/param the
    Hessian at the crystal geometry could not be requested (5CPA needs it)."""
    from molechestra.cli import build_parser
    for stage_name in ("all", "param"):
        a = build_parser().parse_args([stage_name, "-o", "x", "--mcpb-no-opt"])
        assert a.mcpb_no_opt is True


def test_mcpb_qm_honours_resp_cores():
    """F84: the MCPB QM ignored --resp-cores and used all cores but two (22
    on the GPU station, whose cap is 20)."""
    from types import SimpleNamespace
    assert mcpb.qm_cores(SimpleNamespace(resp_cores=20)) == 20
    assert mcpb.qm_cores(SimpleNamespace(resp_cores=20, mcpb_nucleos=8)) == 8


# --------------------------------------------------------------------------- #
# Empirical force constants and reusable QM (5CPA, 2026-10-14)               #
# --------------------------------------------------------------------------- #
def test_pipeline_accepts_the_force_constant_method():
    from molechestra.cli import build_parser
    a = build_parser().parse_args(["all", "-o", "x", "--mcpb-fc", "empirical"])
    assert a.mcpb_fc == "empirical"
    assert build_parser().parse_args(["all", "-o", "x"]).mcpb_fc is None




def test_empirical_step_2_runs_2e_and_does_not_overwrite_the_metal_terms(
        tmp_path, monkeypatch):
    """With --mcpb-fc empirical it runs `MCPB.py -s 2e`; the water angle still
    comes from Seminario but only that line is INSERTED: the empirical M-L
    terms stay as MCPB left them."""
    from types import SimpleNamespace
    input_file = _site_5cpa(tmp_path)
    calls = []

    def fake_run(cmd, *, stage, cwd=None, tag=None, **kw):
        calls.append(list(cmd))
        if cmd[0] != "MCPB.py":
            _fake_seminario(cmd, cwd, "51.63     107.83")

    monkeypatch.setattr("molechestra.shell.run", fake_run)
    before = (tmp_path / "SITE_mcpbpy.frcmod").read_text()
    mcpb.run_qm(tmp_path, input_file, args=SimpleNamespace(mcpb_fc="empirical"),
                steps=("2",))
    assert calls[0][-2:] == ["-s", "2e"]
    after = (tmp_path / "SITE_mcpbpy.frcmod").read_text().splitlines()
    assert [l for l in after if l.startswith("HW-Y5-HW")] == [
        "HW-Y5-HW    51.63     107.83    Created by Seminario method using "
        "MCPB.py"]
    assert [l for l in after if not l.startswith("HW-Y5-HW")] == \
        before.splitlines()


def test_qm_already_done_in_the_folder_is_reused(tmp_path, monkeypatch):
    """If the QM was already done in this folder with the same inputs, it is
    not repeated (switching to empirical force constants does not redo hours
    of QM)."""
    from types import SimpleNamespace
    input_file = _site_5cpa(tmp_path)
    for f in ("SITE_small_opt.com", "SITE_large_mk.com"):
        (tmp_path / f).write_text("x\n")
    (tmp_path / "SITE_large_mk.log").write_text("")
    done = []
    monkeypatch.setattr(mcpb, "qm", lambda *a, **k: done.append(1) or
                        {"metodo": "b3lyp/6-31g*"})
    args = SimpleNamespace(mcpb_no_opt=True)
    mcpb.run_qm(tmp_path, input_file, args=args, steps=("qm",))
    mcpb.run_qm(tmp_path, input_file, args=args, steps=("qm",))
    assert len(done) == 1
    mcpb.run_qm(tmp_path, input_file, args=SimpleNamespace(mcpb_no_opt=False),
                steps=("qm",))                     # with opt: redone
    assert len(done) == 2


def test_seminario_does_not_reuse_a_hessian_from_another_geometry(tmp_path,
                                                          monkeypatch):
    """F97: the fingerprint does not say whether there was a Hessian, and an
    ESP-only QM did not delete the previous fchk. Seminario on A -> the .com
    files switch to B and empirical+gaff2 is run (ESP only, seals
    fingerprint(B)) -> Seminario on B took the QM as done and silently used
    the Hessian of A."""
    from types import SimpleNamespace
    input_file = _site_5cpa(tmp_path)
    calls = []

    def fake_qm(folder, ent, *, args, opt=True, small_model=True):
        is_small = small_model
        geo = (folder / "SITE_small_opt.com").read_text().strip()
        calls.append((geo, is_small))
        if is_small:
            (folder / "SITE_small_opt.fchk").write_text(f"hess {geo}\n")
        (folder / "SITE_large_mk.log").write_text(f"esp {geo}\n")
        return {"metodo": "b3lyp/6-31g*", "hessiano": is_small}

    monkeypatch.setattr(mcpb, "qm", fake_qm)

    def set_geometry(g):
        for f in ("SITE_small_opt.com", "SITE_large_mk.com"):
            (tmp_path / f).write_text(f"{g}\n")

    sem = SimpleNamespace(mcpb_fc=None, mcpb_no_opt=False,
                          mcpb_water_angle=None)
    gaff = SimpleNamespace(mcpb_fc="empirical", mcpb_no_opt=False,
                           mcpb_water_angle="gaff2")
    set_geometry("A")
    mcpb.run_qm(tmp_path, input_file, args=sem, steps=("qm",))
    set_geometry("B")
    mcpb.run_qm(tmp_path, input_file, args=gaff, steps=("qm",))
    mcpb.run_qm(tmp_path, input_file, args=sem, steps=("qm",))
    assert calls == [("A", True), ("B", False), ("B", True)]
    assert (tmp_path / "SITE_small_opt.fchk").read_text() == "hess B\n"
    # what the F87 amendment was after still holds: with Hessian AND ESP from
    # the same geometry, a run that only needs the ESP repeats nothing
    mcpb.run_qm(tmp_path, input_file, args=gaff, steps=("qm",))
    assert len(calls) == 3


def test_warns_when_ezaff_extrapolates_outside_its_table(tmp_path, monkeypatch):
    """EZAFF fits k(d) to Zn-O.txt (1.860-2.112 A in AmberTools 26); the
    bidentate Glu of 5CPA is at 2.18 and 2.31 A: the force constant is
    extrapolated."""
    input_file = _site_5cpa(tmp_path)
    home = tmp_path / "amber"
    (home / "dat" / "pymsmt").mkdir(parents=True)
    (home / "dat" / "pymsmt" / "Zn-O.txt").write_text(
        "1.986\t76.81\n2.109\t41.86\n1.860\t169.29\n2.112\t40.0\n")
    monkeypatch.setenv("AMBERHOME", str(home))
    f = tmp_path / "SITE_mcpbpy.frcmod"
    f.write_text(f.read_text().replace(
        "Y5    16.0\n", "Y5    16.0\nY3 16.00         0.434               "
                       "carboxyl oxygen\n").replace(
        "BOND\n", "BOND\nY3-M1   21.8    2.3100      Created by empirical "
                  "method using MCPB.py\n"))
    outside = mcpb.outside_ezaff(tmp_path, input_file)
    assert [(x["enlace"], x["elemento"], x["r0"]) for x in outside] == [
        ("Y3-M1", "O", 2.31)]                  # M1-Y5 at 2.02 A is inside
    assert outside[0]["rango"] == [1.86, 2.112]


# --------------------------------------------------------------------------- #
# F87: the H-O-H angle of the ligand water, Seminario (default) or gaff2.dat  #
# --------------------------------------------------------------------------- #
GAFF2_HOH = ("hw-ow-hw   56.51      104.52               AMBER        1   "
             "0.0000\n")


def _fake_gaff2(tmp_path, monkeypatch, line=GAFF2_HOH):
    parm = tmp_path / "amber" / "dat" / "leap" / "parm"
    parm.mkdir(parents=True)
    (parm / "gaff2.dat").write_text("AMBER General Force Field\n" + line)
    monkeypatch.setenv("AMBERHOME", str(tmp_path / "amber"))


def test_pipeline_accepts_the_water_angle():
    from molechestra.cli import build_parser
    a = build_parser().parse_args(["all", "-o", "x", "--mcpb-water-angle",
                                   "gaff2"])
    assert a.mcpb_water_angle == "gaff2"
    assert build_parser().parse_args(["param", "-o", "x"]).mcpb_water_angle \
        is None
    assert mcpb.water_angle(a) == "gaff2"
    assert mcpb.water_angle(None) == "seminario"


def test_gaff2_water_angle_comes_from_gaff2_dat_without_seminario(
        tmp_path, monkeypatch):
    """F87: with --mcpb-water-angle gaff2 the HW-Yn-HW is the hw-ow-hw of
    gaff2.dat (read from the env's file) and Seminario is not run."""
    input_file = _site_5cpa(tmp_path)
    _fake_gaff2(tmp_path, monkeypatch)
    (tmp_path / "SITE_small_opt.fchk").unlink()     # no Hessian needed
    monkeypatch.setattr("molechestra.shell.run", lambda *a, **k: pytest.fail(
        "Seminario should not run"))
    before = (tmp_path / "SITE_mcpbpy.frcmod").read_text()
    assert mcpb.complete_water_angles(tmp_path, input_file,
                                       method="gaff2") == ["HW-Y5-HW"]
    after = (tmp_path / "SITE_mcpbpy.frcmod").read_text().splitlines()
    new_lines = [l for l in after if l.startswith("HW-Y5-HW")]
    assert len(new_lines) == 1
    assert new_lines[0].split()[1:3] == ["56.51", "104.52"]
    assert "gaff2.dat" in new_lines[0]
    assert [l for l in after if not l.startswith("HW-Y5-HW")] == \
        before.splitlines()


def test_gaff2_angle_without_gaff2_dat_aborts(tmp_path, monkeypatch):
    from molechestra.errors import StageError
    input_file = _site_5cpa(tmp_path)
    _fake_gaff2(tmp_path, monkeypatch, line="ca-ca-ca  1.0 120.0\n")
    with pytest.raises(StageError, match="hw-ow-hw"):
        mcpb.complete_water_angles(tmp_path, input_file, method="gaff2")


def test_run_passes_the_angle_method(tmp_path, monkeypatch):
    from types import SimpleNamespace
    input_file = _site_5cpa(tmp_path)
    _fake_gaff2(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr("molechestra.shell.run",
                        lambda cmd, **k: calls.append(list(cmd)))
    mcpb.run_qm(tmp_path, input_file, args=SimpleNamespace(
        mcpb_fc="empirical", mcpb_water_angle="gaff2"), steps=("2",))
    assert [c[0] for c in calls] == ["MCPB.py"]     # no MCPB water step
    assert "56.51" in (tmp_path / "SITE_mcpbpy.frcmod").read_text()


def test_empirical_with_gaff2_skips_the_small_model_qm(tmp_path,
                                                             monkeypatch):
    """F87: with -s 2e MCPB does not read the fchk (gene_by_empirical_way uses
    the small.pdb); if the H-O-H also comes from gaff2.dat, the opt and the
    Hessian are not used at all: only the ESP of the large model remains."""
    from types import SimpleNamespace
    (tmp_path / "SITE_small_opt.com").write_text("x")
    (tmp_path / "SITE_large_mk.com").write_text("x")
    input_file = tmp_path / "SITE.in"
    input_file.write_text("group_name SITE\nion_ids 1\ncut_off 2.8\n")
    small_mol = {"simbolos": ["Zn"], "xyz": [[0, 0, 0]], "opt": True,
             "metodo": "B3LYP", "base": "6-31G*"}
    monkeypatch.setattr("molechestra.resp.interpreter", lambda a: "py")
    monkeypatch.setattr("molechestra.resp.available", lambda a: (True, ""))
    monkeypatch.setattr(mcpb, "read_com", lambda p: dict(small_mol))
    monkeypatch.setattr(mcpb, "check_columns", lambda x: None)
    monkeypatch.setattr(mcpb, "optimise", lambda *a, **k: pytest.fail("opt"))
    monkeypatch.setattr(mcpb, "partial_hessian",
                        lambda *a, **k: pytest.fail("Hessian"))
    monkeypatch.setattr(mcpb, "large_esp",
                        lambda *a, **k: {"puntos": [1], "esp": [0.0]})
    monkeypatch.setattr(mcpb, "write_esp_log", lambda *a, **k: None)
    args = SimpleNamespace(mcpb_fc="empirical", mcpb_water_angle="gaff2",
                           resp_cores=4)
    r = mcpb.qm(tmp_path, input_file, args=args, opt=True,
                small_model=mcpb.needs_hessian(args))
    assert r["hessiano"] is False and r["optimizado"] is False
    assert not (tmp_path / "SITE_small_opt.fchk").exists()
    for other in (SimpleNamespace(mcpb_fc="empirical"),
                  SimpleNamespace(mcpb_water_angle="gaff2"), None):
        assert mcpb.needs_hessian(other) is True


def test_qm_fingerprint_does_not_depend_on_whether_the_hessian_is_needed(tmp_path):
    """The fingerprint flagged 'sin_hessiano', so a folder with the Hessian
    AND the ESP was no good for a run that only needs the ESP, and the ~57 min
    of ESP were repeated when switching the water angle to gaff2 (F87
    amendment). What defines the QM are its INPUTS; whether what was done is
    enough is decided by `run` checking that the files are there. The
    fingerprint of old runs (all with Hessian) does not change."""
    from types import SimpleNamespace
    input_file = tmp_path / "SITE.in"
    input_file.write_text("group_name SITE\n")
    base = mcpb._qm_fingerprint(tmp_path, input_file, SimpleNamespace())
    assert base == mcpb._qm_fingerprint(tmp_path, input_file,
                                   SimpleNamespace(mcpb_fc="empirical"))
    assert base == mcpb._qm_fingerprint(tmp_path, input_file, SimpleNamespace(
        mcpb_fc="empirical", mcpb_water_angle="gaff2"))
    # what does change the QM is whether the small model is optimised
    assert base != mcpb._qm_fingerprint(tmp_path, input_file,
                                   SimpleNamespace(mcpb_no_opt=True))


# --------------------------------------------------------------------------- #
# F92: the extrapolation warning says which way the fit fails               #
# --------------------------------------------------------------------------- #
def test_ezaff_fit_asymptote_comes_from_the_table(tmp_path):
    """F92: `a*exp(-b*d)+c` has asymptote c. With the real Zn-O.txt table of
    AmberTools 26 c = +15.0: beyond the table the fit SATURATES instead of
    falling further, i.e. it OVERESTIMATES the stiffness of a long bond. The
    number comes from fitting the table the same way as pymsmt's `getfc`, not
    from the code."""
    pytest.importorskip("scipy")
    t = tmp_path / "Zn-X.txt"
    # exact data for a=1000, b=3, c=20
    import math
    t.write_text("".join(f"{d:.3f}\t{1000*math.exp(-3*d)+20:.4f}\n"
                          for d in (1.8, 1.9, 2.0, 2.1, 2.2, 2.3)))
    assert mcpb.ezaff_asymptote(t) == pytest.approx(20.0, abs=0.05)


def test_extrapolation_warning_states_the_direction(tmp_path, monkeypatch,
                                                     caplog):
    """F92: 'it is an extrapolation' does not say which way it fails. With a
    positive asymptote (Zn-O) the fit saturates and overestimates the
    stiffness; with a negative asymptote (Zn-N, c=-4.6) it crosses zero and k
    would come out <= 0, which F83 aborts."""
    input_file = _site_5cpa(tmp_path)
    home = tmp_path / "amber"
    (home / "dat" / "pymsmt").mkdir(parents=True)
    (home / "dat" / "pymsmt" / "Zn-O.txt").write_text(
        "1.986\t76.81\n2.109\t41.86\n1.860\t169.29\n2.112\t40.0\n")
    monkeypatch.setenv("AMBERHOME", str(home))
    f = tmp_path / "SITE_mcpbpy.frcmod"
    f.write_text(f.read_text().replace(
        "Y5    16.0\n", "Y5    16.0\nY3 16.00         0.434               "
                       "carboxyl oxygen\n").replace(
        "BOND\n", "BOND\nY3-M1   21.8    2.3100      Created by empirical "
                  "method using MCPB.py\n"))
    monkeypatch.setattr(mcpb, "ezaff_asymptote", lambda t: 15.0)
    with caplog.at_level("WARNING"):
        outside = mcpb.outside_ezaff(tmp_path, input_file)
    assert outside[0]["asintota"] == 15.0
    assert outside[0]["arriba"] is True          # r0 2.31 > 2.112
    txt = caplog.text
    assert ("saturates" in txt and "15" in txt
            and "overestimates" in txt.lower())


def test_gaff2_angle_is_not_confused_with_a_dihedral(tmp_path,
                                                         monkeypatch):
    """F95: `hoh_gaff2` matched l[:8] across the whole file, so a dihedral
    line `hw-ow-hw-xx` would have got in, and its columns are IDIVF/PK, not
    k/theta0. Today the real gaff2.dat has a single `hw-ow` line, but the
    parsing cannot depend on that."""
    _fake_gaff2(tmp_path, monkeypatch, line=(
        "hw-ow-hw-hw   1    0.00       180.000           2.000      diedro\n"
        + GAFF2_HOH))
    k, t, _ = mcpb.hoh_gaff2()
    assert (k, t) == (56.51, 104.52)
