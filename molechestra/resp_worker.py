"""resp_worker.py - computes the QM electrostatic potential for a RESP fit.

THIS FILE IS NOT IMPORTED FROM molechestra.
--------------------------------------
It runs in a SEPARATE interpreter, the one of the environment with Psi4
(`molechestra-qm`), because Psi4 and the rest of the molechestra stack do not live
together: Psi4 is published for Python versions other than the one of the main
environment and drags along its own numpy. That is why it imports nothing from
`molechestra` and talks to it through JSON files.

    python resp_worker.py job.json

The job carries the geometry, the charge and the level of theory; the worker
leaves behind:
  * `<prefix>.esp`  - the ESP in the format read by the `resp` program of
                      AmberTools (atomic units: Bohr and Hartree/e);
  * `<prefix>_qm.json` - metadata (energy, number of points, final geometry,
                      timings) so that they end up in the residue's meta.json
                      and in the methods section.

WHAT IT DOES, AND WHY THIS WAY
------------------------------
1. **Geometry**. By default it is NOT optimised: the heavy-atom coordinates of
   the crystal are used and ONLY the hydrogens are relaxed (`h-only`). Protein
   crystals have no hydrogens -tleap/antechamber put them in with an ideal
   geometry- so relaxing them fixes the X-H distances without moving the
   conformation, which is the one the residue has INSIDE the protein.
   Optimising everything in vacuum is what folds up the phosphates of a
   polyanionic cofactor (F44 in ANALISIS.md): with `full` it can still be asked
   for, and with `none` nothing is touched.
2. **SCF** at HF/6-31G(d). It is not that HF is better than DFT: it is that the
   force field is fitted to THAT level. HF/6-31G(d) overestimates the polarity
   systematically, and that overestimation mimics the polarisation of the
   aqueous medium that a non-polarisable force field does not have. Switching
   to a "better" level would give worse charges FOR THIS force field.
3. **Merz-Singh-Kollman grid**: shells at 1.4 / 1.6 / 1.8 / 2.0 times the van
   der Waals radius, with a density of points per A^2, and every point that
   falls inside the inner shell of ANY atom is dropped. It is the grid the
   AMBER charges were derived with.
   Singh UC, Kollman PA. J Comput Chem 1984;5:129. doi:10.1002/jcc.540050204
   Besler BH, Merz KM, Kollman PA. J Comput Chem 1990;11:431.
   doi:10.1002/jcc.540110404
4. **Units**. Psi4 reads `grid.dat` in ANGSTROM and returns the ESP in atomic
   units; the `resp` format wants both things in atomic units. This was
   measured, not assumed: with a He+ (net charge +1) a point at "10.0" gives an
   ESP of 0.0529 = 1/18.897, that is, the 10.0 were angstrom. The worker checks
   it again on every run with `--autotest`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

BOHR = 0.52917721067          # A / bohr (CODATA 2014, the one AmberTools uses)

#: van der Waals radii of the Merz-Singh-Kollman scheme, in angstrom.
#: They are NOT Bondi's: they are the ones defining the shells of the MK grid.
MK_RADII = {
    "H": 1.20, "C": 1.50, "N": 1.50, "O": 1.40, "F": 1.35,
    "SI": 2.10, "P": 1.80, "S": 1.75, "CL": 1.70, "BR": 1.85, "I": 1.98,
}
DEFAULT_RADIUS = 1.80

LAYERS = (1.4, 1.6, 1.8, 2.0)
DENSITY = 6.0                # points per A^2 of surface
MAX_POINTS = 120_000          # above this it is subsampled


# --------------------------------------------------------------------------- #
# Grid                                                                         #
# --------------------------------------------------------------------------- #
def _sphere(n: int):
    """n nearly equispaced points on the unit sphere (Fibonacci spiral).

    This is used and not a lat/lon mesh because the mesh piles points up at the
    poles and the RESP fit weighs every point the same: an unbalanced grid
    gives more say to two arbitrary caps of each atom.
    """
    if n <= 0:
        return []
    phi = math.pi * (3.0 - math.sqrt(5.0))
    out = []
    for i in range(n):
        z = 1.0 - (2.0 * i + 1.0) / n
        r = math.sqrt(max(0.0, 1.0 - z * z))
        t = phi * i
        out.append((r * math.cos(t), r * math.sin(t), z))
    return out


def mk_grid(symbols, xyz, shells=LAYERS, density=DENSITY):
    """Points of the Merz-Singh-Kollman grid, in angstrom.

    A point survives if it is OUTSIDE the inner shell (1.4 x vdW) of every
    atom: that way the shells of neighbouring atoms do not overlap and no point
    is left tucked inside the molecule.

    Vectorised with numpy (the worker always has it: Psi4 depends on it). The
    pure Python version did points x atoms comparisons one by one: on an adduct
    of 111 atoms that was ~25 million and took longer than the ESP of a small
    ligand.
    """
    import numpy as np

    radii = np.array([MK_RADII.get(s.upper(), DEFAULT_RADIUS)
                      for s in symbols], dtype=float)
    centres = np.asarray(xyz, dtype=float).reshape(-1, 3)
    r_min2 = (shells[0] * radii) ** 2
    points = []
    for factor in shells:
        for i, (r, c) in enumerate(zip(radii, centres)):
            rad = factor * r
            # int(): `rad` can be an np.float64 and round() does not always
            # give an int
            n = max(1, int(round(density * 4.0 * math.pi * rad * rad)))  # noqa: RUF046
            cand = c + rad * np.asarray(_sphere(n))
            d2 = ((cand[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
            d2[:, i] = np.inf               # an atom's own shell does not count
            alive = cand[(d2 >= r_min2).all(axis=1)]
            points.extend(map(tuple, alive.tolist()))
    return points


def _subsample(points, max_points=MAX_POINTS):
    """Keeps `max_points` points spread evenly over the whole list.

    Trimming from the end would bias the grid towards the first shells and the
    first atoms; taking one every k keeps the proportion between shells."""
    if len(points) <= max_points:
        return points, 1
    k = math.ceil(len(points) / max_points)
    return points[::k], k


# --------------------------------------------------------------------------- #
# resp format                                                                  #
# --------------------------------------------------------------------------- #
def write_esp(path, xyz_ang, points_ang, esp_au):
    """The .esp that `resp -e` reads, just as AmberTools' `espgen` writes it.

        %5d%5d%5d                 n_atoms, n_points, 0
        %32.7E%16.7E%16.7E        x y z of the atom          (bohr)
        %16.7E%16.7E%16.7E%16.7E  esp, x, y, z of the point  (au, bohr)
    """
    out = [f"{len(xyz_ang):5d}{len(points_ang):5d}{0:5d}"]
    for x, y, z in xyz_ang:
        out.append(f"{x / BOHR:32.7E}{y / BOHR:16.7E}{z / BOHR:16.7E}")
    for (x, y, z), v in zip(points_ang, esp_au):
        out.append(f"{v:16.7E}{x / BOHR:16.7E}{y / BOHR:16.7E}"
                   f"{z / BOHR:16.7E}")
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Psi4                                                                         #
# --------------------------------------------------------------------------- #
def _molecule(psi4, symbols, xyz, charge, mult):
    body = [f"{charge} {mult}"]
    body += [f"{s} {x:.10f} {y:.10f} {z:.10f}"
             for s, (x, y, z) in zip(symbols, xyz)]
    # no_reorient/no_com: the ESP has to stay in the SAME frame as the
    # coordinates written into the .esp, and Psi4 by default translates to the
    # centre of mass and reorients.
    body += ["units angstrom", "no_reorient", "no_com"]
    return psi4.geometry("\n".join(body))


def _autotest(psi4, tmp: Path) -> float:
    """Checks that grid.dat is interpreted in angstrom.

    A monoatomic cation with net charge +1 has, far away, an ESP of 1/r in
    atomic units. If the point at 10.0 gives ~0.053 the 10.0 were angstrom; if
    it gave ~0.10 they would be bohr and the WHOLE fit would come out wrong by
    a factor of 1.89.
    """
    psi4.core.clean_options()
    mol = psi4.geometry("1 2\nHe 0.0 0.0 0.0\nunits angstrom\n")
    psi4.set_options({"basis": "6-31G*", "reference": "uhf",
                      "scf_type": "pk"})
    (tmp / "grid.dat").write_text("10.0 0.0 0.0\n", encoding="utf-8")
    _, wfn = psi4.energy("scf", return_wfn=True, molecule=mol)
    psi4.oeprop(wfn, "GRID_ESP")
    v = float((tmp / "grid_esp.dat").read_text().split()[0])
    psi4.core.clean()
    return v


def run(job: dict) -> dict:
    import numpy as np
    import psi4

    t0 = time.time()
    out_prefix = Path(job["prefijo"]).resolve()
    tmp = out_prefix.parent
    tmp.mkdir(parents=True, exist_ok=True)
    # oeprop reads 'grid.dat' from the CURRENT DIRECTORY, not from the one the
    # IOManager says: if the working folder is not entered it aborts with
    # "Unable to open the grid.dat file".
    os.chdir(tmp)
    psi4.core.set_output_file(str(out_prefix.with_suffix(".psi4.out")), False)
    psi4.set_memory(job.get("memoria", "8 GB"))
    psi4.set_num_threads(int(job.get("nucleos", 1)))
    psi4.core.IOManager.shared_object().set_default_path(str(tmp))

    symbols = [a[0] for a in job["atomos"]]
    xyz = [(float(a[1]), float(a[2]), float(a[3])) for a in job["atomos"]]
    charge = int(job["carga"])
    mult = int(job.get("multiplicidad", 1))
    method = job.get("metodo", "hf")
    basis = job.get("base", "6-31G*")
    geom = job.get("geometria", "none")

    warning = None
    if job.get("autotest", True):
        v = _autotest(psi4, tmp)
        expected = BOHR / 10.0
        if abs(v - expected) > 0.002:
            raise SystemExit(
                f"[resp] the units autotest FAILED: the ESP at 10 A of a "
                f"+1 cation gave {v:.5f} and it had to give {expected:.5f}. "
                f"This version of Psi4 does not read grid.dat in angstrom; the "
                f"fit cannot be trusted.")

    psi4.core.clean_options()
    mol = _molecule(psi4, symbols, xyz, charge, mult)
    options = {"basis": basis, "scf_type": "df", "freeze_core": "false"}
    if mult != 1:
        options["reference"] = "uhf"
    psi4.set_options(options)

    t_opt = 0.0
    if geom == "h-only":
        heavy = [i + 1 for i, s in enumerate(symbols) if s.upper() != "H"]
        if not heavy:
            geom = "full"
        elif max(heavy) > 9:
            # Psi4 1.11 validates `frozen_cartesian` with a regex that only
            # accepts SINGLE-DIGIT indices ('(?:\W?\d\s(?:xyz|...))*'), so the
            # string form is rejected with 10 atoms or more -that is, always-;
            # and the list form passes the validator but SEGFAULTS. There is no
            # way to freeze the heavy atoms without patching Psi4, and patching
            # the insides of a quantum chemistry program so that it accepts
            # something it rejects is exactly what must not be done. It falls
            # back to the input geometry, which is the one of the crystal and
            # the one the residue has inside the protein.
            warning = (f"'h-only' is not possible in Psi4 {psi4.__version__}: "
                       f"its frozen_cartesian validator only accepts "
                       f"single-digit indices and this molecule has "
                       f"{max(heavy)} heavy atoms. The input geometry is used "
                       f"('none').")
            geom = "none"
        else:
            psi4.set_options({"optking__frozen_cartesian":
                              " ".join(f"{i} XYZ" for i in heavy)})

    if geom in ("h-only", "full"):
        t1 = time.time()
        try:
            psi4.optimize(method, molecule=mol)
        except Exception as e:                        # noqa: BLE001
            warning = (f"the optimisation ({geom}) failed ({type(e).__name__}: "
                       f"{e}); carrying on with the input geometry")
            geom = "none"
            psi4.core.clean_options()
            psi4.set_options(options)
            mol = _molecule(psi4, symbols, xyz, charge, mult)
        t_opt = time.time() - t1

    xyz = [tuple(float(v) * BOHR for v in row)
           for row in mol.geometry().to_array()]

    t1 = time.time()
    energy, wfn = psi4.energy(method, return_wfn=True, molecule=mol)
    t_scf = time.time() - t1

    shells = tuple(job.get("capas", LAYERS))
    density = float(job.get("densidad", DENSITY))
    points = mk_grid(symbols, xyz, shells, density)
    points, step = _subsample(points, int(job.get("max_puntos",
                                                         MAX_POINTS)))
    if not points:
        raise SystemExit("[resp] the grid came out empty: check the geometry.")
    (tmp / "grid.dat").write_text(
        "\n".join("{:.10f} {:.10f} {:.10f}".format(*p) for p in points) + "\n",
        encoding="utf-8")

    t1 = time.time()
    psi4.oeprop(wfn, "GRID_ESP")
    t_esp = time.time() - t1
    esp = np.loadtxt(tmp / "grid_esp.dat").reshape(-1)
    if len(esp) != len(points):
        raise SystemExit(f"[resp] Psi4 returned {len(esp)} ESP values for "
                         f"{len(points)} points.")

    write_esp(out_prefix.with_suffix(".esp"), xyz, points, esp)
    meta = {
        "metodo": method, "base": basis, "geometria": geom,
        "capas": list(shells), "densidad": density,
        "n_puntos": len(points), "submuestreo": step,
        "energia_hartree": float(energy),
        "psi4": psi4.__version__,
        "segundos": {"opt": round(t_opt, 1), "scf": round(t_scf, 1),
                     "esp": round(t_esp, 1), "total": round(time.time() - t0, 1)},
        "geometria_final": [[s, *[round(v, 6) for v in c]]
                            for s, c in zip(symbols, xyz)],
    }
    if warning:
        meta["aviso"] = warning
    Path(str(out_prefix) + "_qm.json").write_text(json.dumps(meta, indent=2),
                                                  encoding="utf-8")
    return meta


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    job = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    meta = run(job)
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
