"""F157: how much the Vina score changes if the receptor's water carries its H.

Reproduces the measurement cited in `molechestra/s04_recprep.py::_waters_with_h` and in
the F157 entry of ANALISIS.md: an acetone with its carbonyl O facing the O of a
water, `vina --score_only` with receptors that differ only in the water's H
(the receptor labels are kept as ANALISIS.md cites them):

  con_h        O (OA) + the 2 H that `obabel -h` adds (HD)
  sin_h        the O only (OA): pure acceptor
  h_espejados  the same 2 H reflected through the O (another orientation)
  h_encimados  the 2 H at the same point as the O: the geometry that
               Open Babel 2.3.1 returns if the O is at (0,0,0) (F188; `recprep`
               aborts before reaching Vina if the H ended up like that)

What it measures is the WEIGHT of the H in the score, not the geometry molechestra builds:
since F188 `recprep` does NOT ask obabel for the H, it builds them itself
(`water.hydrogens`, TIP3P). For Vina that difference changes nothing (it does not look
at the H position when scoring, it only uses it to type the heavy atom), which is
exactly what `h_espejados` shows.

Inputs: none from the repo. The geometry comes from the tools: the water is
a loose O protonated with `obabel -h` and the acetone
comes from `obabel --gen3d` from the SMILES `CC(C)=O`; the script only translates
and rotates it so that the C=O axis points at the water O at the requested distance
(`--d`, default 2.8 A: the one of the F157 measurement). The receptor's AutoDock
types are the ones `obabel -xr` assigns (O -> OA, H bonded to O -> HD).

Usage (needs `obabel` and `vina` on the PATH, or --obabel/--vina):

  python3 tools/validation/f157_vina_water_h.py --out /tmp/f157_vina

Writes every intermediate file and the vina logs to --out, and prints
a `receptor  affinity(kcal/mol)` table. Exits with 1 if any command fails.
"""
from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
from pathlib import Path


#: where the water O goes (arbitrary; see the note in step 1)
P0 = (10.0, 10.0, 10.0)


def _run(cmd: list[str], log: Path) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    log.write_text(f"$ {' '.join(cmd)}\nrc={r.returncode}\n--- stdout\n"
                   f"{r.stdout}\n--- stderr\n{r.stderr}\n", encoding="utf-8")
    if r.returncode != 0:
        sys.exit(f"failed (rc={r.returncode}): {' '.join(cmd)} (see {log})")
    return r.stdout + r.stderr


def _atoms(pdb: Path) -> list[tuple[str, float, float, float]]:
    """(element, x, y, z) of the ATOM/HETATM lines."""
    out = []
    for l in pdb.read_text().splitlines():
        if l.startswith(("ATOM", "HETATM")):
            el = (l[76:78].strip() or l[12:16].strip()[0]).upper()
            out.append((el, float(l[30:38]), float(l[38:46]),
                        float(l[46:54])))
    return out


def _line(rec, i, name, res, x, y, z, adtype=None, el=None):
    base = (f"{rec:<6s}{i:5d} {name:<4s} {res:>3s} A{1:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}")
    if adtype:                                 # PDBQT: charge (ignored) + type
        return f"{base}    {0.0:+6.3f} {adtype:<2s}"
    return f"{base}          {el:>2s}"


def _rotate(v, axis, ang):
    """Rodrigues: rotates v about axis (unit vector) by an angle ang."""
    c, s = math.cos(ang), math.sin(ang)
    kx, ky, kz = axis
    vx, vy, vz = v
    cr = (ky * vz - kz * vy, kz * vx - kx * vz, kx * vy - ky * vx)
    pd = kx * vx + ky * vy + kz * vz
    return tuple(v[i] * c + cr[i] * s + axis[i] * pd * (1 - c)
                 for i in range(3))


def _place_acetone(ats, d, p0):
    """Translates and rotates the acetone: carbonyl O at p0 + (d,0,0) and the
    O->C vector along +x (the O faces the water, which is at p0)."""
    o = next(a for a in ats if a[0] == "O")
    oxyz = o[1:]
    c = min((a for a in ats if a[0] == "C"),
            key=lambda a: math.dist(a[1:], oxyz))      # the carbonyl C
    u = [c[i + 1] - oxyz[i] for i in range(3)]
    n = math.sqrt(sum(x * x for x in u))
    u = [x / n for x in u]
    target = (1.0, 0.0, 0.0)
    axis = (u[1] * target[2] - u[2] * target[1],
            u[2] * target[0] - u[0] * target[2],
            u[0] * target[1] - u[1] * target[0])
    ne = math.sqrt(sum(x * x for x in axis))
    ang = math.acos(max(-1.0, min(1.0, sum(u[i] * target[i]
                                           for i in range(3)))))
    axis = (0.0, 0.0, 1.0) if ne < 1e-9 else tuple(x / ne for x in axis)
    out = []
    for el, *xyz in ats:
        rel = [xyz[i] - oxyz[i] for i in range(3)]
        r = _rotate(rel, axis, ang)
        out.append((el, p0[0] + r[0] + d, p0[1] + r[1], p0[2] + r[2]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--d", type=float, default=2.8,
                    help="O(water)...O(acetone) distance in A (default 2.8: "
                         "the one of the F157 measurement)")
    ap.add_argument("--obabel", default="obabel")
    ap.add_argument("--vina", default="vina")
    a = ap.parse_args(argv)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)

    # 1. the water: loose O + obabel -h (the same as recprep::_waters_with_h did).
    #    Away from the origin: Open Babel 2.3.1 leaves the 2 H at (0,0,0) if the O
    #    is at the origin (seen on 2026-11-18; with the O elsewhere it
    #    puts them at 0.97 A)
    water_o = out / "agua_O.pdb"
    water_o.write_text(_line("HETATM", 1, "O", "WAT", *P0, el="O")
                       + "\nEND\n", encoding="utf-8")
    water_h = out / "agua_H.pdb"
    _run([a.obabel, str(water_o), "-O", str(water_h), "-h"],
         out / "obabel_agua.log")
    ats = _atoms(water_h)
    hs = [x[1:] for x in ats if x[0] == "H"]
    o = next(x[1:] for x in ats if x[0] == "O")
    if len(hs) != 2 or any(math.dist(h, o) < 0.5 for h in hs):
        sys.exit(f"obabel -h did not add 2 H apart from the O: {hs} (O at {o})")
    mirrored = [tuple(2 * o[i] - h[i] for i in range(3)) for h in hs]

    receptors = {"con_h": hs, "sin_h": [], "h_espejados": mirrored,
                 "h_encimados": [o, o],
                 # F191: the hydroxide, O (OA) + ONE single H (HD). It is the case that
                 # decides `--metal-water`: if it gives the same as `con_h`, changing
                 # the species does NOT move the Vina score.
                 "un_h": hs[:1]}
    for name, hh in receptors.items():
        lines = [_line("ATOM", 1, "O", "WAT", *o, adtype="OA")]
        lines += [_line("ATOM", i, "H", "WAT", *h, adtype="HD")
                  for i, h in enumerate(hh, start=2)]
        (out / f"rec_{name}.pdbqt").write_text("\n".join(lines) + "\n",
                                               encoding="utf-8")

    # 2. the acetone: SMILES -> 3D with obabel, placed facing the water
    ac3d = out / "acetona_3d.pdb"
    _run([a.obabel, "-:CC(C)=O", "--gen3d", "-opdb", "-O", str(ac3d)],
         out / "obabel_acetona.log")
    placed = _place_acetone(_atoms(ac3d), a.d, P0)
    ac = out / "acetona.pdb"
    ac.write_text("\n".join(_line("HETATM", i, el, "ACN", x, y, z, el=el)
                            for i, (el, x, y, z) in enumerate(placed, 1))
                  + "\nEND\n", encoding="utf-8")
    acq = out / "acetona.pdbqt"
    _run([a.obabel, str(ac), "-O", str(acq)], out / "obabel_pdbqt.log")

    # 3. vina --score_only with each receptor (the box is not used when scoring,
    #    but some versions require it)
    print(f"# O(water)...O(acetone) = {a.d:.2f} A")
    print("receptor\taffinity(kcal/mol)")
    for name in receptors:
        txt = _run([a.vina, "--receptor", str(out / f"rec_{name}.pdbqt"),
                    "--ligand", str(acq), "--score_only",
                    "--center_x", str(P0[0]), "--center_y", str(P0[1]),
                    "--center_z", str(P0[2]),
                    "--size_x", "20", "--size_y", "20", "--size_z", "20"],
                   out / f"vina_{name}.log")
        m = re.search(r"Affinity:\s*(-?\d+\.\d+)", txt)
        if not m:
            sys.exit(f"vina gave no 'Affinity:' (see vina_{name}.log)")
        print(f"{name}\t{m.group(1)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
