"""Orientation benchmark through molechestra's own input to PPM3 (F793).

F745 measured PPM3 on OPM's coordinates with the residue names of the PDB.
In a real run PPM3 gets `complex_tleap.pdb`: the protein after molechestra's
`separate`, `protonate` (pdb2pqr/PROPKA, AMBER names: HID, CYX, ASH, ...)
and `assemble`, with its first residue renumbered to 1 for tleap
(`s09_tleap._complex_for_tleap`). This script builds exactly that from the
same input as run_entry.py (OPM's protein, the same seeded random rigid
motion) and orients it with `membrane_orient.orient_with_ppm3` of whatever
molechestra is on the PYTHONPATH (before or after the F793 fix).

The comparison with OPM is the F650/F745 metric over the heavy atoms of the
input: each input atom is found again in complex_tleap.pdb by its
coordinates and takes the position orient_with_ppm3 gave it. The atoms
pdb2pqr moved (His/Asn/Gln flips) are not found, are counted, and are left
out of the fit.

Usage: python run_mdprep_names.py PDBID OUTDIR [--input-seed 42]
       [--no-renumber] [--only-input-atoms]
Writes OUTDIR/PDBID/result.json (also on failure, with "error").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_entry import (_PPM_NUM, heavy_coords, placement_vs,  # noqa: E402
                       write_input)

from molechestra import membrane_orient as mo  # noqa: E402
from molechestra import pdbio  # noqa: E402


def _stage(name: str, work: Path, log: Path, *extra: str) -> None:
    cmd = [sys.executable, "-m", "molechestra", name, "-o", str(work), *extra]
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise RuntimeError(f"molechestra {name} rc={rc} (log {log})")


def build_complex(inp: Path, work: Path, renumber: bool) -> Path:
    """complex_tleap.pdb as `tleap` writes it, from molechestra's own stages."""
    sysdir = work / "sys"
    _stage("separate", sysdir, work / "separate.log", "--structure",
           str(inp), "--no-ligand", "--no-cofactor")
    _stage("protonate", sysdir, work / "protonate.log")
    _stage("assemble", sysdir, work / "assemble.log")
    complex_pdb = sysdir / "complex.pdb"
    if not renumber:
        return complex_pdb
    from molechestra.s09_tleap import _complex_for_tleap
    ctx = SimpleNamespace(paths=SimpleNamespace(complex_pdb=complex_pdb),
                          work=sysdir)
    return sysdir / _complex_for_tleap(ctx)


def keep_input_atoms(cplx: Path, inp: Path, dest: Path) -> int:
    """`cplx` without the atoms molechestra's stages added (rebuilt side chains,
    OXT): only ATOM/HETATM lines whose coordinates are in `inp` stay; TER
    and the rest are kept. Returns how many atom lines were dropped."""
    have = {mo._thousandths(a.x, a.y, a.z) for a in pdbio.iter_atoms(inp)}
    dropped = 0
    with open(cplx, encoding="utf-8") as f, \
            open(dest, "w", encoding="utf-8", newline="\n") as g:
        for line in f:
            if line.startswith(("ATOM", "HETATM")) and mo._thousandths(
                    float(line[30:38]), float(line[38:46]),
                    float(line[46:54])) not in have:
                dropped += 1
                continue
            g.write(line)
    return dropped


def _xyz_lines(pdb: Path) -> list:
    out = []
    with open(pdb, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                out.append((float(line[30:38]), float(line[38:46]),
                            float(line[46:54])))
    return out


def placed_by_coordinates(inp: Path, before: Path, after: Path):
    """{input key: oriented xyz}: each heavy input atom found by its
    coordinates in `before` (complex_tleap.pdb), moved as in `after` (the
    same lines, rewritten by orient_with_ppm3)."""
    b, a = _xyz_lines(before), _xyz_lines(after)
    if len(a) != len(b):
        raise RuntimeError(f"{after} has {len(a)} atoms, {before} {len(b)}")
    where = {mo._thousandths(*p): q for p, q in zip(b, a)}
    placed, missing = {}, 0
    for at in pdbio.iter_atoms(inp):
        if at.resname == "DUM" or not mo._heavy(at):
            continue
        q = where.get(mo._thousandths(at.x, at.y, at.z))
        if q is None:
            missing += 1
            continue
        placed.setdefault((at.chain, at.resseq, at.icode, at.resname,
                           at.name), q)
    return placed, missing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdbid")
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--input-seed", type=int, default=42)
    ap.add_argument("--no-renumber", action="store_true",
                    help="give PPM3 complex.pdb (original numbering) instead "
                         "of complex_tleap.pdb")
    ap.add_argument("--only-input-atoms", action="store_true",
                    help="control: drop the atoms molechestra's stages added "
                         "(rebuilt side chains, OXT) before PPM3")
    args = ap.parse_args(argv)
    pid = args.pdbid.lower()
    work = (args.outdir / pid).resolve()
    work.mkdir(parents=True, exist_ok=True)
    res = {"pdbid": pid, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "mdprep": str(Path(mo.__file__).resolve().parent),
           "renumbered": not args.no_renumber,
           "only_input_atoms": args.only_input_atoms}
    try:
        opm = mo.fetch_opm(pid, work)
        if opm is None:
            raise RuntimeError("OPM has no file for this entry")
        res["opm_file_sha256"] = hashlib.sha256(opm.read_bytes()).hexdigest()
        half = mo.opm_half_thickness(opm)
        res["opm_half_thickness"] = half
        ref = heavy_coords(opm, atom_only=True)
        refz = [p[2] for p in ref.values()]
        res["opm_span_both_planes"] = (None if half is None else bool(
            min(refz) <= -half and max(refz) >= half))
        inp = work / "input.pdb"
        res["input"] = write_input(opm, inp, args.input_seed)
        try:
            t0 = time.time()
            cplx = build_complex(inp, work, renumber=not args.no_renumber)
            res["prep_seconds"] = round(time.time() - t0, 1)
            if args.only_input_atoms:
                kept = cplx.with_name(cplx.stem + "_input_atoms.pdb")
                res["added_atoms_dropped"] = keep_input_atoms(cplx, inp, kept)
                cplx = kept
            names = {}
            for at in pdbio.iter_atoms(cplx):
                names[at.resname] = names.get(at.resname, 0) + 1
            res["complex_resnames"] = names
            t0 = time.time()
            dest, info = mo.orient_with_ppm3(cplx, work, n_ter="in")
            info["seconds"] = round(time.time() - t0, 1)
            info["oriented_pdb"] = str(dest)
            nums = dict(_PPM_NUM.findall(info.get("ppm3_result") or ""))
            info["ppm3_thickness"] = (float(nums["thickn"]) if "thickn" in nums
                                      else None)
            info["ppm3_tilt"] = float(nums["tilt"]) if "tilt" in nums else None
            placed, missing = placed_by_coordinates(inp, cplx, dest)
            info["input_atoms_not_found"] = missing
            info["vs_opm"] = placement_vs(placed, ref)
            res["ppm3"] = info
        except Exception as e:                   # noqa: BLE001 - recorded
            res["ppm3"] = {"error": f"{type(e).__name__}: {e}"}
    except Exception as e:                       # noqa: BLE001 - recorded
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (work / "result.json").write_text(json.dumps(res, indent=1, default=str),
                                      encoding="utf-8")
    print(pid, "error" if "error" in res or "error" in res.get("ppm3", {})
          else "ok", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
