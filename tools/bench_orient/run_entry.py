"""Orientation benchmark, one OPM entry (F745).

Orients the protein of one OPM entry with the two methods `--membrane`
offers and compares each placement with OPM's and with each other:

* PPM3: `molechestra.membrane_orient.orient_with_ppm3`, the code path of
  `--membrane-orient ppm3` (AmberTools 26 `immers`, packmol-memgen's deck).
* MEMEMBED: packmol-memgen's `pymemembed_align` as `--membrane-orient
  memembed` (the default) reaches it: `memembed_align_replacement` with
  `keepligs=True` (molechestra passes `--keepligs`), `opt="3"` (packmol-memgen's
  `--mem_opt` default, not changed by molechestra), `barrel=False` (molechestra never
  passes `--barrel`), `n_ter="in"` (molechestra's default, F730) and `cpus=1`
  (packmol-memgen's default; molechestra does not pass `--cpus`). pymemembed does
  not seed its genetic algorithm, so here each run is seeded (numpy's global
  RNG and numba's, which are separate) and repeated with several seeds.

Input: OPM's own coordinates (ATOM records, no hydrogens, one altloc, no DUM
or HETATM), moved by a random rigid motion (seeded), so that every method
starts from the same atoms OPM placed but none starts in OPM's frame.

Metrics (the definitions of `membrane_orient.compare_with_opm`, F650): the
angle between the membrane normals after a Kabsch fit of the same heavy
atoms (folded above 90 deg, "flipped"), and the centre of those atoms along
the normal against OPM's (both frames have the hydrophobic midplane at
z = 0). PPM3 also gives a hydrophobic thickness, compared with OPM's
REMARK; MEMEMBED's slab is fixed (+-15 A DUM planes) and is not compared.

Usage: python run_entry.py PDBID OUTDIR [--seeds 42 43 44] [--barrel]
       [--skip-ppm3]
Writes OUTDIR/PDBID/result.json (also on failure, with "error").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from molechestra import membrane_orient as mo
from molechestra import pdbio


def _key(a):
    return (a.chain, a.resseq, a.icode, a.resname, a.name)


def heavy_coords(pdb: Path, *, atom_only: bool = False) -> dict:
    out = {}
    for a in pdbio.iter_atoms(pdb):
        if a.resname == "DUM" or not mo._heavy(a):
            continue
        if atom_only and a.record != "ATOM":
            continue
        out.setdefault(_key(a), (a.x, a.y, a.z))
    return out


def random_rotation(rng) -> np.ndarray:
    """Uniform random rotation (Shoemake's quaternion method)."""
    u1, u2, u3 = rng.random(3)
    q = np.array([np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
                  np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
                  np.sqrt(u1) * np.sin(2 * np.pi * u3),
                  np.sqrt(u1) * np.cos(2 * np.pi * u3)])
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def write_input(opm_pdb: Path, dest: Path, seed: int) -> dict:
    """OPM's protein (ATOM, heavy, one altloc) moved by a seeded random
    rigid motion; the first model only (pdbio.iter_atoms, F60)."""
    rng = np.random.default_rng(seed)
    rot = random_rotation(rng)
    atoms = [a for a in pdbio.iter_atoms(opm_pdb)
             if a.record == "ATOM" and a.resname != "DUM" and mo._heavy(a)]
    xyz = np.array([[a.x, a.y, a.z] for a in atoms])
    cen = xyz.mean(axis=0)
    shift = rng.uniform(-20.0, 20.0, 3)
    new = (xyz - cen) @ rot.T + cen + shift
    chains = set()
    with open(dest, "w", encoding="utf-8", newline="\n") as f:
        for i, (a, p) in enumerate(zip(atoms, new), start=1):
            raw = a.raw.rstrip("\n").ljust(80)
            line = (f"ATOM  {i % 100000:5d} {raw[12:16]} {raw[17:30]}"
                    f"{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{raw[54:80]}")
            f.write(line.rstrip() + "\n")
            chains.add(a.chain)
        f.write("END\n")
    return {"heavy_atoms": len(atoms),
            "residues": len({(a.chain, a.resseq, a.icode) for a in atoms}),
            "chains": "".join(sorted(chains)),
            "input_rotation_seed": seed}


def placement_vs(source: dict, target: dict) -> dict:
    """Placement `source` (frame: z normal, midplane z=0) against `target`
    (same convention), over the heavy atoms both carry: the F650 metric."""
    shared = sorted(set(source) & set(target))
    if len(shared) < mo.MIN_PAIRED:
        raise mo.NotComparable(f"only {len(shared)} shared heavy atoms")
    src = np.array([source[k] for k in shared])
    dst = np.array([target[k] for k in shared])
    rot, rmsd = mo._kabsch(src, dst)
    angle = float(np.degrees(np.arccos(np.clip(rot[2, 2], -1.0, 1.0))))
    flipped = angle > 90.0
    cz = float(src[:, 2].mean())
    tz = float(dst[:, 2].mean())
    cz = -cz if flipped else cz
    return {"normal_angle_deg": round(angle, 3),
            "tilt_deg": round(180.0 - angle if flipped else angle, 3),
            "flipped": flipped,
            "centre_z": round(cz, 3), "ref_centre_z": round(tz, 3),
            "dz": round(cz - tz, 3),
            "fit_rmsd": round(rmsd, 4), "paired_atoms": len(shared)}


_PPM_NUM = re.compile(r"(\w+)=\s*(-?[0-9.]+)")


def run_ppm3(inp: Path, work: Path) -> dict:
    t0 = time.time()
    dest, info = mo.orient_with_ppm3(inp, work, n_ter="in")
    info["seconds"] = round(time.time() - t0, 1)
    info["oriented_pdb"] = str(dest)
    nums = dict(_PPM_NUM.findall(info.get("ppm3_result") or ""))
    info["ppm3_thickness"] = float(nums["thickn"]) if "thickn" in nums else None
    info["ppm3_tilt"] = float(nums["tilt"]) if "tilt" in nums else None
    return info


def _seed_all(seed: int) -> None:
    """numpy's global RNG (run_ga's initial population) and numba's own
    (the jitted crossover/mutation/selection): they are separate states."""
    import numba

    @numba.njit
    def _nb_seed(s):
        np.random.seed(s)

    np.random.seed(seed)
    _nb_seed(seed)


class _Shim:
    """What memembed_align_replacement reads from PACKMOLMemgen."""
    cpus = 1


def run_memembed(inp: Path, work: Path, seed: int, barrel: bool = False
                 ) -> dict:
    from packmol_memgen.lib.pymemembed.memembed_wrapper import (
        memembed_align_replacement)
    sub = work / f"memembed_s{seed}"
    sub.mkdir(parents=True, exist_ok=True)
    pdb = sub / "in.pdb"
    shutil.copyfile(inp, pdb)
    _seed_all(seed)
    t0 = time.time()
    out = memembed_align_replacement(_Shim(), str(pdb), keepligs=True,
                                     n_ter="in", opt="3", barrel=barrel,
                                     overwrite=True)
    secs = round(time.time() - t0, 1)
    energy = None
    embed = Path(str(out).replace("_EMBED_ligs.pdb", "_EMBED.pdb"))
    with open(embed, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("HEADER MEMBRANE_ENERGY"):
                energy = float(line.split()[-1])
                break
    return {"oriented_pdb": str(out), "seconds": secs, "seed": seed,
            "energy": energy, "barrel": barrel}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdbid")
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--input-seed", type=int, default=42)
    # secondary experiment (F746): pymemembed's beta-barrel potential, which
    # molechestra never asks for; PPM3 is skipped there (it has no such switch)
    ap.add_argument("--barrel", action="store_true")
    ap.add_argument("--skip-ppm3", action="store_true")
    args = ap.parse_args(argv)
    pid = args.pdbid.lower()
    work = (args.outdir / pid).resolve()
    work.mkdir(parents=True, exist_ok=True)
    res = {"pdbid": pid, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        opm = mo.fetch_opm(pid, work)
        if opm is None:
            raise RuntimeError("OPM has no file for this entry")
        res["opm_file_sha256"] = hashlib.sha256(opm.read_bytes()).hexdigest()
        res["opm_url"] = mo.OPM_URL.format(pdb_id=pid)
        half = mo.opm_half_thickness(opm)
        res["opm_half_thickness"] = half
        ref = heavy_coords(opm, atom_only=True)
        refz = np.array(list(ref.values()))[:, 2]
        res["opm_span_both_planes"] = (None if half is None else bool(
            refz.min() <= -half and refz.max() >= half))
        inp = work / "input.pdb"
        res["input"] = write_input(opm, inp, args.input_seed)

        placed = {}
        try:
            if args.skip_ppm3:
                raise RuntimeError("skipped (--skip-ppm3)")
            info = run_ppm3(inp, work)
            res["ppm3"] = info
            placed["ppm3"] = heavy_coords(Path(info["oriented_pdb"]))
            res["ppm3"]["vs_opm"] = placement_vs(placed["ppm3"], ref)
        except Exception as e:                   # noqa: BLE001 - recorded
            res["ppm3"] = {"error": f"{type(e).__name__}: {e}"}

        res["memembed"] = []
        for s in args.seeds:
            try:
                info = run_memembed(inp, work, s, barrel=args.barrel)
                xyz = heavy_coords(Path(info["oriented_pdb"]))
                placed[f"memembed_s{s}"] = xyz
                info["vs_opm"] = placement_vs(xyz, ref)
            except Exception as e:               # noqa: BLE001 - recorded
                info = {"seed": s, "error": f"{type(e).__name__}: {e}"}
            res["memembed"].append(info)

        # between methods and between seeds (no reference: angle only)
        between = {}
        names = sorted(placed)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                try:
                    between[f"{a}__{b}"] = placement_vs(placed[a], placed[b])
                except Exception as e:           # noqa: BLE001 - recorded
                    between[f"{a}__{b}"] = {"error": str(e)}
        res["between"] = between
    except Exception as e:                       # noqa: BLE001 - recorded
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (work / "result.json").write_text(json.dumps(res, indent=1),
                                      encoding="utf-8")
    print(pid, "error" if "error" in res else "ok", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
