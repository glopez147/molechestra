"""xtal_waters.py - where the kept crystallographic waters ended up in the
prmtop (F383).

`--keep-waters` waters go into complex.pdb as `WAT` (separate/assemble write
only their O; tleap rebuilds the H). In the prmtop they are indistinguishable
from the box waters by name: tleap moves every WAT to the end, after the solute
AND the salt (measured on 1CA2: protein 1-256, ZN 257, the salt 258-305 and the
crystal water is the first WAT, 306). They keep the name `WAT` on purpose: a
resname of their own would lose SETTLE (`watnam='WAT'`) and every count by WAT.

So they are located by COORDINATES: tleap keeps the coordinates of the atoms
it reads from the PDB (F58), but `solvateoct` rotates and translates the whole
solute (measured on 1CA2). The heavy atoms of complex.pdb are superposed on the
same atoms of the inpcrd (Kabsch), the crystal O are carried over with that
fit and each one has to land on the O of exactly ONE WAT of the prmtop. If the
solute does not superpose, or a crystal O lands on nothing, this ABORTS: a
wrong residue number would restrain a box water and leave the crystal one
free, which is the bug this fixes but invisible.

The result (1-based residue numbers, the numbering of AMBER/cpptraj masks
`:N`) goes to crystal_waters.json, with the sha256 of the prmtop it was
measured on. `md-inputs` builds the restraint mask from it.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from . import pdbio, reskey
from . import prmtop as prmtop_io
from .errors import StageError
from .resnames import BULK_SOLVENT, TLEAP_WATER

LOG = logging.getLogger("molechestra")

#: largest RMSD (A) of the superposition of the heavy atoms of complex.pdb on
#: the inpcrd. Both carry the same coordinates up to a rigid motion: the PDB
#: has 3 decimals (rounding error <= 0.0005 A per coordinate) and the inpcrd 7,
#: so a real match gives ~0.001 A. 0.01 A leaves room for rounding and nothing
#: else (a single atom misplaced by 0.1 A in a 6-atom fit already exceeds it).
FIT_RMSD_MAX = 0.01

#: largest distance (A) between a crystal O carried over with the fit and the
#: O of its WAT in the inpcrd. Same reasoning as FIT_RMSD_MAX: 2x the fit
#: tolerance; the next water O is never closer than ~2.5 A.
MATCH_TOL = 0.02


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def crystal_oxygens(complex_pdb: Path) -> list[tuple[float, float, float]]:
    """The O of the crystal waters assemble wrote into complex.pdb (every WAT
    there is a crystal water: the box ones do not exist yet)."""
    return [(a.x, a.y, a.z) for a in pdbio.iter_atoms(complex_pdb)
            if a.resname.strip() == TLEAP_WATER and a.name.strip() == "O"]


def _pdb_residues(complex_pdb: Path) -> list[tuple[str, dict]]:
    """[(resname, {atom name: xyz of heavy atoms})] of the solute of
    complex.pdb, in file order (crystal waters and salt-like names left out,
    as they are left out of the prmtop side)."""
    out: list[tuple[str, dict]] = []
    key = None
    for a in pdbio.iter_atoms(complex_pdb):
        rn = a.resname.strip()
        if rn in BULK_SOLVENT:
            key = None
            continue
        k = (*reskey.of(a), rn)
        if k != key:
            out.append((rn, {}))
            key = k
        el = (a.element or "").strip().upper()
        if el == "H" or (not el and a.name.strip().startswith("H")):
            continue
        out[-1][1][a.name.strip()] = (a.x, a.y, a.z)
    return out


def _kabsch(P, Q):
    """Rotation R and centroids so that R (P - cP) + cQ ~ Q. Returns
    (R, cP, cQ, rmsd, max deviation).

    `geometry.kabsch` (F870) plus the WORST atom, which is the number the
    error message of `locate` reports: an RMSD under the tolerance with one
    atom metres away is a different failure from a fit that is uniformly bad,
    and the caller has to be able to tell them apart."""
    import numpy as np

    from .geometry import kabsch as _core
    R, cP, cQ, _rmsd = _core(P, Q)
    fit = (R @ (np.asarray(P, float) - cP).T).T + cQ
    dev = np.linalg.norm(fit - np.asarray(Q, float), axis=1)
    return R, cP, cQ, float(np.sqrt((dev ** 2).mean())), float(dev.max())


def locate(prmtop: Path, inpcrd: Path, complex_pdb: Path) -> dict:
    """{'residues': [1-based prmtop residue of each crystal water, in the
    order of complex.pdb], 'fit_rmsd', 'fit_atoms', 'max_dev'}.

    Aborts (StageError) if the solute does not superpose or a crystal O does
    not land on exactly one WAT O."""
    import numpy as np
    from .restraints import _read_inpcrd

    oxygens = crystal_oxygens(complex_pdb)
    if not oxygens:
        return {"residues": [], "fit_rmsd": None, "fit_atoms": 0,
                "max_dev": None}

    labels = prmtop_io.residue_labels(prmtop)
    pointers = prmtop_io.residue_pointers(prmtop)
    names = prmtop_io.field(prmtop, "ATOM_NAME")
    natom = prmtop_io.natom(prmtop)
    if len(names) != natom or len(pointers) != len(labels):
        raise StageError(f"[crystal waters] {Path(prmtop).name} is truncated "
                         "(ATOM_NAME/RESIDUE_POINTER do not add up).")
    try:
        xyz = _read_inpcrd(inpcrd, natom)
    except (OSError, ValueError) as e:
        raise StageError(f"[crystal waters] cannot read {Path(inpcrd).name} "
                         f"with the {natom} atoms of the prmtop: {e}")
    bounds = pointers + [natom + 1]

    def atoms_of(r: int) -> range:          # r 0-based -> 0-based atoms
        return range(bounds[r] - 1, bounds[r + 1] - 1)

    # 1) superpose the solute of complex.pdb on the same atoms of the inpcrd:
    #    residues paired in order, atoms by name (the H and anything tleap
    #    added are not in complex.pdb, so they never pair)
    solute = [r for r, lab in enumerate(labels) if lab not in BULK_SOLVENT]
    P, Q = [], []
    for (rn, atoms), r in zip(_pdb_residues(complex_pdb), solute):
        if rn != labels[r]:
            continue
        for i in atoms_of(r):
            name = names[i].strip()
            if name in atoms:
                P.append(atoms[name])
                Q.append(xyz[i])
    if len(P) < 3:
        raise StageError(
            "[crystal waters] the solute of complex.pdb and that of the prmtop "
            f"share only {len(P)} heavy atom(s) by residue and name: they "
            "cannot be superposed to find where the crystal waters went. Was "
            "the prmtop built from this complex.pdb? Re-run 'molechestra tleap'.")
    R, cP, cQ, rmsd, max_dev = _kabsch(P, Q)
    if rmsd > FIT_RMSD_MAX:
        raise StageError(
            f"[crystal waters] the heavy atoms of complex.pdb do not superpose "
            f"on the inpcrd (fit RMSD {rmsd:.3f} A over {len(P)} atoms, "
            f"tolerance {FIT_RMSD_MAX} A; worst atom {max_dev:.3f} A). tleap "
            "keeps the PDB coordinates up to a rigid motion, so the prmtop/"
            "inpcrd were not built from this complex.pdb: re-run 'molechestra "
            "tleap'. Without that the crystal waters cannot be told apart "
            "from the box ones and their O would not be restrained.")

    # 2) every crystal O, carried over, has to fall on ONE WAT O
    wat_res = [r for r, lab in enumerate(labels) if lab == TLEAP_WATER]
    wat_o = []
    for r in wat_res:
        o = [i for i in atoms_of(r) if names[i].strip() == "O"]
        wat_o.append(o[0] if o else None)
    have = [(r, i) for r, i in zip(wat_res, wat_o) if i is not None]
    if not have:
        raise StageError("[crystal waters] the prmtop has no WAT with an O "
                         f"atom, and complex.pdb carries {len(oxygens)} "
                         "crystal water(s).")
    W = np.asarray([xyz[i] for _r, i in have])
    moved = (R @ (np.asarray(oxygens) - cP).T).T + cQ
    found: list[int] = []
    worst = 0.0
    for k, o in enumerate(moved):
        d = np.linalg.norm(W - o, axis=1)
        hits = np.nonzero(d <= MATCH_TOL)[0]
        if len(hits) != 1:
            near = float(d.min())
            raise StageError(
                f"[crystal waters] crystal water {k + 1} of complex.pdb (O at "
                f"{oxygens[k][0]:.3f} {oxygens[k][1]:.3f} "
                f"{oxygens[k][2]:.3f}) does not land on exactly one WAT O "
                f"of the inpcrd ({len(hits)} within {MATCH_TOL} A; the "
                f"nearest at {near:.3f} A). tleap does not move the waters "
                "it reads (F58), so the prmtop is not the one built from "
                "this complex.pdb: re-run 'molechestra tleap'.")
        worst = max(worst, float(d[hits[0]]))
        found.append(have[int(hits[0])][0] + 1)        # 1-based
    if len(set(found)) != len(found):
        raise StageError("[crystal waters] two crystal waters of complex.pdb "
                         "land on the same WAT of the prmtop: "
                         f"{sorted(found)}.")
    return {"residues": found, "fit_rmsd": round(rmsd, 5),
            "fit_atoms": len(P), "max_dev": round(worst, 5)}


def ensure(ctx, prmtop: Path | None = None, inpcrd: Path | None = None,
           *, force: bool = False) -> list[int]:
    """The 1-based residue numbers of the crystal waters of THIS prmtop.

    Reads crystal_waters.json when it was measured on the same prmtop and
    complex.pdb (sha256 of both) and `force` is not set; otherwise locates them and rewrites it.
    Without complex.pdb, or with no WAT in it, there are none: [] (and no
    prmtop is read, so a system without --keep-waters behaves as before)."""
    p = ctx.paths
    prmtop = Path(prmtop or p.prmtop)
    inpcrd = Path(inpcrd or p.inpcrd)
    dst = p.crystal_waters_json
    if not p.complex_pdb.exists() or not crystal_oxygens(p.complex_pdb):
        expected = (ctx.state.data.get("stages", {}).get("assemble", {})
                    .get("extra", {}).get("crystal_waters") or 0)
        if expected and not p.complex_pdb.exists():
            raise StageError(
                f"[crystal waters] state.json says {expected} crystal "
                f"water(s) went into the complex, but {p.complex_pdb.name} is "
                "missing: without it they cannot be located in the prmtop to "
                "restrain them. Re-run 'molechestra assemble'.")
        if dst.exists():
            dst.unlink()        # a stale list would restrain someone else
        return []
    sha = _sha256(prmtop)
    sha_cpx = _sha256(p.complex_pdb)
    if dst.exists() and not force:
        try:
            data = json.loads(dst.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if (data.get("prmtop_sha256") == sha
                and data.get("complex_sha256") == sha_cpx) and isinstance(
                data.get("residues"), list):
            return [int(r) for r in data["residues"]]
    res = locate(prmtop, inpcrd, p.complex_pdb)
    data = {"numbering": "1-based", "prmtop": prmtop.name,
            "prmtop_sha256": sha, "complex_sha256": sha_cpx, **res,
            "note": "residues of the prmtop (AMBER/cpptraj ':N') holding the "
                    "kept crystal waters of complex.pdb, in its order; their "
                    "O is restrained with the solute (F383)"}
    dst.write_text(json.dumps(data, indent=1), encoding="utf-8")
    LOG.info("crystal waters: %d located in %s by coordinates (residue(s) %s;"
             " fit of %d heavy atoms, RMSD %.4f A; worst O %.4f A) -> %s",
             len(res["residues"]), prmtop.name,
             ranges(res["residues"]), res["fit_atoms"], res["fit_rmsd"],
             res["max_dev"], dst.name)
    return res["residues"]


def ranges(numbers) -> str:
    """[306, 307, 308, 400] -> '306-308,400' (the list syntax of masks)."""
    nums = sorted({int(n) for n in numbers})
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ",".join(out)
