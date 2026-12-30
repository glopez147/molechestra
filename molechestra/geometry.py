"""geometry.py - protein geometry checks for what the minimisation does NOT
fix.

Origin (2026-10-06): the six `3ZDN_*_loop_m*` systems passed 'validate' and
died at step 0 of the heating ("illegal memory access ... kNLSkinTest"). The
32-39 loop modelled by PDBFixer carried D amino acids and cis peptide bonds
without a proline; the minimisation can neither invert a Calpha nor rotate a
peptide bond, so the loop was left tangled with overlapping atoms (O of Asp36
0.39 A from the H of Gly37) and VDW at 4e6 kcal/mol after mini3.

The checks, all on numpy arrays so that they work the same on the output of
PDBFixer (loops.py) and on the final prmtop (s10_validate.py):

  * chirality: the CA-N-C-CB improper dihedral is ~ +34 degrees in an L amino
    acid and ~ -34 in a D one (measured on 3ZDN: 100 % of the residues of the
    crystal positive);
  * cis peptide bond (|omega| < 90) on a residue that is not a proline;
  * the LENGTH of the peptide bond (F881): below a real bond length there was
    no check at all, here or in 'validate';
  * non-bonded atoms closer than `cutoff` A (OVERLAP_CUTOFF);
  * the CB of Ile/Thr (a real chiral centre: inverted it is allo-Ile/Thr) and
    the names of the methyls of Leu/Val (CD1/CD2, CG1/CG2): PDBFixer completed
    a Leu228 of 3ZDN with the CD1 where the CD2 goes. The energy is the same,
    but tleap places the H by their NAMES and it left the HG 0.5 A from the
    CD2. Signs measured on 3ZDN (34 Leu, 34 Val, 18 Ile, 36 Thr of the
    crystal, 100 % the same).
"""

from __future__ import annotations

import itertools

import numpy as np

#: residue names of L amino acids (PDB + AMBER protonation variants)
AMINO_ACIDS = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "HSD", "HSE", "HSP", "CYX", "CYM", "ASH", "GLH",
    "LYN", "ARN", "TYM",
})
#: residues for which a cis peptide bond is normal (the X-Pro bond)
CIS_ALLOWED = frozenset({"PRO", "HYP"})
#: residue names whose peptide bond is judged with the crystallographic
#: reference distribution of `PEPTIDE_CN` (F881). It is AMINO_ACIDS and
#: nothing else ON PURPOSE: HYP is a MODIFIED residue, and the wwPDB judges a
#: non-standard residue with another criterion (|Z| > 2 against Mogul/CSD),
#: so giving it the sigmas of proline would be using a table that is not its
#: own. PRO is in AMINO_ACIDS, so the X-Pro bond keeps its own row.
POLYMER = AMINO_ACIDS
#: chiral centre at the CB of the side chain: the centre-a-b-c improper and its
#: sign in the natural amino acid (2S,3S-Ile; 2S,3R-Thr)
CB_CHIRAL = {"ILE": (("CB", "CA", "CG1", "CG2"), 1.0),
               "THR": (("CB", "CA", "OG1", "CG2"), 1.0)}
#: equivalent methyls with a conventional (IUPAC) name: the improper and its
#: right sign; if it comes out the other way round, swapping the names is enough
PROCHIRAL = {"LEU": (("CG", "CB", "CD1", "CD2"), -1.0),
               "VAL": (("CB", "CA", "CG1", "CG2"), -1.0)}
# --------------------------------------------------------------------------- #
# How strained a bond is (F881). Here and not in s10_validate.py because the
# same rule is applied twice: before tleap, on the coordinates of a modelled
# loop (loops.py), and after it, on the topology (s10_validate.py). One
# number, one place.
# --------------------------------------------------------------------------- #
#: strain energy (kcal/mol) at which a bond stops being a geometry and becomes
#: a preparation bug. OWN RULE: there is no published threshold for this. The
#: number is a choice, and this is why:
#:
#:  * it is not measured on a length but on the energy the FORCE FIELD puts on
#:    the bond, E = k (r - r0)^2 (`bond_strain`). On a topology, r0 and k come
#:    from the prmtop itself, so every bond of every force field is covered,
#:    each judged with its own stiffness, and nothing is invented.
#:  * 10 kcal/mol is 34 times the mean potential energy of a stretching mode
#:    at 300 K (`THERMAL_STRETCH_300K`). For one harmonic mode the chance of a
#:    thermal fluctuation reaching it is erfc(sqrt(E / kB T)) = 7e-9, so 7e-4
#:    bonds over a system of 1e5: it CANNOT be thermal motion, which is what
#:    an abort has to mean. The crystallographic outlier line, 5 sigma, is
#:    2.01 kcal/mol on the long side of the peptide bond (1.399 A) and 2.83 on
#:    the short one (1.259 A) - the two are not symmetric because the force
#:    field relaxes to 1.335 and Engh & Huber's mean is 1.329 - and those are
#:    9.5e-3 and 2.1e-3 per bond, i.e. 200 to 950 bonds of that same system:
#:    it says "rare in a deposited structure", not "impossible", which is why
#:    it only warns (`PEPTIDE_SIGMAS`).
#:  * on the peptide bond it is 0.143 A, i.e. 10.2 sigma of Engh & Huber.
#:  * measured: in a 5-HT2A model built by grafting, the 260 peptide bonds are
#:    1.3350 +- 0.0207 A (0.21 kcal/mol at one standard deviation, 48 times
#:    below the threshold) and the two graft junctions are 1.0225 A
#:    (47.9 kcal/mol, 4.8 times above) and 1.423 A (3.8 kcal/mol, below it:
#:    that one is caught by the 5 sigma warning). Signal and noise are two
#:    orders of magnitude apart.
#:  * it does NOT apply to every bond: see `s10_validate._soft_reason`. The
#:    metal-ligand bonds of the repository's own library
#:    (cofactors/published/metal/**/*.frcmod) run from k = 29.2 (ZN-N1 of
#:    ZAFF, 0.58 A) to 169.3 (its ZN-O2/ZN-ZO, 0.24 A), so with an abort they
#:    would have overruled the 3.0 A of MAX_METAL_BOND, which is closed
#:    (F190). They warn.
#:  * and the worst real case measured the other way round: the NADPH of 5G6R
#:    as deposited, against the parameters of `--cofactor nadp-gready`, peaks
#:    at 2.97 kcal/mol (test_f881_a_real_crystal_cofactor_is_not_rejected).
MAX_BOND_STRAIN = 10.0
#: mean potential energy (kcal/mol) of a harmonic stretching mode at 300 K,
#: kB T / 2 with kB = 0.0019872041 kcal/mol/K. The scale MAX_BOND_STRAIN is
#: measured against, and the one the error message quotes.
THERMAL_STRETCH_300K = 0.298
#: peptide C-N: (r0, sigma) in A, keyed by "the N is a proline". The only bond
#: of a protein with a PUBLISHED reference distribution.
#: Engh & Huber, Acta Cryst. A47, 392-400 (1991). SECONDARY SOURCE: the values
#: were read in the PROCHECK manual and in Rupp's tutorial, which reproduce
#: that table, not in the paper itself. The wwPDB pipeline uses the LATER
#: compilation (Engh & Huber 2001, International Tables Vol. F ch. 18.3), so
#: these sigmas are not exactly the ones its report prints.
PEPTIDE_CN = {False: (1.329, 0.014), True: (1.341, 0.016)}
#: how many sigmas of `PEPTIDE_CN` make a peptide bond worth looking at. NOT
#: our number: the wwPDB validation report says, for standard amino acids and
#: nucleotides, «A bond length (or angle) with |Z| > 5 is considered an
#: outlier worth inspection» (section 5.1 "Standard geometry" of every X-ray
#: validation report; same wording in the wwPDB user guide,
#: wwpdb.org/validation/2017/XrayValidationReportHelp, read 2026-12-22). It is
#: the criterion for the POLYMER only: for a ligand or a non-standard residue
#: the same pipeline uses |Z| > 2 against Mogul/CSD, which is why no check of
#: molechestra applies these sigmas outside the peptide bond.
PEPTIDE_SIGMAS = 5.0
#: (k, r0) of the backbone C-N, `parm10.dat` of AmberTools 26, line 70:
#:     C -N   490.0    1.335       JCC,7,(1986),230; AA
#: (the file itself cites Weiner et al., J. Comput. Chem. 7, 230 (1986)). It is
#: what tleap WILL use for every peptide bond of a protein, which is what lets
#: the same energy rule be applied to coordinates, before any topology exists.
PEPTIDE_BOND_PARM = (490.0, 1.335)


def bond_strain(dist: float, req: float, k: float) -> float:
    """Energy (kcal/mol) the force field puts on a bond measuring `dist` A.

    AMBER writes the bond term as E = K_r (r - r_eq)^2, WITHOUT a 1/2: the
    factor is absorbed into K_r, and the whole threshold hangs on that. The
    check, independent of the manual: parm10.dat gives CT-HC k = 340 and the
    sp3 C-H stretch is ~2950 cm-1, which for mu(C,H) means a true force
    constant of 686 kcal/mol/A2 = 2.02 x 340 (with the 1/2 not absorbed, the
    frequency would come out at 2950/sqrt(2) = 2086 cm-1). The same arithmetic
    on OW-HW (553 against the 3657 cm-1 of the water stretch) gives 1.94.
    """
    return k * (dist - req) ** 2


def peptide_bond_quality(dist: float, pro: bool) -> dict:
    """What is wrong with a peptide bond of `dist` A, measured both ways.

    `pro`: the N belongs to a proline (Engh & Huber give the X-Pro bond its
    own mean and sigma). Returns the two measurements, rounded for the report,
    and the two verdicts, decided on the UNROUNDED numbers: `outlier` (beyond
    PEPTIDE_SIGMAS: rare in a deposited structure) and `strained` (at or over
    MAX_BOND_STRAIN: not a geometry). Who warns and who aborts on each is the
    caller's decision, and it is not the same in the two places this is used.
    """
    r0, sigma = PEPTIDE_CN[bool(pro)]
    k, req = PEPTIDE_BOND_PARM
    z = (float(dist) - r0) / sigma
    e = bond_strain(float(dist), req, k)
    return {"dist": round(float(dist), 3), "sigmas": round(z, 1),
            "strain": round(e, 1), "outlier": abs(z) > PEPTIDE_SIGMAS,
            "strained": e >= MAX_BOND_STRAIN}


#: below this two non-bonded atoms are overlapping. Calibrated with two real
#: cases: 5G6R (it ran 3x50 ns without trouble) carries an H-H of 0.97 A left
#: by pdb2pqr that the minimisation resolves; the broken loop of 3ZDN had pairs
#: at 0.56 A. Bonded ones (O-H 0.96 A) are excluded separately.
OVERLAP_CUTOFF = 0.7
#: the same between two HEAVY atoms: the shortest heavy 1-3 pair is around
#: 2.1 A, so below 1.5 there is nothing legitimate (3ZDN: a CE of Lys 1.07 A
#: from the N of the next residue, which the general cutoff did not see)
OVERLAP_CUTOFF_HEAVY = 1.5


# --------------------------------------------------------------------------- #
# Kabsch: THE rigid superposition of the package (F870)                        #
# --------------------------------------------------------------------------- #
def kabsch(A, B):
    """Rigid superposition of A onto B (same order, one row per atom).

    Returns `(R, cA, cB, rmsd)` such that

        A2 = (A - cA) @ R.T + cB

    minimises the RMSD against B, which is the `rmsd` returned. `R` is always
    a ROTATION: the sign of the third singular direction is corrected with the
    determinant, so a pair that only fits as a mirror image gets the best
    rotation and a large RMSD, never a reflection (which would hand back the
    enantiomer of the molecule).

    One implementation on purpose (F870): stages 7 and 8, `crossdock`,
    `membrane_orient` and `xtal_waters` all superpose, each with its own
    calling convention, and four copies of the same algebra are four places
    for the conventions to drift apart. The wrappers there only reorder the
    arguments and the return value; the numbers come from here.

    Kabsch, Acta Cryst. A32 (1976) 922 and A34 (1978) 827.
    """
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    cA, cB = A.mean(0), B.mean(0)
    H = (A - cA).T @ (B - cB)
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    A2 = (A - cA) @ R.T + cB
    rmsd = float(np.sqrt(((A2 - B) ** 2).sum(1).mean()))
    return R, cA, cB, rmsd


def dihedral(p0, p1, p2, p3) -> float:
    """Dihedral p0-p1-p2-p3 in degrees, (-180, 180]."""
    p0, p1, p2, p3 = (np.asarray(p, dtype=float) for p in (p0, p1, p2, p3))
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w),
                                       np.dot(v, w))))


def is_d(ca, n, c, cb) -> bool:
    """True if the Calpha has the D configuration."""
    return dihedral(ca, n, c, cb) < 0.0


def is_cis(ca_i, c_i, n_j, ca_j) -> bool:
    """True if the peptide bond between i and j=i+1 is cis."""
    return abs(dihedral(ca_i, c_i, n_j, ca_j)) < 90.0


def _wrong_sign(at: dict, defs: tuple) -> bool:
    names, sign = defs
    if not all(k in at for k in names):
        return False
    return dihedral(*(at[k] for k in names)) * sign < 0.0


def swapped_methyls(resname: str, at: dict) -> bool:
    """True if a Leu/Val carries the names of its methyls the other way
    round."""
    defs = PROCHIRAL.get(resname)
    return defs is not None and _wrong_sign(at, defs)


def pairs_to_swap(resname: str, names) -> list[tuple[str, str]]:
    """Pairs of names (heavy atoms and their H) that have to be swapped to fix
    the methyls of a Leu/Val: CD1<->CD2, HD11<->HD21, etc."""
    defs = PROCHIRAL.get(resname)
    if defs is None:
        return []
    a, b = defs[0][2], defs[0][3]               # CD1, CD2 / CG1, CG2
    names = set(names)
    pairs = [(a, b)]
    for n in sorted(names):
        if n.startswith("H" + a[1:]) and len(n) > len(a):
            other = "H" + b[1:] + n[len(a):]
            if other in names:
                pairs.append((n, other))
    return pairs


def check_residues(residues: list[dict]) -> dict:
    """Chirality and omega of a chain of residues.

    Each residue is {"etiqueta": str, "resname": str, "atomos": {name: xyz},
    "unido_al_anterior": bool}. `unido_al_anterior` says whether its N is
    bonded to the C of the previous residue of the list (False on the first
    one of each chain and after a break).

    Returns {"d": [labels], "cis": [(label_i, label_j, omega)],
    "estereo": [Ile/Thr with the CB inverted],
    "metilos": [Leu/Val with CD1/CD2 or CG1/CG2 swapped],
    "peptide": [the C-N bonds that are not a normal length]}.

    `peptide` (F881) carries the dict of `peptide_bond_quality` per bond, plus
    `a` and `b`, and it lists every bond that fails EITHER of its two
    criteria. It is a measurement, not a verdict: `loops._is_sound` rejects a
    model only on `strained` and `s10_validate._check_geometry` only warns.
    (The key is in English and the older ones are not, because renaming those
    would change `validation.json`.)
    """
    d, cis, stereo, methyls, peptide = [], [], [], [], []
    previous = None
    for r in residues:
        at = r["atomos"]
        if (r["resname"] in AMINO_ACIDS and r["resname"] != "GLY"
                and all(k in at for k in ("CA", "N", "C", "CB"))
                and is_d(at["CA"], at["N"], at["C"], at["CB"])):
            d.append(r["etiqueta"])
        if r["resname"] in CB_CHIRAL and _wrong_sign(
                at, CB_CHIRAL[r["resname"]]):
            stereo.append(r["etiqueta"])
        if swapped_methyls(r["resname"], at):
            methyls.append(r["etiqueta"])
        if previous is not None and r.get("unido_al_anterior"):
            pa = previous["atomos"]
            if (r["resname"] not in CIS_ALLOWED
                    and all(k in pa for k in ("CA", "C"))
                    and all(k in at for k in ("N", "CA"))):
                w = dihedral(pa["CA"], pa["C"], at["N"], at["CA"])
                if abs(w) < 90.0:
                    cis.append((previous["etiqueta"], r["etiqueta"],
                                round(w, 1)))
            # F881: the LENGTH of that same bond, which nothing measured.
            # Only between two standard amino acids: the sigmas of
            # PEPTIDE_CN are the polymer's, and the wwPDB itself judges a
            # ligand or a non-standard residue by another criterion.
            if ("C" in pa and "N" in at and previous["resname"] in POLYMER
                    and r["resname"] in POLYMER):
                q = peptide_bond_quality(
                    float(np.linalg.norm(np.asarray(at["N"], dtype=float)
                                         - np.asarray(pa["C"], dtype=float))),
                    r["resname"] in CIS_ALLOWED)
                if q["outlier"] or q["strained"]:
                    peptide.append({"a": previous["etiqueta"],
                                    "b": r["etiqueta"], **q})
        previous = r
    return {"d": d, "cis": cis, "estereo": stereo, "metilos": methyls,
            "peptide": sorted(peptide, key=lambda x: -x["strain"])}


def _orthorhombic_box(box, cutoff: float) -> np.ndarray:
    """`box` as an array of the three lengths, checked for minimum image.

    Only an ORTHORHOMBIC cell (three lengths, 90 degree angles): the minimum
    image is then a rounding per axis. It is only valid if no side is
    shorter than twice the cutoff (otherwise one atom may see two images of
    the same partner within reach).
    """
    L = np.asarray(box, dtype=float).reshape(-1)
    if L.shape != (3,) or not np.all(np.isfinite(L)) or np.any(L <= 0):
        raise ValueError(f"orthorhombic box expected as (a, b, c), got {box!r}")
    if np.any(L < 2.0 * cutoff):
        raise ValueError(
            f"box {tuple(L)} has a side shorter than 2 x {cutoff} A: the "
            "minimum-image convention does not hold")
    return L


def pbc_delta(d, box) -> np.ndarray:
    """Minimum-image difference vector(s) in an orthorhombic `box`."""
    d = np.asarray(d, dtype=float)
    L = np.asarray(box, dtype=float)
    return d - L * np.round(d / L)


def pbc_distance(a, b, box) -> float:
    """Minimum-image distance between two points in an orthorhombic box."""
    return float(np.linalg.norm(pbc_delta(np.asarray(b) - np.asarray(a),
                                          box)))


def close_pairs(xyz, cutoff: float, box=None) -> np.ndarray:
    """Pairs (i, j), i < j, closer than `cutoff` A. An (n, 2) int array.

    With `box` = (a, b, c) of an orthorhombic cell, distances follow the
    minimum-image convention (F528): two atoms facing each other across a
    face of the box are a pair. The coordinates need not be inside [0, L).
    """
    xyz = np.asarray(xyz, dtype=float)
    if box is not None:
        L = _orthorhombic_box(box, cutoff)
        if len(xyz) < 2:
            return np.zeros((0, 2), dtype=int)
        return _close_pairs_pbc(xyz, cutoff, L)
    if len(xyz) < 2:
        return np.zeros((0, 2), dtype=int)
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return _close_pairs_grid(xyz, cutoff)
    pairs = cKDTree(xyz).query_pairs(cutoff, output_type="ndarray")
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def _close_pairs_grid(xyz: np.ndarray, cutoff: float) -> np.ndarray:
    """Fallback without scipy: a grid of cells of side `cutoff`."""
    cells = np.floor(xyz / cutoff).astype(np.int64)
    groups: dict[tuple, list[int]] = {}
    for i, c in enumerate(map(tuple, cells)):
        groups.setdefault(c, []).append(i)
    neighbours = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1)
                  for c in (-1, 0, 1)]
    out = []
    for c, idx in groups.items():
        ia = np.array(idx)
        for dv in neighbours:
            other = (c[0] + dv[0], c[1] + dv[1], c[2] + dv[2])
            if other < c or other not in groups:
                continue
            ib = np.array(groups[other])
            dist = np.linalg.norm(xyz[ia][:, None, :] - xyz[ib][None, :, :],
                                  axis=-1)
            for i, j in zip(*np.nonzero(dist < cutoff)):
                a, b = int(ia[i]), int(ib[j])
                if a != b:
                    out.append((min(a, b), max(a, b)))
    return np.array(sorted(set(out)), dtype=int).reshape(-1, 2)


def _wrap(xyz: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Coordinates folded into [0, L) (np.mod can round up to exactly L)."""
    w = np.mod(xyz, L)
    w[w >= L] = 0.0
    return w


def _close_pairs_pbc(xyz: np.ndarray, cutoff: float,
                     L: np.ndarray) -> np.ndarray:
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return _close_pairs_grid_pbc(xyz, cutoff, L)
    tree = cKDTree(_wrap(xyz, L), boxsize=L)
    pairs = tree.query_pairs(cutoff, output_type="ndarray")
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def _close_pairs_grid_pbc(xyz: np.ndarray, cutoff: float,
                          L: np.ndarray) -> np.ndarray:
    """Fallback without scipy: a periodic grid of cells of side >= cutoff."""
    w = _wrap(np.asarray(xyz, dtype=float), L)
    n = np.maximum(np.floor(L / cutoff).astype(np.int64), 1)
    cells = np.minimum(np.floor(w / (L / n)).astype(np.int64), n - 1)
    groups: dict[tuple, list[int]] = {}
    for i, c in enumerate(map(tuple, cells.tolist())):
        groups.setdefault(c, []).append(i)
    nx, ny, nz = (int(v) for v in n)
    offsets = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1)
               for c in (-1, 0, 1)]
    out = set()
    for c, idx in groups.items():
        ia = np.array(idx)
        # with fewer than 3 cells along an axis two offsets land on the same
        # cell: visit each neighbour cell once
        others = {((c[0] + dv[0]) % nx, (c[1] + dv[1]) % ny,
                   (c[2] + dv[2]) % nz) for dv in offsets}
        for other in others:
            if other < c or other not in groups:
                continue
            ib = np.array(groups[other])
            d = pbc_delta(w[ia][:, None, :] - w[ib][None, :, :], L)
            dist = np.linalg.norm(d, axis=-1)
            for i, j in zip(*np.nonzero(dist < cutoff)):
                a, b = int(ia[i]), int(ib[j])
                if a != b:
                    out.add((min(a, b), max(a, b)))
    return np.array(sorted(out), dtype=int).reshape(-1, 2)


def cell_matrix(box) -> np.ndarray:
    """The three cell vectors (rows) of a periodic box.

    `box` is (a, b, c) for an orthorhombic cell or (a, b, c, alpha, beta,
    gamma) in degrees, the six numbers of the last line of an Amber inpcrd.
    tleap writes the truncated octahedron of `solvateOct` as a triclinic cell
    with a = b = c and the three angles at 109.4712206 degrees; the cell
    built here (a along x, b in the xy plane) is the convention of
    `s10_validate._cell_vectors`.
    """
    v = np.asarray(box, dtype=float).reshape(-1)
    if v.shape == (3,):
        v = np.concatenate([v, [90.0, 90.0, 90.0]])
    if v.shape != (6,) or not np.all(np.isfinite(v)) or np.any(v[:3] <= 0):
        raise ValueError("box expected as (a, b, c[, alpha, beta, gamma]), "
                         f"got {box!r}")
    a, b, c = v[:3]
    al, be, ga = np.radians(v[3:])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz2 = c * c - cx * cx - cy * cy
    if cz2 <= 0:
        raise ValueError(f"box {box!r} has impossible angles")
    return np.array([[a, 0.0, 0.0],
                     [b * np.cos(ga), b * np.sin(ga), 0.0],
                     [cx, cy, np.sqrt(cz2)]])


#: the 13 lattice translations (n1, n2, n3) in {-1, 0, 1}^3, one of each +/-
#: pair: the pair (i, j + T) is the pair (j, i - T)
_HALF_SHELL = [n for n in itertools.product((-1, 0, 1), repeat=3)
               if n > (0, 0, 0)]


def close_pairs_cell(xyz, cutoff: float, box) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-image pairs closer than `cutoff` in ANY periodic cell (F540).

    Returns (pairs (n, 2) with i < j, minimum-image distances (n,)). `box` as
    in `cell_matrix`: orthorhombic or triclinic (the truncated octahedron of
    tleap's `solvateOct`, where the minimum image is NOT a rounding per axis).

    The coordinates are folded into the parallelepiped of the cell
    (fractional coordinates in [0, 1)). If `cutoff` is below the smallest
    distance between two opposite faces (w_k = 1 / |b_k|, b_k the reciprocal
    vectors), every fractional component of a pair closer than `cutoff` is
    below cutoff / w_k < 1: its image is one of the 27 translations
    n in {-1, 0, 1}^3, and no atom can reach its own image. For each of the 13
    translations of a half shell only the atoms in the slabs of width
    cutoff / w_k next to the faces that translation crosses are searched
    (with `close_pairs`: cKDTree, or the grid without scipy).
    """
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    H = cell_matrix(box)
    Hinv = np.linalg.inv(H)
    width = 1.0 / np.linalg.norm(Hinv, axis=0)
    if np.any(width <= cutoff):
        raise ValueError(
            f"cell {tuple(np.round(width, 3))} A between opposite faces: a "
            f"cutoff of {cutoff} A is not below the narrowest one, the "
            "minimum-image search does not hold")
    if len(xyz) < 2:
        return np.zeros((0, 2), dtype=int), np.zeros(0)
    frac = xyz @ Hinv
    frac -= np.floor(frac)
    frac[frac >= 1.0] = 0.0
    w = frac @ H
    t = cutoff / width                                   # per axis, < 1
    found_i, found_j, found_d = [], [], []
    p = close_pairs(w, cutoff)
    found_i.append(p[:, 0])
    found_j.append(p[:, 1])
    found_d.append(np.linalg.norm(w[p[:, 0]] - w[p[:, 1]], axis=1))
    for n in _HALF_SHELL:
        sel_a = np.ones(len(w), dtype=bool)
        sel_b = np.ones(len(w), dtype=bool)
        for k, nk in enumerate(n):
            if nk == 1:        # the image j + T lies past the upper face k
                sel_a &= frac[:, k] > 1.0 - t[k]
                sel_b &= frac[:, k] < t[k]
            elif nk == -1:
                sel_a &= frac[:, k] < t[k]
                sel_b &= frac[:, k] > 1.0 - t[k]
        ia, ib = np.nonzero(sel_a)[0], np.nonzero(sel_b)[0]
        if len(ia) == 0 or len(ib) == 0:
            continue
        pts = np.vstack([w[ia], w[ib] + np.asarray(n, dtype=float) @ H])
        na = len(ia)
        pq = np.sort(close_pairs(pts, cutoff), axis=1)    # p < q
        pq = pq[(pq[:, 0] < na) & (pq[:, 1] >= na)]       # one on each side
        found_i.append(ia[pq[:, 0]])
        found_j.append(ib[pq[:, 1] - na])
        found_d.append(np.linalg.norm(pts[pq[:, 0]] - pts[pq[:, 1]], axis=1))
    i = np.concatenate(found_i).astype(int)
    j = np.concatenate(found_j).astype(int)
    d = np.concatenate(found_d)
    keep = i != j
    i, j, d = np.minimum(i, j)[keep], np.maximum(i, j)[keep], d[keep]
    # one row per pair, the shortest image first
    order = np.lexsort((d, j, i))
    i, j, d = i[order], j[order], d[order]
    first = np.ones(len(i), dtype=bool)
    first[1:] = (i[1:] != i[:-1]) | (j[1:] != j[:-1])
    return np.stack([i[first], j[first]], axis=1).reshape(-1, 2), d[first]


def overlaps(xyz, bond_pairs, cutoff: float = OVERLAP_CUTOFF,
                  heavy=None,
                  cutoff_heavy: float = OVERLAP_CUTOFF_HEAVY,
                  box=None) -> list[tuple]:
    """Pairs of NON-bonded overlapping atoms: [(i, j, dist)].

    Any pair closer than `cutoff`; and if `heavy` is given (a boolean mask per
    atom), also the pairs of two heavy atoms closer than `cutoff_heavy`.
    Bonded (1-2) pairs are excluded: an O-H measures 0.96 A. The 1-3 ones need
    not be (the shortest, H-C-H, is around 1.5 A; between heavy atoms, 2.1 A).

    With `box` (3 or 6 numbers, see `cell_matrix`) `dist` is the
    minimum-image distance (F540): two atoms facing each other across a face
    of the cell are a pair, also in the truncated octahedron.
    """
    xyz = np.asarray(xyz, dtype=float)
    bonded = {(min(a, b), max(a, b)) for a, b in bond_pairs}
    reach = cutoff if heavy is None else max(cutoff, cutoff_heavy)
    if box is not None:
        pairs, dists = close_pairs_cell(xyz, reach, box)
    else:
        pairs = close_pairs(xyz, reach)
        dists = [None] * len(pairs)
    out = []
    for (i, j), dist in zip(pairs, dists):
        i, j = int(i), int(j)
        if (i, j) in bonded:
            continue
        d = (float(np.linalg.norm(xyz[i] - xyz[j])) if dist is None
             else float(dist))
        if d < cutoff or (heavy is not None and heavy[i] and heavy[j]
                          and d < cutoff_heavy):
            out.append((i, j, round(d, 3)))
    return sorted(out, key=lambda t: t[2])
