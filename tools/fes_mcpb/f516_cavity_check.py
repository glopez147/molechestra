"""f516_cavity_check.py - F516: independent checks of a PCMSolver cavity.

PCMSolver 1.2.3 refuses (upstream) or warns (conda build, "commuted to a
warning via patch") when the C-PCM S matrix is not positive-definite or the
nuclear apparent surface charge (ASC) misses Gauss' law by more than 1 %.
This script rebuilds the same matrix from the cavity PCMSolver writes
(`cavity.npz`) and tells the two failures apart:

    python f516_cavity_check.py CAVITY.npz GEOM.json [EPS] [FACTOR]

GEOM.json: {"simbolos": [...], "xyz": [[x, y, z], ...]} in angstrom (the
`esp.json` of an `molechestra mcpb` run has both keys).

What it prints (JSON):
  * flux of each nucleus through the discretised surface,
    sum_i a_i n_i.(r_i - R)/|r_i - R|^3 / 4 pi (1 = closed surface around
    the nucleus; purely geometric);
  * the lowest eigenvalues of S and the pairs of tesserae whose 2x2 block is
    already indefinite (1/d_ij > sqrt(S_ii S_jj)), with the atoms they
    belong to;
  * the nuclear ASC solved with an LU factorisation (numpy.linalg.solve)
    against PCMSolver's GaussEstimate. PCMSolver's C-PCM solves with a
    Cholesky factorisation (CPCMSolver.cpp, `llt().solve`), which is only
    valid for a positive-definite S.

Formulas, all from the PCMSolver 1.2.3 sources (tag v1.2.3):
  Collocation.cpp   S_ii = factor * sqrt(4 pi / a_i), factor 1.07 (default,
                    Input.cpp), S_ij = 1 / |r_i - r_j| (vacuum Green's function)
  CPCMSolver.cpp    S / ((eps - 1) / (eps + correction)), correction 0
  Molecule.cpp      GaussEstimate = -sum(Z) (eps - 1) / (eps + correction)
  Meddle.cpp        relative-difference threshold 1.0e-2
"""
from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np

BOHR = 0.52917721067
Z = {"H": 1, "C": 6, "N": 7, "O": 8, "S": 16, "FE": 26}
GAUSS_THRESHOLD = 1.0e-2          # Meddle.cpp, GaussCheck


def collocation_matrix(centres, areas, factor: float = 1.07) -> np.ndarray:
    """S of PCMSolver's collocation integrator, vacuum inside (bohr)."""
    centres = np.asarray(centres, float)
    areas = np.asarray(areas, float)
    d = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=2)
    np.fill_diagonal(d, 1.0)
    s = 1.0 / d
    np.fill_diagonal(s, factor * np.sqrt(4 * np.pi / areas))
    return s


def indefinite_pairs(s: np.ndarray) -> np.ndarray:
    """(i, j), i < j, whose 2x2 principal block of S is indefinite."""
    dg = np.sqrt(np.diag(s))
    off = np.triu(s, 1)
    return np.argwhere(off > np.outer(dg, dg))


def gauss_estimate(charges, eps: float, correction: float = 0.0) -> float:
    return -float(np.sum(charges)) * (eps - 1) / (eps + correction)


def _llt_unblocked(m: np.ndarray) -> int:
    """In-place lower Cholesky of a block, as Eigen's llt_inplace::unblocked:
    stops at the first pivot <= 0 and returns its index (-1 if none), with
    that diagonal entry and everything after it left as they were."""
    n = m.shape[0]
    for k in range(n):
        x = m[k, k] - (m[k, :k] @ m[k, :k] if k else 0.0)
        if x <= 0:
            return k
        x = np.sqrt(x)
        m[k, k] = x
        if k + 1 < n:
            if k:
                m[k + 1:, k] -= m[k + 1:, :k] @ m[k, :k]
            m[k + 1:, k] /= x
    return -1


def eigen_llt_solve(s: np.ndarray, b: np.ndarray):
    """x = S^-1 b the way Eigen 3 LLT does it (LLT.h: llt_inplace::blocked
    with its block size, then substitution with the lower triangle),
    INCLUDING its result when S is not positive-definite: Eigen does not
    abort, it leaves the factor incomplete and solves with it.
    Returns (x, index of the failed pivot or -1)."""
    m = np.array(s, float)
    n = m.shape[0]
    fail = -1
    if n < 32:
        fail = _llt_unblocked(m)
    else:
        bsz = min(max((n // 8) // 16 * 16, 8), 128)
        for k in range(0, n, bsz):
            bs = min(bsz, n - k)
            a11 = m[k:k + bs, k:k + bs]
            r = _llt_unblocked(a11)
            if r >= 0:
                fail = k + r
                break
            if k + bs < n:
                l11 = np.tril(a11)
                # A21 <- A21 L11^-T ; A22 <- A22 - A21 A21^T (lower part)
                m[k + bs:, k:k + bs] = np.linalg.solve(
                    l11, m[k + bs:, k:k + bs].T).T
                a21 = m[k + bs:, k:k + bs]
                m[k + bs:, k + bs:] -= np.tril(a21 @ a21.T)
    lo = np.tril(m)
    y = np.linalg.solve(lo, b)
    return np.linalg.solve(lo.T, y), fail


def main(npz: str, geom: str, eps: str = "4.0", factor: str = "1.07") -> int:
    eps_v, fac = float(eps), float(factor)
    c = np.load(npz)
    r = c["centers"].T
    a = c["weights"].ravel()
    n = c["normals"].T
    sc = c["elSphCenter"].T
    g = json.loads(open(geom).read())
    sym = g["simbolos"]
    nuc = np.asarray(g["xyz"], float) / BOHR
    q = np.array([Z[s.upper()] for s in sym], float)

    flux = np.array([(a * (n * (r - p)).sum(1)
                      / np.linalg.norm(r - p, axis=1) ** 3).sum() / (4 * np.pi)
                     for p in nuc])
    s = collocation_matrix(r, a, fac)
    w = np.linalg.eigvalsh(s)
    bad = indefinite_pairs(s)
    owner = np.array([int(np.argmin(np.linalg.norm(nuc - x, axis=1)))
                      for x in sc])
    v = np.array([(q / np.linalg.norm(nuc - x, axis=1)).sum() for x in r])
    f = (eps_v - 1) / eps_v
    asc = -f * np.linalg.solve(s, v)
    gauss = gauss_estimate(q, eps_v)
    # what PCMSolver's C-PCM computes: Cholesky of S / f (CPCMSolver.cpp)
    asc_llt, fail = eigen_llt_solve(s / f, v)
    asc_llt = -asc_llt
    out = {
        "n_tesserae": int(len(a)),
        "flux_min": float(flux.min()), "flux_max": float(flux.max()),
        "S_lowest_eigenvalues": [float(x) for x in w[:3]],
        "S_n_negative": int((w <= 0).sum()),
        "indefinite_pairs": [
            [f"{sym[owner[i]]}{owner[i] + 1}", f"{sym[owner[j]]}{owner[j] + 1}",
             float(1.0 / s[i, j]), float(a[i]), float(a[j])] for i, j in bad],
        "indefinite_pair_atoms": dict(Counter(sym[owner[k]]
                                              for k in bad.ravel())),
        "asc_lu": float(asc.sum()), "gauss": gauss,
        "rel_diff_lu": float(abs((asc.sum() - gauss) / gauss)),
        "asc_eigen_llt": float(asc_llt.sum()), "llt_failed_pivot": int(fail),
        "rel_diff_llt": float(abs((asc_llt.sum() - gauss) / gauss)),
        "gauss_threshold": GAUSS_THRESHOLD,
        "nuclear_energy_lu": float(0.5 * asc @ v),
    }
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(*sys.argv[1:]))
