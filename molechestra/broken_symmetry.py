"""Broken-symmetry (BS) initial guess for antiferromagnetically coupled
iron-sulfur clusters (F260).

Why. The ground state of [Fe2S2]2+/+ and [Fe3S4]+/0 comes from high-spin Fe
ions coupled ANTIFERROMAGNETICALLY: S = 0 for [Fe2S2]2+, S = 1/2 for [Fe2S2]+,
S = 2 for [Fe3S4]0 (Carvalho & Swart, J. Chem. Inf. Model. 54 (2014) 613-620,
doi:10.1021/ci400718m, Table 1; they get it "via the broken spin symmetry
approximation", Computational Details). A single-determinant UKS calculation
started from SAD with the low multiplicity does not land there: it falls into a
low-spin or ferromagnetic solution, and every Hessian and ESP computed on it
would be of ANOTHER electronic state. The BS determinant has to be built.

How (the usual "flip the spins of one fragment" recipe, done with the
orbitals of the high-spin solution, which SAD reaches without trouble):

  1. high-spin UKS (all the Fe spins parallel, M_S = S_max) -> Ca, Cb;
  2. corresponding orbitals (Amos & Hall, Proc. R. Soc. A 263 (1961) 483):
     SVD of Ca_occ^T S Cb_occ splits the occupied alpha space into the part
     paired with the beta orbitals and the n_mag "magnetic" orbitals that have
     no beta partner (the unpaired d electrons);
  3. the magnetic orbitals are rotated to be localised on, or away from, the Fe
     atoms to flip (eigenvectors of their projection onto the span of the basis
     functions of those Fe), and the n_flip most localised on them move from
     alpha to beta;
  4. those occupied sets are the GUESS READ of the low-multiplicity SCF, which
     then converges to the BS state (and its signs are checked afterwards).

n_flip follows from the target multiplicity: M_S = (n_mag - 2 n_flip)/2, so
n_flip = (n_mag - (mult - 1)) / 2. For [Fe2S2]2+ (two Fe(III), n_mag = 10)
and mult 1 it flips 5 on one Fe; for [Fe2S2]+ (n_mag = 9) and mult 2 it flips 4.

Pure numpy: it is used by the Psi4 worker (mcpb_worker.py) and tested here
without Psi4.
"""
from __future__ import annotations

KEY = "broken_symmetry"


def parse_spec(values: list[str] | None) -> dict | None:
    """`broken_symmetry <hs_mult> <fe> [<fe> ...]` of the MCPB input (MCPB.py
    ignores keys it does not know). <fe> are 1-based ordinals of the Fe atoms
    IN ORDER OF APPEARANCE in the QM model: the spins of those flip."""
    if not values:
        return None
    try:
        nums = [int(v) for v in values]
    except ValueError:
        raise ValueError(f"{KEY}: integers expected (high-spin multiplicity "
                         f"and the Fe to flip), got {' '.join(values)}") from None
    if len(nums) < 2 or nums[0] < 2 or any(n < 1 for n in nums[1:]):
        raise ValueError(f"{KEY}: '<high-spin multiplicity> <Fe ordinal> "
                         f"[...]' expected, got {' '.join(values)}")
    if len(set(nums[1:])) != len(nums[1:]):
        raise ValueError(f"{KEY}: an Fe is repeated in {' '.join(values)}")
    return {"hs_mult": nums[0], "flip": nums[1:]}


#: SCF options accepted by `psi4_scf_options` (convergence aids only: none of
#: them changes the method, the basis or the state)
SCF_OPTIONS = {"soscf": bool, "soscf_start_convergence": float,
               "soscf_max_iter": int, "level_shift": float,
               "level_shift_cutoff": float, "damping_percentage": float,
               "damping_convergence": float, "maxiter": int,
               "diis_max_vecs": int}


def parse_scf_options(values: list[str] | None) -> dict:
    """`psi4_scf_options soscf=true level_shift=0.1` -> {"soscf": True, ...}.
    Only the convergence aids of SCF_OPTIONS."""
    out = {}
    for v in values or []:
        k, _, val = v.partition("=")
        k = k.strip().lower()
        if k not in SCF_OPTIONS or not val:
            raise ValueError(f"psi4_scf_options: '{v}' is not one of "
                             f"{', '.join(SCF_OPTIONS)} (key=value)")
        kind = SCF_OPTIONS[k]
        if kind is bool:
            if val.lower() not in ("true", "false"):
                raise ValueError(f"psi4_scf_options: {k} is true or false")
            out[k] = val.lower() == "true"
        else:
            out[k] = kind(val)
    return out


def n_flip(hs_mult: int, mult: int) -> int:
    """Number of magnetic orbitals that go from alpha to beta."""
    n_mag = hs_mult - 1
    twice = n_mag - (mult - 1)
    if mult > hs_mult or twice % 2:
        raise ValueError(f"multiplicity {mult} cannot be reached from the "
                         f"high-spin one {hs_mult} by flipping whole electrons")
    if twice == 0:
        raise ValueError(f"multiplicity {mult} is the high-spin one: there is "
                         "nothing to flip")
    return twice // 2


def flip_atoms(symbols: list[str], flip: list[int]) -> list[int]:
    """0-based atom indices of the Fe ordinals (1-based) of `flip`."""
    fe = [i for i, s in enumerate(symbols) if s.strip().upper() == "FE"]
    bad = [k for k in flip if k > len(fe)]
    if bad:
        raise ValueError(f"{KEY}: the model has {len(fe)} Fe, the ordinal(s) "
                         f"{bad} do not exist")
    return [fe[k - 1] for k in flip]


def bs_orbitals(S, Ca, Cb, na: int, nb: int, centre_of, atoms: list[int],
                nflip: int):
    """Occupied alpha and beta orbitals of the BS guess.

    S: overlap (nbf x nbf); Ca, Cb: orbitals of the high-spin solution (nbf x
    nmo, occupied first); na > nb its occupations; centre_of[mu]: atom of basis
    function mu; atoms: atoms whose spins flip. Returns (Ca_occ, Cb_occ, w)
    with Ca_occ (nbf x na - nflip), Cb_occ (nbf x nb + nflip) and w the weights
    on `atoms` of the flipped orbitals (close to 1 when the split is clean)."""
    import numpy as np
    S = np.asarray(S, float)
    ca = np.asarray(Ca, float)[:, :na]
    cb = np.asarray(Cb, float)[:, :nb]
    n_mag = na - nb
    if not 0 < nflip <= n_mag:
        raise ValueError(f"cannot flip {nflip} of {n_mag} magnetic orbitals")
    # corresponding orbitals: the last na - nb columns of U span the alpha
    # occupied space orthogonal to every occupied beta orbital
    u, _, _ = np.linalg.svd(ca.T @ S @ cb)
    rot = ca @ u
    paired, mag = rot[:, :nb], rot[:, nb:]
    idx = [m for m in range(S.shape[0]) if centre_of[m] in set(atoms)]
    if not idx:
        raise ValueError("no basis function sits on the atoms to flip")
    sf = S[:, idx]
    # projector onto the span of the basis functions of `atoms` (S metric)
    proj = sf @ np.linalg.solve(S[np.ix_(idx, idx)], sf.T)
    q = mag.T @ proj @ mag
    w, v = np.linalg.eigh((q + q.T) / 2)        # ascending
    mag = mag @ v
    keep, flipped = mag[:, :n_mag - nflip], mag[:, n_mag - nflip:]
    return (np.hstack([paired, keep]), np.hstack([cb, flipped]),
            [float(x) for x in w[n_mag - nflip:]])


def spin_populations(S, Da, Db, centre_of, natom: int) -> list[float]:
    """Mulliken spin population of each atom: sum over its functions of the
    diagonal of (Da - Db) S."""
    import numpy as np
    ps = (np.asarray(Da, float) - np.asarray(Db, float)) @ np.asarray(S, float)
    out = [0.0] * natom
    for m in range(ps.shape[0]):
        out[centre_of[m]] += float(ps[m, m])
    return out


def check_signs(spins: list[float], symbols: list[str], atoms: list[int]
                ) -> str | None:
    """None if every Fe of `atoms` has negative spin and every other Fe a
    positive one (the BS pattern that was asked for); otherwise, why not."""
    bad = []
    for i, s in enumerate(symbols):
        if s.strip().upper() != "FE":
            continue
        want = -1 if i in atoms else 1
        if spins[i] * want <= 0:
            bad.append(f"Fe atom {i + 1}: spin {spins[i]:+.2f}, expected "
                       f"{'negative' if want < 0 else 'positive'}")
    return "; ".join(bad) or None
