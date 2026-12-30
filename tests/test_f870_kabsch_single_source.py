"""F870: one Kabsch for the whole package (`geometry.kabsch`).

The same core (centre -> covariance -> SVD -> determinant correction ->
rebuild R) was written four times, in `crossdock`, `membrane_orient`,
`s07_placepose` and `xtal_waters`; only the argument order and what each
returned differed. These tests pin the two things that matter:

  * the four call sites give EXACTLY the same numbers as the core (this is
    geometry: the result of a superposition cannot change because the code
    was tidied), each with its own historic contract; and
  * the SVD of a Kabsch is written in ONE module, so a fifth copy cannot
    appear quietly.

`broken_symmetry.py` also calls `np.linalg.svd`, on the alpha/beta orbital
overlap (corresponding orbitals), which is not a superposition: it is listed
by name below rather than matched by accident.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

from molechestra import geometry as g

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

#: the only modules of the package allowed to call `np.linalg.svd`
SVD_ALLOWED = {"geometry.py", "broken_symmetry.py"}


def _rot(axis, ang):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]], float)
    return np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * (k @ k)


def _clouds():
    """(name, P, Q): deterministic, and varied enough to catch a change of
    convention (sizes, an exact rigid motion, a mirror image, a nearly flat
    slab, a box far from the origin)."""
    rng = np.random.default_rng(20261222)
    out = []
    for n in (3, 12, 57):
        a = rng.normal(0.0, 8.0, size=(n, 3))
        b = a @ _rot([0.3, -0.7, 0.64], 1.1734).T + np.array([3.1, -12.7, 0.0])
        out.append((f"rigid_noise_n{n}", a, b + rng.normal(0.0, 0.07, (n, 3))))
    a = rng.normal(0.0, 5.0, size=(30, 3))
    out.append(("exact_rigid", a,
                a @ _rot([1.0, 0.0, 0.0], 0.5).T + np.array([1.0, 2.0, 3.0])))
    a = rng.normal(0.0, 5.0, size=(25, 3))
    out.append(("mirrored", a, a * np.array([1.0, 1.0, -1.0])))
    a = rng.normal(0, 20.0, size=(80, 3)) * np.array([1.0, 1.0, 0.02])
    out.append(("planar_slab", a,
                a @ _rot([0.1, 0.9, 0.42], 0.21).T + np.array([0, 0, 14.0])))
    # the `flipped` branch of membrane_orient.compare_with_opm: a slab turned
    # almost upside down, where rot[2, 2] is near -1 and `tilt_deg` is read as
    # 180 - angle (scientific review of F870)
    out.append(("flipped_slab", a, a @ _rot([1.0, 0.03, 0.0], 3.05).T))
    # nearly collinear: H is rank-deficient and the rotation about the axis is
    # undetermined, which is where the determinant correction is most fragile
    t = np.linspace(-10, 10, 20).reshape(-1, 1)
    a = t * np.array([[1.0, 2.0, -0.5]]) + rng.normal(0, 1e-3, size=(20, 3))
    out.append(("collinear", a, a @ _rot([0, 0, 1.0], 0.9).T))
    a = rng.normal(0, 30.0, size=(60, 3)) + np.array([400.0, -250.0, 90.0])
    out.append(("far_from_origin", a,
                a @ _rot([0.5, 0.5, 0.707], 2.9).T + np.array([-900.0, 5, 33])))
    return out


CLOUDS = _clouds()


# --------------------------------------------------------------------------- #
# The core                                                                     #
# --------------------------------------------------------------------------- #
def test_f870_kabsch_recovers_a_known_rigid_motion():
    """(R, cA, cB) put A on B, and the RMSD is the one of that fit."""
    rng = np.random.default_rng(42)
    a = rng.random((8, 3)) * 10.0
    r = _rot([0.0, 0.0, 1.0], np.pi / 2)
    b = a @ r.T + np.array([5.0, -2.0, 1.0])
    rot, ca, cb, rmsd = g.kabsch(a, b)
    assert rmsd < 1e-8
    assert np.allclose((a - ca) @ rot.T + cb, b, atol=1e-6)
    assert np.allclose(rot, r, atol=1e-6)


def test_f870_kabsch_never_returns_a_reflection():
    """The determinant correction: a MIRRORED pair has no rotation that fits
    it, and the answer must still be a rotation (det +1), not a reflection.
    Without the correction the RMSD would come out ~0 and the molecule would
    be turned into its enantiomer."""
    rng = np.random.default_rng(7)
    a = rng.normal(0.0, 5.0, size=(20, 3))
    b = a * np.array([1.0, 1.0, -1.0])
    rot, _ca, _cb, rmsd = g.kabsch(a, b)
    assert np.isclose(float(np.linalg.det(rot)), 1.0, atol=1e-10)
    assert rmsd > 1.0


#: how far `kabsch(A, B)` and `kabsch(B, A)` may differ in the rotation.
#: `collinear` is on purpose the loose one: its covariance has singular values
#: 3.9e3, 1.6e-5 and 1.0e-5 (measured), so the two smallest are within 60 % of
#: each other and the rotation INSIDE that plane is not determined by the data.
#: The two fits then differ by 3e-9, which is the degeneracy and not the code.
ROT_ATOL = {"collinear": 1e-7}


def test_f870_kabsch_is_symmetric_in_its_rmsd():
    """Fitting A on B and B on A is the same fit: the same RMSD and the
    transposed rotation.

    The RMSD is determined even where the rotation is not, so it is compared
    with a tight absolute tolerance on every cloud (several of them fit to
    1e-12 A, where a relative tolerance says nothing)."""
    for name, p, q in CLOUDS:
        r1, _, _, rmsd1 = g.kabsch(p, q)
        r2, _, _, rmsd2 = g.kabsch(q, p)
        assert abs(rmsd1 - rmsd2) < 1e-9, f"{name}: {rmsd1} vs {rmsd2}"
        assert np.allclose(r1.T, r2, atol=ROT_ATOL.get(name, 1e-9)), name


# --------------------------------------------------------------------------- #
# The four call sites: the same numbers, each with its own contract            #
# --------------------------------------------------------------------------- #
def test_f870_crossdock_is_the_core_and_keeps_its_contract():
    """`crossdock.kabsch(P, Q)` -> (R, t) with P ~ Q @ R.T + t, i.e. the core
    with the arguments the other way round."""
    from molechestra.crossdock import kabsch as cd

    for name, p, q in CLOUDS:
        rot, t = cd(p, q)
        core_r, core_ca, core_cb, _ = g.kabsch(q, p)
        assert np.array_equal(rot, core_r), name
        assert np.array_equal(t, core_cb - core_ca @ core_r.T), name
        # the contract `superpose()` relies on
        assert np.allclose(q @ rot.T + t, (q - core_ca) @ core_r.T + core_cb,
                           atol=1e-9), name


def test_f870_membrane_orient_is_the_core_transposed():
    """`membrane_orient._kabsch(source, target)` -> (rot, rmsd) with
    fitted = (source - sc) @ rot + tc: `rot` is the TRANSPOSE of the core's R,
    because that module multiplies row vectors on the right."""
    from molechestra.membrane_orient import _kabsch as mo

    for name, p, q in CLOUDS:
        rot, rmsd = mo(p, q)
        core_r, core_ca, core_cb, core_rmsd = g.kabsch(p, q)
        assert np.array_equal(rot, core_r.T), name
        assert rmsd == core_rmsd, name
        assert np.allclose((p - core_ca) @ rot + core_cb,
                           (p - core_ca) @ core_r.T + core_cb, atol=1e-9), name


def test_f870_membrane_orient_rotation_is_contiguous():
    """A transposed VIEW is the same matrix but not the same arithmetic:
    numpy dispatches `xyz @ rot` differently for one, and every coordinate
    `_apply` writes moves in its last bit. Measured while de-duplicating:
    returning `R.T` raw changed the oriented .pdb of a re-run."""
    from molechestra.membrane_orient import _kabsch as mo

    for name, p, q in CLOUDS:
        rot, _rmsd = mo(p, q)
        assert rot.flags["C_CONTIGUOUS"], name


def test_f870_placepose_is_the_core_itself():
    """`s07_placepose.kabsch` is the core, with the same signature it always
    had: nothing in stage 7 or 8 changes."""
    from molechestra.s07_placepose import kabsch as pp

    for name, p, q in CLOUDS:
        got, want = pp(p, q), g.kabsch(p, q)
        assert np.array_equal(got[0], want[0]), name
        assert np.array_equal(got[1], want[1]), name
        assert np.array_equal(got[2], want[2]), name
        assert got[3] == want[3], name


def test_f870_xtal_waters_is_the_core_plus_the_worst_atom():
    """`xtal_waters._kabsch(P, Q)` -> (R, cP, cQ, rmsd, max deviation): the
    core plus the per-atom worst deviation, which is what its error message
    reports."""
    from molechestra.xtal_waters import _kabsch as xw

    for name, p, q in CLOUDS:
        rot, cp, cq, rmsd, mx = xw(p, q)
        core_r, core_ca, core_cb, _ = g.kabsch(p, q)
        assert np.array_equal(rot, core_r), name
        assert np.array_equal(cp, core_ca), name
        assert np.array_equal(cq, core_cb), name
        dev = np.linalg.norm((rot @ (p - cp).T).T + cq - q, axis=1)
        assert np.isclose(rmsd, float(np.sqrt((dev ** 2).mean())),
                          rtol=1e-12), name
        assert mx == float(dev.max()), name
        assert mx >= rmsd, name


# --------------------------------------------------------------------------- #
# It cannot be written a fifth time without someone noticing                   #
# --------------------------------------------------------------------------- #
def test_f870_the_svd_of_a_kabsch_lives_in_one_module():
    """`rglob` and not `glob`, and the bare token and not `linalg.svd`: a
    Kabsch written in `molechestra/analysis/`, or reached through
    `from numpy.linalg import svd` or `scipy.linalg.svd`, would have slipped
    past the narrow version (scientific review of F870)."""
    token = re.compile(r"(?<![A-Za-z_])svd(?![A-Za-z_])")
    found = sorted(p.name for p in (ROOT / "molechestra").rglob("*.py")
                   if token.search(p.read_text(encoding="utf-8")))
    assert set(found) == SVD_ALLOWED, (
        "a Kabsch (centre -> covariance -> SVD -> determinant correction) is "
        "written in " + ", ".join(found) + ". There is one: "
        "`geometry.kabsch`; the call sites are thin wrappers around it.")


def test_f870_stage_8_does_not_reach_into_stage_7_for_its_algebra():
    """F870 also removed the `s08_assemble -> s07_placepose` edge: a stage
    must not import another stage to borrow a formula."""
    src = (ROOT / "molechestra" / "s08_assemble.py").read_text(encoding="utf-8")
    assert "from .s07_placepose import kabsch" not in src
    assert "s07_placepose" not in src


@pytest.mark.parametrize("module", ["crossdock", "membrane_orient",
                                    "s07_placepose", "xtal_waters"])
def test_f870_every_call_site_delegates(module):
    src = (ROOT / "molechestra" / f"{module}.py").read_text(encoding="utf-8")
    assert "geometry import kabsch" in src or "geometry.kabsch" in src, module
