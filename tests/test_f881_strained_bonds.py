"""F881: `validate` had no LOWER bound for a bond length except the extreme one.

A peptide bond of 1.0225 A (the normal one is 1.335) went through the whole
pipeline without a single warning and reached tleap and the MD:
`_stretched_bonds` only looks at the upper limit (MAX_BOND = 2.5 A),
`_collapsed_bonds` only at bonds under `geometry.OVERLAP_CUTOFF` (0.7 A, the
F270 case of tleap putting an atom on top of its partner) and
`geometry.overlaps` skips the 1-2 pairs. Between 0.7 A and the normal length
there was a blind band.

These tests do NOT need parmed: the checks take the topology through
`_Topology.structure()`, so a duck-typed stub is enough and the band stays
guarded on a runner without the scientific stack (the CI installs
pytest/numpy/rdkit/pyyaml, not parmed).
"""
from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import pytest

from molechestra import geometry

# parm10.dat of AmberTools 26, line 70:
#   C -N   490.0    1.335       JCC,7,(1986),230; AA
# (the file itself cites Weiner et al., J. Comput. Chem. 7, 230 (1986))
K_PEPTIDE, R0_PEPTIDE = 490.0, 1.335
#: the two graft junctions measured in a 5-HT2A model built by grafting; the
#: other 260 peptide bonds of that model are 1.3350 +- 0.0207 A
R_GRAFT_SHORT, R_GRAFT_LONG = 1.0225, 1.423


# --------------------------------------------------------------------------- #
# a stub of what parmed gives: Structure.bonds, each with atom1/atom2,
# .type.k / .type.req and .measure()
# --------------------------------------------------------------------------- #
class _Type:
    def __init__(self, k, req):
        self.k, self.req = k, req


class _Res:
    def __init__(self, name, idx):
        self.name, self.idx = name, idx


class _Atom:
    def __init__(self, name, z, res):
        self.name, self.atomic_number, self.residue = name, z, res


class _Bond:
    def __init__(self, a1, a2, dist, k=None, req=None):
        self.atom1, self.atom2 = a1, a2
        self.type = None if k is None else _Type(k, req)
        self._d = dist

    def measure(self):
        return self._d


class _Structure:
    def __init__(self, bonds):
        self.bonds = bonds


class _Top:
    """Duck type of `s10_validate._Topology` (structure() / no_parmed / error)."""

    def __init__(self, st):
        self._st, self.no_parmed, self.error = st, False, None

    def structure(self):
        return self._st


def _peptide(dist, pro=False, i=5):
    """The C(i)-N(i+1) bond of a chain, at `dist` A."""
    c = _Atom("C", 6, _Res("ALA", i))
    n = _Atom("N", 7, _Res("PRO" if pro else "GLY", i + 1))
    return _Bond(c, n, dist, k=K_PEPTIDE, req=R0_PEPTIDE)


def _scan(bonds, **flags):
    """The minimum a check of CHECKS reads (F407: it only looks at numbers)."""
    return SimpleNamespace(prmtop=None, inpcrd=None, tags={}, report={},
                           top=_Top(_Structure(bonds)),
                           a=SimpleNamespace(**flags))


# --------------------------------------------------------------------------- #
# the convention of the number
# --------------------------------------------------------------------------- #
def test_f881_the_amber_convention_absorbs_the_half_in_k():
    """E = k (r - r0)^2, NOT (k/2)(r - r0)^2: the whole threshold hangs on it.

    Checked against the real C-H stretch: parm10.dat gives CT-HC k = 340 and
    the sp3 C-H stretch is ~2950 cm-1, i.e. a true force constant of
    686 kcal/mol/A2 = 2.02 x 340. With the half NOT absorbed the frequency
    would come out at 2950/sqrt(2) = 2086 cm-1.
    """
    from molechestra.s10_validate import bond_strain

    assert bond_strain(R0_PEPTIDE, R0_PEPTIDE, K_PEPTIDE) == 0.0
    # the real case: 1.0225 A on the peptide bond
    assert bond_strain(R_GRAFT_SHORT, R0_PEPTIDE, K_PEPTIDE) == pytest.approx(
        47.85, abs=0.01)
    # symmetric in the sign of the deviation
    assert bond_strain(R0_PEPTIDE - 0.1, R0_PEPTIDE, K_PEPTIDE) == (
        pytest.approx(bond_strain(R0_PEPTIDE + 0.1, R0_PEPTIDE, K_PEPTIDE)))
    # the independent check, written out
    NA, amu, c = 6.02214076e23, 1.66053906660e-27, 2.99792458e10
    mu = 12.011 * 1.008 / (12.011 + 1.008) * amu
    k_true = mu * (2 * math.pi * c * 2950.0) ** 2 * 1e-20 * NA / 4184.0
    assert k_true / 340.0 == pytest.approx(2.0, abs=0.1)


# --------------------------------------------------------------------------- #
# the blind band
# --------------------------------------------------------------------------- #
def test_f881_the_blind_band_was_real():
    """1.0225 A is seen by NEITHER of the two checks that existed."""
    from molechestra.s10_validate import _collapsed_bonds, _stretched_bonds

    top = _Top(_Structure([_peptide(R_GRAFT_SHORT)]))
    assert R_GRAFT_SHORT > geometry.OVERLAP_CUTOFF
    assert _collapsed_bonds(None, None, {}, top=top) == []
    assert _stretched_bonds(None, None, {}, top=top) == []


def test_f881_a_peptide_bond_of_1_02_a_is_reported():
    from molechestra.s10_validate import MAX_BOND_STRAIN, _strained_bonds

    out = _strained_bonds(None, None, {},
                          top=_Top(_Structure([_peptide(R_GRAFT_SHORT)])))
    assert len(out) == 1
    b = out[0]
    assert b["dist"] == pytest.approx(R_GRAFT_SHORT, abs=0.001)
    assert b["req"] == R0_PEPTIDE and b["k"] == K_PEPTIDE
    assert b["strain"] == pytest.approx(47.85, abs=0.05)
    assert b["strain"] > MAX_BOND_STRAIN
    assert b["h"] is False
    assert "@C" in b["a"] and "@N" in b["b"]


def test_f881_a_peptide_bond_of_1_02_a_aborts():
    from molechestra.s10_validate import _check_strained_bonds

    s = _scan([_peptide(R_GRAFT_SHORT)])
    errors = _check_strained_bonds(s)
    assert len(errors) == 1
    assert "1.02" in errors[0] and "47.9" in errors[0]
    assert "--allow-strained" in errors[0]
    assert s.report["strained_bonds"][0]["strain"] == pytest.approx(47.85,
                                                                    abs=0.05)


def test_f881_the_escape_flag_lets_it_through(caplog):
    from molechestra.s10_validate import _check_strained_bonds

    with caplog.at_level(logging.WARNING, logger="molechestra"):
        assert _check_strained_bonds(
            _scan([_peptide(R_GRAFT_SHORT)], allow_strained=True)) == []
    assert "--allow-strained" in caplog.text


def test_f881_the_260_normal_peptide_bonds_are_not_reported():
    """Signal/noise measured on the real model: 1.3350 +- 0.0207 A, n = 260.

    Even at 3 standard deviations of that distribution the strain is far below
    the threshold; the criterion does not fire on the bonds that are fine.
    """
    from molechestra.s10_validate import _strained_bonds

    bonds = [_peptide(R0_PEPTIDE + n * 0.0207, i=i)
             for i, n in enumerate((-3, -2, -1, 0, 1, 2, 3))]
    assert _strained_bonds(None, None, {}, top=_Top(_Structure(bonds))) == []


# --------------------------------------------------------------------------- #
# what is left out, and why
# --------------------------------------------------------------------------- #
def test_f881_a_declared_bond_between_residues_warns_but_does_not_abort(caplog):
    """Scientific review of F881: aborting on everything that was not a
    hydrogen silently overruled two ranges the pipeline had already accepted.

    `ZN-ZO` of ZAFF (k = 169.29, r0 = 1.860) reaches 10 kcal/mol at 2.103 A,
    and that unit is the hydroxide `--zn-water oh` builds for a carbonic-
    anhydrase-like site: a crystal Zn-O(H) at 2.1-2.2 A is ordinary, and
    MAX_METAL_BOND = 3.0 A is a closed decision (F190). `S -S` of parm10.dat
    (166.0, 2.038) reaches it at 2.283 A, while `s02_protonate` declares a
    disulfide for any SG-SG under SS_CUTOFF = 2.5 A, which `--ss-cutoff` even
    lets the user raise. Both are bonds BETWEEN residues that molechestra was told
    about or detected by distance: their length is an input with a limit of
    its own, so they are reported, not overruled.
    """
    from molechestra.s10_validate import _check_strained_bonds

    zn = _Atom("ZN", 30, _Res("ZN", 50))
    oh = _Atom("O", 8, _Res("OH1", 51))
    #   ZN-ZO  169.29  1.860  (zaff/ZAFF.frcmod)
    zn_oh = _Bond(zn, oh, 2.15, k=169.29, req=1.860)
    sg1 = _Atom("SG", 16, _Res("CYX", 20))
    sg2 = _Atom("SG", 16, _Res("CYX", 80))
    #   S -S   166.0   2.038  (parm10.dat)
    ss = _Bond(sg1, sg2, 2.35, k=166.0, req=2.038)
    s = _scan([zn_oh, ss])
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        assert _check_strained_bonds(s) == []
    assert "without aborting" in caplog.text
    assert all(b["soft"] for b in s.report["strained_bonds"])
    assert len(s.report["strained_bonds"]) == 2


def test_f881_the_peptide_bond_between_residues_still_aborts():
    """The exclusion is for bonds DECLARED between residues, and the backbone
    C-N is not one of them: it is the bond that F881 is about. A chain gap of
    2.4 A, just under the 2.5 of `_stretched_bonds`, is 556 kcal/mol."""
    from molechestra.s10_validate import _check_strained_bonds, _strained_bonds

    gap = _peptide(2.4, i=31)
    out = _strained_bonds(None, None, {}, top=_Top(_Structure([gap])))
    assert len(out) == 1 and out[0]["soft"] is None
    assert out[0]["strain"] == pytest.approx(555.8, abs=0.5)
    assert len(_check_strained_bonds(_scan([gap]))) == 1


def test_f881_a_bond_inside_a_residue_still_aborts():
    """Inside a residue the geometry is what the preparation produced (the
    ligand from its SMILES, the cofactor unit, the amino acid itself), and
    the NADPH of 5G6R says the margin there is 3.4x."""
    from molechestra.s10_validate import _check_strained_bonds

    res = _Res("LIG", 300)
    c = _Atom("C7", 6, res)
    n = _Atom("N7", 7, res)
    bond = _Bond(c, n, 1.10, k=451.6, req=1.3624)
    s = _scan([bond])
    assert s.report == {}
    errors = _check_strained_bonds(s)
    assert len(errors) == 1 and "--allow-strained" in errors[0]
    assert s.report["strained_bonds"][0]["soft"] is None


def test_f881_a_bond_to_hydrogen_warns_but_does_not_abort(caplog):
    """SHAKE (ntc=2, what every dynamics input of molechestra writes) holds the
    bonds to H at their equilibrium length, and the minimisation runs first:
    a strained X-H is reported, not a reason to throw the system away. The
    pathological case (the H on top of its partner, F270) still aborts
    through `_collapsed_bonds`."""
    from molechestra.s10_validate import _check_strained_bonds

    n = _Atom("N", 7, _Res("ALA", 3))
    h = _Atom("H", 1, _Res("ALA", 3))
    # parm10.dat: N -H  434.0  1.010
    bond = _Bond(n, h, 0.75, k=434.0, req=1.010)
    s = _scan([bond])
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        assert _check_strained_bonds(s) == []
    assert "without aborting" in caplog.text
    assert s.report["strained_bonds"][0]["h"] is True
    assert s.report["strained_bonds"][0]["soft"] == "a bond to a hydrogen"


def test_f881_the_extra_point_of_a_four_site_water_is_not_strained():
    """F670: the EPW of OPC/TIP4P-Ew (atomic number 0) sits 0.16 A from its O
    BY DESIGN and pmemd rebuilds it every step."""
    from molechestra.s10_validate import _strained_bonds

    o = _Atom("O", 8, _Res("WAT", 90))
    ep = _Atom("EPW", 0, _Res("WAT", 90))
    bond = _Bond(o, ep, 0.16, k=553.0, req=1.2)
    assert _strained_bonds(None, None, {},
                           top=_Top(_Structure([bond]))) == []


def test_f881_the_two_bands_that_already_have_a_check_are_left_to_it():
    """A bond longer than MAX_BOND is the chain gap of `_stretched_bonds` and
    one shorter than OVERLAP_CUTOFF is the F270 of `_collapsed_bonds`: they
    carry their own message (and their own escape), so they are not reported
    twice. Otherwise --allow-stretched would be undone by this check."""
    from molechestra.s10_validate import _strained_bonds

    gap = _peptide(12.8, i=31)            # the 3ZDN chain gap
    zero = _peptide(0.0, i=40)            # F270
    assert _strained_bonds(None, None, {},
                           top=_Top(_Structure([gap, zero]))) == []


def test_f881_a_bond_without_parameters_is_not_invented():
    from molechestra.s10_validate import _strained_bonds

    c = _Atom("C", 6, _Res("ALA", 5))
    n = _Atom("N", 7, _Res("GLY", 6))
    assert _strained_bonds(None, None, {}, top=_Top(_Structure(
        [_Bond(c, n, R_GRAFT_SHORT)]))) == []          # no bond type
    assert _strained_bonds(None, None, {}, top=_Top(_Structure(
        [_Bond(c, n, R_GRAFT_SHORT, k=0.0, req=1.335)]))) == []   # k = 0


def test_f881_without_a_readable_topology_it_is_not_checked(tmp_path):
    """F104/F354: None ("not checked"), never [] ("there are none")."""
    from molechestra.s10_validate import _check_strained_bonds, _strained_bonds

    assert _strained_bonds(tmp_path / "no.prmtop", tmp_path / "no.rst7") is None
    s = _scan([])
    s.top = _Top(None)
    assert _check_strained_bonds(s) == []
    assert s.report["strained_bonds"] is None


# --------------------------------------------------------------------------- #
# the second scale: the published one (wwPDB |Z| > 5 with the Engh & Huber
# sigmas). It lives in geometry.check_residues, which measures the peptide
# bond on COORDINATES - before tleap, on a modelled loop, and after it, on the
# topology - so the rule has one place and one number.
# --------------------------------------------------------------------------- #
def _chain(*dists, pro=False):
    """A chain of residues whose C-N bonds measure `dists`, for
    `geometry.check_residues`: every C and N on the x axis, the first C at the
    origin and each next C 1.5 A past its own N."""
    import numpy as np

    x = 0.0
    out = [{"etiqueta": "A1", "resname": "ALA", "unido_al_anterior": False,
            "atomos": {"C": np.array([x, 0.0, 0.0])}}]
    for i, d in enumerate(dists, start=2):
        n = x + float(d)
        x = n + 1.5                      # the next C, far enough not to matter
        out.append({"etiqueta": f"X{i}",
                    "resname": "PRO" if pro else "GLY",
                    "unido_al_anterior": True,
                    "atomos": {"N": np.array([n, 0.0, 0.0]),
                               "C": np.array([x, 0.0, 0.0])}})
    return out


def test_f881_the_other_graft_junction_is_only_caught_by_the_sigmas():
    """1.423 A: 3.8 kcal/mol (it passes the energy rule) but +6.7 sigma.

    The two scales do not measure the same thing, which is the reason both
    are there: how much the deviation costs the force field, and how rare
    that length is in a real protein structure.
    """
    from molechestra.geometry import (
        MAX_BOND_STRAIN, bond_strain, check_residues, peptide_bond_quality,
    )

    q = peptide_bond_quality(R_GRAFT_LONG, pro=False)
    assert q["strain"] == pytest.approx(3.8, abs=0.05)
    assert q["strain"] < MAX_BOND_STRAIN
    assert q["sigmas"] == pytest.approx(6.7, abs=0.05)
    assert bond_strain(R_GRAFT_LONG, R0_PEPTIDE, K_PEPTIDE) == pytest.approx(
        3.79, abs=0.01)
    # it IS reported by the check that runs on coordinates
    out = check_residues(_chain(R_GRAFT_LONG))["peptide"]
    assert len(out) == 1 and out[0]["sigmas"] == pytest.approx(6.7, abs=0.05)
    # and the bad junction, by both
    bad = check_residues(_chain(R_GRAFT_SHORT))["peptide"]
    assert bad[0]["sigmas"] == pytest.approx(-21.9, abs=0.05)
    assert bad[0]["strain"] == pytest.approx(47.9, abs=0.05)


def test_f881_the_sigmas_alone_do_not_reject_a_modelled_loop():
    """`loops._is_sound` rejects the model only on the ENERGY tier: the value
    the force field relaxes to, 1.335 A, is itself +0.43 sigma off the Engh &
    Huber mean, so 5 sigma is weaker evidence than a bond the minimisation
    could not close."""
    from molechestra.geometry import check_residues
    from molechestra.loops import _defects, _is_sound, _strained_peptide

    qc = check_residues(_chain(R_GRAFT_LONG))
    qc["choques"] = []
    assert qc["peptide"] and _strained_peptide(qc) == []
    assert _is_sound(qc) is True
    assert "1 peptide bond(s) of an abnormal length, 0 of them" in _defects(qc)

    qc = check_residues(_chain(R_GRAFT_SHORT))
    qc["choques"] = []
    assert len(_strained_peptide(qc)) == 1
    assert _is_sound(qc) is False
    assert "47.9 kcal/mol" in _defects(qc)


def test_f881_the_proline_bond_has_its_own_sigma():
    """Engh & Huber give the X-Pro bond a different mean and sigma
    (1.341 +- 0.016, against 1.329 +- 0.014): 1.423 A is 6.7 sigma on a
    normal residue and 5.1 on a proline."""
    from molechestra.geometry import check_residues, peptide_bond_quality

    assert peptide_bond_quality(R_GRAFT_LONG, pro=True)["sigmas"] == (
        pytest.approx(5.1, abs=0.05))
    # at 1.41 A the proline bond is inside 5 sigma and the other one is not
    assert check_residues(_chain(1.41, pro=True))["peptide"] == []
    assert len(check_residues(_chain(1.41))["peptide"]) == 1


def test_f881_the_sigmas_are_only_for_the_peptide_bond_of_the_polymer():
    """The wwPDB criterion for a LIGAND or a non-standard residue is another
    one (|Z| > 2 against Mogul/CSD), so this check never leaves the polymer."""
    from molechestra.geometry import check_residues

    chain = _chain(R_GRAFT_SHORT)
    chain[1]["resname"] = "LIG"
    assert check_residues(chain)["peptide"] == []
    # and a residue that is not bonded to the previous one has no peptide bond
    chain = _chain(R_GRAFT_SHORT)
    chain[1]["unido_al_anterior"] = False
    assert check_residues(chain)["peptide"] == []


def test_f881_a_normal_chain_has_no_sigma_outliers():
    """The 260 peptide bonds of the real model, 1.3350 +- 0.0207 A: at three
    standard deviations of that distribution the worst is +4.9 sigma of Engh &
    Huber, still below the line. That model is 1.48 times wider than the
    crystallographic distribution, so 1.1e-3 of its bonds fall outside the
    5 sigma band by chance: 0.29 bonds in 260. That is the price of the
    warning, and the reason it is a warning."""
    from molechestra.geometry import check_residues

    assert check_residues(_chain(*[R0_PEPTIDE + n * 0.0207
                                   for n in (-3, -2, -1, 0, 1, 2, 3)]
                                 ))["peptide"] == []


# --------------------------------------------------------------------------- #
# the metal bonds of the bonded model: they must NOT be rejected (F190)
# --------------------------------------------------------------------------- #
def test_f881_a_metal_bond_of_the_library_is_not_rejected():
    """Measured over the whole metal library of the repository
    (`molechestra/cofactors/published/metal/**/*.frcmod`): its metal-ligand bonds
    carry k from 29.2 (ZN-N1 of ZAFF, 0.58 A to reach the threshold) to 169.3
    (its ZN-O2/ZN-ZO, 0.24 A). Transferring published parameters to another
    crystal moves an Fe-S by the 0.032-0.087 A measured in F260 (1A70, 6FDR),
    which no constant of the library turns into 10 kcal/mol; and for the stiff
    ones the abort is off anyway (`_soft_reason`), because it would have
    overruled the 3.0 A of MAX_METAL_BOND.
    """
    from molechestra.s10_validate import _strained_bonds

    fe = _Atom("FE1", 26, _Res("FSO", 200))
    sg = _Atom("SG", 16, _Res("CJ1", 201))
    #   Ja-J1   66.9    2.3552   (fe2s2-ox-mcpb/FSO.frcmod, Seminario)
    ok = [_Bond(fe, sg, 2.3552 + d, k=66.9, req=2.3552)
          for d in (-0.2, -0.1, 0.0, 0.1, 0.2)]
    zn = _Atom("ZN", 30, _Res("ZN", 300))
    ne = _Atom("NE2", 7, _Res("HD1", 301))
    #   ZN-NY   124.58  1.9260   (zaff/ZAFF.frcmod): the stiffest of the 86
    ok += [_Bond(zn, ne, 1.9260 + d, k=124.58, req=1.9260)
           for d in (-0.2, -0.1, 0.0, 0.1, 0.2)]
    assert _strained_bonds(None, None, {}, top=_Top(_Structure(ok))) == []


# --------------------------------------------------------------------------- #
# the false positive that would hurt most: the cofactor comes from the CRYSTAL
# (it is part of the rigid receptor) and its parameters from a published
# package. Measured, not argued.
# --------------------------------------------------------------------------- #
def test_f881_a_real_crystal_cofactor_is_not_rejected():
    """The NADPH of 5G6R, as deposited, against the parameters molechestra would
    give it (`cofactors/published/nadp-gready/nadph.frcmod`, --cofactor
    nadp-gready).

    Both copies of the asymmetric unit, the nine bonds of the dihydro-
    nicotinamide ring, which is the part whose refinement dictionary fits the
    reduced form worst: the strain never passes 3.0 kcal/mol, 3.4 times below
    the threshold. If somebody lowers MAX_BOND_STRAIN to 2.5, this test says
    which real system starts being rejected.
    """
    import math
    from pathlib import Path

    from molechestra.s10_validate import MAX_BOND_STRAIN, bond_strain

    # frcmod of nadp-gready, BOND block, nicotinamide ring; the PDB names of
    # the NDP component of the CCD on the left
    pairs = {("C7N", "O7N"): (593.175, 1.23430),
             ("C7N", "N7N"): (451.647, 1.36240),
             ("N1N", "C2N"): (441.718, 1.36990),
             ("C2N", "C3N"): (565.118, 1.33930),
             ("C3N", "C7N"): (368.784, 1.47200),
             ("C3N", "C4N"): (317.000, 1.51700),
             ("C4N", "C5N"): (317.000, 1.50930),
             ("C5N", "C6N"): (565.094, 1.32450),
             ("N1N", "C6N"): (397.161, 1.40356)}
    cif = Path(__file__).parent / "fixtures" / "5G6R.cif"
    copies: dict[str, dict[str, tuple]] = {}
    for line in cif.read_text().splitlines():
        if not line.startswith("HETATM"):
            continue
        f = line.split()
        if f[5] != "NDP":
            continue
        copies.setdefault(f[6], {})[f[3]] = tuple(map(float, f[10:13]))
    assert len(copies) == 2, "the fixture should carry the two NDP copies"

    worst = 0.0
    for atoms in copies.values():
        for (a, b), (k, r0) in pairs.items():
            e = bond_strain(math.dist(atoms[a], atoms[b]), r0, k)
            worst = max(worst, e)
    assert worst == pytest.approx(2.97, abs=0.05)
    assert worst < MAX_BOND_STRAIN
