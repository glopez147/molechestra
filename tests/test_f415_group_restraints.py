"""F415: group (centre-of-mass) restraints, `--restraint ... com(MASK) ...`.

Until F415 a position of a `--restraint` could only be ONE atom: a mask that
selected more than one was refused and PROJECT.md §13.1 listed group /
centre-of-mass restraints as missing. Amber writes them with a NEGATIVE iat(n)
plus `igrn=` (Amber 26 Reference Manual, 31.1 "Distance, angle and torsional
restraints", igr1..igr8, p. 676).

What is protected here:
  * the old grammar does not move: a multi-atom mask WITHOUT com() is still
    refused, with the same message;
  * `com(MASK)` resolves against the real prmtop, iat(n) is written negative
    and the atoms go in igrn=, terminated by an explicit 0;
  * `ir6=0` is written in EVERY &rst that has a group (the manual says the
    default of ir6 is the value of the most recent namelist that set it, so a
    namelist without it would inherit an ir6=1 from a previous one);
  * the comment above each &rst says the position is a centre of mass and how
    many atoms it has;
  * sander's limit of 200 atoms per group aborts with an explanation;
  * the starting value is measured with the MASS-weighted centre (ir6=0 is
    centre-of-mass averaging), not with the plain centroid;
  * groups work for dist (2 positions), angle (3) and torsion (4).

The fixture `restraints_peptide.prmtop` is the same ACE-SER-ALA-GLY-ALA-NME of
tests/test_user_restraints.py (50 atoms; SER 2 = atoms 7-17, ALA 5 CB = 39).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pytest

from molechestra import restraints as R
from molechestra.errors import PreflightError

FIX = Path(__file__).parent / "fixtures" / "restraints_peptide.prmtop"
NUMS = "r1=0 r2=3.0 r3=3.5 r4=8 k=10"
GROUP_DIST = f"dist com(:2) :5@CB {NUMS}"


def _args(tmp_path, **extra):
    base = {"output": str(tmp_path), "prod_ns": 1.0, "replicas": 1,
            "ntpr": None, "ntwr": None, "ntwx": None, "ntwe": None,
            "ntwprt": None, "engine": "sander", "seeds": None,
            "no_clean": False, "dt": None, "thermostat": None,
            "gamma_ln": None, "barostat": None, "temp": None,
            "heat_ps": None, "eq_ps": None, "eq_stages": None,
            "salt_cation": None, "salt_anion": None, "chunk_ns": None,
            "slurm": False, "systems": None, "system_name": None,
            "restraint": None, "restraints_file": None,
            "restraint_stages": None, "gamd": False, "membrane": None,
            "hmr": False}
    base.update(extra)
    return argparse.Namespace(**base)


def _run(tmp_path, **extra):
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.s11_mdinputs import md_inputs
    from molechestra.state import State

    paths = Paths(tmp_path)
    shutil.copy(FIX, paths.prmtop)
    shutil.copy(FIX.with_suffix(".inpcrd"), paths.inpcrd)
    ctx = Ctx(args=_args(tmp_path, **extra), paths=paths,
              state=State(tmp_path), work=tmp_path)
    md_inputs(ctx)
    return ctx


def _fake_prmtop(path: Path, natom: int, per_residue: int,
                 molecules: list[int] | None = None) -> Path:
    """A prmtop with only what Topology reads, to reach the 200-atom limit
    without carrying a big fixture into git."""
    nres = natom // per_residue
    names = "".join(f"{'C':<4}" for _ in range(natom))
    labels = "".join(f"{'BIG':<4}" for _ in range(nres))
    ptr = "".join(f"{1 + i * per_residue:8d}" for i in range(nres))
    mass = "".join(f"{12.01:16.8E}" for _ in range(natom))

    def block(flag, fmt, data, width):
        rows = [data[k:k + width] for k in range(0, len(data), width)]
        return f"%FLAG {flag}\n%FORMAT({fmt})\n" + "\n".join(rows) + "\n"

    text = ("%VERSION  VERSION_STAMP = V0001.000\n"
            + block("POINTERS", "10I8", f"{natom:8d}", 80)
            + block("ATOM_NAME", "20a4", names, 80)
            + block("RESIDUE_LABEL", "20a4", labels, 80)
            + block("RESIDUE_POINTER", "10I8", ptr, 80)
            + block("MASS", "5E16.8", mass, 80))
    if molecules:
        text += block("ATOMS_PER_MOLECULE", "10I8",
                      "".join(f"{m:8d}" for m in molecules), 80)
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# The old grammar does not move                                                #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mask", [":1-3@CA", ":2@C*", ":2"])
def test_f415_a_multi_atom_mask_without_com_is_still_refused(mask):
    """A user who wrote a range by mistake must NOT silently get a group."""
    with pytest.raises(PreflightError) as e:
        R.Topology(FIX).resolve(mask, "t")
    assert "not a one-atom mask" in str(e.value)
    assert "com(" in str(e.value)          # ... and it says how to ask for one


def test_f415_a_single_atom_restraint_is_written_exactly_as_before():
    out = R.resolve([R.parse_spec(f"dist :2@OG :5@CB {NUMS}")], FIX)
    assert out[0]["iat"] == [14, 39]
    text = R.disang_text(out, "sha")
    assert (" &rst iat=14,39, r1=0.0, r2=3.0, r3=3.5, r4=8.0, rk2=10.0, "
            "rk3=10.0, &end") in text
    assert "ir6" not in text and "igr" not in text


# --------------------------------------------------------------------------- #
# com(MASK) -> iat < 0 + igrn=                                                 #
# --------------------------------------------------------------------------- #
def test_f415_com_gives_a_negative_iat_and_the_atoms_in_igr():
    out = R.resolve([R.parse_spec(GROUP_DIST)], FIX)[0]
    assert out["iat"] == [-1, 39]
    assert out["groups"][0] == list(range(7, 18))     # SER 2 = atoms 7..17
    assert out["groups"][1] is None
    assert out["atom_labels"][0] == "centre of mass of 11 atoms (com(:2))"


def test_f415_disang_writes_igr_ir6_and_a_comment_that_says_com():
    text = R.disang_text(R.resolve([R.parse_spec(GROUP_DIST)], FIX), "sha")
    assert "iat=-1,39," in text
    # ir6=0 in EVERY &rst with a group: the manual says ir6 keeps the value of
    # the most recent namelist that set it
    assert "ir6=0" in text
    assert "igr1=7,8,9,10,11,12,13,14,15,16,17,0," in text
    assert "igr2" not in text                         # only the group position
    assert "centre of mass of 11 atoms" in text


def test_f415_several_group_masks_resolve_and_are_numbered():
    spec = ("angle com(:2@CB,CA) com(:3) :5@CB "
            "r1=0 r2=100 r3=110 r4=150 k=20")
    out = R.resolve([R.parse_spec(spec)], FIX)
    text = R.disang_text(out, "sha")
    assert out[0]["iat"][:2] == [-1, -1]
    assert "iat=-1,-1,39," in text
    assert "igr1=9,11,0," in text             # SER 2: CA = 9, CB = 11
    assert "igr2=" in text and "igr3" not in text


@pytest.mark.parametrize("mask, atoms", [
    ("com(:2)", list(range(7, 18))),
    ("com(:SER)", list(range(7, 18))),
    ("com(:2@CA,CB)", None),
    ("com(@7-17)", list(range(7, 18))),
    ("com(:1-2)", list(range(1, 18))),
    ("com(@14)", [14]),
])
def test_f415_group_masks_select_what_they_say(mask, atoms):
    got = [i + 1 for i in R.Topology(FIX).resolve_group(mask, "t")]
    if atoms is not None:
        assert got == atoms
    else:
        assert len(got) == 2


@pytest.mark.parametrize("mask, msg", [
    ("com(:99)", "does not exist"),
    ("com(:2@ZZ)", "no atom named"),
    ("com(:LIG)", "no residue named"),
    ("com(@51-60)", "the prmtop has 50"),
    ("com(:2@C*)", "wildcard"),
    ("com(:2&:3)", "wildcard"),
])
def test_f415_a_group_mask_that_cannot_be_resolved_aborts(mask, msg):
    with pytest.raises(PreflightError) as e:
        R.Topology(FIX).resolve_group(mask, "t")
    assert msg in str(e.value)


def test_f415_com_with_a_space_inside_says_so():
    with pytest.raises(PreflightError, match="without spaces"):
        R.parse_spec(f"dist com(:2, :3) :5@CB {NUMS}")


# --------------------------------------------------------------------------- #
# sander's 200-atom limit                                                      #
# --------------------------------------------------------------------------- #
def test_f415_more_than_200_atoms_in_a_group_aborts(tmp_path):
    big = _fake_prmtop(tmp_path / "big.prmtop", 300, 150)
    top = R.Topology(big)
    assert len(top.resolve_group("com(:1)", "t")) == 150
    with pytest.raises(PreflightError) as e:
        top.resolve_group("com(:1-2)", "t")
    assert "200" in str(e.value) and "sander" in str(e.value)
    assert str(R.MAX_GROUP_ATOMS) == "200"


def test_f415_a_full_group_of_200_writes_200_values_and_no_terminator(
        tmp_path):
    """Review of F415: igrn is dimensioned igrn(i), i=1..200. A group of
    exactly 200 atoms plus the terminating 0 was writing 201 values."""
    top = _fake_prmtop(tmp_path / "t.prmtop", 402, 201)
    full = R.Topology(top).resolve_group("com(@1-200)", "t")
    assert len(full) == R.MAX_GROUP_ATOMS
    with pytest.raises(PreflightError, match="at most 200"):
        R.Topology(top).resolve_group("com(@1-201)", "t")
    line = " ".join(R._igr_lines([[i + 1 for i in full], None]))
    values = [v for v in line.replace("igr1=", " ").replace(",", " ").split()
              if v.isdigit()]
    assert len(values) == R.MAX_GROUP_ATOMS and values[-1] == "200"
    # a group that is NOT full keeps the terminator
    short = " ".join(R._igr_lines([[1, 2, 3], None]))
    assert short.strip() == "igr1=1,2,3,0,"


# --------------------------------------------------------------------------- #
# The starting value is the MASS-weighted centre (ir6=0)                       #
# --------------------------------------------------------------------------- #
def test_f415_centre_of_mass_is_mass_weighted():
    """Two atoms of mass 1 and 3 on the x axis: the COM sits at 3/4 of the
    way, the plain centroid at 1/2."""
    xyz = [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0)]
    assert R.centre_of_mass(xyz, [1, 2], [1.0, 3.0]) == \
        pytest.approx((3.0, 0.0, 0.0))


def test_f415_initial_value_uses_the_centre_of_mass(tmp_path):
    from molechestra import prmtop as P
    ctx = _run(tmp_path, restraint=[GROUP_DIST], restraint_stages="eq")
    got = ctx.state.data["stages"]["md-inputs"]["extra"]["restraints"][0]
    xyz = R._read_inpcrd(ctx.paths.inpcrd, 50)
    mass = P.masses(ctx.paths.prmtop)
    group = list(range(7, 18))
    com = R.centre_of_mass(xyz, group, mass)
    centroid = R.centre_of_mass(xyz, group, [1.0] * 50)
    expected = R.measure("dist", [com, xyz[38]])
    assert got["initial"] == pytest.approx(expected, abs=2e-4)
    # really mass-weighted: the unweighted centroid gives another number
    assert abs(R.measure("dist", [centroid, xyz[38]]) - expected) > 1e-3
    assert got["groups"] == [group, None]
    assert got["iat"] == [-1, 39]


# --------------------------------------------------------------------------- #
# End to end through md-inputs                                                 #
# --------------------------------------------------------------------------- #
def test_f415_md_inputs_writes_the_disang_and_warns_about_the_gpu(tmp_path,
                                                                 caplog):
    ctx = _run(tmp_path, restraint=[GROUP_DIST], restraint_stages="eq")
    disang = (tmp_path / "restraints.disang").read_text(encoding="utf-8")
    assert "igr1=" in disang and "ir6=0" in disang
    assert "DISANG=" in (tmp_path / "eq1.in").read_text(encoding="utf-8")
    assert ctx.state.data["stages"]["md-inputs"]["extra"][
        "restraints"][0]["groups"][0] == list(range(7, 18))
    # the manual does not say igr is supported by pmemd.cuda: it is declared,
    # not assumed
    assert any("pmemd.cuda" in m.getMessage() for m in caplog.records)


def test_f415_methods_says_centre_of_mass(tmp_path):
    from molechestra.methods import _user_restraints_text
    ctx = _run(tmp_path, restraint=[GROUP_DIST], restraint_stages="eq")
    e = ctx.state.data["stages"]["md-inputs"]["extra"]
    en = _user_restraints_text(e["restraints"], e["restraint_stages"], False)
    es = _user_restraints_text(e["restraints"], e["restraint_stages"], True)
    assert "centre of mass of 11 atoms" in en
    assert "centro de masa de 11 atomos" in es


def test_f415_the_same_group_twice_aborts():
    with pytest.raises(PreflightError, match="same atoms"):
        R.resolve([R.parse_spec(f"dist com(:2) com(:SER) {NUMS}")], FIX)


# --------------------------------------------------------------------------- #
# What the scientific review of F415 asked for                                 #
# --------------------------------------------------------------------------- #
def test_f415_an_ambiguous_residue_name_in_a_group_warns(caplog):
    """`:ALA` is an abort for a one-atom mask and legitimate for a group (all
    of them go in), but silence would hide `com(:LIG)` taking TWO copies of
    the ligand."""
    caplog.set_level("WARNING")
    out = R.resolve([R.parse_spec(f"dist com(:ALA) :2@OG {NUMS}")], FIX)
    assert len(out[0]["groups"][0]) == 20          # ALA 3 and ALA 5
    assert any("matches 2 residues" in m.getMessage()
               and "ALL of them" in m.getMessage() for m in caplog.records)


def test_f415_the_log_does_not_read_scattered_residues_as_a_range():
    """'ALA 3 .. ALA 5' hid that residue 4 is NOT in the group."""
    top = R.Topology(FIX)
    assert top.residue_span(top.resolve_group("com(:1-2)", "t")) == \
        "ACE 1 .. SER 2 (2 residues)"
    span = top.residue_span(top.resolve_group("com(:ALA)", "t"))
    assert "NOT contiguous" in span and ".." not in span


def test_f415_a_group_spanning_several_molecules_warns(tmp_path, caplog):
    caplog.set_level("WARNING")
    top = _fake_prmtop(tmp_path / "two.prmtop", 20, 10, molecules=[10, 10])
    assert R.Topology(top).mol_of[:12] == [0] * 10 + [1, 1]
    R.resolve([R.parse_spec(f"dist com(:1-2) @1 {NUMS}")], top)
    assert any("spans 2 MOLECULES" in m.getMessage() for m in caplog.records)


def test_f415_a_group_without_mass_aborts_with_instructions(tmp_path):
    """A group of extra points (EPW, lone pairs) has no centre of mass, for
    molechestra or for Amber: it was coming out as a ValueError traceback."""
    items = R.resolve([R.parse_spec(f"dist com(:2) :5@CB {NUMS}")], FIX)
    with pytest.raises(PreflightError, match="centre of mass"):
        R.initial_values(items, FIX.with_suffix(".inpcrd"), 50, [0.0] * 50)


def test_f415_a_group_wider_than_its_window_warns(tmp_path, caplog):
    """Two centres 3.5 A apart can be two groups whose atoms never meet."""
    caplog.set_level("WARNING")
    _run(tmp_path, restraint=[f"dist com(:1-4) :5@CB {NUMS}"],
         restraint_stages="eq")
    assert any("from its own centre" in m.getMessage()
               for m in caplog.records)


def test_f415_an_angle_with_a_group_declares_pmemd_too(tmp_path, caplog):
    """The manual allows groups in angles/torsions in the same sentence as
    two restraint types marked 'sander only': pmemd is not covered there
    either, and that is declared, not assumed."""
    caplog.set_level("WARNING")
    _run(tmp_path, restraint=["angle com(:2) :3@CA :5@CB "
                              "r1=0 r2=100 r3=110 r4=150 k=20"],
         restraint_stages="eq")
    msgs = " ".join(m.getMessage() for m in caplog.records)
    assert "pmemd.cuda" in msgs and "sander only" in msgs
