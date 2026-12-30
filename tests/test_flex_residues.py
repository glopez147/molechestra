"""--flex-residues: OPT-IN docking with flexible side chains.

What is pinned down here:
  * the default does NOT move: with no --flex-residues nothing calls meeko and
    the receptor keeps being the obabel one;
  * the specification is validated before preparing anything;
  * the output of Vina is split: ligand on one side, side chains on the other;
  * the side chains of the CHOSEN pose reach the complex, and never half of
    them;
  * what cannot be done aborts with instructions (vina-gpu; a _flex that does
    not carry the residues that were asked for).

meeko and vina are not installed on every machine: everything here runs with
fakes. The real run is on the GPU station (see the session report).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from molechestra import flexres
from molechestra.errors import PreflightError, StageError, ValidationError

# --------------------------------------------------------------------------- #
# A piece of a Vina output with one flexible residue (AutoDock format:
# the flexible residues of each MODEL go between BEGIN_RES and END_RES)
# --------------------------------------------------------------------------- #
FLEX_OUTPUT = """\
MODEL 1
REMARK VINA RESULT:    -8.628      0.000      0.000
ROOT
ATOM      1  C   UNL     1      -4.219   1.004  -1.303  1.00  0.00     0.015 C
ENDROOT
TORSDOF 0
BEGIN_RES TYR A  45
ROOT
ATOM      2  CA  TYR A  45      10.000  10.000  10.000  1.00  0.00     0.180 C
ENDROOT
BRANCH   2   3
ATOM      3  CB  TYR A  45      11.100  10.500  10.200  1.00  0.00     0.040 C
ATOM      4  CG  TYR A  45      12.200  11.000  10.400  1.00  0.00     0.000 A
ENDBRANCH   2   3
END_RES TYR A  45
ENDMDL
MODEL 2
REMARK VINA RESULT:    -7.950      1.200      2.300
ROOT
ATOM      1  C   UNL     1      -3.100   2.000  -1.000  1.00  0.00     0.015 C
ENDROOT
TORSDOF 0
BEGIN_RES TYR A  45
ROOT
ATOM      2  CA  TYR A  45      10.000  10.000  10.000  1.00  0.00     0.180 C
ENDROOT
BRANCH   2   3
ATOM      3  CB  TYR A  45      11.000  11.000   9.000  1.00  0.00     0.040 C
ATOM      4  CG  TYR A  45      12.000  12.000   8.000  1.00  0.00     0.000 A
ENDBRANCH   2   3
END_RES TYR A  45
ENDMDL
"""


#: Output of vina 1.2.7 with a flexible receptor, measured on the GPU station on
#: 2026-11-23 (5G6R_apo, meeko 0.7.1 rigid/flex pair, two LEU 211).
#: CAREFUL with what is and is not verbatim here: the two BEGIN_RES/END_RES
#: blocks are copied CHARACTER BY CHARACTER from that run, because they are
#: what the parser has to read; the LIGAND part was cut down to one ATOM line
#: (the run had 15) and some REMARK lines of the model were dropped, because
#: the parser only has to leave them alone. Nothing was invented.
#: Note the `REMARK INDEX MAP` inside the block and the name in column 13
#: (`CD1` without a leading space).
REAL_VINA_BLOCK = """\
MODEL 1
REMARK VINA RESULT:    -6.106      0.000      0.000
REMARK INTER + INTRA:         -10.425
REMARK SMILES C1=[NH+]CCc2c1[nH]c1ccccc21
ROOT
ATOM      1  C   UNL     1       5.177  13.157 -17.025  1.00  0.00     0.327 C
ENDROOT
TORSDOF 0
BEGIN_RES LEU A 211
REMARK INDEX MAP 3 1 15 2 18 3 20 4 21 5
ROOT
ATOM      1  CA  LEU A 211       6.809  13.247 -20.030  1.00  0.00     0.172 C
ENDROOT
BRANCH   1   2
ATOM      2  CB  LEU A 211       7.090  13.366 -18.540  1.00  0.00     0.038 C
BRANCH   2   3
ATOM      3  CG  LEU A 211       8.476  12.924 -18.046  1.00  0.00    -0.015 C
ATOM      4 CD1  LEU A 211       9.511  12.865 -19.136  1.00  0.00     0.007 C
ATOM      5 CD2  LEU A 211       8.978  13.818 -16.913  1.00  0.00     0.007 C
ENDBRANCH   2   3
ENDBRANCH   1   2
END_RES LEU A 211
BEGIN_RES LEU B 211
REMARK INDEX MAP 3 1 15 2 18 3 20 4 21 5
ROOT
ATOM      6  CA  LEU B 211       3.976   8.772 -12.095  1.00  0.00     0.172 C
ENDROOT
BRANCH   6   7
ATOM      7  CB  LEU B 211       4.508   8.229 -13.396  1.00  0.00     0.038 C
BRANCH   7   8
ATOM      8  CG  LEU B 211       6.001   7.873 -13.456  1.00  0.00    -0.015 C
ATOM      9 CD1  LEU B 211       6.675   7.925 -12.109  1.00  0.00     0.007 C
ATOM     10 CD2  LEU B 211       6.205   6.514 -14.097  1.00  0.00     0.007 C
ENDBRANCH   7   8
ENDBRANCH   6   7
END_RES LEU B 211
ENDMDL
"""


def test_the_parser_reads_what_vina_really_writes():
    lig, poses = flexres.split_poses(REAL_VINA_BLOCK)
    assert "BEGIN_RES" not in lig and "LEU" not in lig
    assert "REMARK SMILES" in lig            # the ligand remarks are kept
    assert "REMARK INDEX MAP" not in lig     # the one of the side chain is not
    assert len(poses) == 1
    res_a, res_b = poses[0]["residues"]
    assert (res_a["chain"], res_a["resseq"], res_a["resname"]) == \
        ("A", 211, "LEU")
    assert (res_b["chain"], res_b["resseq"]) == ("B", 211)
    # the WHOLE side chain comes back, which is what apply_to_atoms demands
    assert [a["name"] for a in res_b["atoms"]] ==         ["CA", "CB", "CG", "CD1", "CD2"]
    # the name in column 13 without a leading space is read whole
    assert [a["name"] for a in res_a["atoms"]] == \
        ["CA", "CB", "CG", "CD1", "CD2"]
    assert res_a["atoms"][-1]["z"] == pytest.approx(-16.913)


class _At:
    """The minimum of pdbio.Atom that flexres.apply_to_atoms touches."""

    def __init__(self, chain, resseq, name, x, y, z):
        self.chain, self.resseq, self.name = chain, resseq, name
        self.x, self.y, self.z = x, y, z


def _protein():
    return [
        _At("A", 45, "N", 9.0, 9.0, 9.5),
        _At("A", 45, "CA", 10.0, 10.0, 10.0),
        # CB is an ANCHOR: the rigid CA-CB bond fixes it, and in the real
        # output of vina it comes back identical (measured on the GPU station)
        _At("A", 45, "CB", 11.1, 10.5, 10.2),
        _At("A", 45, "CG", 9.0, 12.0, 12.0),     # crystal conformation
        _At("A", 46, "CA", 20.0, 20.0, 20.0),
    ]


# --------------------------------------------------------------------------- #
# The specification                                                            #
# --------------------------------------------------------------------------- #
def test_the_spec_is_read_as_meeko_writes_it():
    assert flexres.parse_spec("A:45,B:23") == [("A", 45), ("B", 23)]
    assert flexres.parse_spec(" a:45 , B:23 ") == [("A", 45), ("B", 23)]
    assert flexres.parse_spec(":42") == [("", 42)]
    assert flexres.parse_spec(None) == []
    assert flexres.parse_spec("") == []


@pytest.mark.parametrize("bad", ["45", "A-45", "A:", "A:4x", "A:45:1"])
def test_a_malformed_spec_aborts_before_preparing_anything(bad):
    with pytest.raises(PreflightError) as e:
        flexres.parse_spec(bad)
    assert "<chain>:<number>" in str(e.value)


def test_a_repeated_residue_aborts():
    with pytest.raises(PreflightError):
        flexres.parse_spec("A:45,A:45")


def test_an_empty_list_of_residues_aborts():
    with pytest.raises(PreflightError) as e:
        flexres.parse_spec(" , ")
    assert "completely rigid" in str(e.value)


def test_the_meeko_command_is_the_documented_one():
    argv = flexres.meeko_argv(Path("recN.pdb"), Path("receptor_mk"),
                              [("A", 45), ("B", 23)])
    assert argv[0] == "mk_prepare_receptor.py"
    # --read_pdb and not -i: -i goes through ProDy, which molechestra does not have
    assert "--read_pdb" in argv and "-i" not in argv
    assert argv[argv.index("-f") + 1] == "A:45,B:23"
    assert "-p" in argv                      # it is what writes _rigid/_flex
    assert "--add_templates" not in argv


def test_the_templates_escape_hatch_goes_straight_to_meeko():
    argv = flexres.meeko_argv(Path("recN.pdb"), Path("receptor_mk"),
                              [("A", 45)], templates="NDP:ndp.sdf")
    assert argv[argv.index("--add_templates") + 1] == "NDP:ndp.sdf"


# --------------------------------------------------------------------------- #
# Reading what Vina returns                                                    #
# --------------------------------------------------------------------------- #
def test_the_output_is_split_into_ligand_and_side_chains():
    lig, poses = flexres.split_poses(FLEX_OUTPUT)
    # the ligand file is what placepose/meeko already know how to read: no
    # trace of the flexible residue
    assert "BEGIN_RES" not in lig and "END_RES" not in lig
    assert "TYR" not in lig
    assert lig.count("MODEL") == 2
    assert lig.count("REMARK VINA RESULT") == 2
    # one conformation per pose
    assert [q["pose"] for q in poses] == [1, 2]
    res = poses[0]["residues"][0]
    assert (res["chain"], res["resseq"], res["resname"]) == ("A", 45, "TYR")
    names = [a["name"] for a in res["atoms"]]
    assert names == ["CA", "CB", "CG"]
    assert res["atoms"][1]["x"] == pytest.approx(11.1)
    # and pose 2 is ANOTHER conformation
    assert poses[1]["residues"][0]["atoms"][1]["x"] == pytest.approx(11.0)


def test_a_rigid_output_carries_no_side_chains():
    rigid = "\n".join(l for l in FLEX_OUTPUT.splitlines()
                      if "RES" not in l and "TYR" not in l)
    lig, poses = flexres.split_poses(rigid)
    assert poses == []
    assert "MODEL" in lig


def test_an_unreadable_begin_res_aborts():
    broken = FLEX_OUTPUT.replace("BEGIN_RES TYR A  45", "BEGIN_RES TYR")
    with pytest.raises(StageError) as e:
        flexres.split_poses(broken)
    assert "BEGIN_RES" in str(e.value)


def test_a_flex_receptor_without_the_residues_asked_for_aborts(tmp_path):
    f = tmp_path / "receptor_mk_flex.pdbqt"
    f.write_text("BEGIN_RES TYR A  45\nEND_RES TYR A  45\n", encoding="utf-8")
    flexres.check_flex_residues(f, [("A", 45)])          # this one is fine
    with pytest.raises(StageError) as e:
        flexres.check_flex_residues(f, [("A", 45), ("B", 23)])
    assert "B:23" in str(e.value)
    assert "GLY, ALA, PRO" in str(e.value)


# --------------------------------------------------------------------------- #
# Putting the side chains back into the protein                                #
# --------------------------------------------------------------------------- #
def test_the_chosen_conformation_is_written_into_the_protein():
    atoms = _protein()
    _lig, poses = flexres.split_poses(FLEX_OUTPUT)
    report = flexres.apply_to_atoms(atoms, poses[0]["residues"])
    cg = next(a for a in atoms if a.resseq == 45 and a.name == "CG")
    assert (cg.x, cg.y, cg.z) == pytest.approx((12.2, 11.0, 10.4))
    # an atom of another residue is not touched
    other = next(a for a in atoms if a.resseq == 46)
    assert (other.x, other.y, other.z) == (20.0, 20.0, 20.0)
    # the backbone N of the flexible residue is not in the pose: it stays
    n = next(a for a in atoms if a.name == "N")
    assert (n.x, n.y, n.z) == (9.0, 9.0, 9.5)
    assert report[0]["atoms_moved"] == 3
    assert report[0]["max_displacement"] > 0
    # the anchor did not move, the side chain did
    cb = next(a for a in atoms if a.resseq == 45 and a.name == "CB")
    assert (cb.x, cb.y, cb.z) == pytest.approx((11.1, 10.5, 10.2))


def test_a_side_chain_atom_missing_from_the_protein_aborts():
    """Half a side chain in the docked conformation and half in the crystal
    one is not a conformation of anything."""
    atoms = [a for a in _protein() if not (a.resseq == 45 and a.name == "CG")]
    _lig, poses = flexres.split_poses(FLEX_OUTPUT)
    with pytest.raises(StageError) as e:
        flexres.apply_to_atoms(atoms, poses[0]["residues"])
    assert "CG" in str(e.value)
    assert "half" in str(e.value)


def test_a_pose_that_brings_back_half_the_side_chain_aborts():
    """The check the other way round: the BEGIN_RES block has FEWER atoms than
    the side chain. Moving only those leaves stretched bonds that the 2.5 A
    check of 'validate' does not see."""
    atoms = _protein()
    atoms.append(_At("A", 45, "CD1", 8.0, 13.0, 13.0))   # not in the pose
    _lig, poses = flexres.split_poses(FLEX_OUTPUT)
    with pytest.raises(StageError) as e:
        flexres.apply_to_atoms(atoms, poses[0]["residues"])
    assert "CD1" in str(e.value)
    assert "missing" in str(e.value)


def test_a_backbone_that_moved_aborts_instead_of_deforming_the_protein():
    atoms = _protein()
    for a in atoms:
        if a.name == "CA" and a.resseq == 45:
            a.x += 3.0            # the receptor is not the same structure
    _lig, poses = flexres.split_poses(FLEX_OUTPUT)
    with pytest.raises(StageError) as e:
        flexres.apply_to_atoms(atoms, poses[0]["residues"])
    assert "anchor" in str(e.value)
    assert "CA" in str(e.value)


def test_the_anchor_tolerance_is_tight():
    assert flexres.ANCHOR_TOLERANCE <= 0.2


# --------------------------------------------------------------------------- #
# The stage: the default does not move                                         #
# --------------------------------------------------------------------------- #
def _args(**kw):
    base = {"flex_residues": None, "flex_templates": None}
    base.update(kw)
    return argparse.Namespace(**base)


def test_without_the_flag_nothing_flexible_is_asked_for():
    assert flexres.wanted(_args()) == []
    assert flexres.wanted(_args(flex_residues="A:45")) == [("A", 45)]


def test_the_cli_offers_the_flag_and_it_is_part_of_the_identity():
    from molechestra import cli, state
    parser = cli.build_parser()
    a = parser.parse_args(["dock", "-o", "x", "--flex-residues", "A:45"])
    assert a.flex_residues == "A:45"
    # it changes the receptor -> recprep has to re-run; and it changes the
    # docking -> dock too; and the complex -> assemble too
    for stage in ("recprep", "dock", "assemble"):
        assert "flex_residues" in state.STAGE_ARGS[stage]


def test_with_the_gpu_engine_it_aborts_with_the_alternative(tmp_path):
    """The Vina-GPU binary has no option for flexible residues: that has to
    abort BEFORE preparing anything, not halfway through."""
    from molechestra import s05_dock

    class _Ctx:
        args = _args(flex_residues="A:45")
        paths = None

    with pytest.raises(PreflightError) as e:
        s05_dock._flex_pair(_Ctx(), argparse.Namespace(engine="vina-gpu"))
    assert "vina-cpu" in str(e.value)
    assert "flexible residues" in str(e.value)


def test_dock_without_recprep_having_built_the_pair_says_so(tmp_path):
    from molechestra import paths, s05_dock
    dp = argparse.Namespace(engine="vina-cpu")

    class _Ctx:
        args = _args(flex_residues="A:45")

    ctx = _Ctx()
    ctx.paths = paths.Paths(tmp_path)
    with pytest.raises(PreflightError) as e:
        s05_dock._flex_pair(ctx, dp)
    assert "recprep" in str(e.value)


# --------------------------------------------------------------------------- #
# The record                                                                   #
# --------------------------------------------------------------------------- #
def test_the_sidechains_record_says_what_moved_and_where_it_came_from(tmp_path):
    _lig, poses = flexres.split_poses(FLEX_OUTPUT)
    out = tmp_path / "flex_sidechains.json"
    flexres.write_sidechains(out, poses, residues=[("A", 45)],
                             poses_file="dock_out.pdbqt")
    data = json.loads(out.read_text())
    assert data["flex_residues"] == "A:45"
    assert data["poses_file"] == "dock_out.pdbqt"
    assert len(data["poses"]) == 2
    assert flexres.load_sidechains(out) == data
    assert flexres.load_sidechains(tmp_path / "nope.json") is None


# --------------------------------------------------------------------------- #
# A side chain that tleap bonds to something cannot be flexible                #
# --------------------------------------------------------------------------- #
def _ctx_with_bonds(tmp_path, bonds_data, mcpb=None):
    import json as _json

    from molechestra import paths

    class _Ctx:
        args = _args(flex_residues="A:45")
        paths = None
        work = None

    ctx = _Ctx()
    ctx.work = tmp_path
    ctx.paths = paths.Paths(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    ctx.paths.bonds_json.write_text(_json.dumps(bonds_data), encoding="utf-8")
    ctx.state = type("S", (), {"data": {"meta": {}, "stages": {}}})()
    if mcpb is not None:
        (tmp_path / "mcpb_sites.json").write_text(_json.dumps(mcpb),
                                                  encoding="utf-8")
    return ctx


def test_a_disulfide_cysteine_cannot_be_made_flexible(tmp_path):
    """tleap builds the S-S over whatever coordinates arrive (F56). If Vina
    turned the side chain, the bond comes out stretched in silence."""
    ctx = _ctx_with_bonds(tmp_path, [
        {"tipo": "disulfuro",
         "a": {"chain": "A", "resseq": 45, "icode": "", "resname": "CYX",
               "atom": "SG"},
         "b": {"chain": "A", "resseq": 90, "icode": "", "resname": "CYX",
               "atom": "SG"},
         "dist": 2.03}])
    with pytest.raises(PreflightError) as e:
        flexres.check_not_bonded(ctx, [("A", 45)])
    assert "CYX A:45" in str(e.value)
    assert "F56" in str(e.value)


def test_a_residue_bonded_to_a_metal_cannot_be_made_flexible(tmp_path):
    ctx = _ctx_with_bonds(tmp_path, [
        {"tipo": "metal",
         "a": {"chain": "A", "resseq": 45, "icode": "", "resname": "HIS",
               "atom": "NE2"},
         "b": {"chain": "A", "resseq": 500, "icode": "", "resname": "ZN",
               "atom": "ZN"}}])
    with pytest.raises(PreflightError):
        flexres.check_not_bonded(ctx, [("A", 45)])


def test_a_free_residue_passes(tmp_path):
    ctx = _ctx_with_bonds(tmp_path, [
        {"tipo": "disulfuro",
         "a": {"chain": "A", "resseq": 7, "icode": "", "resname": "CYX",
               "atom": "SG"},
         "b": {"chain": "A", "resseq": 90, "icode": "", "resname": "CYX",
               "atom": "SG"}}])
    flexres.check_not_bonded(ctx, [("A", 45)])     # does not raise


def test_a_residue_of_an_mcpb_site_cannot_be_made_flexible(tmp_path):
    """The MCPB sites leave NO bond in bonds.json at 'recprep' time: it is
    'param', two stages later, that writes them (metalsites.bonds_of skips
    them on purpose). So the guard has to look at metal_sites.json directly,
    or a His that coordinates the metal went through as flexible and MCPB
    derived its QM model on one rotamer while the complex carried another."""
    import json as _json

    ctx = _ctx_with_bonds(tmp_path, [])        # no bonds at all, as in reality
    ctx.paths.metal_sites_json.write_text(_json.dumps([
        {"descripcion": "Zn(His)3", "paquete": "mcpb",
         "residuos": [], "ligandos": [
             {"chain": "A", "resseq": 94, "icode": "", "resname": "HIS",
              "atom": "NE2", "metal_residuo": 0, "metal_atom": "ZN"}]}]),
        encoding="utf-8")
    with pytest.raises(PreflightError) as e:
        flexres.check_not_bonded(ctx, [("A", 94)])
    assert "HIS A:94" in str(e.value)
    assert "MCPB" in str(e.value)
    # another residue of the same protein is still allowed
    flexres.check_not_bonded(ctx, [("A", 45)])


def test_a_side_chain_overlapping_the_protein_aborts():
    """Vina does not see the hydrogens of the receptor and molechestra does not
    re-minimise: a bad rotamer would reach tleap as it is."""
    from molechestra import s08_assemble

    class _At2(_At):
        def __init__(self, chain, resseq, name, x, y, z, resname="TYR"):
            super().__init__(chain, resseq, name, x, y, z)
            self.resname = resname
            self.element = "C"

    atoms = [_At2("A", 45, "CA", 10.0, 10.0, 10.0),
             _At2("A", 45, "CG", 11.0, 10.0, 10.0),
             _At2("A", 60, "CD", 11.5, 10.0, 10.0, "LEU")]   # 0.5 A away
    report = [{"chain": "A", "resseq": 45, "resname": "TYR",
               "atoms_moved": 2, "max_displacement": 2.5}]
    with pytest.raises(ValidationError) as e:
        s08_assemble._report_flex_contacts(atoms, report)
    assert "overlapping" in str(e.value)
    assert "--allow-clashes" in str(e.value)
    # with --allow-clashes it carries on
    s08_assemble._report_flex_contacts(atoms, report, allow=True)
    # and with nothing moved it does not even look
    s08_assemble._report_flex_contacts(atoms, [])
