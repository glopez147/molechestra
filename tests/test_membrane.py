"""Tests for membrane systems (molechestra/membrane.py).

What is protected here:

  * that the lipid force field and the water model are the PUBLISHED ones and
    not a choice of ours: Lipid21 was parameterised and validated with TIP3P
    (Dickson, Walker & Gould, JCTC 2022, 18, 1726-1736, doi
    10.1021/acs.jctc.1c01217). If someone changes the default water of a
    membrane system, the validated protocol is no longer what runs.

  * that the barostat is SEMI-ISOTROPIC (ntp=3). With ntp=1 the box scales
    equally in x, y, z and the bilayer deforms: it is not a matter of
    efficiency but of the simulated system no longer being the one that was
    meant to be built. This is the most important invariant of the module.

  * that the default barostat of a membrane is Berendsen and NOT the Monte
    Carlo one used by the rest of molechestra: the Lipid21 paper measures that MC
    depresses the area per lipid by 3,78 A^2 on average over the 20 lipids of
    its Table 1, and therefore recommends Berendsen. It is the only part of
    molechestra where the general default is reversed, so it is pinned by a test.

  * that a fully anionic bilayer warns: the same paper shows that with
    Joung-Cheatham parameters (molechestra's) POPS and POPG bilayers condense below
    experiment, and recommends K+ with Aqvist/ff99.

  * that lipid names are validated against the REAL binary and not against a
    hand-copied list, which silently goes stale.

None of them needs packmol-memgen installed: the binary's output is simulated.
"""

from __future__ import annotations

import pytest

from molechestra import membrane
from molechestra.errors import PreflightError

# Verbatim excerpt of `packmol-memgen --available_lipids`, with the ASCII banner
# in front, which is exactly what can break a naive parser.
LIPIDS_OUTPUT = """ _____           _                    _
|  __ \\         | |                  | |
###############################################################
Stephan Schott-Verdugo 2016-11-07        VERSION: 2026.3.25
###############################################################

--verbose for details of the packing process

Lipid    Charge                                      Full-name        Comment
--------------------------------------------------------------------------
CHL1          0                                    cholesterol
DOPC          0        1,2-dioleoyl-sn-glycero-3-phosphocholine
POPC          0  1-palmitoyl-2-oleoyl-sn-glycero-3-phosphocholine
POPE          0  1-palmitoyl-2-oleoyl-sn-glycero-3-phopshoethanolamine
POPG         -1  1-palmitoyl-2-oleoyl-sn-glycero-3-phosphoglycerol
POPS         -1  1-palmitoyl-2-oleoyl-sn-glycero-3-phosphoserine
PSM           0        N-palmitoyl-D-erythro-sphingosylphosphorylcholine ***Only available with Lipid21
"""


@pytest.fixture
def charges():
    return membrane.parse_charges(LIPIDS_OUTPUT)


# --------------------------------------------------------------------------- #
# the lipid list parser                                                        #
# --------------------------------------------------------------------------- #
def test_lipid_list_is_read_from_the_binary_skipping_the_banner(charges):
    assert charges["POPC"] == 0
    assert charges["POPG"] == -1
    assert charges["CHL1"] == 0
    # the banner and the header are not lipids
    assert "Lipid" not in charges
    assert "VERSION" not in charges
    assert len(charges) == 7


def test_a_comment_at_the_end_of_the_line_does_not_break_parsing(charges):
    # PSM comes with '***Only available with Lipid21' stuck to the name
    assert charges["PSM"] == 0


# --------------------------------------------------------------------------- #
# composition                                                                  #
# --------------------------------------------------------------------------- #
def test_single_lipid_without_ratio_defaults_to_one():
    c = membrane.parse_composition("POPC", None)
    assert c.lipids == ("POPC",)
    assert c.ratio == (1,)
    assert c.as_flags() == ("POPC", "1")


def test_mixture_with_ratio():
    c = membrane.parse_composition("POPC:CHL1", "9:1")
    assert c.lipids == ("POPC", "CHL1")
    assert c.ratio == (9, 1)
    assert c.as_flags() == ("POPC:CHL1", "9:1")


def test_lipid_name_is_normalised_to_uppercase():
    assert membrane.parse_composition("popc", None).lipids == ("POPC",)


def test_mixture_without_ratio_aborts_instead_of_inventing_one():
    with pytest.raises(PreflightError, match="--membrane-ratio"):
        membrane.parse_composition("POPC:CHL1", None)


def test_ratio_with_a_different_number_of_terms_aborts():
    with pytest.raises(PreflightError, match="2 lipids.*3"):
        membrane.parse_composition("POPC:CHL1", "9:1:1")


def test_non_numeric_ratio_aborts_naming_the_term():
    with pytest.raises(PreflightError, match="mucho"):
        membrane.parse_composition("POPC:CHL1", "9:mucho")


def test_all_zero_ratio_aborts():
    with pytest.raises(PreflightError, match="adds up to zero"):
        membrane.parse_composition("POPC:CHL1", "0:0")


# --------------------------------------------------------------------------- #
# validation against the binary                                                #
# --------------------------------------------------------------------------- #
def test_lipid_unknown_to_the_binary_aborts_naming_it(charges):
    c = membrane.parse_composition("POPC:INVENTADO", "9:1")
    with pytest.raises(PreflightError, match="INVENTADO"):
        membrane.validate(c, charges)


def test_unknown_lipid_message_says_how_to_see_the_list(charges):
    c = membrane.parse_composition("NOEXISTE", None)
    with pytest.raises(PreflightError, match="--available_lipids"):
        membrane.validate(c, charges)


def test_valid_composition_does_not_abort(charges):
    membrane.validate(membrane.parse_composition("POPC:CHL1", "9:1"), charges)


# --------------------------------------------------------------------------- #
# counterions in anionic bilayers (the paper's measured result)                #
# --------------------------------------------------------------------------- #
def test_popc_bilayer_does_not_trigger_the_counterion_warning(charges):
    c = membrane.parse_composition("POPC", None)
    assert membrane.counterion_warning(c, charges) is None


def test_fully_anionic_bilayer_warns_and_cites_the_source(charges):
    c = membrane.parse_composition("POPS:POPG", "1:1")
    warning = membrane.counterion_warning(c, charges)
    assert warning is not None
    assert "Joung" in warning
    assert "10.1021/acs.jctc.1c01217" in warning


def test_mixture_with_majority_neutral_lipid_does_not_warn(charges):
    # the paper explicitly measures that POPC with 0,15 M NaCl/JC is fine
    c = membrane.parse_composition("POPC:POPG", "4:1")
    assert membrane.counterion_warning(c, charges) is None


def test_warning_looks_at_the_proportion_not_just_the_presence(charges):
    # CHL1 is neutral but it is not a buffering phospholipid: what decides is
    # that ALL the charged lipid is anionic and there is no zwitterionic one
    c = membrane.parse_composition("POPG:CHL1", "9:1")
    assert membrane.counterion_warning(c, charges) is not None


# --------------------------------------------------------------------------- #
# the defaults are the published ones                                          #
# --------------------------------------------------------------------------- #
def test_lipid_force_field_is_lipid21():
    assert membrane.LIPID_FF == "lipid21"


def test_water_validated_with_lipid21_is_tip3p():
    assert membrane.VALIDATED_WATER == "tip3p"


def test_recommended_membrane_barostat_is_berendsen():
    assert membrane.RECOMMENDED_BAROSTAT == "berendsen"


def test_published_protocol_cutoff_is_10_angstrom():
    assert membrane.PUBLISHED_CUT == 10.0


def test_every_module_citation_has_a_doi():
    assert membrane.CITATIONS
    for key, cite in membrane.CITATIONS.items():
        assert cite.get("doi"), f"citation '{key}' has no DOI"
        assert cite.get("texto"), f"citation '{key}' has no text"


# --------------------------------------------------------------------------- #
# the packmol-memgen command line                                              #
# --------------------------------------------------------------------------- #
def test_command_carries_composition_water_and_force_field(tmp_path):
    pdb = tmp_path / "complex.pdb"
    pdb.write_text("ATOM\n")
    cmd = membrane.command(membrane.parse_composition("POPC:CHL1", "9:1"),
                           pdb=pdb, output_pdb=tmp_path / "memb.pdb")
    assert "--lipids" in cmd and "POPC:CHL1" in cmd
    assert "--ratio" in cmd and "9:1" in cmd
    assert cmd[cmd.index("--ffwat") + 1] == "tip3p"
    assert cmd[cmd.index("--fflip") + 1] == "lipid21"


def test_command_does_not_reprotonate_because_mdprep_already_did(tmp_path):
    pdb = tmp_path / "complex.pdb"
    pdb.write_text("ATOM\n")
    cmd = membrane.command(membrane.parse_composition("POPC", None),
                           pdb=pdb, output_pdb=tmp_path / "memb.pdb")
    # protonate (pdb2pqr at pH 7,4) already ran in stage 2: packmol-memgen
    # protonating again would change the states molechestra chose
    assert "--notprotonate" in cmd


def test_command_does_not_parameterise_because_tleap_does_that(tmp_path):
    pdb = tmp_path / "complex.pdb"
    pdb.write_text("ATOM\n")
    cmd = membrane.command(membrane.parse_composition("POPC", None),
                           pdb=pdb, output_pdb=tmp_path / "memb.pdb")
    # packmol-memgen can build the topology, but knows nothing about molechestra's
    # ligand or cofactor (RESP charges, own frcmod): the topology has to be
    # built by the tleap stage with ALL the parameters
    assert "--parametrize" not in cmd


def test_preoriented_protein_is_not_oriented_again(tmp_path):
    pdb = tmp_path / "complex.pdb"
    pdb.write_text("ATOM\n")
    cmd = membrane.command(membrane.parse_composition("POPC", None),
                           pdb=pdb, output_pdb=tmp_path / "memb.pdb",
                           preoriented=True)
    assert "--preoriented" in cmd


def test_by_default_orientation_uses_memembed(tmp_path):
    pdb = tmp_path / "complex.pdb"
    pdb.write_text("ATOM\n")
    cmd = membrane.command(membrane.parse_composition("POPC", None),
                           pdb=pdb, output_pdb=tmp_path / "memb.pdb")
    assert "--preoriented" not in cmd


def test_salt_is_not_left_to_packmol_memgen(tmp_path):
    """F569: packmol-memgen only neutralises; the pairs go in s09_tleap."""
    pdb = tmp_path / "complex.pdb"
    pdb.write_text("ATOM\n")
    cmd = membrane.command(membrane.parse_composition("POPC", None),
                           pdb=pdb, output_pdb=tmp_path / "memb.pdb")
    assert "--salt" not in cmd and "--saltcon" not in cmd


# =========================================================================== #
# The central invariant: a membrane is simulated with a SEMI-ISOTROPIC barostat #
# =========================================================================== #
import argparse  # noqa: E402

from molechestra import s11_mdinputs as mdi  # noqa: E402


def _args_md(**kw):
    base = {"thermostat": None, "barostat": None, "gamma_ln": None,
            "temp": None, "membrane": None}
    base.update(kw)
    return argparse.Namespace(**base)


def test_without_membrane_the_barostat_stays_isotropic():
    assert "ntp=1," in mdi._barostat_block("mc", 1.0)
    assert "ntp=3" not in mdi._barostat_block("mc", 1.0)


def test_with_membrane_the_barostat_is_semi_isotropic():
    # ntp=3 couples x and y and leaves z free. With ntp=1 the bilayer deforms.
    assert "ntp=3," in mdi._barostat_block("berendsen", 1.0, membrane=True)


def test_with_membrane_monte_carlo_is_also_semi_isotropic():
    # if someone asks for --barostat mc it still has to be ntp=3
    assert "ntp=3," in mdi._barostat_block("mc", 1.0, membrane=True)


def test_default_membrane_barostat_is_berendsen():
    _, barostat, _, _ = mdi._ensemble_opts(_args_md(membrane="POPC"))
    assert barostat == "berendsen"


def test_without_membrane_the_default_barostat_stays_mc():
    _, barostat, _, _ = mdi._ensemble_opts(_args_md())
    assert barostat == "mc"


def test_explicit_mc_on_a_membrane_is_honoured_but_warns(caplog):
    import logging
    with caplog.at_level(logging.WARNING):
        _, barostat, _, _ = mdi._ensemble_opts(
            _args_md(membrane="POPC", barostat="mc"))
    assert barostat == "mc"
    # the warning has to carry the measured number, not an opinion
    assert "3.78" in caplog.text or "3,78" in caplog.text


def test_berendsen_on_a_membrane_does_not_trigger_the_old_runs_warning(caplog):
    import logging
    with caplog.at_level(logging.WARNING):
        mdi._ensemble_opts(_args_md(membrane="POPC", barostat="berendsen"))
    assert "old runs" not in caplog.text




# =========================================================================== #
# That what was packed really is a bilayer                                    #
#                                                                             #
# Lipid21 is MODULAR: the PDB returned by packmol-memgen has NO 'POPC'        #
# residues. Verified on a real 1AFO + POPC bilayer built on the GPU station on       #
# 2026-11-20: 238 PC + 238 PA + 238 OL for 238 POPC, 12128 WAT, 31 Cl-,       #
# 27 Na+, and NO CRYST1 line.                                                 #
# =========================================================================== #
def _atom(resname, resseq, *, chain="A", name="C1", elem="C", z=0.0,
           serial=1):
    """An ATOM line with the PDB columns in place."""
    return ("ATOM  "
            + f"{serial:>5}"                 # 6:11  serial
            + " "                            # 11
            + f"{name:<4}"[:4]             # 12:16 atom name
            + " "                            # 16    altLoc
            + f"{resname:<4}"[:4]            # 17:21 resName (AmberTools: 4)
            + chain                          # 21    chainID
            + f"{resseq:>4}"                 # 22:26 resSeq
            + " "                            # 26    iCode
            + "   "
            + f"{0.0:8.3f}{0.0:8.3f}{z:8.3f}"   # 30:54 x y z
            + f"{1.0:6.2f}{0.0:6.2f}"           # 54:66
            + " " * 10
            + f"{elem:>2}")                     # 76:78 element


def _bilayer(tmp_path, lines, name="bilayer.pdb"):
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\nEND\n")
    return p


def _popc(resseq, z_head, *, chain="A", serial=1):
    """A POPC as Lipid21 writes it: PC head (with its P) + PA and OL tails."""
    sign = 1 if z_head > 0 else -1
    return [
        _atom("PC", resseq, chain=chain, name="P31", elem="P",
               z=z_head, serial=serial),
        _atom("PA", resseq + 1, chain=chain, name="C12", elem="C",
               z=z_head - sign * 10.0, serial=serial + 1),
        _atom("OL", resseq + 2, chain=chain, name="C12", elem="C",
               z=z_head - sign * 12.0, serial=serial + 2),
    ]


def _healthy_bilayer(tmp_path, n=6):
    lines = []
    for i in range(n):
        lines += _popc(1 + i * 3, 20.0, chain="A", serial=1 + i * 3)
    for i in range(n):
        lines += _popc(1 + i * 3, -20.0, chain="B", serial=100 + i * 3)
    return _bilayer(tmp_path, lines)


def test_lipid21_residues_are_those_of_the_ambertools_library():
    # a POPC is not written 'POPC': it is PC + PA + OL
    for r in ("PC", "PA", "OL", "CHL", "SPM"):
        assert r in membrane.LIPID21_RESIDUES
    assert "POPC" not in membrane.LIPID21_RESIDUES


def test_residue_list_is_read_from_the_installed_lipid21_lib(tmp_path):
    lib = tmp_path / "lipid21.lib"
    lib.write_text("!entry.XX.unit.atoms table  str name\n"
                   "!entry.ZZZ.unit.atoms table  str name\n")
    assert membrane.lipid_residues(lib) == frozenset({"XX", "ZZZ"})


def test_without_lipid21_lib_the_verified_set_is_used(tmp_path):
    assert (membrane.lipid_residues(tmp_path / "noexiste.lib")
            == membrane.LIPID21_RESIDUES)


def test_residues_are_counted_not_atoms(tmp_path):
    lines = [_atom("PC", 1, name=f"C{i}", serial=i) for i in range(1, 6)]
    assert membrane.count_residues(_bilayer(tmp_path, lines), ["PC"]) == 1


def test_same_number_in_two_chains_is_two_residues(tmp_path):
    # the two leaflets come as different chains
    lines = [_atom("PC", 1, chain="A"), _atom("PC", 1, chain="B")]
    assert membrane.count_residues(_bilayer(tmp_path, lines), ["PC"]) == 2


def test_healthy_bilayer_passes_and_returns_the_modular_count(tmp_path):
    composition = membrane.parse_composition("POPC", None)
    qc = membrane.check_bilayer(_healthy_bilayer(tmp_path), composition)
    assert qc.modular == {"OL": 12, "PA": 12, "PC": 12}
    # F392: the leaflets are measured too and no longer thrown away; the
    # modular residues are NOT the number of lipids (a POPC is PC + PA + OL)
    assert qc.above + qc.below == 12 and qc.separation > 0


def test_pdb_without_any_lipid_aborts_and_explains_modularity(tmp_path):
    composition = membrane.parse_composition("POPC", None)
    water_only = [_atom("WAT", i, name="O", elem="O") for i in range(1, 4)]
    with pytest.raises(PreflightError, match="A SINGLE lipid residue"):
        membrane.check_bilayer(_bilayer(tmp_path, water_only), composition)


def test_empty_bilayer_message_warns_not_to_look_for_popc(tmp_path):
    composition = membrane.parse_composition("POPC", None)
    water_only = [_atom("WAT", 1, name="O", elem="O")]
    with pytest.raises(PreflightError, match=r"PC \+ PA \+ OL"):
        membrane.check_bilayer(_bilayer(tmp_path, water_only), composition)


def test_missing_pdb_aborts(tmp_path):
    composition = membrane.parse_composition("POPC", None)
    with pytest.raises(PreflightError, match="did not leave the packed PDB"):
        membrane.check_bilayer(tmp_path / "noexiste.pdb", composition)


# ---- the two leaflets ---- #
def test_phosphorus_atoms_of_each_leaflet_are_counted(tmp_path):
    upper, lower, sep = membrane.count_leaflets(_healthy_bilayer(tmp_path, n=5))
    assert (upper, lower) == (5, 5)
    # the heads are at z = +20 and z = -20
    assert sep == pytest.approx(40.0)


def test_single_leaflet_is_not_a_bilayer(tmp_path):
    # all the heads in an 8 A band: splitting at the mean would give 4 and 4
    # and it would look like a bilayer. What gives it away is the SEPARATION.
    lines = []
    for i in range(8):
        lines += _popc(1 + i * 3, 20.0 + i, chain="A", serial=1 + i * 3)
    composition = membrane.parse_composition("POPC", None)
    with pytest.raises(PreflightError, match="A SINGLE band"):
        membrane.check_bilayer(_bilayer(tmp_path, lines), composition)


def test_two_very_uneven_leaflets_abort(tmp_path):
    lines = []
    for i in range(10):
        lines += _popc(1 + i * 3, 20.0, chain="A", serial=1 + i * 3)
    for i in range(2):
        lines += _popc(1 + i * 3, -20.0, chain="B", serial=200 + i * 3)
    composition = membrane.parse_composition("POPC", None)
    with pytest.raises(PreflightError, match="very uneven"):
        membrane.check_bilayer(_bilayer(tmp_path, lines), composition)


def test_protein_phosphorus_does_not_count_as_a_leaflet(tmp_path):
    # a phosphorylated Ser is not a lipid head
    lines = list(_healthy_bilayer(tmp_path).read_text().splitlines())[:-1]
    lines.append(_atom("SEP", 999, chain="P", name="P", elem="P", z=90.0,
                         serial=900))
    assert membrane.count_leaflets(_bilayer(tmp_path, lines))[:2] == (6, 6)


def test_composition_without_phosphorus_warns_but_does_not_abort(tmp_path, caplog):
    import logging
    lines = [_atom("CHL", i, name="C1", elem="C", z=10.0 * (-1) ** i,
                     serial=i) for i in range(1, 5)]
    composition = membrane.parse_composition("CHL1", None)
    with caplog.at_level(logging.WARNING):
        qc = membrane.check_bilayer(_bilayer(tmp_path, lines), composition)
    assert qc.modular == {"CHL": 4}
    assert (qc.above, qc.below, qc.separation) == (0, 0, 0.0)
    assert "could not be checked" in caplog.text


# =========================================================================== #
# Options that cannot be combined with --membrane                             #
# =========================================================================== #
def _args_tleap(**kw):
    base = {"membrane": "POPC", "membrane_ratio": None, "water": None,
            "box_shape": None, "buffer": None}
    base.update(kw)
    return argparse.Namespace(**base)


def test_without_membrane_nothing_is_checked():
    membrane.check_options(_args_tleap(membrane=None, water="opc"))


def test_default_membrane_water_is_tip3p_and_accepted():
    membrane.check_options(_args_tleap(water=None))
    membrane.check_options(_args_tleap(water="tip3p"))
    membrane.check_options(_args_tleap(water="TIP3P"))


def test_other_water_with_membrane_aborts_instead_of_silently_overriding():
    # Lipid21 was validated with TIP3P: changing it runs something nobody
    # measured. And overriding the option without warning would be worse than
    # aborting.
    with pytest.raises(PreflightError, match="opc"):
        membrane.check_options(_args_tleap(water="opc"))


def test_wrong_water_message_cites_the_source():
    with pytest.raises(PreflightError, match="10.1021/acs.jctc.1c01217"):
        membrane.check_options(_args_tleap(water="tip4pew"))


def test_water_box_shape_does_not_apply_to_a_membrane():
    # a bilayer goes in a rectangular box: a truncated octahedron would cut it
    with pytest.raises(PreflightError, match="--box-shape"):
        membrane.check_options(_args_tleap(box_shape="oct"))


def test_box_shape_box_with_membrane_is_accepted():
    membrane.check_options(_args_tleap(box_shape="box"))


def test_solvation_buffer_does_not_apply_to_a_membrane():
    # the box size is set by packmol-memgen with --membrane-dist
    with pytest.raises(PreflightError, match="--membrane-dist"):
        membrane.check_options(_args_tleap(buffer=12.0))


# =========================================================================== #
# The solute has to stay first and in the same order after packing            #
# (otherwise the 'bond mol.N' lines from bonds.py point to another residue)   #
# =========================================================================== #
def _complex_pdb(tmp_path, resnames, name="complex.pdb"):
    lines = []
    for i, rn in enumerate(resnames, start=1):
        lines.append(_atom(rn, i, chain="A", serial=i))
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\nEND\n")
    return p


def test_intact_solute_first_passes(tmp_path):
    cx = _complex_pdb(tmp_path, ["VAL", "GLN", "LIG"])
    packed = _complex_pdb(tmp_path, ["VAL", "GLN", "LIG", "PC", "WAT"],
                    name="bilayer.pdb")
    assert membrane.check_solute_order(cx, packed) == 3


def test_reordered_solute_stops_saying_where(tmp_path):
    cx = _complex_pdb(tmp_path, ["VAL", "GLN", "LIG"])
    # the ligand moved to the end, behind the lipids
    packed = _complex_pdb(tmp_path, ["VAL", "GLN", "PC", "WAT", "LIG"],
                    name="bilayer.pdb")
    with pytest.raises(PreflightError, match="residue 3"):
        membrane.check_solute_order(cx, packed)


def test_lost_solute_residue_stops(tmp_path):
    # --keepligs set wrong: the cofactor did not survive MEMEMBED
    cx = _complex_pdb(tmp_path, ["VAL", "GLN", "NDP"])
    packed = _complex_pdb(tmp_path, ["VAL", "GLN"], name="bilayer.pdb")
    with pytest.raises(PreflightError, match="ran out"):
        membrane.check_solute_order(cx, packed)


def test_something_inserted_before_the_solute_stops(tmp_path):
    cx = _complex_pdb(tmp_path, ["VAL", "GLN"])
    packed = _complex_pdb(tmp_path, ["PC", "VAL", "GLN"], name="bilayer.pdb")
    with pytest.raises(PreflightError, match="residue 1"):
        membrane.check_solute_order(cx, packed)


def test_sequence_counts_residues_not_atoms(tmp_path):
    lines = [_atom("VAL", 1, name=f"C{i}", serial=i) for i in range(1, 5)]
    lines += [_atom("GLN", 2, name="N", serial=9)]
    p = _bilayer(tmp_path, lines)
    assert membrane.residue_sequence(p) == ["VAL", "GLN"]


# =========================================================================== #
# The periodic box: the packed PDB has NO CRYST1 (verified on a real          #
# bilayer), so it comes from packmol.inp                                      #
# =========================================================================== #
#: verbatim excerpt of the packmol.inp packmol-memgen generated for 1AFO + POPC
PACKMOL_INP = """tolerance 2.0
filetype pdb
output bilayer_1afo.pdb

structure PROT0.pdb
  number 1
  fixed 0. 0. 0 0. 0. 0.
  radius 1.5
end structure

structure POPC.pdb
  number 128
  inside box -46.8 -46.8 -23.0 46.8 46.8 0.0
  atoms 47 66
    below plane 0. 0. 1. -18.0
  end atoms
end structure

structure POPC.pdb
  number 127
  inside box -46.8 -46.8 0.0 46.8 46.8 23.0
end structure

structure WAT.pdb
  number 5114
  inside box -46.80 -46.80 -40.50 46.80 46.80 -23.0
end structure

structure WAT.pdb
  number 5114
  inside box -46.80 -46.80 23.0 46.80 46.80 40.50
end structure
"""


def test_box_is_the_union_of_all_packmol_regions(tmp_path):
    inp = tmp_path / "packmol.inp"
    inp.write_text(PACKMOL_INP)
    # x,y from -46.8 to 46.8 = 93.6 ; z from -40.5 to 40.5 = 81.0
    assert membrane.packmol_box(inp) == (93.6, 93.6, 81.0)


def test_box_is_not_derived_from_the_lipid_region_alone(tmp_path):
    # if only the first region were taken, z would be 23 instead of 81 and the
    # system would be compressed when the MD starts
    inp = tmp_path / "packmol.inp"
    inp.write_text(PACKMOL_INP)
    assert membrane.packmol_box(inp)[2] == 81.0


def test_plane_lines_are_not_mistaken_for_a_box(tmp_path):
    # 'below plane 0. 0. 1. -18.0' has numbers but is not a region
    inp = tmp_path / "packmol.inp"
    inp.write_text(PACKMOL_INP)
    assert membrane.packmol_box(inp) == (93.6, 93.6, 81.0)


def test_without_packmol_inp_stops_explaining_there_is_no_cryst1(tmp_path):
    with pytest.raises(PreflightError, match="CRYST1"):
        membrane.packmol_box(tmp_path / "noexiste.inp")


def test_packmol_inp_without_regions_stops(tmp_path):
    inp = tmp_path / "packmol.inp"
    inp.write_text("tolerance 2.0\nfiletype pdb\n")
    with pytest.raises(PreflightError, match="inside box"):
        membrane.packmol_box(inp)


# =========================================================================== #
# The prmtop box against the PACKMOL region                                   #
#                                                                             #
# The box is set by 'setBox vdw', which is what packmol-memgen itself writes  #
# in its leap.in (verified with --onlyleapin on 2026-11-20):                  #
#     source leaprc.lipid21 / protein.ff14SB / water.tip3p                    #
#     SYS = loadpdb bilayer_1afo.pdb                                          #
#     setBox SYS vdw                                                          #
#     addionsrand SYS Na+ 0 ...                                               #
# molechestra does NOT use that addionsrand: it is not reproducible with a fixed   #
# seed.                                                                       #
# =========================================================================== #
def _prmtop_with_box(tmp_path, beta=90.0, x=93.0, y=93.0, z=80.0):
    p = tmp_path / "sys.prmtop"
    p.write_text(
        "%VERSION  VERSION_STAMP = V0001.000\n"
        "%FLAG TITLE\n%FORMAT(20a4)\nsys\n"
        "%FLAG BOX_DIMENSIONS\n%FORMAT(5E16.8)\n"
        f"  {beta:.8E}  {x:.8E}  {y:.8E}  {z:.8E}\n"
        "%FLAG RADIUS_SET\n%FORMAT(1a80)\nmbondi2\n")
    return p


def _prmtop_without_box(tmp_path):
    p = tmp_path / "sys.prmtop"
    p.write_text("%VERSION  VERSION_STAMP = V0001.000\n"
                 "%FLAG TITLE\n%FORMAT(20a4)\nsys\n"
                 "%FLAG RADIUS_SET\n%FORMAT(1a80)\nmbondi2\n")
    return p


def test_prmtop_box_is_read_skipping_beta(tmp_path):
    assert membrane.prmtop_box(
        _prmtop_with_box(tmp_path, x=93.6, y=93.6, z=81.0)) == (93.6, 93.6, 81.0)


def test_prmtop_without_box_returns_none(tmp_path):
    assert membrane.prmtop_box(_prmtop_without_box(tmp_path)) is None


def test_prmtop_without_box_warns_that_md_will_not_start(tmp_path):
    warning = membrane.compare_box(_prmtop_without_box(tmp_path), (93.6, 93.6, 81.0))
    assert warning is not None and "WITHOUT a periodic box" in warning


def test_box_similar_to_the_packed_one_does_not_warn(tmp_path):
    # setBox vdw gives a similar box but not the same one: that is normal
    p = _prmtop_with_box(tmp_path, x=92.0, y=92.5, z=79.0)
    assert membrane.compare_box(p, (93.6, 93.6, 81.0)) is None


def test_very_different_box_warns_and_names_the_axis(tmp_path):
    p = _prmtop_with_box(tmp_path, x=93.0, y=93.0, z=30.0)
    warning = membrane.compare_box(p, (93.6, 93.6, 81.0))
    assert warning is not None
    assert "z:" in warning
    assert "x:" not in warning


# =========================================================================== #
# F234: PACKMOL can finish WITHOUT packing properly and still write the PDB   #
#                                                                             #
# Found on 2026-11-20 in the first end-to-end run of --membrane (1AFO + POPC  #
# on the GPU station): the system got as far as 'validate' and aborted there with 39 #
# pairs of overlapping atoms, 26 of them HEAVY-HEAVY                          #
# (PC642@O21 - PC768@O11 at 0,61 A; OL130@C18 - OL232@C115 at 0,93 A). The    #
# cause was in packmol.log: "ENDED WITHOUT PERFECT PACKING". PACKMOL did not  #
# reach the 2 A tolerance, wrote "the best solution found" anyway and molechestra  #
# accepted it.                                                                #
# =========================================================================== #
PACKMOL_LOG_BAD = """  Looking for the best solution...

  The solution with the best function value was
  written to the output file: /home/x/sys/bilayer.pdb
  Forcing the solution to fit the constraints...
  The forced point was writen to the
  output file: /home/x/sys/bilayer.pdb_FORCED

  If you want that the packing procedure continues
  for a longer time, add the following keyword
  to the input file:

  nloop [integer]      (ex: nloop 200)

################################################################################
  ENDED WITHOUT PERFECT PACKING:
  The output file:

    /home/x/sys/bilayer.pdb

  contains the best solution found.
################################################################################
   Running time:    853.178833      seconds.
"""

PACKMOL_LOG_GOOD = """  Looking for the best solution...

  Objective function at initial point:    45678.123
  Packing all molecules together
  Function value from last GENCAN loop: f = .12345E-03
  All-type function value:    .12345E-03

################################################################################

                                 Success!
              Final objective function value: .12345E-03
                  Maximum violation of target distance:    0.000000
             Maximum violation of the constraints: .98765E-04

################################################################################
   Running time:    853.178833      seconds.
"""


from molechestra import s10_validate  # noqa: E402


def test_without_lipid_overlaps_the_hint_stays_the_loop_one():
    hint = s10_validate._overlap_hint(0, 5)
    assert "--on-gaps" in hint
    assert "--membrane-lip-offset" not in hint


def test_if_all_overlaps_are_lipids_the_hint_is_packing():
    hint = s10_validate._overlap_hint(39, 39)
    assert "--membrane-lip-offset" in hint
    assert "--on-gaps" not in hint


def test_lipid_hint_says_it_is_not_the_protein():
    hint = s10_validate._overlap_hint(39, 39)
    assert "lipids" in hint.lower()


def test_mixed_overlaps_give_both_hints():
    hint = s10_validate._overlap_hint(20, 39)
    assert "--membrane-lip-offset" in hint
    assert "--on-gaps" in hint


def test_lipid_hint_says_how_many():
    assert "26 out of 39" in s10_validate._overlap_hint(26, 39)


# =========================================================================== #
# The publishable deposit has to record how the bilayer was packed            #
#                                                                             #
# bilayer.pdb is already picked up by the "*.pdb" pattern, but packmol.inp    #
# (which defines the box and the composition) and packmol.log (the            #
# convergence verdict, which since F234 decides whether the system is valid)  #
# matched no pattern. Without them, the deposit cannot redo or verify the     #
# packing.                                                                    #
# =========================================================================== #
def test_bundle_carries_the_packmol_input_and_log(tmp_path):
    from test_assembly import _ctx, _sistema

    from molechestra.bundle import bundle_cmd

    _sistema(tmp_path)
    (tmp_path / "bilayer.pdb").write_text("ATOM\nEND\n")
    (tmp_path / "packmol.inp").write_text(PACKMOL_INP)
    (tmp_path / "packmol.log").write_text(PACKMOL_LOG_GOOD)
    bundle_cmd(_ctx(tmp_path, system_name="X"))

    root = tmp_path / "bundle_X"
    kept = {f.name for f in root.rglob("*") if f.is_file()}
    assert "bilayer.pdb" in kept
    assert "packmol.inp" in kept, "without the .inp the packing box is unknown"
    assert "packmol.log" in kept, "without the .log convergence is unknown (F234)"


# =========================================================================== #
# F234 fixed: PACKMOL's verdict is TOO COARSE                                 #
#                                                                             #
# Measured on 2026-11-20 on 1AFO + POPC, measuring the worst INTERmolecular   #
# contact between heavy atoms of the packed PDB:                              #
#                                                                             #
#   defaults            worst 0,607 A  26 pairs < 1,5 A   -> unusable         #
#   --lip_offset 1.2    worst 1,997 A   0 pairs < 1,5 A   -> good             #
#                                                                             #
# BOTH runs print "ENDED WITHOUT PERFECT PACKING", so aborting on that text   #
# would reject the second one, which is perfect. And the "Maximum violation"  #
# PACKMOL reports (3,91 against 0,082) does not match the worst contact in    #
# the file, so it is no use as a criterion either.                            #
#                                                                             #
# What DOES work is measuring the coordinates, with the same cutoff           #
# 'validate' already uses for heavy atoms (geometry.OVERLAP_CUTOFF_HEAVY):    #
# that way the stage stops 14 minutes earlier for the same reason validate    #
# would reject it later.                                                      #
#                                                                             #
# BEWARE of the grouping: in the packed PDB a POPC is THREE residues          #
# (PA, PC, OL) sharing chain and number. If they are taken as three           #
# molecules, the internal ester bonds (~1,3-1,4 A) are counted as clashes.    #
# =========================================================================== #
def _lipid(resseq, z, *, chain="A", serial=1, sep=0.0):
    """A POPC as PACKMOL writes it: PA, PC and OL with the SAME number."""
    return [
        _atom("PA", resseq, chain=chain, name="C12", elem="C",
               z=z, serial=serial),
        # 1,4 A from the previous one: it is the INTERNAL ester bond, not a clash
        _atom("PC", resseq, chain=chain, name="P31", elem="P",
               z=z + 1.4, serial=serial + 1),
        _atom("OL", resseq, chain=chain, name="C12", elem="C",
               z=z + 2.8 + sep, serial=serial + 2),
    ]


def test_internal_lipid_bonds_are_not_clashes(tmp_path):
    # PA, PC and OL with the SAME number are one POPC: their bonds do not count
    lines = _lipid(1, 0.0) + _lipid(2, 40.0, serial=10)
    worst, n15, _ = membrane.worst_contact(_bilayer(tmp_path, lines))
    assert n15 == 0
    assert worst is None or worst >= 2.0


def test_two_distinct_overlapping_lipids_are_a_clash(tmp_path):
    lines = _lipid(1, 0.0) + _lipid(2, 0.6, serial=10)
    worst, n15, _ = membrane.worst_contact(_bilayer(tmp_path, lines))
    assert worst == pytest.approx(0.6, abs=0.01)
    assert n15 >= 1


def test_whole_protein_counts_as_a_single_molecule(tmp_path):
    # two consecutive protein residues are joined by a peptide bond (1,33 A):
    # taking them as different molecules would report a clash
    lines = [_atom("VAL", 1, chain="A", name="C", elem="C", z=0.0),
              _atom("GLN", 2, chain="A", name="N", elem="N", z=1.33,
                     serial=2)]
    _, n15, _ = membrane.worst_contact(_bilayer(tmp_path, lines))
    assert n15 == 0


def test_hydrogens_do_not_count(tmp_path):
    # PACKMOL packs the atoms that are there; the H that tleap adds later are
    # another matter (and minimisation settles them)
    lines = [_atom("WAT", 1, chain="W", name="O", elem="O", z=0.0),
              _atom("WAT", 2, chain="W", name="H1", elem="H", z=0.5,
                     serial=2)]
    _, n15, _ = membrane.worst_contact(_bilayer(tmp_path, lines))
    assert n15 == 0


def test_good_packing_passes_even_if_packmol_says_it_is_not_perfect(tmp_path):
    # the --lip_offset 1.2 case: worst contact 1,997 A, 0 pairs < 1,5 A, and
    # PACKMOL still prints ENDED WITHOUT PERFECT PACKING
    log = tmp_path / "packmol.log"
    log.write_text(PACKMOL_LOG_BAD)
    lines = _lipid(1, 0.0) + _lipid(2, 40.0, serial=10)
    membrane.check_packing(_bilayer(tmp_path, lines), log)


def test_packing_with_overlapping_atoms_aborts(tmp_path):
    log = tmp_path / "packmol.log"
    log.write_text(PACKMOL_LOG_BAD)
    lines = _lipid(1, 0.0) + _lipid(2, 0.6, serial=10)
    with pytest.raises(PreflightError, match="0.6"):
        membrane.check_packing(_bilayer(tmp_path, lines), log)


def test_message_names_the_levers_and_says_lip_offset_dilutes(tmp_path):
    # F510/F512: nloop and --pbc first (they do not dilute); lip_offset is
    # quoted with its measurement and with the dilution it causes
    log = tmp_path / "packmol.log"
    log.write_text(PACKMOL_LOG_BAD)
    lines = _lipid(1, 0.0) + _lipid(2, 0.6, serial=10)
    with pytest.raises(PreflightError) as e:
        membrane.check_packing(_bilayer(tmp_path, lines), log)
    msg = str(e.value)
    assert "--membrane-nloop" in msg and "--membrane-pbc" in msg
    assert "DILUTES" in msg


def test_cutoff_is_the_same_validate_uses():
    from molechestra import geometry
    assert membrane.PACKING_CUTOFF == geometry.OVERLAP_CUTOFF_HEAVY


@pytest.mark.parametrize("barostat", ["berendsen", "mc"])
def test_f483_ntp3_lleva_tension_superficial_constante(barostat):
    """F483: pmemd rejects ntp=3 without csurften>0. Measured with pmemd.cuda
    26 on the GPU station: 'ERROR: ntp=3 may only be used with csurften>0!' (rc=1).
    Amber 26 manual, sec. 23.6.8 (pp. 441-442): ntp=3 'is only available with
    constant surface tension (csurften > 0)'; csurften=3 = interfaces in the
    xy plane; gamma_ten default 0.0 dyne/cm; ninterface=2 for a bilayer."""
    block = mdi._barostat_block(barostat, 1.0, membrane=True)
    assert "csurften=3," in block
    assert "gamma_ten=0.0," in block
    assert "ninterface=2," in block


def test_f483_sin_membrana_no_hay_tension_superficial():
    for b in ("berendsen", "mc"):
        assert "csurften" not in mdi._barostat_block(b, 1.0)
