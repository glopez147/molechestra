"""F114 (citation) + F189: per-metal first-shell cutoff of the generic site.

Source: Harding MM (2006), "Small revisions to predicted distances around metal
sites in proteins", Acta Cryst. D62, 678-682 (doi 10.1107/S0907444906014594),
Table 3 (p. 681) for the M-O cutoff and Table 4 (p. 682) for the target
distances that bound the N and S ones.
"""
from __future__ import annotations

import pytest

from molechestra import metalsites as ms
from molechestra import pdbio
from molechestra.errors import StageError


def _at(record, name, resname, chain, resseq, x, y, z, el=None):
    return pdbio.Atom(record, 0, name, resname, chain, resseq, x, y, z,
                      el or name[:1])


# --------------------------------------------------------------------------- #
# The table and its source                                                     #
# --------------------------------------------------------------------------- #
def test_per_metal_o_cutoff_is_the_one_in_harding_table_3():
    """Row "Maximum M-O distance accepted (A)" of Table 3 (p. 681).

    F190 added other metals from another source (`CUTOFF_O_MESPEUS`); these
    nine still come from Harding and did not change."""
    assert ms.CUTOFF_O_HARDING == {"CA": 2.8, "MG": 2.5, "MN": 2.5, "FE": 2.5,
                                   "CO": 2.5, "CU": 2.5, "ZN": 2.5, "NA": 2.8,
                                   "K": 3.2}
    for el, v in ms.CUTOFF_O_HARDING.items():
        assert ms.CUTOFF_O_GENERIC[el] == v
    assert ms.generic_cutoff("ca") == {"N": 2.5, "O": 2.8, "S": 2.8}
    assert ms.generic_cutoff("K")["O"] == 3.2
    # the transition metals do not change: 2.5 A is what there was
    assert ms.generic_cutoff("ZN")["O"] == 2.5


def test_n_and_s_cutoffs_fall_where_table_4_says():
    """Harding publishes no N or S cutoff: molechestra's are bounded with his
    Table 4 (p. 682) + the 0.4 A of the outlier criterion (Methods, p. 679).
    Largest M-N target: Mn 2.21; largest M-S: Mn 2.35."""
    assert ms.CUTOFF_N_GENERIC == 2.5
    assert ms.CUTOFF_N_GENERIC < 2.21 + 0.4          # stricter than that
    # the S one EXCEEDS the source's margin by 0.05 A: it is the historical value,
    # which also matches the cut_off of MCPB.py (scientific review)
    assert ms.CUTOFF_S_GENERIC == 2.8 > 2.35 + 0.4
    assert ms.CUTOFF_S_GENERIC == ms.CUTOFF_MCPB


def test_a_metal_without_published_cutoff_aborts_with_instructions():
    """Harding 2006 covers Na, Mg, K, Ca, Mn, Fe, Co, Cu and Zn; F190 added
    Li, Ni, Cd, Sr and Ba from MESPEUS. For the rest no cutoff is invented."""
    for el in ("HG", "MO", "V", "PT", "AG"):
        with pytest.raises(StageError) as e:
            ms.generic_cutoff(el)
        assert "Harding" in str(e.value) and el in str(e.value)


def test_an_mcpb_site_of_a_metal_without_cutoff_aborts():
    ats = [_at("HETATM", "PT", "PT", "A", 300, 0, 0, 0, "PT"),
           _at("ATOM", "OD1", "ASP", "A", 10, 2.4, 0, 0)]
    with pytest.raises(StageError) as e:
        ms.detect(ats, keep_ions=False, zn_water=None, mcpb=True,
                    charges={"PT": 2}, spins={"PT": 1})
    assert "PT" in str(e.value) and "Harding" in str(e.value)


# --------------------------------------------------------------------------- #
# F189: donors between the cutoff and the MCPB cut_off are no longer dropped  #
# silently                                                                     #
# --------------------------------------------------------------------------- #
def test_the_generic_site_warns_about_donors_left_out(caplog):
    """F189: a donor between the first-shell cutoff and the MCPB.py cut_off
    (2.8 A) left the site without a line in the log. The haem already warned
    about that (metalsites._heme_site)."""
    ats = [_at("HETATM", "MG", "MG", "A", 300, 0, 0, 0, "MG"),
           _at("ATOM", "NE2", "HIS", "A", 10, 2.1, 0, 0),
           _at("ATOM", "OE1", "GLU", "A", 20, 0, 2.65, 0),     # 2.65: outside
           _at("HETATM", "O", "HOH", "A", 571, 0, 0, 3.4)]     # far: not even mentioned
    with caplog.at_level("WARNING", logger="molechestra"):
        (s,), _ = ms.detect(ats, keep_ions=False, zn_water=None, mcpb=True)
    assert sorted(l["clase"] for l in s.ligands) == ["HD"]
    assert "GLU20@OE1" in caplog.text and "2.65" in caplog.text
    assert "Harding" in caplog.text
    assert "HOH571" not in caplog.text


def test_the_generic_site_does_not_warn_if_nobody_was_left_out(caplog):
    ats = [_at("HETATM", "MG", "MG", "A", 300, 0, 0, 0, "MG"),
           _at("ATOM", "NE2", "HIS", "A", 10, 2.1, 0, 0)]
    with caplog.at_level("WARNING", logger="molechestra"):
        ms.detect(ats, keep_ions=False, zn_water=None, mcpb=True)
    assert "LEFT OUT" not in caplog.text


# --------------------------------------------------------------------------- #
# Consequences in protonate (F114) and recprep (F157)                         #
# --------------------------------------------------------------------------- #
def test_a_calcium_water_enters_up_to_the_calcium_cutoff():
    """--dock-waters metal: with the per-metal cutoff, Ca2+ reaches 2.8 A
    (Harding Table 3) and not the single 2.5 A of before."""
    from molechestra.s04_recprep import _ion_waters
    ca = _at("HETATM", "CA", "CA", "A", 1, 0, 0, 0, "CA")
    zn = _at("HETATM", "ZN", "ZN", "A", 2, 20, 0, 0, "ZN")
    w_ca = _at("ATOM", "O", "WAT", "W", 1, 2.7, 0, 0, "O")
    w_far = _at("ATOM", "O", "WAT", "W", 2, 2.9, 0, 0, "O")
    w_zn = _at("ATOM", "O", "WAT", "W", 3, 20 + 2.7, 0, 0, "O")   # Zn: 2.5
    waters = [w_ca, w_far, w_zn]
    assert _ion_waters(waters, [ca, zn]) == [w_ca]


def test_an_ion_without_cutoff_far_from_everything_does_not_abort_but_warns(caplog):
    """A metal without a source does not stop the run if there is no donor
    closer than the widest published cutoff (K-O, 3.2 A): there the missing
    parameter decides nothing. It is not silent."""
    from molechestra.s04_recprep import _ion_waters
    hg = _at("HETATM", "HG", "HG", "A", 1, 0, 0, 0, "HG")
    far = _at("ATOM", "O", "WAT", "W", 1, 4.0, 0, 0, "O")
    with caplog.at_level("WARNING", logger="molechestra"):
        assert _ion_waters([far], [hg]) == []
    assert "HG" in caplog.text and "3.2" in caplog.text


def test_a_coordinating_ion_without_cutoff_aborts_in_protonate(tmp_path):
    """With --keep-ions, an Hg2+ next to a Cys cannot be decided: it aborts
    naming the metal and the missing source (the Cd2+ of this test got a
    cutoff in F190)."""
    from molechestra.s02_protonate import _free_ions_coordinated
    pdbio.write_pdb(tmp_path / "p.pdb",
                    [_at("ATOM", "SG", "CYS", "A", 5, 2.4, 0, 0, "S")])
    pdbio.write_pdb(tmp_path / "i.pdb",
                    [_at("HETATM", "HG", "HG", "A", 900, 0, 0, 0, "HG")])
    with pytest.raises(StageError) as e:
        _free_ions_coordinated(tmp_path / "i.pdb", tmp_path / "p.pdb")
    assert "HG" in str(e.value) and "Harding" in str(e.value)


def test_protonate_warns_about_the_long_axial_left_out(tmp_path, caplog):
    """F189 (scientific review): the warning about the silent drop has to
    reach `protonate` too, which is where `--keep-ions` lives. The 2.59 A axial
    of a Jahn-Teller Cu(II) (Harding, note to Table 2) stays outside the first
    shell, its state is not fixed, and that is said."""
    from molechestra.s02_protonate import _free_ions_coordinated
    pdbio.write_pdb(tmp_path / "p.pdb",
                    [_at("ATOM", "NE2", "HIS", "A", 46, 2.59, 0, 0, "N")])
    pdbio.write_pdb(tmp_path / "i.pdb",
                    [_at("HETATM", "CU", "CU", "A", 900, 0, 0, 0, "CU")])
    with caplog.at_level("WARNING", logger="molechestra"):
        assert _free_ions_coordinated(tmp_path / "i.pdb",
                                       tmp_path / "p.pdb") == {}
    assert "A46" in caplog.text and "2.59" in caplog.text
    assert "--res-state" in caplog.text


def test_a_carboxylate_on_an_alkali_is_not_warned_as_doubtful(tmp_path,
                                                                  caplog):
    """F189 (scientific review): the "doubtful assignment" warning is about
    N/S. A carboxylate O on a K+ at 3.1 A is normal (Harding gives
    K-O(carboxylate) 2.82 A), and with the 3.2 A cutoff it now enters: it must
    not be warned about as a crystal error."""
    from molechestra.s02_protonate import _free_ions_coordinated
    pdbio.write_pdb(tmp_path / "p.pdb",
                    [_at("ATOM", "OD1", "ASP", "A", 20, 3.1, 0, 0, "O")])
    pdbio.write_pdb(tmp_path / "i.pdb",
                    [_at("HETATM", "K", "K", "A", 900, 0, 0, 0, "K")])
    with caplog.at_level("WARNING", logger="molechestra"):
        assert _free_ions_coordinated(tmp_path / "i.pdb",
                                       tmp_path / "p.pdb") == {}
    assert "doubtful" not in caplog.text


def test_a_calcium_coordinating_an_asp_at_2_7_shows_in_protonate(tmp_path):
    """The Ca cutoff (2.8 A) changes who enters: at 2.7 A the Asp coordinates
    it (before, with a single 2.5 A, it was not seen). On Asp/Glu the state is
    not forced if the user asked for it, but the residue has to show up."""
    from molechestra.s02_protonate import _free_ions_coordinated
    pdbio.write_pdb(tmp_path / "p.pdb",
                    [_at("ATOM", "OD1", "ASP", "A", 30, 2.7, 0, 0, "O")])
    pdbio.write_pdb(tmp_path / "i.pdb",
                    [_at("HETATM", "CA", "CA", "A", 900, 0, 0, 0, "CA")])
    free = _free_ions_coordinated(tmp_path / "i.pdb", tmp_path / "p.pdb")
    assert free[("A", 30)]["estado"] == "ASP"
