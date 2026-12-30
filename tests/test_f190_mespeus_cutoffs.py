"""F190: first-shell cutoffs for the metals Harding 2006 does not cover.

Source: Lin G-Y, Su Y-C, Huang YL & Hsin K-Y (2024), "MESPEUS: a database of
metal coordination groups in proteins", Nucleic Acids Res. 52(D1), D483-D493
(doi 10.1093/nar/gkad1009), Table S1 of the supplementary material (target
metal-donor distances, with the number of observations; the values in square
brackets are atomic-radius estimates and are not used).

Cutoff criterion: the same as F189 (Harding 2006, Methods p. 679: the 0.4 A
he uses to discard outliers) on the larger of the two measured M-O target
distances (water and Asp/Glu carboxylate), rounded to one decimal.
"""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

import pytest

from molechestra import metalsites as ms
from molechestra import pdbio
from molechestra.errors import StageError

#: MESPEUS Table S1, columns "O water" / "O Asp or Glu" / "N His" /
#: "S Cys" / "O carbonyl", with n in parentheses. None = the source does not
#: measure it (value in square brackets). Transcribed from the supplementary
#: PDF (sup-4 to sup-6).
S1 = {
    #        O water      O Asp/Glu    N His        S Cys        O carbonyl
    "LI": ((1.97, 51), (2.04, 18), None, None, (2.10, 25)),
    "NI": ((2.09, 22), (2.05, 20), (2.14, 68), (2.25, 33), (2.08, 13)),
    "CD": ((2.42, 51), (2.41, 71), (2.31, 29), (2.54, 17), (2.32, 7)),
    "SR": ((2.59, 54), (2.53, 52), None, None, (2.49, 29)),
    "BA": ((2.80, 151), None, None, None, (2.81, 6)),
    # the ten still without a cutoff
    "AG": (None, None, (2.25, 13), (2.35, 12), None),
    "AL": ((2.04, 17), (1.96, 9), None, None, None),
    "AU": ((2.65, 22), None, None, (2.32, 8), (2.45, 8)),
    "CR": (None, None, None, None, None),
    "HG": ((2.83, 22), (2.90, 5), None, (2.32, 44), (2.93, 24)),
    "MO": ((2.29, 9), None, None, (2.63, 6), None),
    "PB": ((2.77, 7), (2.57, 51), None, None, (2.65, 5)),
    "PD": ((2.32, 6), None, (2.19, 13), (2.38, 23), None),
    "PT": (None, None, None, None, None),
    "V": ((2.07, 6), (2.09, 10), (2.25, 12), (2.51, 5), None),
}
#: the nine metals Harding 2006 DOES publish, with the same values in his
#: Table 4 (p. 682) and in MESPEUS Table S1: water, carboxylate and the cutoff
#: of his Table 3 (p. 681), which is the one molechestra uses since F189.
HARDING = {"CA": (2.39, 2.36, 2.8), "MG": (2.07, 2.07, 2.5),
           "K": (2.81, 2.82, 3.2), "NA": (2.41, 2.41, 2.8),
           "MN": (2.19, 2.15, 2.5), "FE": (2.09, 2.04, 2.5),
           "CO": (2.09, 2.05, 2.5), "CU": (2.13, 1.99, 2.5),
           "ZN": (2.09, 1.99, 2.5)}

MARGIN = Decimal("0.4")   # Harding 2006, Methods p. 679


def _cutoff(*targets: float) -> float:
    """max(target distances) + 0.4 A, to one decimal (ties round up)."""
    d = max(Decimal(str(v)) for v in targets) + MARGIN
    return float(d.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _at(record, name, resname, chain, resseq, x, y, z, el=None):
    return pdbio.Atom(record, 0, name, resname, chain, resseq, x, y, z,
                      el or name[:1])


# --------------------------------------------------------------------------- #
# The new table and its source                                                 #
# --------------------------------------------------------------------------- #
def test_the_new_cutoffs_come_from_mespeus_table_s1():
    assert ms.CUTOFF_O_MESPEUS == {"LI": 2.4, "NI": 2.5, "CD": 2.8,
                                   "SR": 3.0, "BA": 3.2}
    for el, cutoff in ms.CUTOFF_O_MESPEUS.items():
        water, carbox = S1[el][0], S1[el][1]
        measured = [v for v, _ in (x for x in (water, carbox) if x)]
        assert _cutoff(*measured) == cutoff
    # and Harding's nine were not touched
    assert not set(ms.CUTOFF_O_MESPEUS) & set(ms.CUTOFF_O_HARDING)


def test_the_criterion_reproduces_harding_table_3_except_mn():
    """Validation of the criterion: applied to the metals Harding DOES publish
    it has to return his Table 3. It gets 8 of 9; Mn comes out 0.1 A looser
    (2.6 versus 2.5) and that is why the nine still come from Table 3, not
    from the calculation."""
    failing = [el for el, (ag, cx, t3) in HARDING.items()
              if _cutoff(ag, cx) != t3]
    assert failing == ["MN"]
    assert _cutoff(*HARDING["MN"][:2]) == 2.6 and ms.CUTOFF_O_GENERIC["MN"] == 2.5


def test_nickel_and_cadmium_n_and_s_cutoffs_come_from_the_same_table():
    """Where MESPEUS measures N(His) and S(Cys), that metal's cutoff comes from
    there and not from the global value (which would have no source for it)."""
    for el in ("NI", "CD"):
        n_his, s_cys = S1[el][2], S1[el][3]
        assert ms.CUTOFF_N_MESPEUS[el] == _cutoff(n_his[0])
        assert ms.CUTOFF_S_MESPEUS[el] == _cutoff(s_cys[0])
    assert ms.generic_cutoff("NI") == {"N": 2.5, "O": 2.5, "S": 2.7}
    assert ms.generic_cutoff("cd") == {"N": 2.7, "O": 2.8, "S": 2.9}
    # the Cd S cutoff is WIDER than the historical global one: a long thiolate
    # of a Cd2+ enters, and with 2.8 A it would not have
    assert ms.CUTOFF_S_MESPEUS["CD"] > ms.CUTOFF_S_GENERIC
    # Li, Sr and Ba have no measured N or S: they keep the global ones
    for el in ("LI", "SR", "BA"):
        assert S1[el][2] is None and S1[el][3] is None
        assert el not in ms.CUTOFF_N_MESPEUS and el not in ms.CUTOFF_S_MESPEUS
        assert ms.generic_cutoff(el)["N"] == ms.CUTOFF_N_GENERIC


def _entry_rules(el: str):
    """The four rules declared in `metalsites`, as code (scientific review of
    F190): (1) two measured M-O distances, one of them water or carboxylate
    -the backbone carbonyl replaces the missing one-; (2) they agree within
    0.15 A; (3) n >= 20 in at least one; (4) cutoff <= 3.2 A. Returns the
    cutoff or None."""
    water, carbox, _n, _s, carbonyl = S1[el]
    if water is None and carbox is None:
        return None
    par = [x for x in (water, carbox) if x] or []
    if len(par) < 2:                      # one is missing: the carbonyl comes in
        par = par + ([carbonyl] if carbonyl else [])
    if len(par) < 2:
        return None
    if max(v for v, _ in par) - min(v for v, _ in par) > 0.15:
        return None
    if max(n for _, n in par) < 20:
        return None
    cutoff = _cutoff(*[v for v, _ in ((water, carbox) if water and carbox else par)])
    return cutoff if cutoff <= 3.2 else None


def test_the_entry_rules_admit_exactly_those_five():
    """F190 (scientific review): the criterion for which metal gets in was
    written in prose. Here it is code: applied to the 15 missing ones it has
    to return exactly the five in the table, with their cutoff."""
    admitted = {el: c for el in S1 if (c := _entry_rules(el)) is not None}
    assert admitted == ms.CUTOFF_O_MESPEUS
    assert set(S1) - set(admitted) == set(ms.NO_PUBLISHED_CUTOFF)


def test_the_cutoffs_beyond_the_mcpb_cut_off_are_the_known_ones():
    """F190 (scientific review, REVISAR 1): with a cutoff wider than the
    `cut_off` molechestra writes for MCPB.py (2.8 A), the donor enters the site and
    the protonation but MCPB does not bond it. Today that happens for four
    pairs; if another appears, it should show."""
    beyond = {(el, e) for el in ms.CUTOFF_O_GENERIC
             for e, v in ms.generic_cutoff(el).items() if v > ms.CUTOFF_MCPB}
    assert beyond == {("K", "O"), ("BA", "O"), ("SR", "O"), ("CD", "S")}


def test_the_widest_published_cutoff_is_still_3_2():
    """Ba2+ reaches the same cutoff as K+ (consistent with their radii), so
    the safety valve of `ion_cutoff` does not change."""
    assert ms.CUTOFF_O_GENERIC["BA"] == ms.CUTOFF_O_GENERIC["K"] == 3.2
    assert ms.MAX_PUBLISHED_CUTOFF == 3.2


def test_metals_without_source_abort_saying_it_was_looked_up():
    """The other ten still abort, but the message says it was looked up and
    which datum of the source falls short."""
    assert set(ms.NO_PUBLISHED_CUTOFF) == {"AG", "AL", "AU", "CR", "HG", "MO",
                                           "PB", "PD", "PT", "V"}
    assert not set(ms.NO_PUBLISHED_CUTOFF) & set(ms.CUTOFF_O_GENERIC)
    for el in ms.NO_PUBLISHED_CUTOFF:
        with pytest.raises(StageError) as e:
            ms.generic_cutoff(el)
        msg = str(e.value)
        assert "MESPEUS" in msg and "it was looked up" in msg
        assert ms.NO_PUBLISHED_CUTOFF[el].split(";")[0][:30] in msg


def test_mercury_is_out_because_its_cutoff_would_exceed_the_published_maximum():
    """Hg-O water 2.83 (n=22) and carboxylate 2.90 (n=5): the calculation would
    give 3.3 A, more than the widest published cutoff (K, 3.2). Those O are not
    a comparable first shell (Hg(II) coordinates S: 2.32 A, n=44)."""
    assert _cutoff(2.83, 2.90) == 3.3 > ms.MAX_PUBLISHED_CUTOFF
    assert "HG" in ms.NO_PUBLISHED_CUTOFF


# --------------------------------------------------------------------------- #
# Consequences in protonate (--keep-ions), separate (MCPB) and recprep        #
# --------------------------------------------------------------------------- #
def test_a_urease_nickel_no_longer_aborts_in_protonate(tmp_path):
    """The case behind F190: with --keep-ions, an Ni2+ coordinated by His
    aborted. Now its state is fixed (the coordinating N cannot carry an H)."""
    from molechestra.s02_protonate import _free_ions_coordinated
    pdbio.write_pdb(tmp_path / "p.pdb",
                    [_at("ATOM", "NE2", "HIS", "A", 137, 2.1, 0, 0, "N"),
                     _at("ATOM", "ND1", "HIS", "A", 139, 0, 2.1, 0, "N")])
    pdbio.write_pdb(tmp_path / "i.pdb",
                    [_at("HETATM", "NI", "NI", "A", 900, 0, 0, 0, "NI")])
    free = _free_ions_coordinated(tmp_path / "i.pdb", tmp_path / "p.pdb")
    assert free[("A", 137)]["estado"] == "HID"
    assert free[("A", 139)]["estado"] == "HIE"


def test_a_long_cadmium_thiolate_enters_through_its_sulphur_cutoff(tmp_path):
    """Cd-S(Cys) 2.54 A + 0.4 = 2.9: a Cys at 2.85 A from a Cd2+ (a
    metallothionein) coordinates and becomes CYM. With the global S (2.8 A) it
    did not get in."""
    from molechestra.s02_protonate import _free_ions_coordinated
    pdbio.write_pdb(tmp_path / "p.pdb",
                    [_at("ATOM", "SG", "CYS", "A", 36, 2.85, 0, 0, "S")])
    pdbio.write_pdb(tmp_path / "i.pdb",
                    [_at("HETATM", "CD", "CD", "A", 900, 0, 0, 0, "CD")])
    free = _free_ions_coordinated(tmp_path / "i.pdb", tmp_path / "p.pdb")
    assert free[("A", 36)]["estado"] == "CYM"


def test_a_nickel_mcpb_site_comes_out_with_its_first_shell(caplog):
    ats = [_at("HETATM", "NI", "NI", "A", 300, 0, 0, 0, "NI"),
           _at("ATOM", "NE2", "HIS", "A", 10, 2.1, 0, 0, "N"),
           _at("ATOM", "OD1", "ASP", "A", 20, 0, 2.4, 0, "O"),
           _at("ATOM", "OE1", "GLU", "A", 30, 0, 0, 2.65, "O")]   # outside
    with caplog.at_level("WARNING", logger="molechestra"):
        (s,), _ = ms.detect(ats, keep_ions=False, zn_water=None, mcpb=True,
                              charges={"NI": 2}, spins={"NI": 3})
    assert sorted(l["clase"] for l in s.ligands) == ["D", "HD"]
    # the one falling between the cutoff (2.5) and the MCPB cut_off (2.8) is warned about
    assert "GLU30@OE1" in caplog.text and "2.65" in caplog.text


def test_a_ligand_beyond_the_mcpb_cut_off_is_warned_about(caplog):
    """F190 (scientific review, REVISAR 1): a Cys at 2.85 A from a Cd2+ enters
    the first shell (cutoff 2.9) and `protonate` makes it CYM, but MCPB.py
    builds with `cut_off 2.8` and will not bond it. That is said."""
    ats = [_at("HETATM", "CD", "CD", "A", 300, 0, 0, 0, "CD"),
           _at("ATOM", "SG", "CYS", "A", 10, 2.85, 0, 0, "S")]
    with caplog.at_level("WARNING", logger="molechestra"):
        (s,), _ = ms.detect(ats, keep_ions=False, zn_water=None, mcpb=True)
    assert [l["clase"] for l in s.ligands] == ["C"]
    assert "CYS10@SG" in caplog.text and "2.85" in caplog.text
    assert "NOT bond them" in caplog.text


def test_the_warning_window_is_not_empty_with_a_cutoff_above_2_8(caplog):
    """F190 (scientific review, REVISAR 2): the warning reached up to the
    MCPB.py `cut_off` (2.8 A), so with Cd-S 2.9 / Sr-O 3.0 / Ba-O 3.2 the band
    was empty and the first dropped donor was lost silently. Now the window
    reaches one outlier margin beyond the cutoff."""
    assert ms.warning_window(2.9) == 2.9 + ms.OUTLIER_MARGIN
    # the rule is uniform: always 0.4 A beyond the cutoff, and never less than
    # the MCPB.py cut_off (for Zn that widens the warning from 2.8 to 2.9 A;
    # it is only a log line, it does not change who enters the site)
    assert ms.warning_window(2.5) == 2.9 > ms.CUTOFF_MCPB
    assert ms.warning_window(2.0) == ms.CUTOFF_MCPB
    ats = [_at("HETATM", "CD", "CD", "A", 300, 0, 0, 0, "CD"),
           _at("ATOM", "SG", "CYS", "A", 11, 2.95, 0, 0, "S")]
    with caplog.at_level("WARNING", logger="molechestra"):
        (s,), _ = ms.detect(ats, keep_ions=False, zn_water=None, mcpb=True)
    assert s.ligands == []
    assert "CYS11@SG" in caplog.text and "2.95" in caplog.text


def test_a_strontium_water_enters_up_to_its_cutoff(caplog):
    """--dock-waters metal: Sr2+ reaches 3.0 A (MESPEUS 2.59 + 0.4), Zn2+
    stays at 2.5 and Hg2+, without a cutoff, aborts if it has a water nearby."""
    from molechestra.s04_recprep import _ion_waters
    sr = _at("HETATM", "SR", "SR", "A", 1, 0, 0, 0, "SR")
    w_near = _at("ATOM", "O", "WAT", "W", 1, 2.95, 0, 0, "O")
    w_far = _at("ATOM", "O", "WAT", "W", 2, 3.05, 0, 0, "O")
    assert _ion_waters([w_near, w_far], [sr]) == [w_near]
    hg = _at("HETATM", "HG", "HG", "A", 2, 20, 0, 0, "HG")
    with pytest.raises(StageError) as e:
        _ion_waters([_at("ATOM", "O", "WAT", "W", 3, 22.4, 0, 0, "O")],
                        [hg])
    assert "HG" in str(e.value)
