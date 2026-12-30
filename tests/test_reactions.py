"""Tests for the reaction catalogue (reactions.py).

What is protected:
  * that --reaction reproduces EXACTLY the atoms that were set by hand in 5G6R
    and 3ZDN (C4N/C1 of the iminium, N5/C7 of the flavin). If this changes, new
    runs are not comparable with the published ones;
  * that the cofactor's reactive atom ALSO fixes the box centre: without that,
    a flavin was centred on the NADPH C4N and 'separate' aborted;
  * that it does NOT choose silently when the pattern is ambiguous (the 3ZDN
    substrate has two carbons alpha to a nitrogen) nor when there are several
    candidate catalytic residues;
  * that it warns when the cofactor's redox state is not the one the reaction
    needs (NADP+ instead of NADPH);
  * that every criterion has a citation and consistent thresholds.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from molechestra import pdbio
from molechestra import reactions as rx
from molechestra.errors import PreflightError, StageError

IMINIUM = "C1=[NH+]CCc2c1[nH]c1ccccc21"          # 5G6R
MAON = "[nH]1c2ccccc2[N@]3[C@@H]1CS[C@@H]3CS"   # 3ZDN
KETONE = "CC(=O)c1ccccc1"                        # acetophenone (KRED)


class _Ctx:
    def __init__(self, **kw):
        base = {"reaction": None, "smiles": None, "cof_reactive": None,
                    "lig_reactive": None, "center_atom": None, "center_on": None,
                    "catalytic_residue": None, "site_radius": None}
        base.update(kw)
        self.args = SimpleNamespace(**base)


def _at(name, resname, chain, resseq, x, y=0.0, z=0.0):
    return pdbio.Atom("ATOM", 0, name, resname, chain, resseq, x, y, z,
                      name[:1])


# --------------------------------------------------------------------------- #
# Catalogue                                                                    #
# --------------------------------------------------------------------------- #
def test_all_reactions_have_citation_and_sane_thresholds():
    for r in rx.CATALOGUE:
        assert r.criteria, r.name
        assert r.criteria[0].main, r.name
        if r.citation:
            assert r.citation in rx.CITATIONS, r.name
        for c in r.criteria:
            assert 2.0 <= c.cutoff <= 6.0, (r.name, c.name)
            if c.citation:
                assert c.citation in rx.CITATIONS, (r.name, c.name)
            if c.angle:
                lo, hi = c.angle
                assert 0 <= lo < hi <= 180, (r.name, c.name)


def test_aliases_do_not_clash_between_reactions():
    seen = {}
    for r in rx.CATALOGUE:
        for n in (r.name,) + r.alias:
            assert n not in seen, f"{n} in {r.name} and {seen.get(n)}"
            seen[n] = r.name


@pytest.mark.parametrize("alias,name", [
    ("ired", "imine-reduction"), ("kred", "ketoreduction"),
    ("mao", "amine-oxidation-flavin"), ("ata", "transamination"),
    ("lipase", "ser-hydrolase"), ("oye", "ene-reduction")])
def test_aliases_resolve(alias, name):
    assert rx.lookup(alias).name == name


def test_unknown_reaction_lists_the_available_ones():
    with pytest.raises(PreflightError, match="imine-reduction"):
        rx.require("does-not-exist")


# --------------------------------------------------------------------------- #
# SMARTS on the ligand                                                         #
# --------------------------------------------------------------------------- #
def test_5g6r_iminium_gives_carbon_c1():
    """The 5G6R SMILES starts with the iminium carbon: index 0."""
    pytest.importorskip("rdkit")
    r = rx.lookup("imine-reduction")
    s = r.main.acceptor
    assert rx.match_smarts(IMINIUM, s.smarts, s.smarts_idx,
                           label="t") == 0


def test_3zdn_substrate_is_ambiguous_and_not_chosen_silently():
    """It has the aminal carbon (the reactive one) and another CH bonded to N:
    molechestra cannot tell which without chemistry, so it aborts."""
    pytest.importorskip("rdkit")
    r = rx.lookup("amine-oxidation-flavin")
    s = r.main.donor
    with pytest.raises(StageError, match="appears 2 times"):
        rx.match_smarts(MAON, s.smarts, s.smarts_idx, label="t")


def test_non_matching_smarts_explains_what_may_be_wrong():
    pytest.importorskip("rdkit")
    with pytest.raises(StageError, match="does not have it"):
        rx.match_smarts("CCO", "[CX3]=[NX3+,NX2]", 0, label="t")


def test_ketone_gives_carbonyl_carbon_and_oxygen():
    pytest.importorskip("rdkit")
    r = rx.lookup("ketoreduction")
    assert rx.match_smarts(KETONE, r.criteria[0].acceptor.smarts, 0,
                           label="t") == 1      # carbonyl C
    assert rx.match_smarts(KETONE, r.criteria[1].acceptor.smarts, 1,
                           label="t") == 2      # carbonyl O


# --------------------------------------------------------------------------- #
# Early resolution (before centring the box)                                   #
# --------------------------------------------------------------------------- #
def test_5g6r_reproduces_the_hand_picked_atoms():
    pytest.importorskip("rdkit")
    ctx = _Ctx(reaction="imine-reduction", smiles=IMINIUM)
    applied = rx.resolve_early(ctx, "NDP")
    assert ctx.args.cof_reactive == "C4N"
    assert ctx.args.lig_reactive == "0"
    assert ctx.args.center_atom == "C4N"
    assert any("--cof-reactive C4N" in x for x in applied)


def test_3zdn_gets_n5_and_centres_the_box_on_n5():
    """The molechestra default is C4N (NADPH). On a flavin that made 'separate'
    abort, asking for --center-atom N5 by hand."""
    ctx = _Ctx(reaction="amine-oxidation-flavin", smiles=MAON,
               lig_reactive="8")
    rx.resolve_early(ctx, "FAD")
    assert ctx.args.cof_reactive == "N5"
    assert ctx.args.center_atom == "N5"


def test_command_line_beats_the_reaction():
    ctx = _Ctx(reaction="imine-reduction", smiles=IMINIUM,
               cof_reactive="C4X", center_atom="N1", lig_reactive="3")
    rx.resolve_early(ctx, "NDP")
    assert (ctx.args.cof_reactive, ctx.args.center_atom,
            ctx.args.lig_reactive) == ("C4X", "N1", "3")


def test_does_not_override_centre_if_something_else_was_requested():
    ctx = _Ctx(reaction="imine-reduction", smiles=IMINIUM, center_on="pocket")
    rx.resolve_early(ctx, "NDP")
    assert ctx.args.center_atom is None


# --------------------------------------------------------------------------- #
# Consistency with the cofactor                                                #
# --------------------------------------------------------------------------- #
def test_reducing_with_oxidised_cofactor_aborts():
    """NAP is NADP+ (oxidised): it cannot donate a hydride."""
    r = rx.lookup("imine-reduction")
    with pytest.raises(PreflightError, match="REDOX STATE"):
        rx.check_cofactor(r, "NAP")


def test_flavin_reaction_does_not_accept_nicotinamide():
    with pytest.raises(PreflightError, match="FAD"):
        rx.check_cofactor(rx.lookup("ene-reduction"), "NDP")


def test_reaction_with_cofactor_in_apo_system_aborts():
    with pytest.raises(PreflightError, match="apo"):
        rx.check_cofactor(rx.lookup("imine-reduction"), None)


def test_reaction_without_cofactor_requires_none():
    rx.check_cofactor(rx.lookup("ser-hydrolase"), None)        # does not raise


def test_warns_if_the_modified_residue_is_missing(caplog):
    import logging
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        rx.check_modres(rx.lookup("transamination"), set())
    assert "LLP" in caplog.text


# --------------------------------------------------------------------------- #
# Catalytic residue                                                            #
# --------------------------------------------------------------------------- #
def _tyr_site():
    return rx.Site("residuo", residue="TYR", atom="OH", role="acido general")


def test_picks_the_site_tyr_when_it_is_the_only_one_nearby(caplog):
    import logging
    atoms = [_at("OH", "TYR", "A", 152, 1.0), _at("OH", "TYR", "A", 300, 40.0)]
    ctx = _Ctx()
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        s = rx.resolve_site(_tyr_site(), ctx, center=(0, 0, 0),
                              atoms=atoms, smiles=None, cof_resname=None,
                              requested={}, radius=12.0)
    assert (s["chain"], s["resseq"]) == ("A", 152)
    assert "CHECK IT" in caplog.text          # always makes the user check


def test_two_equally_close_tyr_abort_instead_of_choosing():
    atoms = [_at("OH", "TYR", "A", 152, 1.0), _at("OH", "TYR", "A", 158, 2.0)]
    with pytest.raises(PreflightError, match="catalytic-residue"):
        rx.resolve_site(_tyr_site(), _Ctx(), center=(0, 0, 0),
                          atoms=atoms, smiles=None, cof_resname=None,
                          requested={}, radius=12.0)


def test_catalytic_residue_wins_and_ignores_distances():
    atoms = [_at("OH", "TYR", "A", 152, 1.0), _at("OH", "TYR", "A", 158, 2.0)]
    s = rx.resolve_site(_tyr_site(), _Ctx(), center=(0, 0, 0),
                          atoms=atoms, smiles=None, cof_resname=None,
                          requested={"TYR": ("A", 158)}, radius=12.0)
    assert (s["chain"], s["resseq"], s["origen"]) == ("A", 158,
                                                      "--catalytic-residue")


def test_without_candidates_says_how_to_pass_it_by_hand():
    with pytest.raises(PreflightError, match="--catalytic-residue"):
        rx.resolve_site(_tyr_site(), _Ctx(), center=(0, 0, 0),
                          atoms=[_at("OH", "TYR", "A", 9, 99.0)],
                          smiles=None, cof_resname=None, requested={},
                          radius=12.0)


def test_protonated_his_is_still_a_his():
    """After 'protonate' the His is named HID/HIE/HIP."""
    site = rx.Site("residuo", residue="HIS", atom="NE2", role="base")
    s = rx.resolve_site(site, _Ctx(), center=(0, 0, 0),
                          atoms=[_at("NE2", "HIE", "A", 224, 1.0)],
                          smiles=None, cof_resname=None, requested={},
                          radius=12.0)
    assert s["resseq"] == 224


def test_parse_catalytic():
    assert rx.parse_catalytic("TYR=A:152,HIS=B:224") == {
        "TYR": ("A", 152), "HIS": ("B", 224)}
    assert rx.parse_catalytic("A:152") == {"*": ("A", 152)}
    with pytest.raises(PreflightError):
        rx.parse_catalytic("TYR=bad")


# --------------------------------------------------------------------------- #
# Masks for analyze                                                            #
# --------------------------------------------------------------------------- #
def test_mask_for_each_site_type():
    names = ["C1", "N1", "C2"]
    assert rx.mask({"tipo": "cofactor", "atomo": "C4N"},
                      lig_resname="LIG", cof_resname="NDP") == "NDP@C4N"
    assert rx.mask({"tipo": "residuo", "resname": "TYR", "atomo": "OH"},
                      lig_resname="LIG", cof_resname=None) == "TYR@OH"
    assert rx.mask({"tipo": "ligando", "indice": 1},
                      lig_resname="LIG", cof_resname=None,
                      ligand_atom_names=names) == "LIG@N1"
    assert rx.mask({"tipo": "ligando", "nombre": "C7"},
                      lig_resname="LIG", cof_resname=None) == "LIG@C7"


def test_ligand_mask_without_names_does_not_invent():
    assert rx.mask({"tipo": "ligando", "indice": 9}, lig_resname="LIG",
                      cof_resname=None, ligand_atom_names=["C1"]) is None


def test_describe_includes_threshold_and_angle():
    txt = rx.describe(rx.lookup("imine-reduction"))
    assert "4.0 A" in txt and "150-180" in txt


def test_list_is_serialisable():
    import json
    json.dumps(rx.list_all())


def test_catalytic_residue_uses_its_prmtop_number():
    """F59: 'SER@OG' covered ALL the Ser; the residue 'separate' chose goes as
    ':N@OG' with its number in the prmtop."""
    s = {"tipo": "residuo", "resname": "LLP", "atomo": "C4'",
         "chain": "B", "resseq": 258}
    num = {("A", 258): 254, ("B", 258): 667}.get
    m = rx.mask(s, lig_resname="LIG", cof_resname=None,
                   prmtop_number=lambda c, r: num((c, r)))
    assert m == ":667@C4'"
    # without a translation: falls back to the name (old behaviour)
    assert rx.mask(s, lig_resname="LIG", cof_resname=None) == "LLP@C4'"


def test_prmtop_number_comes_from_complex_order(tmp_path):
    """PDB numbering that does not start at 1 and a dimer with the same residue
    in both chains: the prmtop number is the order in complex.pdb."""
    from types import SimpleNamespace

    from molechestra import pdbio
    from molechestra.analysis.config import _prmtop_number
    from molechestra.paths import Paths
    lines = []
    for s, (ch, rs, rn) in enumerate([("A", 4, "LYS"), ("A", 5, "SER"),
                                      ("A", 258, "LLP"), ("B", 4, "LYS"),
                                      ("B", 258, "LLP")], start=1):
        lines.append(pdbio.format_atom(pdbio.Atom(
            "ATOM", s, "CA", rn, ch, rs, 0.0, 0.0, 0.0, "C"), serial=s))
    work = tmp_path / "w"
    work.mkdir()
    (work / "complex.pdb").write_text("\n".join(lines) + "\nEND\n")
    number = _prmtop_number(SimpleNamespace(paths=Paths(work)))
    assert number("A", 258) == 3 and number("B", 258) == 5
    assert number("C", 1) is None
