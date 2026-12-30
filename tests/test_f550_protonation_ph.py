"""F550: the SMILES protonation check must depend on the pH it is given.

Before F550 `check_protonation(smiles, ph)` ignored `ph`: the messages said
"at pH 7.4" whatever --ph was, so at pH 2 a neutral carboxylic acid was still
"wrong" and at pH 12.5 a protonated amine went unflagged.
"""
import pytest

pytest.importorskip("rdkit")

from molechestra.s03_ligprep import (  # noqa: E402
    IONISABLE_GROUPS, check_protonation, report_protonation)


def _flagged(smiles, ph):
    return [f for f in check_protonation(smiles, ph) if not f.mixed]


def _mixed(smiles, ph):
    return [f for f in check_protonation(smiles, ph) if f.mixed]


def test_f550_check_protonation_uses_the_ph():
    # carboxylic acid, typical pKa 4.76 (acetic acid)
    assert _flagged("CC(=O)O", 7.4)
    assert not check_protonation("CC(=O)O", 2.0)
    assert _flagged("CC(=O)[O-]", 2.0)          # the anion is the minority there
    # primary amine, typical pKa 10.62 (methylamine)
    assert _flagged("CCCN", 7.4)
    assert not check_protonation("CCCN", 12.5)
    assert _flagged("CCC[NH3+]", 12.5)
    assert not check_protonation("CCC[NH3+]", 7.4)


def test_f550_warning_names_the_real_ph_and_the_pka_source(caplog):
    with caplog.at_level("WARNING"):
        report_protonation("CCCN", 5.0, 0)
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "pH 5.0" in msg and "pH 7.4" not in msg
    assert "10.62" in msg and "Hall" in msg
    assert "--no-check-protonation" in msg


def test_f550_near_the_pka_both_states_are_populated():
    # acetic acid at pH 4.5: |pH - pKa| = 0.26 -> neither form is "wrong"
    for smi in ("CC(=O)O", "CC(=O)[O-]"):
        found = check_protonation(smi, 4.5)
        assert found and all(f.mixed for f in found), smi
        assert "both" in found[0].advice
    # methylphosphonic acid, pKa2 7.1, at pH 7.4
    assert _mixed("CP(=O)(O)[O-]", 7.4)
    assert _mixed("CP(=O)([O-])[O-]", 7.4)


def test_f550_phosphate_monoester_goes_to_the_predominant_form():
    # methyl phosphate pKa 1.54 / 6.31: at pH 7.4 the dianion is the majority
    found = _flagged("COP(=O)(O)O", 7.4)
    assert found and "dianion" in found[0].advice
    assert not check_protonation("COP(=O)([O-])[O-]", 7.4)
    # at pH 4 the monoanion is the majority, also more than 1 unit from both pKa
    assert not check_protonation("COP(=O)(O)[O-]", 4.0)
    assert _flagged("COP(=O)([O-])[O-]", 4.0)


def test_f550_guanidine_uses_its_own_pka():
    found = _flagged("NC(=N)N", 7.4)
    assert found and "13.6" in found[0].advice
    assert not check_protonation("NC(=[NH2+])N", 7.4)
    # acylguanidines are much weaker bases: no guanidine pKa is applied
    assert not check_protonation("CC(=O)NC(=N)N", 7.4)


def test_f550_inorganic_phosphate_is_still_checked():
    # HEAD flagged neutral H3PO4; the monoester SMARTS alone would lose it
    found = _flagged("OP(=O)(O)O", 7.4)
    assert found and "phosphate" in found[0].advice
    assert not check_protonation("OP(=O)([O-])[O-]", 9.8)   # 6.82 / 12.5


def test_f550_sulfonic_model_is_not_applied_to_sulfates_or_sulfamic():
    assert _flagged("CS(=O)(=O)O", 7.4)
    assert not check_protonation("COS(=O)(=O)O", 1.0)
    assert not check_protonation("NS(=O)(=O)O", 1.0)


def test_f550_mixed_only_does_not_say_fix_it(caplog):
    with caplog.at_level("WARNING"):
        report_protonation("CC(=O)O", 4.5, 0)
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "both forms are populated" in msg and "fix it NOW" not in msg


def test_f550_every_group_has_a_pka_and_a_source():
    for g in IONISABLE_GROUPS:
        assert len(g.pkas) == len(g.forms) - 1 >= 1, g.name
        assert list(g.pkas) == sorted(g.pkas), g.name
        assert g.source and any(ch.isdigit() for ch in g.source), g.name
