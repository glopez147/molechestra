"""F565: with the default --membrane-lip-offset (1.0) no packmol-memgen option
measured (--pbc, --nloop 200, --short_penalty) cleared the overlaps of the
asymmetric 1AFO bilayer; offset 1.2 + nloop 200 was the only clean packing.
The default stays 1.0 (decision of 2026-12-08) and the error of the packing
check advises 1.2, with its measurement and the dilution it causes."""
import pytest

from molechestra import membrane


@pytest.mark.parametrize("used", [None, 1.0, 1.1])
def test_f565_advice_recommends_lip_offset_1_2_first(used):
    text = membrane.lip_offset_advice(used)
    first = text.split(". ")[0]
    assert "--membrane-lip-offset 1.2" in first
    assert "--membrane-nloop 200" in first
    assert "F565" in text
    # the dilution is still said, and what absorbs it
    assert "dilut" in text.lower()
    assert "F566" in text and "F567" in text
    # the diluted start is not an equilibrium one, and how to compensate it
    assert "not an equilibrium" in text and "--membrane-count" in text
    # units survive the capitalisation (str.capitalize gave '1afo', '0.61 a')
    assert "1afo" not in text and "1.997 A" in text


def test_f565_advice_quotes_that_pbc_and_nloop_did_not_clear_1_0():
    text = membrane.lip_offset_advice(None)
    assert "--membrane-pbc" in text and "--membrane-nloop" in text
    assert "26-86" in text
    # F512 also packed clean (1.5 + nloop 200): never "the only clean packing"
    assert "only clean" not in text and "F512" in text


def test_f565_advice_with_pbc_says_to_drop_it():
    # --membrane-pbc cannot go with --membrane-lip-offset
    text = membrane.lip_offset_advice(None, pbc=True, nloop=200)
    assert "without --membrane-pbc" in text


def test_f565_advice_after_1_2_does_not_repeat_it():
    text = membrane.lip_offset_advice(1.2, nloop=200)
    assert "used --membrane-lip-offset 1.2" in text
    assert "retry with --membrane-lip-offset 1.2" not in text.lower()


def test_f565_help_no_longer_says_pbc_is_unmeasured():
    from molechestra.cli import build_parser
    helps = {}
    stack = [build_parser()]
    while stack:
        p = stack.pop()
        for a in p._actions:
            if getattr(a, "help", None):
                helps.setdefault(a.dest, a.help)
            for sub in (getattr(a, "choices", None) or {}).values() \
                    if hasattr(getattr(a, "choices", None), "values") else []:
                stack.append(sub)
    assert "not measured by molechestra" not in helps["membrane_pbc"]
    assert "F565" in helps["membrane_pbc"]
    assert "F565" in helps["membrane_lip_offset"]
