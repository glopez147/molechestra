"""F560: the salt checks of `validate` used two thresholds without a source.

* a soft check `abs(achieved - requested) > 10.0` mM, present since the first
  commit under git (3531184, 2026-10-09) and documented nowhere;
* the F236 warning, `SALT_TOLERANCE = 0.05`, declared in the code as "chosen
  by us".

Neither is needed: on the normal path the salt is placed by a rule,
N = round(salt_mM * W / 55500) pairs over the W waters of pass 1, and each
pair REPLACES two waters, so the validated box has n_wat = W - 2N. Whether the
salt achieved is the one the rule gives is an integer comparison:

    pairs == round(salt_mM * (n_wat + 2 * pairs) / 55500)

The difference between achieved and requested that this leaves is the
resolution of one pair in that box (55500 / n_wat mM) plus the waters the
ions replaced: it is derived from the rule, not chosen.
"""
from __future__ import annotations

import inspect

from molechestra import s10_validate as v


def test_f560_no_absolute_10mM_threshold_left():
    src = inspect.getsource(v)
    assert "> 10.0" not in src
    assert "far from the one asked" not in src


def test_f560_no_chosen_relative_tolerance_left():
    assert not hasattr(v, "SALT_TOLERANCE")


def test_f560_low_salt_small_box_is_integer_resolution():
    # 20 mM over W = 3000 waters of pass 1: N = round(1.08) = 1 pair, 2998
    # waters left -> 18.51 mM (-7.4 %). It is what the rule gives; the old
    # 5 % tolerance warned about it.
    assert v.salt_warning_text(1, 2998, 20.0) is None


def test_f560_high_salt_small_box_is_integer_resolution():
    # 1000 mM over W = 2000: N = round(36.04) = 36, 1928 waters left ->
    # 1036.3 mM (+36 mM). The old 10 mM check warned about it.
    assert round(v.salt_concentration(36, 36, 1928), 1) == 1036.3
    assert v.salt_warning_text(36, 1928, 1000.0) is None


def test_f560_documented_runs_do_not_warn():
    # PROJECT.md (case B, apo): 25143 waters, 79 Na+ / 68 Cl-, 150.10 mM
    assert v.salt_warning_text(68, 25143, 150.0) is None
    # tests/test_protonation_salt.py: 30 pairs over 10996 waters, 151.4 mM
    assert v.salt_warning_text(30, 10996, 150.0) is None


def test_f560_one_pair_off_the_rule_warns():
    # 69 pairs where the rule gives 68: only +1.5 %, but it is not what
    # tleap was told to place
    assert v.salt_warning_text(69, 25141, 150.0) is not None


def test_f560_membrane_cases_still_warn_with_both_numbers():
    # packmol-memgen counts over the volume of the water layers
    for pairs, n_wat in ((4, 11425), (23, 10000)):
        achieved = v.salt_concentration(pairs, pairs, n_wat)
        text = v.salt_warning_text(pairs, n_wat, 150.0)
        assert text is not None
        assert f"{achieved:.2f}" in text and "150.0" in text


def test_f560_no_salt_at_all_warns_when_salt_was_asked_for():
    # 100 waters at 150 mM: the rule gives 0 pairs, but the system has NO
    # background salt and that has to be said again at validate
    assert v.salt_warning_text(0, 100, 150.0) is not None


def test_f560_warning_gives_the_resolution_of_one_pair():
    text = v.salt_warning_text(23, 10000, 150.0)
    assert "5.55 mM" in text          # 55500 / 10000


def test_f560_no_pair_fits_has_its_own_text():
    # review: "0 pairs where the rule gives 0" plus the membrane explanation
    # was confusing; it is a box too small for one pair
    text = v.salt_warning_text(0, 100, 150.0)
    assert "packmol" not in text
    assert "neutralised" in text and "WITHOUT background salt" in text


def test_f560_membrane_explanation_only_with_membrane():
    assert "packmol" not in v.salt_warning_text(69, 25141, 150.0)
    assert "packmol" in v.salt_warning_text(23, 10000, 150.0, membrane=True)
