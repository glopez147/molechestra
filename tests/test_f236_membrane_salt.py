"""F236: the achieved salt was not compared with the requested one, and with
--membrane it is not molechestra that places it.

On the normal path, `tleap` counts the waters and places the exact number of
pairs, so the achieved value lands within ~1 % of the requested one (the
project documents 149.9-151.6 mM for 150 requested: it is the replacement of
waters by ions). There the difference never mattered.

With `--membrane` the salt is placed by **packmol-memgen**, and the two tools
use different conventions: packmol-memgen computes the molarity over the
VOLUME of the water layers and molechestra computes it over the NUMBER of waters.
In the real run of 1AFO + POPC that gave **127.21 mM with 150 requested**,
15 % less, and all that happened was an INFO line. A 15 % difference in the
background salt is a number that can end up misreported in a paper.

F560 replaced the chosen 5 % tolerance by the rule of tleap itself (the pairs
are compared with round(salt_mM * waters / 55500)); see
tests/test_f560_salt_tolerance.py. The message still gives both numbers.
"""
from __future__ import annotations

from molechestra import s10_validate as v

#: the real bilayer case of 1AFO + POPC, 127.21 mM against 150: 23 pairs over
#: 10035 waters give 127.2 mM
BILAYER = (23, 10035, 150.0)


def test_bilayer_numbers():
    assert round(v.salt_concentration(23, 23, 10035), 1) == 127.2


def test_normal_path_salt_does_not_trigger_warning():
    # PROJECT.md, case B: 68 pairs over 25143 waters, 150.10 mM
    assert v.salt_warning_text(68, 25143, 150.0) is None


def test_large_difference_warns():
    assert v.salt_warning_text(*BILAYER) is not None


def test_warning_gives_BOTH_numbers():
    warning = v.salt_warning_text(*BILAYER)
    assert "127.2" in warning
    assert "150" in warning


def test_warning_says_which_number_to_report():
    warning = v.salt_warning_text(*BILAYER)
    assert "report" in warning.lower()


def test_no_requested_salt_no_comparison():
    # --salt-mM 0 means "neutralise only": there is nothing to compare
    assert v.salt_warning_text(0, 1000, 0.0) is None
    assert v.salt_warning_text(1, 1000, 0.0) is None


def test_more_salt_than_requested_also_warns():
    # 200 mM worth of pairs (72 over 19980 waters) with 150 requested
    assert v.salt_warning_text(72, 19980, 150.0) is not None
