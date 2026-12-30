"""F701: the advice after an overlapping packing told to compensate the
dilution of --membrane-lip-offset F with --membrane-count scaled by F^2.

With explicit counts packmol-memgen (AmberTools 26, main.py, `--lipnum`
branch of `_build_packmol_input`) sizes the x/y side as
sqrt(sum N * APL of memgen.parm) and still places the lipids on F times that
side: scaling the counts by F^2 scales the side by F and the area per lipid
stays F^2 times larger. Read in the code on the GPU station and seen in the packed
sys_sa_lo12 (--lipnum 106:27//59:30:30, --lip_offset 1.2): side 87.26 A
(sqrt(106*67 + 27*19)), lipids in +-52.36 A (= 43.63 * 1.2), water in
+-43.63 A.
"""
from molechestra import cli, membrane


def _texts():
    return (membrane.lip_offset_advice(None),
            membrane.lip_offset_advice(1.2, nloop=200))


def test_f701_advice_does_not_promise_count_scaling():
    for msg in _texts():
        assert "scaled by F^2" not in msg
        assert "compensate it: give the lipids" not in msg


def test_f701_advice_says_explicit_counts_size_the_box():
    for msg in _texts():
        assert "DILUTES" in msg
        assert "--membrane-count" in msg
        assert "sqrt" in msg and "F701" in msg


def test_f701_cli_help_does_not_promise_compensation():
    parser = cli.build_parser()
    helps = [a.help or "" for sp in parser._subparsers._group_actions
             for sub in sp.choices.values() for a in sub._actions
             if "--membrane-lip-offset" in a.option_strings]
    assert helps, "no subcommand exposes --membrane-lip-offset"
    for h in helps:
        assert "compensate with --membrane-count" not in h
        assert "F701" in h
