"""F882: `--curvature`/`--curv_radius` are broken in packmol-memgen 2026.3.25.

Its geometry report formats a float with a string code

    logger.info(f" Membrane curvature          (1/A)= {self.curvature:<9s} ")

so any value dies with `ValueError: Unknown format code 's' for object of
type 'float'` before the `packmol.inp` is written. It is a bug of the binary
(AmberTools 26), not of molechestra; `--xygauss` escapes it because that branch
formats with `%s` over the strings argparse left.

As with F396 (`--lipnum` without numpy), the installed `main.py` is read with
AST, never imported or run, and the guard only blocks when both halves of the
defect are there, so an installation fixed upstream is let through.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from molechestra import membrane
from molechestra.errors import PreflightError

#: the line as it is in the installed 2026.3.25 (main.py:1366, md5
#: 21a171c7e2c7ecdb6e600aff344800cb), copied verbatim
BROKEN_LINE = (
    '        logger.info(f" Membrane curvature          (1/A)= '
    '{self.curvature:<9s} ")')

#: the argparse declaration that makes it a float (main.py:132)
ARGPARSE_FLOAT = (
    '    parser.add_argument("--curvature", type=float, default=None,\n'
    '                        help="set the curvature of the membrane patch.")')


def _module(tmp_path, body, name="main.py", argparse_line=ARGPARSE_FLOAT):
    src = ("import logging\n"
           "logger = logging.getLogger()\n\n"
           "def _args(parser):\n"
           f"{argparse_line}\n\n"
           "def _process_proteins_and_geometry(self):\n"
           f"{body}\n")
    path = tmp_path / name
    path.write_text(src, encoding="utf-8")
    return path


def test_f882_it_detects_that_curvature_is_broken(tmp_path):
    broken = _module(tmp_path, BROKEN_LINE)
    ok, why = membrane.curvature_supported(module_file=broken)
    assert not ok
    # it names the defect, the file and the line the traceback names
    assert "Unknown format code 's'" in why
    lines = broken.read_text(encoding="utf-8").splitlines()
    n = lines.index(BROKEN_LINE) + 1
    assert f"main.py:{n}" in why, why


def test_f882_an_installation_fixed_upstream_is_let_through(tmp_path):
    # (a) the `s` taken off the format spec: a float formats fine
    fixed = _module(tmp_path, BROKEN_LINE.replace(":<9s}", ":<9}"),
                    name="main_spec.py")
    assert membrane.curvature_supported(module_file=fixed)[0]

    # (b) the value turned into a string before formatting
    wrapped = _module(
        tmp_path,
        BROKEN_LINE.replace("{self.curvature:<9s}", "{str(self.curvature):<9s}"),
        name="main_str.py")
    assert membrane.curvature_supported(module_file=wrapped)[0]

    # (c) argparse no longer makes it a float: the `s` code is then no defect
    as_text = _module(tmp_path, BROKEN_LINE, name="main_text.py",
                      argparse_line=ARGPARSE_FLOAT.replace("type=float",
                                                           "type=str"))
    assert membrane.curvature_supported(module_file=as_text)[0]

    # (d) a module that never formats a curvature
    plain = _module(tmp_path, '        logger.info(" flat ")',
                    name="main_plain.py")
    assert membrane.curvature_supported(module_file=plain)[0]


def test_f882_a_missing_or_unreadable_module_does_not_block(tmp_path):
    assert membrane.curvature_supported(module_file=tmp_path / "nope.py")[0]
    bad = tmp_path / "broken_syntax.py"
    bad.write_text("def f(:\n", encoding="utf-8")
    assert membrane.curvature_supported(module_file=bad)[0]


def test_f882_curvature_aborts_before_packing(tmp_path, monkeypatch):
    broken = _module(tmp_path, BROKEN_LINE)
    monkeypatch.setattr(membrane, "_memgen_main_file", lambda: broken)

    for dest in ("membrane_curvature", "membrane_curv_radius"):
        a = SimpleNamespace(membrane="POPC", membrane_ratio="1",
                            water="tip3p", **{dest: 0.01})
        with pytest.raises(PreflightError) as e:
            membrane.check_options(a)
        msg = str(e.value)
        assert "--" + dest.replace("_", "-") in msg
        # the bug is named as the binary's, the way out and the patch are given
        assert "not of molechestra" in msg
        assert membrane.CURVED_FLAG_OK in msg
        assert "patch" in msg


def test_f882_without_curvature_nothing_is_blocked(tmp_path, monkeypatch):
    """The defect is only on that path: a flat bilayer goes through."""
    broken = _module(tmp_path, BROKEN_LINE)
    monkeypatch.setattr(membrane, "_memgen_main_file", lambda: broken)
    membrane.check_options(SimpleNamespace(membrane="POPC",
                                           membrane_ratio="1", water="tip3p"))


def test_f882_a_fixed_installation_lets_curvature_through(tmp_path,
                                                          monkeypatch):
    """If upstream fixes it, molechestra stops standing in the way."""
    fixed = _module(tmp_path, BROKEN_LINE.replace(":<9s}", ":<9}"))
    monkeypatch.setattr(membrane, "_memgen_main_file", lambda: fixed)
    membrane.check_options(SimpleNamespace(membrane="POPC",
                                           membrane_ratio="1", water="tip3p",
                                           membrane_curvature=0.01))
