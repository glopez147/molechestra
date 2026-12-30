"""F492: texts about seeds that said more than what was verified, or no
longer true since F485.

* "pmemd uses abs(ig)" generalised to pmemd what was read only in the CPU
  generator (RANMAR, src/pmemd/src/random.F90); pmemd.cuda seeds cuRAND
  (gpu_amrset_) and nobody checked what it does with a negative ig. The
  refusal of negative seeds stands on ig=-1 = seed from the clock, which IS
  verified (mdin_ctrl_dat.F90).
* MANUAL/PROJECT: "the segment seed (base + 100000 x segment)": with
  --seeds it is the value given, with no shift (continue_md._seeds).
* md.in.tmpl: "[ig is replaced per replica by run_replicas.sh]": since F485
  it is per replica AND chunk, and continue.sh does it too.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from test_f470_continue import _md_inputs

from molechestra.errors import PreflightError

ROOT = Path(__file__).resolve().parents[1]


def _read(name: str) -> str | None:
    """The file's text, or None when it is not in this checkout.

    The Spanish documents (``*_ES.md``) stay in the private repository: the
    public one does not ship them (decision of 2026-12-09). A text that is not
    here cannot contradict anything, so the audit skips it instead of failing;
    what IS here is still audited. If every name of a check is missing, the
    check skips loudly rather than passing on an empty loop.
    """
    path = ROOT / name
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def _texts(names: tuple[str, ...]) -> list[tuple[str, str]]:
    found = [(n, _read(n)) for n in names]
    present = [(n, t) for n, t in found if t is not None]
    if not present:
        pytest.skip(f"none of {names} is in this checkout")
    return present


def test_f492_no_text_claims_pmemd_uses_abs_ig():
    for name, text in _texts(("MANUAL.md", "MANUAL_ES.md", "molechestra/s11_mdinputs.py")):
        assert "pmemd uses abs(ig)" not in text, name
        assert "pmemd usa `abs(ig)`" not in text, name
        assert "pmemd uses `abs(ig)`" not in text, name


def test_f492_the_negative_seed_message_rests_on_the_clock_seed(tmp_path):
    with pytest.raises(PreflightError) as e:
        _md_inputs(tmp_path, prod_ns=10.0, seeds="-1 5")
    msg = str(e.value)
    assert "clock" in msg
    assert "pmemd uses abs(ig)" not in msg


def test_f492_the_segment_seed_text_mentions_seeds_override():
    """Wherever 'base + 100000' is written, --seeds is said to win."""
    for name, text in _texts(("MANUAL.md", "MANUAL_ES.md", "PROJECT.md")):
        for m in re.finditer(r"\+ 100000", text):
            window = text[m.start():m.start() + 300]
            assert "--seeds" in window, (name, window)


def test_f492_md_in_header_says_per_chunk(tmp_path):
    first = (ROOT / "molechestra" / "templates" / "md.in.tmpl").read_text(
        encoding="utf-8").splitlines()[0]
    assert "per replica by run_replicas.sh]" not in first
    assert "chunk" in first
    _md_inputs(tmp_path, prod_ns=10.0)
    assert "chunk" in (tmp_path / "md.in").read_text().splitlines()[0]
