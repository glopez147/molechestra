"""F871: one `sha256` of a file for the whole package (`shell.file_sha256`).

`continue_md._sha256`, `loops.file_sha256` and `bundle._sha256` were the same
eight lines three times: open in binary, read in 1 MiB blocks, `hexdigest()`.

The point of these tests is not that the three agreed - they did. It is the
opposite risk: the package deliberately records SEVERAL different hashes of a
file, and they must not be merged into one. `state._sha256` hashes only the
first 8 MB and truncates to 16 hex characters, and that truncated value is
written into every `state.json` ever produced: turning it into the full digest
would invalidate the `--skip-existing` of every directory on disk. `bundle`
imports BOTH on purpose (`_state_hash`).
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from molechestra import bundle, continue_md, loops, state  # noqa: E402
from molechestra.shell import file_sha256  # noqa: E402

#: the modules that may define their own whole-file sha256 helper
CHUNKED_OWNER = "shell.py"


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def test_f871_file_sha256_is_the_sha256_of_the_bytes(tmp_path):
    f = _write(tmp_path / "x.pdb", b"ATOM  \nHETATM\n" * 37)
    assert file_sha256(f) == hashlib.sha256(f.read_bytes()).hexdigest()
    assert len(file_sha256(f)) == 64


def test_f871_file_sha256_reads_in_blocks_and_still_agrees(tmp_path):
    """Over 1 MiB: more than one turn of the read loop. A block size that
    does not divide the file is the case that breaks a hand-rolled loop."""
    data = bytes(range(256)) * 9000 + b"tail"          # ~2.3 MB, not a round
    f = _write(tmp_path / "big.prmtop", data)
    assert f.stat().st_size > (1 << 20)
    assert file_sha256(f) == hashlib.sha256(data).hexdigest()


def test_f871_an_empty_file_hashes_to_the_empty_digest(tmp_path):
    f = _write(tmp_path / "empty", b"")
    assert file_sha256(f) == hashlib.sha256(b"").hexdigest()


def test_f871_a_string_path_works_too(tmp_path):
    """`continue_md` and `bundle` passed `Path`, `loops` sometimes a str."""
    f = _write(tmp_path / "s.pdb", b"hello")
    assert file_sha256(str(f)) == file_sha256(f)


def test_f871_the_three_call_sites_are_the_same_function():
    """Not "they agree": they ARE the one function."""
    assert continue_md.file_sha256 is file_sha256
    assert loops.file_sha256 is file_sha256
    assert bundle.file_sha256 is file_sha256


def test_f871_loops_keeps_the_name_it_published():
    """`loops.file_sha256` is the name the reuse key and the provenance of a
    modelled loop were written with; it keeps working."""
    assert loops.file_sha256 is file_sha256


def test_f871_the_state_hash_is_a_different_hash_and_stays_different(tmp_path):
    """NOT a duplicate: 16 hex characters and only the first `limit` bytes.
    Every `state.json` on disk carries values of THIS function."""
    f = _write(tmp_path / "z.pdb", b"ATOM\n" * 1000)
    assert len(state._sha256(f)) == 16
    assert state._sha256(f) != file_sha256(f)
    assert file_sha256(f).startswith(state._sha256(f))

    # the cap on bytes: two files that differ only after `limit` hash the same
    head = b"A" * 64
    a = _write(tmp_path / "a.bin", head + b"1")
    b = _write(tmp_path / "b.bin", head + b"2")
    assert state._sha256(a, limit=64) == state._sha256(b, limit=64)
    assert file_sha256(a) != file_sha256(b)


def test_f871_the_chunked_sha256_is_written_once():
    """A fourth copy of the read loop must not appear quietly.

    The match is the sha256 AND the block loop together: `dockengines` has
    the same loop around an **md5** (the identity of the docking binary),
    which is another hash and not this one, and `restart` reads a 1 MiB
    header that hashes nothing."""
    found = []
    for p in sorted((ROOT / "molechestra").glob("*.py")):
        src = p.read_text(encoding="utf-8")
        if "hashlib.sha256" in src and "read(1 << 20)" in src:
            found.append(p.name)
    assert found == [CHUNKED_OWNER], (
        "the block-by-block sha256 of a file is written in " + ", ".join(found)
        + "; there is one, `shell.file_sha256`.")


def test_f871_the_three_modules_no_longer_hash_on_their_own():
    for name in ("bundle", "continue_md", "loops"):
        src = (ROOT / "molechestra" / f"{name}.py").read_text(encoding="utf-8")
        assert "hashlib.sha256" not in src, name
        assert "file_sha256" in src, name
