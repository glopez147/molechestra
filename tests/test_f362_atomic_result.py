"""F362: the QM worker wrote its `_res.json` without an atomic replace.

If the process dies during that write (the SIGTERM of F360, Ctrl-C, an OOM), a
truncated `ref_res.json` is left behind and, on resume, `mcpb.scf_reference`
does `json.loads` and a raw JSONDecodeError comes out instead of a StageError.
A result that cost hours of QM looks like a corrupt file.

The fix is the usual one: write to a temporary file in the same directory and
`os.replace`, which is atomic on POSIX and on Windows.
"""
from __future__ import annotations

import json

import pytest


def test_f362_the_result_is_written_atomically(tmp_path, monkeypatch):
    """A crash in the middle of the write must leave NO half-written result:
    either the previous one or nothing."""
    from molechestra import mcpb_worker

    out = tmp_path / "ref_res.json"
    out.write_text('{"previous": true}', encoding="utf-8")

    real_replace = mcpb_worker.os.replace

    def die_before_replace(src, dst):
        raise KeyboardInterrupt("killed just before the replace")

    monkeypatch.setattr(mcpb_worker.os, "replace", die_before_replace)
    with pytest.raises(KeyboardInterrupt):
        mcpb_worker.write_result(out, {"new": [1, 2, 3]})

    # the old file is intact: nothing was truncated
    assert json.loads(out.read_text(encoding="utf-8")) == {"previous": True}

    # and with the replace in place the new result lands whole
    monkeypatch.setattr(mcpb_worker.os, "replace", real_replace)
    mcpb_worker.write_result(out, {"new": [1, 2, 3]})
    assert json.loads(out.read_text(encoding="utf-8")) == {"new": [1, 2, 3]}


def test_f362_no_temporary_file_is_left_behind(tmp_path):
    from molechestra import mcpb_worker

    out = tmp_path / "grads0_res.json"
    mcpb_worker.write_result(out, {"ok": 1})
    assert [p.name for p in tmp_path.iterdir()] == ["grads0_res.json"]


def test_f362_the_temporary_goes_in_the_same_directory(tmp_path, monkeypatch):
    """os.replace is only atomic within a filesystem: the temporary cannot go
    to /tmp."""
    from molechestra import mcpb_worker

    seen = {}
    real_replace = mcpb_worker.os.replace

    def spy(src, dst):
        seen["src"] = str(src)
        return real_replace(src, dst)

    monkeypatch.setattr(mcpb_worker.os, "replace", spy)
    out = tmp_path / "sub" / "esp_res.json"
    out.parent.mkdir()
    mcpb_worker.write_result(out, {"ok": 1})
    assert str(tmp_path / "sub") in seen["src"]


def test_f362_a_truncated_result_is_a_stage_error(tmp_path):
    """The other half: whoever reads it has to say what happened, not let a
    JSONDecodeError escape."""
    from molechestra import mcpb
    from molechestra.errors import StageError

    bad = tmp_path / "ref_res.json"
    bad.write_text('{"energia": -123.4, "orb', encoding="utf-8")
    with pytest.raises(StageError, match="ref_res.json"):
        mcpb.read_result(bad)


def test_f362_a_whole_result_is_read(tmp_path):
    from molechestra import mcpb

    good = tmp_path / "esp_res.json"
    good.write_text(json.dumps({"energia": -1.0, "esp": [1, 2]}),
                    encoding="utf-8")
    assert mcpb.read_result(good) == {"energia": -1.0, "esp": [1, 2]}
