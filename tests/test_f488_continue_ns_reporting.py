"""F488 and F489: how many ns each replica had, said as it is.

F488: with F474 `ns_before` can be null (a piece without its .out, or a
      segment by path) and methods wrote "{n} batches of {' + '.join(pieces)}
      ns" with the ns_added only: with one segment, "2 batches of 100 ns",
      as if the first batch had been 100 ns too.
F489: the log "each replica had X ns" and the record took the MINIMUM over
      the replicas; with replicas at different points (a supported case,
      F471) that is false for the ones ahead, and methods inherited it.

Helpers: those of test_f470_continue.py.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from test_f470_continue import (_ctx, _finished_chunks, _md_inputs,
                                _unchunked_production)


def _continue(ctx):
    from molechestra.continue_md import continue_cmd

    return continue_cmd(ctx)


def _methods(work, lang):
    """The paragraph of methods about the batches (`_continued_production`),
    built from state.json as `methods_cmd` does. Called directly so that a
    segment by path, which has no md-inputs stage, can be read too."""
    from molechestra import methods

    state = json.loads((work / "state.json").read_text(encoding="utf-8"))
    d = methods.Data(work, state, lang)
    P: list[str] = []
    methods._continued_production(d, P, lang == "es", lambda *_: None)
    return " ".join(P)


# --------------------------------------------------------------------------- #
# F488                                                                         #
# --------------------------------------------------------------------------- #
def test_f488_unknown_first_batch_is_not_written_as_the_segment(tmp_path):
    _md_inputs(tmp_path, prod_ns=100.0)
    _unchunked_production(tmp_path, 100.0, out=False)
    _continue(_ctx(tmp_path, add_ns=100.0))
    en = _methods(tmp_path, "en")
    es = _methods(tmp_path, "es")
    assert "2 batches of 100 ns" not in en
    assert "2 tandas de 100 ns" not in es
    assert "not measured" in en
    assert "no se midio" in es
    # no total is claimed either
    assert "total per replica" not in en


def test_f488_a_foreign_segment_does_not_claim_the_previous_batch(
        tmp_path, monkeypatch):
    from test_f480_continue_foreign import _foreign_tree

    _foreign_tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    _continue(_ctx(Path("seg"), add_ns=20.0, prmtop="own/SYS.prmtop",
                   rst=["own/rep1/md.004.rst"], chunk_ns=10.0))
    en = _methods(tmp_path / "seg", "en")
    assert "2 batches of 20 ns" not in en
    assert "not measured" in en


def test_f488_a_measured_first_batch_is_still_written(tmp_path):
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    _continue(_ctx(tmp_path, add_ns=100.0))
    en = _methods(tmp_path, "en")
    assert "2 batches of 100 + 100 ns" in en
    assert "The total per replica is 200 ns." in en


# --------------------------------------------------------------------------- #
# F489                                                                         #
# --------------------------------------------------------------------------- #
def _uneven(tmp_path):
    """rep1 with 10 chunks of 10 ns, rep2 with 8."""
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    for k in (9, 10):
        for ext in ("rst", "out", "nc"):
            (tmp_path / "rep2" / f"md.{k:03d}.{ext}").unlink()


def test_f489_uneven_replicas_are_reported_per_replica(tmp_path, caplog):
    _uneven(tmp_path)
    with caplog.at_level(logging.INFO, logger="molechestra"):
        seg = _continue(_ctx(tmp_path, add_ns=20.0))
    info = json.loads((seg / "CONTINUE.json").read_text())
    assert info["ns_before_by_replica"] == {"rep1": pytest.approx(100.0),
                                            "rep2": pytest.approx(80.0)}
    assert info["ns_total_by_replica"] == {"rep1": pytest.approx(120.0),
                                           "rep2": pytest.approx(100.0)}
    # no single number pretends to be every replica's
    assert info["ns_before"] is None and info["ns_total"] is None
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "each replica had 80 ns" not in msgs
    assert "rep1 100 -> 120 ns" in msgs and "rep2 80 -> 100 ns" in msgs


def test_f489_methods_gives_the_range_for_uneven_replicas(tmp_path):
    _uneven(tmp_path)
    _continue(_ctx(tmp_path, add_ns=20.0))
    en = _methods(tmp_path, "en")
    es = _methods(tmp_path, "es")
    assert "80-100 + 20 ns" in en
    assert "80-100 + 20 ns" in es
    assert "between 100 and 120 ns" in en
    assert "entre 100 y 120 ns" in es


def test_f489_even_replicas_keep_the_single_number(tmp_path):
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    seg = _continue(_ctx(tmp_path, add_ns=20.0))
    info = json.loads((seg / "CONTINUE.json").read_text())
    assert info["ns_before"] == pytest.approx(100.0)
    assert info["ns_total"] == pytest.approx(120.0)


def test_f489_a_record_older_than_f489_still_reads(tmp_path):
    """meta.continuations written before F489 has no *_by_replica: methods
    falls back to the per-replica ns of `replicas`."""
    _uneven(tmp_path)
    _continue(_ctx(tmp_path, add_ns=20.0))
    st_path = tmp_path / "state.json"
    st = json.loads(st_path.read_text())
    for h in st["meta"]["continuations"]:
        h.pop("ns_before_by_replica", None)
        h.pop("ns_total_by_replica", None)
        h["ns_before"] = 80.0          # the old min()
    st_path.write_text(json.dumps(st))
    assert "80-100 + 20 ns" in _methods(tmp_path, "en")

