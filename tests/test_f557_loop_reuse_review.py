"""F557-F559: the scientific review of the loop reuse (F555/F556).

F557: reusing the loop skipped the early abort on long internal gaps, because
--chains is not part of the reuse key: a run with --chains B (chain A with a
15-residue gap, ignored) followed by --chains A in the same work dir reused
the model and only tleap stopped the gap, after docking.
F558: 'methods' said only "rebuilt with PDBFixer"; the loop is ONE model,
refined, chosen by energy among seeded attempts, kept and reused.
F559: the reuse warning did not say when the model was made with another
PDBFixer/OpenMM or another thread count than the current stack.
"""

from __future__ import annotations

import logging
import types

import pytest

from molechestra import loops
from molechestra.errors import PreflightError
from molechestra.paths import Paths

CRYSTAL = "ATOM      1  N   ALA A  31       0.000   0.000   0.000  1.00  0.00           N\n"


def _ctx(tmp_path, **kw):
    args = types.SimpleNamespace(on_gaps="model", max_gap=None, chains=None,
                                 remodel_loops=False)
    for k, v in kw.items():
        setattr(args, k, v)
    return types.SimpleNamespace(args=args, paths=Paths(tmp_path),
                                 work=tmp_path)


@pytest.fixture
def modeller_with_a_long_gap_in_a(monkeypatch):
    """Chain B gets a short loop modelled; chain A has a 15-residue internal
    gap that is not modelled. Like the real one, it aborts only when A is
    among the chains asked for."""
    calls = []

    def fake(input_pdb, output_pdb, max_len=10, attempts=8, chains=None,
             seed=None):
        calls.append(chains)
        open_gaps = [["A", "HIS292", 15]]
        loops.abort_on_open_gaps(open_gaps, max_len, chains)
        output_pdb.write_text("ATOM model\n", encoding="utf-8")
        return {"modelados": [[[1, 40], 5]],
                "descartados": [["more than 10 residues", [0, 2], 15]],
                "open_gaps": open_gaps, "n_residuos": 5,
                "qc": {"intentos": [], "elegido": 1}, "seed": seed}

    monkeypatch.setattr(loops, "model_missing_loops", fake)
    return calls


def _separate_once(ctx):
    from molechestra.s01_separate import _model_loops_if_asked
    ctx.paths.full_pdb.write_text(CRYSTAL, encoding="utf-8")
    return _model_loops_if_asked(ctx)


def test_f557_reuse_still_aborts_on_a_long_gap_of_the_current_chains(
        tmp_path, modeller_with_a_long_gap_in_a):
    ctx = _ctx(tmp_path, chains="B")
    _separate_once(ctx)                              # A is ignored: fine
    ctx.args.chains = "A"
    with pytest.raises(PreflightError) as e:
        _separate_once(ctx)
    assert "HIS292" in str(e.value) and "--max-gap 15" in str(e.value)
    assert len(modeller_with_a_long_gap_in_a) == 1   # it was the reuse path


def test_f557_reuse_with_the_same_chains_does_not_abort(
        tmp_path, modeller_with_a_long_gap_in_a):
    ctx = _ctx(tmp_path, chains="B")
    _separate_once(ctx)
    info = _separate_once(ctx)
    assert info["reused"] is True


def test_f557_a_provenance_without_open_gaps_remodels(
        tmp_path, modeller_with_a_long_gap_in_a, caplog):
    """A model kept before F557 records the dropped gaps by chain INDEX only:
    which chain they are in cannot be told without PDBFixer, so it is
    re-modelled (and the check runs there)."""
    import json

    ctx = _ctx(tmp_path, chains="B")
    _separate_once(ctx)
    j = ctx.paths.loops_model_json
    prov = json.loads(j.read_text(encoding="utf-8"))
    del prov["info"]["open_gaps"]
    j.write_text(json.dumps(prov), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _separate_once(ctx)
    assert len(modeller_with_a_long_gap_in_a) == 2
    assert "re-modelled" in caplog.text


def test_f557_open_gaps_names_the_chain_of_each_internal_gap():
    from types import SimpleNamespace

    chs = [SimpleNamespace(id=cid, residues=lambda rs=rs: [
        SimpleNamespace(name=n, id=str(i)) for n, i in rs])
        for cid, rs in {"A": [("ALA", 1)],
                        "B": [("ALA", 1), ("HIS", 2), ("LEU", 30)]}.items()]
    fx = SimpleNamespace(topology=SimpleNamespace(chains=lambda: chs))
    got = loops.internal_open_gaps(fx, [("N terminus", (0, 0), 5),
                                        ("more than 10 residues", (1, 2), 27)])
    assert got == [["B", "HIS2", 27]]


# --------------------------------------------------------------------------- #
# F558: methods declares the loop model                                       #
# --------------------------------------------------------------------------- #
def _methods(lang, **over):
    from molechestra.methods import Data, _text

    loop = {"n_residuos": 8, "seed": 42, "pdbfixer_seeded": True,
            "qc": {"intentos": [{"intento": i + 1, "ok": i != 1,
                                 "refinado": True} for i in range(8)],
                   "elegido": 3},
            "provenance": {"model_sha256": "ab" * 32,
                           "versions": {"pdbfixer": "1.11",
                                        "openmm": "8.2"},
                           "cpu_threads": 1}}
    loop.update(over)
    state = {"version": 1, "stages": {"separate": {
        "status": "done", "args": {"on_gaps": "model"},
        "extra": {"modeled_loops": loop}}}}
    paragraphs, _ = _text(Data(Paths(".").work, state, lang), lang)
    return " ".join(paragraphs)


def test_f558_methods_says_the_refinement_is_of_the_protein_alone():
    en = _methods("en")
    assert "protein alone" in en and "without cofactor" in en
    assert "Ile/Thr" in en and "hydrogens included" in en
    assert "side chains" in en
    assert "sin cofactor" in _methods("es")


def test_f558_methods_does_not_call_an_unrefined_model_refined():
    qc = {"intentos": [{"intento": 1, "ok": True, "refinado": False}],
          "elegido": 1}
    en = _methods("en", qc=qc)
    assert "refinement failed" in en and "lowest energy" not in en
    assert "refinado fallo" in _methods("es", qc=qc)


def test_f558_methods_does_not_claim_a_seed_pdbfixer_did_not_take():
    en = _methods("en", pdbfixer_seeded=False)
    assert "takes no seed" in en and "not reproducible" in en


def test_f558_methods_says_reused_only_when_it_was():
    assert "to be reused" in _methods("en")
    assert "reused in this preparation" in _methods("en", reused=True)


def test_f558_methods_declares_the_loop_model_and_seed():
    en = _methods("en")
    for mark in ("single model", "OpenMM", "Amber14", "L chirality",
                 "trans", "lowest energy", "8 attempts", "42 + i",
                 "loops_model.pdb", "sha256", "not sampled",
                 "same machine", "PDBFixer 1.11", "OpenMM 8.2"):
        assert mark in en, mark
    es = _methods("es")
    for mark in ("un unico modelo", "OpenMM", "Amber14", "quiralidad L",
                 "trans", "menor energia", "8 intentos", "42 + i",
                 "loops_model.pdb", "sha256", "no se muestrearon",
                 "misma maquina"):
        assert mark in es, mark


# --------------------------------------------------------------------------- #
# F559: the reuse warning says when the stack differs                         #
# --------------------------------------------------------------------------- #
def _fake_simple(monkeypatch):
    def fake(input_pdb, output_pdb, max_len=10, attempts=8, chains=None,
             seed=None):
        output_pdb.write_text("ATOM model\n", encoding="utf-8")
        return {"modelados": [[[0, 31], 8]], "descartados": [],
                "open_gaps": [], "n_residuos": 8,
                "qc": {"intentos": [], "elegido": 1}, "seed": seed}
    monkeypatch.setattr(loops, "model_missing_loops", fake)


def test_f559_reuse_warns_when_the_stack_differs(tmp_path, monkeypatch,
                                                 caplog):
    _fake_simple(monkeypatch)
    monkeypatch.setattr(loops, "_versions",
                        lambda: {"pdbfixer": "1.9", "openmm": "8.1"})
    ctx = _ctx(tmp_path)
    _separate_once(ctx)
    monkeypatch.setattr(loops, "_versions",
                        lambda: {"pdbfixer": "1.11", "openmm": "8.2"})
    monkeypatch.setattr(loops, "LOOP_CPU_THREADS", 4)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        info = _separate_once(ctx)
    assert info["reused"] is True
    reuse = [r.getMessage() for r in caplog.records if "REUSED" in r.getMessage()]
    assert reuse, caplog.text
    msg = reuse[0]
    assert "openmm 8.1" in msg and "8.2" in msg
    assert "pdbfixer 1.9" in msg and "1.11" in msg
    assert "1 CPU thread" in msg and "4" in msg


def test_f559_reuse_with_the_same_stack_does_not_mention_it(
        tmp_path, monkeypatch, caplog):
    _fake_simple(monkeypatch)
    ctx = _ctx(tmp_path)
    _separate_once(ctx)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _separate_once(ctx)
    msg = [r.getMessage() for r in caplog.records if "REUSED" in r.getMessage()][0]
    assert "different stack" not in msg


def test_f558_the_record_says_whether_pdbfixer_took_the_seed(monkeypatch):
    import sys

    class New:
        def addMissingAtoms(self, seed=None):
            pass

    class Old:
        def addMissingAtoms(self):
            pass

    for cls, want in ((New, True), (Old, False)):
        monkeypatch.setitem(sys.modules, "pdbfixer",
                            types.SimpleNamespace(PDBFixer=cls))
        assert loops._pdbfixer_takes_seed() is want
