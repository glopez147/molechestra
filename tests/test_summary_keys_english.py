"""F281: the keys of summary.json were still Spanish after the translation.

New analyses write English keys; a summary.json from an earlier run (fixture
`tests/fixtures/summary_es_legacy.json`, Spanish keys) still has to be read by
the report, `methods` and anything else that re-reads it, through the single
old -> new table of `molechestra/analysis/legacy_keys.py`.
"""
import copy
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "summary_es_legacy.json"


def _all_program_keys(obj, parent=None, grandparent=None, out=None):
    """Every key that is NOT a data label (same rule as legacy_keys)."""
    from molechestra.analysis.legacy_keys import is_label_container
    out = set() if out is None else out
    if isinstance(obj, list):
        for x in obj:
            _all_program_keys(x, parent, grandparent, out)
    elif isinstance(obj, dict):
        labels = is_label_container(parent, grandparent)
        for k, v in obj.items():
            if not labels:
                out.add(k)
            _all_program_keys(v, k, parent, out)
    return out


def _all_labels(conv):
    labels = set(conv.get("across_replicas", {})) | set(
        conv.get("per_observable", {}))
    for obs in conv.get("within_replica", {}).values():
        labels |= set(obs)
    return labels


# --------------------------------------------------------------------------- #
# an OLD summary.json is still read                                           #
# --------------------------------------------------------------------------- #
def test_old_summary_is_read_with_the_current_keys_f281():
    from molechestra.analysis.legacy_keys import KEYS, load_summary

    s = load_summary(FIXTURE)
    keys = _all_program_keys(s)
    left = sorted(keys & set(KEYS))
    assert not left, f"Spanish keys that survived: {left}"

    r1 = s["replicas"]["rep1"]
    # same numbers, new names
    assert r1["rmsd_bb"]["bb"]["mean"] == 1.234
    assert r1["rmsd_bb"]["bb"]["median"] == 1.22
    assert r1["rmsd_site"]["ligando_sitio"]["mean"] == 0.8
    assert r1["rmsd_complex"]["complejo"]["mean"] == 1.8
    assert r1["rmsf_most_mobile"][0] == {"residue": 120, "rmsf": 3.1}
    assert r1["nac"]["media"]["angle_range"] == [150.0, 180.0]
    assert r1["nac"]["media"]["face_ratio"] == 2.88
    assert r1["contacts"][0]["ligand_residue"] == "LIG302"
    assert r1["natcont"]["pairs"][0]["retention"] == 0.42
    assert r1["hbonds"]["lig_acceptor"][0]["occupancy_pct"] == 94.0
    assert s["pca"]["modes"][1]["pct_cumulative"] == 29.4
    assert s["clusters_lig"][0]["fraction"] == 0.7
    assert s["natcontacts"]["ref_first_frame"] is False
    mg = s["mmgbsa"]
    assert mg["ligand"] == ":302" and mg["receptor_others"] == {
        "cofactor": ":301"}
    assert mg["replicas"]["rep1"]["components"]["DELTA TOTAL"]["mean"] == -41.3
    assert mg["replicas"]["rep1"]["per_frame"]["n_effective"] == 10.4
    assert mg["across_replicas"]["ci95_t"] == [-56.5, -23.5]

    conv = s["convergence"]
    assert set(conv["across_replicas"]) == {
        "bb (mean, A)", "mean RMSF (A)", "media (mean, A)",
        "media (% < threshold)", "native contacts Q (mean)", "media (% NAC)",
        "media (% angle ok)"}
    assert set(conv["within_replica"]["rep1"]) == {
        "bb", "native contacts Q", "media (% NAC)"}
    po = conv["per_observable"]["bb (mean, A)"]
    assert po["g_per_replica"] == {"rep1": 19.75, "rep2": 44.4}
    assert po["n_effective_total"] == 36.6
    assert conv["per_observable"]["native contacts Q (mean)"][
        "no_plateau"] == ["rep1"]
    assert set(conv["method"]) == {"within_replica", "g", "n_effective",
                                   "across_replicas"}


def test_user_and_cpptraj_labels_are_not_translated_f281():
    """A pair the user called 'media' and the cpptraj data sets ('ligando',
    'sitio') are data, not keys of the program."""
    from molechestra.analysis.legacy_keys import load_summary

    s = load_summary(FIXTURE)
    r1 = s["replicas"]["rep1"]
    assert set(r1["dist"]) == {"media"}
    assert set(r1["nac"]) == {"media"}
    assert set(r1["rmsd_lig"]) == {"ligando"}
    assert set(r1["rmsd_site"]) == {"sitio", "ligando_sitio"}


def test_modernising_is_idempotent_and_leaves_the_numbers_alone_f281():
    from molechestra.analysis.legacy_keys import modernise_summary

    old = json.loads(FIXTURE.read_text(encoding="utf-8"))
    once = modernise_summary(copy.deepcopy(old))
    assert modernise_summary(copy.deepcopy(once)) == once

    def numbers(o):
        if isinstance(o, dict):
            return sorted((n for v in o.values() for n in numbers(v)),
                          key=repr)
        if isinstance(o, list):
            return sorted((n for v in o for n in numbers(v)), key=repr)
        return [o] if isinstance(o, (int, float)) else []
    assert numbers(once) == numbers(old)


def test_report_markdown_of_an_old_summary_f281(tmp_path):
    from molechestra.analysis.legacy_keys import load_summary
    from molechestra.analysis.report import _markdown

    s = load_summary(FIXTURE)
    md = _markdown(SimpleNamespace(nac_cutoff=4.0), s)
    assert "| rep1 | bb | 1.234 | 0.1 |" in md
    assert "| rep1 | media | 3.7 | 0.3 | 3.0 | 4.6 | 81.2 |" in md
    assert "| rep1 | 0.77 | 3.1 | 120 (3.1) |" in md
    assert "TYR10@OH -> LIG302@O1 (94.0 %, 2.71 A)" in md
    assert "| PC2 | 4.2 | 8.4 | 29.4 |" in md
    assert "| bb (mean, A) | 1.284 |" in md
    assert "-40.00 ± 1.30 kcal/mol" in md
    assert "| rep1 | media | 81.2 | 45.0 | **40.4** | 40.8 |" in md


def test_methods_reads_an_old_summary_like_a_new_one_f281(tmp_path):
    """The Methods text of an old summary.json and of the same summary with the
    current keys is the same."""
    from molechestra.analysis.legacy_keys import modernise_summary
    from molechestra.methods import Data, _text

    old_dir = tmp_path / "old"
    (old_dir / "analysis").mkdir(parents=True)
    shutil.copy(FIXTURE, old_dir / "analysis" / "summary.json")
    new_dir = tmp_path / "new"
    (new_dir / "analysis").mkdir(parents=True)
    (new_dir / "analysis" / "summary.json").write_text(json.dumps(
        modernise_summary(json.loads(FIXTURE.read_text(encoding="utf-8")))),
        encoding="utf-8")

    state = {"stages": {"analyze": {}}}
    old_text, old_cit = _text(Data(old_dir, state), "en")
    new_text, new_cit = _text(Data(new_dir, state), "en")
    assert old_text == new_text and old_cit == new_cit
    joined = " ".join(new_text)
    # the paragraphs that come from the summary are there
    assert "between 150 and 180 degrees" in joined
    assert "independent samples n/g" in joined
    assert "native contacts Q (mean)" in joined      # its no_plateau


def test_old_mmgbsa_params_json_is_read_f281(tmp_path):
    from molechestra.analysis.legacy_keys import modernise_mmgbsa_params

    p = modernise_mmgbsa_params({"igb": 2, "ligando": ":302",
                                 "receptor_otros": {"cofactor": ":301"}})
    assert p == {"igb": 2, "ligand": ":302",
                 "receptor_others": {"cofactor": ":301"}}


# --------------------------------------------------------------------------- #
# a NEW summary.json comes out in English                                     #
# --------------------------------------------------------------------------- #
def test_new_summary_json_is_written_in_english_f281(tmp_path):
    from test_convergence import _fake_cfg

    from molechestra.analysis.legacy_keys import (
        KEYS, LABEL_SUFFIXES, LABELS, load_summary)
    from molechestra.analysis.report import _summarize

    cfg = _fake_cfg(tmp_path)
    _summarize(cfg, ["rmsd", "dist", "pca"])
    raw = json.loads((cfg.outdir / "summary.json").read_text(encoding="utf-8"))

    left = sorted(_all_program_keys(raw) & set(KEYS))
    assert not left, f"Spanish keys written by the current code: {left}"
    labels = _all_labels(raw["convergence"])
    assert labels, "the synthetic run must produce convergence labels"
    for lab in labels:
        assert lab not in LABELS
        assert not any(lab.endswith(old) for old, _ in LABEL_SUFFIXES), lab
    assert "bb (mean, A)" in raw["convergence"]["across_replicas"]
    assert "bb (mean, A)" in raw["convergence"]["per_observable"]
    # g of the per-observable table still comes from the series 'bb'
    assert raw["convergence"]["per_observable"]["bb (mean, A)"][
        "g_per_replica"]
    # and a current summary goes through the reader unchanged
    assert load_summary(cfg.outdir / "summary.json") == raw


def test_new_mmgbsa_gamd_and_natcontacts_blocks_are_english_f281():
    pytest.importorskip("numpy")             # gamd_rw.diagnostics
    from molechestra import mmgbsa
    from molechestra.analysis.gamd_rw import diagnostics
    from molechestra.analysis.legacy_keys import KEYS
    from molechestra.analysis.summary import _stats, nac_fractions

    final = ("Differences (Complex - Receptor - Ligand):\n"
             "Energy Component            Average              Std. Dev.   "
             "Std. Err. of Mean\n"
             "-------------------------------------------------------------\n"
             "VDWAALS                    -40.0000                3.0000"
             "              0.1000\n"
             "DELTA TOTAL                -30.0000                3.0000"
             "              0.1000\n")
    comp = mmgbsa.parse_final(final)
    assert comp, "parse_final read nothing from the synthetic table"
    keys = {k for v in comp.values() for k in v}
    keys |= set(_stats([1.0, 2.0, 3.0]))
    keys |= set(nac_fractions([3.0, 5.0], [160.0, 100.0], [1.0, -1.0], 4.0,
                              (150.0, 180.0)))
    keys |= set(diagnostics([0.1 * i for i in range(200)], 300.0))
    assert not keys & set(KEYS), sorted(keys & set(KEYS))
