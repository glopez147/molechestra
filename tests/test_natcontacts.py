"""analyze --analyses natcontacts: native contacts between residue groups.

The cpptraj 'nativecontacts' action defines as native the contacts present in
the reference structure and counts, frame by frame, how many remain (native)
and how many appeared (non-native). molechestra exposes it for one or two residue
groups chosen by the user and reports Q = native / N_native.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from molechestra.errors import PreflightError

from test_analyze import _ctx_analyze, _prmtop


def _work(tmp_path, monkeypatch, resnames=("ALA",) * 20 + ("LIG", "WAT")):
    monkeypatch.chdir(tmp_path)
    work = Path("systems") / "X"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, list(resnames), name="X.prmtop")
    (work / "rep1" / "md.nc").write_text("x")
    return work


# --------------------------------------------------------------------------- #
# Configuration                                                                #
# --------------------------------------------------------------------------- #
def test_natcontacts_is_not_in_all():
    """It needs hand-given groups: it has no sensible default."""
    from molechestra.analysis.constants import ANALYSES, EXTRA
    assert "natcontacts" in EXTRA and "natcontacts" not in ANALYSES


def test_the_cli_accepts_the_groups_and_the_cutoff():
    from molechestra.cli import build_parser
    a = build_parser().parse_args(
        ["analyze", "-o", "w", "--analyses", "natcontacts",
         "--nc-groups", "1-10/11-20", "--nc-distance", "4.5",
         "--nc-resoffset", "3"])
    assert a.nc_groups == "1-10/11-20"
    assert a.nc_distance == 4.5 and a.nc_resoffset == 3


def test_natcontacts_without_groups_aborts(tmp_path, monkeypatch):
    from molechestra.s12_analyze import _build_cfg
    work = _work(tmp_path, monkeypatch)
    with pytest.raises(PreflightError, match="--nc-groups"):
        _build_cfg(_ctx_analyze(work, analyses="natcontacts"))


def test_two_groups(tmp_path, monkeypatch):
    from molechestra.s12_analyze import _build_cfg
    work = _work(tmp_path, monkeypatch)
    cfg = _build_cfg(_ctx_analyze(work, analyses="natcontacts",
                                  nc_groups="1-5,8/12-20", nc_distance=4.5))
    assert cfg.analyses == ["natcontacts"]
    assert cfg.nc_groups == [[1, 2, 3, 4, 5, 8], list(range(12, 21))]
    assert cfg.nc_distance == 4.5
    assert cfg.nc_resoffset is None


def test_without_explicit_cutoff_aborts(tmp_path, monkeypatch):
    """Scientific review: the cpptraj default (7 A between heavy atoms) counts
    mostly trivial contacts and leaves Q close to 1. There is no sourced
    default that works for any question: it is required."""
    from molechestra.s12_analyze import _build_cfg
    work = _work(tmp_path, monkeypatch)
    with pytest.raises(PreflightError, match="--nc-distance"):
        _build_cfg(_ctx_analyze(work, analyses="natcontacts",
                                nc_groups="1-20"))


def test_one_group_without_resoffset_warns(tmp_path, monkeypatch, caplog):
    from molechestra.s12_analyze import _build_cfg
    work = _work(tmp_path, monkeypatch)
    _build_cfg(_ctx_analyze(work, analyses="natcontacts", nc_groups="1-20",
                            nc_distance=4.5))
    assert "sequence neighbours" in caplog.text
    caplog.clear()
    _build_cfg(_ctx_analyze(work, analyses="natcontacts", nc_groups="1-20",
                            nc_distance=4.5, nc_resoffset=3))
    assert "sequence neighbours" not in caplog.text


def test_a_single_group_means_internal_contacts(tmp_path, monkeypatch):
    from molechestra.s12_analyze import _build_cfg
    work = _work(tmp_path, monkeypatch)
    cfg = _build_cfg(_ctx_analyze(work, analyses="natcontacts",
                                  nc_groups="1-20", nc_distance=4.5))
    assert cfg.nc_groups == [list(range(1, 21))]


def test_giving_groups_without_requesting_the_analysis_adds_it(tmp_path, monkeypatch):
    from molechestra.s12_analyze import _build_cfg
    work = _work(tmp_path, monkeypatch)
    cfg = _build_cfg(_ctx_analyze(work, analyses="rmsd", nc_groups="1-20",
                                  nc_distance=4.5))
    assert cfg.analyses == ["rmsd", "natcontacts"]


@pytest.mark.parametrize("spec,msg", [
    ("1-5/6-10/11-15", "one or two groups"),
    ("1-5/3-10", "overlap"),
    ("1-30", "does not exist"),
    ("22", "solvent"),
    ("1-5/", "empty"),
    ("a-b", "--nc-groups"),
])
def test_bad_groups_abort(tmp_path, monkeypatch, spec, msg):
    from molechestra.s12_analyze import _build_cfg
    work = _work(tmp_path, monkeypatch)
    with pytest.raises(PreflightError, match=msg):
        _build_cfg(_ctx_analyze(work, analyses="natcontacts", nc_groups=spec,
                                nc_distance=4.5))


def test_non_positive_cutoff_aborts(tmp_path, monkeypatch):
    from molechestra.s12_analyze import _build_cfg
    work = _work(tmp_path, monkeypatch)
    with pytest.raises(PreflightError, match="--nc-distance"):
        _build_cfg(_ctx_analyze(work, analyses="natcontacts",
                                nc_groups="1-20", nc_distance=0.0))


def test_without_ligand_natcontacts_can_be_requested(tmp_path, monkeypatch):
    """It does not depend on the ligand: with --no-ligand it is not skipped."""
    from molechestra.analysis.config import _skip_without_ligand
    from molechestra.s12_analyze import _build_cfg
    work = _work(tmp_path, monkeypatch)
    cfg = _build_cfg(_ctx_analyze(work, analyses="rmsd,natcontacts",
                                  nc_groups="1-20", nc_distance=4.5))
    _skip_without_ligand(cfg, {"rmsd", "natcontacts"})
    assert "natcontacts" in cfg.analyses


# --------------------------------------------------------------------------- #
# The cpptraj .in                                                              #
# --------------------------------------------------------------------------- #
def _cfg(tmp_path, groups, ref=True, dist=7.0, off=None):
    from molechestra.s12_analyze import AnaCfg, TopoMap
    return AnaCfg(
        work=tmp_path, outdir=tmp_path / "analysis",
        prmtop=tmp_path / "x.prmtop",
        trajs=[tmp_path / "r1.nc", tmp_path / "r2.nc"],
        ref=(tmp_path / "mini3.rst") if ref else None,
        analyses=["natcontacts"], stride=1, start=1, stop="last",
        topo=TopoMap(resnames=["ALA"] * 80, protein=list(range(1, 81))),
        cof_reactive=None, lig_reactive=None, nac_cutoff=4.0, clusters=5,
        pca_modes=2, cluster_bb=False, sieve=10, cpptraj="cpptraj",
        force=False, nc_groups=groups, nc_distance=dist, nc_resoffset=off)


def _scripts(cfg, monkeypatch):
    from molechestra.analysis import calculations
    scripts = {}
    monkeypatch.setattr(calculations._cp, "_cpptraj",
                        lambda c, name, s, tag=None: scripts.update({name: s}))
    calculations._ana_natcontacts(cfg)
    return scripts


def test_the_in_file_uses_the_reference_and_heavy_atoms(tmp_path, monkeypatch):
    s = _scripts(_cfg(tmp_path, [[1, 2, 3], [10, 11]], off=3), monkeypatch)
    assert sorted(s) == ["09_natcontacts_rep1", "09_natcontacts_rep2"]
    t = s["09_natcontacts_rep1"]
    assert "reference " in t
    assert "nativecontacts name natc :1-3&!@/H :10-11&!@/H byresidue" in t
    assert "distance 7.0" in t and "resoffset 3" in t and "ref [ini]" in t
    assert "writecontacts" in t and "resout" in t
    assert "rep1_natcont.dat" in t
    # the line continuation has to be a backslash + a real newline: with a
    # literal '\n' cpptraj aborts ("Not all arguments handled: [ \n ]"),
    # seen in the first real run on the GPU station (RTX 5080)
    line = next(x for x in t.splitlines() if x.startswith("nativecontacts"))
    assert line.endswith(" \\") and "\\n" not in t


def test_without_reference_uses_the_first_frame(tmp_path, monkeypatch):
    s = _scripts(_cfg(tmp_path, [[1, 2, 3]], ref=False), monkeypatch)
    t = s["09_natcontacts_rep1"]
    assert " first" in t and "ref [ini]" not in t
    assert "resoffset" not in t          # not requested: cpptraj's own


# --------------------------------------------------------------------------- #
# The summary                                                                  #
# --------------------------------------------------------------------------- #
#: formats exactly as cpptraj V7.6.2 writes them (run on the GPU station, 1UBQ)
_OUT = ("#Frame      natc[native] natc[nonnative]\n"
        "       1           4           1\n"
        "       2           3           2\n"
        "       3           2           2\n"
        "       4           3           1\n")
_NATIVE = (
    "# Contacts: natc\n"
    "# Native contacts determined from mask ':1-10&!@H*' and mask "
    "':60-76&!@H*'\n"
    "#                     Contact  Nframes    Frac.      Avg    Stdev\n"
    "       1           :2@O_:64@N       4        1     2.91    0.138\n"
    "       2           :2@C_:64@CA      2      0.5     3.39    0.117\n"
    "       3           :4@O_:67@N       3     0.75     2.93    0.122\n"
    "       4         :4@C_:66@CG2       0        0        0        0\n")


def test_q_is_native_over_those_of_the_reference(tmp_path):
    from molechestra.analysis.summary import _summarise_natcontacts
    d = tmp_path / "rep1"
    Path(f"{d}_natcont.dat").write_text(_OUT)
    Path(f"{d}_natcont_nativos.dat").write_text(_NATIVE)
    cfg = _cfg(tmp_path, [[1, 2, 3, 4], [60, 64, 66, 67]])
    r = _summarise_natcontacts(cfg, d)
    assert r["n_native"] == 4
    assert r["q"]["mean"] == pytest.approx((4 + 3 + 2 + 3) / 4 / 4, abs=1e-3)
    assert r["non_native"]["mean"] == pytest.approx(1.5)
    # per residue pair: the mean fraction of its native contacts that are
    # kept; the most lost first
    pairs = {(p["res1"], p["res2"]): p for p in r["pairs"]}
    assert pairs[("ALA4", "ALA66")]["retention"] == 0.0
    assert pairs[("ALA2", "ALA64")]["retention"] == pytest.approx(0.75)
    assert pairs[("ALA2", "ALA64")]["native_contacts"] == 2
    assert r["pairs"][0]["res2"] == "ALA66"


def test_without_contacts_in_the_reference_it_says_so(tmp_path):
    from molechestra.analysis.summary import _summarise_natcontacts
    d = tmp_path / "rep1"
    Path(f"{d}_natcont.dat").write_text(
        "#Frame natc[native] natc[nonnative]\n 1 0 0\n 2 0 1\n")
    Path(f"{d}_natcont_nativos.dat").write_text(_NATIVE.split("    1  ")[0])
    r = _summarise_natcontacts(_cfg(tmp_path, [[1], [20]]), d)
    assert r["n_native"] == 0 and "q" not in r
    assert "no contact at all" in r["warning"]


def test_the_full_summary_includes_q_and_its_convergence(tmp_path):
    from molechestra.analysis.report import _summarize
    cfg = _cfg(tmp_path, [[1, 2, 3, 4], [60, 64, 66, 67]])
    cfg.no_html = True
    cfg.n_boot = 200
    (cfg.outdir / "data").mkdir(parents=True)
    rows = "".join(f"{k + 1:8d} {3 + (k % 2):6d} {1:6d}\n" for k in range(60))
    for i in (1, 2):
        d = cfg.data / f"rep{i}"
        Path(f"{d}_natcont.dat").write_text(
            "#Frame natc[native] natc[nonnative]\n" + rows)
        Path(f"{d}_natcont_nativos.dat").write_text(_NATIVE)
    res = _summarize(cfg, ["natcontacts"])
    assert res["natcontacts"]["groups"] == [":1-4", ":60,64,66-67"]
    assert res["natcontacts"]["distance"] == 7.0
    assert res["replicas"]["rep1"]["natcont"]["q"]["mean"] == pytest.approx(
        0.875, abs=1e-3)
    between = res["convergence"]["across_replicas"]
    assert "native contacts Q (mean)" in between
    md = (cfg.outdir / "SUMMARY.md").read_text(encoding="utf-8")
    assert "Native contacts" in md and "0.875" in md


def test_with_ref_first_q_is_not_compared_between_replicas(tmp_path):
    """Scientific review: with --ref first each replica defines its own native contacts."""
    from molechestra.analysis.report import _summarize
    cfg = _cfg(tmp_path, [[1, 2, 3, 4], [60, 64, 66, 67]], ref=False)
    cfg.no_html = True
    cfg.n_boot = 200
    (cfg.outdir / "data").mkdir(parents=True)
    rows = "".join(f"{k + 1:8d} {3 + (k % 2):6d} {1:6d}\n" for k in range(60))
    for i in (1, 2):
        d = cfg.data / f"rep{i}"
        Path(f"{d}_natcont.dat").write_text(
            "#Frame natc[native] natc[nonnative]\n" + rows)
        Path(f"{d}_natcont_nativos.dat").write_text(_NATIVE)
    res = _summarize(cfg, ["natcontacts"])
    assert res["natcontacts"]["ref_first_frame"] is True
    between = (res.get("convergence") or {}).get("across_replicas") or {}
    assert "native contacts Q (mean)" not in between
    md = (cfg.outdir / "SUMMARY.md").read_text(encoding="utf-8")
    assert "not compared between replicas" in md


def _natcontacts_paragraph(es: bool, **nc) -> str:
    from types import SimpleNamespace

    from molechestra import methods
    d = SimpleNamespace(
        analysis={"analyses": ["natcontacts"],
                  "natcontacts": {"groups": [":1-20", ":LIG"],
                                  "distance": 7.0, **nc}},
        bin_ver=lambda name: None)
    P: list = []
    methods._sec_analysis(d, P, lambda *a: None, es, set())
    found = [p for p in P if "nativecontacts" in p]
    assert len(found) == 1, P
    return found[0]


def test_methods_mentions_atom_pairs_cutoff_and_resoffset():
    """Scientific review: the text copied into a paper has to say heavy-ATOM
    pairs, hard cutoff and the sequence exclusion, and the reference is decided
    with a flag, not by looking for 'primer' in a path. F925: on the paragraph
    `methods` writes, not on the text of the module."""
    en = _natcontacts_paragraph(False, resoffset=3, ref_first_frame=False)
    assert "heavy-atom pairs closer than 7.0 A" in en
    assert "hard cutoff" in en
    assert "excluding residue pairs 3 or fewer positions apart in sequence" \
        in en
    assert "the reference structure" in en
    es = _natcontacts_paragraph(True, resoffset=3, ref_first_frame=False)
    assert "pares de atomos pesados a menos de 7.0 A" in es
    assert "corte duro" in es and "3 o menos posiciones" in es
    # the reference is the flag, whatever the path of the reference says
    first = _natcontacts_paragraph(False, ref_first_frame=True,
                                   reference="primer/ref.pdb")
    assert "the first frame of each replica" in first
    named = _natcontacts_paragraph(False, ref_first_frame=False,
                                   reference="primer/ref.pdb")
    assert "the reference structure" in named
    assert "excluding only pairs within the same residue" in named
