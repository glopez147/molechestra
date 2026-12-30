"""F294: `analyze` reused caches made from an OLDER trajectory.

Case seen on the lab server (P6, 23/11): the 12 p38 complexes were re-simulated in the
same folders with --prod-ns 10 and `analyze --analyses mmgbsa` answered
"rep1 already stripped - reused" and "MM/GBSA rep1 already computed - reused"
for the 5 replicas: the SUMMARY was the one of the 2 ns runs, with rc=0.

Every cache of the analysis now keeps a fingerprint of its source (paths, size
and mtime_ns of the md.nc chunks; for the MM/GBSA, the fingerprint of the
stripped trajectory and of the topologies) and is redone, with a warning, when
it does not match or is missing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from molechestra.analysis import cpptraj as cp
from molechestra.analysis import energy
from molechestra.analysis.fingerprint import fingerprint_path
from molechestra.s12_analyze import AnaCfg, TopoMap


def _cfg(tmp_path: Path, n_reps: int = 2) -> AnaCfg:
    trajs = []
    for i in range(1, n_reps + 1):
        nc = tmp_path / f"rep{i}" / "md.nc"
        nc.parent.mkdir(parents=True, exist_ok=True)
        nc.write_bytes(b"2 ns of MD" * 100)
        trajs.append([nc])
    prm = tmp_path / "SYS.prmtop"
    prm.write_text("%FLAG TITLE\n", encoding="utf-8")
    out = tmp_path / "analysis"
    (out / "data").mkdir(parents=True)
    return AnaCfg(
        work=tmp_path, outdir=out, prmtop=prm, trajs=trajs, ref=None,
        analyses=["mmgbsa"], stride=1, start=1, stop="last",
        topo=TopoMap(resnames=["ALA"] * 8 + ["LIG", "WAT"],
                     protein=list(range(1, 9)), ligand=[9], solvent=[10],
                     lig_resname="LIG"),
        cof_reactive=None, lig_reactive=None, nac_cutoff=4.0, clusters=5,
        pca_modes=3, cluster_bb=False, sieve=10, cpptraj="cpptraj",
        force=False)


def _fake_cpptraj(runs: list):
    """Stands in for cpptraj: records the step and leaves its output."""
    def run(cfg, name, script, **kw):
        runs.append(name)
        if name.startswith("01_strip_rep"):
            i = int(name.rsplit("rep", 1)[1])
            dst = cfg.strip_traj(i)
            # a different content every time, as a real re-strip would give
            dst.write_bytes(b"stripped" * (10 + len(runs)))
        elif name == "00_topology":
            cfg.strip_prmtop.write_text("%FLAG TITLE\nstrip\n",
                                        encoding="utf-8")
    return run


def _fake_amber(runs: list, out: Path):
    """Stands in for ante-MMPBSA.py/MMPBSA.py (energy.run_script)."""
    def run(sh, **kw):
        name = kw.get("name", "")
        runs.append(name)
        if name == "analyze_07_mmgbsa_topologies":
            for n in ("complex.prmtop", "receptor.prmtop", "ligand.prmtop"):
                (out / n).write_text(f"{n} {len(runs)}\n", encoding="utf-8")
        elif name.startswith("analyze_07_mmgbsa_rep"):
            i = name.rsplit("rep", 1)[1]
            (out / f"rep{i}" / "FINAL_RESULTS_MMPBSA.dat").write_text(
                "DELTA TOTAL -10.0\n", encoding="utf-8")
    return run


def _resimulate(nc: Path) -> None:
    """The production is re-run in the same folder: a longer md.nc."""
    st = nc.stat()
    nc.write_bytes(b"10 ns of MD" * 500)
    os.utime(nc, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))


@pytest.fixture
def mocked(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    cp_runs: list = []
    amber_runs: list = []
    monkeypatch.setattr(cp, "_cpptraj", _fake_cpptraj(cp_runs))
    monkeypatch.setattr(energy, "which", lambda b: f"/usr/bin/{b}")
    monkeypatch.setattr(energy, "run_script",
                        _fake_amber(amber_runs, cfg.outdir / "mmgbsa"))
    return cfg, cp_runs, amber_runs


def _analyze(cfg):
    cp._prep_stripped(cfg)
    cp._strip_trajs(cfg)
    energy._ana_mmgbsa(cfg)


def test_f294_a_resimulated_replica_is_stripped_again(mocked, caplog):
    cfg, cp_runs, _ = mocked
    cp._strip_trajs(cfg)
    assert cp_runs == ["01_strip_rep1", "01_strip_rep2"]
    cp_runs.clear()
    _resimulate(cfg.trajs[0][0])
    with caplog.at_level("WARNING"):
        cp._strip_trajs(cfg)
    assert cp_runs == ["01_strip_rep1"], "rep1 came from the old md.nc"
    assert "rep1/md.nc" in caplog.text and "size" in caplog.text


def test_f294_the_new_strip_cascades_into_the_mmgbsa_of_that_replica(
        mocked, caplog):
    """The case of the lab server, end to end: only rep1 changed, only rep1 is
    recomputed (strip AND MM/GBSA); rep2 is reused."""
    cfg, cp_runs, amber_runs = mocked
    _analyze(cfg)
    assert amber_runs == ["analyze_07_mmgbsa_topologies",
                          "analyze_07_mmgbsa_rep1", "analyze_07_mmgbsa_rep2"]
    cp_runs.clear()
    amber_runs.clear()
    _resimulate(cfg.trajs[0][0])
    with caplog.at_level("WARNING"):
        _analyze(cfg)
    assert cp_runs == ["01_strip_rep1"]
    assert amber_runs == ["analyze_07_mmgbsa_rep1"]
    assert "MM/GBSA rep1" in caplog.text


def test_f294_unchanged_sources_are_reused(mocked):
    cfg, cp_runs, amber_runs = mocked
    _analyze(cfg)
    cp_runs.clear()
    amber_runs.clear()
    _analyze(cfg)
    assert cp_runs == [] and amber_runs == []


def test_f294_another_stride_restrips(mocked, caplog):
    """The stripped .nc also depends on --stride/--start-frame/--stop-frame:
    before, changing them reused the old one too."""
    cfg, cp_runs, _ = mocked
    cp._strip_trajs(cfg)
    cp_runs.clear()
    cfg.stride = 10
    with caplog.at_level("WARNING"):
        cp._strip_trajs(cfg)
    assert cp_runs == ["01_strip_rep1", "01_strip_rep2"]
    assert "stride: 1 -> 10" in caplog.text


def test_f294_a_cache_without_fingerprint_is_recomputed(mocked, caplog):
    """A cache from a version before F294 cannot be checked: recompute, with
    a warning (the lab server's caches of 13/11 were exactly that)."""
    cfg, cp_runs, amber_runs = mocked
    _analyze(cfg)
    for f in cfg.outdir.rglob("*.source.json"):
        f.unlink()
    cp_runs.clear()
    amber_runs.clear()
    with caplog.at_level("WARNING"):
        _analyze(cfg)
    assert cp_runs == ["00_topology", "01_strip_rep1", "01_strip_rep2"]
    assert amber_runs == ["analyze_07_mmgbsa_topologies",
                          "analyze_07_mmgbsa_rep1", "analyze_07_mmgbsa_rep2"]
    assert "no record of its source" in caplog.text


def test_f294_a_regenerated_prmtop_redoes_the_strip_prmtop(mocked, caplog):
    cfg, cp_runs, _ = mocked
    cp._prep_stripped(cfg)
    cp_runs.clear()
    st = cfg.prmtop.stat()
    cfg.prmtop.write_text("%FLAG TITLE\nregenerated\n", encoding="utf-8")
    os.utime(cfg.prmtop, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    with caplog.at_level("WARNING"):
        cp._prep_stripped(cfg)
    assert cp_runs == ["00_topology"]
    assert "SYS.prmtop" in caplog.text


def test_f294_fingerprint_lives_next_to_the_cache(mocked):
    cfg, _, _ = mocked
    _analyze(cfg)
    fp = fingerprint_path(cfg.strip_traj(1))
    assert fp.name == "rep1_strip.nc.source.json"
    data = json.loads(fp.read_text(encoding="utf-8"))
    chunk = data["source"]["trajectory"][0]
    assert chunk["path"] == "rep1/md.nc"
    assert set(chunk) == {"path", "size", "mtime_ns"}
    rep = fingerprint_path(cfg.outdir / "mmgbsa" / "rep1"
                           / "FINAL_RESULTS_MMPBSA.dat")
    assert rep.is_file()


def _summary_p6():
    import importlib.util
    path = (Path(__file__).resolve().parents[1] / "tools" / "validation"
            / "mmgbsa" / "summary_p6.py")
    spec = importlib.util.spec_from_file_location("summary_p6_f294", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_f294_p6_summary_takes_the_length_from_md_in(tmp_path):
    """The P6 summary said '5 replicas x 2 ns' in its text: fixed, also after
    the set was re-simulated at 10 ns. It is read from what each replica ran."""
    p6 = _summary_p6()
    md_in = ("Production\n &cntrl\n  imin=0, ntx=5,\n"
             "  nstlim=5000000, t=0.0, dt=0.002, cut=9.0,\n &end\n")
    rows = []
    for k in range(2):
        ns = []
        for i in (1, 2, 3, 4, 5):
            rep = tmp_path / f"L{k}" / f"rep{i}"
            rep.mkdir(parents=True)
            (rep / "md.in").write_text(md_in)
            (rep / "md.nc").write_bytes(b"x")
            ns.append(p6.production_ns(str(rep)))
        rows.append({"n_rep": 5, "ns": ns})
    assert rows[0]["ns"] == [10.0] * 5
    assert p6.sampling_text(rows) == "5 independent replicas x 10 ns"
    # in chunks: md.in carries ONE chunk
    rep = tmp_path / "chunks" / "rep1"
    rep.mkdir(parents=True)
    (rep / "md.in").write_text(md_in.replace("5000000", "1000000"))
    for c in (1, 2, 3):
        (rep / f"md.{c:03d}.nc").write_bytes(b"x")
    assert p6.production_ns(str(rep)) == pytest.approx(6.0)
    # without md.in it is not made up
    assert p6.production_ns(str(tmp_path / "nothing")) is None
    assert "?" in p6.sampling_text([{"n_rep": 5, "ns": [None] * 5}])
