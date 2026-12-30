"""F357-F359: replicas of DIFFERENT length in the PCA projection.

The PCA projection comes with all the replicas concatenated. A replica may have
been cut short, so the stretch of each one has to come from its real number of
frames (`_frames_per_replica`), never from n_total // n_reps."""
from __future__ import annotations

import logging
import math

import pytest


def _write_dat(p, cols, rows):
    txt = "#Frame " + " ".join(cols) + "\n"
    for i, f in enumerate(rows, 1):
        txt += f"{i:8d} " + " ".join(f"{x:12.4f}" for x in f) + "\n"
    p.write_text(txt, encoding="utf-8")


def _two_unequal_replicas(data, n1=10, n2=4, n_proj=None):
    data.mkdir(parents=True, exist_ok=True)
    for rep, n in ((1, n1), (2, n2)):
        _write_dat(data / f"rep{rep}_rmsd_bb.dat", ["bb"],
                   [[1.0 + 0.01 * k] for k in range(n)])
    n_proj = n1 + n2 if n_proj is None else n_proj
    _write_dat(data / "pca_projection.dat", ["Mode1", "Mode2"],
               [[math.cos(k / 3), math.sin(k / 5)] for k in range(n_proj)])


def _spy_scatter(monkeypatch):
    """Records (label, number of points) of each scatter of the figures."""
    from matplotlib.axes import Axes
    calls = []
    real = Axes.scatter

    def spy(self, x, y, *a, **kw):
        calls.append((kw.get("label"), len(x)))
        return real(self, x, y, *a, **kw)

    monkeypatch.setattr(Axes, "scatter", spy)
    return calls


# --------------------------------------------------------------------------- #
# F357: the PC1-PC2 figure split the projection into equal parts              #
# --------------------------------------------------------------------------- #
def test_pca_figure_respects_unequal_replicas(tmp_path, monkeypatch):
    """rep1 = 10 frames, rep2 = 4: the figure has to paint 10 + 4, not 7 + 7
    (which put 3 frames of rep1 with the colour of rep2, just in the case in
    which the figure is read as a convergence diagnostic)."""
    pytest.importorskip("matplotlib")
    from molechestra import report

    data = tmp_path / "data"
    _two_unequal_replicas(data)
    calls = _spy_scatter(monkeypatch)
    figs = report.figures(data, {}, n_reps=2, nac_cutoff=4.0)
    assert "pca" in figs
    assert calls == [("rep1", 10), ("rep2", 4)]


def test_pca_figure_not_drawn_when_frames_do_not_add_up(tmp_path, monkeypatch,
                                                         caplog):
    """If the replicas do not add up to the projection, it cannot be split:
    no figure (and a warning), the same as the cosine content."""
    pytest.importorskip("matplotlib")
    from molechestra import report

    data = tmp_path / "data"
    _two_unequal_replicas(data, n_proj=15)
    calls = _spy_scatter(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        figs = report.figures(data, {}, n_reps=2, nac_cutoff=4.0)
    assert "pca" not in figs
    assert calls == []
    assert any("PCA" in r.getMessage() and "15" in r.getMessage()
               for r in caplog.records)


# --------------------------------------------------------------------------- #
# F358: summary.json kept only the frames of rep1                             #
# --------------------------------------------------------------------------- #
def _cfg(tmp_path, n1=10, n2=4):
    from molechestra.s12_analyze import AnaCfg, TopoMap

    out = tmp_path / "analysis"
    _two_unequal_replicas(out / "data", n1, n2)
    return AnaCfg(
        work=tmp_path, outdir=out, prmtop=tmp_path / "x.prmtop",
        trajs=[tmp_path / f"r{i}.nc" for i in (1, 2)], ref=None,
        analyses=["rmsd"], stride=1, start=1, stop="last",
        topo=TopoMap(resnames=["ALA"], protein=[1], ligand=[2]),
        cof_reactive=None, lig_reactive=None, nac_cutoff=4.0, clusters=5,
        pca_modes=2, cluster_bb=False, sieve=10, cpptraj="cpptraj",
        force=False, nac_angle=None, n_boot=200)


def test_summary_keeps_frames_of_every_replica_f358(tmp_path):
    pytest.importorskip("numpy")
    from molechestra.analysis.report import _markdown, _summarize

    cfg = _cfg(tmp_path)
    res = _summarize(cfg, ["rmsd"])
    assert res["frames_per_replica"] == {"rep1": 10, "rep2": 4}
    md = _markdown(cfg, res)
    assert "rep1 10" in md and "rep2 4" in md


def test_markdown_still_reads_the_old_single_number_f358(tmp_path):
    """A summary.json from before F358 has one integer: it is still shown."""
    pytest.importorskip("numpy")
    from molechestra.analysis.report import _markdown, _summarize

    cfg = _cfg(tmp_path, 6, 6)
    res = _summarize(cfg, ["rmsd"])
    res["frames_per_replica"] = 500
    assert "Frames analysed per replica: 500 " in _markdown(cfg, res)


# --------------------------------------------------------------------------- #
# F359: the GaMD PC1-PC2 PMF paired PCs and dV truncating with min()           #
# --------------------------------------------------------------------------- #
def _gamd_cfg(tmp_path, n_dist, n_proj):
    """Two GaMD replicas: rep{i}_dist.dat with n_dist[i] rows, a gamd.log
    with a dV for every frame, and a projection of n_proj frames."""
    from types import SimpleNamespace

    data = tmp_path / "data"
    data.mkdir(parents=True)
    logs = []
    for rep, n in enumerate(n_dist, 1):
        _write_dat(data / f"rep{rep}_dist.dat", ["d"],
                   [[3.5 + 0.01 * (k % 7)] for k in range(n)])
        log = tmp_path / f"gamd{rep}.log"
        log.write_text("".join(
            f"  1000  {k * 1000}  -1000.0  500.0  0.9  0.8  "
            f"{1.0 + 0.1 * (k % 5):.4f}  0.1000\n" for k in range(1, 400)),
            encoding="utf-8")
        logs.append(log)
    _write_dat(data / "pca_projection.dat", ["Mode1", "Mode2"],
               [[0.1 * (k % 3), 0.1 * (k % 2)] for k in range(n_proj)])
    return SimpleNamespace(
        data=data, n_reps=len(n_dist), start=1, stride=1, nac_cutoff=4.0,
        nac_angle=None, n_boot=50,
        gamd={"temp": 300.0, "ntwx": 1000, "logs": logs,
              "prod_start_step": 0})


def test_gamd_pc_pmf_is_not_built_when_dv_and_projection_disagree_f359(
        tmp_path, caplog):
    """rep1 has 60 rows of dV and rep2 40 (100), but the projection has 120:
    pairing PCs and dV by position (truncating to 100) gives rep2 the PCs of the
    end of rep1. It is not done, and it is said."""
    pytest.importorskip("numpy")
    from molechestra.analysis import gamd_rw

    cfg = _gamd_cfg(tmp_path, (60, 40), 120)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        out = gamd_rw.reweight(cfg)
    assert "pmf_pca" not in out
    assert not (cfg.data / "gamd_pmf_pc1_pc2.dat").exists()
    assert any("PC1-PC2" in w and "120" in w for w in out["warnings"])


def test_gamd_pc_pmf_built_when_dv_and_projection_agree_f359(tmp_path):
    pytest.importorskip("numpy")
    from molechestra.analysis import gamd_rw

    cfg = _gamd_cfg(tmp_path, (60, 40), 100)
    out = gamd_rw.reweight(cfg)
    assert out.get("pmf_pca") == "data/gamd_pmf_pc1_pc2.dat"
    assert (cfg.data / "gamd_pmf_pc1_pc2.dat").exists()
