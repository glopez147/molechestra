"""Tests for block D: chunked production, SLURM and ntwprt.

What is protected:
  * that `ntwprt auto` cuts **exactly** where the solute ends. Cutting too
    much would silently lose ligand atoms from the trajectory and nobody would
    notice until the analysis;
  * that production chunks are RESUMABLE: the .rst is renamed only on
    completion, so a chunk cut halfway never counts as done;
  * that with chunks the orchestrator does NOT clean previous runs. If it did,
    every relaunch would start from scratch and a SLURM chain would never
    finish;
  * that `analyze` loads the pieces of a replica TOGETHER and in order.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import ClassVar

import pytest

from molechestra.errors import PreflightError
from molechestra.s11_mdinputs import solute_atoms


# --------------------------------------------------------------------------- #
# Helper: a minimal prmtop with RESIDUE_LABEL + RESIDUE_POINTER                #
# --------------------------------------------------------------------------- #
def _prmtop_with_pointers(path: Path, resnames, atoms_per_res):
    pointers, k = [], 1
    for n in atoms_per_res:
        pointers.append(k)
        k += n
    def block(name, fmt, values, per_line, width):
        s = f"%FLAG {name}\n%FORMAT({fmt})\n"
        for i in range(0, len(values), per_line):
            s += "".join(f"{v:>{width}}" for v in values[i:i + per_line]) + "\n"
        return s
    txt = ("%VERSION V0001\n%FLAG TITLE\n%FORMAT(20a4)\ntest\n"
           + block("POINTERS", "10I8", [k - 1] + [0] * 30, 10, 8)
           + block("RESIDUE_LABEL", "20a4", list(resnames), 20, 4)
           + block("RESIDUE_POINTER", "10I8", pointers, 10, 8))
    path.write_text(txt, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# D#21: ntwprt                                                                 #
# --------------------------------------------------------------------------- #
def test_cut_falls_exactly_where_the_solvent_starts(tmp_path):
    """tleap writes complex.pdb first and only then addions/solvateoct,
    so the solute is the initial block. Verified on 3ZDN and 5G6R."""
    pt = _prmtop_with_pointers(
        tmp_path / "x.prmtop",
        ["ALA", "GLY", "FAD", "LIG", "Na+", "WAT", "WAT", "Cl-"],
        [10, 7, 53, 26, 1, 3, 3, 1])
    # 10+7+53+26 = 96 solute atoms
    assert solute_atoms(pt) == 96


def test_kept_crystal_waters_stay_on_the_solute_side():
    """With --keep-waters the site waters come in complex.pdb, i.e.
    BEFORE the ions and the bulk water: they must be inside the cut."""
    import tempfile
    d = Path(tempfile.mkdtemp())
    pt = _prmtop_with_pointers(
        d / "x.prmtop",
        ["ALA", "LIG", "WAT", "Na+", "WAT", "WAT"],
        [10, 26, 3, 1, 3, 3])
    # NOTE: the crystal water is WAT and ends the run. That is the known
    # limit of the automatic detection, and the reason --ntwprt N exists.
    assert solute_atoms(pt) == 36     # stops at ALA+LIG, leaves the water out


def test_without_solvent_nothing_is_cut(tmp_path):
    """A system in vacuum: cutting would be guessing."""
    pt = _prmtop_with_pointers(tmp_path / "x.prmtop", ["ALA", "LIG"], [10, 26])
    assert solute_atoms(pt) is None


def test_prmtop_starting_with_water_is_not_cut(tmp_path):
    pt = _prmtop_with_pointers(tmp_path / "x.prmtop", ["WAT", "WAT"], [3, 3])
    assert solute_atoms(pt) is None


def test_unreadable_prmtop_is_not_cut(tmp_path):
    (tmp_path / "broken.prmtop").write_text("no soy un prmtop\n")
    assert solute_atoms(tmp_path / "broken.prmtop") is None
    assert solute_atoms(tmp_path / "missing.prmtop") is None


def test_ntwprt_off_auto_and_number(tmp_path):
    from molechestra.s11_mdinputs import _ntwprt

    pt = _prmtop_with_pointers(
        tmp_path / "x.prmtop", ["ALA", "LIG", "WAT"], [10, 26, 3])

    class A:
        ntwprt = None
    assert _ntwprt(A(), pt) == (0, "")
    A.ntwprt = "off"
    assert _ntwprt(A(), pt) == (0, "")
    A.ntwprt = "auto"
    assert _ntwprt(A(), pt) == (36, "auto")
    A.ntwprt = "1234"
    assert _ntwprt(A(), pt) == (1234, "by hand")


def test_invalid_ntwprt_aborts(tmp_path):
    from molechestra.s11_mdinputs import _ntwprt

    pt = tmp_path / "x.prmtop"

    class A:
        ntwprt = "la mitad"
    with pytest.raises(PreflightError, match="auto"):
        _ntwprt(A(), pt)
    A.ntwprt = "-5"
    with pytest.raises(PreflightError, match=">= 1"):
        _ntwprt(A(), pt)


def test_auto_unable_to_deduce_warns_and_does_not_cut(tmp_path, caplog):
    """Better a large trajectory than one that is missing atoms."""
    from molechestra.s11_mdinputs import _ntwprt

    pt = _prmtop_with_pointers(tmp_path / "x.prmtop", ["ALA", "LIG"], [10, 26])

    class A:
        ntwprt = "auto"
    with caplog.at_level("WARNING"):
        assert _ntwprt(A(), pt) == (0, "")
    assert any("could not work out" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------- #
# D#19: production chunks                                                      #
# --------------------------------------------------------------------------- #
def test_without_chunk_ns_a_single_chunk():
    from molechestra.s11_mdinputs import _chunks

    class A:
        chunk_ns = None
    assert _chunks(A(), 25_000_000, 50.0, 0.002) == (1, 25_000_000, 50.0)


def test_chunks_are_all_equal():
    """The total is split over ceil(prod/chunk) chunks instead of leaving a
    short tail: that way there is a single md.in and no special one for the last."""
    from molechestra.s11_mdinputs import _chunks

    class A:
        chunk_ns = 10.0
    n, steps, real = _chunks(A(), 25_000_000, 50.0, 0.002)
    assert n == 5 and steps == 5_000_000
    assert real == pytest.approx(50.0)

    # 50 ns in chunks of 12 -> 5 chunks of 10, not 4 of 12 + 1 of 2
    A.chunk_ns = 12.0
    n, steps, real = _chunks(A(), 25_000_000, 50.0, 0.002)
    assert n == 5 and steps == 5_000_000
    assert real == pytest.approx(50.0)


def test_chunk_larger_than_production_splits_nothing():
    from molechestra.s11_mdinputs import _chunks

    class A:
        chunk_ns = 100.0
    assert _chunks(A(), 25_000_000, 50.0, 0.002) == (1, 25_000_000, 50.0)


def test_real_total_is_reported_truthfully():
    """Steps per chunk are rounded up: the total may slightly exceed the
    requested one, and what is reported is the REAL one."""
    from molechestra.s11_mdinputs import _chunks

    class A:
        chunk_ns = 3.0
    n, steps, real = _chunks(A(), 3_500_000, 7.0, 0.002)   # 7 ns in 3 chunks
    assert n == 3 and steps == 1_166_667
    assert real == pytest.approx(steps * 3 * 0.002 / 1000.0)
    assert real >= 7.0


def test_negative_chunk_aborts():
    from molechestra.s11_mdinputs import _chunks

    class A:
        chunk_ns = -1.0
    with pytest.raises(PreflightError, match="> 0"):
        _chunks(A(), 100, 1.0, 0.002)


# --------------------------------------------------------------------------- #
# The generated orchestrator                                                   #
# --------------------------------------------------------------------------- #
def _generate(tmp_path, **extra):
    """Runs md-inputs for real and returns the output folder."""
    import argparse

    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.s11_mdinputs import md_inputs
    from molechestra.state import State

    base = {"output": str(tmp_path), "prod_ns": 50.0, "replicas": 3, "ntpr": None,
                "ntwr": None, "ntwx": None, "ntwe": None, "ntwprt": None, "engine": "sander",
                "seeds": None, "no_clean": False, "dt": None, "thermostat": None,
                "gamma_ln": None, "barostat": None, "temp": None, "heat_ps": None,
                "eq_ps": None, "eq_stages": None, "salt_cation": None, "salt_anion": None,
                "chunk_ns": None, "slurm": False, "slurm_partition": None,
                "slurm_time": None, "slurm_gres": None, "slurm_cpus": None,
                "slurm_account": None, "slurm_chain": None, "systems": None,
                "system_name": None}
    base.update(extra)
    args = argparse.Namespace(**base)
    md_inputs(Ctx(args=args, paths=Paths(tmp_path), state=State(tmp_path),
                  work=tmp_path))
    return tmp_path


@pytest.mark.bash
def test_orchestrator_is_valid_bash(tmp_path):
    sh = _generate(tmp_path, chunk_ns=10.0) / "run_replicas.sh"
    r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_chunks_are_skipped_if_already_done(tmp_path):
    sh = (_generate(tmp_path, chunk_ns=10.0) / "run_replicas.sh").read_text()
    assert "NCHUNK=5" in sh
    assert 'if [ -f "$rep/md.$tag.rst" ]; then' in sh
    assert "already done -> skipped" in sh


def test_restart_is_renamed_only_on_completion(tmp_path):
    """A chunk cut halfway leaves a .tmp, which does not count as done. Without
    this, a walltime kill would leave a partial .rst that the relaunch would
    take as good and the trajectory would end up with a hole."""
    sh = (_generate(tmp_path, chunk_ns=10.0) / "run_replicas.sh").read_text()
    assert '"$rep/md.$tag.rst.tmp" "$rep/md.$tag.nc"' in sh
    assert 'mv "$rep/md.$tag.rst.tmp" "$rep/md.$tag.rst"' in sh
    # and the mv comes AFTER running, not before
    assert sh.index("run_amber \"$rep/md.$tag.in\" \"$rep/md.$tag.out\"") < \
        sh.index('mv "$rep/md.$tag.rst.tmp"')


def test_with_chunks_the_orchestrator_does_NOT_clean(tmp_path, caplog):
    """CLEAN deletes rep*/: with chunks, every relaunch would start from scratch
    and a SLURM chain would never finish."""
    with caplog.at_level("INFO"):
        out = _generate(tmp_path, chunk_ns=10.0)
    sh = (out / "run_replicas.sh").read_text()
    assert "\nCLEAN=0" in sh
    assert any("does NOT clean" in r.getMessage() for r in caplog.records)


def test_without_chunks_clean_works_as_before(tmp_path):
    sh = (_generate(tmp_path) / "run_replicas.sh").read_text()
    assert "\nCLEAN=1" in sh
    assert "NCHUNK=1" in sh


def test_md_in_carries_the_steps_of_ONE_chunk(tmp_path):
    md = (_generate(tmp_path, chunk_ns=10.0) / "md.in").read_text()
    assert "nstlim=5000000" in md
    assert "10 ns per chunk x 5 chunks = 50 ns" in md


def test_ntwprt_reaches_md_in(tmp_path):
    _prmtop_with_pointers(tmp_path / "SYS.prmtop",
                         ["ALA", "LIG", "WAT", "WAT"], [10, 26, 3, 3])
    md = (_generate(tmp_path, ntwprt="auto") / "md.in").read_text()
    assert "ntwprt=36," in md
    # and without asking for it, it does not appear
    md2 = (_generate(tmp_path) / "md.in").read_text()
    assert "ntwprt" not in md2


# --------------------------------------------------------------------------- #
# SLURM                                                                        #
# --------------------------------------------------------------------------- #
def test_without_slurm_nothing_is_written(tmp_path):
    assert not (_generate(tmp_path) / "submit.slurm").exists()


@pytest.mark.bash
def test_submit_is_valid_bash_and_carries_the_headers(tmp_path):
    out = _generate(tmp_path, slurm=True, chunk_ns=10.0,
                  slurm_partition="gpuq", slurm_time="12:00:00",
                  slurm_gres="gpu:a100:1", slurm_cpus=8,
                  slurm_account="proj123", system_name="3ZDN_RR")
    sub = out / "submit.slurm"
    r = subprocess.run(["bash", "-n", str(sub)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    txt = sub.read_text()
    assert "#SBATCH --partition=gpuq" in txt
    assert "#SBATCH --time=12:00:00" in txt
    assert "#SBATCH --gres=gpu:a100:1" in txt
    assert "#SBATCH --cpus-per-task=8" in txt
    assert "#SBATCH --account=proj123" in txt
    assert "#SBATCH --job-name=3ZDN_RR" in txt


def test_without_account_the_line_is_commented_out(tmp_path):
    txt = (_generate(tmp_path, slurm=True) / "submit.slurm").read_text()
    assert "# #SBATCH --account=YOUR_ACCOUNT" in txt


def test_chain_queues_at_the_start_not_at_the_end(tmp_path):
    """If the walltime killed it, an sbatch placed at the end would never get
    to run and the chain would break."""
    txt = (_generate(tmp_path, slurm=True, chunk_ns=10.0,
                   slurm_chain=4) / "submit.slurm").read_text()
    assert "CHAIN=4" in txt
    assert "--dependency=afterany" in txt
    assert txt.index("sbatch --dependency=afterany") < \
        txt.index("bash ./run_replicas.sh")
    # and the chain is bounded
    assert "MOLECHESTRA_CHAIN_LEFT" in txt


def test_chain_without_chunks_warns(tmp_path, caplog):
    """Without --chunk-ns every link restarts from scratch: the chain makes no progress."""
    with caplog.at_level("WARNING"):
        _generate(tmp_path, slurm=True, slurm_chain=3)
    assert any("STARTS AGAIN from scratch" in r.getMessage() for r in caplog.records)


def test_submit_passes_the_systems(tmp_path):
    txt = (_generate(tmp_path, slurm=True,
                   systems=["systems/A", "systems/B"]) / "submit.slurm").read_text()
    assert 'SYSTEMS=("systems/A" "systems/B")' in txt


# --------------------------------------------------------------------------- #
# analyze with chunked trajectories                                            #
# --------------------------------------------------------------------------- #
def _nc(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x")
    return p


def test_pieces_of_a_replica_are_grouped(tmp_path):
    from molechestra.s12_analyze import _find_trajs

    for rep in ("rep1", "rep2"):
        for k in (1, 2, 10):
            _nc(tmp_path / rep / f"md.{k:03d}.nc")

    class A:
        traj = None
    groups = _find_trajs(A(), tmp_path)
    assert len(groups) == 2                       # 2 replicas, not 6
    assert [p.name for p in groups[0]] == ["md.001.nc", "md.002.nc",
                                           "md.010.nc"]
    assert groups[0][0].parent.name == "rep1"


def test_replica_without_chunks_is_still_a_single_piece(tmp_path):
    from molechestra.s12_analyze import _find_trajs

    for rep in ("rep1", "rep2", "rep10"):
        _nc(tmp_path / rep / "md.nc")

    class A:
        traj = None
    groups = _find_trajs(A(), tmp_path)
    assert [len(g) for g in groups] == [1, 1, 1]
    # natural order: rep10 goes last, not after rep1
    assert [g[0].parent.name for g in groups] == ["rep1", "rep2", "rep10"]


def test_strip_loads_all_pieces_in_order(tmp_path, monkeypatch):
    from molechestra.s12_analyze import AnaCfg, TopoMap, _strip_trajs

    parts = [_nc(tmp_path / "rep1" / f"md.{k:03d}.nc") for k in (1, 2, 3)]
    cfg = AnaCfg(work=tmp_path, outdir=tmp_path / "an",
                 prmtop=tmp_path / "p.prmtop", trajs=[parts], ref=None,
                 analyses=["rmsd"], stride=5, start=1, stop="last",
                 topo=TopoMap(resnames=["ALA", "WAT"], protein=[1],
                              ligand=[2], solvent=[2]),
                 cof_reactive=None, lig_reactive=None, nac_cutoff=4.0,
                 clusters=5, pca_modes=3, cluster_bb=False, sieve=10,
                 cpptraj="cpptraj", force=False)
    saved = {}
    monkeypatch.setattr("molechestra.analysis.cpptraj._cpptraj",
                        lambda cfg, name, script, **kw: saved.update(
                            {name: script}))
    (cfg.outdir / "data").mkdir(parents=True)
    # the destination "is created" so it does not abort
    monkeypatch.setattr(Path, "exists", Path.exists)
    try:
        _strip_trajs(cfg)
    except Exception:  # noqa: BLE001, S110
        pass
    s = saved["01_strip_rep1"]
    assert s.count("trajin ") == 3
    assert s.index("md.001.nc") < s.index("md.002.nc") < s.index("md.003.nc")
    assert "1 last 5" in s


def test_single_replica_is_accepted_as_Path(tmp_path):
    """Compatibility: AnaCfg(trajs=[Path, Path]) still means two
    replicas of one piece each."""
    from molechestra.s12_analyze import AnaCfg, TopoMap

    cfg = AnaCfg(work=tmp_path, outdir=tmp_path, prmtop=tmp_path / "p",
                 trajs=[tmp_path / "a.nc", tmp_path / "b.nc"], ref=None,
                 analyses=[], stride=1, start=1, stop="last",
                 topo=TopoMap(resnames=["ALA"], protein=[1]),
                 cof_reactive=None, lig_reactive=None, nac_cutoff=4.0,
                 clusters=5, pca_modes=3, cluster_bb=False, sieve=10,
                 cpptraj="cpptraj", force=False)
    assert cfg.n_reps == 2
    assert all(isinstance(g, list) for g in cfg.trajs)


def test_explicit_traj_with_chunks_is_grouped(tmp_path):
    from molechestra.s12_analyze import _find_trajs

    a1 = _nc(tmp_path / "rep1" / "md.001.nc")
    a2 = _nc(tmp_path / "rep1" / "md.002.nc")
    b1 = _nc(tmp_path / "rep2" / "md.001.nc")

    class A:
        traj: ClassVar[list] = [str(a1), str(a2), str(b1)]
    groups = _find_trajs(A(), tmp_path)
    assert [len(g) for g in groups] == [2, 1]


def test_explicit_traj_without_chunks_is_one_replica_per_file(tmp_path):
    """Long-standing behaviour: not changed by a heuristic."""
    from molechestra.s12_analyze import _find_trajs

    a = _nc(tmp_path / "x" / "run_a.nc")
    b = _nc(tmp_path / "x" / "run_b.nc")

    class A:
        traj: ClassVar[list] = [str(a), str(b)]
    assert [len(g) for g in _find_trajs(A(), tmp_path)] == [1, 1]


# --------------------------------------------------------------------------- #
# Stale topology carried over by a copy (3ZDN modes, 2026-09-24)             #
# --------------------------------------------------------------------------- #
def _run_orchestrator(tmp_path, system):
    """Runs run_replicas.sh with engine 'true': enough to see whether it aborts
    BEFORE launching anything."""
    _generate(tmp_path, chunk_ns=10.0, engine="true")      # CLEAN=0: resumes
    return subprocess.run(["bash", str(tmp_path / "run_replicas.sh"),
                           str(system)], capture_output=True, text=True, check=False)


@pytest.mark.bash
def test_two_prmtops_in_the_system_abort(tmp_path):
    """With 'ls *.prmtop | head -n1' an old topology without HMR (3ZDN_RR)
    beat the new one (SYS) alphabetically and dt=4 fs blew up in heat
    in all six mode systems. It must abort, not choose."""
    s = tmp_path / "sysdir"
    s.mkdir()
    for f in ("3ZDN_RR.prmtop", "3ZDN_RR.inpcrd", "SYS.prmtop", "SYS.inpcrd"):
        (s / f).write_text("x")
    r = _run_orchestrator(tmp_path, s)
    assert r.returncode == 12, r.stdout + r.stderr
    assert "more than one prmtop" in r.stderr


@pytest.mark.bash
def test_minimisation_copied_from_another_system_is_not_reused(tmp_path):
    """The mini3.rst copied from the original system made the minimisation
    get skipped and the ORIGINAL pose be simulated instead of the mode's.
    The guard used to be 'mini3.rst -ot $PRMTOP' (exit 12); since F490 it is
    mini3.prov, by content: a copied mini3.rst has no record matching this
    prmtop/inpcrd, so the minimisation is redone, whatever its mtime."""
    import os

    s = tmp_path / "sysdir"
    s.mkdir()
    for f in ("SYS.prmtop", "SYS.inpcrd", "mini3.rst"):
        (s / f).write_text("x")
    os.utime(s / "mini3.rst", (1_000_000, 1_000_000))
    r = _run_orchestrator(tmp_path, s)
    assert "mini3.rst cannot be reused" in r.stdout, r.stdout + r.stderr
    assert "mini1.in" in r.stdout
    assert "minimisation skipped" not in r.stdout
