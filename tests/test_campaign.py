"""Tests from the bug-hunting campaign (2026-10-06/08).

Ten PDB entries with metals, hemes, Fe-S, dimers, drugs and gaps; five stopped.
What is protected:
  * without --center-atom, a cofactor that is not NADPH (FES in 1A70, HEM in
    4HHB) no longer aborts in 'separate' for lacking C4N;
  * the default box grows with the ligand (imatinib in 1IEP spans 21.7 A and
    aborted with the 20 A box), but a REQUESTED box is not touched;
  * with --on-gaps model, an internal gap longer than --max-gap stops in
    'separate' and not six minutes later in 'validate' (1M17);
  * with a GPU engine, mini1 runs on CPU (pmemd.cuda SPFP did not resolve the
    overlaps in the 3ZDN loop).
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from molechestra import pdbio
from molechestra.errors import PreflightError, StageError


# --------------------------------------------------------------------------- #
# 1) box centre without --center-atom                                          #
# --------------------------------------------------------------------------- #
def _at(name, resname, x, el=None, chain="A"):
    return pdbio.Atom("HETATM", 1, name, resname, chain, 500, x, 0.0, 0.0,
                      el or name[:1])


def _center(cof_by_chain, center_atom=None):
    from molechestra.s01_separate import _resolve_center

    args = SimpleNamespace(center_on="cofactor", center_atom=center_atom,
                           box=None)
    ctx = SimpleNamespace(args=args)
    cands, mode = _resolve_center(ctx, cof_by_chain, list(cof_by_chain), False)
    assert mode == "cofactor"
    return cands[0]


def test_nadph_still_centred_on_c4n():
    cof = {"A": [_at("C2N", "NDP", 1.0), _at("C4N", "NDP", 7.0)]}
    c = _center(cof)
    assert c["center"][0] == 7.0 and "C4N" in c["source"]


def test_heme_without_center_atom_is_centred_on_fe():
    """4HHB aborted: 'centre atom C4N not found'."""
    cof = {"A": [_at("NA", "HEM", 1.0, "N"), _at("FE", "HEM", 5.0, "FE"),
                 _at("CHA", "HEM", 9.0, "C")]}
    c = _center(cof)
    assert c["center"][0] == 5.0 and "FE" in c["source"]


def test_unknown_cofactor_goes_to_heavy_atom_centroid(caplog):
    """1A70 (FES) aborted too. The H atoms do not shift the centroid."""
    cof = {"A": [_at("FE1", "FES", 0.0, "FE"), _at("FE2", "FES", 4.0, "FE"),
                 _at("H1", "FES", 100.0, "H")]}
    with caplog.at_level("WARNING", logger="molechestra"):
        c = _center(cof)
    assert c["center"][0] == pytest.approx(2.0)
    assert "centroid" in c["source"]
    assert any("CENTROID" in r.getMessage() for r in caplog.records)


def test_explicit_nonexistent_center_atom_still_aborts():
    """What the user ASKED FOR is not silently replaced with something else."""
    cof = {"A": [_at("FE", "HEM", 5.0, "FE")]}
    with pytest.raises(StageError, match="NOEXISTE"):
        _center(cof, center_atom="NOEXISTE")


# --------------------------------------------------------------------------- #
# 2) default docking box                                                       #
# --------------------------------------------------------------------------- #
def _linear_pdbqt(path, length):
    path.write_text(
        f"ATOM      1  C   LIG A   1    {0.0:8.3f}{0.0:8.3f}{0.0:8.3f}\n"
        f"ATOM      2  C   LIG A   1    {length:8.3f}{0.0:8.3f}{0.0:8.3f}\n",
        encoding="utf-8")
    return path


def test_default_box_grows_with_a_long_ligand(tmp_path):
    from molechestra.s05_dock import _check_ligand_fits, _default_box

    lig = _linear_pdbqt(tmp_path / "lig.pdbqt", 21.7)      # imatinib
    box = _default_box(lig, 1)
    assert box == [30.0, 30.0, 30.0]                     # ceil(21.7 + 2*4)
    _check_ligand_fits(lig, box, 1)                      # no longer aborts


def test_default_box_unchanged_with_a_small_ligand(tmp_path):
    from molechestra.s05_dock import DEFAULT_BOX, _default_box

    lig = _linear_pdbqt(tmp_path / "lig.pdbqt", 8.0)
    assert _default_box(lig, 1) == DEFAULT_BOX


# --------------------------------------------------------------------------- #
# 3) internal gap that --on-gaps model cannot close                            #
# --------------------------------------------------------------------------- #
def _fixer(chains):
    """A fake PDBFixer: chains = {id: [(resname, resid), ...]}."""
    chs = [SimpleNamespace(
        id=cid,
        residues=lambda rs=rs: [SimpleNamespace(name=n, id=str(i))
                                for n, i in rs])
        for cid, rs in chains.items()]
    return SimpleNamespace(topology=SimpleNamespace(chains=lambda: chs))


def test_long_internal_gap_stops_in_separate():
    """1M17: 12 residues after His292, --max-gap 10 -> tleap stitched it at
    4.6 A and only 'validate' stopped."""
    from molechestra.loops import _abort_if_internal_left

    fx = _fixer({"A": [("ALA", 291), ("HIS", 292), ("LEU", 305)]})
    discarded = [("N terminus", (0, 0), 6),
                 ("more than 10 residues", (0, 2), 12),
                 ("C terminus", (0, 3), 3)]
    with pytest.raises(PreflightError) as e:
        _abort_if_internal_left(fx, discarded, 10, None)
    msg = str(e.value)
    assert "HIS292" in msg and "12" in msg
    assert "--max-gap 12" in msg and "--on-gaps ter" in msg


def test_termini_and_discarded_chains_do_not_stop():
    from molechestra.loops import _abort_if_internal_left

    fx = _fixer({"A": [("ALA", 1), ("GLY", 2)],
                 "B": [("ALA", 1), ("HIS", 2), ("LEU", 30)]})
    discarded = [("N terminus", (0, 0), 5),
                 ("more than 10 residues", (1, 2), 27)]
    _abort_if_internal_left(fx, discarded, 10, {"A"})     # B is not included


def test_tleap_with_on_gaps_model_does_not_stitch_a_remaining_gap(tmp_path):
    from molechestra import s09_tleap
    from molechestra.errors import ValidationError

    ctx = SimpleNamespace(args=SimpleNamespace(on_gaps="model"),
                          paths=SimpleNamespace(complex_pdb=tmp_path / "c.pdb"))
    orig = s09_tleap.find_chain_gaps
    s09_tleap.find_chain_gaps = lambda p: [
        {"chain": "A", "res_prev": "HIS292", "res_next": "LEU293",
         "dist": 4.64, "salto": 0}]
    try:
        with pytest.raises(ValidationError, match="on-gaps model"):
            s09_tleap._check_chain_gaps(ctx)
    finally:
        s09_tleap.find_chain_gaps = orig


# --------------------------------------------------------------------------- #
# 4) mini1 on CPU when the engine is a GPU one                                 #
# --------------------------------------------------------------------------- #
def _generate(tmp_path, **extra):
    import argparse

    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.s11_mdinputs import md_inputs
    from molechestra.state import State

    base = {"output": str(tmp_path), "prod_ns": 1.0, "replicas": 1, "ntpr": None,
            "ntwr": None, "ntwx": None, "ntwe": None, "ntwprt": None,
            "engine": "pmemd.cuda", "mini1_engine": None,
            "seeds": None, "no_clean": False, "dt": None, "thermostat": None,
            "gamma_ln": None, "barostat": None, "temp": None, "heat_ps": None,
            "eq_ps": None, "eq_stages": None, "salt_cation": None,
            "salt_anion": None, "chunk_ns": None, "slurm": False,
            "slurm_partition": None, "slurm_time": None, "slurm_gres": None,
            "slurm_cpus": None, "slurm_account": None, "slurm_chain": None,
            "systems": None, "system_name": None}
    base.update(extra)
    md_inputs(Ctx(args=argparse.Namespace(**base), paths=Paths(tmp_path),
                  state=State(tmp_path), work=tmp_path))
    return tmp_path / "run_replicas.sh"


def _fake_bin(d: Path, name: str):
    p = d / name
    p.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)


def _run(sh: Path, tmp_path: Path, binaries, **env_extra):
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    for n in binaries:
        _fake_bin(b, n)
    s = tmp_path / "sis"
    s.mkdir(exist_ok=True)
    for f in ("SYS.prmtop", "SYS.inpcrd"):
        (s / f).write_text("x")
    env = dict(os.environ, CONDA_PREFIX="",
               PATH=f"{b}{os.pathsep}/usr/bin{os.pathsep}/bin", **env_extra)
    return subprocess.run(["bash", str(sh), str(s)], capture_output=True,
                          text=True, env=env, check=False)


def _engine_of(stdout: str, stage: str) -> str:
    line = next(x for x in stdout.splitlines()
                if x.startswith(">>> ") and f"/{stage}.in" in x)
    return line.split()[1]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows/WSL bash")
def test_with_gpu_mini1_runs_on_cpu_and_the_rest_on_gpu(tmp_path):
    sh = _generate(tmp_path)
    r = _run(sh, tmp_path, ["pmemd.cuda", "pmemd", "sander"])
    assert _engine_of(r.stdout, "mini1") == "pmemd"
    assert _engine_of(r.stdout, "mini2") == "pmemd.cuda"
    assert _engine_of(r.stdout, "heat") == "pmemd.cuda"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows/WSL bash")
def test_without_cpu_pmemd_uses_sander(tmp_path):
    sh = _generate(tmp_path)
    r = _run(sh, tmp_path, ["pmemd.cuda", "sander"])
    assert _engine_of(r.stdout, "mini1") == "sander"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows/WSL bash")
def test_mini1_engine_same_and_the_environment_variable(tmp_path):
    sh = _generate(tmp_path, mini1_engine="same")
    r = _run(sh, tmp_path, ["pmemd.cuda", "pmemd"])
    assert _engine_of(r.stdout, "mini1") == "pmemd.cuda"
    # it can be changed at run time without regenerating
    sh = _generate(tmp_path)
    r = _run(sh, tmp_path, ["pmemd.cuda", "pmemd"], MINI1_ENGINE="same")
    assert _engine_of(r.stdout, "mini1") == "pmemd.cuda"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows/WSL bash")
def test_with_cpu_engine_nothing_changes(tmp_path):
    sh = _generate(tmp_path, engine="sander")
    r = _run(sh, tmp_path, ["sander", "pmemd"])
    assert _engine_of(r.stdout, "mini1") == "sander"


def test_mini1_engine_is_recorded_for_reentry():
    """F48: md-inputs must record its flags or re-entering loses them."""
    from molechestra.state import STAGE_ARGS

    assert "mini1_engine" in STAGE_ARGS["md-inputs"]


def test_pdbfixer_minimises_on_cpu_not_on_gpu(tmp_path, monkeypatch):
    """addMissingAtoms without a platform used CUDA: it competed with the MD and
    left the process encoding as ASCII (UnicodeDecodeError in 1M17)."""
    pytest.importorskip("openmm")
    import types

    from molechestra import loops

    seen = {}

    class Fake:
        def __init__(self, filename, platform=None):
            seen["platform"] = platform
            self.missingResidues = {}

        def findMissingResidues(self):
            pass

    monkeypatch.setitem(sys.modules, "pdbfixer",
                        types.SimpleNamespace(PDBFixer=Fake))
    monkeypatch.delenv("OPENMM_DEFAULT_PLATFORM", raising=False)
    loops._build(tmp_path / "x.pdb", 10)
    assert seen["platform"].getName() == "CPU"
    assert os.environ["OPENMM_DEFAULT_PLATFORM"] == "CPU"


# --------------------------------------------------------------------------- #
# 5) a single-stage subcommand inherits the arguments (like 'all --from')      #
# --------------------------------------------------------------------------- #
def test_standalone_md_inputs_does_not_lose_chunks(tmp_path):
    """Regenerating the 3ZDN inputs with 'molechestra md-inputs -o SIS' (to add
    mini1 on CPU) lost --chunk-ns 10 and --ntwprt: a single 50 ns chunk and
    CLEAN=1. Whatever the console does not pass comes from state.json."""
    from molechestra.cli import main

    base = ["md-inputs", "-o", str(tmp_path), "--engine", "sander"]
    assert main([*base, "--prod-ns", "50", "--chunk-ns", "10"]) == 0
    assert "NCHUNK=5" in (tmp_path / "run_replicas.sh").read_text()
    assert main(base) == 0
    sh = (tmp_path / "run_replicas.sh").read_text()
    assert "NCHUNK=5" in sh and "\nCLEAN=0" in sh
    # and the console still wins
    assert main([*base, "--chunk-ns", "25"]) == 0
    assert "NCHUNK=2" in (tmp_path / "run_replicas.sh").read_text()
