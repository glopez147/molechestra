"""F928-F931 - screening of thousands of ligands with the GPU engine.

With `--dock-engine vina-gpu` the `batch` command used to run ONE process of
AutoDock-Vina-GPU 2.1 per ligand: ~11 450 MiB of GPU taken and the affinity
grids of the receptor rebuilt N times, when the binary accepts a whole
directory of ligands in one invocation (`--ligand_directory`, documented
upstream). What these tests pin down:

  * the grouped argv is the single-ligand one with `--ligand_directory` /
    `--output_directory` in place of `--ligand` / `--out`, and no trailing
    separator (main.cpp concatenates strings to name the outputs);
  * the poses of the batch end up in each system at the exact path the `dock`
    stage asks for, with an index saying where they came from;
  * `dock_one_gpu` uses that index ONLY if the seed and the key (receptor,
    centre, box, parameters, binary) are the ones it is being asked about,
    and otherwise invokes the binary, as before;
  * a ligand the binary did not return is reported and gets no entry: the
    stage will run it on its own, nothing is lost in silence;
  * the batch size is bounded and shrinks when the MEASURED peak does not fit
    in the memory budget (F930);
  * the hard limits of the compiled kernel (atoms, torsions) abort before the
    GPU instead of being swallowed mid-batch (F931).

The binary is faked (there is no GPU in CI), exactly as in the tests of F194.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest
from gpu_dock_helpers import OUTPUT, args, fake_binary, fake_ligand, gpu_dp

from molechestra import dockengines, gpuscreen
from molechestra.errors import PreflightError, StageError

_CENTER = [1.0, 2.0, 3.0]
_BOX = [20.0, 20.0, 20.0]


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def _system(root, name, center=_CENTER, box=_BOX, receptor="REC"):
    """A directory prepared up to 'ligprep', as `gpuscreen.plan` reads it."""
    work = root / name
    work.mkdir(parents=True)
    (work / "receptor.pdbqt").write_text(receptor, encoding="utf-8")
    (work / "lig.pdbqt").write_text(
        "ATOM      1  C   UNL     1      -4.219   1.004  -1.303  "
        "1.00  0.00     0.015 C\n", encoding="utf-8")
    (work / "center.json").write_text(json.dumps(
        {"center": center, "box": box, "source": "test"}), encoding="utf-8")
    return work


def _plan(tmp_path, names, **kw):
    exe = fake_binary(tmp_path)
    root = tmp_path / "systems"
    systems = []
    for n in names:
        work = _system(root, n, **{k: v for k, v in kw.items()
                                   if k in ("center", "box", "receptor")})
        systems.append((n, work))
    ns = args(dock_engine="vina-gpu", vina_gpu_bin=str(exe), dock_runs=1,
              box="20,20,20", output=str(root),
              **{k: v for k, v in kw.items()
                 if k in ("gpu_batch_size", "gpu_mem_limit")})
    return gpuscreen.plan(systems, ns), exe, root


class _FakeBatchRun:
    """`run_script` stand-in: writes `<stem>_out.pdbqt` for every staged
    ligand, as the binary does. `skip` names the staged files it leaves
    without an answer (the upstream 'Skipping this ligand' case)."""

    def __init__(self, skip=(), fail_times=0, error=None):
        self.skip, self.calls, self.scripts = set(skip), 0, []
        self.fail_times, self.error = fail_times, error

    def __call__(self, text, *, stage, work, name, tag=None, **kw):
        self.calls += 1
        self.scripts.append(text)
        if self.calls <= self.fail_times:
            raise StageError(self.error or "boom")
        opts = _options(text)
        in_dir = Path(opts["--ligand_directory"])
        out_dir = Path(opts["--output_directory"])
        for lig in sorted(in_dir.iterdir()):
            if lig.name in self.skip:
                continue
            (out_dir / (lig.stem + gpuscreen.OUT_SUFFIX)).write_text(
                OUTPUT, encoding="utf-8")


def _options(script_text: str) -> dict:
    """The `--option value` pairs of the persisted .sh."""
    words = shlex.split(script_text.replace("\\\n", " "))
    return {w: words[i + 1] for i, w in enumerate(words)
            if w.startswith("--") and i + 1 < len(words)}


# --------------------------------------------------------------------------- #
# The command line of a grouped invocation                                     #
# --------------------------------------------------------------------------- #
def test_f928_the_grouped_argv_uses_the_two_directories(tmp_path):
    exe = fake_binary(tmp_path)
    dp = gpu_dp(exe)
    argv = gpuscreen.gpu_batch_argv(
        exe, exe.parent, "rec.pdbqt", tmp_path / "in", tmp_path / "out",
        _CENTER, _BOX, dp, 42)
    assert "--ligand_directory" in argv and "--output_directory" in argv
    # main.cpp refuses both at once ("Can not define ligand and
    # ligand_directory at the same time") and ignores --out in this mode
    assert "--ligand" not in argv and "--out" not in argv
    assert argv[argv.index("--seed") + 1] == "42"


def test_f928_the_directories_go_without_a_trailing_separator(tmp_path):
    """main.cpp builds the output path as `out_dir + <rest of the input
    path>`, and that `<rest>` only starts with the separator if the input
    directory was given without one."""
    exe = fake_binary(tmp_path)
    argv = gpuscreen.gpu_batch_argv(
        exe, exe.parent, "rec.pdbqt", tmp_path / "in", tmp_path / "out",
        _CENTER, _BOX, gpu_dp(exe), 42)
    for flag in ("--ligand_directory", "--output_directory"):
        assert not argv[argv.index(flag) + 1].endswith(("/", "\\"))


# --------------------------------------------------------------------------- #
# One invocation for the whole batch                                           #
# --------------------------------------------------------------------------- #
def test_f928_one_invocation_serves_every_ligand(tmp_path, monkeypatch):
    pl, _exe, _root = _plan(tmp_path, ["a", "b", "c"])
    runner = _FakeBatchRun()
    monkeypatch.setattr("molechestra.shell.run_script", runner)
    report = gpuscreen.run(pl)
    assert runner.calls == 1, "3 ligands have to cost ONE process, not 3"
    assert report["missing"] == []
    for job in pl.jobs:
        assert (job.work / "dock_out.pdbqt").is_file()
        index = json.loads((job.work / gpuscreen.INDEX_NAME).read_text())
        assert index["entries"]["dock_out.pdbqt"]["batch_size"] == 3


def test_f928_the_batch_size_bounds_the_invocations(tmp_path, monkeypatch):
    pl, _exe, _root = _plan(tmp_path, [f"s{i}" for i in range(5)],
                            gpu_batch_size=2)
    runner = _FakeBatchRun()
    monkeypatch.setattr("molechestra.shell.run_script", runner)
    report = gpuscreen.run(pl)
    assert runner.calls == 3        # 2 + 2 + 1
    assert report["invocations"] == 3
    assert report["missing"] == []


def test_f928_a_ligand_the_binary_skipped_is_reported_not_lost(
        tmp_path, monkeypatch, caplog):
    pl, _exe, _root = _plan(tmp_path, ["a", "b"])
    # the second staged ligand comes back without an answer
    runner = _FakeBatchRun(skip={"l000002.pdbqt"})
    monkeypatch.setattr("molechestra.shell.run_script", runner)
    with caplog.at_level("WARNING"):
        report = gpuscreen.run(pl)
    assert [m["ligand"] for m in report["missing"]] == ["b"]
    assert "F928" in caplog.text
    # and, above all, no entry: the stage will dock it on its own
    assert not (pl.jobs[1].work / gpuscreen.INDEX_NAME).exists()


def test_f928_a_batch_that_fails_leaves_no_entry(tmp_path, monkeypatch):
    pl, _exe, _root = _plan(tmp_path, ["a", "b"])
    runner = _FakeBatchRun(fail_times=dockengines.GPU_RETRY_ATTEMPTS,
                           error="boom")
    monkeypatch.setattr("molechestra.shell.run_script", runner)
    report = gpuscreen.run(pl)
    assert len(report["missing"]) == 2
    assert not (pl.jobs[0].work / gpuscreen.INDEX_NAME).exists()


def test_f928_the_manifest_records_what_was_handed_over(tmp_path, monkeypatch):
    """F929: the random stream is shared inside an invocation, so WHICH
    ligands were in the batch is part of the identity of the result."""
    pl, _exe, root = _plan(tmp_path, ["a", "b"])
    monkeypatch.setattr("molechestra.shell.run_script", _FakeBatchRun())
    gpuscreen.run(pl)
    manifest = json.loads(
        (root / "screen" / "seed42" / "batch0001" / "manifest.json").read_text())
    assert set(manifest["ligands"]) == {"l000001.pdbqt", "l000002.pdbqt"}
    assert manifest["ligands"]["l000001.pdbqt"]["system"] == "a"
    assert manifest["ligands"]["l000001.pdbqt"]["md5"]
    assert "F929" in manifest["order_note"]


# --------------------------------------------------------------------------- #
# What the dock stage does with the batch                                      #
# --------------------------------------------------------------------------- #
def _dock_once(tmp_path, monkeypatch, work, seed=42, box=None, center=None):
    """`dock_one_gpu` over a system the batch already served."""
    called = []

    def _never(text, *, stage, work, name, tag=None, **kw):
        called.append(name)
        (work / "dock_out.pdbqt").write_text(OUTPUT, encoding="utf-8")

    monkeypatch.setattr("molechestra.shell.run_script", _never)
    dp = gpu_dp(fake_binary(tmp_path))
    # reuse_batch=True is what the stage passes with --gpu-screen (F960): the
    # grouped poses are never taken by a run that did not ask for them
    aff = dockengines.dock_one_gpu(
        str(work / "receptor.pdbqt"), str(fake_ligand(tmp_path)),
        center or _CENTER, box or _BOX, dp, seed,
        work / "dock_out.pdbqt", work, reuse_batch=True)
    return aff, called


def test_f928_the_stage_reuses_the_batch_and_does_not_invoke_the_binary(
        tmp_path, monkeypatch):
    pl, _exe, _root = _plan(tmp_path, ["a"])
    monkeypatch.setattr("molechestra.shell.run_script", _FakeBatchRun())
    gpuscreen.run(pl)
    aff, called = _dock_once(tmp_path, monkeypatch, pl.jobs[0].work)
    assert called == [], "the poses were already there: nothing to run"
    assert aff == [-8.628]
    assert dockengines.LAST_GPU_BATCHED is True
    assert dockengines.LAST_GPU_ATTEMPTS == 1


def test_f928_another_seed_does_not_take_the_batch_poses(
        tmp_path, monkeypatch):
    pl, _exe, _root = _plan(tmp_path, ["a"])
    monkeypatch.setattr("molechestra.shell.run_script", _FakeBatchRun())
    gpuscreen.run(pl)
    _aff, called = _dock_once(tmp_path, monkeypatch, pl.jobs[0].work, seed=7)
    assert called, "another seed is another run: the binary has to run"
    assert dockengines.LAST_GPU_BATCHED is False


def test_f928_another_box_does_not_take_the_batch_poses(
        tmp_path, monkeypatch):
    pl, _exe, _root = _plan(tmp_path, ["a"])
    monkeypatch.setattr("molechestra.shell.run_script", _FakeBatchRun())
    gpuscreen.run(pl)
    _aff, called = _dock_once(tmp_path, monkeypatch, pl.jobs[0].work,
                              box=[22.0, 20.0, 20.0])
    assert called, "another box is another docking"


def test_f928_a_pose_file_without_an_index_is_not_taken(
        tmp_path, monkeypatch):
    """The leftover of an earlier run is not a result (the same gotcha as
    parmed/ante-MMPBSA)."""
    pl, _exe, _root = _plan(tmp_path, ["a"])
    work = pl.jobs[0].work
    (work / "dock_out.pdbqt").write_text(OUTPUT, encoding="utf-8")
    _aff, called = _dock_once(tmp_path, monkeypatch, work)
    assert called


# --------------------------------------------------------------------------- #
# The screening has to BE one screening                                        #
# --------------------------------------------------------------------------- #
def test_f928_different_centres_abort_instead_of_docking_elsewhere(tmp_path):
    exe = fake_binary(tmp_path)
    root = tmp_path / "systems"
    systems = [("a", _system(root, "a")),
               ("b", _system(root, "b", center=[9.0, 9.0, 9.0]))]
    ns = args(dock_engine="vina-gpu", vina_gpu_bin=str(exe), dock_runs=1,
              box="20,20,20", output=str(root))
    with pytest.raises(PreflightError, match="centre"):
        gpuscreen.plan(systems, ns)


def test_f928_a_different_receptor_aborts(tmp_path):
    exe = fake_binary(tmp_path)
    root = tmp_path / "systems"
    systems = [("a", _system(root, "a")),
               ("b", _system(root, "b", receptor="ANOTHER"))]
    ns = args(dock_engine="vina-gpu", vina_gpu_bin=str(exe), dock_runs=1,
              box="20,20,20", output=str(root))
    with pytest.raises(PreflightError, match="receptor"):
        gpuscreen.plan(systems, ns)


def test_f928_several_candidate_boxes_abort(tmp_path):
    exe = fake_binary(tmp_path)
    root = tmp_path / "systems"
    work = _system(root, "a")
    (work / "center.json").write_text(json.dumps({"candidates": [
        {"rank": 1, "center": _CENTER, "box": _BOX},
        {"rank": 2, "center": [8, 8, 8], "box": _BOX}]}), encoding="utf-8")
    ns = args(dock_engine="vina-gpu", vina_gpu_bin=str(exe), dock_runs=1,
              box="20,20,20", output=str(root))
    with pytest.raises(PreflightError, match="candidate boxes"):
        gpuscreen.plan([("a", work)], ns)


def test_f928_the_cpu_engine_has_no_grouped_invocation(tmp_path):
    root = tmp_path / "systems"
    work = _system(root, "a")
    ns = args(dock_runs=1, box="20,20,20", output=str(root))
    with pytest.raises(PreflightError, match="vina-gpu"):
        gpuscreen.plan([("a", work)], ns)


# --------------------------------------------------------------------------- #
# F930: the memory budget                                                      #
# --------------------------------------------------------------------------- #
def test_f930_a_measured_peak_over_the_budget_shrinks_the_batch(caplog):
    with caplog.at_level("WARNING"):
        # 200 ligands peaked at 4000 MiB (20 MiB each) and the budget is 1000
        assert gpuscreen._resize(200, 200, 4000, 1000) == 50
    assert "F930" in caplog.text


def test_f930_the_batch_never_grows_above_what_was_asked_for():
    assert gpuscreen._resize(10, 10, 10, 100000) == 10


def test_f930_without_a_measurement_the_size_does_not_change():
    assert gpuscreen._resize(200, 200, None, 4000) == 200
    assert gpuscreen._resize(200, 200, 4000, None) == 200


def test_f930_memavailable_is_read_not_estimated(tmp_path, monkeypatch):
    fake = tmp_path / "meminfo"
    fake.write_text("MemTotal:       32000000 kB\n"
                    "MemFree:         1000000 kB\n"
                    "MemAvailable:    2097152 kB\n", encoding="utf-8")
    monkeypatch.setattr(gpuscreen, "Path",
                        lambda p, _f=fake: _f if "meminfo" in str(p)
                        else Path(p))
    assert gpuscreen.host_available_mib() == 2048


# --------------------------------------------------------------------------- #
# F931: the hard limits of the compiled kernel                                 #
# --------------------------------------------------------------------------- #
def _pdbqt(atoms: int, torsions: int = 0) -> str:
    lines = ["ROOT"]
    lines += ["ATOM  %5d  C   UNL     1       0.000   0.000   0.000  "
              "1.00  0.00     0.000 C" % i for i in range(1, atoms + 1)]
    lines += [f"BRANCH {i} {i + 1}" for i in range(1, torsions + 1)]
    return "\n".join(lines) + "\n"


def test_f931_a_ligand_over_max_num_of_atoms_aborts_before_the_gpu():
    with pytest.raises(PreflightError, match="MAX_NUM_OF_ATOMS"):
        dockengines.check_gpu_ligand_size(
            _pdbqt(dockengines.GPU_MAX_ATOMS), "big.pdbqt")


def test_f931_the_check_is_the_one_of_the_binary_greater_or_equal():
    """`if (m.atoms.size() >= MAX_NUM_OF_ATOMS) throw`: 129 goes through,
    130 does not."""
    dockengines.check_gpu_ligand_size(
        _pdbqt(dockengines.GPU_MAX_ATOMS - 1), "ok.pdbqt")


def test_f931_too_many_torsions_abort():
    with pytest.raises(PreflightError, match="MAX_NUM_OF_LIG_TORSION"):
        dockengines.check_gpu_ligand_size(
            _pdbqt(10, dockengines.GPU_MAX_TORSIONS), "flexible.pdbqt")


def test_f931_atoms_and_torsions_are_counted_as_the_binary_counts_them():
    assert dockengines.gpu_ligand_size(_pdbqt(7, 3)) == (7, 3)
