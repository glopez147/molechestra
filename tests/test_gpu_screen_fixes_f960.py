"""F960-F969 - what the review of `--gpu-screen` (F928-F931) found.

The feature was green and the fake binary covered it, but the review found two
BLOCKERS and a row of smaller holes:

  * F960 the identity of a reused pose did not include the LIGAND, so a pose
    of another molecule passed for a result, `--force` did not reach the reuse
    and the lookup ran even for GPU runs that never asked for `--gpu-screen`;
  * F961 the "MEASURED peak of the invocation" was
    `getrusage(RUSAGE_CHILDREN).ru_maxrss`, a historical maximum over EVERY
    child of the process (antechamber, sqm, Psi4, tleap...), not the peak of
    the invocation;
  * F962 one oversized ligand aborted the whole campaign AFTER paying its
    preparation; F963 the flag aborts came after preparing the library;
  * F964 `batch --proteins-file ... --gpu-screen` ignored the flag in silence;
  * F965 `batch --gpu-screen` without `-o` died with a bare `TypeError`;
  * F966 the key hashed the binary but not the compiled kernels;
  * F967 the F9 box check was not applied to the ligands of the batch.

The binary is faked here too (there is no GPU in CI), as in F194 and F928.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from gpu_dock_helpers import OUTPUT, args, fake_binary, gpu_dp
from test_gpu_screen_f928 import _BOX, _CENTER, _FakeBatchRun, _plan, _system

from molechestra import STAGES, dockengines, gpuscreen
from molechestra.errors import PreflightError

_ANOTHER_LIGAND = (
    "ATOM      1  N   UNL     1       1.000   1.000   1.000  "
    "1.00  0.00    -0.300 N\n"
    "ATOM      2  C   UNL     1       2.000   1.000   1.000  "
    "1.00  0.00     0.100 C\n"
)


def _dock(tmp_path, monkeypatch, work, *, ligand=None, seed=42, dp=None,
          reuse_batch=True):
    """`dock_one_gpu` over a system a screening already served.

    Returns (affinities, the names of the invocations of the binary)."""
    called: list[str] = []

    def _spy(text, *, stage, work, name, tag=None, **kw):
        called.append(name)
        (work / "dock_out.pdbqt").write_text(OUTPUT, encoding="utf-8")

    monkeypatch.setattr("molechestra.shell.run_script", _spy)
    aff = dockengines.dock_one_gpu(
        str(work / "receptor.pdbqt"), str(ligand or (work / "lig.pdbqt")),
        _CENTER, _BOX, dp or gpu_dp(fake_binary(tmp_path)), seed,
        work / "dock_out.pdbqt", work, reuse_batch=reuse_batch)
    return aff, called


def _screened(tmp_path, monkeypatch, names=("a",), **kw):
    pl, exe, root = _plan(tmp_path, list(names), **kw)
    monkeypatch.setattr("molechestra.shell.run_script", _FakeBatchRun())
    gpuscreen.run(pl)
    return pl, exe, root


# --------------------------------------------------------------------------- #
# F960: the identity of a reused pose                                          #
# --------------------------------------------------------------------------- #
def test_f960_the_pose_of_another_ligand_is_not_reused(tmp_path, monkeypatch):
    """The repro of the review: re-preparing the ligand (another SMILES,
    another pH, another protonation, another tautomer) used to return the
    poses of the OLD molecule without invoking the binary."""
    pl, _exe, _root = _screened(tmp_path, monkeypatch)
    work = pl.jobs[0].work
    old = gpuscreen.md5_or_none(work / "lig.pdbqt")

    (work / "lig.pdbqt").write_text(_ANOTHER_LIGAND, encoding="utf-8")
    assert gpuscreen.md5_or_none(work / "lig.pdbqt") != old

    _aff, called = _dock(tmp_path, monkeypatch, work)
    assert called, "another molecule is another docking: the binary has to run"
    assert dockengines.LAST_GPU_BATCHED is False


def test_f960_the_same_ligand_still_reuses_the_batch(tmp_path, monkeypatch):
    """The control of the test above: nothing changed -> nothing is run."""
    pl, _exe, _root = _screened(tmp_path, monkeypatch)
    aff, called = _dock(tmp_path, monkeypatch, pl.jobs[0].work)
    assert called == []
    assert aff == [-8.628]
    assert dockengines.LAST_GPU_BATCHED is True


def test_f960_force_does_not_reuse_the_grouped_poses(tmp_path, monkeypatch):
    """`--force` re-docks: it only reached `pipeline.should_skip`, so the
    grouped pass handed it back the old file."""
    pl, _exe, _root = _screened(tmp_path, monkeypatch)
    _aff, called = _dock(tmp_path, monkeypatch, pl.jobs[0].work,
                         reuse_batch=False)
    assert called, "--force has to run the binary again"
    assert dockengines.LAST_GPU_BATCHED is False


def test_f960_without_gpu_screen_the_index_is_not_looked_up(tmp_path,
                                                            monkeypatch):
    """The lookup was unconditional, so it reached GPU runs that never asked
    for the grouped pass. Reuse is opt-in, like the flag (F929)."""
    pl, _exe, _root = _screened(tmp_path, monkeypatch)
    work = pl.jobs[0].work
    called: list[str] = []

    def _spy(text, *, stage, work, name, tag=None, **kw):
        called.append(name)
        (work / "dock_out.pdbqt").write_text(OUTPUT, encoding="utf-8")

    monkeypatch.setattr("molechestra.shell.run_script", _spy)
    # the default of the signature is what `dock` uses without --gpu-screen
    dockengines.dock_one_gpu(
        str(work / "receptor.pdbqt"), str(work / "lig.pdbqt"), _CENTER, _BOX,
        gpu_dp(fake_binary(tmp_path)), 42, work / "dock_out.pdbqt", work)
    assert called


def test_f960_another_batch_composition_invalidates_the_entry(tmp_path,
                                                              monkeypatch):
    """F929 declares that WHICH ligands shared the invocation is part of the
    identity of the result, and it was not checked anywhere."""
    pl, _exe, root = _screened(tmp_path, monkeypatch)
    man = root / "screen" / "seed42" / "batch0001" / "manifest.json"
    data = json.loads(man.read_text(encoding="utf-8"))
    data["ligands"]["l000009.pdbqt"] = {"system": "ghost", "ligand": "x",
                                        "md5": "0" * 32}
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")

    _aff, called = _dock(tmp_path, monkeypatch, pl.jobs[0].work)
    assert called, "the batch is not the one that produced this pose"


def test_f960_without_its_manifest_the_entry_is_not_a_result(tmp_path,
                                                             monkeypatch):
    pl, _exe, root = _screened(tmp_path, monkeypatch)
    (root / "screen" / "seed42" / "batch0001" / "manifest.json").unlink()
    _aff, called = _dock(tmp_path, monkeypatch, pl.jobs[0].work)
    assert called


def test_f960_the_entry_records_the_ligand_and_the_composition(tmp_path,
                                                               monkeypatch):
    pl, _exe, _root = _screened(tmp_path, monkeypatch)
    entry = json.loads((pl.jobs[0].work / gpuscreen.INDEX_NAME)
                       .read_text(encoding="utf-8"))["entries"]["dock_out.pdbqt"]
    assert entry["ligand_md5"] == gpuscreen.md5_or_none(
        pl.jobs[0].work / "lig.pdbqt")
    assert entry["batch_digest"]


# --------------------------------------------------------------------------- #
# F966: the compiled kernels are what computes                                 #
# --------------------------------------------------------------------------- #
def test_f966_the_compiled_kernels_are_part_of_the_key(tmp_path, monkeypatch):
    """`Kernel1_Opt.bin`/`Kernel2_Opt.bin` can be rebuilt for another
    architecture without the host binary changing a byte."""
    pl, exe, _root = _screened(tmp_path, monkeypatch)
    dp = gpu_dp(exe)                   # before touching the kernels
    (exe.parent / dockengines.GPU_KERNELS[0]).write_bytes(b"\x00recompiled")
    _aff, called = _dock(tmp_path, monkeypatch, pl.jobs[0].work, dp=dp)
    assert called, "another kernel is another engine"


def test_f966_the_key_changes_with_the_kernels(tmp_path):
    exe = fake_binary(tmp_path)
    dp = gpu_dp(exe)
    before = gpuscreen.batch_key("rec", _CENTER, _BOX, dp, exe)
    (exe.parent / dockengines.GPU_KERNELS[1]).write_bytes(b"\x00other")
    assert gpuscreen.batch_key("rec", _CENTER, _BOX, dp, exe) != before


# --------------------------------------------------------------------------- #
# F961: the peak of the invocation, measured in isolation                      #
# --------------------------------------------------------------------------- #
def test_f961_the_lying_accumulator_is_gone():
    """`getrusage(RUSAGE_CHILDREN).ru_maxrss` is the maximum over EVERY child
    already waited for and it never goes down: after a 400 MiB child a later
    10 MiB child still reports 400 MiB."""
    assert not hasattr(gpuscreen, "peak_child_rss_mib")


def test_f961_the_peak_is_read_from_the_report_of_that_invocation(tmp_path):
    rep = tmp_path / "peak_rss.txt"
    rep.write_text(
        "\tCommand being timed: \"AutoDock-Vina-GPU-2-1\"\n"
        "\tMaximum resident set size (kbytes): 2097152\n"
        "\tExit status: 0\n", encoding="utf-8")
    assert gpuscreen.peak_rss_mib(rep) == 2048
    assert gpuscreen.peak_rss_mib(tmp_path / "nope.txt") is None
    (tmp_path / "empty.txt").write_text("nothing\n", encoding="utf-8")
    assert gpuscreen.peak_rss_mib(tmp_path / "empty.txt") is None


def test_f961_the_script_asks_the_invocation_for_its_own_peak(tmp_path):
    exe = fake_binary(tmp_path)
    argv = gpuscreen.gpu_batch_argv(exe, exe.parent, "rec.pdbqt",
                                    tmp_path / "in", tmp_path / "out",
                                    _CENTER, _BOX, gpu_dp(exe), 42)
    rep = tmp_path / "peak_rss.txt"
    text = dockengines.gpu_script(argv, exe.parent, rss_report=rep)
    assert f"{dockengines.GNU_TIME} -v -o " in text
    assert "peak_rss.txt" in text
    # without it the single-ligand script does not change at all
    assert dockengines.GNU_TIME not in dockengines.gpu_script(argv, exe.parent)


def test_f961_what_cannot_be_measured_is_not_called_measured(
        tmp_path, monkeypatch, caplog):
    """On a machine without GNU time there is no peak: it is said, the batch
    is NOT resized, and the word MEASURED is not used."""
    monkeypatch.setattr(gpuscreen, "rss_probe", lambda _b: None)
    pl, _exe, _root = _plan(tmp_path, ["a", "b"])
    monkeypatch.setattr("molechestra.shell.run_script", _FakeBatchRun())
    with caplog.at_level("WARNING"):
        report = gpuscreen.run(pl)
    assert report["batches"][0]["peak_rss_mib"] is None
    assert "MEASURED" not in caplog.text
    assert "F961" in caplog.text


# --------------------------------------------------------------------------- #
# F962 / F967: the ligands that cannot go into the batch                       #
# --------------------------------------------------------------------------- #
def _big_ligand(work: Path, atoms: int) -> None:
    (work / "lig.pdbqt").write_text("\n".join(
        ["ROOT"] + ["ATOM  %5d  C   UNL     1       0.000   0.000   0.000  "
                    "1.00  0.00     0.000 C" % i
                    for i in range(1, atoms + 1)]) + "\n", encoding="utf-8")


def test_f962_an_oversized_ligand_is_excluded_not_fatal(tmp_path, caplog):
    """One ligand of 130 atoms used to abort the campaign from inside the
    staging loop, with a PreflightError nothing catches, AFTER the N ligands
    had been prepared (RESP included) and even with --continue-on-error."""
    exe = fake_binary(tmp_path)
    root = tmp_path / "systems"
    good, bad = _system(root, "good"), _system(root, "bad")
    _big_ligand(bad, dockengines.GPU_MAX_ATOMS)
    ns = args(dock_engine="vina-gpu", vina_gpu_bin=str(exe), dock_runs=1,
              box="20,20,20", output=str(root))
    with caplog.at_level("WARNING"):
        pl = gpuscreen.plan([("good", good), ("bad", bad)], ns)
    assert [j.name for j in pl.jobs] == ["good"]
    assert [n for n, _why in pl.skipped] == ["bad"]
    assert "MAX_NUM_OF_ATOMS" in caplog.text


def test_f962_if_no_ligand_can_be_grouped_it_aborts(tmp_path):
    exe = fake_binary(tmp_path)
    root = tmp_path / "systems"
    bad = _system(root, "bad")
    _big_ligand(bad, dockengines.GPU_MAX_ATOMS)
    ns = args(dock_engine="vina-gpu", vina_gpu_bin=str(exe), dock_runs=1,
              box="20,20,20", output=str(root))
    with pytest.raises(PreflightError, match="not one ligand"):
        gpuscreen.plan([("bad", bad)], ns)


def test_f967_a_ligand_that_does_not_fit_the_box_is_excluded(tmp_path, caplog):
    """F9 was applied by the `dock` stage, so a ligand that does not fit the
    shared box was docked anyway inside the batch."""
    exe = fake_binary(tmp_path)
    root = tmp_path / "systems"
    good, wide = _system(root, "good"), _system(root, "wide")
    (wide / "lig.pdbqt").write_text(
        "ATOM      1  C   UNL     1       0.000   0.000   0.000  "
        "1.00  0.00     0.015 C\n"
        "ATOM      2  C   UNL     1      40.000   0.000   0.000  "
        "1.00  0.00     0.015 C\n", encoding="utf-8")
    ns = args(dock_engine="vina-gpu", vina_gpu_bin=str(exe), dock_runs=1,
              box="20,20,20", output=str(root))
    with caplog.at_level("WARNING"):
        pl = gpuscreen.plan([("good", good), ("wide", wide)], ns)
    assert [j.name for j in pl.jobs] == ["good"]
    assert "does not fit" in caplog.text


# --------------------------------------------------------------------------- #
# F963: the flags are judged BEFORE the library is prepared                    #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kw,match", [
    ({"gpu_batch_size": -1}, "gpu-batch-size"),
    ({"gpu_mem_limit": -5}, "gpu-mem-limit"),   # 0 means "not given"
    ({"dock_engine": "vina-cpu"}, "vina-gpu"),
])
def test_f963_check_flags_aborts_without_touching_a_system(kw, match,
                                                           tmp_path):
    base = {"dock_engine": "vina-gpu",
            "vina_gpu_bin": str(fake_binary(tmp_path)),
            "dock_runs": 1, "gpu_screen": True}
    base.update(kw)
    with pytest.raises(PreflightError, match=match):
        gpuscreen.check_flags(args(**base))


def test_f963_batch_checks_the_flags_before_preparing_anything(tmp_path,
                                                               monkeypatch):
    from molechestra import cli
    from molechestra.batch import batch_cmd

    smi = tmp_path / "subs.smi"
    smi.write_text("CCO ethanol\nCCC propane\n", encoding="utf-8")

    def _never(*a, **kw):                    # pragma: no cover - must not run
        raise AssertionError("a system was prepared before the flag was read")

    monkeypatch.setattr("molechestra.pipeline.run_all", _never)
    a = cli.build_parser().parse_args(
        ["batch", "--smiles-file", str(smi), "-o", str(tmp_path / "out"),
         "--dock-engine", "vina-gpu", "--gpu-screen", "--gpu-batch-size", "-3"])
    with pytest.raises(PreflightError, match="gpu-batch-size"):
        batch_cmd(SimpleNamespace(args=a))


# --------------------------------------------------------------------------- #
# F964: N proteins x M substrates                                              #
# --------------------------------------------------------------------------- #
def test_f964_pool_with_gpu_screen_does_not_run_in_silence(tmp_path,
                                                           monkeypatch):
    from molechestra import cli
    from molechestra.batch import batch_cmd

    smi = tmp_path / "subs.smi"
    smi.write_text("CCO ethanol\n", encoding="utf-8")
    prots = tmp_path / "prots"
    prots.mkdir()
    (prots / "P1.pdb").write_text("END\n", encoding="utf-8")

    def _never(ctx):                         # pragma: no cover - must not run
        raise AssertionError("pool ran with --gpu-screen ignored")

    monkeypatch.setattr("molechestra.pool.pool_cmd", _never)
    a = cli.build_parser().parse_args(
        ["batch", "--smiles-file", str(smi), "--proteins-dir", str(prots),
         "-o", str(tmp_path / "out"), "--dock-engine", "vina-gpu",
         "--gpu-screen"])
    with pytest.raises(PreflightError, match="--gpu-screen"):
        batch_cmd(SimpleNamespace(args=a))


# --------------------------------------------------------------------------- #
# F965: one single source of truth for the output folder                       #
# --------------------------------------------------------------------------- #
def test_f965_without_o_the_screening_uses_the_default_of_batch(tmp_path,
                                                                monkeypatch):
    """`batch` falls back to `systems/` and the screening did
    `Path(args.output)` -> `Path(None)` -> a bare TypeError."""
    from molechestra import batch

    exe = fake_binary(tmp_path)
    work = _system(tmp_path / "systems", "a")
    ns = args(dock_engine="vina-gpu", vina_gpu_bin=str(exe), dock_runs=1,
              box="20,20,20", output=None)
    pl = gpuscreen.plan([("a", work)], ns)
    assert pl.root == batch.base_dir(ns) == Path(batch.DEFAULT_OUTPUT)


# --------------------------------------------------------------------------- #
# F968: the docs said 'ligprep' where the code stops at 'recprep'              #
# --------------------------------------------------------------------------- #
def test_f968_the_message_names_the_stage_the_code_stops_at(tmp_path):
    exe = fake_binary(tmp_path)
    work = (tmp_path / "systems" / "a")
    work.mkdir(parents=True)
    ns = args(dock_engine="vina-gpu", vina_gpu_bin=str(exe), dock_runs=1,
              box="20,20,20", output=str(tmp_path / "systems"))
    with pytest.raises(PreflightError) as e:
        gpuscreen.plan([("a", work)], ns)
    assert STAGES[STAGES.index("dock") - 1] in str(e.value)
    assert "ligprep" not in str(e.value)
