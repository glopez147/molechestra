"""F291 - the per-run record of `dock` was overwritten by the asked-for n.

`s05_dock` built each candidate as {"runs": [per-run dicts], **dp.as_dict()}.
`as_dict()` also has a "runs" key (the n ASKED FOR, an int), and it came after,
so the list with each run's seed, affinities and F194 `attempts` never reached
dock_candidates.json. Found on the GPU station (RTX 5080, 2026-11-23) reading the
record of a real `molechestra dock --dock-engine vina-gpu`: "runs": 3, no list.

Consequence for F194: the WARNING said a retry was "in the record
(runs[].attempts)" and it was in no file at all.
"""

from __future__ import annotations

import pytest
from gpu_dock_helpers import OUTPUT, args, fake_binary, run_dock_stage, work_dir

from molechestra import dockengines, s05_dock
from molechestra.errors import StageError


@pytest.fixture(autouse=True)
def _restore_attempts(monkeypatch):
    """LAST_GPU_ATTEMPTS is module state: each test starts from 1 and leaves
    it as it found it."""
    monkeypatch.setattr(dockengines, "LAST_GPU_ATTEMPTS", 1)


def _gpu_args(tmp_path, **kw):
    return args(dock_engine="vina-gpu", vina_gpu_bin=str(fake_binary(tmp_path)),
                **kw)


def test_f291_the_per_run_list_survives_in_dock_candidates(tmp_path,
                                                          monkeypatch):
    work = work_dir(tmp_path)
    seen_seeds = []

    def fake_gpu(receptor, ligand, center, box, dp, seed, out, work,
                 reuse_batch=False):
        seen_seeds.append(seed)
        out.write_text(OUTPUT)
        dockengines.LAST_GPU_ATTEMPTS = 1
        return [-8.628, -7.95]

    monkeypatch.setattr(dockengines, "dock_one_gpu", fake_gpu)
    cand, _e = run_dock_stage(work, _gpu_args(tmp_path, dock_runs=3))
    c = cand["candidates"][0]
    # the asked-for n is still there, as an int
    assert c["runs"] == 3
    # and the per-run list is no longer overwritten by it
    recs = c["run_records"]
    assert isinstance(recs, list) and len(recs) == 3
    assert [r["seed"] for r in recs] == seen_seeds
    assert all(r["attempts"] == 1 for r in recs)
    assert all("top_coords" not in r for r in recs)


def test_f291_a_f194_retry_reaches_both_records(tmp_path, monkeypatch):
    """A retry that worked has to be in the files, not only in the console."""
    work = work_dir(tmp_path)
    calls = {"n": 0}

    def fake_gpu(receptor, ligand, center, box, dp, seed, out, work,
                 reuse_batch=False):
        calls["n"] += 1
        out.write_text(OUTPUT)
        # the 2nd run needed a retry of the binary (F194)
        dockengines.LAST_GPU_ATTEMPTS = 2 if calls["n"] == 2 else 1
        return [-8.628]

    monkeypatch.setattr(dockengines, "dock_one_gpu", fake_gpu)
    cand, e = run_dock_stage(work, _gpu_args(tmp_path, dock_runs=3))
    assert [r["attempts"] for r in cand["candidates"][0]["run_records"]] == \
        [1, 2, 1]
    # the METHODS record carries it too, next to runs_ok / runs_failed
    assert e["runs_attempts"] == [1, 2, 1]


def test_f291_a_failed_run_is_counted_apart_from_the_achieved_ones(
        tmp_path, monkeypatch):
    """2 runs OK + 1 that fails for good: the lists of achieved runs have 2
    entries and the failure goes to runs_failures, not to run_records."""
    work = work_dir(tmp_path)
    calls = {"n": 0}

    def fake_gpu(receptor, ligand, center, box, dp, seed, out, work,
                 reuse_batch=False):
        calls["n"] += 1
        dockengines.LAST_GPU_ATTEMPTS = 1
        if calls["n"] == 2:
            raise StageError("[dock] the external command failed with exit "
                             "code 255.")
        out.write_text(OUTPUT)
        return [-8.628]

    monkeypatch.setattr(dockengines, "dock_one_gpu", fake_gpu)
    cand, e = run_dock_stage(work, _gpu_args(tmp_path, dock_runs=3))
    c = cand["candidates"][0]
    assert len(c["run_records"]) == 2
    assert [r["run"] for r in c["run_records"]] == [1, 3]
    assert len(c["runs_failures"]) == 1
    assert e["runs_ok"] == 2 and e["runs_failed"] == 1
    assert e["runs_attempts"] == [1, 1]


def test_f291_a_run_that_retried_and_then_failed_keeps_its_attempts(
        tmp_path, monkeypatch):
    """The gap of the first fix: a run that went through every F194 retry and
    still failed was written to runs_failures WITHOUT its attempts, so the
    record could not tell an engine that failed once from one that failed
    three times in a row."""
    work = work_dir(tmp_path)
    calls = {"n": 0}

    def fake_gpu(receptor, ligand, center, box, dp, seed, out, work,
                 reuse_batch=False):
        calls["n"] += 1
        if calls["n"] == 2:
            # dock_one_gpu leaves LAST_GPU_ATTEMPTS at the attempt it was on
            dockengines.LAST_GPU_ATTEMPTS = dockengines.GPU_RETRY_ATTEMPTS
            raise StageError("[dock] ... Err-6:CL_OUT_OF_HOST_MEMORY")
        dockengines.LAST_GPU_ATTEMPTS = 1
        out.write_text(OUTPUT)
        return [-8.628]

    monkeypatch.setattr(dockengines, "dock_one_gpu", fake_gpu)
    _cand, e = run_dock_stage(work, _gpu_args(tmp_path, dock_runs=3))
    (failure,) = e["runs_failures"]
    assert failure["run"] == 2
    assert failure["attempts"] == dockengines.GPU_RETRY_ATTEMPTS


def test_f291_with_several_boxes_the_methods_record_is_the_winners(
        tmp_path, monkeypatch):
    work = work_dir(tmp_path, candidates=[
        {"rank": 1, "center": [0, 0, 0], "box": [20, 20, 20]},
        {"rank": 2, "center": [5, 5, 5], "box": [20, 20, 20]}])

    def fake_gpu(receptor, ligand, center, box, dp, seed, out, work,
                 reuse_batch=False):
        out.write_text(OUTPUT)
        if center == [0, 0, 0]:
            dockengines.LAST_GPU_ATTEMPTS = 1
            return [-6.0]
        # box #2 wins and its first run needed one retry
        dockengines.LAST_GPU_ATTEMPTS = 2 if out.name.endswith("run1.pdbqt") \
            else 1
        return [-9.0]

    monkeypatch.setattr(dockengines, "dock_one_gpu", fake_gpu)
    cand, e = run_dock_stage(work, _gpu_args(tmp_path, dock_runs=2))
    assert cand["chosen_rank"] == 2
    by_rank = {c["rank"]: c for c in cand["candidates"]}
    assert [r["attempts"] for r in by_rank[1]["run_records"]] == [1, 1]
    assert [r["attempts"] for r in by_rank[2]["run_records"]] == [2, 1]
    assert e["runs_attempts"] == [2, 1]


def test_f291_cpu_engine_records_one_attempt_per_run(tmp_path, monkeypatch):
    """The CPU engine never retries: the record says 1, whatever a previous GPU
    run left in the module state."""
    work = work_dir(tmp_path)
    monkeypatch.setattr(dockengines, "LAST_GPU_ATTEMPTS", 3)

    def fake_cpu(receptor, ligand, center, box, dp, seed, out, **kw):
        out.write_text(OUTPUT)
        return [-8.618]

    monkeypatch.setattr(s05_dock, "_dock_one", fake_cpu)
    cand, e = run_dock_stage(work, args(dock_runs=3))
    assert [r["attempts"] for r in cand["candidates"][0]["run_records"]] == \
        [1, 1, 1]
    assert e["runs_attempts"] == [1, 1, 1]
