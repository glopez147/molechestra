"""Tests for the swappable docking engine (molechestra/dockengines.py).

What is protected here:
  * that the DEFAULT is still vina-cpu (the project validation was done with
    that engine: changing it silently would invalidate it);
  * that the CPU path does not change a single call because the GPU engine exists;
  * that the Vina-GPU binary command line is built correctly (seed included:
    it is the project's reproducibility invariant);
  * that what the binary CANNOT provide (vinardo, another spacing, another
    min_rmsd, max_evals, a box larger than its build limit) aborts BEFORE
    occupying the GPU, and does not return something other than what was asked;
  * F193: that it is detected when the binary prints the affinity with a single
    decimal.

None of them needs a GPU: the binary is simulated with an arbitrary file and
`run_script` is patched.
"""

from __future__ import annotations

import json
from pathlib import Path

import gpu_dock_helpers as _h
import pytest

from molechestra import dockengines, dockparams
from molechestra.errors import PreflightError, StageError


# the three helpers below are shared with the F194/F290/F291 tests
# (tests/gpu_dock_helpers.py): same fake binary, same ligand, same args
_args = _h.args
_fake_binary = _h.fake_binary
_fake_ligand = _h.fake_ligand


# --------------------------------------------------------------------------- #
# The default does not move                                                    #
# --------------------------------------------------------------------------- #
def test_default_engine_is_still_vina_cpu():
    """All of the project's docking validation (Astex, PoseBusters) was done
    with Vina CPU: the default cannot change without redoing it."""
    assert dockengines.DEFAULT_ENGINE == "vina-cpu"
    assert dockparams.resolve(_args()).engine == "vina-cpu"


def test_unknown_engine_aborts_listing_the_available_ones():
    with pytest.raises(PreflightError) as e:
        dockparams.resolve(_args(dock_engine="autodock4"))
    assert "vina-cpu" in str(e.value) and "vina-gpu" in str(e.value)


def test_cpu_path_does_not_touch_the_gpu_engine(tmp_path, monkeypatch):
    """With the default, `_dock_one` must not enter dockengines.dock_one_gpu."""
    from molechestra import s05_dock

    def blow_up(*a, **kw):                      # pragma: no cover
        raise AssertionError("the CPU path called the GPU engine")

    monkeypatch.setattr(dockengines, "dock_one_gpu", blow_up)
    dp = dockparams.resolve(_args())
    with pytest.raises((PreflightError, StageError)):
        # without the 'vina' module installed it is PreflightError; with it,
        # StageError because the receptor is junk. What matters is it did NOT go to the GPU.
        s05_dock._dock_one("r.pdbqt", "l.pdbqt", [0, 0, 0], [20, 20, 20],
                           dp, 42, tmp_path / "out.pdbqt")


# --------------------------------------------------------------------------- #
# Locating the binary                                                          #
# --------------------------------------------------------------------------- #
def test_missing_binary_error_explains_it_is_not_in_conda(monkeypatch):
    monkeypatch.delenv(dockengines.GPU_ENV, raising=False)
    monkeypatch.setattr(dockengines.shutil, "which", lambda _n: None)
    with pytest.raises(PreflightError) as e:
        dockengines.find_gpu_binary(None)
    msg = str(e.value)
    assert "NOT installed with conda" in msg
    assert "make source" in msg          # the build recipe
    assert "--dock-engine vina-cpu" in msg   # the emergency exit


def test_environment_variable_may_point_to_the_directory(tmp_path,
                                                            monkeypatch):
    exe = _fake_binary(tmp_path)
    monkeypatch.setenv(dockengines.GPU_ENV, str(exe.parent))
    assert dockengines.find_gpu_binary(None) == exe.resolve()


def test_without_opencl_kernels_aborts_saying_how_to_build_them(tmp_path):
    exe = _fake_binary(tmp_path)
    (exe.parent / dockengines.GPU_KERNELS[0]).unlink()
    with pytest.raises(PreflightError) as e:
        dockengines.gpu_kernel_dir(exe)
    assert dockengines.GPU_KERNELS[0] in str(e.value)
    assert "make source" in str(e.value)


# --------------------------------------------------------------------------- #
# Command line                                                                 #
# --------------------------------------------------------------------------- #
def test_command_line_carries_the_seed_and_the_kernels(tmp_path):
    exe = _fake_binary(tmp_path)
    dp = dockparams.resolve(_args())
    argv = dockengines.gpu_argv(exe, exe.parent, "rec.pdbqt", "lig.pdbqt",
                                [1.5, 2.5, 3.5], [20, 20, 20], dp, 42,
                                tmp_path / "out.pdbqt")
    assert argv[0] == str(exe)
    # the seed is the reproducibility invariant: it must NOT be missing
    assert argv[argv.index("--seed") + 1] == "42"
    assert argv[argv.index("--opencl_binary_path") + 1] == str(exe.parent)
    assert argv[argv.index("--thread") + 1] == str(
        dockengines.GPU_DEFAULT_THREAD)
    assert argv[argv.index("--num_modes") + 1] == "20"
    assert argv[argv.index("--energy_range") + 1] == "4.0"
    assert argv[argv.index("--center_x") + 1] == "1.5"
    assert argv[argv.index("--size_x") + 1] == "20.0"
    # exhaustiveness does NOT exist in this engine
    assert "--exhaustiveness" not in argv


def test_centre_reaches_the_gpu_engine_without_losing_precision_f195(tmp_path):
    """F195: the centre was passed with 4 decimals while the CPU path receives the
    full float. Measured on 1OWE: truncating it moves the affinity from -8.628 to
    -8.580 kcal/mol (n = 3 per point, range 0.000 in each), i.e. the two
    engines were NOT docking in the same box."""
    exe = _fake_binary(tmp_path)
    dp = dockparams.resolve(_args())
    centre = [22.6405, 15.904818181818182, 32.532863636363636]
    argv = dockengines.gpu_argv(exe, exe.parent, "r", "l", centre,
                                [20, 20, 20], dp, 42, tmp_path / "o.pdbqt")
    for i, axis in enumerate("xyz"):
        passed = float(argv[argv.index(f"--center_{axis}") + 1])
        assert passed == centre[i], f"precision was lost in {axis}"
    assert argv[argv.index("--center_y") + 1] == "15.904818181818182"


def test_without_search_depth_the_binary_heuristic_is_kept(tmp_path):
    """0 = do not pass the option, which is how the binary uses its heuristic
    (main.cpp: 'Using heuristic search_depth')."""
    exe = _fake_binary(tmp_path)
    dp = dockparams.resolve(_args())
    argv = dockengines.gpu_argv(exe, exe.parent, "r", "l", [0, 0, 0],
                                [20, 20, 20], dp, 42, tmp_path / "o.pdbqt")
    assert "--search_depth" not in argv
    dp.gpu_search_depth = 50
    argv = dockengines.gpu_argv(exe, exe.parent, "r", "l", [0, 0, 0],
                                [20, 20, 20], dp, 42, tmp_path / "o.pdbqt")
    assert argv[argv.index("--search_depth") + 1] == "50"


def test_persisted_script_raises_the_stack_and_enters_the_directory(tmp_path):
    """Without 8 MB of stack the binary crashes (upstream README), and it runs
    with cwd in the kernels directory."""
    exe = _fake_binary(tmp_path)
    dp = dockparams.resolve(_args())
    argv = dockengines.gpu_argv(exe, exe.parent, "r", "l", [0, 0, 0],
                                [20, 20, 20], dp, 42, tmp_path / "o.pdbqt")
    sh = dockengines.gpu_script(argv, exe.parent)
    assert f"ulimit -s {dockengines.GPU_STACK_KB}" in sh
    assert "cd " in sh and str(exe.parent) in sh


# --------------------------------------------------------------------------- #
# What the binary CANNOT provide aborts early                                  #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("flag,value,text", [
    ("sf", "vinardo", "--scoring"),
    ("spacing", 0.5, "granularity"),
    ("min_rmsd", 2.0, "min_rmsd"),
    ("max_evals", 1000, "--gpu-search-depth"),
])
def test_what_vina_gpu_does_not_support_aborts_with_the_alternative(
        tmp_path, monkeypatch, flag, value, text):
    exe = _fake_binary(tmp_path)
    monkeypatch.setenv(dockengines.GPU_ENV, str(exe))
    with pytest.raises(PreflightError) as e:
        dockparams.resolve(_args(dock_engine="vina-gpu", **{flag: value}))
    msg = str(e.value)
    assert text in msg
    assert "vina-cpu" in msg          # the way out is always offered


def test_box_larger_than_the_binary_limit_aborts(tmp_path):
    dp = dockparams.resolve(_args())
    dp.engine = "vina-gpu"
    with pytest.raises(PreflightError) as e:
        dockengines.check_gpu_params(dp, [40, 20, 20],
                                     dockengines.GPU_BOX_MAX_SMALL)
    msg = str(e.value)
    assert "SMALL_BOX" in msg and "--gpu-box-limit" in msg
    # declaring a LARGE_BOX binary, the same box passes
    dockengines.check_gpu_params(dp, [40, 20, 20],
                                 dockengines.GPU_BOX_MAX_LARGE)


def test_explicit_exhaustiveness_warns_it_does_not_apply(tmp_path, monkeypatch,
                                                      caplog):
    exe = _fake_binary(tmp_path)
    monkeypatch.setenv(dockengines.GPU_ENV, str(exe))
    with caplog.at_level("WARNING", logger="molechestra"):
        dp = dockparams.resolve(_args(dock_engine="vina-gpu",
                                      exhaustiveness=64))
    assert dp.engine == "vina-gpu"
    assert "DOES NOT APPLY" in caplog.text


# --------------------------------------------------------------------------- #
# Output                                                                       #
# --------------------------------------------------------------------------- #
_OUTPUT = (
    "MODEL 1\n"
    "REMARK VINA RESULT:      -8.628      0.000      0.000\n"
    "ATOM      1  C1  LIG A   1       1.000   2.000   3.000  0.00  0.00"
    "    +0.000 C \n"
    "ENDMDL\n"
    "MODEL 2\n"
    "REMARK VINA RESULT:      -7.950      1.234      2.345\n"
    "ATOM      1  C1  LIG A   1       1.100   2.000   3.000  0.00  0.00"
    "    +0.000 C \n"
    "ENDMDL\n")


def test_parses_affinities_in_file_order():
    assert dockengines.parse_affinities(_OUTPUT) == [-8.628, -7.95]


def test_pdbqt_without_remark_does_not_invent_affinities():
    assert dockengines.parse_affinities("MODEL 1\nENDMDL\n") == []


def test_detects_the_single_decimal_of_vina_gpu_f193():
    """F193: AutoDock-Vina-GPU 2.1 prints the REMARK with setprecision(1), so
    the affinity arrives rounded to 0.1 kcal/mol."""
    assert dockengines.affinity_decimals(_OUTPUT) == 3
    one_decimal = _OUTPUT.replace("-8.628", "-8.6").replace("-7.950", "-8.0")
    assert dockengines.affinity_decimals(one_decimal) == 1


def test_dock_one_gpu_runs_the_script_and_returns_the_affinities(tmp_path,
                                                               monkeypatch):
    exe = _fake_binary(tmp_path)
    dp = dockparams.resolve(_args())
    dp.engine, dp.gpu_bin = "vina-gpu", str(exe)
    out = tmp_path / "dock_out.pdbqt"
    lig = _fake_ligand(tmp_path)          # F233: it must exist
    seen = {}

    def fake_run_script(text, *, stage, work, name, tag=None, **kw):
        seen["text"], seen["name"], seen["stage"] = text, name, stage
        out.write_text(_OUTPUT)
        return None

    monkeypatch.setattr("molechestra.shell.run_script", fake_run_script)
    aff = dockengines.dock_one_gpu("rec.pdbqt", str(lig), [0, 0, 0],
                                   [20, 20, 20], dp, 42, out, tmp_path)
    assert aff == [-8.628, -7.95]
    assert seen["stage"] == "dock"
    assert seen["name"] == "dock_gpu_dock_out"
    assert "--seed 42" in seen["text"]


def test_aborts_if_the_binary_writes_nothing(tmp_path, monkeypatch):
    exe = _fake_binary(tmp_path)
    dp = dockparams.resolve(_args())
    dp.engine, dp.gpu_bin = "vina-gpu", str(exe)
    monkeypatch.setattr("molechestra.shell.run_script",
                        lambda *a, **k: None)
    lig = _fake_ligand(tmp_path)
    with pytest.raises(StageError) as e:
        dockengines.dock_one_gpu("r", str(lig), [0, 0, 0], [20, 20, 20], dp,
                                 42, tmp_path / "not_written.pdbqt", tmp_path)
    assert "did not write" in str(e.value)


def test_stale_pdbqt_is_not_mistaken_for_the_new_one(tmp_path, monkeypatch):
    """parmed and ante-MMPBSA do not overwrite and the leftovers of a failed
    attempt ruin the next: the GPU engine must not read a stale output either."""
    exe = _fake_binary(tmp_path)
    dp = dockparams.resolve(_args())
    dp.engine, dp.gpu_bin = "vina-gpu", str(exe)
    out = tmp_path / "dock_out.pdbqt"
    out.write_text(_OUTPUT)             # leftover from a previous run
    monkeypatch.setattr("molechestra.shell.run_script", lambda *a, **k: None)
    lig = _fake_ligand(tmp_path)
    with pytest.raises(StageError):
        dockengines.dock_one_gpu("r", str(lig), [0, 0, 0], [20, 20, 20], dp,
                                 42, out, tmp_path)


# --------------------------------------------------------------------------- #
# Integration with the stage and with state.json                               #
# --------------------------------------------------------------------------- #
def test_engine_is_recorded_in_state_and_in_the_methods_record(
        tmp_path, monkeypatch):
    from molechestra import s05_dock
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    exe = _fake_binary(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    (work / "receptor.pdbqt").write_text("x")
    (work / "lig.pdbqt").write_text("x")
    (work / "center.json").write_text(json.dumps(
        {"center": [0, 0, 0], "box": [20, 20, 20], "source": "cofactor"}))

    def fake_gpu(receptor, ligand, center, box, dp, seed, out, work,
                 reuse_batch=False):
        out.write_text(_OUTPUT)
        return [-8.628, -7.95]

    monkeypatch.setattr(dockengines, "dock_one_gpu", fake_gpu)
    args = _args(dock_engine="vina-gpu", vina_gpu_bin=str(exe), dock_runs=1)
    args.box = None
    args.no_ligand = False
    ctx = Ctx(args=args, paths=Paths(work), state=State(work), work=work)
    s05_dock.dock(ctx)

    e = json.loads((work / "dock_energies.json").read_text())
    assert "AutoDock-Vina-GPU 2.1" in e["engine"]
    assert e["params"]["engine"] == "vina-gpu"
    assert e["params"]["gpu_thread"] == dockengines.GPU_DEFAULT_THREAD
    # the binary path does NOT go into the methods record (it is machine-specific)
    assert "gpu_bin" not in e["params"]
    # F220: the binary md5 also goes into the RECORD, not only state.json:
    # with the GPU engine it is the only thing identifying WHICH engine ran
    assert len(e["engine_md5"]) == 32
    # F221: neither this file nor dock_compare.json claims an exhaustiveness
    # that did not apply
    assert "exhaustiveness" not in e["params"]
    assert "does not apply" in e["params"]["exhaustiveness_note"]
    comp = json.loads((work / "dock_candidates.json").read_text())
    assert "exhaustiveness" not in comp["candidates"][0]
    assert ctx.state.data["meta"]["dock_engine"] == "vina-gpu"
    reg = ctx.state.data["stages"]["dock"]["extra"]
    assert reg["engine"] == "vina-gpu"
    # the binary IS the engine: its hash is part of the run identity
    assert len(reg["engine_md5"]) == 32


def test_cpu_path_methods_record_is_unchanged():
    """as_dict() of the CPU engine must not be polluted with the GPU fields."""
    d = dockparams.resolve(_args()).as_dict()
    assert d["engine"] == "vina-cpu"
    for k in ("gpu_thread", "gpu_search_depth", "gpu_box_limit", "gpu_bin"):
        assert k not in d


def test_cli_accepts_the_flag_and_the_engine_is_part_of_dock_identity():
    from molechestra import cli
    from molechestra.state import STAGE_ARGS

    p = cli.build_parser()
    a = p.parse_args(["dock", "-o", "w", "--dock-engine", "vina-gpu",
                      "--gpu-thread", "4000", "--gpu-search-depth", "26"])
    assert (a.dock_engine, a.gpu_thread, a.gpu_search_depth) == \
           ("vina-gpu", 4000, 26)
    # if the engine changes the stage must be re-run, not the result reused
    for key in ("dock_engine", "gpu_thread", "gpu_search_depth"):
        assert key in STAGE_ARGS["dock"]


# --------------------------------------------------------------------------- #
# F220: the methods section must name the engine that RAN                      #
# --------------------------------------------------------------------------- #
def _state_dock_gpu(tmp_path, **extra):
    """state.json of a run done with the GPU engine."""
    ex = {"engine": "vina-gpu", "gpu_thread": 8000, "gpu_search_depth": 0,
          "n_poses": 11, "best_affinity": -8.6,
          "engine_md5": "0123456789abcdef0123456789abcdef"}
    ex.update(extra)
    st = {"version": 1,
          "meta": {"dock_engine": "vina-gpu", "dock_box": [20, 20, 20],
                   "dock_center": [22.6405, 15.904818181818182,
                                   32.532863636363636]},
          "stages": {"dock": {"args": {"exhaustiveness": "32", "seed": "42"},
                              "extra": ex}}}
    (tmp_path / "state.json").write_text(json.dumps(st), encoding="utf-8")
    return st


def test_f220_methods_do_not_attribute_the_gpu_run_to_vina_cpu(tmp_path):
    """The text said 'Docking was performed with AutoDock Vina' and cited
    Eberhardt/Trott for a 100 % Vina-GPU run: another executable and another
    local optimiser."""
    from molechestra.methods import CITATIONS, Data, _text

    st = _state_dock_gpu(tmp_path)
    d = Data(tmp_path, st, "en")
    text, citations = _text(d, "en")
    t = " ".join(text)

    assert "AutoDock-Vina-GPU 2.1" in t
    assert "Docking was performed with AutoDock Vina," not in t
    # the parameter that does NOT apply is not printed (F221)
    assert "exhaustiveness" not in t.lower()
    # the ones that DO matter are printed, and the binary identity
    assert "8000" in t
    assert "0123456789abcdef0123456789abcdef" in t
    # and the citation is that of the engine that ran, with its verifiable DOI
    assert "vina-gpu" in citations
    assert "10.1109/TCBB.2024.3467127" in CITATIONS["vina-gpu"]


def test_f220_explicit_search_depth_appears_in_the_methods(tmp_path):
    from molechestra.methods import Data, _text

    st = _state_dock_gpu(tmp_path, gpu_search_depth=26)
    text, _ = _text(Data(tmp_path, st, "en"), "en")
    assert "26" in " ".join(text)


def test_f220_what_is_not_recorded_is_not_invented(tmp_path):
    """A GPU run without a recorded `gpu_thread` leaves the placeholder, not the
    binary default."""
    from molechestra.methods import Data, _text

    st = _state_dock_gpu(tmp_path)
    st["stages"]["dock"]["extra"].pop("gpu_thread")
    text, _ = _text(Data(tmp_path, st, "en"), "en")
    t = " ".join(text)
    assert "TO BE COMPLETED" in t and "8000" not in t


def test_f220_cpu_path_still_says_the_same(tmp_path):
    """The default engine changes neither its text nor its citation."""
    from molechestra.methods import Data, _text

    st = {"version": 1,
          "meta": {"dock_box": [20, 20, 20], "dock_center": [1.0, 2.0, 3.0]},
          "stages": {"dock": {"args": {"exhaustiveness": "32"},
                              "extra": {"n_poses": 20}}}}
    (tmp_path / "state.json").write_text(json.dumps(st), encoding="utf-8")
    text, citations = _text(Data(tmp_path, st, "en"), "en")
    t = " ".join(text)
    assert "Docking was performed with AutoDock Vina" in t
    assert "exhaustiveness 32" in t
    assert "vina" in citations and "vina-gpu" not in citations


# --------------------------------------------------------------------------- #
# F221: no persisted file may claim an exhaustiveness that did not apply      #
# --------------------------------------------------------------------------- #
def test_f221_exhaustiveness_is_not_persisted_with_the_gpu_engine(tmp_path,
                                                             monkeypatch):
    """The --exhaustiveness warning died in the terminal, but
    dock_energies.json (the stage's methods record) stored the number next to
    "engine": "vina-gpu", i.e. it claimed in writing that it had applied."""
    exe = _fake_binary(tmp_path)
    monkeypatch.setenv(dockengines.GPU_ENV, str(exe))
    d = dockparams.resolve(_args(dock_engine="vina-gpu",
                                 exhaustiveness=32)).as_dict()
    assert "exhaustiveness" not in d
    assert "does not apply" in d["exhaustiveness_note"].lower()
    assert "vina-gpu" in d["exhaustiveness_note"]
    # the CPU path still writes it, and without the note
    cpu = dockparams.resolve(_args()).as_dict()
    assert cpu["exhaustiveness"] == 32 and "exhaustiveness_note" not in cpu


# --------------------------------------------------------------------------- #
# F223: what the binary rejects (or what may corrupt its kernel) must         #
# abort BEFORE running, not inside the GPU                                     #
# --------------------------------------------------------------------------- #
def test_f223_thread_below_the_binary_floor_aborts(tmp_path):
    """main.cpp: `throw usage_error("thread must be at least 1000")`. molechestra
    only rejected < 1, so --gpu-thread 500 failed late and inside the binary,
    against the invariant of aborting early and with instructions."""
    dp = dockparams.DockParams(engine="vina-gpu", gpu_thread=500)
    with pytest.raises(PreflightError) as e:
        dockengines.check_gpu_params(dp)
    assert str(dockengines.GPU_THREAD_MIN) in str(e.value)
    # the exact floor does pass
    dp.gpu_thread = dockengines.GPU_THREAD_MIN
    dockengines.check_gpu_params(dp)


@pytest.mark.parametrize("value", [45.0, 100.0, 0.0])
def test_f223_box_limit_matching_no_build_aborts(value):
    """--gpu-box-limit was a declaration without a safety net: any float was
    taken and used as is. Declaring 70 with a -DSMALL_BOX binary makes the
    kernel write outside its fixed-size arrays (kernel2.h,
    MAX_NUM_OF_GRID_MI/MJ/MK), which may return numbers instead of an error. And
    `float(box_limit or 30)` turned an explicit 0 into 30."""
    dp = dockparams.DockParams(engine="vina-gpu", gpu_box_limit=value)
    with pytest.raises(PreflightError) as e:
        dockengines.check_gpu_params(dp)
    assert "--gpu-box-limit" in str(e.value)
    assert "30" in str(e.value) and "70" in str(e.value)


@pytest.mark.parametrize("value", [dockengines.GPU_BOX_MAX_SMALL,
                                   dockengines.GPU_BOX_MAX_LARGE])
def test_f223_both_build_limits_remain_valid(value):
    dp = dockparams.DockParams(engine="vina-gpu", gpu_box_limit=value)
    dockengines.check_gpu_params(dp, [25, 25, 25])


def test_f223_declared_limit_is_honoured_even_if_not_passed_separately():
    """The box is compared against what the user declared, not against the
    default, even if `check_gpu_params` is called without `box_limit`."""
    dp = dockparams.DockParams(engine="vina-gpu",
                               gpu_box_limit=dockengines.GPU_BOX_MAX_LARGE)
    dockengines.check_gpu_params(dp, [40, 20, 20])
    dp.gpu_box_limit = dockengines.GPU_BOX_MAX_SMALL
    with pytest.raises(PreflightError):
        dockengines.check_gpu_params(dp, [40, 20, 20])


# --------------------------------------------------------------------------- #
# F231: the binary is there but does NOT start                                 #
# --------------------------------------------------------------------------- #
def test_f231_binary_that_cannot_load_its_libraries_aborts_with_the_reason(
        tmp_path, monkeypatch):
    """Found by the real Astex run with GPU (2026-11-20).

    The Vina-GPU binary links against the boost it was built with. If that
    boost is not in LD_LIBRARY_PATH, the loader kills it BEFORE main:
    exit code 127 and a stderr saying exactly what is missing. molechestra threw it
    away and repeated three times '[dock] el comando externo fallo con exit code 127.',
    after having prepared the receptor and the ligand. That goes against the
    invariant of failing early and with instructions.
    """
    exe = _fake_binary(tmp_path)
    missing = ("%s: error while loading shared libraries: "
             "libboost_program_options.so.1.77.0: cannot open shared object "
             "file: No such file or directory" % exe)

    def fake_run(argv, **kw):
        import subprocess
        assert str(argv[0]) == str(exe)
        return subprocess.CompletedProcess(argv, 127, "", missing)

    monkeypatch.setattr("subprocess.run", fake_run)
    with pytest.raises(PreflightError) as e:
        dockengines.check_gpu_runnable(exe)
    msg = str(e.value)
    # what the binary said, uninterpreted: it is the datum that solves the case
    assert "libboost_program_options.so.1.77.0" in msg
    assert "127" in msg
    # and the recipe, including the trap that was hard to find
    assert "LD_LIBRARY_PATH" in msg
    assert "conda activate" in msg


def test_f231_binary_that_starts_is_left_alone(tmp_path, monkeypatch):
    exe = _fake_binary(tmp_path)

    def fake_run(argv, **kw):
        import subprocess
        return subprocess.CompletedProcess(argv, 0, "Input:\n", "")

    monkeypatch.setattr("subprocess.run", fake_run)
    assert dockengines.check_gpu_runnable(exe) is None


def test_f231_dock_preflight_checks_that_the_binary_starts(
        tmp_path, monkeypatch):
    """It is not enough for the file to exist: the preflight must RUN it."""
    exe = _fake_binary(tmp_path)
    monkeypatch.setenv(dockengines.GPU_ENV, str(exe))
    calls = []
    monkeypatch.setattr(dockengines, "check_gpu_runnable",
                        lambda b: calls.append(Path(b)))
    from molechestra import preflight
    monkeypatch.setattr(preflight, "check_binaries", lambda *a, **k: None)
    monkeypatch.setattr(preflight, "check_modules", lambda *a, **k: None)
    preflight.for_stage("dock", args=_args(dock_engine="vina-gpu"))
    assert calls == [exe.resolve()]


def test_gpu_defaults_are_the_published_parameters(tmp_path):
    """Table I of Tang et al. (Vina-GPU 2.1, bioRxiv 2023.11.04.565429):
    for AutoDock Vina-GPU 2.1, `thread 8000` and `search depth heuristic`.

    Verified on 2026-11-20 against the paper. It is not a number chosen by
    us: if someone changes it, the published configuration is no longer what
    runs and the validation must be redone (PROJECT 12.22).
    """
    assert dockengines.GPU_DEFAULT_THREAD == 8000
    exe = _fake_binary(tmp_path)
    dp = dockparams.resolve(_args(dock_engine="vina-gpu",
                                  vina_gpu_bin=str(exe)))
    assert dp.gpu_thread == 8000
    # 0 = --search_depth is not passed = binary heuristic = Eq. 8 of the
    # paper (the binary ships rilc_bfgs=1, which is the 1.5 factor)
    assert dp.gpu_search_depth == 0


def test_without_explicit_search_depth_the_option_is_not_passed_to_the_binary(
        tmp_path):
    """If molechestra passed --search_depth, the binary would stop using its
    heuristic and the run would no longer be the published configuration."""
    exe = _fake_binary(tmp_path)
    dp = dockparams.resolve(_args(dock_engine="vina-gpu",
                                  vina_gpu_bin=str(exe)))
    argv = dockengines.gpu_argv(
        exe, tmp_path, "rec.pdbqt", "lig.pdbqt",
        [0, 0, 0], [20, 20, 20], dp, 42, Path("out.pdbqt"))
    assert "--search_depth" not in argv
    assert argv[argv.index("--thread") + 1] == "8000"
