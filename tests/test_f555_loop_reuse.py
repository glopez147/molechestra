"""F555/F556: the modelled loop of a system is made once and reused.

F555 (project decision, 2026-12-07): "once a loop is made for a system,
always use the same one in that system". Before F555 every run of 'separate'
with --on-gaps model rebuilt the loop from scratch, and (F556) PDBFixer gave a
different loop each time: 3ZDN chain A, gap 32-39, 5 runs in one process and 5
in separate processes, 10 different md5 of the new atoms (ANALISIS.md F556).

The model is kept in the work dir (`paths.loops_model_pdb`) with its
provenance (`paths.loops_model_json`, also in state.json): what went into it
(sha256 of full.pdb before the loops, --max-gap, attempts, seed). A re-run
with the same key reuses it; a changed key re-models and says so; the
--remodel-loops flag forces a new model; a model edited on disk aborts.
"""

from __future__ import annotations

import logging
import types

import pytest

from molechestra import loops
from molechestra.errors import PreflightError
from molechestra.paths import Paths

CRYSTAL = "ATOM      1  N   ALA A  31       0.000   0.000   0.000  1.00  0.00           N\n"


def _ctx(tmp_path, **kw):
    args = types.SimpleNamespace(on_gaps="model", max_gap=None, chains=None,
                                 remodel_loops=False)
    for k, v in kw.items():
        setattr(args, k, v)
    return types.SimpleNamespace(args=args, paths=Paths(tmp_path),
                                 work=tmp_path)


@pytest.fixture
def fake_modeller(monkeypatch):
    """A model_missing_loops that writes a DIFFERENT model on every call, the
    way PDBFixer without a seed did."""
    calls = []

    def fake(input_pdb, output_pdb, max_len=10, attempts=8, chains=None,
             seed=None):
        calls.append({"max_len": max_len, "seed": seed})
        output_pdb.write_text(f"ATOM model {len(calls)}\n", encoding="utf-8")
        return {"modelados": [[[0, 31], 8]], "descartados": [],
                "n_residuos": 8,
                "qc": {"intentos": [], "elegido": 1}, "seed": seed}

    monkeypatch.setattr(loops, "model_missing_loops", fake)
    return calls


def _separate_once(ctx, crystal=CRYSTAL):
    """What 'separate' does each run: gemmi rewrites full.pdb from the
    structure, then the loops step."""
    from molechestra.s01_separate import _model_loops_if_asked
    ctx.paths.full_pdb.write_text(crystal, encoding="utf-8")
    return _model_loops_if_asked(ctx)


def test_f555_the_loop_model_is_reused_for_the_same_system(tmp_path,
                                                            fake_modeller):
    ctx = _ctx(tmp_path)
    first = _separate_once(ctx)
    model_1 = ctx.paths.full_pdb.read_text(encoding="utf-8")
    second = _separate_once(ctx)
    assert len(fake_modeller) == 1                 # modelled only once
    assert ctx.paths.full_pdb.read_text(encoding="utf-8") == model_1
    assert ctx.paths.full_pdb.with_suffix(".pdb.pre-loops").read_text(
        encoding="utf-8") == CRYSTAL
    assert not first.get("reused") and second["reused"] is True
    assert second["provenance"]["model_sha256"] == \
        first["provenance"]["model_sha256"]


def test_f555_the_model_and_its_provenance_live_in_the_work_dir(
        tmp_path, fake_modeller):
    import json

    ctx = _ctx(tmp_path)
    info = _separate_once(ctx)
    p = ctx.paths
    assert p.loops_model_pdb.parent == tmp_path
    assert p.loops_model_pdb.read_text(encoding="utf-8") == "ATOM model 1\n"
    prov = json.loads(p.loops_model_json.read_text(encoding="utf-8"))
    assert {k: v for k, v in prov.items() if k != "info"} == info["provenance"]
    assert prov["info"]["n_residuos"] == 8
    assert prov["key"]["max_gap"] == loops.DEFAULT_MAX_GAP
    assert prov["key"]["seed"] == loops.LOOP_SEED
    assert len(prov["key"]["input_sha256"]) == 64


def test_f555_a_changed_input_remodels_and_says_so(tmp_path, fake_modeller,
                                                    caplog):
    ctx = _ctx(tmp_path)
    _separate_once(ctx)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        info = _separate_once(ctx, crystal=CRYSTAL.replace("0.000", "1.000", 1))
    assert len(fake_modeller) == 2
    assert not info.get("reused")
    assert ctx.paths.full_pdb.read_text(encoding="utf-8") == "ATOM model 2\n"
    assert "re-modelled" in caplog.text and "input structure" in caplog.text


def test_f555_a_changed_max_gap_remodels_and_says_so(tmp_path, fake_modeller,
                                                     caplog):
    ctx = _ctx(tmp_path)
    _separate_once(ctx)
    ctx.args.max_gap = 12
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _separate_once(ctx)
    assert len(fake_modeller) == 2
    assert fake_modeller[-1]["max_len"] == 12
    assert "max_gap" in caplog.text


def test_f555_remodel_loops_forces_a_new_model(tmp_path, fake_modeller,
                                               caplog):
    ctx = _ctx(tmp_path)
    _separate_once(ctx)
    ctx.args.remodel_loops = True
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _separate_once(ctx)
    assert len(fake_modeller) == 2
    assert "--remodel-loops" in caplog.text


def test_f555_a_model_edited_on_disk_aborts(tmp_path, fake_modeller):
    ctx = _ctx(tmp_path)
    _separate_once(ctx)
    ctx.paths.loops_model_pdb.write_text("ATOM edited by hand\n",
                                         encoding="utf-8")
    with pytest.raises(PreflightError, match="--remodel-loops"):
        _separate_once(ctx)
    assert len(fake_modeller) == 1


def test_f555_nothing_to_model_keeps_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(loops, "model_missing_loops",
                        lambda *a, **k: {"modelados": [], "descartados": [],
                                         "n_residuos": 0})
    ctx = _ctx(tmp_path)
    _separate_once(ctx)
    assert not ctx.paths.loops_model_pdb.exists()
    assert ctx.paths.full_pdb.read_text(encoding="utf-8") == CRYSTAL


def test_f555_remodel_loops_is_a_flag_of_separate():
    from molechestra.cli import build_parser

    ns = build_parser().parse_args(
        ["separate", "--structure", "x.cif", "--remodel-loops"])
    assert ns.remodel_loops is True


# --------------------------------------------------------------------------- #
# F556: PDBFixer gets a fixed seed, a different one per attempt               #
# --------------------------------------------------------------------------- #
def test_f556_each_attempt_gets_its_own_fixed_seed(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("openmm")
    seeds = []

    def build(e, m, seed=None):
        seeds.append(seed)
        f = types.SimpleNamespace(topology=None, positions=[len(seeds)])
        return f, {(0, 3): ["GLY"]}, [], {"k"}, set()

    import openmm.app
    monkeypatch.setattr(loops, "_build", build)
    monkeypatch.setattr(loops, "_angstrom", lambda p: np.zeros((0, 3)))
    monkeypatch.setattr(loops, "_refine", lambda *a, **k: (1.0, []))
    monkeypatch.setattr(loops, "check_model",
                        lambda *a: {"d": [], "cis": [], "choques": []})
    monkeypatch.setattr(openmm.app.PDBFile, "writeFile",
                        staticmethod(lambda t, p, fh, keepIds=True:
                                     fh.write("X")))
    info = loops.model_missing_loops(tmp_path / "e.pdb", tmp_path / "s.pdb",
                                     attempts=3, seed=42)
    assert seeds == [42, 43, 44]
    assert info["seed"] == 42
    assert [a["seed"] for a in info["qc"]["intentos"]] == [42, 43, 44]


def test_f556_build_passes_the_seed_to_add_missing_atoms(tmp_path,
                                                         monkeypatch):
    pytest.importorskip("openmm")
    import sys

    seen = {}

    class Fake:
        def __init__(self, filename, platform=None):
            self.missingResidues = {(0, 1): ["GLY"]}
            chain = types.SimpleNamespace(residues=lambda: iter([1, 2]))
            self.topology = types.SimpleNamespace(
                chains=lambda: iter([chain]), residues=lambda: iter([]),
                atoms=lambda: iter([]))

        def findMissingResidues(self):
            pass

        def findMissingAtoms(self):
            pass

        def addMissingAtoms(self, seed=None):
            seen["seed"] = seed

    monkeypatch.setitem(sys.modules, "pdbfixer",
                        types.SimpleNamespace(PDBFixer=Fake))
    loops._build(tmp_path / "x.pdb", 10, seed=1234)
    assert seen["seed"] == 1234


def test_f556_the_cpu_platform_runs_a_fixed_number_of_threads():
    """Same seed, 1/2/4 threads: three different loops (ANALISIS.md F556)."""
    seen = {}

    class FakePlatform:
        def setPropertyDefaultValue(self, name, value):
            seen[name] = value

    class FakeCls:
        @staticmethod
        def getPlatformByName(name):
            seen["name"] = name
            return FakePlatform()

    loops._cpu_platform(FakeCls)
    assert seen == {"name": "CPU", "Threads": str(loops.LOOP_CPU_THREADS)}


def test_f556_the_loop_runs_openmm_on_one_thread():
    """With 4 threads the NonbondedForce minimisations of the refinement
    (addHydrogens' own included) gave different results from the SAME input
    in two processes; with 1 thread, identical bit for bit (ANALISIS.md
    F556)."""
    assert loops.LOOP_CPU_THREADS == 1


def test_f556_the_refinement_seeds_the_hydrogens_of_modeller(monkeypatch):
    """OpenMM's Modeller.addHydrogens puts each new H at a position drawn
    from Python's global `random` (openmm/app/modeller.py, 8.2) before a
    50-step minimisation: with the PDBFixer model already identical, four
    processes gave four different refined loops. The draw is seeded with the
    attempt's seed, and the caller's random state is left as it was."""
    pytest.importorskip("openmm")
    import random

    import openmm.app

    drawn = []

    class Stop(Exception):
        pass

    class FakeModeller:
        def __init__(self, topology, positions):
            self.topology = types.SimpleNamespace(residues=lambda: iter([]))

        def delete(self, residues):
            pass

        def addHydrogens(self, *a, **k):
            drawn.append(random.random())
            # its minimisation runs on the CPU platform of the loop, not on
            # whatever OpenMM picks by default
            assert k["platform"].getName() == "CPU"
            raise Stop

    monkeypatch.setattr(openmm.app, "Modeller", FakeModeller)
    monkeypatch.setattr(openmm.app, "ForceField", lambda *a: object())
    fixer = types.SimpleNamespace(topology=None, positions=[])
    random.seed(12345)
    outside = random.getstate()
    for _ in range(2):
        with pytest.raises(Stop):
            loops._refine(fixer, set(), set(), seed=7)
    assert drawn[0] == drawn[1] == random.Random(7).random()
    assert random.getstate() == outside


def test_f556_each_attempt_refines_with_its_own_seed(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("openmm")
    seeds = []

    def build(e, m, seed=None):
        f = types.SimpleNamespace(topology=None, positions=[seed])
        return f, {(0, 3): ["GLY"]}, [], {"k"}, set()

    def refine(fixer, new, added, seed=None):
        seeds.append(seed)
        return 1.0, []

    import openmm.app
    monkeypatch.setattr(loops, "_build", build)
    monkeypatch.setattr(loops, "_angstrom", lambda p: np.zeros((0, 3)))
    monkeypatch.setattr(loops, "_refine", refine)
    monkeypatch.setattr(loops, "check_model",
                        lambda *a: {"d": [], "cis": [], "choques": []})
    monkeypatch.setattr(openmm.app.PDBFile, "writeFile",
                        staticmethod(lambda t, p, fh, keepIds=True:
                                     fh.write("X")))
    loops.model_missing_loops(tmp_path / "e.pdb", tmp_path / "s.pdb",
                              attempts=3, seed=42)
    assert seeds == [42, 43, 44]


def test_f556_the_seed_is_in_the_registry():
    from molechestra.defaults import value
    assert loops.LOOP_SEED == value("loops_seed") == 42
