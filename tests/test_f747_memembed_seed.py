"""F747 / F811: MEMEMBED orientation seeded by molechestra, and the leaflet counts
that depend on it.

packmol-memgen 2026.3.25 (AmberTools 26) orients with pymemembed, whose
genetic algorithm draws from numpy's and numba's global generators, and it has
no option to seed them (its `--random` is PACKMOL's; the C++ MEMEMBED seeds
from `std::random_device`, ga.cpp). With `--membrane-ratio` the number of
lipids per leaflet is computed from the protein area the orientation leaves in
each leaflet, so the same flags gave different systems (F811: 105:26//59:30:30,
106:27//60:30:30 and 107:27//61:30:30 for one `complex_tleap.pdb`).

The fix: with `--membrane-orient memembed` molechestra runs pymemembed itself
(`memembed_worker.py`, in packmol-memgen's interpreter) with both generators
seeded and one thread, carries the rigid move to the whole complex, and hands
it to packmol-memgen as pre-oriented, as it already does with PPM3.

The tests that run the real programs skip themselves when packmol-memgen,
numba or bash are missing (they run in the AmberTools 26 environment); the
rest run everywhere.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from molechestra import membrane, membrane_orient as mo  # noqa: E402
from molechestra.errors import PreflightError  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "1afo_model1_heavy.pdb"

# the composition of F811 (sys_lo12n200, the base and the first e2e)
F811_LIPIDS = "POPC:CHL1//POPC:POPE:POPS"
F811_RATIO = "4:1//2:1:1"


def _has_pymemembed() -> bool:
    if shutil.which("packmol-memgen") is None:
        return False
    py = mo.memembed_python()
    r = subprocess.run([py, "-c", "import numba, packmol_memgen.lib."
                        "pymemembed.memembed_wrapper"],
                       capture_output=True)
    return r.returncode == 0


needs_pymemembed = pytest.mark.skipif(
    not _has_pymemembed(),
    reason="packmol-memgen with pymemembed/numba is not installed")


def _md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def _atoms(p: Path) -> list[str]:
    return [ln for ln in p.read_text().splitlines()
            if ln.startswith(("ATOM", "HETATM"))]


def _xyz(lines) -> np.ndarray:
    return np.array([[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
                     for ln in lines])


# --------------------------------------------------------------------------- #
# unit: what molechestra does with what the worker writes                           #
# --------------------------------------------------------------------------- #
def _rot(deg):
    t = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)],
                     [0, np.sin(t), np.cos(t)]])


def _complex_with_h_and_ligand(path: Path) -> np.ndarray:
    """The fixture plus a hydrogen and a ligand atom pymemembed never sees."""
    lines = _atoms(FIX)
    extra = [
        "ATOM   9001  H   LEU A  75      -1.000   2.000   3.000  1.00  0.00"
        "           H",
        "HETATM 9002  C1  LIG A 999       4.000   5.000   6.000  1.00  0.00"
        "           C"]
    path.write_text("\n".join(lines + extra) + "\nEND\n", encoding="utf-8")
    return _xyz(lines + extra)


def _fake_worker(rot, shift, *, record=None, jitter=0.0):
    """Writes what memembed_worker.py writes: pymemembed's `_EMBED_ligs.pdb`
    (the input's heavy atoms moved rigidly, pdbremix drops the element
    column), its log and the JSON."""
    def run(workdir: Path, inp: Path, *, n_ter: str, seed: int):
        if record is not None:
            record.update(n_ter=n_ter, seed=seed, inp=inp)
        rows = []
        for ln in inp.read_text().splitlines():
            if not ln.startswith("ATOM") or ln[76:78].strip() == "H":
                continue
            p = _xyz([ln])[0] @ rot.T + shift
            p = p + jitter * np.sin(np.arange(3) + len(rows))
            rows.append(ln[:30] + f"{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}"
                        + ln[54:66] + "\n")
        stem = inp.stem + n_ter
        (workdir / f"{stem}_EMBED_ligs.pdb").write_text("".join(rows))
        (workdir / f"{stem}_memembed.log").write_text(
            "  Final energy: 213.5608000000\n")
        (workdir / mo.MEMEMBED_JSON).write_text(
            '{"seed": %d, "threads": 1, "energy": 213.5608, '
            '"packmol_memgen": "2026.3.25", "numpy": "1.26.4", '
            '"numba": "0.65.1"}' % seed)
    return run


def test_f747_memembed_seed_is_the_projects_and_registered():
    from molechestra.defaults import DEFAULTS
    assert mo.MEMEMBED_SEED == 42
    d = DEFAULTS["memembed_seed"]
    assert d.value == 42 and "F747" in d.source


def test_f747_whole_complex_is_moved_by_the_seeded_memembed(tmp_path):
    xyz = _complex_with_h_and_ligand(tmp_path / "complex_tleap.pdb")
    rot, shift = _rot(35), np.array([1.0, -4.0, 9.0])
    seen = {}
    out, info = mo.orient_with_memembed(
        tmp_path / "complex_tleap.pdb", tmp_path, n_ter="out",
        runner=_fake_worker(rot, shift, record=seen))
    assert out == tmp_path / "complex_tleap_memembed.pdb"
    assert seen["seed"] == 42 and seen["n_ter"] == "out"
    got = _atoms(out)
    assert len(got) == len(xyz)                     # H and ligand kept
    assert np.allclose(_xyz(got), xyz @ rot.T + shift, atol=2e-3)
    # element column and records are molechestra's, not pdbremix's
    assert got[-1].startswith("HETATM") and got[-1].rstrip().endswith("C")
    assert info["seed"] == 42 and info["threads"] == 1
    assert info["fit_rmsd"] < 0.01
    assert info["packmol_memgen"] == "2026.3.25"
    assert info["n_ter"] == "out"


def test_f747_a_non_rigid_memembed_output_aborts(tmp_path):
    _complex_with_h_and_ligand(tmp_path / "c.pdb")
    with pytest.raises(PreflightError, match="not a rigid copy"):
        mo.orient_with_memembed(
            tmp_path / "c.pdb", tmp_path,
            runner=_fake_worker(_rot(10), np.zeros(3), jitter=0.5))


def test_f747_memembed_without_output_aborts_with_its_log(tmp_path):
    _complex_with_h_and_ligand(tmp_path / "c.pdb")
    with pytest.raises(PreflightError, match="no oriented structure"):
        mo.orient_with_memembed(tmp_path / "c.pdb", tmp_path,
                                runner=lambda *a, **k: None)


def test_f747_default_runner_passes_the_seed_to_the_worker(tmp_path,
                                                           monkeypatch):
    """The persisted script calls the worker with the seed and the side; the
    worker is a file of the package that imports nothing from molechestra."""
    import molechestra.shell as shell
    seen = {}

    def fake_run_script(text, **kw):
        seen["text"], seen["kw"] = text, kw
    monkeypatch.setattr(shell, "run_script", fake_run_script)
    monkeypatch.setattr(mo, "memembed_python", lambda: "/env/bin/python3.12")
    sub = tmp_path / mo.MEMEMBED_DIR
    sub.mkdir()
    mo._run_memembed(sub, sub / "memembedin.pdb", n_ter="in", seed=42)
    t = seen["text"]
    assert "--seed 42" in t and "--n-ter in" in t
    assert "memembed_worker.py" in t and " -I " in t
    assert seen["kw"]["name"] == "membrane_memembed"
    worker = Path(mo.__file__).with_name("memembed_worker.py")
    assert worker.is_file()
    assert "from molechestra" not in worker.read_text()
    assert "import molechestra" not in worker.read_text()


def _fake_worker_stack(monkeypatch, tmp_path, events):
    """numpy, numba and packmol-memgen as stand-ins that log what the worker
    does to them, in order. `njit` marks the function it compiles, so a seed
    drawn inside it is told apart from one drawn from Python."""
    import sys
    import types

    state = {"jitted": False}
    np_ = types.ModuleType("numpy")
    np_.__version__ = "stand-in"
    np_.random = types.SimpleNamespace(
        seed=lambda s: events.append(
            ("numba.seed" if state["jitted"] else "numpy.seed", s)))
    nb = types.ModuleType("numba")
    nb.__version__ = "stand-in"

    def njit(f):
        def compiled(*a, **k):
            state["jitted"] = True
            try:
                return f(*a, **k)
            finally:
                state["jitted"] = False
        return compiled
    nb.njit = njit

    def align(shim, pdb, **kw):
        events.append(("align", shim.cpus, kw))
        out = Path(pdb).with_name("inin_EMBED_ligs.pdb")
        out.with_name("inin_EMBED.pdb").write_text(
            "HEADER MEMBRANE_ENERGY -12.5\n")
        return str(out)
    wrapper = types.ModuleType(
        "packmol_memgen.lib.pymemembed.memembed_wrapper")
    wrapper.memembed_align_replacement = align
    for name in ("packmol_memgen", "packmol_memgen.lib",
                 "packmol_memgen.lib.pymemembed"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, wrapper.__name__, wrapper)
    monkeypatch.setitem(sys.modules, "numpy", np_)
    monkeypatch.setitem(sys.modules, "numba", nb)


def test_f747_worker_seeds_numpy_and_numba_and_uses_one_thread(tmp_path,
                                                               monkeypatch):
    """What the worker does to the generators (pymemembed draws its initial
    population from numpy's global RNG and crossover/mutation/selection from
    numba's, which is a separate state; with cpus > 1 run_ga_multi re-seeds
    each process from OS entropy). F925: by running the worker's `main` on
    stand-ins of numpy, numba and packmol-memgen, not by reading its text."""
    import json

    from molechestra import memembed_worker

    events: list = []
    _fake_worker_stack(monkeypatch, tmp_path, events)
    pdb = tmp_path / "in.pdb"
    pdb.write_text("END\n")
    assert memembed_worker.main(["--pdb", str(pdb), "--n-ter", "in",
                                 "--seed", "42",
                                 "--json", str(tmp_path / "o.json")]) == 0
    # both generators seeded, BEFORE the search, and the search serial
    assert events[:2] == [("numpy.seed", 42), ("numba.seed", 42)]
    (kind, cpus, kw), = events[2:]
    assert kind == "align" and cpus == 1
    assert kw["keepligs"] is True and kw["opt"] == "3"
    assert kw["barrel"] is False and kw["n_ter"] == "in"
    info = json.loads((tmp_path / "o.json").read_text())
    assert info["seed"] == 42 and info["threads"] == 1
    assert info["energy"] == -12.5


def test_f747_tleap_orients_memembed_itself_and_packs_preoriented(
        tmp_path, monkeypatch):
    """F925: by running the stage (faked), not by reading its source."""
    from tleap_stage_harness import called, run_membrane

    run = run_membrane(tmp_path / "m", monkeypatch, membrane_orient="memembed")
    (args, _kw), = called(run, "orient_with_memembed")
    assert args[0] == run.complex_pdb
    assert not called(run, "orient_with_ppm3")
    assert run.command["pdb"].name == run.oriented.name
    assert run.command["preoriented"] is True
    assert run.extra["memembed"] == {"by": "memembed-stand-in"}
    assert run.extra["ppm3"] is None
    other = run_membrane(tmp_path / "p", monkeypatch, membrane_orient="ppm3")
    assert other.extra["memembed"] is None


def test_f747_memembed_notice_says_it_is_seeded():
    msg = mo.method_notice("memembed")
    assert msg and "F747" in msg and "seed 42" in msg
    assert "not seed" not in msg
    assert mo.method_notice("ppm3") is None
    assert mo.method_notice("preoriented") is None


def _methods(tmp_path, **more):
    from molechestra.methods import Data, _text
    st = {"version": 1, "stages": {"tleap": {
        "status": "done", "args": {}, "extra": {
            "membrane": True, "lipids": "POPC", "lipid_ff": "lipid21",
            "phosphorus_per_leaflet": [115, 115], "leaflet_separation": 38.4,
            "prmtop_box": [88.78, 88.78, 90.86], "preoriented": False,
            "orientation_method": "memembed", "n_ter": "in",
            "water": "tip3p", "protein_ff": "ff14SB", **more}}}}
    out = {}
    for lang in ("en", "es"):
        text, cited = _text(Data(tmp_path, st, lang), lang)
        out[lang] = " ".join(text)
        out["cited"] = cited
    return out


def test_f747_methods_declares_the_seed_when_molechestra_seeded(tmp_path):
    t = _methods(tmp_path, memembed={"seed": 42, "threads": 1})
    assert "memembed" in t["cited"]
    assert "seed 42" in t["en"] and "not seeded" not in t["en"]
    assert "semilla 42" in t["es"] and "no siembra" not in t["es"]


def test_f747_methods_of_a_system_built_before_the_fix_stays_unseeded(
        tmp_path):
    t = _methods(tmp_path)          # no "memembed" record: built by
    assert "not seeded" in t["en"]  # packmol-memgen's own orientation
    assert "no siembra" in t["es"]


# --------------------------------------------------------------------------- #
# with the real programs (AmberTools 26 environment)                          #
# --------------------------------------------------------------------------- #
@pytest.mark.bash
@needs_pymemembed
def test_f747_memembed_orientation_is_reproducible(tmp_path):
    outs = []
    for run in ("a", "b"):
        d = tmp_path / run
        d.mkdir()
        shutil.copyfile(FIX, d / "complex_tleap.pdb")
        out, info = mo.orient_with_memembed(d / "complex_tleap.pdb", d)
        assert info["seed"] == 42 and info["threads"] == 1
        assert info["fit_rmsd"] < mo.PPM3_MAX_FIT_RMSD
        assert info["atoms_matched"] == len(_atoms(FIX))
        outs.append(out)
    assert _md5(outs[0]) == _md5(outs[1])
    assert not np.allclose(_xyz(_atoms(outs[0])), _xyz(_atoms(FIX)))


def _notrun_counts(work: Path, pdb: Path, *, preoriented: bool) -> list:
    """packmol-memgen with molechestra's own command line plus --notrun: it orients
    (unless pre-oriented), sizes the box and writes packmol.inp without
    packing. Returns the (structure, number) pairs of the lipids."""
    cmd = membrane.command(
        membrane.composition_from_args(_Args()), pdb=Path(pdb.name),
        output_pdb=Path("bilayer.pdb"), preoriented=preoriented,
        nter=None if preoriented else "in",
        cation="Na+", anion="Cl-") + ["--notrun"]
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
    # with --notrun packmol-memgen 2026.3.25 always exits 1 after writing
    # the script (main.py, `elif ... not self.run: ... sys.exit(1)`)
    said = "The script generated can be run" in r.stdout + r.stderr
    assert r.returncode in (0, 1) and said, (r.stdout[-2000:]
                                             + r.stderr[-2000:])
    text = (work / "packmol.inp").read_text()
    pairs = []
    for block in re.split(r"^structure\s+", text, flags=re.M)[1:]:
        name = block.split()[0]
        m = re.search(r"^\s*number\s+(\d+)", block, flags=re.M)
        if m and not name.startswith(("WAT", "PROT", "Na+", "Cl-", "K+")):
            pairs.append((name, int(m.group(1))))
    return pairs


class _Args:
    membrane = "POPC:CHL1//POPC:POPE:POPS"
    membrane_ratio = F811_RATIO
    membrane_count = None
    membrane_lipids = None


@pytest.mark.bash
@needs_pymemembed
def test_f811_packmol_memgen_orienting_by_itself_is_not_reproducible(
        tmp_path):
    """The reproduction of F811 (and the upstream behaviour F747 works
    around): packmol-memgen orienting the same file twice. If this ever
    gives the same file, packmol-memgen started seeding pymemembed and the
    worker may no longer be needed (in principle two unseeded GA runs could
    also converge to the same file at 3 decimals; on 1AFO their energies
    differed, 213.7233 against 214.1579)."""
    embeds = []
    for run in ("a", "b"):
        d = tmp_path / run
        d.mkdir()
        shutil.copyfile(FIX, d / "complex_tleap.pdb")
        _notrun_counts(d, d / "complex_tleap.pdb", preoriented=False)
        embeds.append(d / "complex_tleapin_EMBED_ligs.pdb")
    assert _md5(embeds[0]) != _md5(embeds[1])


@pytest.mark.bash
@needs_pymemembed
@pytest.mark.parametrize("method", ["memembed", "ppm3"])
def test_f811_same_flags_give_the_same_leaflet_counts(tmp_path, method):
    if method == "ppm3" and mo.ppm3_binary() is None:
        pytest.skip("PPM3 (immers) is not installed")
    orient = (mo.orient_with_memembed if method == "memembed"
              else mo.orient_with_ppm3)
    counts = []
    for run in ("a", "b"):
        d = tmp_path / run
        d.mkdir()
        shutil.copyfile(FIX, d / "complex_tleap.pdb")
        out, _ = orient(d / "complex_tleap.pdb", d, n_ter="in")
        counts.append(_notrun_counts(d, out, preoriented=True))
    assert counts[0] == counts[1]
    assert len(counts[0]) == 5          # 2 lipids above, 3 below
