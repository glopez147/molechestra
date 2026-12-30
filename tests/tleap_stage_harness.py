"""F925: run the `tleap` stage with every external program faked, so that its
tests check what the stage DOES (which helper it calls, with what, and what it
records) instead of reading its source with `inspect.getsource`.

Not a test module (no `test_` prefix): imported by the tests that need it,
like `gpu_dock_helpers.py`.

Two routes:

* `run_membrane`: `s09_tleap._tleap_membrane`, the bilayer route. The real
  orientation helpers decide the method and the N-terminus side; PPM3,
  MEMEMBED, packmol-memgen, tleap and every geometric check are stand-ins
  that record their call.
* `run_water`: `s09_tleap.tleap`, the water-box route. `run_script` writes the
  pass-1 files (`ions_p1.pdb`, `solv_p1.pdb`) as tleap would, from the counts
  given; the leap.log chunk says how many waters addions replaced.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from types import SimpleNamespace

from molechestra import membrane, membrane_orient, s09_tleap
from molechestra.context import Ctx


class FakeState:
    """What the stage writes into state.json, kept in memory."""

    def __init__(self):
        self.records: dict = {}
        self.meta: dict = {}
        self.data = {"meta": self.meta, "stages": {}}

    def record(self, stage, *, inputs=(), outputs=(), extra=None):
        self.records[stage] = {"inputs": list(inputs),
                               "outputs": list(outputs),
                               "extra": dict(extra or {})}

    def set_meta(self, **kw):
        self.meta.update(kw)


# --------------------------------------------------------------------------- #
# the bilayer route                                                            #
# --------------------------------------------------------------------------- #
def membrane_args(**over) -> argparse.Namespace:
    base = dict(membrane="POPC", membrane_ratio=None, membrane_count=None,
                membrane_preoriented=False, membrane_dist=None,
                membrane_dist_wat=None, membrane_nloop=None,
                membrane_lip_offset=None, membrane_pbc=False,
                membrane_orient="ppm3", membrane_nter=None,
                membrane_opm=None, membrane_dims=None,
                membrane_time_limit=None, hmr=False)
    base.update(over)
    return argparse.Namespace(**base)


def run_membrane(tmp_path: Path, monkeypatch, *, warning=None, **argover):
    """Runs `_tleap_membrane` to the end. Returns a namespace with:

    `extra` (what went into state.json), `calls` (each stand-in that ran, in
    order, with its arguments), `command` (the kwargs of `membrane.command`),
    `scripts` (the shell scripts handed to `run_script`) and `log` (every
    message logged by the stage)."""
    calls: list = []
    scripts: list = []
    seen: dict = {}

    def rec(name, ret=None):
        def f(*a, **k):
            calls.append((name, a, k))
            return ret
        return f

    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "complex_tleap.pdb").write_text("END\n")
    monkeypatch.setattr(membrane, "available_charges",
                        lambda *a, **k: {"POPC": 0})
    monkeypatch.setattr(membrane, "counterion_warning",
                        lambda *a, **k: warning)
    monkeypatch.setattr(s09_tleap, "_non_standard_charge", lambda ctx: 0)
    monkeypatch.setattr(s09_tleap, "has_cofactor", lambda ctx: False)
    monkeypatch.setattr(s09_tleap, "no_ligand", lambda ctx: True)
    monkeypatch.setattr(s09_tleap, "_count_waters", lambda pdb: 0)

    oriented = tmp_path / "oriented_complex.pdb"
    monkeypatch.setattr(membrane_orient, "orient_with_ppm3",
                        rec("orient_with_ppm3",
                            (oriented, {"by": "ppm3-stand-in"})))
    monkeypatch.setattr(membrane_orient, "orient_with_memembed",
                        rec("orient_with_memembed",
                            (oriented, {"by": "memembed-stand-in"})))
    monkeypatch.setattr(membrane_orient, "orientation_report",
                        rec("orientation_report", {"report": "stand-in"}))

    def command(comp, **kw):
        calls.append(("membrane.command", (comp,), kw))
        seen["command"] = kw
        return ["packmol-memgen", "--stand-in"]
    monkeypatch.setattr(membrane, "command", command)
    monkeypatch.setattr(membrane, "timed", lambda cmd, limit: cmd)

    def run_script(script, **kw):
        calls.append(("run_script", (script,), kw))
        scripts.append(script)
    monkeypatch.setattr(s09_tleap, "run_script", run_script)
    monkeypatch.setattr(membrane, "check_packing",
                        lambda *a, **k: (2.5, 0))
    monkeypatch.setattr(membrane, "check_bilayer",
                        lambda *a, **k: SimpleNamespace(
                            modular={"PC": 2}, above=1, below=1,
                            separation=38.0))
    monkeypatch.setattr(membrane, "check_solute_order", lambda *a, **k: None)
    monkeypatch.setattr(membrane, "packmol_box", lambda p: (40.0, 40.0, 81.0))
    monkeypatch.setattr(s09_tleap, "membrane_salt",
                        lambda *a, **k: {"pairs": 0, "n_waters": 0})
    monkeypatch.setattr(s09_tleap, "_require_topology", lambda *a: None)
    monkeypatch.setattr(s09_tleap, "_scan_leap_log", lambda *a: None)
    monkeypatch.setattr(membrane, "compare_box", lambda *a: None)
    monkeypatch.setattr(membrane, "prmtop_box",
                        lambda p: (42.5, 42.5, 85.0))
    monkeypatch.setattr(membrane, "unvalidated_water_text", lambda w: None)
    monkeypatch.setattr(membrane, "leaflet_areas", lambda *a, **k: {})
    monkeypatch.setattr(membrane, "log_leaflet_areas", lambda *a, **k: None)

    paths = SimpleNamespace(prmtop=tmp_path / "SYS.prmtop",
                            inpcrd=tmp_path / "SYS.inpcrd",
                            solv_pdb=tmp_path / "SYS_solv.pdb",
                            salt_placement_json=tmp_path / "salt.json",
                            complex_pdb=tmp_path / "complex.pdb",
                            lig_lib=tmp_path / "LIG.lib", full_pdb=None)
    state = FakeState()
    ctx = Ctx(args=membrane_args(**argover), paths=paths, state=state,
              work=tmp_path)

    log: list = []

    class _Grab(logging.Handler):
        def emit(self, record):
            log.append(record.getMessage())

    grab = _Grab(level=logging.DEBUG)
    logger = logging.getLogger(s09_tleap.LOG.name)
    logger.addHandler(grab)
    old_level = logger.level
    logger.setLevel(logging.DEBUG)
    try:
        s09_tleap._tleap_membrane(
            ctx, header="", bonds="", pdb_tleap="complex_tleap.pdb",
            since=0, protein_ff="ff14SB", water="tip3p", gaff="gaff2",
            salt_mM=150.0, cation="Na+", anion="Cl-", has_metals=False,
            ion_model="126", ff_origin=None)
    finally:
        logger.removeHandler(grab)
        logger.setLevel(old_level)
    return SimpleNamespace(extra=state.records["tleap"]["extra"], calls=calls,
                           command=seen.get("command"), scripts=scripts,
                           log=log, complex_pdb=tmp_path / "complex_tleap.pdb",
                           oriented=oriented)


def called(run, name) -> list:
    """The (args, kwargs) of every call of the stand-in `name`."""
    return [(a, k) for n, a, k in run.calls if n == name]


# --------------------------------------------------------------------------- #
# the water-box route                                                          #
# --------------------------------------------------------------------------- #
_FMT = ("ATOM  {:5d} {:<4s} {:<3s}  {:>4d}    {:8.3f}{:8.3f}{:8.3f}"
        "  1.00  0.00\n")


def _waters(n: int, start: int = 1, x0: float = 0.0) -> str:
    out, serial = [], 1
    for k in range(n):
        for at, dx in ((" O", 0.0), (" H1", 0.6), (" H2", -0.6)):
            out.append(_FMT.format(serial, at, "WAT", start + k,
                                   x0 + 5.0 * k + dx, 0.0, 0.0))
            serial += 1
    return "".join(out) + "TER\n"


def water_args(**over) -> argparse.Namespace:
    base = dict(membrane=None, protein_ff="ff14SB", water="tip3p",
                buffer=10.0, box_shape="oct", salt_mM=0.0,
                salt_cation="Na+", salt_anion="Cl-", ion_model="126",
                hmr=False, resname="LIG", extra_ligand=None)
    base.update(over)
    return argparse.Namespace(**base)


def run_water(tmp_path: Path, monkeypatch, *, crystal_waters=0,
              after_addions=None, log_says=None, box_waters=50,
              resolve_ff=("gaff2", "abcg2"), sink=None, write_ions_p1=True,
              **argover):
    """Runs `tleap()` (water box). The complex carries `crystal_waters`;
    pass 1 leaves `after_addions` of them (default: all) plus `box_waters` of
    the box, and the leap.log chunk reports `log_says` replaced waters
    (default: the real difference); `write_ions_p1=False` is a pass 1 that
    left no `ions_p1.pdb`. Returns a namespace with `scripts`
    (what went to tleap, in order), `extra`, `salt_json` (the path) and
    `calls`. If the stage raises, `sink` (a dict, when given) still holds
    `scripts` and `calls` up to that point."""
    from molechestra import s06_param

    if after_addions is None:
        after_addions = crystal_waters
    if log_says is None:
        log_says = crystal_waters - after_addions
    calls: list = []
    scripts: list = []
    if sink is not None:
        sink.update(calls=calls, scripts=scripts)

    tmp_path.mkdir(parents=True, exist_ok=True)
    complex_pdb = tmp_path / "complex_tleap.pdb"
    complex_pdb.write_text(_FMT.format(1, " CA", "ALA", 1, 0, 0, 0) + "TER\n"
                           + _waters(crystal_waters, start=2, x0=20.0))
    paths = SimpleNamespace(
        prmtop=tmp_path / "SYS.prmtop", inpcrd=tmp_path / "SYS.inpcrd",
        solv_pdb=tmp_path / "SYS_solv.pdb",
        salt_placement_json=tmp_path / "salt_placement.json",
        complex_pdb=tmp_path / "complex.pdb", lig_lib=tmp_path / "LIG.lib",
        ions_p1=tmp_path / "ions_p1.pdb", solv_p1=tmp_path / "solv_p1.pdb",
        ions_pdb=tmp_path / "no_ions.pdb", lig="LIG")

    def run_script(script, **kw):
        calls.append(("run_script", kw.get("name")))
        scripts.append(script)
        if kw.get("name") == "tleap_pass1" and write_ions_p1:
            paths.ions_p1.write_text(
                _FMT.format(1, " CA", "ALA", 1, 0, 0, 0) + "TER\n"
                + _waters(after_addions, start=2, x0=20.0))
        if kw.get("name") == "tleap_pass1":
            paths.solv_p1.write_text(
                _FMT.format(1, " CA", "ALA", 1, 0, 0, 0) + "TER\n"
                + _waters(after_addions, start=2, x0=20.0)
                + _waters(box_waters, start=2 + after_addions, x0=200.0))

    monkeypatch.setattr(s09_tleap, "run_script", run_script)
    monkeypatch.setattr(s09_tleap, "check_files", lambda files: None)
    monkeypatch.setattr(s09_tleap, "input_files", lambda ctx: [])
    monkeypatch.setattr(s09_tleap, "no_ligand", lambda ctx: True)
    monkeypatch.setattr(s09_tleap, "_has_cofactor", lambda ctx: False)
    monkeypatch.setattr(s06_param, "resolve_ligand_ff",
                        lambda a: (calls.append(("resolve_ligand_ff", a))
                                   or resolve_ff))
    monkeypatch.setattr(s09_tleap, "_check_chain_gaps", lambda ctx: None)
    monkeypatch.setattr(s09_tleap, "_leap_log_size", lambda ctx: 0)
    monkeypatch.setattr(s09_tleap, "_complex_for_tleap",
                        lambda ctx: complex_pdb.name)
    monkeypatch.setattr(s09_tleap, "_warn_ff_mixing", lambda ctx, ff: None)

    def build_header(ctx, protein_ff, water, gaff, ions_frcmod):
        calls.append(("_build_header", gaff))
        return f"source leaprc.{gaff}\n"
    monkeypatch.setattr(s09_tleap, "_build_header", build_header)
    monkeypatch.setattr(s09_tleap, "_bond_commands", lambda ctx: "")
    monkeypatch.setattr(s09_tleap, "_leap_log_chunk",
                        lambda ctx, since: "\n".join(
                            [s09_tleap.REPLACED_WATER_MARK] * log_says))
    monkeypatch.setattr(s09_tleap, "_require_topology", lambda *a: None)
    monkeypatch.setattr(s09_tleap, "verify_placed_salt", lambda *a: None)
    monkeypatch.setattr(s09_tleap, "_scan_leap_log", lambda *a: None)

    state = FakeState()
    ctx = Ctx(args=water_args(**argover), paths=paths, state=state,
              work=tmp_path)
    out = SimpleNamespace(scripts=scripts, calls=calls,
                          salt_json=paths.salt_placement_json, extra=None,
                          state=state)
    s09_tleap.tleap(ctx)
    out.extra = state.records["tleap"]["extra"]
    return out
