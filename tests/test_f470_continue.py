"""Continuing an MD from a prmtop + a restart (F470-F473).

Two things the user asked for, both checked here:

  1. EXTENDING a run of our own that has already finished (100 ns -> 200 ns)
     without redoing the first half;
  2. starting from a prmtop and a `.rst` from ANYWHERE, even another machine.

And the condition both of them have: it has to ABORT when the restart and the
topology do not correspond. The three ways that goes wrong silently are
exercised one by one (truncated restart, restart with no velocities, restart of
another system with the same NATOM).

The fixture `restraints_peptide.prmtop`/`.inpcrd` is a real tleap system
(ACE-SER-ALA-GLY-ALA-NME, ff14SB, vacuum, 50 atoms): its bonds with hydrogen
sit exactly on their BOND_EQUIL_VALUE, which is what the correspondence check
measures.
"""
from __future__ import annotations

import argparse
import array
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from molechestra.errors import PreflightError

FIX = Path(__file__).parent / "fixtures"
PRMTOP = FIX / "restraints_peptide.prmtop"
INPCRD = FIX / "restraints_peptide.inpcrd"
NATOM = 50


# --------------------------------------------------------------------------- #
# Helpers: restarts built by hand                                              #
# --------------------------------------------------------------------------- #
def _coords() -> list[float]:
    """The 150 coordinates of the fixture, read the way the format says."""
    out = []
    for line in INPCRD.read_text().splitlines()[2:]:
        for k in range(0, len(line.rstrip()), 12):
            chunk = line[k:k + 12].strip()
            if chunk:
                out.append(float(chunk))
    return out


def _ascii_rst(path: Path, values: list[float], natom: int = NATOM,
               time: float | None = None) -> Path:
    head = f"{natom:5d}" + (f"{time:15.7e}" if time is not None else "")
    body = []
    for i in range(0, len(values), 6):
        body.append("".join(f"{v:12.7f}" for v in values[i:i + 6]))
    path.write_text("peptide\n" + head + "\n" + "\n".join(body) + "\n",
                    newline="\n")
    return path


def _pad(b: bytes) -> bytes:
    return b + b"\x00" * (-len(b) % 4)


def _nc_name(s: str) -> bytes:
    return struct.pack(">i", len(s)) + _pad(s.encode())


def _nc_att(name: str, text: str) -> bytes:
    v = text.encode()
    return _nc_name(name) + struct.pack(">ii", 2, len(v)) + _pad(v)


def _netcdf_rst(path: Path, natom: int, coords: list[float],
                vels: list[float] | None = None,
                box: list[float] | None = None,
                time: float | None = 1000.0,
                truncate: int = 0) -> Path:
    """A classic NetCDF (CDF-1) AMBERRESTART, written by hand: it is the format
    pmemd 26 writes by default (ntxo=2 with BINTRAJ)."""
    dims = [("spatial", 3), ("atom", natom),
            ("cell_spatial", 3), ("cell_angular", 3)]
    dim_list = struct.pack(">ii", 0x0A, len(dims)) + b"".join(
        _nc_name(n) + struct.pack(">i", s) for n, s in dims)
    gatt = struct.pack(">ii", 0x0C, 1) + _nc_att("Conventions", "AMBERRESTART")

    specs = []
    if time is not None:
        specs.append(("time", [], 8, [time]))
    specs.append(("coordinates", [1, 0], natom * 3 * 8, coords))
    if vels is not None:
        specs.append(("velocities", [1, 0], natom * 3 * 8, vels))
    if box is not None:
        specs.append(("cell_lengths", [2], 24, box[:3]))
        specs.append(("cell_angles", [3], 24, box[3:]))

    def build(begins):
        body = struct.pack(">ii", 0x0B, len(specs))
        for (name, dimids, vsize, _), begin in zip(specs, begins):
            atts = (struct.pack(">ii", 0x0C, 1) + _nc_att("units", "angstrom")
                    if name == "coordinates" else struct.pack(">ii", 0, 0))
            body += (_nc_name(name) + struct.pack(">i", len(dimids))
                     + b"".join(struct.pack(">i", d) for d in dimids)
                     + atts + struct.pack(">iii", 6, vsize, begin))
        return body

    head = b"CDF\x01" + struct.pack(">i", 0) + dim_list + gatt
    size = len(head) + len(build([0] * len(specs)))
    begins, off = [], size
    for _, _, vsize, _ in specs:
        begins.append(off)
        off += vsize
    blob = head + build(begins)
    for _, _, _, values in specs:
        blob += struct.pack(f">{len(values)}d", *values)
    path.write_bytes(blob[:len(blob) - truncate] if truncate else blob)
    return path


# --------------------------------------------------------------------------- #
# F471: reading a restart                                                      #
# --------------------------------------------------------------------------- #
def test_f471_ascii_restart_with_velocities_and_box_is_read(tmp_path):
    from molechestra import restart

    xyz = _coords()
    r = restart.read(_ascii_rst(tmp_path / "md.rst",
                                xyz + [0.1] * 150 + [60.0] * 3 + [109.47] * 3,
                                time=1000.0))
    assert r.fmt == "ascii"
    assert r.natom == NATOM
    assert r.has_velocities and not r.velocities_all_zero
    assert r.box is not None and len(r.box) == 6
    assert r.time_ps == pytest.approx(1000.0)
    assert r.truncated is None


def test_f471_netcdf_restart_is_read(tmp_path):
    from molechestra import restart

    xyz = _coords()
    p = _netcdf_rst(tmp_path / "md.ncrst", NATOM, xyz, vels=[0.2] * 150,
                    box=[60.0, 60.0, 60.0, 109.47, 109.47, 109.47],
                    time=100000.0)
    r = restart.read(p)
    assert r.fmt == "netcdf"
    assert r.natom == NATOM
    assert r.has_velocities and not r.velocities_all_zero
    assert r.time_ps == pytest.approx(100000.0)
    assert r.truncated is None
    assert list(r.coords)[:3] == pytest.approx(xyz[:3])


def test_f471_a_truncated_netcdf_restart_is_detected(tmp_path):
    """'A partial .rst looks the same as a complete one': the header says how
    far the data reaches and the file does not get there."""
    from molechestra import restart

    p = _netcdf_rst(tmp_path / "cut.ncrst", NATOM, _coords(),
                    vels=[0.2] * 150, truncate=400)
    with pytest.raises(PreflightError, match="INCOMPLETE"):
        restart.check(PRMTOP, p)


def test_f471_a_truncated_ascii_restart_is_detected(tmp_path):
    from molechestra import restart

    xyz = _coords()
    p = _ascii_rst(tmp_path / "cut.rst", xyz + [0.1] * 90)   # half the vels
    with pytest.raises(PreflightError, match="INCOMPLETE"):
        restart.check(PRMTOP, p)


def test_f471_a_minimisation_restart_has_no_velocities_and_aborts(tmp_path):
    """mini3.rst looks almost the same and irest=1 reads velocities from it."""
    from molechestra import restart

    p = _ascii_rst(tmp_path / "mini3.rst", _coords())
    with pytest.raises(PreflightError, match="NO velocities"):
        restart.check(PRMTOP, p)


def test_f471_velocities_all_zero_abort(tmp_path):
    from molechestra import restart

    p = _ascii_rst(tmp_path / "md.rst", _coords() + [0.0] * 150)
    with pytest.raises(PreflightError, match="every velocity"):
        restart.check(PRMTOP, p)


def test_f471_another_number_of_atoms_aborts(tmp_path):
    from molechestra import restart

    p = _ascii_rst(tmp_path / "md.rst", [1.0] * 60 + [0.1] * 60, natom=20)
    with pytest.raises(PreflightError, match="different systems"):
        restart.check(PRMTOP, p)


def test_f471_another_system_with_the_SAME_number_of_atoms_aborts(tmp_path):
    """The silent error this feature exists to stop: same NATOM, another
    topology. The bonds with hydrogen are what tells them apart."""
    from molechestra import restart

    xyz = _coords()
    # the same cloud of points with the atoms in another order: NATOM, the box
    # and the file format are identical, the bonds are not
    atoms = [xyz[3 * i:3 * i + 3] for i in range(NATOM)]
    other = [v for a in reversed(atoms) for v in a]
    p = _ascii_rst(tmp_path / "other.rst", other + [0.1] * 150)
    with pytest.raises(PreflightError, match="does not look like a restart"):
        restart.check(PRMTOP, p)


def test_f471_only_PART_of_the_system_swapped_also_aborts(tmp_path):
    """Same NATOM, same layout, a PIECE of the solute moved: the MEDIAN comes
    out at ~0 (in a solvated system the water, ~90 % of the bonds with
    hydrogen, lines up as well) and what sees it is the single bond that the
    piece breaks. What moves here is atoms 7-12 (1-based) = N, H, CA, HA, CB,
    HB2 of SER2, NOT the whole residue (SER2 is atoms 7-17): the outlier is
    SER2@CB-SER2@HB3, the bond with H that is cut in two. A residue moved
    WHOLE leaves every bond with H in place and is not seen (see
    test_f477_a_rigid_displacement_or_a_mirror_image_is_NOT_seen)."""
    from molechestra import restart

    xyz = _coords()
    atoms = [list(xyz[3 * i:3 * i + 3]) for i in range(NATOM)]
    for k in range(6, 12):                 # N..HB2 of SER2, 3 A in x
        atoms[k][0] += 3.0
    partial = [v for a in atoms for v in a]
    p = _ascii_rst(tmp_path / "partial.rst", partial + [0.1] * 150)
    dev = restart.xh_deviation(PRMTOP, array.array("d", partial))
    assert dev["median"] < restart.MAX_XH_DEVIATION      # the median does NOT see it
    assert [(restart.atom_tag(PRMTOP, i), restart.atom_tag(PRMTOP, j))
            for i, j, _ in dev["outliers"]] == [("SER2@CB", "SER2@HB3")]
    with pytest.raises(PreflightError, match="away from their equilibrium"):
        restart.check(PRMTOP, p)


def test_f471_the_right_restart_passes(tmp_path):
    from molechestra import restart

    p = _ascii_rst(tmp_path / "md.rst", _coords() + [0.1] * 150)
    r = restart.check(PRMTOP, p)
    assert r.natom == NATOM


def test_f471_a_prmtop_with_a_box_and_a_restart_without_one_abort(tmp_path):
    """strip.prmtop KEEPS the box of the original: a topology with a box is no
    proof that it is the one that ran."""
    from molechestra import restart

    boxed = tmp_path / "boxed.prmtop"
    txt = PRMTOP.read_text()
    pointers = txt.index("%FLAG POINTERS")
    # IFBOX is POINTERS[27]: the 8th value of the third data line (10 per line)
    lines = txt[pointers:].splitlines()
    data = lines[2:5]
    third = list(data[2])
    third[7 * 8:8 * 8] = list(f"{1:8d}")
    lines[4] = "".join(third)
    boxed.write_text(txt[:pointers] + "\n".join(lines) + "\n")
    p = _ascii_rst(tmp_path / "md.rst", _coords() + [0.1] * 150)
    with pytest.raises(PreflightError, match="periodic"):
        restart.check(boxed, p)


def test_f471_hmr_is_measured_on_the_topology_not_remembered():
    """A repartitioned prmtop has the SAME natom as the one before and another
    dt: the only safe source is the masses of the file itself."""
    from molechestra import restart

    assert restart.hmr_in_prmtop(PRMTOP) is False


# --------------------------------------------------------------------------- #
# md-inputs, to build a work dir that has already run                          #
# --------------------------------------------------------------------------- #
def _args(tmp_path, **extra):
    base = {"output": str(tmp_path), "prod_ns": 100.0, "replicas": 2,
            "ntpr": None, "ntwr": None, "ntwx": None, "ntwe": None,
            "ntwprt": None, "engine": "sander", "seeds": None,
            "no_clean": False, "dt": None, "thermostat": None,
            "gamma_ln": None, "barostat": None, "temp": None,
            "heat_ps": None, "eq_ps": None, "eq_stages": None,
            "salt_cation": None, "salt_anion": None, "chunk_ns": None,
            "slurm": False, "slurm_partition": None, "slurm_time": None,
            "slurm_gres": None, "slurm_cpus": None, "slurm_account": None,
            "slurm_chain": None, "systems": None, "system_name": None,
            "restraint": None, "restraints_file": None,
            "restraint_stages": None, "gamd": False, "membrane": None,
            "hmr": False, "regen_inputs": False,
            "add_ns": None, "rst": None, "prmtop": None}
    base.update(extra)
    return argparse.Namespace(**base)


def _ctx(tmp_path, **extra):
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = Paths(tmp_path)
    if not paths.prmtop.exists() and not extra.get("prmtop"):
        shutil.copy(PRMTOP, paths.prmtop)
        shutil.copy(INPCRD, paths.inpcrd)
    return Ctx(args=_args(tmp_path, **extra), paths=paths,
               state=State(tmp_path), work=tmp_path)


def _md_inputs(tmp_path, **extra):
    from molechestra.s11_mdinputs import md_inputs

    ctx = _ctx(tmp_path, **extra)
    md_inputs(ctx)
    return ctx


#: where the equilibration of the fixtures ends (ps): the production restarts
#: carry the time of the WHOLE run (irest=1 reads it from the restart), as in
#: the real tests/fixtures/pmemd26_md.out (heat 0 -> eq 100 -> md 600).
T0_PS = 600.0


def _pmemd_out(path: Path, begin_ps: float, nstlim: int, dt: float = 0.002,
               *, stop_at: int | None = None) -> Path:
    """A pmemd .out with the lines 'continue' reads, each one in the format of
    the real one (tests/fixtures/pmemd26_md.out, pmemd.cuda of Amber 26).
    `stop_at`: the run dies at that step (walltime): no final averages and no
    'Final Performance Info', which only a normal termination writes."""
    last = nstlim if stop_at is None else stop_at
    lines = [
        "          Amber 26 PMEMD                              2026",
        f"     nstlim  = {nstlim:9d}, nscm    =      5000, nrespa  =         1",
        f"     t       =   0.00000, dt      = {dt:9.5f}, vlimit  =  -1.00000",
        f" begin time read from input coords = {begin_ps:10.3f} ps",
        f" NSTEP = {last:8d}   TIME(PS) = {begin_ps + last * dt:11.3f}"
        "  TEMP(K) =   300.15  PRESS =    -1.6",
    ]
    if stop_at is None:
        lines += [
            "      A V E R A G E S   O V E R      50 S T E P S",
            f" NSTEP = {nstlim:8d}   TIME(PS) = {begin_ps + nstlim * dt:11.3f}"
            "  TEMP(K) =   300.15  PRESS =    -1.6",
            "|  Final Performance Info:",
            "|  Total wall time:          16    seconds     0.00 hours",
        ]
    path.write_text("\n".join(lines) + "\n", newline="\n")
    return path


def _finished_chunks(work: Path, n: int, replicas: int = 2,
                     chunk_ns: float = 10.0, first: int = 1,
                     t0: float = T0_PS, dt: float = 0.002) -> None:
    """Leaves chunks `first`..`first+n-1` already done in each replica, each
    with the restart AND the .out a finished pmemd leaves (times chained)."""
    xyz = _coords()
    chunk_ps = chunk_ns * 1000.0
    for i in range(1, replicas + 1):
        rep = work / f"rep{i}"
        rep.mkdir(exist_ok=True)
        for k in range(first, first + n):
            begin = t0 + (k - first) * chunk_ps
            _ascii_rst(rep / f"md.{k:03d}.rst", xyz + [0.1] * 150,
                       time=begin + chunk_ps)
            _pmemd_out(rep / f"md.{k:03d}.out", begin,
                       round(chunk_ps / dt), dt)
            (rep / f"md.{k:03d}.nc").write_bytes(b"x")


# --------------------------------------------------------------------------- #
# F470: the chunk length must not change under the finished chunks             #
# --------------------------------------------------------------------------- #
def test_f470_extending_with_a_chunk_that_does_not_divide_aborts(tmp_path):
    """prod 100 + chunk 30 -> 4 chunks of 25 ns. Asking for 200 with the same
    --chunk-ns gives 7 chunks of 28.57 ns, and the 4 that are already done are
    skipped: the real total is 185.7 ns and state.json would say 200."""
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=30.0)
    _finished_chunks(tmp_path, 4)
    with pytest.raises(PreflightError, match="chunk"):
        _md_inputs(tmp_path, prod_ns=200.0, chunk_ns=30.0)


def test_f470_extending_with_the_same_chunk_length_still_works(tmp_path):
    """prod 100 -> 200 with chunk 10 does not change the length of a chunk:
    this is the path that already worked and it must go on working."""
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    before = (tmp_path / "md.in").read_text()
    _finished_chunks(tmp_path, 10)
    _md_inputs(tmp_path, prod_ns=200.0, chunk_ns=10.0)
    assert "nstlim=5000000" in (tmp_path / "md.in").read_text()
    assert "nstlim=5000000" in before
    assert "NCHUNK=20" in (tmp_path / "run_replicas.sh").read_text()


def test_f470_without_finished_chunks_nothing_is_blocked(tmp_path):
    """The guard looks at the chunks ON DISK: re-preparing a system that has
    not run is not an extension."""
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=30.0)
    _md_inputs(tmp_path, prod_ns=200.0, chunk_ns=30.0)
    assert "NCHUNK=7" in (tmp_path / "run_replicas.sh").read_text()


# --------------------------------------------------------------------------- #
# F471: 'molechestra continue'                                                      #
# --------------------------------------------------------------------------- #
def _continue(ctx):
    from molechestra.continue_md import continue_cmd

    return continue_cmd(ctx)


def test_f471_continue_extends_a_run_of_ours(tmp_path):
    """Case 1: 100 ns are there, 100 more are asked for. The new chunks carry
    on the numbering IN THE SAME rep*/, which is what makes 'analyze' take the
    two batches as one trajectory."""
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    ctx = _ctx(tmp_path, add_ns=100.0)
    seg = _continue(ctx)

    info = json.loads((seg / "CONTINUE.json").read_text())
    assert info["ns_before"] == pytest.approx(100.0)
    assert info["ns_added"] == pytest.approx(100.0)
    assert info["first_chunk"] == 11
    assert info["last_chunk"] == 20
    assert "nstlim=5000000" in (seg / "md.in").read_text()
    sh = (seg / "continue.sh").read_text()
    assert "FIRSTS=(11 11)" in sh and "NCHUNK=10" in sh


def test_f471_a_replica_that_lags_behind_numbers_from_its_own_chunk(tmp_path):
    """rep1 at 10 chunks and rep2 at 8: each one carries on from ITS restart
    and numbers from ITS next chunk, so neither is left with a hole (a hole in
    the numbering is a hole in the trajectory 'analyze' concatenates)."""
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10, replicas=1)
    _finished_chunks(tmp_path, 8, replicas=2)
    for k in (9, 10):                      # rep2 only got as far as 8
        (tmp_path / "rep2" / f"md.{k:03d}.rst").unlink(missing_ok=True)
        (tmp_path / "rep2" / f"md.{k:03d}.nc").unlink(missing_ok=True)

    seg = _continue(_ctx(tmp_path, add_ns=20.0))
    sh = (seg / "continue.sh").read_text()
    assert "FIRSTS=(11 9)" in sh
    info = json.loads((seg / "CONTINUE.json").read_text())
    assert [r["first_chunk"] for r in info["replicas"]] == [11, 9]
    assert info["replicas"][1]["rst"].endswith("md.008.rst")


def test_f471_continue_records_where_it_came_from(tmp_path):
    """Six months later the report has to show that 200 ns are 100 + 100."""
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    ctx = _ctx(tmp_path, add_ns=100.0)
    _continue(ctx)

    state = json.loads((tmp_path / "state.json").read_text())
    hist = state["meta"]["continuations"]
    assert len(hist) == 1
    start = hist[0]["replicas"][0]
    assert start["rst"].endswith("md.010.rst")
    assert len(start["sha256"]) >= 16
    assert start["natom"] == NATOM


def test_f471_the_new_segment_does_not_repeat_the_seed(tmp_path):
    """Sindhikara et al. (2009) doi 10.1021/ct800573m: with a Langevin
    thermostat, reusing the seed in a sequential restart correlates the
    trajectories. The restart file carries no state of the generator, so a
    segment with the same ig replays the same stream of random forces."""
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    ctx = _ctx(tmp_path, add_ns=100.0)
    seg = _continue(ctx)

    info = json.loads((seg / "CONTINUE.json").read_text())
    before = json.loads((tmp_path / "state.json").read_text())
    old = before["stages"]["md-inputs"]["extra"]["seeds"]
    assert info["seeds"] != old
    assert len(set(info["seeds"])) == len(info["seeds"])


def test_f471_continue_from_a_foreign_prmtop_and_rst(tmp_path):
    """Case 2: a topology and a restart from anywhere, even another machine."""
    foreign = tmp_path / "elsewhere"
    foreign.mkdir()
    shutil.copy(PRMTOP, foreign / "OTHER.prmtop")
    _ascii_rst(foreign / "last.rst", _coords() + [0.1] * 150, time=50000.0)

    out = tmp_path / "seg"
    ctx = _ctx(out, add_ns=20.0, prmtop=str(foreign / "OTHER.prmtop"),
               rst=[str(foreign / "last.rst")], chunk_ns=10.0)
    seg = _continue(ctx)

    assert (out / "OTHER.prmtop").exists()          # self-contained segment
    info = json.loads((seg / "CONTINUE.json").read_text())
    assert info["mode"] == "foreign"
    assert info["chunks"] == 2
    assert info["replicas"][0]["time_ps"] == pytest.approx(50000.0)


def test_f471_continue_aborts_on_a_restart_that_does_not_match(tmp_path):
    foreign = tmp_path / "elsewhere"
    foreign.mkdir()
    shutil.copy(PRMTOP, foreign / "OTHER.prmtop")
    _ascii_rst(foreign / "mini3.rst", _coords())      # no velocities

    ctx = _ctx(tmp_path / "seg", add_ns=20.0,
               prmtop=str(foreign / "OTHER.prmtop"),
               rst=[str(foreign / "mini3.rst")])
    with pytest.raises(PreflightError, match="NO velocities"):
        _continue(ctx)


def test_f471_continue_needs_something_to_continue_from(tmp_path):
    """A work dir with no production: it must say so, not invent a start."""
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    ctx = _ctx(tmp_path, add_ns=100.0)
    with pytest.raises(PreflightError, match="no production"):
        _continue(ctx)


def test_f471_ns_that_is_not_a_whole_number_of_chunks_is_reported(tmp_path,
                                                                  caplog):
    """It is rounded UP to whole chunks (one single md.in) and the real number
    is the one recorded: nothing is reported that was not run."""
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    ctx = _ctx(tmp_path, add_ns=25.0)
    with caplog.at_level("INFO"):
        seg = _continue(ctx)
    info = json.loads((seg / "CONTINUE.json").read_text())
    assert info["chunks"] == 3
    assert info["ns_added"] == pytest.approx(30.0)
    assert any("25" in r.getMessage() and "30" in r.getMessage()
               for r in caplog.records)


def test_f471_a_gamd_work_dir_is_refused(tmp_path):
    """gamd.in is written with irest_gamd=0: the boost is computed in that very
    run. Carrying on with the md.in of the segment would reweight two
    different boosts as if they were one."""
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    (tmp_path / "gamd.in").write_text("irest_gamd=0")
    with pytest.raises(PreflightError, match="GaMD"):
        _continue(_ctx(tmp_path, add_ns=100.0))


def test_f471_ensemble_flags_are_not_applied_in_silence(tmp_path, caplog):
    """The segment runs with the md.in of the batch it continues. Changing the
    thermostat halfway would make the two halves different simulations, so the
    flag is NOT applied and it is said out loud."""
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    with caplog.at_level("WARNING"):
        seg = _continue(_ctx(tmp_path, add_ns=10.0, thermostat="berendsen",
                             ntwx=250))
    assert any("--thermostat" in r.getMessage() and "--ntwx" in r.getMessage()
               for r in caplog.records)
    md = (seg / "md.in").read_text()
    assert "ntt=3" in md and "ntwx=1000" in md


@pytest.mark.bash
def test_f471_continue_sh_is_valid_bash(tmp_path):
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    seg = _continue(_ctx(tmp_path, add_ns=20.0))
    r = subprocess.run(["bash", "-n", str(seg / "continue.sh")],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


@pytest.mark.bash
def test_f471_continue_sh_runs_only_the_missing_chunks(tmp_path):
    """End to end with a fake engine: it must chain md.011 -> md.012 and skip
    what is already there."""
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0, engine="fake_md")
    _finished_chunks(tmp_path, 10)
    seg = _continue(_ctx(tmp_path, add_ns=20.0, engine="fake_md"))

    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "fake_md"
    fake.write_text(
        '#!/usr/bin/env bash\nset -e\nwhile [ $# -gt 0 ]; do\n'
        '  case "$1" in -r) shift; echo rst > "$1";; -o) shift; echo out > "$1";;\n'
        '  -x) shift; echo nc > "$1";; esac; shift\ndone\n', newline="\n")
    fake.chmod(0o755)
    env = dict(os.environ, PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}")
    def run():
        return subprocess.run(["bash", str(seg / "continue.sh")],
                              cwd=str(tmp_path), capture_output=True,
                              text=True, check=False, env=env)

    r = run()
    assert r.returncode == 0, r.stdout + r.stderr
    for i in (1, 2):
        assert (tmp_path / f"rep{i}" / "md.011.rst").exists()
        assert (tmp_path / f"rep{i}" / "md.012.rst").exists()
        assert not (tmp_path / f"rep{i}" / "md.013.rst").exists()
    assert "already done" not in r.stdout
    # relaunching it does not redo anything
    again = run()
    assert again.returncode == 0, again.stdout + again.stderr
    assert again.stdout.count("already done") == 4


# --------------------------------------------------------------------------- #
# F472: analyze must not put the chunks out of order                           #
# --------------------------------------------------------------------------- #
def test_f472_md_nc_is_loaded_BEFORE_the_numbered_chunks():
    """A run without --chunk-ns leaves rep1/md.nc; its continuation leaves
    md.001.nc. Sorted by name, 'md.nc' went LAST and the time axis of the RMSD
    and the PCA came out scrambled."""
    from molechestra.analysis.config import _group

    out = _group([Path("rep1/md.002.nc"), Path("rep1/md.nc"),
                  Path("rep1/md.001.nc")])
    assert [p.name for p in out[0]] == ["md.nc", "md.001.nc", "md.002.nc"]


# --------------------------------------------------------------------------- #
# F473: relaunching must not redo heat and eq                                  #
# --------------------------------------------------------------------------- #
@pytest.mark.bash
def test_f473_heat_and_eq_are_not_redone_when_relaunching(tmp_path):
    """With --chunk-ns (CLEAN=0) the orchestrator used to re-run heat and every
    eq stage on EVERY relaunch: GPU time thrown away, and the eq*.out left on
    disk were not the ones that fed the chunks that are kept."""
    out = _md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0,
                     engine="fake_md").work
    system = tmp_path / "sys"
    system.mkdir()
    shutil.copy(PRMTOP, system / "SYS.prmtop")
    shutil.copy(INPCRD, system / "SYS.inpcrd")

    bindir = tmp_path / "bin"
    bindir.mkdir()
    counter = tmp_path / "calls.txt"
    fake = bindir / "fake_md"
    fake.write_text(
        '#!/usr/bin/env bash\nset -e\nargs="$*"\n'
        f'echo "$args" >> "{counter.as_posix()}"\n'
        'while [ $# -gt 0 ]; do\n'
        '  case "$1" in -r) shift; echo rst > "$1";; -o) shift; echo out > "$1";;\n'
        '  -x) shift; echo nc > "$1";; esac; shift\ndone\n', newline="\n")
    fake.chmod(0o755)
    env = dict(os.environ, PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}")

    def run():
        return subprocess.run(["bash", str(out / "run_replicas.sh"),
                               str(system)], capture_output=True, text=True,
                              check=False, env=env)

    r1 = run()
    assert r1.returncode == 0, r1.stdout + r1.stderr
    first = counter.read_text().count("heat.in")
    counter.write_text("")
    r2 = run()
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert first > 0
    assert counter.read_text().count("heat.in") == 0
    assert counter.read_text().count("eq1.in") == 0


@pytest.mark.bash
def test_f473_a_heat_cut_in_half_is_not_taken_as_done(tmp_path):
    """The same guard the chunks already have: the .rst is renamed only once
    the engine finishes, so a partial one never counts as done."""
    sh = (_md_inputs(tmp_path, prod_ns=20.0, chunk_ns=10.0).work
          / "run_replicas.sh").read_text()
    assert '"$rep/heat.rst.tmp"' in sh
    assert 'mv "$rep/heat.rst.tmp" "$rep/heat.rst"' in sh
    assert sh.index('run_amber "$rep/heat.in"') < sh.index(
        'mv "$rep/heat.rst.tmp"')


def test_f473_without_chunks_the_behaviour_does_not_change(tmp_path):
    """CLEAN=1 deletes rep*/ anyway: nothing to skip there."""
    sh = (_md_inputs(tmp_path, prod_ns=20.0).work
          / "run_replicas.sh").read_text()
    assert "\nCLEAN=1" in sh


# --------------------------------------------------------------------------- #
# Reproducibility: it has to reach 'methods'                                   #
# --------------------------------------------------------------------------- #
def test_f471_methods_says_the_production_was_run_in_two_batches(tmp_path):
    from molechestra import methods

    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    _continue(_ctx(tmp_path, add_ns=100.0))

    ctx = _ctx(tmp_path)
    txt = methods.build(ctx, lang="en") if hasattr(methods, "build") else None
    if txt is None:                       # the entry point is methods_cmd
        methods.methods_cmd(ctx)
        txt = (tmp_path / "METHODS.en.md").read_text()
    assert "100" in txt
    low = txt.lower()
    assert ("continued" in low or "two" in low or "segment" in low
            or "batches" in low)


def test_f471_array_is_used_for_the_coordinates():
    """A solvated system has hundreds of thousands of atoms: the coordinates
    are not kept as a list of Python floats."""
    from molechestra import restart

    r = restart.Restart(path=Path("x"), fmt="ascii", natom=1,
                        has_velocities=True, velocities_all_zero=False,
                        box=None, time_ps=None, truncated=None)
    assert isinstance(r.coords, array.array)


# --------------------------------------------------------------------------- #
# F474: a run killed BETWEEN two restart writes leaves a COMPLETE restart of   #
# an intermediate step. Counting does not see it; the .out of the run does.    #
# --------------------------------------------------------------------------- #
#: a real production .out of pmemd.cuda (Amber 26, 5G6R apo, the GPU
#: station, RTX 5080), with the two absolute paths of its header made
#: relative: begins at 600 ps, nstlim 25000 x dt 0.002 = 50 ps, normal
#: termination.
REAL_OUT = FIX / "pmemd26_md.out"


def test_f474_the_out_of_a_real_pmemd_run_is_read():
    from molechestra import restart

    m = restart.read_mdout(REAL_OUT)
    assert m["finished"] is True
    assert m["begin_ps"] == pytest.approx(600.0)
    assert m["final_ps"] == pytest.approx(650.0)
    assert m["nstlim"] == 25000 and m["final_step"] == 25000
    assert m["dt_ps"] == pytest.approx(0.002)


def test_f474_a_real_out_cut_off_by_the_walltime_is_not_finished(tmp_path):
    """The same real .out, cut where a kill would leave it (after the energy
    print of step 12500): no final averages and no 'Final Performance Info'."""
    from molechestra import restart

    lines = REAL_OUT.read_text().splitlines()
    assert "NSTEP =    12500" in lines[468]
    cut = tmp_path / "md.out"
    cut.write_text("".join(f"{x}{os.linesep}" for x in lines[:470]))
    m = restart.read_mdout(cut)
    assert m["finished"] is False
    assert m["last_step"] == 12500
    assert m["last_ps"] == pytest.approx(625.0)


def test_f474_a_restart_from_between_two_writes_passes_the_counting(tmp_path):
    """What the reviewer pointed out, measured: pmemd rewrites the WHOLE
    restart every ntwr steps, so a run killed at 30 of 50 ns leaves one with
    6N+6 numbers. Counting (and every other check on the file) passes it:
    it is a valid restart, of another time."""
    from molechestra import restart

    p = _ascii_rst(tmp_path / "md.rst",
                   _coords() + [0.1] * 150 + [60.0] * 3 + [90.0] * 3,
                   time=T0_PS + 30000.0)
    assert restart.read(p).truncated is None


def _unchunked_production(work: Path, ns: float, *, died_at_ns=None,
                          replicas: int = 2, out: bool = True,
                          rst_ns=None) -> None:
    """A production run WITHOUT --chunk-ns: pmemd writes rep*/md.rst directly
    (run_replicas.sh, NCHUNK <= 1), with no .tmp + mv in between."""
    xyz = _coords()
    dt = 0.002
    nstlim = round(ns * 1000.0 / dt)
    ran = ns if died_at_ns is None else died_at_ns
    for i in range(1, replicas + 1):
        rep = work / f"rep{i}"
        rep.mkdir(exist_ok=True)
        _ascii_rst(rep / "md.rst", xyz + [0.1] * 150,
                   time=T0_PS + 1000.0 * (ran if rst_ns is None else rst_ns))
        if out:
            _pmemd_out(rep / "md.out", T0_PS, nstlim, dt,
                       stop_at=None if died_at_ns is None
                       else round(died_at_ns * 1000.0 / dt))
        (rep / "md.nc").write_bytes(b"x")


def test_f474_an_unchunked_production_killed_at_30_of_50_ns_aborts(tmp_path):
    """The reviewer's scenario: without --chunk-ns the restart is md.rst,
    written directly. The run dies at 30 of 50 ns; it used to be taken as a
    finished chunk and recorded as ns_before = 50."""
    _md_inputs(tmp_path, prod_ns=50.0)
    _unchunked_production(tmp_path, 50.0, died_at_ns=30.0)
    with pytest.raises(PreflightError, match="did NOT finish") as e:
        _continue(_ctx(tmp_path, add_ns=50.0))
    assert "30" in str(e.value)


def test_f474_ns_before_of_an_unchunked_production_is_measured(tmp_path):
    _md_inputs(tmp_path, prod_ns=50.0)
    _unchunked_production(tmp_path, 50.0)
    seg = _continue(_ctx(tmp_path, add_ns=50.0))
    info = json.loads((seg / "CONTINUE.json").read_text())
    assert info["ns_before"] == pytest.approx(50.0)
    assert info["ns_total"] == pytest.approx(100.0)
    assert info["replicas"][0]["ns_before"] == pytest.approx(50.0)


def test_f474_without_the_out_ns_before_is_unknown_not_invented(tmp_path,
                                                                caplog):
    """No .out, no measurement: null, and said out loud. nstlim x dt is what
    was ASKED for, not what ran."""
    _md_inputs(tmp_path, prod_ns=50.0)
    _unchunked_production(tmp_path, 50.0, out=False)
    with caplog.at_level("WARNING"):
        seg = _continue(_ctx(tmp_path, add_ns=50.0))
    info = json.loads((seg / "CONTINUE.json").read_text())
    assert info["ns_before"] is None and info["ns_total"] is None
    assert any("could not be measured" in r.getMessage()
               for r in caplog.records)


def test_f474_a_restart_that_is_not_the_one_the_out_finished_with_aborts(
        tmp_path):
    """The .out finished at 50 ns, the md.rst on disk says 40: it is not the
    restart that run wrote at its end."""
    _md_inputs(tmp_path, prod_ns=50.0)
    _unchunked_production(tmp_path, 50.0, rst_ns=40.0)
    with pytest.raises(PreflightError, match="not the restart"):
        _continue(_ctx(tmp_path, add_ns=50.0))


def test_f474_a_foreign_rst_from_a_run_that_did_not_finish_is_flagged(
        tmp_path, caplog):
    """--rst X/md.rst with X/md.out next to it: the .out is read too. The
    segment is self-contained and does not claim the ns before it, so it is
    not refused; it is said and recorded."""
    foreign = tmp_path / "elsewhere"
    foreign.mkdir()
    shutil.copy(PRMTOP, foreign / "OTHER.prmtop")
    _ascii_rst(foreign / "md.rst", _coords() + [0.1] * 150,
               time=T0_PS + 30000.0)
    _pmemd_out(foreign / "md.out", T0_PS, 25_000_000, stop_at=15_000_000)
    with caplog.at_level("WARNING"):
        seg = _continue(_ctx(tmp_path / "seg", add_ns=20.0, chunk_ns=10.0,
                             prmtop=str(foreign / "OTHER.prmtop"),
                             rst=[str(foreign / "md.rst")]))
    info = json.loads((seg / "CONTINUE.json").read_text())
    src = info["replicas"][0]["source_run"]
    assert src["finished"] is False
    assert src["ns"] == pytest.approx(30.0)
    assert info["ns_before"] is None
    assert any("did NOT finish" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------- #
# F475: a segment that used --chunk-ns broke the count of the next one         #
# --------------------------------------------------------------------------- #
def test_f475_a_second_continue_after_a_segment_with_another_chunk(tmp_path):
    """Batch 1 = 10 chunks of 10 ns; segment 1 = --add-ns 100 --chunk-ns 25
    (chunks 011-014). Segment 2 = --add-ns 100 used to record ns_before = 140
    (14 chunks x 10 ns) and go back to chunks of 10 ns without a word."""
    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    seg1 = _continue(_ctx(tmp_path, add_ns=100.0, chunk_ns=25.0))
    one = json.loads((seg1 / "CONTINUE.json").read_text())
    assert (one["first_chunk"], one["chunks"]) == (11, 4)
    assert one["ns_before"] == pytest.approx(100.0)
    # segment 1 runs: 4 chunks of 25 ns, chained after the first 100 ns
    _finished_chunks(tmp_path, 4, chunk_ns=25.0, first=11,
                     t0=T0_PS + 100_000.0)

    seg2 = _continue(_ctx(tmp_path, add_ns=100.0))
    two = json.loads((seg2 / "CONTINUE.json").read_text())
    assert two["ns_before"] == pytest.approx(200.0)
    assert two["ns_total"] == pytest.approx(300.0)
    assert two["chunk_ns"] == pytest.approx(25.0)
    assert (two["first_chunk"], two["chunks"]) == (15, 4)
    assert "nstlim=12500000" in (seg2 / "md.in").read_text()


# --------------------------------------------------------------------------- #
# F476: the sha256 of the topology was recorded and never compared             #
# --------------------------------------------------------------------------- #
def test_f476_a_topology_that_changed_between_segments_aborts(tmp_path):
    """Other charges, same atoms and same bonds: the geometry check cannot see
    it (declared limit), the sha256 recorded by the previous segment can."""
    from molechestra.paths import Paths

    _md_inputs(tmp_path, prod_ns=100.0, chunk_ns=10.0)
    _finished_chunks(tmp_path, 10)
    _continue(_ctx(tmp_path, add_ns=20.0))
    _finished_chunks(tmp_path, 2, first=11, t0=T0_PS + 100_000.0)

    prm = Paths(tmp_path).prmtop
    txt = prm.read_text()
    at = txt.index("%FLAG CHARGE")
    line = txt.index("\n", txt.index("%FORMAT", at)) + 1
    first = txt[line:line + 16]
    changed = f"{float(first) + 0.5:16.8E}"
    prm.write_text(txt[:line] + changed + txt[line + 16:])

    with pytest.raises(PreflightError, match="sha256"):
        _continue(_ctx(tmp_path, add_ns=20.0))


# --------------------------------------------------------------------------- #
# F477: what the geometry check does NOT see, measured instead of asserted     #
# --------------------------------------------------------------------------- #
def test_f477_a_rigid_displacement_or_a_mirror_image_is_NOT_seen():
    """DECLARED LIMIT. The check measures the bonds with H, so whatever leaves
    them in place goes through: a residue moved WHOLE (SER2, atoms 7-17), and
    a mirror image, which is what an enantiomer of the same ligand written
    with the same atom order looks like to it (the bond lengths of a molecule
    and of its mirror image are the same)."""
    from molechestra import restart

    xyz = _coords()
    atoms = [list(xyz[3 * i:3 * i + 3]) for i in range(NATOM)]
    for k in range(6, 17):
        atoms[k][0] += 3.0
    dev = restart.xh_deviation(PRMTOP, array.array("d",
                                                    [v for a in atoms for v in a]))
    assert dev["median"] < restart.MAX_XH_DEVIATION and not dev["outliers"]

    mirror = [(-v if c % 3 == 0 else v) for c, v in enumerate(xyz)]
    dev = restart.xh_deviation(PRMTOP, array.array("d", mirror))
    assert dev["worst"] < 1e-6 and not dev["outliers"]


#: a real sander run (AmberTools 26, WSL of this PC, 2026-12-06): the fixture
#: peptide in vacuum, 200 steps x 1 fs with ntc=2, continued (irest=1) from a
#: first 200-step run, so it begins at 0.2 ps. sander does NOT print 'Total
#: wall time' (pmemd does): the end mark both share is 'Final Performance Info'.
SANDER_OUT = FIX / "sander26_md.out"
SANDER_RST = FIX / "sander26_md.ncrst"


def test_f474_the_out_of_a_real_sander_run_is_read():
    from molechestra import restart

    m = restart.read_mdout(SANDER_OUT)
    assert m["finished"] is True
    assert m["begin_ps"] == pytest.approx(0.2)
    assert m["final_ps"] == pytest.approx(0.4)
    assert m["nstlim"] == 200 and m["final_step"] == 200


def test_f474_a_real_sander_restart_is_measured_and_matches_its_topology():
    """The NetCDF restart that run wrote: the time agrees with the .out, and it
    passes the geometry check against the prmtop it ran with (SHAKE, ntc=2)."""
    from molechestra import restart

    m = restart.measure_run(SANDER_RST, SANDER_OUT)
    assert m["finished"] is True
    assert m["ns"] == pytest.approx(0.0002)
    r = restart.check(PRMTOP, SANDER_RST)
    assert r.fmt == "netcdf" and r.has_velocities
    dev = restart.xh_deviation(PRMTOP, r.coords)
    assert dev["worst"] < 1e-3
