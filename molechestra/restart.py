"""restart.py - reading an Amber restart (.rst/.rst7/.ncrst) and checking that
it belongs to a given topology.

Continuing a dynamics from a restart (`irest=1`, `ntx=5`) is three decisions in
one line: which topology, which coordinates and which velocities. If any of
them does not match, pmemd does NOT complain: it runs and produces numbers. The
three ways that happens, and what is checked here:

* **a restart of another system with the same NATOM.** NATOM alone does not
  identify a topology. What does identify it, cheaply, is the GEOMETRY of the
  bonds with hydrogen: with `ntc=2` -what every dynamic `.in` of molechestra
  carries- SHAKE holds every bond of `BONDS_INC_HYDROGEN` at its
  `BOND_EQUIL_VALUE`, so in a restart written by such a run the deviation is
  the SHAKE tolerance (1e-5 relative, Amber default `tol`). Even without SHAKE
  the deviation is thermal and small: for a bond with k = 340 kcal/mol A^2 the
  equipartition value is sqrt(kT/2k) = 0.030 A at 300 K, 2.7 % of a 1.09 A C-H.
  A restart of ANOTHER system gives deviations of the order of the bond length.
  TWO criteria, because one is not enough: the MEDIAN over all of them
  (`MAX_XH_DEVIATION`), which sees a wholesale mismatch, and ANY SINGLE bond
  beyond `MAX_XH_OUTLIER`, which is what sees a system where only a PART was
  swapped. In a solvated system ~90 % of these bonds are water, which SETTLE
  holds exactly at its geometry, so if the layout lines up (same solute size,
  same number of waters: another ligand with the same number of atoms) the
  median comes out at ~0 and only the outliers notice.
  Wrapping does not interfere: `iwrap=1` wraps whole molecules
  (`wrap_molecules`, pmemd 26 `runfiles.F90`), so intramolecular distances are
  untouched (same reading as F250).
  DECLARED LIMIT: this is a check on the GEOMETRY of the bonds with H, so
  whatever leaves those bonds in place goes through (measured in
  test_f477_a_rigid_displacement_or_a_mirror_image_is_NOT_seen):
  - two topologies with the same connectivity and different parameters
    (other charges, another force field, the same system before and after
    HMR). HMR is caught separately by the masses; in the 'own' mode of
    `continue` the sha256 of the prmtop is compared with the one the previous
    segment recorded (F476), in the 'foreign' mode it is only recorded;
  - a residue or a ligand moved WHOLE: its bonds with H keep their length;
  - another ligand with the same number of atoms is only caught if its atoms
    come in another ORDER (then bonds with H join atoms that are not bonded);
  - two ENANTIOMERS of the same ligand written with the same atom order (the
    R/S pair of 3ZDN): the bond lengths of a molecule and of its mirror image
    are identical, so both criteria pass.

* **a truncated restart**, i.e. a WRITE cut off halfway (full disk, a node
  that dies while writing). It is caught by COUNTING: an ASCII restart carries
  3N, 3N+6, 6N or 6N+6 numbers and nothing else; a NetCDF one declares in its
  header where each variable ends, and the file has to reach that offset.
  What counting does NOT see (F474): pmemd rewrites the WHOLE restart every
  `ntwr` steps, so a run killed BETWEEN two writes (walltime) leaves a
  COMPLETE restart of an intermediate step, 6N+6 numbers and all. Two things
  cover that, neither of them in the file: the `.tmp` + `mv` of the numbered
  chunks (the `.rst` exists only if the engine finished) and the `.out` of the
  run that wrote it, read by `read_mdout` / `measure_run`: only a normal
  termination prints the final averages and 'Final Performance Info', and the time
  of the restart has to be the time the `.out` finished at.

* **a restart with no velocities** (a minimisation one, which looks almost the
  same). `irest=1` continues from the velocities of the file; a minimisation
  restart does not carry them, and a `velocities` array that is all zeros is
  the same thing written down.

Formats: pmemd 26 writes NetCDF restarts by default (`ntxo=2` with BINTRAJ,
`mdin_ctrl_dat.F90`), and the ASCII format is still what cpptraj's
`trajout ... restart` and the old builds write. Both are read here, with no
dependencies: the classic NetCDF header (CDF-1/CDF-2) is parsed by hand, the
same way `analysis.cpptraj.netcdf_atoms` already did for the trajectories.
"""

from __future__ import annotations

import array
import logging
import re
import statistics
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import prmtop as prmtop_io
from .errors import PreflightError, StageError

LOG = logging.getLogger("molechestra")

#: largest median |r - req| / req over the bonds with hydrogen that is still
#: taken as "this restart belongs to this topology". See the module docstring:
#: SHAKE leaves 1e-5, the thermal value without SHAKE is ~0.027, and another
#: system gives O(1). Any value between ~0.1 and ~0.5 would separate the same
#: two populations; 0.05 is deliberately on the strict side.
MAX_XH_DEVIATION = 0.05

#: a SINGLE bond with hydrogen beyond this, relative to its equilibrium value,
#: already says the restart is not of this topology. It is the criterion that
#: catches a system where only a PART was swapped (another ligand with the same
#: number of atoms): there the median, dominated by the water, comes out at ~0.
#: 0.20 of a 1.09 A C-H is 0.22 A = 7.4 sigma of the thermal amplitude without
#: SHAKE (sigma = sqrt(kT/2k) = 0.030 A for k = 340 kcal/mol A^2 at 300 K), so
#: among the ~60,000 bonds of a solvated system the chance that a correct
#: restart has one by chance is ~1e-8. With SHAKE (ntc=2, what molechestra writes)
#: it is exactly zero: they are constrained.
MAX_XH_OUTLIER = 0.20

#: how many offending bonds are named in the message before cutting it off.
MAX_XH_REPORTED = 6

#: NetCDF-3 tags (NC_DIMENSION, NC_VARIABLE, NC_ATTRIBUTE)
_NC_DIMENSION, _NC_VARIABLE, _NC_ATTRIBUTE = 0x0A, 0x0B, 0x0C
#: nc_type -> (struct code, size in bytes)
_NC_TYPES = {1: ("b", 1), 2: ("c", 1), 3: ("h", 2), 4: ("i", 4),
             5: ("f", 4), 6: ("d", 8)}


@dataclass
class Restart:
    """What a restart file says about itself. Nothing is inferred here."""

    path: Path
    fmt: str                              #: "netcdf" | "ascii"
    natom: int
    has_velocities: bool
    velocities_all_zero: bool
    box: list[float] | None
    time_ps: float | None
    truncated: str | None                 #: why, or None
    coords: array.array = field(default_factory=lambda: array.array("d"))
    #: the smallest step `time_ps` can show, as written in the file (see
    #: `_token_resolution` / `_float_resolution`). None if there is no time.
    time_resolution_ps: float | None = None

    @property
    def periodic(self) -> bool:
        return self.box is not None


# --------------------------------------------------------------------------- #
# NetCDF-3 header                                                              #
# --------------------------------------------------------------------------- #
def netcdf_header(path: Path) -> dict | None:
    """{dims: {name: size}, vars: {name: {...}}, version: 1|2} of a classic
    NetCDF file, or None if it is not one.

    Only the header is read, so the size of the file does not matter. Format
    (NetCDF Classic Format Specification): magic 'CDF' + version, numrecs,
    dim_list, gatt_list, var_list; every name is padded to a multiple of 4 and
    every integer is big-endian.
    """
    try:
        with open(path, "rb") as fh:
            head = fh.read(1 << 20)
    except OSError:
        return None
    if len(head) < 8 or head[:3] != b"CDF" or head[3] not in (1, 2):
        return None
    version = head[3]
    off = 8                                   # magic (4) + numrecs (4)

    def ints(n: int) -> list[int]:
        nonlocal off
        v = list(struct.unpack_from(f">{n}i", head, off))
        off += 4 * n
        return v

    def name() -> str:
        nonlocal off
        (length,) = struct.unpack_from(">i", head, off)
        off += 4
        txt = head[off:off + length].decode("ascii", "replace")
        off += length + (-length % 4)
        return txt

    def skip_atts() -> None:
        nonlocal off
        tag, nelems = ints(2)
        if tag != _NC_ATTRIBUTE:
            return
        for _ in range(nelems):
            name()
            nc_type, n = ints(2)
            size = _NC_TYPES.get(nc_type, ("b", 1))[1] * n
            off += size + (-size % 4)

    try:
        tag, ndims = ints(2)
        dims: list[tuple[str, int]] = []
        if tag == _NC_DIMENSION:
            for _ in range(ndims):
                nm = name()
                (size,) = ints(1)
                dims.append((nm, size))
        skip_atts()                           # global attributes
        tag, nvars = ints(2)
        variables: dict[str, dict] = {}
        if tag == _NC_VARIABLE:
            for _ in range(nvars):
                nm = name()
                (nd,) = ints(1)
                dimids = ints(nd)
                skip_atts()                   # attributes of this variable
                nc_type, vsize = ints(2)
                if version == 1:
                    (begin,) = ints(1)
                else:
                    (begin,) = struct.unpack_from(">q", head, off)
                    off += 8
                variables[nm] = {"type": nc_type, "size": vsize,
                                 "begin": begin,
                                 "dims": [dims[d][0] for d in dimids
                                          if d < len(dims)]}
    except (struct.error, IndexError, UnicodeDecodeError):
        return None
    return {"dims": dict(dims), "vars": variables, "version": version}


def _nc_values(path: Path, var: dict, limit: int | None = None) -> array.array:
    """The numbers of one NetCDF variable, as an array of doubles."""
    code, width = _NC_TYPES.get(var["type"], ("d", 8))
    n = var["size"] // width
    if limit is not None:
        n = min(n, limit)
    with open(path, "rb") as fh:
        fh.seek(var["begin"])
        raw = fh.read(n * width)
    out = array.array(code)
    out.frombytes(raw[:len(raw) - len(raw) % width])
    if sys.byteorder == "little":
        out.byteswap()
    return out if code == "d" else array.array("d", out)


# --------------------------------------------------------------------------- #
# Reading                                                                      #
# --------------------------------------------------------------------------- #
def read(path: Path) -> Restart:
    """Reads a restart; aborts if the file cannot be understood at all."""
    path = Path(path)
    if not path.exists():
        raise PreflightError(f"[restart] {path} does not exist.")
    if path.stat().st_size == 0:
        raise PreflightError(f"[restart] {path} is empty (0 bytes).")
    head = netcdf_header(path)
    return _read_netcdf(path, head) if head else _read_ascii(path)


def _read_netcdf(path: Path, head: dict) -> Restart:
    natom = head["dims"].get("atom")
    variables = head["vars"]
    if natom is None or "coordinates" not in variables:
        raise PreflightError(
            f"[restart] {path.name} is a NetCDF file but it does not have an "
            "'atom' dimension and a 'coordinates' variable: it is not an "
            "Amber restart (a trajectory is not one either: it carries "
            "several frames and `irest=1` reads a restart).")
    end = max(v["begin"] + v["size"] for v in variables.values())
    size = path.stat().st_size
    truncated = None
    if size < end:
        truncated = (f"its header declares {end} bytes of data and the file "
                     f"has {size}: it is cut short by {end - size} bytes")

    vel = variables.get("velocities")
    all_zero = False
    if vel is not None and truncated is None:
        sample = _nc_values(path, vel, limit=1 << 17)
        all_zero = not any(sample)

    box = None
    lengths = variables.get("cell_lengths")
    angles = variables.get("cell_angles")
    if lengths is not None and angles is not None and truncated is None:
        box = list(_nc_values(path, lengths)) + list(_nc_values(path, angles))

    time_ps, time_res = (None, None)
    if truncated is None:
        time_ps, time_res = _nc_time(path, variables)

    coords = array.array("d")
    if truncated is None:
        coords = _nc_values(path, variables["coordinates"])
    return Restart(path=path, fmt="netcdf", natom=int(natom),
                   has_velocities=vel is not None,
                   velocities_all_zero=all_zero, box=box, time_ps=time_ps,
                   truncated=truncated, coords=coords,
                   time_resolution_ps=time_res)


def _nc_time(path: Path, variables: dict) -> tuple[float | None, float | None]:
    """(time in ps, the spacing of representable values around it)."""
    var = variables.get("time")
    if var is None:
        return None, None
    t = _nc_values(path, var, limit=1)
    if not t:
        return None, None
    return float(t[0]), _float_resolution(float(t[0]), var["type"])


def _float_resolution(value: float, nc_type: int) -> float:
    """Upper bound of the spacing between two consecutive binary floats around
    `value`: |value| * 2**-(p-1), p = 24 significand bits for NC_FLOAT (IEEE
    754 binary32) and 53 for NC_DOUBLE (binary64)."""
    bits = 24 if nc_type == 5 else 53
    return abs(value) * 2.0 ** -(bits - 1)


def _token_resolution(token: str) -> float:
    """The step of the last digit a number was PRINTED with: '650.000' -> 1e-3,
    '1.0060000e+05' -> 1e-2. What the file can say about a time is limited by
    that, not by the arithmetic of the run, so comparisons are made with it
    instead of with a tolerance picked by hand."""
    t = token.strip().lower().replace("d", "e")
    mant, _, exp = t.partition("e")
    decimals = len(mant.split(".", 1)[1]) if "." in mant else 0
    try:
        e = int(exp) if exp else 0
    except ValueError:
        e = 0
    return 10.0 ** (e - decimals)


def read_time(path: Path) -> tuple[float | None, float | None]:
    """(time in ps, resolution) of a restart, WITHOUT reading the coordinates:
    for the chunks before the last one only the time is needed. (None, None)
    if the file does not carry one or cannot be read."""
    path = Path(path)
    try:
        head = netcdf_header(path)
        if head:
            return _nc_time(path, head["vars"])
        with open(path, encoding="utf-8", errors="replace") as fh:
            fh.readline()
            fields = fh.readline().split()
    except OSError:
        return None, None
    return _ascii_time(fields)


def _ascii_time(fields: list[str]) -> tuple[float | None, float | None]:
    if len(fields) < 2:
        return None, None
    try:
        return float(fields[1]), _token_resolution(fields[1])
    except ValueError:
        return None, None


def _ascii_numbers(lines: list[str]) -> array.array:
    """The numbers of an ASCII restart, cut by the 12 columns the format
    declares (%12.7f). `split()` would join two fields that ran together."""
    out = array.array("d")
    for line in lines:
        text = line.rstrip("\n").rstrip("\r")
        for k in range(0, len(text), 12):
            chunk = text[k:k + 12].strip()
            if not chunk:
                continue
            try:
                out.append(float(chunk))
            except ValueError:
                return out
    return out


def _read_ascii(path: Path) -> Restart:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 2:
        raise PreflightError(
            f"[restart] {path.name} has fewer than 2 lines: it is neither an "
            "ASCII restart nor a NetCDF one.")
    head = lines[1].split()
    try:
        natom = int(head[0])
    except (ValueError, IndexError):
        raise PreflightError(
            f"[restart] {path.name}: the second line should carry NATOM and "
            f"it says {lines[1]!r}. It is not an Amber restart.") from None
    time_ps, time_res = _ascii_time(head)

    v = _ascii_numbers(lines[2:])
    n3, n6 = 3 * natom, 6 * natom
    truncated = None
    has_vel, box = False, None
    if len(v) == n3:
        pass
    elif len(v) == n3 + 6:
        box = list(v[n3:])
    elif len(v) == n6:
        has_vel = True
    elif len(v) == n6 + 6:
        has_vel, box = True, list(v[n6:])
    else:
        truncated = (
            f"it declares NATOM = {natom}, so it should carry {n3} numbers "
            f"(coordinates), {n3 + 6} (+ box), {n6} (+ velocities) or "
            f"{n6 + 6} (+ velocities and box), and it carries {len(v)}")
    all_zero = has_vel and not any(v[n3:n6])
    return Restart(path=path, fmt="ascii", natom=natom,
                   has_velocities=has_vel, velocities_all_zero=all_zero,
                   box=box, time_ps=time_ps, truncated=truncated,
                   coords=array.array("d", v[:n3]) if truncated is None
                   else array.array("d"), time_resolution_ps=time_res)


# --------------------------------------------------------------------------- #
# Did the run that wrote this restart finish? (F474)                           #
# --------------------------------------------------------------------------- #
#: the lines of a pmemd/sander .out that are read, in the format of the real
#: one in tests/fixtures/pmemd26_md.out (pmemd.cuda, Amber 26).
_RE_BEGIN = re.compile(r"begin time read from input coords\s*=\s*(\S+)\s*ps")
_RE_NSTLIM = re.compile(r"\bnstlim\s*=\s*(\d+)")
_RE_DT = re.compile(r"\bdt\s*=\s*([0-9.eEdD+-]+)")
_RE_NSTEP = re.compile(r"NSTEP\s*=\s*(\d+)\s+TIME\(PS\)\s*=\s*(\S+)")
_AVERAGES = "A V E R A G E S   O V E R"
#: the timing summary, printed only once the run is over. It is the mark that
#: both engines share, seen in the two real .out of the fixtures
#: (pmemd26_md.out, sander26_md.out). 'Total wall time' is NOT: sander 26
#: does not print it.
_END = "Final Performance Info"


def read_mdout(path: Path) -> dict:
    """What the .out of an MD run says about how far it got.

    {begin_ps, nstlim, dt_ps, last_step, last_ps, final_step, final_ps,
    final_res, finished}. `finished` is True only if the run terminated
    normally ('Final Performance Info') AND its final averages are at step nstlim;
    `final_*` are those of the final averages (None if there are none);
    `last_*` are those of the last energy print, which is where a run that was
    killed stopped printing (NOT necessarily where its restart is: that is
    every ntwr steps and the print every ntpr).
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    out: dict = {"begin_ps": None, "nstlim": None, "dt_ps": None,
                 "last_step": None, "last_ps": None, "final_step": None,
                 "final_ps": None, "final_res": None, "finished": False}
    m = _RE_BEGIN.search(text)
    if m:
        try:
            out["begin_ps"] = float(m.group(1))
        except ValueError:
            pass
    m = _RE_NSTLIM.search(text)
    if m:
        out["nstlim"] = int(m.group(1))
    m = _RE_DT.search(text)
    if m:
        try:
            out["dt_ps"] = float(m.group(1).lower().replace("d", "e"))
        except ValueError:
            pass
    steps = _RE_NSTEP.findall(text)
    if steps:
        out["last_step"], out["last_ps"] = int(steps[-1][0]), float(steps[-1][1])
    k = text.rfind(_AVERAGES)
    if k >= 0:
        m = _RE_NSTEP.search(text, k)
        if m:
            out["final_step"] = int(m.group(1))
            out["final_ps"] = float(m.group(2))
            out["final_res"] = _token_resolution(m.group(2))
    out["finished"] = bool(
        _END in text and out["final_step"] is not None
        and out["nstlim"] is not None and out["final_step"] == out["nstlim"])
    return out


def measure_run(rst: Path, out: Path | None) -> dict:
    """How much the run that wrote `rst` simulated, MEASURED, and whether it
    finished. Nothing is taken from what was asked for (nstlim x dt of an
    md.in): that is the plan, not the run.

    {rst, out, finished: True|False|None, problem: None|"unfinished"|
    "mismatch", ns: float|None, why: str|None, rst_time_ps}. `finished` None =
    there is no .out to say it; "mismatch" = the .out finished but the restart
    is not at the time it finished at (the comparison allows the sum of the
    resolutions both files print the time with, twice the worst rounding). `ns` is the
    time of the restart minus the time the run began at (the .out prints it:
    with irest=1 pmemd reads it from the restart it started from), so it is
    what the restart holds even when the run was killed between writes.
    """
    rst = Path(rst)
    t_rst, res_rst = read_time(rst)
    info: dict = {"rst": rst.name, "out": None, "finished": None,
                  "problem": None, "ns": None, "why": None,
                  "rst_time_ps": t_rst}
    if out is None or not Path(out).is_file():
        info["why"] = (f"there is no .out of the run that wrote {rst.name}, "
                       "so neither how much it ran nor whether it finished "
                       "can be read")
        return info
    out = Path(out)
    info["out"] = out.name
    m = read_mdout(out)
    begin = m["begin_ps"]
    if t_rst is not None and begin is not None:
        info["ns"] = (t_rst - begin) / 1000.0
    elif m["finished"] and begin is not None:
        info["ns"] = (m["final_ps"] - begin) / 1000.0

    if not m["finished"]:
        info["finished"], info["problem"] = False, "unfinished"
        where = (f"; its last energy print is step {m['last_step']} of "
                 f"{m['nstlim']} (t = {m['last_ps']:g} ps)"
                 if m["last_step"] is not None and m["nstlim"] else "")
        info["why"] = (f"{out.name} has no normal termination (no final "
                       f"averages at step nstlim and no '{_END}'){where}")
        return info
    if t_rst is not None:
        tol = (res_rst or 0.0) + (m["final_res"] or 0.0)
        if abs(t_rst - m["final_ps"]) > tol:
            info["finished"], info["problem"] = False, "mismatch"
            info["why"] = (
                f"{out.name} finished at t = {m['final_ps']:g} ps and "
                f"{rst.name} says t = {t_rst:g} ps: it is not the restart "
                "that run wrote at its end")
            return info
    info["finished"] = True
    return info


# --------------------------------------------------------------------------- #
# Does this restart belong to this topology?                                   #
# --------------------------------------------------------------------------- #
def xh_deviation(prmtop: Path, coords: array.array) -> dict | None:
    """How far the bonds with hydrogen are from their equilibrium value.

    Returns {median, n, outliers: [(atom i, atom j, deviation)], worst} with
    the deviation as |r - req| / req, over EVERY bond of
    `BONDS_INC_HYDROGEN`. None if the topology does not carry them, which is
    NOT the same as "they match" (F104).

    Two numbers, because one is not enough. In a solvated system ~90 % of the
    bonds with hydrogen belong to the water, which SETTLE holds exactly at its
    geometry: if the restart is of another system with the SAME layout (the
    same solute size and the same number of waters, e.g. another ligand of the
    same number of atoms) the water block lines up, the median comes out ~0
    and the wrong solute goes through. The outliers are what sees it: one
    single bond beyond `MAX_XH_OUTLIER` is already impossible by chance (see
    the constant).
    """
    v = [int(x) for x in prmtop_io.field(prmtop, "BONDS_INC_HYDROGEN")]
    req = [float(x) for x in prmtop_io.field(prmtop, "BOND_EQUIL_VALUE")]
    if len(v) < 3 or not req:
        return None
    dev, outliers = [], []
    for b in range(len(v) // 3):
        i, j, t = v[3 * b] // 3, v[3 * b + 1] // 3, v[3 * b + 2] - 1
        if t < 0 or t >= len(req) or req[t] <= 0 \
                or 3 * i + 2 >= len(coords) or 3 * j + 2 >= len(coords):
            continue
        d = ((coords[3 * i] - coords[3 * j]) ** 2
             + (coords[3 * i + 1] - coords[3 * j + 1]) ** 2
             + (coords[3 * i + 2] - coords[3 * j + 2]) ** 2) ** 0.5
        x = abs(d - req[t]) / req[t]
        dev.append(x)
        if x > MAX_XH_OUTLIER:
            outliers.append((i, j, x))
    if not dev:
        return None
    return {"median": statistics.median(dev), "n": len(dev),
            "outliers": outliers, "worst": max(dev)}


def atom_tag(prmtop: Path, index: int) -> str:
    """'RESn@NAME' of a 0-based atom, the way the rest of molechestra labels them."""
    import bisect
    names = prmtop_io.field(prmtop, "ATOM_NAME")
    labels = prmtop_io.residue_labels(prmtop)
    pointers = prmtop_io.residue_pointers(prmtop)
    if not labels or not pointers:
        return str(index + 1)
    r = bisect.bisect_right(pointers, index + 1) - 1
    name = names[index] if index < len(names) else str(index + 1)
    return f"{labels[r]}{r + 1}@{name}"


def check(prmtop: Path, rst: Path, *, flag: str = "--rst") -> Restart:
    """Aborts unless `rst` can continue a dynamics of `prmtop`.

    Returns the Restart it read, so the caller can log what it found (number of
    atoms, time, box) without reading the file twice.
    """
    prmtop, rst = Path(prmtop), Path(rst)
    r = read(rst)
    # As typed AND resolved: a relative path is relative to the folder the
    # user was in, and the message is often read somewhere else (F480).
    how = (f"  {flag} {_shown(rst)}\n"
           f"  topology: {_shown(prmtop)}\n")

    if r.truncated:
        raise PreflightError(
            f"[continue] {rst.name} is INCOMPLETE: {r.truncated}.\n" + how
            + "  The WRITE of the file was cut off halfway (a full disk, a "
              "node that died while writing it).\n"
            "  Use the restart of the last chunk that DID finish, or run that "
            "chunk again.")

    n_top = prmtop_io.natom(prmtop)
    if r.natom != n_top:
        raise PreflightError(
            f"[continue] the restart and the topology are different systems: "
            f"{rst.name} has {r.natom} atoms and {prmtop.name} declares "
            f"{n_top}.\n" + how
            + "  If the MD ran with --ntwprt, what carries only the solute is "
              "the .nc, not the .rst: the restarts are complete.\n"
            "  A stripped topology (strip.prmtop) is not the one the dynamics "
            "ran with either.")

    if not r.has_velocities:
        raise PreflightError(
            f"[continue] {rst.name} has NO velocities, and continuing needs "
            "them (irest=1 + ntx=5 read coordinates AND velocities).\n" + how
            + "  A minimisation restart (mini1/2/3.rst) looks almost the same "
              "and does not carry them: continue from the restart of a "
              "dynamics (heat, eq or md).\n"
            "  To start a NEW dynamics from these coordinates, that is "
            "'molechestra md-inputs' + 'molechestra run', not 'molechestra continue'.")
    if r.velocities_all_zero:
        raise PreflightError(
            f"[continue] every velocity in {rst.name} is zero: the file has "
            "the array but no dynamics behind it (that is what a minimisation "
            "writes).\n" + how
            + "  Continue from the restart of a dynamics, or heat the system "
              "again with 'molechestra md-inputs' + 'molechestra run'.")

    periodic = _periodic_prmtop(prmtop)
    if periodic is not None and periodic != r.periodic:
        raise PreflightError(
            f"[continue] {prmtop.name} "
            f"{'IS' if periodic else 'is NOT'} periodic (IFBOX in POINTERS) "
            f"and {rst.name} {'carries' if r.periodic else 'does not carry'} "
            "a box: they are not the same system.\n" + how
            + "  Careful with strip.prmtop: stripping KEEPS the box of the "
              "original (see 'Gotchas' in the manual), so a topology with a "
              "box is not proof that it is the one that ran.")

    dev = xh_deviation(prmtop, r.coords)
    if dev is None:
        LOG.warning(
            "continue: %s has no bonds with hydrogen in BONDS_INC_HYDROGEN: "
            "it could NOT be checked that %s is the restart OF THIS system "
            "(only the number of atoms was, and that does not identify a "
            "topology).", prmtop.name, rst.name)
    else:
        why = (
            "  With ntc=2 SHAKE holds every bond of BONDS_INC_HYDROGEN at its "
            "BOND_EQUIL_VALUE, so in the restart of THIS topology the "
            "deviation is ~0 (and without SHAKE it is thermal, ~3 %). The two "
            "files have the same number of atoms, but they are not the same "
            "system.\n"
            "  It is also what a blown-up run leaves: check the .out of the "
            "chunk that wrote this restart.")
        if dev["median"] > MAX_XH_DEVIATION:
            raise PreflightError(
                f"[continue] {rst.name} does not look like a restart of "
                f"{prmtop.name}: the bonds with hydrogen are off their "
                f"equilibrium value by {100 * dev['median']:.0f} % (median "
                f"over {dev['n']} bonds; up to "
                f"{100 * MAX_XH_DEVIATION:.0f} % is accepted).\n"
                + how + why)
        if dev["outliers"]:
            shown = sorted(dev["outliers"], key=lambda o: -o[2])
            detail = "; ".join(
                f"{atom_tag(prmtop, i)}-{atom_tag(prmtop, j)} "
                f"({100 * x:.0f} %)" for i, j, x in shown[:MAX_XH_REPORTED])
            raise PreflightError(
                f"[continue] {rst.name} does not look like a restart of "
                f"{prmtop.name}: {len(dev['outliers'])} of its {dev['n']} "
                f"bonds with hydrogen are more than "
                f"{100 * MAX_XH_OUTLIER:.0f} % away from their equilibrium "
                f"value (the worst, {100 * dev['worst']:.0f} %). The median "
                f"is {100 * dev['median']:.1f} %, which is why only looking "
                "at the average is not enough: in a solvated system the water "
                "is most of the bonds and it lines up even when the solute "
                "does not.\n"
                f"  Where: {detail}"
                + (" ..." if len(shown) > MAX_XH_REPORTED else "") + "\n"
                + how + why)
        LOG.info("continue: %s matches %s (%d atoms; bonds with hydrogen "
                 "%.3f %% off their equilibrium value in the median and "
                 "%.1f %% at worst, over %d measured)",
                 rst.name, prmtop.name, r.natom, 100 * dev["median"],
                 100 * dev["worst"], dev["n"])
    return r


def _shown(p: Path) -> str:
    """`p` as given, plus its absolute path when it was relative."""
    p = Path(p)
    return str(p) if p.is_absolute() else f"{p} (= {p.resolve()})"


def _periodic_prmtop(prmtop: Path) -> bool | None:
    """IFBOX of %FLAG POINTERS (index 27, Amber prmtop format): 0 = no box.
    None if POINTERS is too short to say."""
    p = prmtop_io.field(prmtop, "POINTERS")
    if len(p) < 28:
        return None
    try:
        return int(p[27]) != 0
    except ValueError:                                        # pragma: no cover
        return None


def hmr_in_prmtop(prmtop: Path) -> bool | None:
    """Whether the topology comes with repartitioned masses, MEASURED on it.

    The trap this closes: `--hmr` replaces the prmtop and the repartitioned one
    has the SAME number of atoms as the one from before, but the time step that
    goes with it is another (4 fs instead of 2). Remembering a flag is not
    enough when the topology is handed over by path.
    """
    from .s10_validate import HMR_H_MASS, HMR_TOL
    try:
        masses = prmtop_io.masses(prmtop)
    except StageError:                                        # pragma: no cover
        return None
    if not masses:
        return None
    return any(abs(m - HMR_H_MASS) < HMR_TOL for m in masses)
