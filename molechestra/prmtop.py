"""prmtop.py - minimal reading of an Amber prmtop, in ONE pass.

`validate` and `md-inputs` need few sections (POINTERS, MASS, CHARGE,
RESIDUE_LABEL, RESIDUE_POINTER). Each of them used to re-read the whole file:
on a solvated system of ~90 thousand atoms that was four or five readings of a
file of tens of MB to pull out five lists. Here it is read once, split into
sections and remembered while the file does not change (key: path + mtime +
size).

The fields are cut by the WIDTH that %FORMAT declares, not by whitespace: in
`RESIDUE_LABEL` (20a4) a four-letter resname stuck to the next one
("NADPWAT ") was read as a single one with `split()` and put the labels out of
step with the pointers.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path

from .errors import StageError
from .resnames import TLEAP_WATER

#: charge in Amber units (e * 18.2223 = prmtop units)
AMBER_CHARGE = 18.2223

_FMT = re.compile(r"%FORMAT\((\d+)([aAiIeEfF])(\d+)")


def _sections(text: str) -> dict[str, tuple[str, list[str]]]:
    """{FLAG: (format, data lines)}."""
    out: dict[str, tuple[str, list[str]]] = {}
    flag, fmt, data = None, "", []
    for line in text.splitlines():
        if line.startswith("%FLAG"):
            if flag:
                out[flag] = (fmt, data)
            flag, fmt, data = line[5:].strip(), "", []
        elif line.startswith("%FORMAT"):
            fmt = line.strip()
        elif line.startswith("%"):
            continue                        # %VERSION, %COMMENT
        elif flag:
            data.append(line)
    if flag:
        out[flag] = (fmt, data)
    return out


@functools.lru_cache(maxsize=4)
def _read(path: str, mtime: float, size: int) -> dict:
    return _sections(Path(path).read_text(encoding="utf-8", errors="replace"))


def _everything(prmtop: Path) -> dict:
    p = Path(prmtop)
    st = p.stat()
    return _read(str(p.resolve()), st.st_mtime, st.st_size)


def field(prmtop: Path, flag: str) -> list[str]:
    """The raw values of a section, cut by the width of the %FORMAT.
    Empty list if the section is not there."""
    fmt, lines = _everything(prmtop).get(flag, ("", []))
    m = _FMT.search(fmt)
    if not m:
        return [x for l in lines for x in l.split()]
    width = int(m.group(3))
    out = []
    for l in lines:
        for k in range(0, len(l.rstrip("\n")), width):
            v = l[k:k + width].strip()
            if v:
                out.append(v)
    return out


def natom(prmtop: Path) -> int:
    p = field(prmtop, "POINTERS")
    if not p:
        raise StageError(f"[prmtop] no %FLAG POINTERS was found in "
                         f"{Path(prmtop).name}.")
    return int(p[0])


def masses(prmtop: Path) -> list[float]:
    return [float(x) for x in field(prmtop, "MASS")]


def net_charge(prmtop: Path) -> float:
    """Sum of %FLAG CHARGE, in e. Aborts if there is not one charge per atom
    (F112: without the section it returned 0.0 and a truncated prmtop passed as
    neutral)."""
    q = [float(x) for x in field(prmtop, "CHARGE")]
    n = natom(prmtop)
    if len(q) != n:
        raise StageError(_truncated(prmtop, "CHARGE", len(q), n))
    return sum(q) / AMBER_CHARGE


def _truncated(prmtop: Path, flag: str, found: int, expected: int) -> str:
    return (f"[prmtop] {Path(prmtop).name}: %FLAG {flag} has {found} values and "
            f"POINTERS declares {expected}: the file is truncated or corrupt. "
            "Re-generate it with 'molechestra tleap --force'.")


def verify(prmtop: Path) -> None:
    """Aborts if the prmtop is missing values in the sections that are read
    here: one per atom in CHARGE and MASS, one per residue in RESIDUE_LABEL and
    RESIDUE_POINTER (NATOM = POINTERS[0], NRES = POINTERS[11], according to the
    Amber prmtop format)."""
    p = field(prmtop, "POINTERS")
    n = natom(prmtop)
    for flag in ("CHARGE", "MASS"):
        found = len(field(prmtop, flag))
        if found != n:
            raise StageError(_truncated(prmtop, flag, found, n))
    labels = len(field(prmtop, "RESIDUE_LABEL"))
    nres = int(p[11]) if len(p) > 11 else len(field(prmtop, "RESIDUE_POINTER"))
    for flag, found in (("RESIDUE_LABEL", labels),
                        ("RESIDUE_POINTER", len(field(prmtop, "RESIDUE_POINTER")))):
        if found != nres or found == 0:
            raise StageError(_truncated(prmtop, flag, found, nres))


def residue_labels(prmtop: Path) -> list[str]:
    return field(prmtop, "RESIDUE_LABEL")


def residue_pointers(prmtop: Path) -> list[int]:
    """RESIDUE_POINTER: 1-based index of the first atom of each residue."""
    return [int(x) for x in field(prmtop, "RESIDUE_POINTER")]


def h_bonds_without_shake(prmtop: Path) -> list[str] | None:
    """Bonds with a hydrogen (ATOMIC_NUMBER 1) that the prmtop keeps in
    BONDS_WITHOUT_HYDROGEN. SHAKE (ntc=2) only constrains those in
    BONDS_INC_HYDROGEN, and with ntf=2 the force of those is not computed
    either: a C-H that falls into the other list vibrates freely at dt = 2 fs.
    tleap decides the list by the atom TYPE, not by the element (F121: the heme
    with types renamed to 'j7'/'j8'). None if the prmtop does not carry
    ATOMIC_NUMBER."""
    z = [int(x) for x in field(prmtop, "ATOMIC_NUMBER")]
    if not z:
        return None
    names = field(prmtop, "ATOM_NAME")
    labels = residue_labels(prmtop)
    pointers = residue_pointers(prmtop)

    def tag(i: int) -> str:
        import bisect
        r = bisect.bisect_right(pointers, i + 1) - 1
        name = names[i] if i < len(names) else str(i + 1)
        return f"{labels[r]}{r + 1}@{name}"

    v = [int(x) for x in field(prmtop, "BONDS_WITHOUT_HYDROGEN")]
    out = []
    for k in range(0, len(v) - 2, 3):
        i, j = v[k] // 3, v[k + 1] // 3
        if z[i] == 1 or z[j] == 1:
            out.append(f"{tag(i)}-{tag(j)}")
    return out


#: what pmemd recognises as a rigid 3-point water (SETTLE, "Number of
#: triangulated 3-point waters"): residue watnam with atoms owtnm/hwtnm1/hwtnm2,
#: whose defaults are WAT / O / H1 / H2 (pmemd, shake.F90: shake_setup). molechestra
#: does not change watnam in the mdin files.
FAST_WATER = (TLEAP_WATER, {"O", "H1", "H2"})


def multibonded_hydrogens(prmtop: Path) -> list[str] | None:
    """Hydrogens (ATOMIC_NUMBER 1) with more than one bond in
    BONDS_INC_HYDROGEN, outside the waters that pmemd constrains as rigid. With
    ntc=2 those bonds go to the SHAKEH of pmemd.cuda, which only takes X-Hn
    groups with one central heavy atom and aborts ("Hydrogen atom N appears to
    have multiple bonds ... illegal for SHAKEH", cuda/gpu.cpp) only when the
    dynamics starts (F180: the H1-H2 bond of the WT1 of ZAFF). Tag:
    'RESn@H (neighbour, neighbour)'. None if the prmtop does not carry
    ATOMIC_NUMBER."""
    import bisect
    z = [int(x) for x in field(prmtop, "ATOMIC_NUMBER")]
    if not z:
        return None
    names = field(prmtop, "ATOM_NAME")
    labels = residue_labels(prmtop)
    pointers = residue_pointers(prmtop)

    def residue(i: int) -> int:
        return bisect.bisect_right(pointers, i + 1) - 1

    def tag(i: int) -> str:
        r = residue(i)
        name = names[i] if i < len(names) else str(i + 1)
        return f"{labels[r]}{r + 1}@{name}"

    def fast_water(i: int) -> bool:
        r = residue(i)
        if labels[r] != FAST_WATER[0]:
            return False
        # pmemd looks at the FIRST THREE atoms of the residue (shake.F90:
        # do j=1,3); the extra points of TIP4P/OPC (EPW) come afterwards
        start = pointers[r] - 1
        return set(names[start:start + 3]) == FAST_WATER[1]

    neighbours: dict[int, list[int]] = {}
    v = [int(x) for x in field(prmtop, "BONDS_INC_HYDROGEN")]
    for k in range(0, len(v) - 2, 3):
        i, j = v[k] // 3, v[k + 1] // 3
        for a, b in ((i, j), (j, i)):
            if z[a] == 1:
                neighbours.setdefault(a, []).append(b)
    return [f"{tag(h)} ({', '.join(tag(x) for x in vs)})"
            for h, vs in sorted(neighbours.items())
            if len(vs) > 1 and not fast_water(h)]


#: hydrogens per group that the SHAKEH of pmemd.cuda takes without TI: the group
#: is the central heavy atom + the H of the first bond + the extras, and it cuts
#: off with "Too many hydrogens for a hydrogen network, exiting." when the
#: extras reach 4 (pmemd26, src/pmemd/src/cuda/gpu.cpp, gpu_shake_setup_:
#: 'atm_i_cnt == 4' with ti_shake != 2). With ti_shake == 2 (TI, which molechestra
#: does not use) the cut-off is 8.
MAX_H_SHAKEH = 4


def heavy_with_too_many_h(prmtop: Path) -> list[str] | None:
    """SHAKEH groups with more than MAX_H_SHAKEH bonds, built the way
    pmemd.cuda builds them (F180): it walks BONDS_INC_HYDROGEN in order (with
    ntc=2 that is the list that goes to SHAKE, shake.F90), skips the bonds of
    the fast water (WAT with O/H1/H2, through SETTLE); for every bond still
    free the central atom is the one with the larger MASS (on a tie, the second
    of the bond, as in gpu.cpp), and it takes along every later free bond that
    touches it. pmemd.cuda aborts when the dynamics starts, after the
    minimisations. Tag: 'RESn@X (k H: RESn@H, ...)'. None if the prmtop does not
    carry ATOMIC_NUMBER (same criterion as multibonded_hydrogens)."""
    import bisect
    z = [int(x) for x in field(prmtop, "ATOMIC_NUMBER")]
    if not z:
        return None
    mass = masses(prmtop)
    names = field(prmtop, "ATOM_NAME")
    labels = residue_labels(prmtop)
    pointers = residue_pointers(prmtop)

    def residue(i: int) -> int:
        return bisect.bisect_right(pointers, i + 1) - 1

    def tag(i: int) -> str:
        r = residue(i)
        name = names[i] if i < len(names) else str(i + 1)
        return f"{labels[r]}{r + 1}@{name}"

    def fast_water(r: int) -> bool:
        if labels[r] != FAST_WATER[0]:
            return False
        start = pointers[r] - 1
        return set(names[start:start + 3]) == FAST_WATER[1]

    v = [int(x) for x in field(prmtop, "BONDS_INC_HYDROGEN")]
    bonds = []
    for k in range(0, len(v) - 2, 3):
        i, j = v[k] // 3, v[k + 1] // 3
        r = residue(i)
        if r == residue(j) and fast_water(r):
            continue
        bonds.append((i, j))
    by_atom: dict[int, list[int]] = {}
    for n, (i, j) in enumerate(bonds):
        by_atom.setdefault(i, []).append(n)
        by_atom.setdefault(j, []).append(n)
    used = [False] * len(bonds)
    out = []
    for n, (i, j) in enumerate(bonds):
        if used[n]:
            continue
        used[n] = True
        c, h = (i, j) if mass[i] > mass[j] else (j, i)
        group = [h]
        for m in by_atom[c]:
            if m > n and not used[m]:
                used[m] = True
                a, b = bonds[m]
                group.append(b if a == c else a)
        if len(group) > MAX_H_SHAKEH:
            out.append(f"{tag(c)} ({len(group)} H: "
                       f"{', '.join(tag(x) for x in group)})")
    return out
