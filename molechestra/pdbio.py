"""pdbio.py - fixed-width PDB reading/writing (spec §8.2).

GOTCHA (spec §5 stage 1): PDB columns are fixed width; they must be parsed by
column position, NEVER by whitespace.

  Record:        cols 1-6   ("ATOM  " / "HETATM")
  Serial:        cols 7-11
  Atom name:     cols 13-16
  Resname:       cols 18-20
  Chain:         col  22
  ResSeq:        cols 23-26
  X, Y, Z:       cols 31-38, 39-46, 47-54   (8.3f)
  Element:       cols 77-78
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

LOG = logging.getLogger("molechestra")


@dataclass
class Atom:
    record: str       # "ATOM" | "HETATM"
    serial: int
    name: str         # atom name (without spaces)
    resname: str
    chain: str
    resseq: int
    x: float
    y: float
    z: float
    element: str
    altloc: str = ""  # col 17: alternate conformation ("" | "A" | "B" ...)
    icode: str = ""   # col 27: insertion code (numbering 52, 52A, 52B)
    raw: str = ""     # original line (in case it is worth keeping)


def parse_atom(line: str) -> Atom | None:
    """Parse an ATOM/HETATM line by columns. Returns None if it is not one."""
    rec = line[0:6].strip()
    if rec not in ("ATOM", "HETATM"):
        return None
    try:
        serial = int(line[6:11])
    except ValueError:
        serial = 0
    name = line[12:16].strip()
    altloc = line[16:17].strip()
    resname = line[17:20].strip()
    chain = line[21:22].strip()
    try:
        resseq = int(line[22:26])
    except ValueError:
        resseq = 0
    x = float(line[30:38])
    y = float(line[38:46])
    z = float(line[46:54])
    icode = line[26:27].strip() if len(line) > 26 else ""
    element = line[76:78].strip() if len(line) >= 78 else ""
    return Atom(rec, serial, name, resname, chain, resseq, x, y, z, element,
                altloc=altloc, icode=icode, raw=line.rstrip("\n"))


#: files already warned about for altLoc (the warning is about the FILE, not
#: about the read: several stages read the same full.pdb and repeating it is noise)
_ALTLOC_WARNED: set = set()


def altloc_per_residue(path) -> dict[tuple, str]:
    """{(chain, resseq, icode, resname): chosen altLoc} = the one with the
    highest MEAN occupancy in the residue (tie: the first one to appear). Mean
    and not sum: otherwise the one with more annotated atoms wins (an extra H,
    for instance).

    The choice is made per RESIDUE and not atom by atom: mixing the A of some
    atoms with the B of others builds a conformation that does not exist."""
    occ: dict[tuple, dict[str, float]] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM", "HETATM")):
                continue
            alt = line[16:17].strip()
            if not alt:
                continue
            try:
                o = float(line[54:60])
            except ValueError:
                o = 0.0
            res = (line[21:22].strip(), int(line[22:26]),
                   line[26:27].strip(), line[17:20].strip())
            d = occ.setdefault(res, {})
            d.setdefault(alt, []).append(o)
    mean = {res: {k: sum(v) / len(v) for k, v in d.items()}
            for res, d in occ.items()}
    return {res: max(d, key=lambda k: (d[k], -list(d).index(k)))
            for res, d in mean.items()}


def iter_atoms(path, keep_altloc: bool = False):
    """Iterate Atom over a PDB.

    F8: by default only ONE conformation is kept. In a crystal with disorder
    the same atom appears several times (altLoc A, B, ...); if all of them are
    read, the complex ends up with duplicate atoms. PER RESIDUE, the
    conformation with the HIGHEST OCCUPANCY is kept (it used to be the first
    one to appear, which is not always the highest: A 0.40 / B 0.60 happens).
    An atom that is only present in another conformation is taken from there,
    so as not to leave the residue incomplete. With keep_altloc=True all of
    them are returned.

    F60: of a file with several MODEL records (NMR, ensemble) the FIRST one is
    read."""
    chosen = {} if keep_altloc else altloc_per_residue(path)
    dropped = 0
    models = 0
    changed = 0
    current, buffer = None, []

    def close(atoms):
        """Atoms of ONE residue -> the ones that stay, in their order."""
        nonlocal dropped
        if keep_altloc:
            return atoms
        out, seen, others = [], set(), {}
        for a in atoms:
            if not a.altloc:              # no disorder: always passes
                seen.add(a.name)
                out.append(a)
                continue
            res = (a.chain, a.resseq, a.icode, a.resname)
            if a.altloc == chosen.get(res, a.altloc) and a.name not in seen:
                seen.add(a.name)
                out.append(a)
            else:
                others.setdefault(a.name, a)
                dropped += 1
        for name, a in others.items():
            if name not in seen:
                seen.add(name)
                dropped -= 1
                out.append(a)
        return out

    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("ENDMDL"):
                models = 1 + sum(1 for x in f if x.startswith("MODEL"))
                break
            a = parse_atom(line)
            if a is None:
                continue
            key = (a.chain, a.resseq, a.icode, a.resname)
            if key != current:
                yield from close(buffer)
                current, buffer = key, []
            buffer.append(a)
        yield from close(buffer)

    if not keep_altloc:
        changed = sum(1 for r, alt in chosen.items() if alt != "A")
    if models > 1 and (str(path), "models") not in _ALTLOC_WARNED:
        _ALTLOC_WARNED.add((str(path), "models"))
        LOG.warning("pdbio: %s carries %d models (NMR or ensemble): ONLY the "
                    "first one is used.", getattr(path, "name", path), models)
    if dropped:
        # once per file: several stages re-read the same full.pdb and repeating
        # the warning four times only buries what matters
        warn_key = (str(path), dropped)
        if warn_key not in _ALTLOC_WARNED:
            _ALTLOC_WARNED.add(warn_key)
            LOG.warning("pdbio: %s has alternate conformations (altLoc); "
                        "%d atom(s) were dropped and, per residue, the one "
                        "with the highest occupancy was kept%s.",
                        getattr(path, "name", path), dropped,
                        f" (in {changed} residue(s) it is NOT the A)"
                        if changed else "")


def residue_key(a: Atom) -> tuple:
    """Residue identity, insertion code included.

    F8: (chain, resseq) is NOT enough. With insertion codes (52, 52A, 52B,
    common in antibodies and in structures renumbered after a scheme), two
    different residues share resseq and would be merged into one."""
    return (a.chain, a.resseq, a.icode)


def _fmt_name(name: str) -> str:
    """Align the atom name in cols 13-16 following the PDB convention:
    names of 1-3 chars with a one-letter element start at col 14."""
    if len(name) >= 4:
        return name[:4]
    return f" {name:<3}"


def format_atom(a: Atom, serial: int | None = None) -> str:
    """Format a fixed-width ATOM/HETATM line."""
    ser = a.serial if serial is None else serial
    rec = f"{a.record:<6}"
    name = _fmt_name(a.name)
    chain = (a.chain or " ")[:1]
    el = (a.element or "")[:2].rjust(2)
    # F57: column 27 is the insertion code. It was read (F8) but not written:
    # 52 and 52A came out of 'separate' with the same number and pdb2pqr merged
    # them into an impossible residue.
    icode = ((a.icode or " ").strip() or " ")[:1]
    return (f"{rec}{ser:>5} {name} {a.resname:>3} {chain}{a.resseq:>4}{icode}   "
            f"{a.x:8.3f}{a.y:8.3f}{a.z:8.3f}"
            f"{1.0:6.2f}{0.0:6.2f}          {el}")


def write_pdb(path, atoms, ter_between_chains: bool = True,
              end: bool = True) -> None:
    """Write a list of Atom to a PDB. Puts TER only on a chain change
    (spec §2: 'put TER only on a chain change; close with TER+END')."""
    lines = []
    prev_chain = None
    for serial, a in enumerate(atoms, start=1):
        if ter_between_chains and prev_chain is not None and a.chain != prev_chain:
            lines.append("TER")
        lines.append(format_atom(a, serial=serial))
        prev_chain = a.chain
    if atoms and ter_between_chains:
        lines.append("TER")
    if end:
        lines.append("END")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
