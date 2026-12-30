"""restraints.py - user restraints (distance, angle, torsion) for `md-inputs`.

What it is for
--------------
The protocol already carries POSITIONAL restraints (ntr=1) in the minimisation,
the heating and the stepwise equilibration. What was missing (PROJECT.md §13.1)
is for the user to ask for HIS OWN restraints: hold a catalytic distance while
the solvent equilibrates, keep a torsion in a window, keep a ligand from
drifting away during the first nanoseconds.

How Amber does it, and therefore how molechestra writes it
-----------------------------------------------------
With `nmropt=1` sander and pmemd read, after the &cntrl (and after the `&wt`
namelists, if any), a redirection line `DISANG=<file>`; that file holds one
`&rst` namelist per restraint (Amber Reference Manual, chapter "NMR
refinement", section "The &rst namelist"; the same reader is in
`pmemd/src/nmr_calls.F90` of the Amber 26 sources). Each restraint is a
flat-bottomed well with parabolic sides and linear tails:

    r <  r1        linear, with the slope of the parabola at r1
    r1 <= r < r2   E = rk2 * (r - r2)^2
    r2 <= r <= r3  E = 0
    r3 <  r <= r4  E = rk3 * (r - r3)^2
    r >  r4        linear, with the slope of the parabola at r4

taken from `disnrg` in `pmemd/src/nmr_lib.F90` (Amber 26). Mind the units and
the convention, because both differ from what most people expect:

  * distances in Angstrom, angles and torsions in DEGREES (the reader converts
    them to radians);
  * rk2/rk3 in kcal/(mol A^2) for distances and kcal/(mol rad^2) for angles
    and torsions;
  * there is NO 1/2 factor: E = k (r - r2)^2, not (k/2)(r - r2)^2. A `k`
    taken from an engine with the 1/2 convention (OpenMM, GROMACS) has to be
    HALVED to give the same well.

No default numbers
------------------
The &rst namelist initialises r1, r4 and rk2 to 0 (nmr_calls.F90); those are
not physical defaults, they are "not given". So molechestra asks for the six values
(r1, r2, r3, r4, rk2, rk3; `k=` sets rk2 = rk3) and aborts if one is missing.
There is no "typical" force constant that could be put in without a source.

Atoms
-----
Each position is given with a ONE-ATOM Amber mask: `:12@OG` (residue number in
the prmtop's own sequential numbering, which is NOT the PDB numbering),
`:LIG@C1` (residue name, which has to match exactly one residue) or `@214`
(atom number). The masks are resolved against the REAL prmtop and each one has
to select exactly one atom. The resolved atom numbers are what goes into the
&rst (`iat=`) and into state.json, together with the residue and atom names, so
the restraint can be audited without re-running anything.

Groups: centre of mass (F415)
-----------------------------
A position can also be a GROUP of atoms, and then the restraint acts on the
coordinate-averaged position of the group. It has to be asked for EXPLICITLY,
by wrapping a multi-atom mask in `com(...)`: `com(:12-20@CA)`. A mask that
selects more than one atom and is NOT wrapped is still refused, so nobody gets
a group by mistyping a range. The spelling is Amber's own: the `RESTRAINT`
string of the &rst namelist writes a group as `com(67, 68, 69)` (Amber 26
Reference Manual, 31.1).

Amber takes a group through a NEGATIVE `iat(n)` plus `igrn=`: "If IAT(n) < 0,
then IGRn() gives the atoms defining the group whose coordinate averaged
position is used to define 'atom n' in a restraint. ... If IRESID = 0,
absolute atom numbers are specified by the elements of IGRn(). ... A maximum of
200 atoms ... are allowed in any group. Only specify those atoms that are
needed. Default value for any unspecified element of IGRn(i) is 0" (same
section, p. 676). molechestra writes absolute atom numbers resolved against the
prmtop, which is what it already does for `iat=`, and never writes `iresid`, so
it keeps its default 0 in every namelist.

Two details of the format that bite:

  * `ir6` chooses HOW the group position is averaged: "If IR6 = 0,
    center-of-mass averaging will be used. If IR6=1, the r^-6 -1/6 average of
    all interaction distances to atoms of the group will be used. Default for
    IR6 is the value assigned to IR6 in the most recent namelist where IR6 was
    specified" (p. 677). That default is STICKY inside one DISANG file, so an
    `ir6=1` written by hand in an earlier &rst would be inherited. molechestra
    writes `ir6=0` in every &rst that has a group, never implicitly.
  * each `igrn=` list is closed with an explicit `0` (as the manual's own
    example in 31.11.2 does), so the list ends where molechestra means it to end
    whatever the reader carries over from the previous namelist. A FULL group
    (MAX_GROUP_ATOMS atoms) gets no terminator: there is no element 201 in
    `igrn(1..200)` to put it in, and with every element written there is
    nothing left to inherit.

The measured starting value follows the same `ir6=0`, mass-weighted. Note that
the `iat` entry calls it the "coordinate averaged" position and only the `ir6`
entry says that with `ir6=0` that average is a centre of mass; molechestra follows
that sentence, and no run has been used to check it (see NOT VERIFIED below).

`fxyz` and `outxyz` (weighting or printing the x, y, z components of a group
distance) are not exposed: their defaults (1,1,1 and 0) are the plain distance,
and molechestra has no source for any other weighting.

NOT VERIFIED (two things, both declared in ANALISIS.md F415 and warned about by
md-inputs):

  * the GPU chapter of the same manual (24.6.1) says `nmropt > 1` is
    unsupported and that with `nmropt = 1` only features that do not change the
    force-field parameters are, naming umbrella sampling and Jarzynski as
    supported. It says NOTHING about group (`igr`) restraints either way, and
    molechestra has not run one on pmemd.cuda;
  * the sentence that extends groups to angles and torsions ("A new feature as
    of Amber 10, atom groups may be used not only in distance restraints, but
    also in angle, torsion, the new plane restraints, or the new generalized
    restraints", 31.1, p. 673) lists them beside two restraint types the same
    section marks "sander only". The manual does not say that a group in an
    ANGLE or a TORSION works in pmemd, and molechestra has not run one there
    either. A group in a DISTANCE is the manual's own worked example (31.11.5).
"""
from __future__ import annotations

import ast
import json
import logging
import math
import re
from pathlib import Path

from .errors import PreflightError

LOG = logging.getLogger("molechestra")

#: name of the &rst file md-inputs writes next to the .in files. The .in files
#: name it RELATIVE (`DISANG=restraints.disang`): it is resolved against the
#: directory the engine runs in, which is the system folder; run_replicas.sh
#: copies it there. A relative name keeps the .in files valid on another
#: machine and in the `bundle` deposit (an absolute path would not).
DISANG_NAME = "restraints.disang"

#: restraint type -> number of atoms. The aliases are the names people use.
TYPES = {"dist": 2, "angle": 3, "torsion": 4}
ALIASES = {"distance": "dist", "bond": "dist", "dihedral": "torsion",
           "tors": "torsion", "ang": "angle"}

#: units, written in every message, in state.json and in the methods
UNITS = {"dist": ("A", "kcal/(mol A^2)"),
         "angle": ("deg", "kcal/(mol rad^2)"),
         "torsion": ("deg", "kcal/(mol rad^2)")}

#: stages a restraint can be applied to. `prod` is md.in (gamd.in is refused:
#: see check_compatible).
STAGES = ("min", "heat", "eq", "prod")

#: the six numbers of an &rst restraint (Amber manual, &rst namelist)
NUMBERS = ("r1", "r2", "r3", "r4", "rk2", "rk3")

SOURCE = ("Amber Reference Manual, NMR refinement, 'The &rst namelist'; "
          "energy form from disnrg/angnrg/tornrg in pmemd/src/nmr_lib.F90 "
          "(Amber 26)")

#: F415, groups. Cited where it matters (the 200-atom limit, ir6, iat < 0).
GROUP_SOURCE = ("Amber 26 Reference Manual, 31.1 'Distance, angle and "
                "torsional restraints', igr1..igr8 and ir6, pp. 676-677")

#: a one-atom mask: `:RES@ATOM` or `@N`
_RE_RES_ATOM = re.compile(r"^:(?P<res>[^@:]+)@(?P<atom>[^@:]+)$")
_RE_ATOM_NUM = re.compile(r"^@(?P<num>\d+)$")
#: characters of the Amber mask grammar that select MORE than one atom
_MULTI = set(",-*=<>&|!%~")

#: `com(MASK)`: this position is the centre of mass of everything MASK selects.
#: Case-insensitive, and nothing else may sit outside the parentheses, so it
#: can never be read as an atom mask (those start with ':' or '@').
_RE_COM = re.compile(r"^com\s*\((?P<mask>.+)\)$", re.IGNORECASE)

#: atoms allowed in one group. The manual says "A maximum of 200 atoms (N # of
#: atoms if using pmemd) are allowed in any group" (GROUP_SOURCE): pmemd's own
#: limit is looser, but `--mini1-engine auto` can run mini1 with sander, so the
#: tighter of the two is what molechestra accepts (same reasoning as
#: s11_mdinputs.MAX_RESTRAINTMASK).
MAX_GROUP_ATOMS = 200

#: items of a residue or atom selection: a number, a range of numbers, or a
#: name (residue names may carry '+'/'-': Na+, Cl-)
_RE_NUM = re.compile(r"^\d+$")
_RE_RANGE = re.compile(r"^(?P<a>\d+)\s*-\s*(?P<b>\d+)$")
#: what a group mask may NOT contain: molechestra resolves masks itself, it is not
#: cpptraj, and a half-implemented wildcard would silently select the wrong set
_GROUP_FORBIDDEN = set("*=<>&|!%~")

_GROUP_HELP = (
    "A group mask is :RES[,RES...] and/or @ATOM[,ATOM...], where RES is a "
    "residue number, a range N-M or a residue name, and ATOM is an atom name "
    "or (if all of them are numbers) an atom number or a range. Examples: "
    "com(:12-20@CA), com(:LIG), com(:145,146), com(@2310-2325). Wildcards, "
    "distance selections and the rest of the cpptraj mask grammar are not "
    "accepted: molechestra resolves the masks itself and will not guess.")

_FORMAT_HELP = (
    "  Syntax: TYPE MASK... r1=A r2=B r3=C r4=D rk2=K2 rk3=K3 (or k=K for "
    "rk2=rk3=K)\n"
    "    TYPE  dist (2 masks) | angle (3) | torsion (4)\n"
    "    MASK  :RESNUM@ATOM (prmtop numbering), :RESNAME@ATOM (one residue "
    "with that name) or @ATOMNUM; com(MASK) with no spaces inside for the "
    "centre of mass of a group of atoms\n"
    "    r1<=r2<=r3<=r4 in A (dist) or degrees (angle, torsion); flat between "
    "r2 and r3, parabolic to r1/r4, linear beyond\n"
    "    rk2/rk3 in kcal/(mol A^2) or kcal/(mol rad^2), Amber convention "
    "E = k (r - r2)^2 WITHOUT a 1/2 factor\n"
    "  Example: --restraint \"dist :12@OG :LIG@C1 r1=0 r2=3.0 r3=3.5 r4=8 "
    "k=10\" (the numbers are yours to choose: molechestra has no default for "
    "them)")


def _check_com_syntax(masks, where: str) -> None:
    """`com(` that is not a well-formed `com(MASK)`.

    The usual one is a space inside the parentheses: --restraint is split on
    whitespace (not shlex, F254), so `com(:12, :13)` arrives as two tokens and
    would otherwise be counted as two positions, with a confusing
    'takes 2 atom masks and 3 were given'."""
    for m in masks:
        s = str(m).strip()
        if group_mask(s) is not None:
            continue
        if s.lower().startswith("com(") or s.endswith(")") or "(" in s:
            raise PreflightError(
                f"[md-inputs] restraint '{where}': '{s}' is not a valid "
                "group mask. Write it as com(MASK), without spaces inside "
                f"the parentheses.\n  {_GROUP_HELP}")


def group_mask(mask: str) -> str | None:
    """The mask inside `com(...)`, or None if this position is a single atom.

    It is the ONE place that decides what a group is, so the writer, the
    resolver and the messages cannot disagree."""
    m = _RE_COM.match(str(mask).strip())
    return m.group("mask").strip() if m else None


# --------------------------------------------------------------------------- #
# Collecting what the user asked for                                           #
# --------------------------------------------------------------------------- #
def _as_list(value) -> list[str]:
    """--restraint is `append`; from state.json (re-entry) it comes back as
    the str() of a list, and from --config it can be a list or a string."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    s = str(value).strip()
    if s.startswith("["):
        try:
            v = ast.literal_eval(s)
        except (ValueError, SyntaxError) as e:
            raise PreflightError(
                f"[md-inputs] --restraint could not be read back: {s!r} ({e})"
            ) from e
        return [str(x) for x in v]
    return [s] if s else []


def parse_spec(spec: str) -> dict:
    """One --restraint string -> {type, masks, r1..r4, rk2, rk3}."""
    # plain whitespace split, not shlex: atom names with a prime (C1', C4' of
    # FAD and nucleotides) broke shlex with "No closing quotation" (F254)
    tokens = str(spec).split()
    if not tokens:
        raise PreflightError(f"[md-inputs] empty --restraint.\n{_FORMAT_HELP}")
    kind = _kind(tokens[0], spec)
    masks = [t for t in tokens[1:] if "=" not in t]
    numbers = {}
    for t in tokens[1:]:
        if "=" not in t:
            continue
        key, _, val = t.partition("=")
        numbers[key.strip().lower()] = val.strip()
    return _normalise({"type": kind, "atoms": masks, **numbers}, spec)


def _kind(word: str, where: str) -> str:
    k = ALIASES.get(word.lower(), word.lower())
    if k not in TYPES:
        raise PreflightError(
            f"[md-inputs] restraint '{where}': unknown type '{word}'. "
            f"Options: {', '.join(TYPES)}.\n{_FORMAT_HELP}")
    return k


def _normalise(d: dict, where: str) -> dict:
    """Validates one restraint (from the CLI or from the file) and returns it
    with floats. Aborts with the reason; never fills a number in."""
    d = dict(d)
    kind = _kind(str(d.pop("type", "")), where)
    atoms = d.pop("atoms", None) or d.pop("masks", None) or []
    if isinstance(atoms, str):
        atoms = atoms.split()
    atoms = [str(a) for a in atoms]
    label = d.pop("label", None) or d.pop("name", None)
    n = TYPES[kind]
    _check_com_syntax(atoms, where)
    if len(atoms) != n:
        raise PreflightError(
            f"[md-inputs] restraint '{where}': a '{kind}' restraint takes "
            f"{n} atom masks and {len(atoms)} were given ({atoms}).\n"
            f"{_FORMAT_HELP}")

    vals: dict[str, float] = {}
    k = d.pop("k", None)
    for key in list(d):
        if key not in NUMBERS:
            raise PreflightError(
                f"[md-inputs] restraint '{where}': unknown key '{key}'. "
                f"Valid: {', '.join(NUMBERS)}, k.\n{_FORMAT_HELP}")
    if k is not None and ("rk2" in d or "rk3" in d):
        raise PreflightError(
            f"[md-inputs] restraint '{where}': k= and rk2=/rk3= at the same "
            "time is ambiguous. Use k= (rk2 = rk3 = k) or the two of them.")
    if k is not None:
        d["rk2"] = d["rk3"] = k
    missing = [x for x in NUMBERS if d.get(x) in (None, "")]
    if missing:
        length, force = UNITS[kind]
        raise PreflightError(
            f"[md-inputs] restraint '{where}': missing {', '.join(missing)}. "
            f"molechestra does not invent them: give r1..r4 in {length} and "
            f"rk2/rk3 (or k) in {force}.\n{_FORMAT_HELP}")
    for x in NUMBERS:
        # F254: no decimal comma ('1,000' would be read as 1.0) and no
        # inf/nan (float() accepts them and the writer crashed later)
        try:
            vals[x] = float(str(d[x]))
        except ValueError as e:
            raise PreflightError(
                f"[md-inputs] restraint '{where}': {x}={d[x]!r} is not a "
                "number (use a decimal POINT).") from e
        if not math.isfinite(vals[x]):
            raise PreflightError(
                f"[md-inputs] restraint '{where}': {x}={d[x]!r} is not a "
                "finite number.")

    r1, r2, r3, r4 = (vals[x] for x in ("r1", "r2", "r3", "r4"))
    if not r1 <= r2 <= r3 <= r4:
        raise PreflightError(
            f"[md-inputs] restraint '{where}': it has to be r1 <= r2 <= r3 <= "
            f"r4 (got {r1:g}, {r2:g}, {r3:g}, {r4:g}).")
    if vals["rk2"] < 0 or vals["rk3"] < 0:
        raise PreflightError(
            f"[md-inputs] restraint '{where}': negative force constant "
            f"(rk2={vals['rk2']:g}, rk3={vals['rk3']:g}).")
    if vals["rk2"] == 0 and vals["rk3"] == 0:
        raise PreflightError(
            f"[md-inputs] restraint '{where}': rk2 = rk3 = 0 restrains "
            "nothing. Remove it or give a force constant.")
    if kind == "dist" and r1 < 0:
        raise PreflightError(
            f"[md-inputs] restraint '{where}': a distance cannot be negative "
            f"(r1={r1:g} A).")
    if kind == "angle" and not (0.0 <= r1 and r4 <= 180.0):
        raise PreflightError(
            f"[md-inputs] restraint '{where}': a bond angle lies in [0, 180] "
            f"degrees (got r1={r1:g}, r4={r4:g}).")
    # F251: a wall of zero width does not exist. In disnrg the tail beyond r4
    # uses dif1 = r4 - r3 and df = 2 rk3 dif1, so r3 == r4 gives E = 0 above
    # r3 whatever rk3 is (and r1 == r2 the same below r2). The exception is a
    # lower side pinned at 0 (distance or angle), which cannot be crossed.
    if r3 == r4 and vals["rk3"] > 0:
        raise PreflightError(
            f"[md-inputs] restraint '{where}': r3 = r4 = {r3:g} leaves NO "
            "upper wall (Amber's tail beyond r4 has the slope of the parabola "
            "at r4, which is zero when r4 = r3). Put r4 above r3.")
    if r1 == r2 and vals["rk2"] > 0 and not (kind != "torsion" and r2 == 0):
        raise PreflightError(
            f"[md-inputs] restraint '{where}': r1 = r2 = {r2:g} leaves NO "
            "lower wall (the tail below r1 has the slope of the parabola at "
            "r1, zero when r1 = r2). Put r1 below r2.")
    if kind == "torsion":
        # F253: tornrg brings the torsion to within +-180 deg of
        # apmean = (r2 + r3)/2 before evaluating the well (nmr_lib.F90), so a
        # wall further than 180 deg from apmean is never reached and the
        # energy jumps at the antipode.
        apmean = (r2 + r3) / 2.0
        if apmean - r1 > 180.0 or r4 - apmean > 180.0:
            raise PreflightError(
                f"[md-inputs] restraint '{where}': for a torsion r1 and r4 "
                f"have to lie within 180 deg of the centre of the window "
                f"(r2+r3)/2 = {apmean:g} (got r1={r1:g}, r4={r4:g}). Amber "
                "takes the torsion to +-180 deg of that centre, so a wall "
                "beyond it is unreachable and the energy is discontinuous.")
    out = {"type": kind, "masks": atoms, **vals}
    if label:
        out["label"] = str(label)
    return out


def read_file(path: Path) -> list[dict]:
    """--restraints-file: JSON or YAML, a list of restraints or
    {"restraints": [...]}. Each restraint: {type, atoms: [masks], r1, r2, r3,
    r4, rk2, rk3 | k, label?}."""
    path = Path(path)
    if not path.is_file():
        raise PreflightError(f"[md-inputs] --restraints-file {path} does not "
                             "exist.")
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    try:
        if suffix == ".json":
            data = json.loads(text)
        elif suffix in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as e:
                raise PreflightError(
                    "[md-inputs] --restraints-file .yaml needs PyYAML (pip "
                    "install pyyaml); or write it as .json.") from e
            data = yaml.safe_load(text)
        else:
            raise PreflightError(
                f"[md-inputs] --restraints-file {path.name}: unsupported "
                "extension (use .json, .yaml or .yml). A ready-made Amber &rst "
                "file is not accepted as it is: its iat= are atom numbers that "
                "molechestra cannot check against the intent; write the masks in "
                "the JSON/YAML form instead.")
    except (ValueError, TypeError) as e:
        raise PreflightError(f"[md-inputs] --restraints-file {path.name} is "
                             f"unreadable: {e}") from e
    if isinstance(data, dict):
        data = data.get("restraints")
    if not isinstance(data, list) or not data:
        raise PreflightError(
            f"[md-inputs] --restraints-file {path.name}: expected a non-empty "
            "list of restraints (or a mapping with a 'restraints' list).")
    out = []
    for i, item in enumerate(data, 1):
        if not isinstance(item, dict):
            raise PreflightError(
                f"[md-inputs] --restraints-file {path.name}, entry {i}: it "
                "has to be a mapping {type, atoms, r1..r4, rk2, rk3}.")
        out.append(_normalise({str(k).lower(): v for k, v in item.items()},
                              f"{path.name}#{i}"))
    return out


def parse_stages(spec) -> tuple[str, ...]:
    """--restraint-stages 'min,heat,eq,prod' | 'all'."""
    words = [w.strip().lower() for w in
             str(spec or "").replace(",", " ").split() if w.strip()]
    if words == ["all"]:
        return STAGES
    bad = [w for w in words if w not in STAGES]
    if bad or not words:
        raise PreflightError(
            f"[md-inputs] --restraint-stages '{spec}': use a comma list of "
            f"{', '.join(STAGES)} (or 'all'). min = mini1-3, heat = heat.in, "
            "eq = every eq*.in, prod = md.in.")
    return tuple(s for s in STAGES if s in words)


def requested(a) -> tuple[list[dict], tuple[str, ...]]:
    """All the restraints the user asked for (flag + file) and the stages.

    Syntax only: this is what `all` checks BEFORE spending hours on docking
    and charges. The masks are resolved later, against the prmtop."""
    specs = _as_list(getattr(a, "restraint", None))
    items = [parse_spec(s) for s in specs]
    f = getattr(a, "restraints_file", None)
    if f:
        items += read_file(Path(f))
    stages_spec = getattr(a, "restraint_stages", None)
    if not items:
        if stages_spec:
            raise PreflightError(
                "[md-inputs] --restraint-stages was given but there is no "
                "--restraint or --restraints-file.")
        return [], ()
    if not stages_spec:
        raise PreflightError(
            "[md-inputs] restraints were given but not WHEN they apply. Pass "
            f"--restraint-stages with a comma list of {', '.join(STAGES)} "
            "(or 'all'). There is no default: a restraint in production "
            "changes the ensemble that is sampled, and that has to be a "
            "decision, not an accident.")
    return items, parse_stages(stages_spec)


def check_compatible(a, stages: tuple[str, ...]) -> None:
    """Aborts on the combinations that are not supported, with the reason."""
    if "prod" in stages and getattr(a, "gamd", False):
        raise PreflightError(
            "[md-inputs] restraints in production together with --gamd are "
            "not supported. The GaMD boost is computed from the potential "
            "energy and `analyze --gamd` reweights with it; whether the "
            "restraint energy enters that potential has not been verified "
            "in molechestra, and a reweighting built on the wrong potential gives "
            "wrong populations. Apply the restraints only in min/heat/eq, or "
            "drop --gamd.")


# --------------------------------------------------------------------------- #
# Resolving the masks against the topology                                    #
# --------------------------------------------------------------------------- #
class Topology:
    """Atom and residue names of a prmtop, enough to resolve one-atom masks."""

    def __init__(self, prmtop: Path):
        from . import prmtop as P
        self.path = Path(prmtop)
        self.names = P.field(self.path, "ATOM_NAME")
        self.res_labels = P.residue_labels(self.path)
        ptr = P.residue_pointers(self.path)
        n = len(self.names)
        if not self.names or len(ptr) != len(self.res_labels) or not ptr:
            raise PreflightError(
                f"[md-inputs] {self.path.name}: ATOM_NAME / RESIDUE_LABEL / "
                "RESIDUE_POINTER cannot be read; the restraint masks cannot "
                "be resolved.")
        # residue (0-based) of every atom
        self.res_of = [0] * n
        bounds = [*ptr, n + 1]
        for r in range(len(ptr)):
            for i in range(bounds[r] - 1, bounds[r + 1] - 1):
                self.res_of[i] = r
        self.first = [p - 1 for p in ptr]
        self.last = [b - 2 for b in bounds[1:]]
        # molecule (0-based) of every atom, to tell a group that spans several
        # molecules (F415). ATOMS_PER_MOLECULE is only in a solvated prmtop
        # (tleap writes it with SOLVENT_POINTERS), so its absence is normal
        # and the check is simply skipped.
        sizes = [int(x) for x in P.field(self.path, "ATOMS_PER_MOLECULE")]
        self.mol_of = None
        if sizes and sum(sizes) == n:
            self.mol_of = [m for m, size in enumerate(sizes)
                           for _ in range(size)]

    def describe(self, i: int) -> str:
        """'SER 2 OG (atom 14)' for the 0-based atom i."""
        r = self.res_of[i]
        return f"{self.res_labels[r]} {r + 1} {self.names[i]} (atom {i + 1})"

    def atoms_of(self, r: int) -> list[str]:
        return self.names[self.first[r]:self.last[r] + 1]

    def resolve(self, mask: str, where: str) -> int:
        """0-based index of the ONE atom `mask` selects; aborts otherwise."""
        m = mask.strip()
        num = _RE_ATOM_NUM.match(m)
        if num:
            i = int(num.group("num")) - 1
            if not 0 <= i < len(self.names):
                raise PreflightError(
                    f"[md-inputs] restraint {where}: mask '{mask}' points at "
                    f"atom {i + 1} and the prmtop has {len(self.names)}.")
            return i
        ra = _RE_RES_ATOM.match(m)
        # a residue NAME may carry '+'/'-' (Na+, Cl-): the check for the
        # multi-atom grammar skips a residue part that is an exact name
        multi = ra and (
            (_MULTI & set(ra.group("atom")))
            or (ra.group("res").strip() not in self.res_labels
                and _MULTI & set(ra.group("res"))))
        if not ra or multi:
            raise PreflightError(
                f"[md-inputs] restraint {where}: mask '{mask}' is not a "
                "one-atom mask. Only :RESNUM@ATOM, :RESNAME@ATOM and @ATOMNUM "
                "are accepted here; ranges, lists, wildcards and distance "
                "selections pick several atoms. If you DO mean the centre of "
                f"mass of several atoms, ask for it: com({mask}).")
        res, atom = ra.group("res").strip(), ra.group("atom").strip()
        if res.isdigit():
            r = int(res) - 1
            if not 0 <= r < len(self.res_labels):
                raise PreflightError(
                    f"[md-inputs] restraint {where}: residue {res} does not "
                    f"exist (the prmtop has {len(self.res_labels)}). Mind "
                    "that the number is the prmtop's sequential one (tleap "
                    "renumbers from 1), not the PDB's.")
            residues = [r]
        else:
            residues = [i for i, lab in enumerate(self.res_labels)
                        if lab == res]
            if not residues:
                names = sorted(set(self.res_labels))
                raise PreflightError(
                    f"[md-inputs] restraint {where}: there is no residue "
                    f"named '{res}' in {self.path.name} (names are "
                    f"case-sensitive). Present: {', '.join(names[:40])}"
                    f"{' ...' if len(names) > 40 else ''}.")
            if len(residues) > 1:
                shown = ", ".join(str(i + 1) for i in residues[:10])
                raise PreflightError(
                    f"[md-inputs] restraint {where}: ':{res}' matches "
                    f"{len(residues)} residues ({shown}"
                    f"{' ...' if len(residues) > 10 else ''}); the mask has "
                    f"to select ONE atom. Use :N@{atom} with the residue "
                    "number.")
        r = residues[0]
        hits = [i for i in range(self.first[r], self.last[r] + 1)
                if self.names[i] == atom]
        if len(hits) != 1:
            raise PreflightError(
                f"[md-inputs] restraint {where}: residue "
                f"{self.res_labels[r]} {r + 1} has "
                f"{'no' if not hits else len(hits)} atom(s) named '{atom}'. "
                f"Its atoms: {' '.join(self.atoms_of(r))}.")
        return hits[0]

    # ----------------------------------------------------------------- #
    # Groups (F415): com(MASK) -> every atom MASK selects                #
    # ----------------------------------------------------------------- #
    def _residues_of(self, spec: str, mask: str, where: str) -> list[int]:
        """0-based residues of `N`, `N-M` and residue names, comma separated."""
        out: list[int] = []
        for raw in spec.split(","):
            item = raw.strip()
            if not item:
                raise PreflightError(
                    f"[md-inputs] restraint {where}: mask '{mask}' has an "
                    f"empty item in its residue selection.\n  {_GROUP_HELP}")
            # a residue NAME first: names may look like a range (Cl-)
            named = [i for i, lab in enumerate(self.res_labels)
                     if lab == item]
            if named:
                if len(named) > 1:
                    # F415 review: the one-atom path ABORTS on an ambiguous
                    # name; in a group it is legitimate (all of them go in),
                    # but it has to be said. ':LIG' with two copies of the
                    # ligand is the centre of mass of BOTH.
                    shown = ", ".join(f"{self.res_labels[i]} {i + 1}"
                                      for i in named[:10])
                    LOG.warning(
                        "md-inputs: restraint %s: mask '%s': ':%s' matches %d "
                        "residues (%s%s) and ALL of them go into the group. "
                        "If you meant one, use its number.",
                        where, mask, item, len(named), shown,
                        ", ..." if len(named) > 10 else "")
                out += named
                continue
            rng = _RE_RANGE.match(item)
            if _RE_NUM.match(item):
                a = b = int(item)
            elif rng:
                a, b = int(rng.group("a")), int(rng.group("b"))
            else:
                names = sorted(set(self.res_labels))
                raise PreflightError(
                    f"[md-inputs] restraint {where}: mask '{mask}': there is "
                    f"no residue named '{item}' in {self.path.name} (names "
                    f"are case-sensitive). Present: {', '.join(names[:40])}"
                    f"{' ...' if len(names) > 40 else ''}.")
            if a > b:
                raise PreflightError(
                    f"[md-inputs] restraint {where}: mask '{mask}': the range "
                    f"'{item}' runs backwards.")
            if not (1 <= a and b <= len(self.res_labels)):
                raise PreflightError(
                    f"[md-inputs] restraint {where}: mask '{mask}': residue "
                    f"{a if a < 1 else b} does not exist (the prmtop has "
                    f"{len(self.res_labels)}). Mind that the number is the "
                    "prmtop's sequential one (tleap renumbers from 1), not "
                    "the PDB's.")
            out += list(range(a - 1, b))
        return out

    def _atoms_of_spec(self, spec: str, residues, mask: str,
                       where: str) -> list[int]:
        """0-based atoms of an `@...` selection, inside `residues` (all of them
        if it is None). Numbers and names are not mixed: either the whole
        selection is numeric (atom numbers, as Amber reads @12-20) or it is a
        list of atom names."""
        items = [x.strip() for x in spec.split(",")]
        if any(not x for x in items):
            raise PreflightError(
                f"[md-inputs] restraint {where}: mask '{mask}' has an empty "
                f"item in its atom selection.\n  {_GROUP_HELP}")
        numeric = [bool(_RE_NUM.match(x) or _RE_RANGE.match(x))
                   for x in items]
        if any(numeric) and not all(numeric):
            # molechestra's own rule, not Amber's: '@12,CA' could mean atom 12 plus
            # every CA, or residue-12's CA, and guessing is how a group ends
            # up holding something the user never asked for
            raise PreflightError(
                f"[md-inputs] restraint {where}: mask '{mask}' mixes atom "
                "numbers and atom names in the same @ selection, and molechestra "
                "does not guess which one you meant. Use one form, or write "
                f"two restraints.\n  {_GROUP_HELP}")
        n = len(self.names)
        out: list[int] = []
        if all(numeric):
            for item in items:
                rng = _RE_RANGE.match(item)
                a, b = ((int(item), int(item)) if not rng else
                        (int(rng.group("a")), int(rng.group("b"))))
                if a > b:
                    raise PreflightError(
                        f"[md-inputs] restraint {where}: mask '{mask}': the "
                        f"range '{item}' runs backwards.")
                if not (1 <= a and b <= n):
                    raise PreflightError(
                        f"[md-inputs] restraint {where}: mask '{mask}' points "
                        f"at atom {a if a < 1 else b} and the prmtop has {n}.")
                out += [i for i in range(a - 1, b)
                        if residues is None or self.res_of[i] in residues]
            return out
        for name in items:
            hits = [i for i in range(n) if self.names[i] == name
                    and (residues is None or self.res_of[i] in residues)]
            if not hits:
                where_txt = ("the whole prmtop" if residues is None else
                             "the selected residues")
                raise PreflightError(
                    f"[md-inputs] restraint {where}: mask '{mask}': there is "
                    f"no atom named '{name}' in {where_txt} (names are "
                    "case-sensitive).")
            out += hits
        return out

    def resolve_group(self, mask: str, where: str) -> list[int]:
        """0-based atoms of a `com(MASK)` position, sorted and without repeats.

        Aborts on an empty selection, on anything outside the documented
        grammar and on more than MAX_GROUP_ATOMS atoms."""
        inner = group_mask(mask)
        m = (inner if inner is not None else str(mask)).strip()
        if not m:
            raise PreflightError(
                f"[md-inputs] restraint {where}: 'com()' is empty.\n  "
                f"{_GROUP_HELP}")
        bad = sorted(_GROUP_FORBIDDEN & set(m))
        if bad:
            raise PreflightError(
                f"[md-inputs] restraint {where}: group mask '{m}' uses "
                f"{', '.join(repr(c) for c in bad)}; wildcards, distance "
                "selections and boolean operators of the cpptraj mask "
                f"grammar are not accepted.\n  {_GROUP_HELP}")
        if m.startswith(":"):
            res_spec, _, atom_spec = m[1:].partition("@")
        elif m.startswith("@"):
            res_spec, atom_spec = "", m[1:]
        else:
            raise PreflightError(
                f"[md-inputs] restraint {where}: group mask '{m}' starts with "
                f"neither ':' (residues) nor '@' (atoms).\n  {_GROUP_HELP}")
        residues = (sorted(set(self._residues_of(res_spec, m, where)))
                    if res_spec.strip() else None)
        if atom_spec.strip():
            idx = self._atoms_of_spec(atom_spec, set(residues) if residues
                                      is not None else None, m, where)
        elif residues is None:
            raise PreflightError(
                f"[md-inputs] restraint {where}: group mask '{m}' selects "
                f"nothing.\n  {_GROUP_HELP}")
        else:
            idx = [i for r in residues
                   for i in range(self.first[r], self.last[r] + 1)]
        idx = sorted(set(idx))
        if not idx:
            raise PreflightError(
                f"[md-inputs] restraint {where}: group mask '{m}' selects no "
                f"atom.\n  {_GROUP_HELP}")
        if len(idx) > MAX_GROUP_ATOMS:
            raise PreflightError(
                f"[md-inputs] restraint {where}: group mask '{m}' selects "
                f"{len(idx)} atoms and a group takes at most "
                f"{MAX_GROUP_ATOMS} ({GROUP_SOURCE}: 'A maximum of 200 atoms "
                "... are allowed in any group'). sander keeps that limit and "
                "molechestra can run mini1 with sander (--mini1-engine auto), so "
                "it is the one that counts. Narrow the mask, e.g. to the "
                "backbone or the CA of the region.")
        return idx

    def describe_group(self, mask: str, idx: list[int]) -> str:
        """'centre of mass of 9 atoms (com(:12-20@CA))' for the comment of the
        .disang, the log, state.json and the methods text."""
        return f"centre of mass of {len(idx)} atoms ({mask})"

    def residue_span(self, idx: list[int]) -> str:
        """'GLY 12 .. LEU 20 (9 residues)' for the log of a group.

        `..` is only used when the residues really are a contiguous run: a
        name like ':SER' picks residues scattered along the chain, and
        'SER 33 .. SER 195' read as a stretch of 163 residues (F415 review)."""
        res = sorted({self.res_of[i] for i in idx})
        first = f"{self.res_labels[res[0]]} {res[0] + 1}"
        if len(res) == 1:
            return first
        last = f"{self.res_labels[res[-1]]} {res[-1] + 1}"
        if res[-1] - res[0] + 1 == len(res):
            return f"{first} .. {last} ({len(res)} residues)"
        shown = ", ".join(f"{self.res_labels[i]} {i + 1}" for i in res[:8])
        return (f"{len(res)} residues, NOT contiguous: {shown}"
                f"{', ...' if len(res) > 8 else ''}")


def _read_inpcrd(inpcrd: Path, natom: int) -> list[tuple[float, float, float]]:
    """Coordinates of an ASCII inpcrd (title, NATOM, then 6F12.7)."""
    lines = Path(inpcrd).read_text(encoding="utf-8", errors="replace") \
        .splitlines()
    if len(lines) < 3 or int(lines[1].split()[0]) != natom:
        raise ValueError("not an ASCII inpcrd of this prmtop")
    vals = []
    for line in lines[2:]:
        for k in range(0, len(line.rstrip()), 12):
            vals.append(float(line[k:k + 12]))
            if len(vals) == 3 * natom:
                return [tuple(vals[i:i + 3]) for i in range(0, len(vals), 3)]
    raise ValueError("truncated inpcrd")


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def measure(kind: str, xyz: list) -> float:
    """Distance (A), angle or IUPAC torsion (deg) of 2/3/4 points."""
    if kind == "dist":
        return math.sqrt(_dot(_sub(xyz[0], xyz[1]), _sub(xyz[0], xyz[1])))
    if kind == "angle":
        u, v = _sub(xyz[0], xyz[1]), _sub(xyz[2], xyz[1])
        c = _dot(u, v) / math.sqrt(_dot(u, u) * _dot(v, v))
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))
    b1, b2, b3 = (_sub(xyz[1], xyz[0]), _sub(xyz[2], xyz[1]),
                  _sub(xyz[3], xyz[2]))
    n1, n2 = _cross(b1, b2), _cross(b2, b3)
    m = _cross(n1, b2)
    x = _dot(n1, n2)
    y = _dot(m, n2) / math.sqrt(_dot(b2, b2))
    return math.degrees(math.atan2(-y, x))


def centre_of_mass(xyz: list, atoms: list[int], masses: list[float]) -> tuple:
    """Mass-weighted centre of the 1-based `atoms`.

    This is what `ir6=0` means in the &rst ("center-of-mass averaging",
    GROUP_SOURCE), so it is how the starting value of a group restraint is
    measured too. Not the plain centroid."""
    w = [float(masses[i - 1]) for i in atoms]
    total = math.fsum(w)
    if total <= 0:
        raise ValueError("a group whose atoms have no mass")
    return tuple(math.fsum(wi * xyz[i - 1][k] for wi, i in zip(w, atoms))
                 / total for k in range(3))


def initial_values(items: list[dict], inpcrd: Path, natom: int,
                   masses: list[float] | None = None) -> None:
    """Adds `initial` (the value in the starting coordinates) to each
    restraint; best effort, it leaves None if the inpcrd cannot be read.

    A group position (F415) is measured at its CENTRE OF MASS, which needs the
    MASS section of the prmtop: without `masses` those restraints are left
    unmeasured instead of being measured with the wrong centre."""
    try:
        xyz = _read_inpcrd(inpcrd, natom)
    except (OSError, ValueError, IndexError) as e:
        LOG.info("md-inputs: the starting value of the restraints is not "
                 "measured (%s: %s).", Path(inpcrd).name, e)
        for r in items:
            r["initial"] = None
        return
    for n, r in enumerate(items, 1):
        groups = r.get("groups") or [None] * len(r["iat"])
        points = []
        for pos, atom in enumerate(r["iat"]):
            g = groups[pos]
            if g is None:
                points.append(xyz[atom - 1])
                continue
            if not masses or len(masses) < natom:
                LOG.info("md-inputs: the starting value of a group restraint "
                         "is not measured: the MASS section of the prmtop is "
                         "not available and ir6=0 is a CENTRE OF MASS.")
                points = None
                break
            try:
                points.append(centre_of_mass(xyz, g, masses))
            except ValueError as e:
                # a group of extra points (EPW of TIP4P, lone pairs) has no
                # mass and its centre of mass does not exist, for molechestra or
                # for Amber: that is a wrong restraint, not a measurement
                # that can be skipped (F415 review)
                raise PreflightError(
                    f"[md-inputs] restraint #{n} ({r['type']} "
                    f"{' '.join(r['masks'])}): {e}. ir6=0 is a centre of "
                    "mass; a group of massless particles (extra points, lone "
                    "pairs) does not have one. Put real atoms in the "
                    "group.") from e
            _warn_group_size(n, r, pos, points[-1], xyz, g)
        r["initial"] = (None if points is None else
                        round(measure(r["type"], points), 4))


def _warn_group_size(n: int, r: dict, pos: int, centre, xyz: list,
                     atoms: list[int]) -> None:
    """Warns when a group is WIDER than the window asked for it.

    A group of 16 CA spread over 20 A has a centre that can sit 4 A from
    another one while no real atom of either comes close; the restraint is
    legitimate, but it is not what most people read into 'r2 = 4' (F415
    review). Only for distances: for an angle or a torsion the size of the
    group does not compare with the window, which is in degrees."""
    if r["type"] != "dist":
        return
    radius = max(math.sqrt(_dot(_sub(xyz[i - 1], centre),
                                _sub(xyz[i - 1], centre))) for i in atoms)
    window = (r["r2"] + r["r3"]) / 2.0
    if radius > window:
        LOG.warning(
            "md-inputs: restraint %d: the group %s reaches %.1f A from its "
            "own centre, more than the window it is restrained to (r2-r3 = "
            "%s-%s A). Two centres at that distance do not mean two atoms "
            "at that distance.", n, r["masks"][pos], radius,
            _fmt(r["r2"]), _fmt(r["r3"]))


def _fmt(v: float) -> str:
    return f"{v:g}"


def resolve(items: list[dict], prmtop: Path) -> list[dict]:
    """Adds `iat` (1-based), `groups` and `atom_labels` to every restraint.

    `iat[p]` is the atom number of position p, or -1 if it is a group
    (`com(...)`, F415); `groups[p]` is then the list of 1-based atom numbers
    that go into `igr(p+1)`, and None otherwise."""
    from .resnames import BULK_SOLVENT
    prmtop = Path(prmtop)
    if not prmtop.is_file():
        raise PreflightError(
            f"[md-inputs] the restraints need the topology to resolve their "
            f"masks and {prmtop} does not exist. Run 'tleap' first (or "
            "'molechestra all').")
    top = Topology(prmtop)
    out = []
    for n, it in enumerate(items, 1):
        where = f"#{n} ({it['type']} {' '.join(it['masks'])})"
        idx, groups, labels = [], [], []
        for mask in it["masks"]:
            if group_mask(mask) is None:
                i = top.resolve(mask, where)
                idx.append([i])
                groups.append(None)
                labels.append(top.describe(i))
                continue
            g = top.resolve_group(mask, where)
            idx.append(g)
            groups.append([i + 1 for i in g])
            labels.append(top.describe_group(mask, g))
            LOG.info("md-inputs: restraint %s: %s is the centre of mass "
                     "(ir6=0) of %d atoms, %s.",
                     where, mask, len(g), top.residue_span(g))
            if top.mol_of is not None:
                mols = {top.mol_of[i] for i in g}
                if len(mols) > 1:
                    # F415 review: the centre of mass of atoms belonging to
                    # molecules that can drift apart is almost never what
                    # was meant, and nothing else in molechestra would say it
                    LOG.warning(
                        "md-inputs: restraint %s: the group %s spans %d "
                        "MOLECULES of the topology. Its centre of mass moves "
                        "with all of them and means nothing once they "
                        "separate. It is written because you asked.",
                        where, mask, len(mols))
        _check_positions(top, it, idx, groups, where)
        bulk = [top.describe(i) for pos in idx for i in pos
                if top.res_labels[top.res_of[i]] in BULK_SOLVENT]
        if bulk:
            LOG.warning(
                "md-inputs: restraint %s acts on bulk solvent/ions (%s%s). "
                "Those molecules exchange freely; restraining a given one is "
                "rarely what is meant. It is written because you asked.",
                where, "; ".join(bulk[:5]),
                ", ..." if len(bulk) > 5 else "")
        r = dict(it)
        r["iat"] = [-1 if g is not None else pos[0] + 1
                    for pos, g in zip(idx, groups)]
        r["groups"] = groups
        r["atom_labels"] = labels
        out.append(r)
    return out


def _check_positions(top, it: dict, idx: list[list[int]], groups: list,
                     where: str) -> None:
    """Two positions of the same restraint cannot be the same thing, and
    overlapping ones are worth saying out loud."""
    sets = [frozenset(pos) for pos in idx]
    for a in range(len(sets)):
        for b in range(a + 1, len(sets)):
            if sets[a] != sets[b]:
                continue
            if groups[a] is None and groups[b] is None:
                raise PreflightError(
                    f"[md-inputs] restraint {where}: the same atom appears "
                    f"twice ({top.describe(idx[a][0])}).")
            raise PreflightError(
                f"[md-inputs] restraint {where}: positions {a + 1} and "
                f"{b + 1} select the same atoms ({it['masks'][a]} and "
                f"{it['masks'][b]}); the distance between a group and itself "
                "is zero whatever it moves.")
    for a in range(len(sets)):
        for b in range(a + 1, len(sets)):
            shared = sets[a] & sets[b]
            if shared:
                LOG.warning(
                    "md-inputs: restraint %s: positions %d (%s) and %d (%s) "
                    "share %d atom(s). The restraint still has a meaning, but "
                    "an atom that is in both centres moves both of them.",
                    where, a + 1, it["masks"][a], b + 1, it["masks"][b],
                    len(shared))


# --------------------------------------------------------------------------- #
# Writing                                                                      #
# --------------------------------------------------------------------------- #
def _f(v: float) -> str:
    """A real for the namelist, always with a decimal point."""
    v = float(v)
    return f"{v:.1f}" if v == int(v) else repr(v)


def _igr_lines(groups: list) -> list[str]:
    """`igrn=` for every group position, wrapped so no record gets long.

    Every list is closed with an explicit 0: the manual says only the atoms
    that are needed have to be given and that unspecified elements default to
    0, and its own example writes that trailing zero (GROUP_SOURCE). Writing
    it means the list ends where molechestra means it to end, and not where a
    longer igr of the previous namelist would."""
    out = []
    for pos, g in enumerate(groups or [], 1):
        if not g:
            continue
        head = f"      igr{pos}="
        line = head
        # the terminator occupies an element of igrN(1..200): with a FULL
        # group there is no room for it, and none is needed either, because
        # every element of the array is written (F415 review)
        numbers = [str(i) for i in g]
        if len(g) < MAX_GROUP_ATOMS:
            numbers.append("0")
        for num in numbers:
            piece = num + ","
            if line != head and len(line) + len(piece) > 76:
                out.append(line)
                line = " " * len(head) + piece
            else:
                line += piece
        out.append(line)
    return out


def disang_text(items: list[dict], prmtop_sha: str = "") -> str:
    """The DISANG file: one &rst per restraint, each preceded by a comment
    line that says which atoms (or which centre of mass) and in which units."""
    lines = ["# molechestra md-inputs: user restraints (Amber &rst namelists, read "
             "with nmropt=1 + DISANG=)",
             f"# atom numbers valid ONLY for the prmtop with sha256 "
             f"{prmtop_sha or '?'}",
             "# E = rk2 (r - r2)^2 below r2, 0 between r2 and r3, rk3 (r - r3)^2 "
             "above r3, linear beyond r1/r4 (no 1/2 factor)"]
    for n, r in enumerate(items, 1):
        length, force = UNITS[r["type"]]
        lines.append(f"# {n}. {r['type']}: {' - '.join(r['atom_labels'])}"
                     f"{'  [' + r['label'] + ']' if r.get('label') else ''}; "
                     f"r in {length}, rk in {force}")
        iat = ",".join(str(i) for i in r["iat"])
        groups = r.get("groups") or []
        body = (f"iat={iat}, r1={_f(r['r1'])}, r2={_f(r['r2'])}, "
                f"r3={_f(r['r3'])}, r4={_f(r['r4'])}, rk2={_f(r['rk2'])}, "
                f"rk3={_f(r['rk3'])},")
        if not any(groups):
            lines.append(f" &rst {body} &end")
            continue
        # iat(n) < 0 marks the group; ir6=0 (centre-of-mass averaging) goes in
        # EVERY namelist with one, because its default is whatever the last
        # namelist that set it used (GROUP_SOURCE)
        lines.append("#    iat < 0: that position is a group, its atoms are "
                     "in igr; ir6=0 = centre of mass")
        lines.append(f" &rst {body} ir6=0,")
        lines += _igr_lines(groups)
        lines.append(" &end")
    return "\n".join(lines) + "\n"


_RE_CNTRL_END = re.compile(r"(&cntrl.*?\n)(\s*&end\s*\n)", re.DOTALL)
_RE_WT_END = re.compile(r"^.*&wt\s+type\s*=\s*'END'.*\n", re.MULTILINE
                        | re.IGNORECASE)


def inject(text: str) -> str:
    """Turns on nmropt=1 in an .in and adds the DISANG redirection.

    The `&wt type='END'` + `DISANG=` block goes RIGHT AFTER the &cntrl (or
    after the existing &wt of heat.in, which already has nmropt=1 for the
    temperature ramp): the &wt namelists are read in order after &cntrl, and
    the redirection lines after the END card."""
    m = _RE_CNTRL_END.search(text)
    if not m:
        raise PreflightError("[md-inputs] internal: .in without a &cntrl ... "
                             "&end block; cannot add the restraints.")
    cntrl = m.group(1)
    if re.search(r"nmropt\s*=\s*1", cntrl):
        pass
    elif re.search(r"nmropt\s*=\s*0", cntrl):
        cntrl = re.sub(r"nmropt\s*=\s*0", "nmropt=1", cntrl)
    else:
        cntrl = cntrl + "  nmropt=1,\n"
    text = text[:m.start()] + cntrl + m.group(2) + text[m.end():]
    redirect = f"DISANG={DISANG_NAME}\nLISTOUT=POUT\n"
    wt = _RE_WT_END.search(text)
    if wt:
        return text[:wt.end()] + redirect + text[wt.end():]
    m = _RE_CNTRL_END.search(text)
    end = m.end()
    return text[:end] + " &wt type='END' &end\n" + redirect + text[end:]


def summary(items: list[dict], stages: tuple[str, ...]) -> list[dict]:
    """What goes into state.json: everything needed to audit or rebuild."""
    out = []
    for r in items:
        length, force = UNITS[r["type"]]
        d = {"type": r["type"], "masks": r["masks"], "iat": r["iat"],
             "atoms": r["atom_labels"],
             **{k: r[k] for k in NUMBERS},
             "units": {"r": length, "rk": force},
             "stages": list(stages)}
        if any(r.get("groups") or []):
            # F415: iat < 0 says 'group' and the atoms live here (igr), so the
            # restraint can be rebuilt from state.json alone
            d["groups"] = r["groups"]
            d["ir6"] = 0
        if r.get("label"):
            d["label"] = r["label"]
        if "initial" in r:
            d["initial"] = r["initial"]
        out.append(d)
    return out
