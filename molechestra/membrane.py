"""membrane.py - protein-membrane systems (lipid bilayer) for molechestra.

It covers the first item of PROJECT.md 13.1 ("missing functionality"): until
now molechestra solvated everything in a water box, which for a membrane protein is
the wrong system.

The packing is done by **packmol-memgen** (it comes with AmberTools) and the
topology is still built by the `tleap` stage of molechestra, not by packmol-memgen:
the binary knows nothing about the RESP charges of the ligand or the cofactor's
own frcmod, so it is only asked to PACK (lipids + water + counterions around the
complex) and molechestra adds the background salt (F569) and parameterises afterwards.


Why Lipid21 and why TIP3P (it is not a choice of ours)
------------------------------------------------------
`ambermd.org/AmberModels_lipids.php` says literally "LIPID21 is the latest and
recommended lipid force field" and "LIPID21 is available in AmberTools22 and
subsequent releases". The `leaprc.lipid21` that AmberTools installs makes it
clear that it is meant to be loaded IN ADDITION TO a protein leaprc ("this file
is designed to be used in addition to one of the standard protein force field
leaprc files"), which is exactly how the `tleap` stage uses it.

The water of a membrane is TIP3P by default for the same reason we do not
make up charges: Lipid21 was parameterised and validated with TIP3P. From the
"Molecular Dynamics Simulations" section of the paper: "Water was modeled using
the TIP3P water model and counterions using the Aqvist parameters". The 20
bilayers of its Table 1 (3 x 300 ns each) the area per lipid, the thickness and
the NMR order parameters were measured on are made with TIP3P. Running Lipid21
with another water is running something nobody validated, so another model of
`s09_tleap.WATER_MODELS` (each with its own coherent ion set) is only accepted
with the explicit opt-in --membrane-allow-unvalidated-water, and then it is
declared as unvalidated in the log, in validation.json and in methods (F665).

Lipid17 is not offered (F666): AmberTools 26 installs it only under
`dat/leap/cmd/oldff/` (the folder of retired force fields), and
ambermd.org/AmberModels_lipids.php calls Lipid21 "the latest and recommended
lipid force field" that "extends upon the LIPID14 and LIPID17 force fields".


The three things of the published protocol that are NOT the molechestra defaults
---------------------------------------------------------------------------
1. **Semi-isotropic barostat (ntp=3).** The paper couples "x- and y- box
   vectors ... with the z-vector allowed to change freely". With the ntp=1 of
   the rest of molechestra the box scales equally along the three axes and the
   bilayer deforms: it is not a difference in efficiency, it is another system.
   `s11_mdinputs` imposes it when the system is a membrane one.

2. **Berendsen barostat and not Monte Carlo.** molechestra uses Monte Carlo in
   everything else. The paper ran the 20 lipids with both and measured that MC
   depresses the area per lipid: "areas per lipid are depressed for all lipid
   types, dropping by an average of 3.78 A^2. We therefore recommend the
   Berendsen barostat pressure coupling for lipid bilayer simulations in
   AMBER". It is the only place in molechestra where the general default is turned
   around.

3. **A cutoff of 10 A** ("a real space cutoff of 10 A"), against the 9 A of the
   rest of the pipeline, and an analytic long-range dispersion correction
   applied to the energy and to the pressure. `s11_mdinputs` writes cut=10.0
   in the MD stages of a membrane (F525: until 2026-12-06 it said so here and
   wrote 9.0); the dispersion correction is vdwmeth=1, the engine default.

What else `s11_mdinputs` changes for a membrane (F511/F521, 2026-12-06): the
lipids are held only in mini1/mini2 and are free in mini3, heat and the NPT
stages (Amber tutorial 38, the protein + packmol-memgen + Lipid21 reference,
restrains only ':PROTEIN' in its NVT/NPT stages, "optionally on the membrane").
That DIVERGES from Lipid21, Lipid14 and tutorial 16, which keep the lipids
restrained during the 5 ps NVT and the 100 ps NPT heating of their PURE,
already relaxed bilayers ("restraints of 5 kcal/mol/A2 on nonsolvent
molecules"); the choice and why are in ANALISIS F511. Also: Berendsen taup =
1.0 ps (Lipid21: "a pressure relaxation time of 1 ps"); skinnb = 5 A in the MD
stages (tutorials 38 and 16); and a 5 ps NVT from 0 to 100 K, with the heating
to T in the first NPT stage over 100 ps (tutorial 38 06/07; Lipid21). The
declared differences with Lipid21 (gamma_ln 2 against 1, 300 K against the
temperatures of its Table 1, the minimisation) are in PROJECT.md 5.30.

The thermostat does match: Langevin, although the paper uses gamma = 1 ps^-1
and the molechestra default is 2 ps^-1 (both within the usual range; it is not
changed).


Counterions: the measured result that forces a warning
------------------------------------------------------
molechestra uses Joung-Cheatham. For an ENTIRELY anionic bilayer that is measured to
be bad: "during validation runs of anionic lipids using either K+, Na+, or Ca2+
counterions and JC parameters, bilayers were observed to condense and adopt an
area per lipid below experiment ... We therefore used K+ counterions and ff99
parameters in the present work". For the normal case (mostly PC with minor
fractions of anionic lipids) the same paper measured 1 us of POPC and DMPC with
0.15 M NaCl and JC and concluded that "this does not significantly alter the
bilayer structure". That is why the warning only fires when there is NO
zwitterionic phospholipid to cushion it, and not every time an anionic one
shows up.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from . import geometry
from .defaults import value
from .errors import PreflightError
from .resnames import BULK_SOLVENT
from .state import (MEMBRANE_MD_OPTIONS, MEMBRANE_OPTIONS,
                    MEMBRANE_REPORT_OPTIONS, MEMBRANE_RUN_OPTIONS)

LOG = logging.getLogger("molechestra")

#: AmberTools binary that packs the bilayer.
BIN = "packmol-memgen"

#: lipid force field. See the header of the module.
LIPID_FF = "lipid21"

#: water Lipid21 was parameterised and validated with. Any other model needs
#: the explicit opt-in below and is declared as unvalidated (F665).
VALIDATED_WATER = "tip3p"

#: F665: the opt-in that turns the abort for a non-TIP3P water into a warning.
UNVALIDATED_WATER_FLAG = "--membrane-allow-unvalidated-water"

#: F665: the values `packmol-memgen --ffwat` accepts in AmberTools 26
#: (packmol-memgen 2026.3.25, argparse `choices` of its main.py). It only uses
#: them in its own --parametrize step, which molechestra does not run, so the
#: packed coordinates do not depend on it (the water is always its 3-site WAT
#: template); it is passed so that its log and its JSON name the real model.
MEMGEN_FFWAT = ("tip3p", "tip4pd", "tip4pew", "opc3", "opc", "spce",
                "spceb", "fb3")

#: barostat the paper recommends for bilayers (against the 'mc' of molechestra).
RECOMMENDED_BAROSTAT = "berendsen"

#: real-space cutoff of the published protocol, in A; md-inputs uses it for
#: the MD stages of a membrane (F525) and 9.0 everywhere else.
PUBLISHED_CUT = 10.0

#: default composition: the most widely used model bilayer and one of the ones
#: the paper validates against experiment (Table 3: area per lipid 63.92 +-
#: 0.09 A^2 at 303 K against 64.3 and 68.3 experimental).
DEFAULT_LIPIDS = value("membrane_lipids")

#: NEUTRAL components that are NOT phospholipids and therefore do not cushion
#: an anionic bilayer. In the residue set of Lipid21 (`lipid21.lib` of
#: AmberTools 26: AR CHL DHA LAL MY OL PA PC PE PGR PGS PS SA SPM ST) the only
#: neutral module that is not a phospholipid head is cholesterol.
STEROLS = frozenset({"CHL1", "CHL"})

CITATIONS = {
    "lipid21": {
        "texto": ("Dickson, C. J.; Walker, R. C.; Gould, I. R. Lipid21: "
                  "Complex Lipid Membrane Simulations with AMBER. "
                  "J. Chem. Theory Comput. 2022, 18, 1726-1736."),
        "doi": "10.1021/acs.jctc.1c01217",
    },
    "packmol-memgen": {
        "texto": ("Schott-Verdugo, S.; Gohlke, H. PACKMOL-Memgen: A "
                  "Simple-To-Use, Generalized Workflow for "
                  "Membrane-Protein-Lipid-Bilayer System Building. "
                  "J. Chem. Inf. Model. 2019, 59, 2522-2528."),
        "doi": "10.1021/acs.jcim.9b00269",
    },
    "packmol": {
        "texto": ("Martinez, L.; Andrade, R.; Birgin, E. G.; Martinez, J. M. "
                  "PACKMOL: A package for building initial configurations for "
                  "molecular dynamics simulations. J. Comput. Chem. 2009, 30, "
                  "2157-2164."),
        "doi": "10.1002/jcc.21224",
    },
    # F566/F567: the bilayer equilibration and how its plateau is judged
    # (Amber tutorial 38 has no DOI: it is in methods.CITATIONS)
    "membrane-best-practices": {
        "texto": ("Smith, D. J.; Klauda, J. B.; Sodt, A. J. Simulation Best "
                  "Practices for Lipid Membranes [Article v1.0]. Living J. "
                  "Comput. Mol. Sci. 2019, 1, 5966."),
        "doi": "10.33011/livecoms.1.1.5966",
    },
    "venable2015": {
        "texto": ("Venable, R. M.; Brown, F. L. H.; Pastor, R. W. Mechanical "
                  "properties of lipid bilayers from molecular dynamics "
                  "simulation. Chem. Phys. Lipids 2015, 192, 60-74."),
        "doi": "10.1016/j.chemphyslip.2015.07.014",
    },
    "ppm3": {
        "texto": ("Lomize, A. L.; Todd, S. C.; Pogozheva, I. D. Spatial "
                  "arrangement of proteins in planar and curved membranes by "
                  "PPM 3.0. Protein Sci. 2022, 31, 209-220."),
        "doi": "10.1002/pro.4219",
    },
    "memembed": {
        "texto": ("Nugent, T.; Jones, D. T. Membrane protein orientation and "
                  "refinement using a knowledge-based statistical potential. "
                  "BMC Bioinformatics 2013, 14, 276."),
        "doi": "10.1186/1471-2105-14-276",
    },
}

#: `Lipid  Charge  Long-name`, skipping the ASCII banner and the header.
#: F397: the codes of the extension reach 7 characters and can end in '-'
#: (SAPI45A, SAPI45-, P3-), so {2,5} without '-' left them out
_RE_LIPID = re.compile(r"^([A-Z][A-Z0-9-]{2,7})\s+(-?\d+)\s+\S")


# --------------------------------------------------------------------------- #
# composition                                                                  #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Leaflet:
    """The lipids of ONE leaflet and how many of each: a proportion, or an
    absolute number if the composition says `absolute`."""

    lipids: tuple[str, ...]
    amounts: tuple[int, ...]

    def total(self) -> int:
        return sum(self.amounts)


@dataclass(frozen=True)
class Composition:
    """Which lipids the bilayer carries and in what proportion.

    One `Leaflet` is a symmetric bilayer (the usual case, and all the pipeline
    had before F394); two is an asymmetric one, which packmol-memgen takes
    with '//'. `absolute` swaps `--ratio` for `--lipnum`: exact numbers of
    lipids per leaflet instead of a proportion.
    """

    leaflets: tuple[Leaflet, ...]
    absolute: bool = False

    @property
    def lipids(self) -> tuple[str, ...]:
        """Every lipid of the bilayer, in order and without repeats: what
        `validate` and the charge warnings look at."""
        out: list[str] = []
        for leaf in self.leaflets:
            for lp in leaf.lipids:
                if lp not in out:
                    out.append(lp)
        return tuple(out)

    @property
    def ratio(self) -> tuple[int, ...]:
        """Only for the symmetric case, which is what the rest of the pipeline
        reads."""
        return self.leaflets[0].amounts if len(self.leaflets) == 1 else ()

    @property
    def asymmetric(self) -> bool:
        return len(self.leaflets) > 1

    def per_leaflet(self) -> tuple[int, ...]:
        return tuple(leaf.total() for leaf in self.leaflets)

    def amount_flag(self) -> str:
        """Which flag of packmol-memgen the second string goes in."""
        return "--lipnum" if self.absolute else "--ratio"

    def as_flags(self) -> tuple[str, str]:
        """The two strings packmol-memgen expects (`--lipids`, and `--ratio`
        or `--lipnum`), with '//' between leaflets."""
        return ("//".join(":".join(leaf.lipids) for leaf in self.leaflets),
                "//".join(":".join(str(n) for n in leaf.amounts)
                          for leaf in self.leaflets))

    def amount_of(self, lipid: str) -> int:
        return sum(n for leaf in self.leaflets
                   for lp, n in zip(leaf.lipids, leaf.amounts) if lp == lipid)

    def fraction(self, lipid: str) -> float:
        """Share of that lipid in the WHOLE bilayer (both leaflets)."""
        total = sum(leaf.total() for leaf in self.leaflets)
        return self.amount_of(lipid) / total if total else 0.0


#: leaflet separator of packmol-memgen (`--lipids CHL1:DOPC//DOPE`)
LEAFLET_SEP = "//"


def parse_composition(lipid_spec: str, ratio: str | None, *,
                      absolute: bool = False) -> Composition:
    """`'POPC:CHL1'`, `'9:1'` -> Composition, aborting with the exact reason.

    With `//` the composition is asymmetric, one group per leaflet (F394), and
    with `absolute=True` the amounts are exact numbers of lipids
    (`--lipnum`) instead of a proportion.
    """
    flag = "--membrane-count" if absolute else "--membrane-ratio"
    groups = [g for g in str(lipid_spec).split(LEAFLET_SEP)]
    names_per_leaflet = [
        tuple(x.strip().upper() for x in g.split(":") if x.strip())
        for g in groups]
    if not any(names_per_leaflet) or not names_per_leaflet[0]:
        raise PreflightError(
            "[membrane] --membrane was left empty. One or several lipids "
            f"separated by ':' are expected (for instance '{DEFAULT_LIPIDS}' "
            "or 'POPC:CHL1'), and '//' between the two leaflets of an "
            "asymmetric bilayer ('CHL1:POPC:PSM//CHL1:POPC:POPE:POPS').")
    if len(names_per_leaflet) > 2:
        raise PreflightError(
            f"[membrane] --membrane '{lipid_spec}' describes "
            f"{len(names_per_leaflet)} leaflets. molechestra builds ONE bilayer: "
            "two groups at most, separated by '//' (packmol-memgen stacks "
            "several bilayers, but that changes the box, the restraints and "
            "the analysis, and molechestra does not support it).")
    for i, names in enumerate(names_per_leaflet, 1):
        if not names:
            raise PreflightError(
                f"[membrane] --membrane '{lipid_spec}': leaflet {i} was left "
                "without lipids.")

    n_leaflets = len(names_per_leaflet)
    if ratio is None or not str(ratio).strip():
        if absolute:
            raise PreflightError(
                f"[membrane] --membrane-count is needed: with absolute "
                "numbers of lipids there is nothing to guess. For "
                f"'{lipid_spec}', one number per lipid"
                + (" and leaflet, with '//' between leaflets"
                   if n_leaflets > 1 else "") + ".")
        total = sum(len(n) for n in names_per_leaflet)
        if total > 1:
            example = LEAFLET_SEP.join(":".join(["1"] * len(n))
                                       for n in names_per_leaflet)
            raise PreflightError(
                f"[membrane] --membrane '{lipid_spec}' has {total} lipids "
                "but no --membrane-ratio was passed. The proportion of a "
                "mixture is not guessed: pass it explicitly, for instance "
                f"--membrane-ratio {example}.")
        return Composition((Leaflet(names_per_leaflet[0], (1,)),))

    amount_groups = str(ratio).split(LEAFLET_SEP)
    if len(amount_groups) != n_leaflets:
        raise PreflightError(
            f"[membrane] --membrane describes {n_leaflets} leaflet(s) "
            f"('{lipid_spec}') and {flag} {len(amount_groups)} "
            f"('{ratio}'). They have to go in the same order and in the same "
            "number, with '//' between leaflets.")

    leaflets = []
    for i, (names, group) in enumerate(zip(names_per_leaflet,
                                           amount_groups), 1):
        raw = [x.strip() for x in group.split(":") if x.strip()]
        where = f" of leaflet {i}" if n_leaflets > 1 else ""
        if len(raw) != len(names):
            raise PreflightError(
                f"[membrane] --membrane has {len(names)} lipids"
                f"{where} ({', '.join(names)}) but {flag} has {len(raw)} "
                f"terms there ({', '.join(raw)}). They have to go in the same "
                "order and in the same number.")
        values = []
        for term in raw:
            try:
                v = int(term)
            except ValueError:
                raise PreflightError(
                    f"[membrane] {flag} '{ratio}': the term '{term}'"
                    f"{where} is not a whole number.") from None
            if v < 0:
                raise PreflightError(
                    f"[membrane] {flag} '{ratio}': the term '{term}'"
                    f"{where} is negative.")
            values.append(v)
        if sum(values) == 0:
            raise PreflightError(
                f"[membrane] {flag} '{ratio}' adds up to zero{where}: the "
                "bilayer would be left without a single lipid.")
        leaflets.append(Leaflet(names, tuple(values)))

    return Composition(tuple(leaflets), absolute=absolute)


def _memgen_main_file() -> Path | None:
    """The main.py of the installed packmol_memgen, without importing it."""
    import importlib.util
    try:
        spec = importlib.util.find_spec("packmol_memgen.main")
    except (ImportError, ValueError):
        return None
    return Path(spec.origin) if spec and spec.origin else None


def lipnum_supported(module_file: Path | None = None) -> tuple[bool, str]:
    """Whether the installed packmol-memgen can do `--lipnum` (F396).

    In 2026.3.25 (AmberTools 26) `main.py` uses `np.` seven times and NEVER
    imports numpy, so the `--lipnum` branch dies with
    `NameError: name 'np' is not defined` (main.py:1592,
    `x_len = y_len = np.sqrt(pond_lip_apl)`; measured on the GPU station, 2026-11-25).
    It is checked by reading the source, without running or importing it: if
    the module uses `np.` and does not import numpy, that path is broken.
    """
    import ast
    path = module_file or _memgen_main_file()
    if path is None or not Path(path).is_file():
        return (True, "")          # it cannot be checked: it is not blocked
    try:
        src = Path(path).read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(src)
    except (OSError, SyntaxError):
        return (True, "")
    uses_np = any(isinstance(n, ast.Name) and n.id == "np"
                  for n in ast.walk(tree))
    if not uses_np:
        return (True, "")
    imports_np = any(
        (isinstance(n, ast.Import)
         and any(a.name == "numpy" for a in n.names))
        or (isinstance(n, ast.ImportFrom) and n.module == "numpy")
        for n in ast.walk(tree))
    if imports_np:
        return (True, "")
    return (False,
            f"the installed packmol-memgen ({Path(path).parent.name}) uses "
            "`np.` and does not import numpy, so its --lipnum path dies with "
            "`NameError: name 'np' is not defined`")


#: F882: the curved geometry of packmol-memgen 2026.3.25 that DOES run. Its
#: branch formats with `%s` over the three strings argparse left
#: (`main.py:1368`, " XY Gauss curvature (s_x,s_y,h)   = %s %s %s "), so it
#: never reaches the defect below. Verified: `--xygauss 10 10 10` wrote its
#: `packmol.inp`, `--curvature` did not.
CURVED_FLAG_OK = "--xygauss"


def _curvature_str_format(tree) -> int | None:
    """Line of the f-string that formats a `curvature` with an `s` code."""
    import ast
    for node in ast.walk(tree):
        if not isinstance(node, ast.FormattedValue):
            continue
        val = node.value
        name = (val.attr if isinstance(val, ast.Attribute)
                else val.id if isinstance(val, ast.Name) else None)
        if name != "curvature":
            continue
        spec = node.format_spec
        if not isinstance(spec, ast.JoinedStr):
            continue
        text = "".join(v.value for v in spec.values
                       if isinstance(v, ast.Constant)
                       and isinstance(v.value, str))
        # `<9s`, `>9s`, `9s`, `s`: the type code is the last character
        if text.endswith("s"):
            return getattr(node, "lineno", 0) or 0
    return None


def _curvature_is_float(tree) -> bool:
    """Whether argparse turns `--curvature` into a float."""
    import ast
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            continue
        if not any(isinstance(a, ast.Constant) and a.value == "--curvature"
                   for a in node.args):
            continue
        if any(kw.arg == "type" and isinstance(kw.value, ast.Name)
               and kw.value.id == "float" for kw in node.keywords):
            return True
    return False


def curvature_supported(module_file: Path | None = None) -> tuple[bool, str]:
    """Whether the installed packmol-memgen can do `--curvature` (F882).

    In 2026.3.25 (AmberTools 26) the geometry report of `main.py` writes the
    curvature with a STRING format code over a float::

        logger.info(f" Membrane curvature          (1/A)= {self.curvature:<9s} ")

    and `self.curvature` is a float either way (argparse `type=float`, or
    `self.curvature = 1/self.curv_radius` for `--curv_radius`), so ANY value
    dies with `ValueError: Unknown format code 's' for object of type
    'float'`. The f-string is built when the call is made, before the logger
    decides anything, so it does not depend on `--verbose`; and it is in
    `_process_proteins_and_geometry`, upstream of the `packmol.inp`, so it
    dies with `--notrun` too and leaves no input behind.

    As in `lipnum_supported` (F396) it is read from the source with AST,
    without importing or running it, and it is blocked only when BOTH halves
    of the defect are there: the `s` code over a `curvature`, and the
    `type=float` that guarantees it is a number. An installation where either
    one was fixed upstream is let through.
    """
    import ast
    path = module_file or _memgen_main_file()
    if path is None or not Path(path).is_file():
        return (True, "")          # it cannot be checked: it is not blocked
    try:
        src = Path(path).read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(src)
    except (OSError, SyntaxError):
        return (True, "")
    line = _curvature_str_format(tree)
    if line is None or not _curvature_is_float(tree):
        return (True, "")
    return (False,
            f"the installed packmol-memgen ({Path(path).parent.name}) "
            f"formats its curvature with a string code over a float "
            f"({path}:{line}, `{{self.curvature:<9s}}`), so --curvature and "
            "--curv_radius die with `ValueError: Unknown format code 's' for "
            "object of type 'float'` before the packmol.inp is written")


#: F882: the two console options that reach packmol-memgen's `--curvature`
#: and `--curv_radius`. They are read with `getattr`: the guard has to fire
#: wherever the curved bilayer is wired up, and it says nothing when they are
#: not there.
CURVATURE_OPTIONS = (("--membrane-curvature", "membrane_curvature"),
                     ("--membrane-curv-radius", "membrane_curv_radius"))


def check_curvature(a) -> None:
    """Aborts if a curved bilayer was asked for and that packmol-memgen
    cannot build it (F882). It is a bug of the binary, not of molechestra."""
    asked = [flag for flag, dest in CURVATURE_OPTIONS
             if getattr(a, dest, None) is not None]
    if not asked:
        return
    ok, why = curvature_supported()
    if ok:
        return
    raise PreflightError(
        f"[membrane] {', '.join(asked)} cannot be used: {why}.\n"
        "  It is a bug of that packmol-memgen, not of molechestra, and it is only "
        "on that path: a flat bilayer and " + CURVED_FLAG_OK + " do pack.\n"
        "  Ways out: (a) the only curved geometry this installation can "
        f"build is `{CURVED_FLAG_OK} s_x s_y h`, or (b) patch the installed "
        "main.py, writing `{self.curvature:<9}` (no `s`) on that line, or "
        "(c) update packmol-memgen.\n"
        f"  Careful with (a): {CURVED_FLAG_OK} is a 2D gaussian in the xy "
        "plane and --curvature is a spherical cap of radius 1/curvature "
        "(`--curv_radius`: 'as if on a vesicle with the provided radius', "
        "its own --help). They are not the same geometry.")


def composition_from_args(args) -> Composition:
    """The bilayer composition of the console, in ONE place (F394): the
    ratio and the absolute count are mutually exclusive."""
    ratio = getattr(args, "membrane_ratio", None)
    count = getattr(args, "membrane_count", None)
    if ratio and count:
        raise PreflightError(
            "[membrane] --membrane-count and --membrane-ratio cannot go "
            "together: the first gives exact numbers of lipids per leaflet "
            "(packmol-memgen --lipnum) and the second a proportion "
            "(--ratio). Choose one.")
    if count:
        ok, why = lipnum_supported()                        # F396
        if not ok:
            raise PreflightError(
                f"[membrane] --membrane-count cannot be used: {why}.\n"
                "  It is a bug of that packmol-memgen, not of molechestra, and it "
                "is only on that path.\n"
                "  Ways out: (a) pass the same numbers as a PROPORTION with "
                f"--membrane-ratio {count} -the composition comes out in the "
                "same proportion and the total per leaflet is decided by the "
                "box-, or (b) patch the `import numpy as np` into the "
                "installed main.py, or (c) update packmol-memgen.\n"
                "  Careful with (a): the FRACTIONS are respected, the exact "
                "numbers are not.")
        return parse_composition(args.membrane, count, absolute=True)
    return parse_composition(args.membrane, ratio)


# --------------------------------------------------------------------------- #
# the list of lipids comes from the binary, not from a copy of ours            #
# --------------------------------------------------------------------------- #
#: what the catalogue writes next to a lipid of the extension (verified on
#: a real run: "***Parameters from PACKMOL-Memgen Lipid_ext")
_EXT_MARK = "Lipid_ext"


def parse_charges(text: str, *, with_extension: bool = False):
    """`{code: formal charge}` out of `packmol-memgen --available_lipids`.

    With `with_extension=True` it also returns the set of lipids the
    catalogue marks as coming from the BETA extension `lipid_ext` (F397).
    """
    charges: dict[str, int] = {}
    extension: set[str] = set()
    for line in text.splitlines():
        m = _RE_LIPID.match(line)
        if m:
            charges[m.group(1)] = int(m.group(2))
            if _EXT_MARK in line:
                extension.add(m.group(1))
    return (charges, extension) if with_extension else charges


def needs_extension(comp: Composition, extension: set[str]) -> list[str]:
    """Which lipids of the composition come from `lipid_ext` (F397)."""
    return [lp for lp in comp.lipids if lp in extension]


def extension_warning(lipids: list[str]) -> str | None:
    """What has to be said out loud when the bilayer uses `lipid_ext` (F397).

    Sources, both readable in the installation itself: the header of
    `frcmod.lipid_ext` ("AMBER Lipid Force Field Extension BETA / Inclusion of
    PI and LysoPL S. Schott-Verdugo, H. Gohlke") and the mark the catalogue
    puts on every one of those entries.
    """
    if not lipids:
        return None
    return (
        f"the bilayer uses {', '.join(sorted(lipids))}, which come from the "
        "packmol-memgen extension `lipid_ext`. Its own frcmod declares itself "
        "BETA ('AMBER Lipid Force Field Extension BETA / Inclusion of PI and "
        "LysoPL') and those parameters are NOT published and were NOT "
        "validated: the bonded terms are taken by analogy from Lipid17 and "
        "GLYCAM 06j, and they are mixed here with Lipid21, which revised head "
        "torsions and chain parameters. Nobody measured whether that "
        "combination reproduces the area per lipid. molechestra uses them because "
        "you asked for them and declares them in the methods section; any "
        "quantitative observable that depends on them (area per lipid, "
        "thickness, order parameters, binding energies) carries that "
        "limitation.")


def available_charges(binary: str = BIN, *, with_extension: bool = False):
    """Runs the binary and returns the lipids this installation offers.

    With `with_extension=True` it also returns which of them come from the
    BETA extension `lipid_ext` (F397)."""
    import subprocess
    if shutil.which(binary) is None:
        raise PreflightError(
            f"[membrane] '{binary}' is not in the PATH. It comes with "
            "AmberTools: activate the conda environment of molechestra "
            "(`conda activate molechestra`) or run `molechestra doctor`.")
    try:
        # F397: --available_lipids HIDES the experimental entries
        # (main.py:375), and the PI/PIP/PIP2 of lipid_ext are among them
        r = subprocess.run([binary, "--available_lipids_all"],
                           capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as e:
        raise PreflightError(
            f"[membrane] the lipids of '{binary}' could not be asked for: "
            f"{e}") from e
    charges, extension = parse_charges(r.stdout, with_extension=True)
    if not charges:
        raise PreflightError(
            f"[membrane] '{binary} --available_lipids' returned no lipid at "
            f"all (rc={r.returncode}). Output:\n"
            f"{(r.stdout or r.stderr)[:800]}")
    return (charges, extension) if with_extension else charges


def validate(comp: Composition, charges: dict[str, int]) -> None:
    """Aborts if some lipid does not exist in THIS AmberTools installation."""
    missing = [lp for lp in comp.lipids if lp not in charges]
    if missing:
        raise PreflightError(
            f"[membrane] this installation of {BIN} does not know "
            f"{'these lipids' if len(missing) > 1 else 'the lipid'}: "
            f"{', '.join(missing)}. The whole list is seen with "
            f"`{BIN} --available_lipids` (and `--available_lipids_all` "
            "includes the experimental ones).")


def fully_anionic(comp: Composition, charges: dict[str, int]) -> bool:
    """True if there is no zwitterionic phospholipid to cushion the anionic
    ones.

    See the header of the module: the criterion comes from what the paper
    measured, not from the mere presence of a lipid with a charge.
    """
    any_anionic = any(charges.get(lp, 0) < 0 for lp in comp.lipids
                      if comp.fraction(lp) > 0)
    if not any_anionic:
        return False
    cushions = any(charges.get(lp, 0) == 0 and lp not in STEROLS
                   for lp in comp.lipids if comp.fraction(lp) > 0)
    return not cushions


def ion_frcmod_of(water: str | None) -> str | None:
    """The monovalent ion frcmod tleap loads with that water (one source of
    truth: s09_tleap.WATER_MODELS), or None if the model is unknown."""
    from .s09_tleap import WATER_MODELS
    model = WATER_MODELS.get((water or VALIDATED_WATER).lower())
    return model["ions"] if model else None


def counterion_warning(comp: Composition,
                            charges: dict[str, int], *,
                            water: str | None = None) -> str | None:
    """Text of the warning if the bilayer is entirely anionic, else None.

    F665 review: the measurement of the paper is with Joung-Cheatham ions,
    which are the ones molechestra loads with TIP3P/SPC/E/TIP4P-Ew; with OPC/OPC3
    the ion set is Li/Merz (s09_tleap.WATER_MODELS) and the text says so."""
    if not fully_anionic(comp, charges):
        return None
    anionic = sorted(lp for lp in set(comp.lipids)
                     if charges.get(lp, 0) < 0)
    cite = CITATIONS["lipid21"]
    ions = ion_frcmod_of(water)
    if ions and not ions.startswith("frcmod.ionsjc"):
        return (
            f"entirely anionic bilayer ({', '.join(anionic)}) with the "
            f"Li/Merz 12-6 ions of {(water or '').upper()} ({ions}). The "
            "Lipid21 paper measured that with Joung-Cheatham parameters (and "
            "with K+, Na+ or Ca2+) these bilayers condense below the "
            "experimental area per lipid, and recommends K+ with Aqvist/ff99 "
            "parameters; how these bilayers behave with Li/Merz ions is not "
            "part of that measurement. molechestra does NOT change the ion model "
            "on its own: if you are going to simulate this bilayer, decide it "
            f"by hand. Source: {cite['texto']} doi:{cite['doi']}")
    return (
        f"entirely anionic bilayer ({', '.join(anionic)}) with the "
        "Joung-Cheatham ions molechestra uses by default. The Lipid21 paper "
        "measured that with JC parameters (and with K+, Na+ or Ca2+) these "
        "bilayers condense below the experimental area per lipid, and "
        "recommends K+ with Aqvist/ff99 parameters for entirely anionic "
        "bilayers. molechestra does NOT change the ion model on its own: if you are "
        "going to simulate this bilayer, decide it by hand. "
        f"Source: {cite['texto']} doi:{cite['doi']}")


# --------------------------------------------------------------------------- #
# the call to the binary                                                       #
# --------------------------------------------------------------------------- #
def command(comp: Composition, *, pdb: Path, output_pdb: Path,
            preoriented: bool = False,
            nter: str | None = None,
            cation: str = "Na+", anion: str = "Cl-",
            nonstandard_charge: int | None = None,
            dist: float | None = None,
            dist_wat: float | None = None,
            nloop: int | None = None,
            lip_offset: float | None = None,
            pbc: bool = False,
            cpus: int | None = None,
            water: str = VALIDATED_WATER,
            dims=None,
            binary: str = BIN) -> list[str]:
    """Command line of packmol-memgen to pack the bilayer.

    It is not asked for `--parametrize`: the topology is built by `tleap` with
    the parameters of the ligand and of the cofactor, which this binary does
    not know.

    `cpus` is left at None on purpose and molechestra does not expose it in the CLI.
    With `--cpus 4`, the orientation with pymemembed of AmberTools 26
    (packmol-memgen 2026.3.25) died with `BrokenProcessPool` on 1AFO, and with
    `--cpus 1` the same run orients and packs fine (seen once, on 2026-11-20,
    on the GPU station). The default of the binary is already 1.

    `salida` (output PDB), `preorientada` (pre-oriented structure) and
    `carga_no_estandar` (formal charge of the non-standard residues) keep
    their names because the `tleap` stage passes them by keyword.
    """
    lip, amounts = comp.as_flags()
    cmd = [binary,
           "--pdb", str(pdb),
           "--lipids", lip,
           # F394: --ratio (proportion) or --lipnum (exact numbers per leaflet)
           comp.amount_flag(), amounts,
           "--output", str(output_pdb),
           "--fflip", LIPID_FF,
           # F665: the model tleap will load (see MEMGEN_FFWAT)
           "--ffwat", _memgen_water(water),
           # stage 2 (`protonate`) already ran pdb2pqr at the requested pH: if
           # this binary protonated again it would overwrite the states molechestra
           # chose
           "--notprotonate",
           # MEMEMBED cleans the PDB by default and would take with it the
           # docked ligand, the cofactor and the ions of the site
           "--keepligs",
           "--overwrite",
           # the log goes to a file: the progress bar makes a mess of it
           "--noprogress"]

    if preoriented:
        # e.g. a structure downloaded from OPM/PPM, which already comes in the
        # frame of the membrane: orienting it again with MEMEMBED would move it
        cmd.append("--preoriented")
    elif nter:
        # F730: which side of the bilayer the N-terminus goes to. It is the
        # binary's own flag (AmberTools 26 main.py, embedopt: "'in' or 'out'.
        # By default proteins are oriented with the n_ter oriented 'in' (or
        # 'down')"), one value per --pdb, and it is what reaches the
        # orienting program: `pymemembed_align(..., n_ter=...)`, the default
        # in AmberTools 26, or the C++ MEMEMBED (`-n`) with
        # --classic_memembed. With --preoriented nothing orients and it would
        # mean
        # nothing, so it is not passed there.
        cmd += ["--n_ter", nter]

    # F569: packmol-memgen is asked only to NEUTRALISE. With --salt --saltcon C
    # it counts the counterions INSIDE C (cation = C*V, anion = C*V - |Q|, over
    # the volume of the water layers; main.py of AmberTools 26), while the
    # water route adds N = round(salt_mM * waters / 55500) pairs ON TOP of the
    # counterions. The pairs are placed by the `tleap` stage
    # (s09_tleap.membrane_salt), with the same rule and seed as in water.
    # Without --salt the binary still neutralises, with --salt_c/--salt_a
    # (its default cation is K+; molechestra's is the one of --salt-cation).
    cmd += ["--salt_c", cation, "--salt_a", anion]

    if nonstandard_charge:
        # the binary estimates the charge of the PDB from standard residues:
        # the ligand and the cofactor of molechestra are not standard, so their
        # formal charge has to be declared to it or the neutralisation comes
        # out wrong
        cmd += ["--charge_pdb_delta", str(int(nonstandard_charge))]

    if dist is not None:
        cmd += ["--dist", _num(dist)]
    if dist_wat is not None:
        cmd += ["--dist_wat", _num(dist_wat)]
    if lip_offset:
        # F510: it DILUTES. packmol-memgen (AmberTools 26 main.py) counts the
        # lipids on X_len*Y_len without lip_offset and only widens the region
        # they are placed in; the water stays in the un-enlarged box. Measured
        # on the GPU station: the same 255 lipids and ~11 000 waters with 1.2-1.8.
        cmd += ["--lip_offset", _num(lip_offset)]
    if nloop:
        # F234/F512/F522: packmol-memgen writes `nloop 20` per molecule and
        # `nloop_all 100` (5x) unless told otherwise; the 5x is kept.
        cmd += ["--nloop", str(int(nloop)),
                "--nloop_all", str(int(nloop) * 5)]
    if pbc:
        # F523: PACKMOL imposes the tolerance across the periodic boundary.
        # packmol-memgen then writes a `pbc` line and drops every `inside box`
        # (verified with --notrun, AmberTools 26), so `packmol_box` reads it.
        cmd.append("--pbc")
    if dims:
        # F667: fixed box (packmol-memgen --dims X Y Z). The lipids are
        # counted on X*Y and the z size is Z instead of the protein height +
        # 2 * --dist_wat (main.py of AmberTools 26); --dist/--dist_wat no
        # longer size the box, which is why check_options refuses them.
        cmd += ["--dims", *(_num(v) for v in dims)]
    if cpus:
        cmd += ["--cpus", str(int(cpus))]
    return cmd


def _memgen_water(water: str | None) -> str:
    w = (water or VALIDATED_WATER).lower()
    if w not in MEMGEN_FFWAT:
        raise PreflightError(
            f"[membrane] --water {w}: packmol-memgen of AmberTools 26 does "
            f"not know it (its --ffwat accepts {', '.join(MEMGEN_FFWAT)}).")
    return w


#: F668: exit code of coreutils `timeout` when the limit was reached.
TIMEOUT_RC = 124


def timed(cmd_text: str, hours: float | None) -> str:
    """The shell line that runs packmol-memgen, under `timeout` if
    --membrane-time-limit was given (F668). It is not a packmol-memgen
    option: the limit is put by the shell, and when it is reached the script
    says so before failing with rc 124 (`timeout` of coreutils)."""
    if not hours:
        return cmd_text
    secs = int(round(float(hours) * 3600))
    return (f"rc=0; timeout {secs}s {cmd_text} || rc=$?\n"
            f"if [ \"$rc\" -eq {TIMEOUT_RC} ]; then\n"
            f"  echo \"ERROR: {BIN} did not finish within "
            f"--membrane-time-limit {_num(hours)} h ({secs} s) and was "
            "stopped. Nothing it wrote is used. Raise the limit, or make the "
            "system smaller (--membrane-dims, --membrane-dist).\" >&2\n"
            "fi\n"
            "exit \"$rc\"")


def unvalidated_water_text(water: str) -> str | None:
    """F665: the warning for a membrane whose water is not TIP3P, or None."""
    w = (water or VALIDATED_WATER).lower()
    if w == VALIDATED_WATER:
        return None
    cite = CITATIONS["lipid21"]
    return (f"UNVALIDATED COMBINATION: Lipid21 with {w.upper()} water "
            f"({UNVALIDATED_WATER_FLAG}). The published validation of "
            f"Lipid21 (area per lipid, thickness and NMR order parameters of "
            f"20 bilayers) was done with {VALIDATED_WATER.upper()} only; "
            f"{w.upper()} is not part of it, so the area per lipid of this "
            "bilayer has to be checked against experiment before trusting "
            f"it. Source: {cite['texto']} doi:{cite['doi']}")


def solute_extent(pdb: Path, lipid_resnames=None):
    """`(d_xy, d_xy, dz)` in A for the solute (everything that is neither
    lipid nor solvent/ions) of the packed PDB, or None if there is none.

    F667 review: in x and y it is NOT the axis-aligned extent but 2 x the
    largest xy distance of a solute atom from the centre of its xy bounding
    box, an upper bound of the extent along ANY xy direction, so it does not
    depend on how the protein happens to be rotated about z (which is free in
    a bilayer). packmol-memgen sizes its own box the same way
    (`max_side_len = 2*max_rad + 2*distance`, main.py of AmberTools 26)."""
    import math
    if lipid_resnames is None:
        lipid_resnames = lipid_residues()
    solvent = {x.upper() for x in SOLVENT}
    pts = [(x, y, z) for rn, _, _, _, _, z, x, y in _residues_xyz(pdb)
           if rn not in lipid_resnames and rn not in solvent]
    if not pts:
        return None
    xs, ys, zs = zip(*pts)
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    d_xy = 2 * max(math.hypot(x - cx, y - cy) for x, y, _ in pts)
    return (d_xy, d_xy, max(zs) - min(zs))


def check_fixed_box(pdb: Path, box, cut: float, *, dims,
                    lipid_resnames=None) -> tuple | None:
    """F667: with --membrane-dims the box is the user's and not "solute + a
    distance", so nothing guarantees that the solute does not see its own
    periodic image. The packing contact check does not see it either (the
    whole solute is ONE molecule for `worst_contact`). Condition of the
    minimum-image convention: on every axis, box - solute extent >= the
    non-bonded cutoff `cut` of the MD (s11_mdinputs.MEMBRANE_CUT), so every
    image of a solute atom is farther than the cutoff from every atom of the
    original solute. It holds for the STARTING structure, with the xy extent
    taken rotation-invariant (`solute_extent`); the semi-isotropic barostat
    can still shrink xy during the MD, which this does not foresee. Aborts
    otherwise; returns the gaps."""
    span = solute_extent(pdb, lipid_resnames)
    if span is None or not box:
        return None
    gaps = tuple(float(b) - float(s) for b, s in zip(box, span))
    bad = [ax for ax, g in zip("xyz", gaps) if g < cut]
    if bad:
        raise PreflightError(
            f"[membrane] --membrane-dims {' '.join(_num(v) for v in dims)}: "
            f"the box ({' x '.join(_num(round(b, 1)) for b in box)} A) leaves "
            f"less than the {_num(cut)} A cutoff between the solute "
            f"(extent {' x '.join(_num(round(v, 1)) for v in span)} A, xy "
            "taken for any rotation about z) and its periodic image along "
            f"{', '.join(bad)}: the solute would interact with itself. Use "
            "larger --membrane-dims, or drop them and let packmol-memgen "
            "size the box from --membrane-dist.")
    return gaps


#: resnames packmol-memgen uses for the solvent and the counterions it adds
#: itself (the salt pairs are added by the `tleap` stage, F569).
#: They serve to tell the solute from what the binary packed. F364: it is the
#: whole `BULK_SOLVENT`, because the salt is the one of --salt-cation/
#: --salt-anion (`--salt_c`/`--salt_a`): with Li+ or Br- the ions were lumped
#: into the solute and an ion packed INSIDE the protein was not a clash.
SOLVENT = BULK_SOLVENT

#: Residues of the force field, just as they come out of `lipid21.lib` of
#: AmberTools 26. CAREFUL: Lipid21 is MODULAR and the packed PDB does NOT carry
#: the name of the lipid that was asked for. A POPC is written as THREE
#: residues: the head `PC` plus the tails `PA` (palmitoyl) and `OL` (oleoyl)
#: -verified by counting on a real bilayer: 238 PC + 238 PA + 238 OL for 238
#: POPC-. That is why looking for "POPC" in the output PDB finds nothing.
LIPID21_RESIDUES = frozenset({
    "AR", "CHL", "DHA", "LAL", "MY", "OL", "PA", "PC", "PE",
    "PGR", "PGS", "PS", "SA", "SPM", "ST"})


def lipid_residues(lib: Path | None = None) -> frozenset[str]:
    """Lipid residues of THIS installation, read from `lipid21.lib`.

    If the .lib is not found it falls back to `LIPID21_RESIDUES`, which is the
    same set verified against AmberTools 26.
    """
    if lib is None:
        prefix = os.environ.get("AMBERHOME") or os.environ.get("CONDA_PREFIX")
        if prefix:
            lib = Path(prefix) / "dat" / "leap" / "lib" / "lipid21.lib"
    if lib and Path(lib).is_file():
        text = Path(lib).read_text(encoding="utf-8", errors="replace")
        found = set(re.findall(r"^!entry\.([A-Za-z0-9]+)\.unit\.atoms table",
                               text, re.MULTILINE))
        if found:
            return frozenset(found)
    return LIPID21_RESIDUES


def lipid_codes_in_prmtop(prmtop: Path) -> dict[str, int]:
    """How many residues of each Lipid21 code a topology carries."""
    from . import prmtop as prmtop_io
    lipids = lipid_residues()
    found: dict[str, int] = {}
    for lab in prmtop_io.residue_labels(prmtop):
        name = lab.strip().upper()
        if name in lipids:
            found[name] = found.get(name, 0) + 1
    return found


def is_bilayer(found: dict[str, int]) -> bool:
    """The rule of `continue` (F482), shared by the plateau check (F605):
    Lipid21 is MODULAR, a phospholipid is a head PLUS its tails (a POPC is
    PC + PA + OL), so a bilayer carries two or more Lipid21 codes. One single
    code is not a bilayer: PC is also phosphocholine, SPM spermine, DHA a
    dehydroalanine."""
    return len(found) >= 2


def _residues(pdb: Path):
    """Iterates `(resname, chain, resseq, atom_name, element, z)` of a PDB."""
    with open(pdb, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            # fixed PDB columns (0-indexed): atom name 12:16,
            # resName 17:21 (AmberTools uses 4 characters), chainID 21,
            # resSeq+iCode 22:27, z 46:54, element 76:78
            try:
                z = float(line[46:54])
            except ValueError:
                continue
            yield (line[17:21].strip().upper(), line[21], line[22:27],
                   line[12:16].strip().upper(), line[76:78].strip().upper(),
                   z)


def _residues_xyz(pdb: Path):
    """As `_residues`, plus x and y at the end (F667)."""
    with open(pdb, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            try:
                x, y, z = (float(line[30:38]), float(line[38:46]),
                           float(line[46:54]))
            except ValueError:
                continue
            yield (line[17:21].strip().upper(), line[21], line[22:27],
                   line[12:16].strip().upper(), line[76:78].strip().upper(),
                   z, x, y)


def count_residues(pdb: Path, codes) -> int:
    """How many distinct residues of `codes` there are (by
    resname+chain+number)."""
    target = {c.upper() for c in codes}
    return len({(rn, ch, rs) for rn, ch, rs, _, _, _ in _residues(pdb)
                if rn in target})


#: Minimum separation (A) between the two bands of phosphorus to accept that
#: there are TWO monolayers. It is not a made-up number: the thinnest bilayer
#: of the 20 the Lipid21 paper validates (its Table 3) is DLPG, with a
#: head-to-head thickness D_HH of 29.33 A; the thinnest PC one is DLPC with
#: 31.42 A. 15 A is half of the thinnest: any real bilayer clears it
#: comfortably and a single monolayer -whose phosphorus atoms fall in a single
#: band of a few A- does not come anywhere near.
MIN_LEAFLET_SEPARATION = 15.0


def count_leaflets(pdb: Path, lipid_resnames=None) -> tuple[int, int, float]:
    """`(phosphorus above, phosphorus below, separation in A)` of the
    monolayers.

    Every phospholipid has exactly one P in its head. In a bilayer those P fall
    into TWO bands separated by the head-to-head thickness; in a single
    monolayer, into one. The cut is made at the largest gap of the sorted z
    values and not at the mean: splitting at the mean ALWAYS leaves half and
    half, even with a single band, which is exactly the case to be detected.
    """
    if lipid_resnames is None:
        lipid_resnames = lipid_residues()
    zs = sorted(z for rn, _, _, name, elem, z in _residues(pdb)
                if rn in lipid_resnames and (elem == "P" or name in ("P", "P31")))
    if len(zs) < 2:
        return (len(zs), 0, 0.0)

    gaps = [(zs[i + 1] - zs[i], i) for i in range(len(zs) - 1)]
    sep, cut = max(gaps)
    below = cut + 1
    return (len(zs) - below, below, sep)


class BilayerQC(NamedTuple):
    """What `check_bilayer` measured on the packed PDB.

    `modular` are Lipid21's MODULAR residues (a POPC is PC + PA + OL): they are
    NOT the number of lipids and must not be summed as such (F392). `above` and
    `below` are the head phosphorus atoms of each leaflet and `separation`
    their distance in A: with the cell of the prmtop they are what an area per
    lipid is computed from. 0/0/0.0 means they could not be counted (a
    composition with no phosphorus in the head, such as pure cholesterol).
    """
    modular: dict[str, int]
    above: int
    below: int
    separation: float


def check_bilayer(pdb: Path, comp: Composition) -> BilayerQC:
    """Checks that what was packed really is a bilayer.

    That packmol returns few or no lipids is not unusual when the box ends up
    too small for it, and a PDB like that still looks valid: without this check
    the system would carry on to `tleap` and a water box with the name of a
    membrane would come out.

    Returns a `BilayerQC`: `.modular` is `{lipid21_residue: how many}` and
    CAREFUL, those are the MODULAR residues (a POPC is PC + PA + OL), so they
    must not be summed as if they were lipids (F392); `.above`, `.below` and
    `.separation` are the phospholipids per leaflet and their separation, which
    is what an area-per-lipid comparison needs and used to be logged and
    thrown away.
    """
    if not pdb.is_file() or pdb.stat().st_size == 0:
        raise PreflightError(
            f"[membrane] {BIN} did not leave the packed PDB in {pdb}.")

    lipid_resnames = lipid_residues()
    count = {rn: 0 for rn in sorted(lipid_resnames)}
    seen = {(rn, ch, rs) for rn, ch, rs, _, _, _ in _residues(pdb)
            if rn in lipid_resnames}
    for rn, _, _ in seen:
        count[rn] += 1
    count = {rn: n for rn, n in count.items() if n}

    if not count:
        raise PreflightError(
            f"[membrane] the packed PDB ({pdb.name}) does not have A SINGLE "
            "lipid residue. It usually happens when the box ends up too small "
            "for the requested composition: check the packmol log and try a "
            "larger --membrane-dist.\n"
            "  (Remember that Lipid21 is modular: a POPC is written as "
            "PC + PA + OL, not as 'POPC'.)")

    above, below, sep = count_leaflets(pdb, lipid_resnames)
    total_p = above + below
    if total_p == 0:
        # pure cholesterol or another composition with no phosphorus in the
        # head: monolayers cannot be counted this way, and no other criterion
        # is made up
        LOG.warning("membrane: the composition has no phosphorus in the head; "
                    "it could not be checked that there are two monolayers.")
        return BilayerQC(count, 0, 0, 0.0)

    if sep < MIN_LEAFLET_SEPARATION:
        raise PreflightError(
            f"[membrane] the {total_p} lipid phosphorus atoms fall into A "
            f"SINGLE band (the largest gap between them is {sep:.1f} A, and "
            f"{MIN_LEAFLET_SEPARATION:.0f} A are needed): what was packed "
            "is not a bilayer. Check the packmol log.")

    smaller, larger = min(above, below), max(above, below)
    if smaller < 0.5 * larger:
        # F394: in an ASYMMETRIC bilayer the difference can be by design (each
        # leaflet has its own lipids, and cholesterol carries no phosphorus),
        # so it is not grounds to abort; it is said out loud and checked that
        # neither leaflet came out empty.
        if comp.asymmetric:
            if smaller == 0:
                raise PreflightError(
                    f"[membrane] one of the leaflets came out WITHOUT a single "
                    f"lipid phosphorus ({above} on one side and {below} on the "
                    f"other). Even in an asymmetric bilayer that is bad "
                    "packing: check the packmol log.")
            LOG.warning("membrane: asymmetric bilayer: %d + %d phospholipids "
                        "(%.1f A apart). The difference is not checked against "
                        "the requested composition: compare it yourself with "
                        "what --membrane/--membrane-count asked for.",
                        above, below, sep)
        else:
            raise PreflightError(
                f"[membrane] the two monolayers came out very uneven "
                f"({above} phosphorus atoms on one side and {below} on the "
                f"other, separated by {sep:.1f} A). That is not a balanced "
                "bilayer: check the packing before spending GPU time.")
    LOG.info("membrane: bilayer with %d + %d phospholipids, monolayers %.1f A "
             "apart.", above, below, sep)
    return BilayerQC(count, above, below, round(sep, 2))


#: F524: largest mismatch between the areas of the two leaflets that is still
#: tolerable. Park, Beaven, Klauda & Im, J. Chem. Theory Comput. 2015, 11,
#: 3466-3477 (doi 10.1021/acs.jctc.5b00232): "we infer that the area per lipid
#: mismatch up to 5% would be tolerable in various membrane simulations of
#: reasonable all-atom system sizes (40-160 lipids per leaflet)". Their
#: mismatch is the reduction of the lower leaflet against the upper one, so it
#: is measured here against the LARGER of the two areas. Reported, never used
#: to abort.
TOLERABLE_AREA_MISMATCH = 0.05

ASYMMETRY_SOURCES = (
    "Doktorova & Weinstein, Biophys. J. 2018 (doi 10.1016/j.bpj.2018.09.008): "
    "matching the average areas of the leaflets \"do[es] not ensure zero "
    "leaflet tension\"; Park et al., J. Chem. Theory Comput. 2015 "
    "(doi 10.1021/acs.jctc.5b00232): an area-per-lipid mismatch \"up to 5% "
    "would be tolerable\"")


def memgen_parm_file() -> Path | None:
    """The memgen.parm of the installed packmol-memgen (its APL table)."""
    main = _memgen_main_file()
    if main is None:
        return None
    parm = Path(main).parent / "data" / "memgen.parm"
    return parm if parm.is_file() else None


def tabulated_apl(parm: Path) -> dict[str, float]:
    """`{lipid: APL_FF}` (A^2) of a memgen.parm: the 4th column, the one
    packmol-memgen uses by default to count lipids (`self._apl = "APL_FF"`
    unless --apl_exp; main.py of AmberTools 26). Its header warns: "This values
    are not necessarily accurate ... They are used just to have an initial
    guess". Entries without a number ('XX') are left out."""
    out: dict[str, float] = {}
    for line in Path(parm).read_text(encoding="utf-8",
                                     errors="replace").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split()
        if len(f) < 4:
            continue
        try:
            out[f[0].upper()] = float(f[3])
        except ValueError:
            continue
    return out


def _leaflet_molecules(pdb: Path, lipid_resnames=None):
    """`(upper, lower, midplane)`: lipid MOLECULES per leaflet.

    A molecule is one phospholipid (one P in its head, the same criterion as
    `count_leaflets`) or one sterol residue (cholesterol has no P, so counting
    phosphorus alone would leave it out). The leaflets are split at the
    largest gap between the P of the heads; a sterol goes to the side of the
    mean z of its atoms. None if there are not two bands of P.
    """
    if lipid_resnames is None:
        lipid_resnames = lipid_residues()
    rows = list(_residues(pdb))
    zs = sorted(z for rn, _, _, name, elem, z in rows
                if rn in lipid_resnames
                and (elem == "P" or name in ("P", "P31")))
    if len(zs) < 2:
        return None
    sep, cut = max((zs[i + 1] - zs[i], i) for i in range(len(zs) - 1))
    if sep < MIN_LEAFLET_SEPARATION:
        return None
    mid = (zs[cut] + zs[cut + 1]) / 2.0
    upper = sum(1 for z in zs if z > mid)
    lower = len(zs) - upper
    sterols: dict[tuple, list[float]] = {}
    for rn, ch, rs, _, _, z in rows:
        if rn in STEROLS and rn in lipid_resnames | STEROLS:
            sterols.setdefault((rn, ch, rs), []).append(z)
    for zz in sterols.values():
        if sum(zz) / len(zz) > mid:
            upper += 1
        else:
            lower += 1
    return upper, lower, mid


def leaflet_areas(pdb: Path, box_xy, *, comp: Composition | None = None,
                  parm: Path | None = None) -> dict | None:
    """Area per molecule of each leaflet and the tabulated mismatch (F524).

    `area_per_molecule` = box x*y / molecules of the leaflet (it includes the
    cross-section of the protein, so it is an upper bound of the area per
    lipid). With `comp` and a memgen.parm, `tabulated_area` = molecules x the
    APL_FF of the composition of that leaflet weighted by its proportion (what
    packmol-memgen counts the lipids with), and `tabulated_mismatch` =
    |A_up - A_low| / max. packmol-memgen packs the FIRST leaflet of '//' in the
    LOWER half (its --lipids help: "CHL1:DOPC//DOPE for a lower leaflet with
    CHL1+DOPC and an upper leaflet with DOPE"). None if there are no two
    leaflets to count.
    """
    found = _leaflet_molecules(Path(pdb))
    if found is None:
        return None
    up, low, mid = found
    area = float(box_xy[0]) * float(box_xy[1])
    rep = {"box_xy_area": round(area, 1), "midplane_z": round(mid, 2),
           "upper": {"molecules": up,
                     "area_per_molecule": round(area / up, 2) if up else None,
                     "tabulated_area": None},
           "lower": {"molecules": low,
                     "area_per_molecule": round(area / low, 2) if low
                     else None,
                     "tabulated_area": None},
           "tabulated_mismatch": None, "apl_source": None}
    if comp is None:
        return rep
    parm = parm if parm is not None else memgen_parm_file()
    if parm is None or not Path(parm).is_file():
        return rep
    apl = tabulated_apl(Path(parm))
    leaves = comp.leaflets if comp.asymmetric else comp.leaflets * 2
    weighted = []
    for leaf in leaves[:2]:
        if any(lp not in apl for lp in leaf.lipids) or not leaf.total():
            return rep          # a lipid without APL_FF: nothing is made up
        weighted.append(sum(n * apl[lp] for lp, n in
                            zip(leaf.lipids, leaf.amounts)) / leaf.total())
    a_low, a_up = low * weighted[0], up * weighted[1]
    rep["lower"]["tabulated_area"] = round(a_low, 1)
    rep["upper"]["tabulated_area"] = round(a_up, 1)
    big = max(a_low, a_up)
    rep["tabulated_mismatch"] = (round(abs(a_up - a_low) / big, 4)
                                 if big else None)
    rep["apl_source"] = f"APL_FF of {Path(parm)}"
    return rep


def log_leaflet_areas(rep: dict | None, comp: Composition | None, *,
                      where: str) -> None:
    """Logs the F524 report; warns with the sources if the bilayer is
    asymmetric or the tabulated mismatch is above 5 %. Never aborts."""
    if not rep:
        LOG.info("%s: the area per molecule of each leaflet could not be "
                 "measured (no two bands of head phosphorus).", where)
        return
    LOG.info("%s: leaflets (by z, midplane at %.1f A): upper %d molecules, "
             "%s A^2/molecule; lower %d molecules, %s A^2/molecule (box xy "
             "area %.0f A^2 / molecules, protein cross-section included).",
             where, rep["midplane_z"], rep["upper"]["molecules"],
             rep["upper"]["area_per_molecule"], rep["lower"]["molecules"],
             rep["lower"]["area_per_molecule"], rep["box_xy_area"])
    mm = rep.get("tabulated_mismatch")
    if mm is not None:
        LOG.info("%s: area each leaflet would need with packmol-memgen's "
                 "tabulated APL (%s): upper %.0f A^2, lower %.0f A^2 -> "
                 "mismatch %.1f %% (not counting the cross-section of the "
                 "protein in each leaflet, which packmol-memgen does "
                 "subtract).", where,
                 rep["apl_source"], rep["upper"]["tabulated_area"],
                 rep["lower"]["tabulated_area"], 100 * mm)
    asym = bool(comp and comp.asymmetric)
    if asym or (mm is not None and mm > TOLERABLE_AREA_MISMATCH):
        LOG.warning(
            "%s: %s bilayer (upper leaflet %s A^2/molecule, lower %s)%s. "
            "Equal areas per leaflet do NOT guarantee zero "
            "tension in each leaflet, and the tabulated APL are only an "
            "initial guess (memgen.parm header); if a result depends on the "
            "asymmetry, measure the leaflets after the equilibration. "
            "Sources: %s.", where,
            "asymmetric" if asym else "this",
            rep["upper"]["area_per_molecule"],
            rep["lower"]["area_per_molecule"],
            (f" with a tabulated area mismatch of {100 * mm:.1f} % (above "
             f"the {100 * TOLERABLE_AREA_MISMATCH:.0f} % found tolerable for "
             "40-160 lipids per leaflet)"
             if mm is not None and mm > TOLERABLE_AREA_MISMATCH else ""),
            ASYMMETRY_SOURCES)


def residue_sequence(pdb: Path) -> list[str]:
    """Residue names in order of appearance (one per residue).

    It had a `limit` that read only the first N residues, and
    `check_solute_order` used it to compare just the PREFIX of the packed PDB:
    that is how F907 got through, because the first of two copies of the solute
    IS that prefix. The parameter is gone so that the shortcut is not available
    to the next caller.
    """
    out: list[str] = []
    previous = None
    for rn, ch, rs, _, _, _ in _residues(pdb):
        key = (ch, rs)
        if key != previous:
            out.append(rn)
            previous = key
    return out


def _copy_offsets(expected: list[str], found: list[str]) -> list[int]:
    """0-based positions at which `expected` appears verbatim and without
    overlapping inside `found`.

    The scan is linear in practice: a position is only compared in full when
    its first residue name matches, and no lipid or water is called like the
    first residue of a solute.
    """
    n = len(expected)
    if not n or n > len(found):
        return []
    first, out, i = expected[0], [], 0
    while i + n <= len(found):
        if found[i] == first and found[i:i + n] == expected:
            out.append(i)
            i += n
        else:
            i += 1
    return out


def solute_copies(complex_pdb: Path, packed_pdb: Path) -> list[int]:
    """How many copies of the solute the packed PDB carries and where each one
    starts (0-based residue index).

    F907: packmol-memgen duplicates the solute when it is asked for a double
    bilayer with a single `--pdb`. Two ways in `main.py` of AmberTools 26
    (packmol_memgen 2026.3.25): `--double` does `self.pdb = self.pdb*2`
    (line 953) and `--double_span` does `self.pdb.append("None")` (line 514)
    and then writes the second `PROT<n>.pdb` from the same structure,
    translated (lines 1159-1163). Either way the input ends up with one
    `structure PROT<n>.pdb` block per bilayer, each with `number 1` and its own
    `fixed 0. 0. <z_offset> 0. 0. 0.` (lines 1521-1529). Both blocks are in the
    same `content_prot` and that string goes into the file before the lipids
    (`self.contents = content_header+content_prot+content_lipid+...`, line
    2074), so today the copies come out contiguous; the count does not rely on
    that and scans the whole file.
    """
    return _copy_offsets(residue_sequence(complex_pdb),
                         residue_sequence(packed_pdb))


def check_solute_order(complex_pdb: Path, packed_pdb: Path) -> int:
    """The solute has to stay FIRST, in the same order and only ONCE.

    `bonds.py` emits the disulfide bridges and the bonds of the cofactor as
    `bond mol.N.ATOM`, where N is the residue index counted STRAIGHT THROUGH
    from 1 in complex.pdb. If packmol-memgen reordered the solute -or put
    something in front of it- those indices would point at another residue and
    tleap would build the wrong bonds without saying anything. It was verified
    on a real bilayer that the protein stays first and renumbered from 1; this
    function is here so that the day that stops being so it stops here and not
    in a three-day MD.

    F907: and only ONCE. The indices count one copy, so a second copy of the
    solute would be built WITHOUT its disulfide bridges, without the covalent
    bond of the cofactor and without its metal sites, in silence. Until
    2026-12-23 this function compared only the PREFIX of the packed PDB, and
    the first of two copies is exactly that prefix: the guard that exists for
    this went straight past it.
    """
    expected = residue_sequence(complex_pdb)
    found = residue_sequence(packed_pdb)
    n = len(expected)
    prefix = found[:n]
    if prefix != expected:
        # the first residue where they differ, so the message is of some use
        pos = next((i for i, (a_, b_) in enumerate(zip(expected, prefix))
                    if a_ != b_), min(n, len(prefix)))
        want = expected[pos] if pos < n else "(ran out)"
        got = prefix[pos] if pos < len(prefix) else "(ran out)"
        raise PreflightError(
            f"[membrane] {BIN} reordered the solute: residue {pos + 1} of the "
            f"packed PDB is '{got}' and in the complex it is '{want}' "
            f"({n} solute residues expected). The explicit bonds "
            "(disulfide bridges, covalent cofactor, metal sites) are emitted "
            "as 'bond mol.N' with N counted from 1 over the complex: with "
            "another order they would point at the wrong residues. It stops "
            "before building the topology.")

    # `solute_copies` on the lists already read: the packed PDB of a bilayer
    # has hundreds of thousands of atoms and is not read twice
    copies = _copy_offsets(expected, found)
    if len(copies) > 1:
        where = ", ".join(str(c + 1) for c in copies)
        raise PreflightError(
            f"[membrane] the packed PDB carries {len(copies)} copies of the "
            f"solute ({n} residues each, starting at residues {where} of "
            f"{Path(packed_pdb).name}), and molechestra can only parameterise one. "
            "The explicit bonds (disulfide bridges, covalent cofactor, metal "
            "sites) are emitted as 'bond mol.N' with N counted from 1 over "
            f"{Path(complex_pdb).name}, which holds a single copy: every copy "
            "but the first would reach the MD without a single one of them, "
            "with no error. The background salt (F569) assumes one solute "
            "too: it protects the first `_count_waters(complex.pdb)` waters "
            "of the packed file, so the waters of the second copy would be "
            "in the pool the ions replace.\n"
            f"  {BIN} duplicates the solute when it is asked for a double "
            "bilayer with one --pdb: --double ('self.pdb = self.pdb*2') and "
            "--double_span ('self.pdb.append(\"None\")' and the second PROT "
            "written from the same structure, translated), both in main.py of "
            "AmberTools 26. The first is the computational-electrophysiology "
            "setup, and molechestra exposes neither: besides the bonds it needs "
            "four-leaflet QC, the background salt per compartment and the "
            "charge imbalance checked per compartment (F669), none of which "
            "is implemented.\n"
            "  Pack a single bilayer (F907).")
    return n


#: `inside box xmin ymin zmin xmax ymax zmax` of a PACKMOL input.
_RE_BOX = re.compile(
    r"^\s*inside\s+box\s+" + r"\s+".join([r"(-?\d+(?:\.\d*)?)"] * 6),
    re.IGNORECASE | re.MULTILINE)


#: `pbc xmin ymin zmin xmax ymax zmax` (PACKMOL >= 20.15; packmol-memgen
#: --pbc writes it in the header).
_RE_PBC = re.compile(
    r"^\s*pbc\s+" + r"\s+".join([r"(-?\d+(?:\.\d*)?)"] * 6),
    re.IGNORECASE | re.MULTILINE)


def packmol_box(inp: Path) -> tuple[float, float, float]:
    """Dimensions of the periodic box, read from the PACKMOL input.

    packmol-memgen does not write CRYST1 in the packed PDB (verified), so the
    box has to be taken from somewhere else. The right source is `packmol.inp`
    itself: the union of all its `inside box` regions is exactly the volume the
    packing was done in, and therefore the periodic cell. Working it out from
    the minima and maxima of the coordinates would give a smaller box (the
    atoms do not touch the edge) and the system would compress when the MD
    starts.
    """
    if not Path(inp).is_file():
        raise PreflightError(
            f"[membrane] {inp} is not there, and it is where the size of the "
            f"periodic box comes from (the packed PDB of {BIN} carries no "
            f"CRYST1).")
    text = Path(inp).read_text(encoding="utf-8", errors="replace")
    # F523: with --pbc there is no `inside box` at all: the periodic cell
    # PACKMOL packed in IS the `pbc xmin ymin zmin xmax ymax zmax` line
    pbc = _RE_PBC.search(text)
    if pbc:
        v = [float(x) for x in pbc.groups()]
        dims = tuple(round(v[i + 3] - v[i], 3) for i in (0, 1, 2))
        if any(d <= 0 for d in dims):
            raise PreflightError(
                f"[membrane] the pbc box read from {inp} makes no sense: "
                f"{dims}.")
        return dims  # type: ignore[return-value]
    boxes = _RE_BOX.findall(text)
    if not boxes:
        raise PreflightError(
            f"[membrane] {inp} has no 'inside box' line at all: without that "
            "the size of the periodic box is not known.")
    vals = [[float(x) for x in c] for c in boxes]
    lo = [min(v[i] for v in vals) for i in (0, 1, 2)]
    hi = [max(v[i] for v in vals) for i in (3, 4, 5)]
    dims = tuple(round(h - l, 3) for l, h in zip(lo, hi))
    if any(d <= 0 for d in dims):
        raise PreflightError(
            f"[membrane] the box read from {inp} makes no sense: {dims}.")
    return dims  # type: ignore[return-value]


#: how far the box that `setBox vdw` computes may depart from the region
#: PACKMOL packed in before it is worth warning about (as a fraction).
BOX_TOLERANCE = 0.15


def prmtop_box(prmtop: Path) -> tuple[float, float, float] | None:
    """`(x, y, z)` of BOX_DIMENSIONS, or None if the prmtop has no box."""
    from . import prmtop as prmtop_io
    try:
        vals = [float(v) for v in prmtop_io.field(prmtop, "BOX_DIMENSIONS")]
    except (KeyError, ValueError, OSError):
        return None
    # BOX_DIMENSIONS is (beta, x, y, z)
    return (vals[1], vals[2], vals[3]) if len(vals) >= 4 else None


def compare_box(prmtop: Path, packed_box) -> str | None:
    """A warning if the box of the prmtop departs from where PACKMOL packed.

    `setBox vdw` -what packmol-memgen itself does in its leap.in- computes the
    box from the coordinates plus the van der Waals radii, so it gives
    something similar but not equal to the packing region. If it gives
    something VERY different, what was built is not what was wanted: it is
    worth seeing before the MD.
    """
    box = prmtop_box(prmtop)
    if box is None:
        return ("the prmtop has no BOX_DIMENSIONS: it was left WITHOUT a "
                "periodic box and an MD with PBC is not going to start.")
    worst = []
    for axis, got, want in zip("xyz", box, packed_box):
        if want > 0 and abs(got - want) / want > BOX_TOLERANCE:
            worst.append(f"{axis}: tleap {got:.1f} A against {want:.1f} A "
                         "packed")
    if not worst:
        return None
    return ("the box tleap computed departs from the region PACKMOL packed in "
            f"({'; '.join(worst)}). Check the packing before spending GPU "
            "time.")


#: verdict PACKMOL writes when it did NOT reach its tolerance. It is used only
#: as CONTEXT in the message: as a criterion it is too crude, because it prints
#: it with a perfect packing as well (F234).
_BAD_MARK = "ENDED WITHOUT PERFECT PACKING"


#: Cutoff (A) below which two heavy atoms of different MOLECULES are
#: overlapping. It is the SAME one `validate` uses for heavy atoms: that way
#: the stage stops at packing time for the same thing `validate` would reject
#: afterwards, and there are not two criteria that can disagree.
PACKING_CUTOFF = geometry.OVERLAP_CUTOFF_HEAVY

#: F234: the only --membrane-lip-offset value MEASURED to clear the overlaps
#: in this repo: on 1AFO + POPC, 1.2 took the worst contact between molecules
#: from 0.61 A to 1.997 A and from 26 overlapping pairs to none (ANALISIS
#: F234). F498: on 1AFO in POPC:CHL1//POPC:POPE:POPS it still left 8 pairs
#: below 1.5 A. F510: it DILUTES the system, so it is no longer advertised as
#: the lever (the number is kept because the message quotes it).
MEASURED_LIP_OFFSET = 1.2
_MEASURED_ON = ("on 1AFO + POPC 1.2 took the worst contact from 0.61 A to "
                "1.997 A (26 overlapping pairs to none)")
#: F510: what the offset does, read in packmol-memgen of AmberTools 26
#: (main.py, `_build_packmol_input`) and measured on the GPU station (2026-12-06).
_DILUTES = (
    "--membrane-lip-offset DILUTES the system: packmol-memgen places the "
    "lipids on F times the x/y side of the box it sized, while the water "
    "stays in the un-enlarged square, so the area per lipid starts F^2 times "
    "larger (with --membrane-ratio it counts the lipids on the un-enlarged "
    "area; measured, F510: the same 255 lipids and ~11 000 waters with 1.2, "
    "1.3, 1.5 and 1.8; with 1.8 the equilibration died, F511)")
#: F512: what raising nloop did, with the conditions it was measured in.
_NLOOP_MEASURED = (
    "on 1AFO in POPC:CHL1//POPC:POPE:POPS packed with --membrane-lip-offset "
    "1.5, nloop 200 left no pair below 1.5 A where 20 left one (F512); on "
    "1AFO + POPC with no offset, 200 did not help (F234): it is not a "
    "guarantee")
#: F565: the packing variants measured on the GPU station (2026-12-07, ANALISIS
#: F565 table; n = 1 per variant, packmol-memgen of AmberTools 26).
_F565_MEASURED = (
    "on 1AFO in POPC:CHL1//POPC:POPE:POPS it is the lowest offset measured to "
    "pack clean (0 pairs below 1.5 A, worst contact 1.97 A; 1.5 + nloop 200 "
    "also did, F512), while with the default 1.0 the variants measured "
    "(--membrane-nloop 200, --membrane-pbc, both, and packmol-memgen's "
    "--short_penalty with --pbc or with nloop 200) all left 26-86 pairs "
    "below 1.5 A (F565, n = 1 per variant)")
#: F565/F566/F567: what the diluted start did on that system (ANALISIS
#: "F566, F567: e2e real" and F546; n = 1).
_DILUTED_START = (
    "On that system the box kept shrinking through the restrained NPT, the "
    "bilayer stage and production (x 109 -> 90 A by eq5; xy area 8141 -> "
    "7888 -> 7825 A^2, n = 1) and analyze's plateau check (F567) found no "
    "plateau after 5 + 2 ns (F566): the starting area is not an equilibrium "
    "one, so read that check before using the trajectory")
#: F701: read in packmol-memgen of AmberTools 26 (main.py, `--lipnum` branch
#: of `_build_packmol_input`) and seen in the packed sys_sa_lo12 of F568.
_COMPENSATE = (
    "It cannot be compensated with --membrane-count: with explicit counts "
    "(packmol-memgen --lipnum) the x/y side is sqrt(sum of N x APL of its "
    "memgen.parm), so scaling the counts by F^2 scales the side by F and the "
    "lipids still go on F times that side (F701: with --membrane-count "
    "106:27//59:30:30 and 1.2, side 87.3 A, lipids in +-52.4 A, water in "
    "+-43.6 A); the diluted start has to relax in NPT")


def _first_upper(s: str) -> str:
    """Capitalise only the first letter (str.capitalize lowers '1AFO', 'A')."""
    return s[:1].upper() + s[1:]


def lip_offset_advice(used: float | None, *, nloop: int | None = None,
                      pbc: bool = False) -> str:
    """What to say after an overlapping packing (F234, F498, F510, F512,
    F565).

    F565: below the measured value the advice is to retry with
    --membrane-lip-offset 1.2 and --membrane-nloop 200, the lowest offset
    measured to pack 1AFO in POPC:CHL1//POPC:POPE:POPS clean (none of the
    variants measured with the default 1.0 did). The dilution of F510, how
    to compensate it and what the diluted start did (F566, F567) are still
    said. From 1.2 up, the levers without dilution are the advice. Every
    number quoted is a measurement with the system it was measured on;
    nothing is promised for another composition. Shared by the packing check
    (tleap) and the overlap hint of `validate`.
    """
    used_nloop = (f"this run already used {int(nloop)}" if nloop
                  else "this run used packmol-memgen's 20")
    used_txt = (f" This run used --membrane-lip-offset {float(used):g}."
                if used is not None else "")
    if used is None or float(used) < MEASURED_LIP_OFFSET:
        no_pbc = (" and without --membrane-pbc (it cannot go with the "
                  "offset)" if pbc else "")
        parts = [
            f"Retry with --membrane-lip-offset {MEASURED_LIP_OFFSET:g} "
            f"--membrane-nloop 200{no_pbc}: {_F565_MEASURED}.",
            f"{_DILUTES}. {_COMPENSATE}. {_DILUTED_START}.",
            f"{_first_upper(_MEASURED_ON)} as well (F234).",
            f"Other levers, not enough there: --membrane-nloop "
            f"({used_nloop}): {_NLOOP_MEASURED}."]
        if pbc:
            parts.append("This run already used --membrane-pbc.")
        return " ".join(parts) + used_txt
    parts = [f"raise --membrane-nloop ({used_nloop}): {_NLOOP_MEASURED}."]
    if pbc:
        parts.append("This run already used --membrane-pbc.")
    else:
        parts.append(
            "Or try --membrane-pbc without the offset (packmol-memgen --pbc: "
            "PACKMOL imposes the tolerance across the periodic boundary too; "
            "it did not clear the default offset 1.0 on 1AFO in "
            "POPC:CHL1//POPC:POPE:POPS, F565).")
    parts.append(
        f"{_DILUTES}. {_first_upper(_MEASURED_ON)}, but diluted. "
        f"{_COMPENSATE}.{used_txt}")
    return " ".join(parts)


def _molecule_of_each_atom(pdb: Path):
    """`(xyz, molecule_id)` of the HEAVY atoms of the packed PDB.

    Molecule = what PACKMOL packs as a unit, which is NOT the residue:

      * a Lipid21 lipid is THREE residues (PA, PC, OL) that share chain and
        number. Taking them apart counts their internal ester bonds
        (~1.3-1.4 A) as clashes between molecules;
      * the whole protein is a single unit: its residues are joined by the
        peptide bond (1.33 A), which is not a clash either.
    """
    import numpy as np
    lipid_resnames = lipid_residues()
    solvent = {s.upper() for s in SOLVENT}
    coords, mol = [], []
    with open(pdb, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            name = line[12:16].strip().upper()
            elem = line[76:78].strip().upper()
            if elem == "H" or (not elem and name[:1] == "H"):
                continue
            try:
                xyz = (float(line[30:38]), float(line[38:46]),
                       float(line[46:54]))
            except ValueError:
                continue
            rn, ch, rs = line[17:21].strip().upper(), line[21], line[22:27]
            if rn in lipid_resnames:
                key = ("LIP", ch, rs)
            elif rn in solvent:
                key = ("SOL", rn, ch, rs)
            else:
                key = ("SOLUTE",)
            coords.append(xyz)
            mol.append(key)
    return np.array(coords, dtype=float), mol


def worst_contact(pdb: Path, cutoff: float = PACKING_CUTOFF, *, box=None
                  ) -> tuple[float | None, int, int]:
    """`(worst distance, pairs < cutoff, pairs < 2 A)` between different
    molecules.

    It is the only thing that really says whether the packing is any good. The
    verdict of PACKMOL is not enough: measured on 1AFO + POPC, with
    `--lip_offset 1.2` the worst contact is 1.997 A and there is not a single
    pair below 1.5 A, and even so PACKMOL prints `ENDED WITHOUT PERFECT
    PACKING`.

    `box` = (a, b, c) of the orthorhombic cell the system really has (F528):
    the distances then follow the minimum-image convention, so two molecules
    facing each other across a face of the box count too. Without it only
    the pairs inside the cell are seen (the packed PDB of packmol-memgen has
    no CRYST1; the box comes from the prmtop, `prmtop_box`).
    """
    import numpy as np
    xyz, mol = _molecule_of_each_atom(pdb)
    if len(xyz) < 2:
        return (None, 0, 0)
    worst, n_cut, n_tol = None, 0, 0
    for i, j in geometry.close_pairs(xyz, 2.0, box=box):
        i, j = int(i), int(j)
        if mol[i] == mol[j]:
            continue
        diff = xyz[j] - xyz[i]
        if box is not None:
            diff = geometry.pbc_delta(diff, box)
        d = float(np.linalg.norm(diff))
        n_tol += 1
        if d < cutoff:
            n_cut += 1
        if worst is None or d < worst:
            worst = d
    return (worst, n_cut, n_tol)


def check_packing(pdb: Path, log: Path, *,
                  lip_offset: float | None = None,
                  nloop: int | None = None, pbc: bool = False,
                  box=None, dims=None) -> tuple[float | None, int]:
    """Aborts if the packing left heavy atoms overlapping (F234).

    The criterion is the COORDINATES, not the verdict of PACKMOL: that verdict
    is too crude and flags a perfect packing just the same. `lip_offset` is
    the --membrane-lip-offset the packing was made with: the advice depends
    on it (F498). `box`: the periodic cell the system really has; with it
    the contacts across the faces of the box count too (F528).
    """
    worst, n_cut, n_tol = worst_contact(pdb, box=box)
    where = ("" if box is None else
             " with periodic images in the %.2f x %.2f x %.2f A box"
             % tuple(box))
    if not n_cut:
        LOG.info("membrane: packing OK%s, worst contact between molecules "
                 "%s (%d pair(s) between %.1f and 2.0 A, which the "
                 "minimisation settles).", where,
                 f"{worst:.2f} A" if worst is not None else "> 2 A",
                 n_tol, PACKING_CUTOFF)
        return (worst, n_tol)

    not_converged = (Path(log).is_file()
                     and _BAD_MARK in Path(log).read_text(
                         encoding="utf-8", errors="replace"))
    raise PreflightError(
        f"[membrane] the packing left {n_cut} pair(s) of heavy atoms of "
        f"different molecules closer than {PACKING_CUTOFF:.1f} A (the "
        f"worst, at {worst:.2f} A){where}. A minimisation does not fix "
        "that, so it stops here"
        + (" ('validate' is going to reject it anyway).\n" if box is None else
           ".\n    Pairs that face each other across a face of the periodic "
           "box count: 'validate' does not look at periodic images (F540), "
           "so nothing later would stop them.\n")
        + (f"    PACKMOL also ended with '{_BAD_MARK}'.\n"
           if not_converged else "")
        + (_dims_advice(dims, nloop, pbc=pbc) if dims else
           f"    What to do: {lip_offset_advice(lip_offset, nloop=nloop, pbc=pbc)}\n"
           "    You can also give it more room with --membrane-dist.\n")
        + f"    The PACKMOL log is in {log}.")


#: F673: what the offset-1.2 recipe did on 1AFO + POPC (ANALISIS "Armados
#: reales de F665-F673", the GPU station, 2026-12-10, n = 1 per run): clean in `sys`
#: (worst contact 1.95 A, with --membrane-dims 70 70 95, a combination
#: refused today), 5 pairs below 1.5 A (worst 0.96 A) in `sys_opc` (no
#: dims, code with --membrane-orient). Neither used nloop 200. The runs
#: differ in box and orientation code, so it is NOT claimed to be run-to-run
#: noise (scientific review of F673).
_OFFSET_1AFO_POPC = (
    "on 1AFO + POPC, offset 1.2 (without nloop 200) packed clean with a fixed "
    "70 x 70 x 95 box (a combination refused today) and, without that box "
    "and with the reoriented build, left 5 pairs below 1.5 A (worst 0.96 A; "
    "F673, n = 1 each, cause not measured)")
#: F673: --membrane-pbc with a fixed box, `sys_pbc` (same source).
_DIMS_PBC_MEASURED = (
    "on 1AFO + POPC with --membrane-dims 84 84 95 --membrane-pbc it left 58 "
    "pairs below 1.5 A (worst 0.60 A; F673, n = 1), and with the default "
    "offset it did not clear 1AFO in POPC:CHL1//POPC:POPE:POPS either (F565)")


def _dims_advice(dims, nloop, *, pbc: bool = False) -> str:
    """F673: with --membrane-dims, --membrane-lip-offset and --membrane-dist
    abort (F667), so the usual advice would send the user into an abort.
    Every number is quoted with the system it was measured on; nothing is
    promised for another composition."""
    used_nloop = ("this run used " + str(int(nloop)) if nloop
                  else "packmol-memgen's default 20")
    pbc_txt = (("This run already used --membrane-pbc. " if pbc else
                "--membrane-pbc can go with --membrane-dims, but ")
               + f"{_first_upper(_DIMS_PBC_MEASURED) if pbc else _DIMS_PBC_MEASURED}.")
    return (
        f"    What to do: this box was fixed with --membrane-dims "
        f"{' '.join(_num(v) for v in dims)}, which cannot go with "
        "--membrane-lip-offset or --membrane-dist (F667). The lever measured "
        f"to pack clean is --membrane-lip-offset {MEASURED_LIP_OFFSET:g} with "
        "--membrane-nloop 200, measured on 1AFO in POPC:CHL1//POPC:POPE:POPS "
        "(F565, n = 1), so drop --membrane-dims to use it; but "
        f"{_OFFSET_1AFO_POPC}. With the box fixed, what is left is "
        f"raising --membrane-nloop ({used_nloop}), which alone did not clean "
        f"1AFO without offset: {_NLOOP_MEASURED}. {pbc_txt}\n")


#: F497: the same tuples as `state.MEMBRANE_OPTIONS` (one source of truth);
#: F566: plus the ones of the MD protocol of a bilayer (md-inputs)
SUBFLAGS = (MEMBRANE_OPTIONS + MEMBRANE_MD_OPTIONS + MEMBRANE_REPORT_OPTIONS
            + MEMBRANE_RUN_OPTIONS)


def check_orphan_options(a, from_state=()) -> None:
    """Aborts if a --membrane-* option came WITHOUT --membrane (F497).

    `check_options` returns at once when there is no --membrane, so those
    options were ignored in silence: on the GPU station (2026-12-06) `all --from
    tleap --membrane-lip-offset 1.5`, resuming a bilayer whose --membrane had
    not been recorded, built a WATER box and said nothing.

    `from_state`: options that came from state.json, i.e. stored by an
    earlier run (which ignored them too). The console cannot take an
    inherited value back, so aborting would lock the work dir: those are
    reported as ignored, not obeyed.
    """
    if getattr(a, "membrane", None):
        return
    orphans = [d for d in SUBFLAGS
               if getattr(a, d, None) not in (None, False)]
    if not orphans:
        return
    inherited = set(from_state)

    def _flag(d):
        v = getattr(a, d)
        flag = "--" + d.replace("_", "-")
        return flag if v is True else f"{flag} {v}"

    stored = [_flag(d) for d in orphans if d in inherited]
    typed = [_flag(d) for d in orphans if d not in inherited]
    if stored:
        LOG.warning(
            "[membrane] state.json carries %s without --membrane (an earlier "
            "run stored it): this system has no bilayer, so it is ignored.",
            ", ".join(stored))
    if typed:
        raise PreflightError(
            f"[membrane] {', '.join(typed)} without --membrane. These "
            "options only shape a lipid bilayer and this run has none, so "
            "they would be ignored and the system would be built in a water "
            "box. Either add --membrane LIP1:LIP2 (with its --membrane-ratio "
            "or --membrane-count), or drop them.\n"
            "    If you are resuming a membrane system whose state.json was "
            "written before 2026-12-06 (F496), its --membrane is not "
            "recorded there: pass again the --membrane and --membrane-ratio "
            "(or --membrane-count) of the original command.")


def check_options(a) -> None:
    """Aborts if --membrane was combined with something that contradicts it.

    It aborts instead of silently overriding the option: the invariant of the
    project is that the console wins, and when it cannot win that has to be
    said.
    """
    if not getattr(a, "membrane", None):
        return

    check_curvature(a)          # F882: a bug of packmol-memgen, not ours

    water = (getattr(a, "water", None) or VALIDATED_WATER).lower()
    allow = bool(getattr(a, "membrane_allow_unvalidated_water", False))
    if water != VALIDATED_WATER and not allow:
        cite = CITATIONS["lipid21"]
        raise PreflightError(
            f"[membrane] --water {water} with --membrane. Lipid21 was "
            f"parameterised and validated with {VALIDATED_WATER.upper()}: the 20 "
            "bilayers the area per lipid, the thickness and the NMR order "
            "parameters were measured on are made with that water, so with "
            "another one you would be running something nobody validated. "
            "molechestra does not change it on its own: drop --water, or drop "
            f"--membrane, or (F665) add {UNVALIDATED_WATER_FLAG} to run the "
            "unvalidated combination on purpose; it is then declared as such "
            "in the log, validation.json and methods.\n"
            f"  Source: {cite['texto']} doi:{cite['doi']}")
    if water != VALIDATED_WATER:
        # F665: only the models whose box, leaprc and ion set molechestra already
        # pairs for a water box (one source of truth: s09_tleap.WATER_MODELS)
        from .s09_tleap import WATER_MODELS
        if water not in WATER_MODELS or water not in MEMGEN_FFWAT:
            raise PreflightError(
                f"[membrane] --water {water} with --membrane: molechestra has no "
                "coherent water + ion set for it (s09_tleap.WATER_MODELS: "
                f"{', '.join(sorted(WATER_MODELS))}).")
        LOG.warning("[membrane] %s", unvalidated_water_text(water))

    dims = getattr(a, "membrane_dims", None)
    if dims:
        # F667: with --dims packmol-memgen takes x, y AND z from the vector;
        # --dist and --dist_wat no longer size the box (AmberTools 26
        # main.py), and with --lipnum the vector is read another way (the
        # `elif self.lipnum` branch skips the fixed-box path)
        if len(dims) != 3 or any(float(v) <= 0 for v in dims):
            raise PreflightError(
                "[membrane] --membrane-dims takes three positive lengths in "
                "A: X Y Z.")
        clash = [f for f, d in (("--membrane-dist", "membrane_dist"),
                                ("--membrane-dist-wat", "membrane_dist_wat"),
                                ("--membrane-count", "membrane_count"),
                                ("--membrane-lip-offset",
                                 "membrane_lip_offset"))
                 if getattr(a, d, None) is not None]
        if clash:
            raise PreflightError(
                f"[membrane] --membrane-dims with {', '.join(clash)}. With a "
                "fixed box packmol-memgen does not size the box from "
                "--dist/--dist_wat (--dist is ignored; --dist_wat only "
                "decides whether it aborts for lack of water above the "
                "solute); with exact lipid numbers (--lipnum) it does not "
                "take the fixed-box path at all; and --lip_offset widens the "
                "lipid region beyond X and Y while the lipids are still "
                "counted on X*Y, so the box would not be the one asked for "
                "and the bilayer would be diluted (measured on a GPU "
                "workstation: "
                "--dims 70 70 95 with --lip_offset 1.2 packed in 84 x 84 A, "
                "~110 A^2 per POPC). AmberTools 26 main.py. Choose one "
                "(F667).")

    limit = getattr(a, "membrane_time_limit", None)
    if limit is not None and float(limit) <= 0:
        raise PreflightError(
            "[membrane] --membrane-time-limit must be a positive number of "
            "hours (F668).")

    shape = (getattr(a, "box_shape", None) or "").lower()
    if shape and shape != "box":
        raise PreflightError(
            f"[membrane] --box-shape {shape} with --membrane. A bilayer goes "
            "in a RECTANGULAR box (it is the one packmol-memgen packs and the "
            "one the semi-isotropic barostat assumes); a truncated octahedron "
            "would cut it. Drop --box-shape or set --box-shape box.")

    if getattr(a, "membrane_pbc", False) and getattr(
            a, "membrane_lip_offset", None):
        raise PreflightError(
            "[membrane] --membrane-pbc with --membrane-lip-offset. With --pbc "
            "packmol-memgen drops every 'inside box' restriction (it writes "
            "a 'pbc' line instead), and the lipid offset only acts through "
            "those restrictions (AmberTools 26 main.py): the offset would be "
            "ignored in silence. Choose one (F523).")

    if getattr(a, "buffer", None) is not None:
        raise PreflightError(
            "[membrane] --buffer with --membrane. The buffer belongs to the "
            "solvation in a water box, which does not run here: the size of "
            "the box is fixed by packmol-memgen. Use --membrane-dist (distance "
            "to the edge) and --membrane-dist-wat (water layer above the "
            "membrane).")


def _num(v: float) -> str:
    f = float(v)
    return f"{f:g}"
