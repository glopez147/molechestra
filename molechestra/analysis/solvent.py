"""analysis/solvent.py

WHETHER the water is thrown away, and how much of it (F990, F991).

`analyze` always stripped the solvent: `strip :WAT,Na+,Cl-` in the topology,
in the reference and in every replica, with no flag. For most of what it
computes that is right -95 % of the atoms are water and no metric reads them,
an 18 GB trajectory comes down to ~1 GB- but it also made a whole family of
questions impossible to ask, and they are not minor ones for the chemistry
this software is about: ONE water between the hydride donor and the acceptor
blocks the transfer, and on a stripped trajectory it cannot even be counted.
Everything cpptraj documents for solvent -`watershell`, `closest`, `radial`
with water, `density`, `volmap`, water-mediated hydrogen bonds, `spam`,
`gist`, `diffusion`- needs the water to still be there.

THE DEFAULT DOES NOT CHANGE: with no flag the water goes, which is what has
run until now (CLAUDE.md: the defaults are not changed without an explicit
request). `--keep-water` is how it stays.

TWO WAYS OF KEEPING IT, and they are not the same question:

  * `--keep-water all`: nothing is stripped. The trajectory keeps every water
    and every box ion, with their identity frame by frame, which is what
    `diffusion`, `gist` or a residence time need. It costs the whole size of
    the trajectory.
  * `--keep-water N`: the N closest solvent molecules to a mask are kept, with
    cpptraj's `closest` action: "Similar to the strip command, but modify
    coordinate frame and topology by keeping only the specified number of
    closest solvent molecules to the region specified by the given mask"
    (cpptraj.lyx, section `closest | closestwaters`). Its own example writes
    "the stripped topology ... containing only the solute and 10 waters".
    THE MOLECULES ARE DIFFERENT IN EACH FRAME: what is constant is "the N
    closest", not which ones. That is what the first solvation shell of a
    site is, and it is NOT a set whose diffusion or residence time means
    anything. `closestout` writes which ones they were, frame by frame.

How many is N? cpptraj answers it with another action: `watershell` "is often
used prior to the closest command in order to determine how many waters
around a solute should be retained to maintain the first and/or second water
shells" (cpptraj.lyx, section `watershell`).

SOURCES. Every keyword comes from `cpptraj help closest` / `help strip` of
CPPTRAJ V7.6.2 (the binary AmberTools 26 ships) and from Amber-MD/cpptraj
`doc/cpptraj.lyx`. `first` ("Calculate distances between all atoms in <mask>
and the first atom of solvent only (recommended for standard water models as
it will increase speed of calculation)") is emitted for that reason and no
other.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ..errors import PreflightError
from .clustering import _check_mask_shape

LOG = logging.getLogger("molechestra")

#: the three modes. KEEP_NONE is what has always run.
KEEP_NONE = "none"
KEEP_ALL = "all"
KEEP_CLOSEST = "closest"

#: `[first | oxygen]` of `closest`: the distance is measured to the first atom
#: of each solvent molecule. Recommended by the manual for the standard water
#: models, which is what molechestra builds (TIP3P).
CLOSEST_SPEED = "first"


@dataclass
class WaterCfg:
    """What this run keeps of the solvent. Already validated."""
    mode: str = KEEP_NONE
    #: `--keep-water N`
    n_closest: int | None = None
    #: mask the N closest are kept around; None = the whole solute
    around: str | None = None

    @property
    def keeps_water(self) -> bool:
        return self.mode != KEEP_NONE

    @property
    def is_default(self) -> bool:
        return self.mode == KEEP_NONE


def build(args) -> WaterCfg:
    """Reads `--keep-water` / `--keep-water-mask`."""
    spec = getattr(args, "keep_water", None)
    around = getattr(args, "keep_water_mask", None)
    if spec in (None, ""):
        if around:
            raise PreflightError(
                "[analyze] --keep-water-mask says around WHAT the closest "
                "waters are kept, and this run throws every water away.\n"
                "  Add --keep-water N (the N closest solvent molecules to "
                "that mask).")
        return WaterCfg()
    txt = str(spec).strip().lower()
    if txt == KEEP_ALL:
        if around:
            raise PreflightError(
                "[analyze] --keep-water all keeps EVERY water, so there is "
                "no 'closest to' to choose: --keep-water-mask only means "
                "something with --keep-water N.")
        return WaterCfg(mode=KEEP_ALL)
    try:
        n = int(txt)
    except ValueError:
        raise PreflightError(
            f"[analyze] --keep-water '{spec}': either a number (the N "
            "closest solvent molecules, cpptraj `closest`) or 'all' (strip "
            "nothing).") from None
    if n < 1:
        raise PreflightError(
            f"[analyze] --keep-water {n}: it has to be 1 or more. To throw "
            "every water away -which is the default- do not pass the flag.")
    mask = _check_mask_shape(around, "--keep-water-mask") if around else None
    return WaterCfg(mode=KEEP_CLOSEST, n_closest=n, around=mask)


def check_against_system(wc: WaterCfg, topo, *, analyses) -> None:
    """What can only be checked once the prmtop has been read."""
    if not wc.keeps_water:
        return
    if not topo.solvent:
        raise PreflightError(
            "[analyze] --keep-water: this topology has no solvent to keep "
            "(it was built without a water box, or the MD ran with ntwprt "
            "and the trajectory already comes without it).")
    if "mmgbsa" in analyses:
        raise PreflightError(
            "[analyze] --keep-water with --analyses mmgbsa: MM/GBSA is an "
            "IMPLICIT solvent model. The waters kept would end up in the "
            "receptor topology that `ante-MMPBSA.py` builds out of "
            "strip.prmtop, so their solvation would be counted twice (once "
            "explicitly, once by the GB model) and the dG would not be "
            "comparable with anything.\n"
            "  Run the MM/GBSA on its own (without --keep-water) and the "
            "water analyses in another pass.")
    if wc.mode == KEEP_CLOSEST and wc.n_closest > len(topo.solvent_water):
        raise PreflightError(
            f"[analyze] --keep-water {wc.n_closest}: the system only has "
            f"{len(topo.solvent_water)} water molecules, so cpptraj's "
            f"`closest` has nothing to keep that many of.\n"
            f"  Ask for fewer, or --keep-water all.")
    if wc.mode == KEEP_CLOSEST and topo.ions_by_number:
        raise PreflightError(
            "[analyze] --keep-water N cannot be used on this system: one of "
            "its crystal het groups has the same residue name as a box ion, "
            "so the ions can only be named by NUMBER, and `closest` renumbers "
            "the residues it keeps.\n"
            "  Use --keep-water all (nothing is stripped, so nothing is "
            "renumbered).")


def around_mask(wc: WaterCfg, topo) -> str:
    """Around WHAT the N closest are kept: the mask asked for, or the whole
    solute (which is the manual's own example, `closest 10 :1-268`)."""
    return wc.around or topo.mask_solute


# --------------------------------------------------------------------------- #
# The cpptraj lines                                                            #
# --------------------------------------------------------------------------- #
def trajectory_actions(wc: WaterCfg, topo, *, closestout: str = "",
                       parmout: str = "") -> str:
    """What goes after `autoimage` in a pass that READS frames.

    With `closest` the ions are stripped FIRST, so that the topology the
    action writes (`parmout`) is already the one of the kept system: solute +
    N waters.
    """
    if wc.mode == KEEP_ALL:
        return ""
    if wc.mode == KEEP_NONE:
        strip = topo.mask_strip
        return f"strip {strip}\n" if strip else ""
    lines = ""
    ions = topo.mask_strip_ions
    if ions:
        lines += f"strip {ions}\n"
    lines += (f"closest {wc.n_closest} {around_mask(wc, topo)} "
              f"{CLOSEST_SPEED}")
    if closestout:
        lines += f" closestout {closestout}"
    if parmout:
        lines += f" parmout {parmout}"
    return lines + "\n"


def needs_a_frame_for_the_topology(wc: WaterCfg) -> bool:
    """`closest` is an action on coordinates: its topology can only be
    written while a frame is being read (`parmout`). `strip`/`parmstrip` do
    not need one."""
    return wc.mode == KEEP_CLOSEST


def parm_actions(wc: WaterCfg, topo) -> str:
    """What goes in the topology-only pass (`parm` + `parmwrite`)."""
    if wc.mode == KEEP_NONE and topo.mask_strip:
        return f"parmstrip {topo.mask_strip}\n"
    return ""


# --------------------------------------------------------------------------- #
# What it was done with                                                        #
# --------------------------------------------------------------------------- #
def source(wc: WaterCfg, topo) -> dict:
    """The piece of the cache fingerprint (F294) that this choice owns.

    EMPTY for the default run on purpose: adding a key would make every
    `rep*_strip.nc` already on disk stale and re-strip 18 GB for nothing. A
    run that asks for water carries its own key, so a trajectory stripped
    with one criterion is never reused for another one."""
    if wc.is_default:
        return {}
    return {"keep_water": describe(wc, topo)}


def describe(wc: WaterCfg, topo) -> str:
    if wc.mode == KEEP_ALL:
        return "all (nothing stripped)"
    if wc.mode == KEEP_CLOSEST:
        return (f"closest {wc.n_closest} around {around_mask(wc, topo)} "
                f"({CLOSEST_SPEED})")
    return f"stripped ({topo.mask_strip or 'nothing to strip'})"


def settings(wc: WaterCfg, topo) -> dict:
    """For `summary.json`: without this, a number measured with water in the
    box reads exactly like one measured without it."""
    out = {"keep_water": describe(wc, topo)}
    if wc.mode == KEEP_CLOSEST:
        out["keep_water_warning"] = (
            "the N kept molecules are different in each frame (cpptraj "
            "`closest`): this is a solvation shell, not a set of molecules "
            "that can be followed")
    return out


def _warn_about_the_other_analyses() -> None:
    """What keeping the water does to the analyses `analyze` already runs.

    Nothing (scientific review, 2026-12-30). Every analysis of `analyze` is
    written against explicit solute masks -`hbond donormask <ligand>@N*,O*
    acceptormask <protein+cofactor>@N*,O*`, `nativecontacts <ligand> <protein
    +cofactor>`, `rms` on protein/ligand/cofactor- so the water in the box is
    simply not read by any of them. Saying "now the hbonds also count the
    water" would be claiming a feature that is not there, which is the thing
    this project treats as a bug."""
    LOG.warning(
        "analyze: keeping the water does NOT change any analysis that "
        "molechestra runs: all of them (rmsd, rmsf, pca, cluster, dist, "
        "hbonds, contacts, natcontacts) are written against explicit solute "
        "masks and do not read the solvent. What this flag gives you is the "
        "trajectory and the topology WITH water in analysis/, so you can run "
        "on them the analyses cpptraj has and molechestra does not yet wrap "
        "(watershell, radial, density, volmap, gist, diffusion, spam, or an "
        "`hbond` of your own with a solvent mask).")


def announce(wc: WaterCfg, topo) -> None:
    """Says out loud what is kept and what that does NOT allow."""
    if wc.is_default:
        return
    if wc.mode == KEEP_ALL:
        LOG.warning(
            "analyze: --keep-water all: NOTHING is stripped. The stripped "
            "trajectories weigh the SAME as the originals -the strip divides "
            "the size by whatever fraction of the atoms is solvent, which in "
            "a usual box is most of them- and every analysis after it reads "
            "them whole. "
            "The water and the ions keep their identity frame by frame, "
            "which is what diffusion, residence times and gist need.")
        _warn_about_the_other_analyses()
        return
    LOG.warning(
        "analyze: --keep-water %d: the trajectory keeps the solute and the "
        "%d solvent molecules closest to %s (cpptraj `closest`). They are "
        "NOT the same molecules in each frame -what is constant is 'the N "
        "closest'-, so this is a solvation shell and not a set that can be "
        "followed: a diffusion or a residence time on it means nothing. "
        "Which ones were kept goes to the closestout file.",
        wc.n_closest, wc.n_closest, around_mask(wc, topo))
    if topo.solvent_ions:
        LOG.warning(
            "analyze: --keep-water %d keeps WATER: the %d box ions are "
            "stripped before `closest` (otherwise an ion would take the "
            "place of a water in the count, and the topology `closest` "
            "writes would depend on which one was nearer). If the "
            "counter-ions are part of your question, --keep-water all keeps "
            "them.", wc.n_closest, len(topo.solvent_ions))
    if wc.around is None:
        LOG.info(
            "analyze: the %d waters are kept around the WHOLE solute (%s). "
            "For the waters of the site, name it: --keep-water-mask ':%s' "
            "(or the mask of the pocket).", wc.n_closest,
            around_mask(wc, topo), topo.lig_resname)
    LOG.info(
        "analyze: how many waters a shell needs is measured, not guessed: "
        "cpptraj's `watershell <solutemask>` counts them (its own manual "
        "says it \"is often used prior to the closest command in order to "
        "determine how many waters around a solute should be retained\").")
    _warn_about_the_other_analyses()
