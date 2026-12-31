"""analysis/imaging.py

The `autoimage` of every pass that reads frames, and WHERE it is anchored
(F992).

`analyze` emitted a bare `autoimage`, which is cpptraj's default: "the
'anchor' region (default the entire first molecule) will be centered; all
'fixed' molecules will be imaged only if imaging brings them closer to the
'anchor' molecule (default for 'fixed' molecules is all non-solvent non-ion
molecules). All other molecules (referred to as 'mobile') will be imaged
freely" (Amber-MD/cpptraj `doc/cpptraj.lyx`, section `autoimage`; the same
text comes out of `cpptraj help autoimage` of V7.6.2).

That is the right thing for most systems -"For most cases just specifying
'autoimage' alone is sufficient"- and it is what runs here for a soluble
single-chain system. The manual itself names the exception, and it names the
two cases molechestra has:

    "The autoimage command works for the majority of systems; however, for
    very densely packed systems the default anchor (entire first molecule)
    may not be appropriate. In these cases, it is recommended to choose as
    the anchor a small region which should lie near the center of your
    system. For example, in a protein dimer system one could choose a single
    residue that is near the center of the interface between the two
    monomers. The 'moveanchor' and 'mode byvec' options may also help in
    cases where the system is more condensed, such as those containing
    membranes."

WHICH residue is "near the center of your system" is a geometric fact of each
system, so molechestra MEASURES it instead of guessing: on the reference frame
(or the first frame of the first replica), after a default `autoimage` that
puts the solute back together, the distance from the centre of mass of the
PROTEIN to each protein residue is computed with cpptraj `distance ...
noimage`, and the nearest residue is the anchor
(`analysis/cpptraj.py::_central_residue`). In a dimer that residue sits at the
interface, which is the manual's own example. It is measured against the
protein and not against the whole solute on purpose (F999): the lipids of a
bilayer are part of the solute and would move the centre of mass to the
middle of the box. Where it lands in a bilayer has NOT been measured; what
the same pass does check is that the measurement is meaningful at all (F1000:
if the nearest residue is further from the centre of mass than the radius of
gyration of the protein, the frame has the protein in pieces, no anchor is
chosen and the bare `autoimage` stays).

WHEN. Only where the manual says the default may not be appropriate: a solute
with more than one protein molecule (a dimer, or a chain cut by `--on-gaps
ter`, where "the entire first molecule" can be an N-terminal fragment) and a
system with a lipid bilayer. A soluble single-chain system keeps the bare
`autoimage` it always had.

WHAT IS NOT TURNED ON BY DEFAULT. `moveanchor` and `mode byvec` are offered
(`--autoimage-moveanchor`, `--autoimage-mode`) and not switched on for
membranes: the manual says they "may also help" and that `moveanchor` "is
only expected to work well when 'fixed' molecules that are sequential are
also geometrically close", which is a condition of each system that nobody
here has measured. A "may" is not a measurement.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ..errors import PreflightError
from .clustering import _check_mask_shape

LOG = logging.getLogger("molechestra")

#: --autoimage-anchor: measure it (the default), or leave cpptraj's
AUTO = "auto"
NONE = "none"

#: `[mode {bydist|byvec}]`; bydist is cpptraj's default and is not emitted
MODES: tuple[str, ...] = ("bydist", "byvec")


@dataclass
class ImageCfg:
    """How `autoimage` goes out. Already validated."""
    #: what the console said: 'auto', 'none' or a mask
    spec: str = AUTO
    #: the resolved anchor mask; None = cpptraj's default (first molecule)
    anchor: str | None = None
    #: why this anchor, for the log and for `summary.json`
    reason: str = ""
    mode: str | None = None
    moveanchor: bool = False
    #: has the automatic resolution already run?
    resolved: bool = False

    @property
    def is_default(self) -> bool:
        """Is the emitted command the bare `autoimage` of always?"""
        return not (self.anchor or self.mode or self.moveanchor)


def build(args) -> ImageCfg:
    """Reads `--autoimage-anchor` / `--autoimage-mode` /
    `--autoimage-moveanchor`. The `auto` anchor needs a frame, so it is
    resolved later (`cpptraj._resolve_anchor`)."""
    spec = str(getattr(args, "autoimage_anchor", None) or AUTO).strip()
    mode = getattr(args, "autoimage_mode", None)
    if mode and mode not in MODES:
        raise PreflightError(
            f"--autoimage-mode {mode}: cpptraj has " + ", ".join(MODES) + ".")
    cfg = ImageCfg(spec=spec,
                   mode=(mode if mode and mode != "bydist" else None),
                   moveanchor=bool(getattr(args, "autoimage_moveanchor",
                                           False)))
    low = spec.lower()
    if low == NONE:
        cfg.resolved = True
        cfg.reason = ("--autoimage-anchor none: cpptraj's default, the "
                      "entire first molecule")
    elif low != AUTO:
        cfg.anchor = _check_mask_shape(spec, "--autoimage-anchor")
        cfg.resolved = True
        cfg.reason = "--autoimage-anchor"
    return cfg


def wants_a_measured_anchor(topo, *, membrane: bool,
                            protein_molecules: int | None = None) -> str:
    """Why this system needs an anchor of its own, or '' if it does not.

    The two cases the manual names as "very densely packed" / not suited to
    the default anchor. `protein_molecules` is what the prmtop says
    (`topology.protein_molecules`); when it cannot be read, the stretches of
    the residue numbering are used instead, which is what `analyze` has to
    tell a dimer by in a topology without `ATOMS_PER_MOLECULE`."""
    if membrane:
        return ("the system has a lipid bilayer, which the cpptraj manual "
                "names as a case where the default anchor (the entire first "
                "molecule) may not be appropriate")
    pieces = (protein_molecules if protein_molecules is not None
              else len(topo.chains))
    if pieces > 1:
        return (f"the protein comes in {pieces} molecules (a dimer, or a "
                "chain cut by --on-gaps ter): the default anchor is only the "
                "first of them")
    return ""


def line(cfg: ImageCfg) -> str:
    """The `autoimage ...` command, in the order of the syntax line:
    `autoimage [{<mask> | anchor <mask> ...}] [origin] [firstatom]
    [{familiar|triclinic}] [moveanchor] [mode {bydist|byvec}]`."""
    parts = ["autoimage"]
    if cfg.anchor:
        parts += ["anchor", cfg.anchor]
    if cfg.moveanchor:
        parts.append("moveanchor")
    if cfg.mode:
        parts += ["mode", cfg.mode]
    return " ".join(parts) + "\n"


def source(cfg: ImageCfg) -> dict:
    """The piece of the cache fingerprint (F294) this choice owns.

    EMPTY when the command is the bare `autoimage` of always, so that no
    cache already on disk is re-stripped for nothing; as soon as the anchor
    (or the mode) changes, the imaging changes and the stripped trajectory is
    not the same trajectory any more."""
    if cfg.is_default:
        return {}
    return {"autoimage": line(cfg).strip()}


def settings(cfg: ImageCfg) -> dict:
    """For `summary.json`."""
    out = {"autoimage": line(cfg).strip()}
    if cfg.reason:
        out["autoimage_anchor_reason"] = cfg.reason
    return out


def announce(cfg: ImageCfg) -> None:
    if cfg.is_default:
        return
    LOG.info("analyze: imaging -> `%s` (%s)", line(cfg).strip(),
             cfg.reason or "asked for from the console")
    if cfg.moveanchor:
        LOG.warning(
            "analyze: --autoimage-moveanchor: cpptraj documents it as \"only "
            "expected to work well when 'fixed' molecules that are "
            "sequential are also geometrically close\". Look at a frame of "
            "the stripped trajectory before trusting what comes out of it.")
