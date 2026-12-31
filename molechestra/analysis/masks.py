"""analysis/masks.py

WHICH atoms every analysis measures, and whether a fit is mass-weighted
(F993, F995).

Until this module existed `&!@/H`, `@CA,C,N` and `@CA` were written out in a
dozen places of `calculations.py` and the console could not change any of
them. They are not implementation details: WHICH atoms are fitted decides what
an RMSD means (a fit on the backbone leaves the side chains free; one on every
heavy atom does not), and the atoms of the RMSF and of the PCA decide what the
fluctuation and the modes are about.

ONE TABLE (`OPTIONS`) declares every option: its console flag, its default and
where it is used. The parser, the validation and the rendering all read that
table, which is the same shape `analysis/clustering.py` uses for the
clustering (F940), so the console and what cpptraj gets cannot drift apart.

`mass` (F995). cpptraj's `rms` has ONE `mass` keyword, and it mass-weights
both the superposition and the number it reports ("[mass] Mass-weight the RMSD
calculation", cpptraj.lyx, section `rmsd`): there is no way to ask for a
mass-weighted fit that reports a geometric RMSD without splitting the action
in two. What there was before this module, measured against `main` (a2d28b0):
`mass` on the global fit of the RMSD, on the fit of the site, on the fit of
the PCA and on the fit of the clustering; NO `mass` on the two `rms` of the
RMSF. Four of six, with no criterion anywhere.

The criterion, now written down once and applied through `fit`:

  * an `rms` that FITS defines the frame everything after it is measured in,
    and the mass-weighted superposition is the one that removes the rigid-body
    motion of the actual mass distribution -the Eckart frame (Eckart, Phys.
    Rev. 47, 552, 1935), the same weighting `radgyr mass` and the inertia
    tensor use, and the one a Cartesian PCA needs for its modes to be
    comparable with normal modes-: `mass`.
  * an `rms nofit` is a measurement inside a frame that is ALREADY defined
    (the ligand after the protein has been aligned): there the number is a
    geometric distance and every atom counts once: no `mass`.

WHAT THAT CHANGES, exactly: the two passes of the RMSF, which did not carry
it. The other four already did, so no RMSD, PCA or clustering of a past run
moves.

`--no-fit-mass` turns the first half off for a whole run. It is NOT "the old
behaviour": the old behaviour was the inconsistent mixture above, so neither
setting reproduces it, and a run meant to be compared with an old RMSF has to
say which of the two it used. There is no flag for the second half because
`nofit` + `mass` would be a number nobody reports.

AND THE WARNING THAT GOES WITH `--fit-mask`: because the one `mass` keyword
also weights the reported value, a fit mask that is not the backbone changes
what the reported RMSD IS. `--fit-mask heavy` does not give "the same RMSD
measured on more atoms": it gives a mass-weighted RMSD over those atoms. With
the default `@CA,C,N` (12.01, 12.01, 14.01) the weighting is almost uniform;
with every heavy atom it is not.

SOURCES. The keywords are those of `cpptraj help rms` / `help atomicfluct` of
CPPTRAJ V7.6.2 (the binary AmberTools 26 ships) and of Amber-MD/cpptraj
`doc/cpptraj.lyx`. The DEFAULTS are not cpptraj's: they are the ones
`analyze` has used since it existed, and they do not change here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ..errors import PreflightError
from .clustering import _check_mask_shape
from .constants import HEAVY_ATOMS

LOG = logging.getLogger("molechestra")

#: shortcut -> what is appended to the residue selection. They are SUFFIXES:
#: the residues come from the topology map (`:1-288`), and this says which
#: atoms of them are taken.
SHORTCUTS: dict[str, str] = {
    "ca": "@CA",                 # one point per residue
    "backbone": "@CA,C,N",       # the backbone of the global fit
    # F982: by ELEMENT and not by name. `@H=` is "whose name starts with H",
    # which also takes a mercury (HG). See `constants.HEAVY_ATOMS`.
    "heavy": HEAVY_ATOMS,        # every heavy atom, side chains included
    "all": "",                   # every atom, hydrogens included
}


@dataclass(frozen=True)
class MaskOpt:
    """One atom selection: console flag, default and where it is used."""
    dest: str
    flag: str
    #: key of SHORTCUTS; it is what `analyze` has always emitted
    default: str
    #: which cpptraj actions read it, for the error messages and the manual
    used_in: str
    doc: str = ""
    #: which ANALYSES emit those actions (`s12_analyze` runs `_ana_<name>`
    #: only when <name> is in `--analyses`). The window greys the option out
    #: when none of them is going to run: F1012.
    analyses: tuple[str, ...] = ()

    @property
    def default_mask(self) -> str:
        return SHORTCUTS[self.default]


#: Every atom selection, in one place.
OPTIONS: tuple[MaskOpt, ...] = (
    MaskOpt("fit_mask", "--fit-mask", "backbone",
            "rms (receptor, per chain, site), rmsf, pca, cluster",
            doc="atoms of EVERY fit: the global RMSD of the receptor, the "
                "one per chain, the one on the site, the two passes of the "
                "RMSF and the alignment of the PCA and of the clustering",
            analyses=("rmsd", "rmsf", "pca", "cluster")),
    MaskOpt("rmsf_mask", "--rmsf-mask", "ca", "atomicfluct",
            doc="atoms whose fluctuation is reported (by residue)",
            analyses=("rmsf",)),
    MaskOpt("pca_mask", "--pca-mask", "ca", "matrix covar / projection",
            doc="atoms of the covariance matrix and of the projection",
            analyses=("pca",)),
    MaskOpt("rmsd_atoms", "--rmsd-atoms", "heavy",
            "rms (ligand, cofactor, complex)",
            doc="atoms of the molecules whose RMSD is measured without "
                "fitting: the ligand, the cofactor and the whole solute",
            analyses=("rmsd",)),
    MaskOpt("contact_atoms", "--contact-atoms", "heavy",
            "nativecontacts (contacts, natcontacts)",
            doc="atoms that count as a contact. Changing it changes the "
                "DEFINITION of contact, and with it the cut-off that goes "
                "with it",
            analyses=("contacts", "natcontacts")),
)

#: dest -> MaskOpt
BY_DEST: dict[str, MaskOpt] = {o.dest: o for o in OPTIONS}


@dataclass
class MaskCfg:
    """The resolved selections. Already validated."""
    fit: str = SHORTCUTS["backbone"]
    rmsf: str = SHORTCUTS["ca"]
    pca: str = SHORTCUTS["ca"]
    rmsd_atoms: str = SHORTCUTS["heavy"]
    contact_atoms: str = SHORTCUTS["heavy"]
    #: F995: the criterion above. True = every fit carries `mass`
    fit_mass: bool = True
    #: what the console asked for, for the log and for `summary.json`
    given: tuple[str, ...] = field(default_factory=tuple)

    @property
    def mass(self) -> str:
        """What is appended to an `rms` that fits."""
        return " mass" if self.fit_mass else ""


def build(args) -> MaskCfg:
    """Reads the flags, validates them against the table and resolves them."""
    values = {}
    given = []
    for o in OPTIONS:
        raw = getattr(args, o.dest, None)
        if raw in (None, ""):
            values[o.dest] = o.default_mask
            continue
        given.append(o.flag)
        values[o.dest] = resolve(raw, o)
    cfg = MaskCfg(fit=values["fit_mask"], rmsf=values["rmsf_mask"],
                  pca=values["pca_mask"],
                  rmsd_atoms=values["rmsd_atoms"],
                  contact_atoms=values["contact_atoms"],
                  fit_mass=not getattr(args, "no_fit_mass", False),
                  given=tuple(given))
    if not cfg.fit_mass:
        given.append("--no-fit-mass")
        cfg.given = tuple(given)
    return cfg


def resolve(raw, o: MaskOpt) -> str:
    """A shortcut or a cpptraj selection written out.

    A free value is appended VERBATIM to the residue mask, so it has to be a
    suffix (`@CA,CB`, `&!@/H`) and not a whole mask: `:5@CA` would give
    `:1-288:5@CA`, which is another selection. And it cannot carry blanks
    (F948: the cpptraj command is parsed by blanks)."""
    spec = str(raw).strip()
    if spec.lower() in SHORTCUTS:
        return SHORTCUTS[spec.lower()]
    clean = _check_mask_shape(spec, o.flag)
    if clean[0] not in "@&!":
        raise PreflightError(
            f"[analyze] {o.flag} '{spec}': it is either one of "
            + ", ".join(SHORTCUTS)
            + ", or a cpptraj selection that is APPENDED to the residues "
              "(the topology map decides those), so it has to start with "
              "'@' or '&': '@CA,CB', '&!@/H', '&@C=' .\n"
            f"  It is used in: {o.used_in}.")
    return clean


def announce(cfg: MaskCfg) -> None:
    """Says out loud what was changed, next to the step it changes."""
    if not cfg.given:
        return
    LOG.info("analyze: atom selection -> fit %s, rmsf %s, pca %s, "
             "molecules %s, contacts %s%s [%s]",
             cfg.fit or "every atom", cfg.rmsf or "every atom",
             cfg.pca or "every atom", cfg.rmsd_atoms or "every atom",
             cfg.contact_atoms or "every atom",
             "" if cfg.fit_mass else "; the fits are NOT mass-weighted",
             ", ".join(cfg.given))
    if not cfg.fit_mass:
        LOG.warning(
            "analyze: --no-fit-mass changes NUMBERS: the superposition of "
            "every rms that fits (receptor, site, RMSF, PCA, clustering) "
            "stops being mass-weighted, and so does the RMSD it reports.")


def settings(cfg: MaskCfg) -> dict:
    """How the atoms were chosen, for `summary.json` and for `methods`."""
    return {"fit_mask": cfg.fit or "all atoms",
            "rmsf_mask": cfg.rmsf or "all atoms",
            "pca_mask": cfg.pca or "all atoms",
            "rmsd_atoms": cfg.rmsd_atoms or "all atoms",
            "contact_atoms": cfg.contact_atoms or "all atoms",
            "fits_mass_weighted": cfg.fit_mass}
