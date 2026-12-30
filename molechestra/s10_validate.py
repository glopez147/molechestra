"""Stage 10 - Validation / quality control (spec §5.10 / §10).

  * Net charge = 0            (netCharge of parmed)
  * Ligand present            (resinfo :LIG == expected copies)
  * Ligand complete           (heavy atoms in the prmtop == those of the
                               SMILES; F75)
  * Cofactor present          (resinfo :NPH == expected copies)
  * Topology == coords        (NATOM prmtop == NATOM inpcrd)
  * Salt concentration        (55500*pairs/nWAT ~ 150 mM, or the --salt-mM
                               asked for)
  * tleap warnings            (already scanned in stage 9)
  * Impossible bonds          (> 2.5 A: a chain gap tleap joined)
  * Strained bonds            (>= 10 kcal/mol of E = k (r-r0)^2 with the r0
                               and k of the prmtop itself; F881)
  * Protein geometry          (D amino acids and overlapping atoms abort; cis
                               peptide bonds without Pro warn) - geometry.py

Failures of charge/NATOM/counts are ValidationError (hard ones). A
concentration out of band is a warning (it depends on the rounding
N=round(waters/370)).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from . import geometry, membrane, pdbio
from . import prmtop as prmtop_io
from .context import Ctx, ligand_copies
from .errors import ValidationError
from .preflight import check_files
from .resnames import TLEAP_WATER

LOG = logging.getLogger("molechestra")


@dataclass
class Scan:
    """What `validate` measured, read ONCE and shared by every check (F407).

    Each check is a function `_check_x(s: Scan) -> list[str]` that returns its
    failures (empty = it passed) and writes into `s.report` what it measured.
    The order of `CHECKS` is the order the failures appear in, which is what
    somebody reads before deciding whether to throw a run away.
    """

    ctx: Ctx
    a: object                       #: ctx.args
    p: object                       #: ctx.paths
    prmtop: Path
    inpcrd: Path
    top: "_Topology"                #: the parmed Structure, loaded once (F354)
    labels: list[str]               #: RESIDUE_LABEL of the prmtop
    counts: dict[str, int]
    lig_resname: str
    cof_resname: str
    cation: str
    anion: str
    natom_prmtop: int
    natom_inpcrd: int
    net_charge: float
    salt_conc: float
    salt_mM: float
    n_wat: int
    expected_lig: int
    expected_cof: int | None
    hmr_declared: bool
    hmr_real: bool | None
    n_hmr: int
    total_mass: float | None
    image: dict
    extra_tleap: dict               #: state.json stages.tleap.extra
    report: dict
    _tags: dict[int, str] | None = None

    @property
    def tags(self) -> dict[int, str]:
        """tleap index -> "197A" (resseq + icode + chain of the PDB, F82).

        LAZY on purpose: the first check that needs it is the one for the
        stretched bonds, i.e. AFTER the summary is logged. Reading complex.pdb
        in `scan` made a malformed PDB blow up before printing the net charge,
        NATOM and the counts, which is the diagnosis somebody needs in front of
        them (scientific review of F407).
        """
        if self._tags is None:
            self._tags = _labels(self.p.complex_pdb)
        return self._tags


def scan(ctx: Ctx) -> Scan:
    """Measures the system once and writes a first `validation.json`.

    Everything that reads a file lives here; the checks only look at the
    numbers. The first write is so that, if a check blows up with something
    unforeseen, what was measured is already on disk (the complete one is
    written by `validate` after the checks, F107).
    """
    a = ctx.args
    p = ctx.paths
    prmtop = Path(a.prmtop) if getattr(a, "prmtop", None) else p.prmtop
    inpcrd = Path(a.inpcrd) if getattr(a, "inpcrd", None) else p.inpcrd
    check_files([(prmtop, "SYS.prmtop (output of 'tleap')"),
                 (inpcrd, "SYS.inpcrd (output of 'tleap')")])
    # before counting anything: a truncated prmtop gave charge 0 and partial
    # counts that looked like a system (F112)
    prmtop_io.verify(prmtop)

    lig_resname = a.resname or ctx.state.data.get("meta", {}).get(
        "ligand_resname", "LIG")
    # the resname the cofactor went into the .lib under: the console wins,
    # then whatever 'param'/'assemble' noted down in state.json, and only at
    # the end the historical default (NPH, the NADPH of Ryde).
    cof_resname = (getattr(a, "cofactor_lib_resname", None)
                   or getattr(a, "resname_lib", None)
                   or ctx.state.data.get("meta", {}).get("cofactor_lib_resname")
                   or (ctx.state.data.get("stages", {}).get("assemble", {})
                       .get("extra", {}).get("cofactor_lib_resname"))
                   or getattr(a, "cofactor_resname", None)
                   or "NPH")

    # The ions may not be NaCl (--salt-cation/--salt-anion), so the ones that
    # were really asked for are counted, not a fixed 'Na+'/'Cl-'.
    from .defaults import default
    cation = default(a, "salt_cation")
    anion = default(a, "salt_anion")

    labels = _residue_labels(prmtop)
    counts = {name: labels.count(name) for name in
              (lig_resname, cof_resname, cation, anion, TLEAP_WATER)}

    natom_prmtop = _natom_prmtop(prmtop)
    natom_inpcrd = _natom_inpcrd(inpcrd)
    # F354: parmed reads the system ONCE and every check uses that Structure
    top = _Topology(prmtop, inpcrd)
    net_charge = _net_charge(prmtop, top)

    n_wat = counts[TLEAP_WATER]
    salt_conc = salt_concentration(counts[cation], counts[anion], n_wat)

    # HMR: what was declared (--hmr or what 'tleap' noted down) against what
    # the prmtop really has. Running dt=4 fs on a non-repartitioned topology is
    # unstable, and it is a mistake that only shows when the MD blows up.
    hmr_declared = bool(getattr(a, "hmr", False)) or bool(
        ctx.state.data.get("stages", {}).get("tleap", {})
        .get("extra", {}).get("hmr"))
    hmr_real, n_hmr, total_mass = check_hmr(prmtop, hmr_declared)

    extra_tleap = (ctx.state.data.get("stages", {}).get("tleap", {})
                   .get("extra", {}))
    image = _periodic_image(prmtop, inpcrd,
                            membrane=_is_membrane(prmtop, extra_tleap))

    # F165: it was `n_lig_copies or 1` (0 became 1); with no ligand 0 is
    # expected
    expected_lig = ligand_copies(ctx)
    expected_cof = _expected_cofactor_copies(ctx)
    salt_mM = default(a, "salt_mM")

    report = {
        "prmtop": str(prmtop), "inpcrd": str(inpcrd),
        "net_charge": net_charge,
        "natom_prmtop": natom_prmtop, "natom_inpcrd": natom_inpcrd,
        "counts": counts,
        "expected_lig": expected_lig, "expected_cof": expected_cof,
        "no_ligand": expected_lig == 0,
        "salt_conc_mM": round(salt_conc, 2), "salt_requested_mM": salt_mM,
        "salt_cation": cation, "salt_anion": anion,
        "hmr_declared": hmr_declared, "hmr_in_prmtop": hmr_real,
        "hmr_atoms": n_hmr, "total_mass": total_mass,
        "periodic_image": image or None,
    }
    # F383: where the kept crystal waters are in THIS prmtop (1-based
    # residues), by coordinates; md-inputs restrains their O with the solute.
    # Measured again on every validate: aborts if they cannot be told apart.
    from . import xtal_waters
    report["crystal_water_residues"] = xtal_waters.ensure(
        ctx, prmtop, inpcrd, force=True)
    p.validation_json.write_text(json.dumps(report, indent=2))

    return Scan(
        ctx=ctx, a=a, p=p, prmtop=prmtop, inpcrd=inpcrd, top=top,
        labels=labels, counts=counts,
        lig_resname=lig_resname, cof_resname=cof_resname,
        cation=cation, anion=anion,
        natom_prmtop=natom_prmtop, natom_inpcrd=natom_inpcrd,
        net_charge=net_charge, salt_conc=salt_conc, salt_mM=salt_mM,
        n_wat=n_wat, expected_lig=expected_lig, expected_cof=expected_cof,
        hmr_declared=hmr_declared, hmr_real=hmr_real, n_hmr=n_hmr,
        total_mass=total_mass, image=image,
        extra_tleap=extra_tleap,
        report=report)


def _is_membrane(prmtop: Path, extra_tleap: dict) -> bool:
    """A bilayer: what 'tleap' recorded or, for an external --prmtop with no
    state, the Lipid21 rule shared with `continue` (F482)."""
    if (extra_tleap or {}).get("membrane"):
        return True
    try:
        return membrane.is_bilayer(membrane.lipid_codes_in_prmtop(prmtop))
    except (OSError, ValueError):
        return False


def _solute_heavy_xyz(prmtop: Path, inpcrd: Path, *, is_membrane: bool):
    """Heavy atoms of the solute in the SIMULATED coordinates (the inpcrd).

    Solute = every residue that is neither box water/salt (`BULK_SOLVENT`,
    which also holds the kept crystal waters: solvent for this purpose) nor,
    in a bilayer, a Lipid21 residue. Heavy = ATOMIC_NUMBER > 1 (the extra
    points of 4-site waters have 0). Raises ValueError if the prmtop and the
    inpcrd do not go together."""
    from .resnames import BULK_SOLVENT
    from .restraints import _read_inpcrd
    labels = [x.strip() for x in prmtop_io.residue_labels(prmtop)]
    pointers = prmtop_io.residue_pointers(prmtop)
    natom = prmtop_io.natom(prmtop)
    z = [int(x) for x in prmtop_io.field(prmtop, "ATOMIC_NUMBER")]
    if len(z) != natom or len(pointers) != len(labels):
        raise ValueError(f"{Path(prmtop).name} has no complete ATOMIC_NUMBER/"
                         "RESIDUE_POINTER")
    xyz = _read_inpcrd(inpcrd, natom)
    skip = set(BULK_SOLVENT) | (set(membrane.lipid_residues())
                                if is_membrane else set())
    bounds = pointers + [natom + 1]
    return [xyz[i] for r, lab in enumerate(labels) if lab not in skip
            for i in range(bounds[r] - 1, bounds[r + 1] - 1) if z[i] > 1]


def _periodic_image(prmtop: Path, inpcrd: Path, *, membrane: bool) -> dict:
    """Separation between the solute and its periodic image, in the starting
    coordinates of the MD and against the cutoff the MD runs with (F672).

    F672: it used to measure complex.pdb, the solute BEFORE tleap (solvateoct
    rotates it: 63-112 deg on the soluble work dirs measured on the GPU station) or
    packmol-memgen (membrane: oriented) moved it. The gap depends on the
    orientation in the cell, so the number written (and published by
    `methods`) was off by 2-17 A, in both directions, and 9 A was used as the
    cutoff of a membrane MD that runs with 10 A. {} if it could not be
    measured, with the reason in the log.
    """
    from .s11_mdinputs import DEFAULT_CUT, MEMBRANE_CUT
    box = _box_from_inpcrd(inpcrd)
    if not box:
        LOG.info("validate: the inpcrd has no box, so the separation between "
                 "the solute and its periodic image is not measured.")
        return {}
    try:
        xyz = _solute_heavy_xyz(prmtop, inpcrd, is_membrane=membrane)
    except (OSError, ValueError, IndexError) as e:
        LOG.warning("validate: separation between the solute and its periodic "
                    "image not measured (%s); methods will not state it.", e)
        return {}
    cut = MEMBRANE_CUT if membrane else DEFAULT_CUT
    image = min_image_gap_xyz(xyz, box, cut)
    if not image:
        LOG.warning("validate: separation between the solute and its periodic "
                    "image not measured (no solute heavy atom in %s, or an "
                    "unreadable box); methods will not state it.",
                    Path(prmtop).name)
        return {}
    image["measured_on"] = "inpcrd"
    LOG.info("validate: box %s a=%.2f A -> minimum separation between "
             "the solute and its periodic image in the starting coordinates "
             "= %.2f A (cutoff of the MD %.1f A)",
             image["box_shape"], image["box"][0],
             image["min_image_gap"], image["cutoff"])
    if not image["ok"]:
        lever = ("Give the bilayer box more room in xy: raise "
                 "--membrane-dist, or larger --membrane-dims if the box was "
                 "fixed with them," if membrane else "Raise --buffer")
        LOG.warning(
            "validate: the solute is %.2f A from its periodic image, "
            "below the nonbonded cutoff (%.1f A): it sees itself "
            "through the edge of the box. %s and run 'tleap' again.",
            image["min_image_gap"], image["cutoff"], lever)
    return image


def _log_summary(s: Scan) -> None:
    """What `validate` prints before judging: charge, NATOM, counts and salt."""
    LOG.info("validate: net charge = %.4f", s.net_charge)
    LOG.info("validate: NATOM prmtop=%s inpcrd=%s",
             s.natom_prmtop, s.natom_inpcrd)
    if s.expected_cof:
        LOG.info("validate: %s=%d (expected %d) | %s=%d (expected %d)",
                 s.lig_resname, s.counts[s.lig_resname], s.expected_lig,
                 s.cof_resname, s.counts[s.cof_resname], s.expected_cof)
    elif s.expected_cof == 0:
        LOG.info("validate: %s=%d (expected %d) | no cofactor (apo mode)",
                 s.lig_resname, s.counts[s.lig_resname], s.expected_lig)
    else:
        LOG.info("validate: %s=%d (expected %d) | cofactor: no reference to "
                 "check against ('separate' was not run in this work dir)",
                 s.lig_resname, s.counts[s.lig_resname], s.expected_lig)
    if s.expected_lig == 0:
        LOG.info("validate: system with no ligand (--no-ligand): no %s residue "
                 "at all is required.", s.lig_resname)
    LOG.info("validate: WAT=%d %s=%d %s=%d | salt=%.2f mM (asked for %.1f)",
             s.n_wat, s.cation, s.counts[s.cation], s.anion,
             s.counts[s.anion], s.salt_conc, s.salt_mM)
    # F236: up to here the salt was only printed. It comes to within ~1 % of
    # what was asked for; a bilayer built before F569 (salt by packmol-memgen,
    # counterions counted inside it) could go 15 % off, which is a number that
    # ends up written wrongly in a paper.
    salt_warning = salt_warning_text(
        min(s.counts[s.cation], s.counts[s.anion]), s.n_wat, s.salt_mM,
        membrane=bool((s.extra_tleap or {}).get("membrane")))
    if salt_warning:
        LOG.warning("validate: %s", salt_warning)
    s.report["salt_warning"] = salt_warning
    if s.hmr_real:
        LOG.info("validate: masses repartitioned (HMR) over %d hydrogens -> "
                 "the prmtop is for dt=0.004", s.n_hmr)


# --------------------------------------------------------------------------- #
# The checks. Each one returns its failures (empty = passed) and writes into
# s.report what it measured. CHECKS, at the end, fixes the order.
# --------------------------------------------------------------------------- #
def _check_net_charge(s: Scan) -> list[str]:
    """The system has to be neutral: Ewald puts a uniform background on a
    charged box and the energy is another one."""
    if abs(s.net_charge) > 1e-3:
        return [f"net charge != 0 (it is {s.net_charge:.4f})"]
    return []


def _check_natom(s: Scan) -> list[str]:
    """prmtop and inpcrd have to be of the SAME system."""
    if s.natom_prmtop != s.natom_inpcrd:
        return [f"NATOM prmtop ({s.natom_prmtop}) != "
                f"inpcrd ({s.natom_inpcrd})"]
    return []


def _check_extra_ligands(s: Scan) -> list[str]:
    """--extra-ligand (F242): the other ligands of the set have to BE in the
    topology, and be the molecule of their SMILES (F75).

    Without this, a set docked with two ligands whose second .lib never got
    loaded validated as OK and the MD ran with one molecule less.
    """
    from . import multilig
    errors = []
    for smiles_x, rn in multilig.wanted(s.a):
        n_extra = s.labels.count(rn)
        if n_extra != 1:
            errors.append(
                f"extra ligand {rn}={n_extra} residue(s) in the topology, "
                "expected exactly 1 (it was asked for with --extra-ligand)")
            continue
        LOG.info("validate: extra ligand %s=1", rn)
        # F75 for the extra ligands too: a .lib built on the wrong geometry,
        # with one atom fewer or with the wrong -nc, used to validate OK
        exp_x = smiles_heavy(smiles_x)
        found_x = residue_heavy(s.prmtop, rn)
        s.report.setdefault("extra_ligand_heavy_atoms", {})[rn] = {
            "smiles": exp_x, "prmtop": found_x}
        diff_x = (heavy_difference(exp_x, found_x)
                  if exp_x and found_x else None)
        if diff_x:
            errors.append(
                f"the extra ligand {rn} of the topology is not the molecule "
                f"of its SMILES: {diff_x}.\n"
                "    A heavy atom that appears or disappears changes the "
                "chemistry: check 'param' instead of carrying on.")
    return errors


def _check_ligand_copies(s: Scan) -> list[str]:
    """As many copies of the ligand as chains it was docked into (0 with
    --no-ligand)."""
    if s.counts[s.lig_resname] != s.expected_lig:
        return [f"ligand copies {s.lig_resname}={s.counts[s.lig_resname]} "
                f"!= expected {s.expected_lig}"
                + (" (the system was declared without a ligand, "
                   "--no-ligand)" if s.expected_lig == 0 else "")]
    return []


def _check_c4(s: Scan) -> list[str]:
    """F105: the 12-6-4 without its C4 term is not the 12-6-4, it is a worse
    12-6."""
    s.report["c4_mask"] = s.extra_tleap.get("c4_mask")
    if missing_c4(s.prmtop, s.extra_tleap):
        return [f"the system uses the 12-6-4 on {s.extra_tleap.get('c4_mask')} "
                "but the prmtop does not carry LENNARD_JONES_CCOEF: those are "
                "the LJ of the 12-6-4 without its C4 term (F105). Run 'tleap' "
                "again."]
    return []


def _check_stretched_bonds(s: Scan) -> list[str]:
    """Bonds longer than MAX_BOND: almost always a chain gap tleap joined.

    It is the LAST barrier before spending GPU time (it would have saved the
    26 h of the binding modes of 3ZDN).
    """
    stretched = _stretched_bonds(s.prmtop, s.inpcrd, s.tags, top=s.top)
    s.report["stretched_bonds"] = stretched
    if not stretched:
        return []
    if getattr(s.a, "allow_stretched", False):
        LOG.warning("validate: --allow-stretched: there are %d bond(s) longer "
                    "than %.1f A and it carries on anyway. The longest: %s - "
                    "%s (%.2f A).",
                    len(stretched), MAX_BOND, stretched[0]["a"],
                    stretched[0]["b"], stretched[0]["dist"])
        return []
    detail = "; ".join(f"{b['a']} - {b['b']} ({b['dist']:.2f} A)"
                       for b in stretched[:5])
    return [
        f"there are {len(stretched)} IMPOSSIBLE covalent bond(s) in the "
        f"topology (longer than {MAX_BOND:.1f} A): {detail}.\n"
        "    A bond like that does not exist: almost always it is a CHAIN "
        "GAP that tleap joined.\n"
        "    It is fixed in the preparation: --on-gaps model (it rebuilds "
        "the loop) or --on-gaps ter (it cuts there).\n"
        "    If you really want it this way: --allow-stretched."]


def _check_collapsed_bonds(s: Scan) -> list[str]:
    """F270: a 0.000 A bond is what tleap leaves when it builds an H from a
    template with no real coordinates. The bond force is undefined there."""
    collapsed = _collapsed_bonds(s.prmtop, s.inpcrd, s.tags, top=s.top)
    s.report["collapsed_bonds"] = collapsed
    if not collapsed:
        return []
    return [
        f"there are {len(collapsed)} bond(s) SHORTER than "
        f"{geometry.OVERLAP_CUTOFF:.1f} A in the topology: "
        + "; ".join(f"{b['a']} - {b['b']} ({b['dist']:.3f} A)"
                    for b in collapsed[:5])
        + ".\n    tleap put an atom on top of its partner (a template "
        "without real coordinates): the bond force is undefined there. "
        "It is a preparation bug, not a geometry to minimise (F270)."]


def _check_strained_bonds(s: Scan) -> list[str]:
    """F881: the band between 0.7 A and a real bond length, which had no
    check at all. The criterion is the strain energy the system's own
    parameters give (see MAX_BOND_STRAIN and `_strained_bonds`)."""
    strained = _strained_bonds(s.prmtop, s.inpcrd, s.tags, top=s.top)
    s.report["strained_bonds"] = strained
    if not strained:
        return []
    soft = [b for b in strained if b["soft"]]
    hard = [b for b in strained if not b["soft"]]
    if soft:
        # see `_soft_reason` for why each of these is reported and not aborted
        LOG.warning(
            "validate: %d bond(s) are %.0f kcal/mol or more away from their "
            "equilibrium length, and are reported without aborting: %s. Each "
            "one is either held by SHAKE or declared with a rule and a limit "
            "of its own (F881), but it is still worth looking at.",
            len(soft), MAX_BOND_STRAIN,
            "; ".join(f"{b['a']} - {b['b']} ({b['dist']:.3f} A against "
                      f"{b['req']:.3f}, {b['strain']:.1f} kcal/mol: "
                      f"{b['soft']})" for b in soft[:5]))
    if not hard:
        return []
    if getattr(s.a, "allow_strained", False):
        LOG.warning("validate: --allow-strained: %d bond(s) cost %.0f "
                    "kcal/mol or more and it carries on anyway. The worst: "
                    "%s - %s (%.3f A against %.3f, %.1f kcal/mol).",
                    len(hard), MAX_BOND_STRAIN,
                    hard[0]["a"], hard[0]["b"], hard[0]["dist"],
                    hard[0]["req"], hard[0]["strain"])
        return []
    detail = "; ".join(f"{b['a']} - {b['b']} ({b['dist']:.3f} A against the "
                       f"{b['req']:.3f} of the force field, "
                       f"{b['strain']:.1f} kcal/mol)" for b in hard[:5])
    return [
        f"there are {len(hard)} bond(s) STRAINED by "
        f"{MAX_BOND_STRAIN:.0f} kcal/mol or more: {detail}.\n"
        "    That is the energy the force field itself puts on them, "
        "E = k (r - r0)^2 with the r0 and k of the prmtop; it is "
        f"{MAX_BOND_STRAIN / THERMAL_STRETCH_300K:.0f} times the thermal "
        "energy of a stretching mode at 300 K, so it is not a geometry, it "
        "is a preparation bug (F881).\n"
        "    It is usually where two pieces were stitched together (a "
        "modelled loop, a graft, a chain gap) or a residue the template "
        "rebuilt onto coordinates that were not its own.\n"
        "    It is fixed in the preparation, not by minimising. If you really "
        "want it this way: --allow-strained."]


def _check_geometry(s: Scan) -> list[str]:
    """D amino acids, inverted stereocentres, swapped methyls and overlapping
    atoms: geometry the minimisation does NOT fix (the MD dies at step 0).

    A cis peptide bond without a proline only warns: it can be real.
    """
    geo = _protein_geometry(
        s.prmtop, s.inpcrd, s.tags, top=s.top,
        crystal_waters=(s.report or {}).get("crystal_water_residues") or ())
    s.report["geometry"] = geo
    if geo and geo.get("peptide"):
        # F881. It only warns here: the ones that are a preparation bug by the
        # energy rule already aborted in `_check_strained_bonds`, which sees
        # the real k and r0 of the topology; what is left are the bonds that
        # are merely rare in a deposited structure (more than 5 sigma of Engh
        # & Huber), and deposited structures do contain those.
        LOG.warning(
            "validate: %d peptide bond(s) whose LENGTH is not a normal one: "
            "%s. It is where a modelled loop or a graft was stitched on; "
            "%.0f sigma is the line at which the wwPDB report flags a bond "
            "for inspection.", len(geo["peptide"]),
            "; ".join(f"{b['a']} - {b['b']} ({b['dist']:.3f} A, "
                      f"{b['sigmas']:+.1f} sigma, {b['strain']:.1f} kcal/mol)"
                      for b in geo["peptide"][:5]), geometry.PEPTIDE_SIGMAS)
    if geo and geo["cis"]:
        LOG.warning("validate: %d CIS peptide bond(s) without a proline: %s. "
                    "It can be real (look at it in the crystal); if it falls "
                    "in a modelled loop it is an artefact.", len(geo["cis"]),
                    "; ".join(f"{x} - {y} (omega {w:.0f})"
                              for x, y, w in geo["cis"][:5]))
    if geo and geo.get("solapes_solvente_borde"):
        edge = geo["solapes_solvente_borde"]
        LOG.warning(
            "validate: %d pair(s) of heavy atoms of the bulk solvent overlap "
            "THROUGH a face of the box (%.1f-%.1f A): %s. tleap only removes "
            "the waters that clash with the solute inside the cell; the "
            "minimisation, where the bulk solvent is unrestrained, is what "
            "separates them (F540).", len(edge), geometry.OVERLAP_CUTOFF,
            geometry.OVERLAP_CUTOFF_HEAVY,
            "; ".join(f"{x} - {y} ({d:.2f} A)" for x, y, d in edge[:5]))
    bad = []
    if geo and geo["d"]:
        bad.append(f"{len(geo['d'])} D amino acid(s): "
                   f"{', '.join(geo['d'][:8])}")
    if geo and geo.get("estereo"):
        bad.append(f"{len(geo['estereo'])} Ile/Thr with the CB inverted "
                   f"(allo): {', '.join(geo['estereo'][:8])}")
    if geo and geo.get("metilos"):
        bad.append(f"{len(geo['metilos'])} Leu/Val with the methyls swapped "
                   f"(CD1/CD2 or CG1/CG2: tleap puts their H in wrong): "
                   f"{', '.join(geo['metilos'][:8])}")
    if geo and geo["solapes"]:
        bad.append(f"{len(geo['solapes'])} pair(s) of overlapping atoms "
                   f"(< {geometry.OVERLAP_CUTOFF:.1f} A, or "
                   f"< {geometry.OVERLAP_CUTOFF_HEAVY:.1f} A between heavy "
                   f"atoms"
                   + (f"; {geo['solapes_por_el_borde']} of them through a "
                      "face of the box" if geo.get("solapes_por_el_borde")
                      else "")
                   + "): "
                   + "; ".join(f"{x} - {y} ({d:.2f} A)"
                               for x, y, d in geo["solapes"][:5]))
    if not bad:
        return []
    if getattr(s.a, "allow_bad_geometry", False):
        LOG.warning("validate: --allow-bad-geometry: carrying on with %s.",
                    " and ".join(bad))
        return []
    # F234: where the person is sent depends on WHERE the overlapping
    # atoms are. Always blaming the protein sent people to remodel a loop
    # because of a bilayer that had not packed well.
    from_lipids = (geo or {}).get("solapes_entre_lipidos", 0)
    total_overlaps = len((geo or {}).get("solapes") or [])
    where = ("the system has a" if from_lipids else "the protein has a")
    return [
        f"{where} geometry that the minimisation does NOT fix: "
        + "; ".join(bad) + ".\n"
        "    The MD dies on the first step ('illegal memory access' in "
        "pmemd.cuda).\n"
        + (_overlap_hint(
            from_lipids, total_overlaps,
            lip_offset=getattr(s.a, "membrane_lip_offset", None),
            nloop=getattr(s.a, "membrane_nloop", None),
            pbc=bool(getattr(s.a, "membrane_pbc", False))) + "\n"
           if total_overlaps else "")
        + "    If the D ones are real: --allow-bad-geometry."]


def _check_shake(s: Scan) -> list[str]:
    """F121 / F180: the three ways a topology breaks SHAKE and pmemd.cuda
    aborts when the dynamics starts (or, worse, runs without that force)."""
    errors = []
    without_shake = prmtop_io.h_bonds_without_shake(s.prmtop)
    s.report["h_bonds_without_shake"] = without_shake
    if without_shake:
        errors.append(
            f"{len(without_shake)} bond(s) with a hydrogen are in "
            f"BONDS_WITHOUT_HYDROGEN: {', '.join(without_shake[:5])}.\n"
            "    SHAKE does not constrain them and with ntf=2 their force is "
            "not computed: at dt = 2 fs the MD is unstable (F121).\n"
            "    tleap classifies by the atom TYPE: an H type that does not "
            "start with 'H'/'h' falls into the wrong list.")
    multi = prmtop_io.multibonded_hydrogens(s.prmtop)
    s.report["h_multiple_bonds"] = multi
    if multi:
        errors.append(multibonded_h_message(multi))
    too_many = prmtop_io.heavy_with_too_many_h(s.prmtop)
    s.report["h_too_many_per_heavy"] = too_many
    if too_many:
        errors.append(too_many_h_message(too_many))
    return errors


def _check_declared_bonds(s: Scan) -> list[str]:
    """F56: the bonds between residues that tleap was told to make (disulfides,
    metal sites) have to be in the prmtop."""
    missing_bonds = _missing_declared_bonds(s.ctx, s.prmtop, s.inpcrd,
                                            top=s.top)
    s.report["declared_bonds_missing"] = missing_bonds or []
    if not missing_bonds:
        return []
    return [
        f"{len(missing_bonds)} bond(s) between residues that were declared "
        f"in tleap are NOT in the topology: "
        f"{'; '.join(missing_bonds[:5])}.\n"
        "    Check leap.log (the 'bond' may have failed because of an atom "
        "name)."]


def _check_ligand_composition(s: Scan) -> list[str]:
    """F75: the ligand of the topology has to be the molecule of the SMILES.

    A ligand with an atom deleted so that it would parameterise passes every
    other check: the charge compensates and the copy count adds up.
    """
    smiles = s.ctx.state.data.get("meta", {}).get("ligand_smiles")
    if not smiles or not s.counts[s.lig_resname]:
        return []
    expected = smiles_heavy(smiles)
    found = residue_heavy(s.prmtop, s.lig_resname)
    s.report["ligand_heavy_atoms"] = {"smiles": expected, "prmtop": found}
    diff = heavy_difference(expected, found) if expected and found else None
    if diff:
        return [
            f"the ligand {s.lig_resname} of the topology is not the molecule "
            f"of the SMILES: {diff}.\n"
            "    A heavy atom that appears or disappears changes the "
            "chemistry: check the parameterisation ('param') instead of "
            "carrying on."]
    if expected is None:
        LOG.info("validate: without RDKit the ligand is not compared "
                 "against its SMILES")
    return []


def _check_cofactor_copies(s: Scan) -> list[str]:
    """As many copies of the cofactor as chains 'separate' found (None = there
    is nothing to compare against)."""
    if (s.expected_cof is not None
            and s.counts[s.cof_resname] != s.expected_cof):
        return [f"cofactor copies {s.cof_resname}={s.counts[s.cof_resname]} "
                f"!= expected {s.expected_cof}"]
    return []


def _check_leaflets(s: Scan) -> list[str]:
    """F524: area per molecule of each leaflet of a membrane system, measured
    on the topology tleap wrote (solv.pdb + the box of the prmtop). A REPORT,
    never a failure: it returns no errors and leaves the numbers in the
    validation report."""
    ex = s.extra_tleap or {}
    if not ex.get("membrane"):
        return []
    comp = None
    try:
        comp = membrane.parse_composition(
            ex.get("lipids"), ex.get("lipid_ratio"),
            absolute=ex.get("lipid_amount_flag") == "--lipnum")
    except Exception as e:                     # noqa: BLE001 - report only
        LOG.warning("validate: the bilayer composition recorded by tleap "
                    "could not be read (%s): the tabulated mismatch is not "
                    "computed.", e)
    box = membrane.prmtop_box(s.prmtop)
    pdb = s.p.solv_pdb
    rep = (membrane.leaflet_areas(pdb, box[:2], comp=comp)
           if box and Path(pdb).is_file() else None)
    membrane.log_leaflet_areas(rep, comp, where="validate")
    s.report["leaflets"] = rep
    # F665: Lipid21 with a water it was not validated with (opt-in only):
    # repeated here so that it is in validation.json, not only in a log
    w = membrane.unvalidated_water_text(str(ex.get("water") or ""))
    if w:
        LOG.warning("validate: %s", w)
    s.report["membrane_water_warning"] = w
    return []


#: The hard checks, IN ORDER: that is the order the failures are reported in.
CHECKS = [
    _check_net_charge,
    _check_natom,
    _check_extra_ligands,
    _check_ligand_copies,
    _check_c4,
    _check_stretched_bonds,
    _check_collapsed_bonds,
    _check_strained_bonds,
    _check_geometry,
    _check_shake,
    _check_declared_bonds,
    _check_ligand_composition,
    _check_cofactor_copies,
]


def validate(ctx: Ctx) -> None:
    """Stage 10: measures the system once and runs every check of CHECKS.

    F407: it used to be a single 318-line function with complexity 74.
    """
    s = scan(ctx)
    _log_summary(s)

    errors: list[str] = []
    for check in CHECKS:
        # a list ALWAYS, never None: a check that lost its `return` in a branch
        # would report "it passed" without a sound (scientific review of F407)
        errors.extend(check(s))
    # F524: not a check (it never fails): the leaflet report of a membrane,
    # into the report before it is written
    _check_leaflets(s)

    # the report again, now complete: what the checks measured only reached
    # state.json (F107). Written BEFORE aborting, so that why it failed is at
    # hand.
    s.p.validation_json.write_text(json.dumps(s.report, indent=2))
    if errors:
        raise ValidationError("[validate] validation failures:\n  - "
                              + "\n  - ".join(errors))

    # F560: the salt is judged once, before the checks (salt_warning_text);
    # a second check here compared |achieved - asked| with 10 mM, no source.

    LOG.info("validate: OK - consistent system (charge 0, NATOM matches, "
             "counts right).")
    ctx.state.record("validate",
                     inputs=[s.prmtop, s.inpcrd],
                     outputs=[s.p.validation_json]
                     + ([s.p.crystal_waters_json]
                        if s.report["crystal_water_residues"] else []),
                     extra=s.report)


# --------------------------------------------------------------------------- #
#: length (A) above which a bond of the topology cannot be a real chemical
#: bond. The peptide one measures 1.33 A and the longest that shows up in a
#: normal system (the S-S of a disulfide) is around 2.05 A.
MAX_BOND = 2.5
#: the metal-ligand bonds of the bonded model are longer (Ca-O 2.4-2.7; MCPB
#: builds them up to its cut_off of 2.8 A): with 2.5 good sites were rejected.
#: CAREFUL (F190, scientific review): it stays BELOW the widest first-shell
#: cutoffs (K-O and Ba-O, 3.2 A). It is not reachable through the normal route,
#: because MCPB.py never bonds beyond 2.8 A, but an MCPB entry written by hand
#: with a larger cut_off would make this check fail.
MAX_METAL_BOND = 3.0
#: atomic numbers of metals (those of the bonded model: Fe-S, ZAFF, MCPB)
_Z_METAL = {3, 4, 11, 12, 13, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
            38, 40, 42, 44, 45, 46, 47, 48, 56, 74, 77, 78, 79, 80, 82}
#: the strain rule of F881 lives in geometry.py, because the same numbers are
#: applied twice: before tleap, on the coordinates of a modelled loop, and
#: here, on the topology. The reasoning behind each number is written there.
MAX_BOND_STRAIN = geometry.MAX_BOND_STRAIN
THERMAL_STRETCH_300K = geometry.THERMAL_STRETCH_300K
bond_strain = geometry.bond_strain


def multibonded_h_message(multi: list[str]) -> str:
    """F180: the validate error for hydrogens with two bonds (see
    prmtop.multibonded_hydrogens)."""
    return (
        f"{len(multi)} hydrogen(s) with more than one bond outside the WAT "
        f"waters: {'; '.join(multi[:5])}.\n"
        "    With SHAKE (ntc=2) pmemd.cuda aborts when the dynamics starts: "
        "'Hydrogen atom ... appears to have multiple bonds ... illegal for "
        "SHAKEH' (F180).\n"
        "    pmemd only treats as rigid water the WAT residues with O/H1/H2; "
        "a water with another name (that of a metal site) cannot carry the "
        "H-H bond of TIP3P.\n"
        "    Take that bond out of the unit (the LOOP of the .prep, or the "
        "'bond' of the .lib) and run 'tleap' again.")


def too_many_h_message(too_many: list[str]) -> str:
    """F180: the validate error for a heavy atom with more hydrogens than a
    SHAKEH group takes (see prmtop.heavy_with_too_many_h)."""
    return (
        f"{len(too_many)} atom(s) with more than {prmtop_io.MAX_H_SHAKEH} bonds "
        f"in BONDS_INC_HYDROGEN: {'; '.join(too_many[:5])}.\n"
        "    With SHAKE (ntc=2) pmemd.cuda aborts when the dynamics starts: "
        "'Too many hydrogens for a hydrogen network, exiting.' (F180).\n"
        "    A SHAKEH group is a central atom with up to "
        f"{prmtop_io.MAX_H_SHAKEH} H; more than that is not normal chemistry: "
        "check the connectivity of that unit (one 'bond' too many in the "
        ".lib/.prep, or an atom type tleap took for a hydrogen) and run "
        "'tleap' again.")


def salt_concentration(n_cation: int, n_anion: int, n_wat: int) -> float:
    """mM of the background salt: 55500 * pairs / waters. The pairs are the
    smaller of the two counts (the salt is 1:1: tleap adds N of each one); the
    surplus are the counterions that neutralise the solute (F85)."""
    return 55500.0 * min(n_cation, n_anion) / n_wat if n_wat else 0.0


def _labels(complex_pdb: Path) -> dict[int, str]:
    """tleap index (1-based) -> "197A" (resseq + icode + chain of the PDB).

    parmed gives every residue of a prmtop without RESIDUE_NUMBER its 0-based
    index as `number` (measured on 5CPA): labelling with that shifts everything
    by one with respect to the crystal (F82). The tleap index is the one of
    bonds.py."""
    from . import bonds
    if not Path(complex_pdb).exists():
        return {}
    return {n: f"{k[1]}{k[2]}{k[0]}"
            for k, n in bonds.tleap_indices(complex_pdb).items() if n > 0}


def _label(res, res_labels: dict[int, str]) -> str:
    n = res.idx + 1
    return f"{res.name}{res_labels.get(n, n)}"


def missing_c4(prmtop: Path, extra_tleap: dict) -> bool:
    """Did 'tleap' declare 12-6-4 with metals and the prmtop has no C4? (F105)"""
    from .s09_tleap import has_c4
    if extra_tleap.get("ion_model") != "1264" or not extra_tleap.get("c4_mask"):
        return False
    return not has_c4(prmtop)


class _Topology:
    """The prmtop + inpcrd read with parmed ONCE per 'validate' (F354).

    Every check of the topology used to call `pmd.load_file` on its own: four
    loads in the process plus a fifth one in the subprocess of netCharge, and
    one load is 2.29 s on P53110 (87 592 atoms, n=3). The load is lazy (only
    if a check asks for it) and its failure is remembered too, so each check
    still says "not checked" (None, F104) in its own words without trying to
    read the files again. `inpcrd` None reads the prmtop alone."""

    def __init__(self, prmtop: Path, inpcrd: Path | None):
        self.prmtop, self.inpcrd = prmtop, inpcrd
        self._done = False
        self._st = None
        self.no_parmed = False
        self.error: str | None = None

    def structure(self):
        """The parmed Structure, or None if there is no parmed or it could not
        read the files (`no_parmed` / `error` say which)."""
        if self._done:
            return self._st
        self._done = True
        try:
            import parmed as pmd
        except ImportError as e:
            self.no_parmed, self.error = True, str(e) or "no parmed"
            return None
        try:
            files = [str(self.prmtop)]
            if self.inpcrd is not None:
                files.append(str(self.inpcrd))
            self._st = pmd.load_file(*files)
        except Exception as e:                            # noqa: BLE001
            self.error = str(e)
        return self._st


def _collapsed_bonds(prmtop: Path, inpcrd: Path,
                     res_labels: dict[int, str] | None = None,
                     top: _Topology | None = None) -> list[dict] | None:
    """F270: bonds of the topology SHORTER than geometry.OVERLAP_CUTOFF (the
    distance below which two non-bonded atoms already overlap; the shortest
    real bond, O-H, is 0.96 A). A 0.000 A bond is what tleap leaves when it
    builds an H from a template whose coordinates are all zero: neither
    `_stretched_bonds` (upper limit only) nor `geometry.overlaps` (it skips
    the 1-2 pairs) saw it. None if it could not be checked (F104, F354: it
    used to return [], "none", for the same case); `_stretched_bonds` already
    warns about that."""
    st = (top or _Topology(prmtop, inpcrd)).structure()
    if st is None:
        return None
    out = []
    for b in st.bonds:
        # F670: the extra point of a 4-site water (EPW of OPC/TIP4P-Ew,
        # atomic number 0) sits 0.16 A from its O BY DESIGN (measured on
        # the GPU station: 7952 false "collapsed bonds" with --water opc), and pmemd
        # rebuilds it every step from its parent atoms, so its initial
        # position is not a template artefact
        if 0 in (getattr(b.atom1, "atomic_number", None),
                 getattr(b.atom2, "atomic_number", None)):
            continue
        try:
            d = b.measure()
        except Exception:                                 # pragma: no cover  # noqa: BLE001, S112
            continue
        if d is None or d >= geometry.OVERLAP_CUTOFF:
            continue
        rot = res_labels or {}
        out.append({"a": f"{_label(b.atom1.residue, rot)}@{b.atom1.name}",
                    "b": f"{_label(b.atom2.residue, rot)}@{b.atom2.name}",
                    "dist": round(float(d), 3)})
    return sorted(out, key=lambda x: x["dist"])


def _stretched_bonds(prmtop: Path, inpcrd: Path,
                       res_labels: dict[int, str] | None = None,
                       top: _Topology | None = None) -> list[dict] | None:
    """Bonds of the topology longer than MAX_BOND; None if it could NOT be
    checked (no parmed, or the topology could not be read), which is not the
    same as "there are none" (F104).

    It is the LAST barrier before spending GPU time, and the one that would
    have saved throwing away 26 h on the binding modes of 3ZDN: the six systems
    carried a "peptide bond" of 12.8 A across the 32-39 chain gap. tleap warns
    about it, but the warning stays in a log that nobody reads in an unattended
    run; this check ABORTS.
    """
    top = top or _Topology(prmtop, inpcrd)
    st = top.structure()
    if st is None and top.no_parmed:
        LOG.warning("validate: without parmed, the stretched bonds were NOT "
                    "checked (it is the check that detects chain gaps joined "
                    "by tleap).")
        return None
    if st is None:
        LOG.warning("validate: parmed could not read the topology (%s): the "
                    "stretched bonds were NOT checked.", top.error)
        return None
    out = []
    for b in st.bonds:
        try:
            d = b.measure()
        except Exception:                                 # pragma: no cover  # noqa: BLE001, S112
            continue
        limit = (MAX_METAL_BOND
                 if {b.atom1.atomic_number, b.atom2.atomic_number} & _Z_METAL
                 else MAX_BOND)
        if d is None or d <= limit:
            continue
        rot = res_labels or {}
        out.append({"a": f"{_label(b.atom1.residue, rot)}@{b.atom1.name}",
                    "b": f"{_label(b.atom2.residue, rot)}@{b.atom2.name}",
                    "dist": round(float(d), 2)})
    return sorted(out, key=lambda x: -x["dist"])


def _strained_bonds(prmtop: Path, inpcrd: Path,
                    res_labels: dict[int, str] | None = None,
                    top: _Topology | None = None) -> list[dict] | None:
    """F881: bonds that cost the force field MAX_BOND_STRAIN or more.

    Between the 0.7 A of `_collapsed_bonds` and the 2.5 A of
    `_stretched_bonds` there was a blind band with no check at all: a peptide
    bond of 1.0225 A (the normal one is 1.335) went through the whole pipeline
    without a single warning and reached tleap and the MD. The rule here is
    not a table of lengths by bond type - that would be inventing numbers and
    would only cover the force fields somebody wrote down - but the DEVIATION
    FROM THE PARAMETERS OF THE SYSTEM ITSELF: the prmtop carries r0
    (BOND_EQUIL_VALUE) and k (BOND_FORCE_CONSTANT) for every bond, and
    `bond_strain` turns the deviation into energy. It is two-sided: it also
    catches the moderate stretch (a C-N at 1.6 A is 34 kcal/mol) that the
    2.5 A limit lets through.

    Left out on purpose:
      * the extra point of a 4-site water (atomic number 0): pmemd rebuilds it
        every step from its parent atoms (F670);
      * a bond with no type, or with k = 0: there is no parameter to compare
        against and nothing is invented;
      * the two bands that already have a check of their own. Reporting them
        again would say the same thing twice and, worse, would make
        --allow-stretched useless: the bond that flag lets through would abort
        here.

    None if it could not be checked (F104/F354), never [].
    """
    top = top or _Topology(prmtop, inpcrd)
    st = top.structure()
    if st is None:
        return None
    out = []
    rot = res_labels or {}
    for b in st.bonds:
        z = {getattr(b.atom1, "atomic_number", None),
             getattr(b.atom2, "atomic_number", None)}
        if 0 in z:
            continue
        bt = getattr(b, "type", None)
        req, k = getattr(bt, "req", None), getattr(bt, "k", None)
        if req is None or not k or k <= 0:
            continue
        try:
            d = b.measure()
        except Exception:                                 # pragma: no cover  # noqa: BLE001, S112
            continue
        if d is None:
            continue
        if d < geometry.OVERLAP_CUTOFF:                   # _collapsed_bonds
            continue
        if d > (MAX_METAL_BOND if z & _Z_METAL else MAX_BOND):
            continue                                      # _stretched_bonds
        e = bond_strain(float(d), float(req), float(k))
        if e < MAX_BOND_STRAIN:
            continue
        out.append({"a": f"{_label(b.atom1.residue, rot)}@{b.atom1.name}",
                    "b": f"{_label(b.atom2.residue, rot)}@{b.atom2.name}",
                    "dist": round(float(d), 3),
                    "req": round(float(req), 3), "k": round(float(k), 1),
                    "strain": round(e, 1), "h": 1 in z,
                    "soft": _soft_reason(b, z)})
    return sorted(out, key=lambda x: -x["strain"])


def _is_peptide(b) -> bool:
    """The backbone C-N between two standard amino acids."""
    return ({b.atom1.name, b.atom2.name} == {"C", "N"}
            and b.atom1.residue.name in geometry.POLYMER
            and b.atom2.residue.name in geometry.POLYMER)


def _soft_reason(b, z: set) -> str | None:
    """Why a strained bond only WARNS, or None if it aborts (F881).

    Scientific review of F881: the first version aborted on everything that
    was not a hydrogen, and that silently overruled two ranges the pipeline
    had already decided were acceptable, with numbers measured from the
    repository's own parameter files:

      * `ZN-ZO` of ZAFF (k = 169.29, r0 = 1.860) reaches the threshold at
        2.103 A, and that unit is the hydroxide `--zn-water oh` builds for a
        carbonic-anhydrase-like site. 29 of the ZN-x types of ZAFF fire below
        the 3.0 A of MAX_METAL_BOND, which is a CLOSED decision (F190);
      * `S -S` of parm10.dat (166.0, 2.038) reaches it at 2.283 A, while
        `s02_protonate` declares a disulfide for any SG-SG under
        `SS_CUTOFF` = 2.5 A, a number the user can even raise with
        `--ss-cutoff`.

    What those two have in common, and what the rule is: a bond BETWEEN two
    residues that is not the backbone peptide bond is a bond molechestra was told
    about or detected by distance (disulfide, metal-ligand of a bonded model,
    a declared covalent adduct). Its length is an INPUT, under a rule of its
    own with its own limit, not something the preparation produced; `validate`
    reports it but does not get to overrule it. Everything else - the peptide
    bond of the chain, and every bond inside a residue (the ligand built from
    its SMILES, the cofactor unit, the amino acid itself) - is geometry the
    preparation is responsible for, and there the abort stands.

    A bond to a HYDROGEN also only warns: SHAKE (ntc=2 in every dynamics
    input of molechestra) holds it at its equilibrium length, the minimisation
    runs first and without SHAKE (`mini.in.tmpl` writes ntf=1 and no ntc), and
    the pathological case, the H on top of its partner, still aborts through
    `_collapsed_bonds`.
    """
    if 1 in z:
        return "a bond to a hydrogen"
    if b.atom1.residue is not b.atom2.residue and not _is_peptide(b):
        return "a bond between two residues, declared and not built here"
    return None


def rule_pairs(requested: float, n_wat: int, n_pairs: int) -> int:
    """Pairs the rule of 'tleap' places for `requested` mM (F560).

    s09_tleap puts N = round(salt_mM * W / 55500) pairs over the W waters of
    pass 1, and every pair REPLACES two of those waters, so the validated box
    has n_wat = W - 2N: W is recovered as n_wat + 2 * n_pairs."""
    from .s09_tleap import WATERS_PER_MOLAR
    return round(requested * (n_wat + 2 * n_pairs) / WATERS_PER_MOLAR)


def salt_warning_text(n_pairs: int, n_wat: int, requested: float,
                      membrane: bool = False) -> str | None:
    """Text of the warning if the salt that ended up there is not the one the
    rule of 'tleap' gives for what was asked for, else None.

    F560: there is no tolerance to choose (it was 5 % here, F236, and 10 mM in
    a second check, both without a source). On the normal route the salt
    achieved differs from the one asked for only by the resolution of one
    pair in that box (55500 / n_wat mM) and by the waters the ions replaced,
    and comparing the pairs with `rule_pairs` accounts for both. Since F569
    the --membrane route follows the same rule; a bilayer built before it
    (salt by packmol-memgen, counterions counted inside the concentration) is
    what still fails here. No salt at all when some was asked for always
    warns."""
    if not requested or requested <= 0:
        return None            # --salt-mM 0 is "only neutralise"
    expected = rule_pairs(requested, n_wat, n_pairs)
    if n_pairs > 0 and n_pairs == expected:
        return None
    achieved = salt_concentration(n_pairs, n_pairs, n_wat)
    one_pair = salt_concentration(1, 1, n_wat)
    if n_pairs == 0 and expected == 0:
        return (
            f"{requested:.1f} mM of background salt had been asked for, but "
            f"with {n_wat} waters not even one pair fits (one pair in this "
            f"box is {one_pair:.2f} mM): the system is neutralised but "
            "WITHOUT background salt. What has to be REPORTED is 0 mM.")
    why = (
        "If this bilayer was built before F569 (2026-12-08), the salt was "
        "placed by packmol-memgen, which counts the counterions INSIDE the "
        "concentration and computes it over the VOLUME of the water layers; "
        "run 'tleap' again to get the salt of the water route on top of the "
        "counterions. "
        if membrane else
        "Check that --salt-mM is the one 'tleap' ran with and that no ion of "
        "the structure carries the name of the salt ions. ")
    return (
        f"the background salt came to {achieved:.2f} mM and {requested:.1f} mM "
        f"had been asked for ({100 * (achieved - requested) / requested:+.0f} %): "
        f"{n_pairs} pair(s) where N = round(salt_mM * waters / 55500) gives "
        f"{expected} (one pair in this box is {one_pair:.2f} mM). "
        + why
        + f"What has to be REPORTED is {achieved:.2f} mM, which is what the "
        "system has, not what was asked for.")


def _overlap_hint(from_lipids: int, total: int, *,
                  lip_offset: float | None = None,
                  nloop: int | None = None, pbc: bool = False) -> str:
    """F234: where to send somebody depending on WHERE the overlapping atoms
    are.

    The message always said "the protein ... if it is in a modelled loop,
    --on-gaps model". In the first run of `--membrane` the 39 overlaps were
    between LIPIDS (26 of them heavy-heavy) and the cause was that PACKMOL had
    not converged: sending somebody to remodel a loop for that costs hours and
    fixes nothing.

    F498: the advice on --membrane-lip-offset depends on the value the
    system was packed with (`membrane.lip_offset_advice`, shared with the
    packing check of tleap).
    """
    from .membrane import lip_offset_advice
    hints = []
    if from_lipids:
        hints.append(
            f"    {from_lipids} out of {total} are between LIPIDS, not in the "
            "protein: that is not solute geometry but bilayer packing, and the "
            "tleap stage already checks it when packing. If they got this "
            f"far: {lip_offset_advice(lip_offset, nloop=nloop, pbc=pbc)} "
            "Or give it more box with "
            "--membrane-dist.")
    if from_lipids < total:
        hints.append(
            "    If it is in a modelled loop: prepare again with --on-gaps "
            "model (it refines and checks the loop) or --on-gaps ter.")
    return "\n".join(hints)


def _protein_geometry(prmtop: Path, inpcrd: Path,
                        res_labels: dict[int, str] | None = None,
                        top: _Topology | None = None,
                        crystal_waters=()) -> dict | None:
    """D amino acids, cis peptide bonds without Pro and overlapping atoms of
    the system.

    2026-10-06: the six `3ZDN_*_loop_m*` passed this 'validate' with a PDBFixer
    loop that carried D residues and cis bonds; they died at step 0 of the
    heating after a minimisation that left VDW at 4e6 kcal/mol. None if there
    is no parmed. `crystal_waters`: 1-based residues of the kept crystal
    waters (F383), never treated as free bulk solvent (F540).
    """
    top = top or _Topology(prmtop, inpcrd)
    st = top.structure()
    if st is None:
        LOG.debug("validate: without parmed, or it could not read the "
                  "topology (%s): the geometry is not checked", top.error)
        return None
    import numpy as np

    xyz = np.array([[at.xx, at.xy, at.xz] for at in st.atoms])

    def tag(r) -> str:
        return _label(r, res_labels or {})

    residues, previous = [], None
    for r in st.residues:
        if r.name not in geometry.AMINO_ACIDS:
            continue
        at = {x.name: x for x in r.atoms}
        # bonded to the C of the PREVIOUS RESIDUE OF THE LIST: the ones that
        # are not in AMINO_ACIDS (the HE1 of MCPB, for instance) are skipped,
        # and the N of the next one is bonded to THAT C, not to the one of the
        # previous residue (F81)
        bonded = "N" in at and previous is not None and any(
            p.name == "C" and p.residue is previous
            for p in at["N"].bond_partners)
        previous = r
        residues.append({"etiqueta": tag(r), "resname": r.name,
                         "unido_al_anterior": bonded,
                         "atomos": {n: xyz[x.idx] for n, x in at.items()}})
    rev = geometry.check_residues(residues)
    bonds_idx = [(b.atom1.idx, b.atom2.idx) for b in st.bonds]
    overlaps, solvent_edge = [], []
    lipid_resnames = membrane.lipid_residues()
    from_lipids = across = 0
    heavy = [getattr(x, "atomic_number", 0) > 1 for x in st.atoms]
    xtal = {int(r) - 1 for r in crystal_waters or ()}
    split = split_overlaps(xyz, bonds_idx, heavy,
                           [a.residue.name for a in st.atoms],
                           _box_from_inpcrd(inpcrd)
                           if inpcrd and Path(inpcrd).is_file() else None,
                           held=[a.residue.idx in xtal for a in st.atoms])
    for i, j, d, edge, solvent in split:
        ai, aj = st.atoms[i], st.atoms[j]
        pair = (f"{tag(ai.residue)}@{ai.name}",
                f"{tag(aj.residue)}@{aj.name}", d)
        if solvent:
            solvent_edge.append(pair)
            continue
        across += edge
        # F234: a pair between two lipids is bilayer packing, not solute
        # geometry, and it sends you somewhere else
        if ai.residue.name in lipid_resnames and aj.residue.name in lipid_resnames:
            from_lipids += 1
        overlaps.append(pair)
    return {"d": rev["d"], "cis": rev["cis"], "estereo": rev["estereo"],
            "metilos": rev["metilos"], "peptide": rev["peptide"],
            "solapes": overlaps,
            "solapes_entre_lipidos": from_lipids,
            "solapes_por_el_borde": across,
            "solapes_solvente_borde": solvent_edge}


def split_overlaps(xyz, bonds_idx, heavy, resnames, box,
                   held=None) -> list[tuple]:
    """The overlapping pairs of `geometry.overlaps`, with the periodic images
    when the inpcrd has a box (F540): [(i, j, dist, across, solvent_only)].

    `across`: the pair overlaps only through a face of the cell (inside the
    cell, where tleap writes every molecule whole, the same two atoms are not
    an overlap). `solvent_only`: across, both atoms HEAVY and at or above
    `geometry.OVERLAP_CUTOFF` (so between 0.7 and 1.5 A), both bulk solvent
    (box water or salt ions, `resnames.BULK_SOLVENT`) and none held by a
    restraint (`held`, per atom: the kept crystal waters, whose O md-inputs
    restrains, F383). Those are reported, not judged. Measured on 18 truncated
    octahedra of tleap (F540): `solvateOct` leaves water O-O pairs through
    the faces (down to 1.394 A), and an unrestrained minimisation of the one
    with pairs below 1.5 A took them to 2.91 and 2.74 A (n = 1). Everything
    else (any pair below 0.7 A, solute through a face, anything inside the
    cell) is judged as before. Without a box (or a cell narrower than the
    cutoff) only the pairs inside the cell are looked at.
    """
    import numpy as np

    from .resnames import BULK_SOLVENT
    xyz = np.asarray(xyz, dtype=float)
    try:
        found = geometry.overlaps(xyz, bonds_idx, heavy=heavy, box=box)
    except ValueError as e:
        LOG.warning("validate: the box of the inpcrd (%s) does not allow the "
                    "minimum-image search (%s): only the overlaps inside the "
                    "cell are checked.", box, e)
        found = geometry.overlaps(xyz, bonds_idx, heavy=heavy)
    out = []
    for i, j, d in found:
        both_heavy = bool(heavy[i] and heavy[j])
        limit = (geometry.OVERLAP_CUTOFF_HEAVY if both_heavy
                 else geometry.OVERLAP_CUTOFF)
        inside = float(np.linalg.norm(xyz[i] - xyz[j]))
        edge = inside - d > 1e-3 and inside >= limit
        solvent = (edge and both_heavy and d >= geometry.OVERLAP_CUTOFF
                   and resnames[i] in BULK_SOLVENT
                   and resnames[j] in BULK_SOLVENT
                   and not (held is not None and (held[i] or held[j])))
        out.append((i, j, d, bool(edge), bool(solvent)))
    return out


def _missing_declared_bonds(ctx: Ctx, prmtop: Path, inpcrd: Path,
                            top: _Topology | None = None) -> list[str] | None:
    """F56: the bonds between residues (disulfides, metal sites) that tleap had
    to declare - are they in the prmtop?"""
    import json

    from . import bonds
    from .paths import legacy
    # enlaces_tleap.json in a work dir made before 2026-11-22
    f = legacy(ctx.paths.bonds_tleap_json)
    if not f.exists():
        return []
    try:
        resolved = json.loads(f.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if not resolved:
        return []
    st = top.structure() if top is not None else None
    missing = (None if top is not None and st is None
               else bonds.missing_in_topology(resolved, prmtop, inpcrd, st=st))
    if missing is None:
        LOG.warning("validate: without parmed the %d declared bond(s) between "
                    "residues cannot be confirmed.", len(resolved))
        return []
    if not missing:
        LOG.info("validate: the %d declared bond(s) between residues are in "
                 "the topology.", len(resolved))
    return missing


def _residue_labels(prmtop: Path) -> list[str]:
    """%FLAG RESIDUE_LABEL of the prmtop (format 20a4)."""
    return prmtop_io.residue_labels(prmtop)


#: mass (amu) of the repartitioned H, and the tolerance it is recognised with.
HMR_H_MASS = 3.024
HMR_TOL = 0.05

#: above this mass an H can no longer be a non-repartitioned H (1.008).
H_MASS_PLAIN = 1.1


def _masses(prmtop: Path) -> list[float]:
    """%FLAG MASS of the prmtop (format 5E16.8)."""
    return prmtop_io.masses(prmtop)


def check_hmr(prmtop: Path, expected: bool):
    """Confirms that the prmtop is (or is not) repartitioned.

    Running dt=4 fs on a non-repartitioned topology is unstable, and running
    2 fs on a repartitioned one breaks nothing but wastes half the time: in
    both cases it is better to know before launching 150 ns.

    Returns (repartitioned, n_repartitioned_h, total_mass).
    """
    masses = _masses(prmtop)
    if not masses:
        return None, 0, None
    repartitioned = sum(1 for m in masses
                        if abs(m - HMR_H_MASS) < HMR_TOL)
    # a repartitioned H weighs ~3.024; the H of the waters stay at 1.008
    present = repartitioned > 0
    if expected and not present:
        raise ValidationError(
            "[validate] HMR was declared but no atom of the prmtop weighs "
            f"{HMR_H_MASS} amu: the topology is NOT repartitioned and dt=0.004 "
            "is going to blow it up. Run 'tleap --hmr' again.")
    if present and not expected:
        LOG.warning("validate: the prmtop DOES have repartitioned masses (%d "
                    "atoms at ~%.3f amu) but --hmr was not declared. If you "
                    "are going to run with dt=0.002 you are wasting half the "
                    "sampling.", repartitioned, HMR_H_MASS)
    return present, repartitioned, round(sum(masses), 3)


def _natom_prmtop(prmtop: Path) -> int:
    return prmtop_io.natom(prmtop)


def _fixed_floats(line: str) -> list[str]:
    """The %12.7f fields of an inpcrd line (whitespace-split if the line is
    not in that format, as some tools write it)."""
    fields = [line[i:i + 12] for i in range(0, len(line.rstrip()), 12)]
    if all(f.strip() and len(f.split()) == 1 for f in fields):
        return [f for f in fields if f.strip()]
    return line.split()


def _box_from_inpcrd(inpcrd: Path) -> list[float] | None:
    """The 6 box numbers (a, b, c, alpha, beta, gamma) of the last line.

    The inpcrd only carries them if the system is solvated with periodic
    conditions; if they are not there, it returns None.

    F690: the box is there only if the file holds 6 numbers more than the
    3 x NATOM coordinates (6 x NATOM with velocities). Before, the last line
    was taken as the box whenever it had 6 numbers, which is ALSO the last
    coordinate line of a box-less inpcrd with an even NATOM.
    """
    lines = inpcrd.read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        natom = int(lines[1].split()[0])
    except (IndexError, ValueError):
        return None
    n_vals = sum(len(_fixed_floats(line)) for line in lines[2:])
    if n_vals not in (3 * natom + 6, 6 * natom + 6):
        return None
    for line in reversed(lines):
        if not line.strip():
            continue
        # the real format: 6 x %12.7f. Whitespace-separated is accepted too,
        # which is how some tools write it.
        try:
            vals = [float(line[i:i + 12]) for i in range(0, 72, 12)
                    if line[i:i + 12].strip()]
        except ValueError:
            vals = []
        if len(vals) != 6:
            try:
                vals = [float(x) for x in line.split()]
            except ValueError:
                return None
        return vals if len(vals) == 6 else None
    return None


def _cell_vectors(box: list[float]):
    """Vectors of the triclinic cell out of (a, b, c, alpha, beta, gamma).

    Amber writes the truncated octahedron as a triclinic cell with the three
    sides equal and the three angles at 109.4712206 degrees.
    """
    try:
        return geometry.cell_matrix(box[:6])
    except ValueError:
        return None


def min_image_gap(solute_pdb: Path, box: list[float],
                  cutoff: float | None = None) -> dict:
    """`min_image_gap_xyz` over the heavy atoms of a PDB. `cutoff` defaults to
    the one of a soluble MD (s11_mdinputs.DEFAULT_CUT). F672: `validate` no
    longer uses it on complex.pdb (not the simulated orientation)."""
    xyz = [(a.x, a.y, a.z) for a in pdbio.iter_atoms(solute_pdb)
           if a.element != "H" and not a.name.startswith("H")]
    if cutoff is None:
        from .s11_mdinputs import DEFAULT_CUT as cutoff
    return min_image_gap_xyz(xyz, box, cutoff)


def min_image_gap_xyz(xyz, box: list[float], cutoff: float) -> dict:
    """Minimum separation between the solute and its nearest periodic copy.

    For each lattice translation T (the 26 combinations of -1/0/+1 of the three
    cell vectors) the heavy atoms are projected onto the direction of T: the
    separation along that direction is |T| minus the width of the projected
    solute. The minimum over all the T is the distance of interest.

    It is exact for the convex hull of the solute, so it gives the real number
    instead of the spherical bound (2 x the largest radius), which for a
    protein of ~100 A in diameter in its normal box gave NEGATIVE values and
    warned every time.

    Returns {} if numpy or the box is missing.
    """
    try:
        import numpy as np
    except ImportError:                                   # pragma: no cover
        return {}
    xyz = np.asarray(xyz, dtype=float)
    if xyz.size == 0 or not box or len(box) < 6:
        return {}
    vecs = _cell_vectors(box)
    if vecs is None:
        return {}

    best, best_T = None, None
    for n1 in (-1, 0, 1):
        for n2 in (-1, 0, 1):
            for n3 in (-1, 0, 1):
                if n1 == n2 == n3 == 0:
                    continue
                T = n1 * vecs[0] + n2 * vecs[1] + n3 * vecs[2]
                norm = float(np.linalg.norm(T))
                proj = xyz @ (T / norm)
                gap = norm - float(proj.max() - proj.min())
                if best is None or gap < best:
                    best, best_T = gap, (n1, n2, n3)

    octahedron = abs(box[3] - 109.4712206) < 0.5
    return {"box": [round(v, 3) for v in box],
            "box_shape": "oct" if octahedron else "box",
            "min_image_gap": round(best, 2),
            "closest_image": list(best_T),
            "cutoff": cutoff,
            "ok": best >= cutoff}


def _natom_inpcrd(inpcrd: Path) -> int:
    with open(inpcrd, encoding="utf-8", errors="replace") as f:
        f.readline()               # title
        second = f.readline()
    return int(second.split()[0])


def _net_charge(prmtop: Path, top: _Topology | None = None) -> float:
    """Net charge of the system, in e.

    The same number that parmed's `netCharge` prints: that action is
    `sum(atom.charge for atom in parm.atoms)` (parmed 4.3.1,
    tools/actions.py) printed with '%.4f', and parmed's `atom.charge` is
    %FLAG CHARGE already divided by 18.2223. It is summed here over the
    Structure that validate already loaded (F354) and rounded to 4 decimals
    as that print did, so the |q| > 1e-3 criterion sees the same value.

    F353: it used to run `parmed -p {prmtop.name}` in a script with cwd =
    work, so with `--prmtop /other/path/SYS.prmtop` it measured whatever
    SYS.prmtop was in work. Fallback (no parmed, or the topology could not
    be read): sum of %FLAG CHARGE / 18.2223 of THIS prmtop."""
    top = top or _Topology(prmtop, None)
    st = top.structure()
    if st is None:
        LOG.warning("validate: parmed did not give the topology (%s); the net "
                    "charge is the sum of CHARGE of the prmtop / 18.2223.",
                    top.error)
    else:
        try:
            return float(f"{sum(a.charge for a in st.atoms):.4f}")
        except (AttributeError, TypeError) as e:
            LOG.warning("validate: parmed gave no charges (%s); using the sum "
                        "of CHARGE of the prmtop.", e)
    return _charge_from_prmtop(prmtop)


def _charge_from_prmtop(prmtop: Path) -> float:
    return prmtop_io.net_charge(prmtop)


def _expected_cofactor_copies(ctx: Ctx):
    cj = ctx.paths.cof_chains_json()
    if cj.exists():
        return len(json.loads(cj.read_text()))
    st = ctx.state.data.get("stages", {}).get("separate", {})
    ch = st.get("extra", {}).get("cofactor_chains")
    return len(ch) if ch else None


# --------------------------------------------------------------------------- #
# F75: heavy-atom composition of the ligand (prmtop vs SMILES)
# --------------------------------------------------------------------------- #
_SYMBOL = {5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 14: "Si", 15: "P", 16: "S",
            17: "Cl", 34: "Se", 35: "Br", 53: "I"}


def _symbol(z: int) -> str:
    return _SYMBOL.get(z, f"Z{z}")


def residue_heavy(prmtop: Path, resname: str) -> dict[str, int] | None:
    """Heavy atoms (Z > 1) of the FIRST copy of the residue `resname`, by
    element. None if the residue is not there or the prmtop does not carry
    ATOMIC_NUMBER."""
    labels = prmtop_io.residue_labels(prmtop)
    pointers = prmtop_io.residue_pointers(prmtop)
    z = [int(x) for x in prmtop_io.field(prmtop, "ATOMIC_NUMBER")]
    if resname not in labels or not z:
        return None
    i = labels.index(resname)
    start = pointers[i] - 1
    end = pointers[i + 1] - 1 if i + 1 < len(pointers) else len(z)
    out: dict[str, int] = {}
    for zi in z[start:end]:
        if zi > 1:
            out[_symbol(zi)] = out.get(_symbol(zi), 0) + 1
    return out


def smiles_heavy(smiles: str) -> dict[str, int] | None:
    """Heavy atoms of the SMILES by element (the protonation does not change
    them). None if there is no RDKit or the SMILES cannot be read."""
    try:
        from rdkit import Chem
    except ImportError:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    out: dict[str, int] = {}
    for at in mol.GetAtoms():
        if at.GetAtomicNum() > 1:
            sym = _symbol(at.GetAtomicNum())
            out[sym] = out.get(sym, 0) + 1
    return out


def heavy_difference(expected: dict[str, int], real: dict[str, int]) -> str | None:
    """Text with what is missing or in excess in `real` with respect to
    `expected`; None if they match."""
    parts = []
    for el in sorted(set(expected) | set(real)):
        d = real.get(el, 0) - expected.get(el, 0)
        if d < 0:
            parts.append(f"{-d} {el} missing")
        elif d > 0:
            parts.append(f"{d} {el} too many")
    return "; ".join(parts) or None
