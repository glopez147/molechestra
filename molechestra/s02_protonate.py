"""Stage 2 - Protonation at physiological pH and AMBER naming (spec §5.2).

  pdb2pqr30 --ff=AMBER --titration-state-method=propka --with-ph=7.4 \
            --keep-chain --pdb-output protein_H.pdb  protein_raw.pdb  protein.pqr

pdb2pqr with --ff=AMBER leaves the standard names (HIS/ASP/GLU/LYS/CYS) and
encodes the state ONLY through the H it places. They have to be RENAMED to the
AMBER naming with logic of our own (pdb2pqr does NOT do it). Verified rules
(spec §5.2 / §8.1):

  HIS: only HD1 -> HID ; only HE2 -> HIE ; both -> HIP
  ASP: has HD2/HD1 (protonated carboxyl) -> ASH
  GLU: has HE2/HE1 (protonated carboxyl) -> GLH
  LYS: the NZ has < 3 HZ* hydrogens -> LYN
  CYS: SG-SG < 2.5 A (disulfide) -> CYX ; without HG and not a bridge -> CYM

Outputs: '_amber_H.pdb' (with H, renamed; the docking receptor) and
'_amber.pdb' (heavy atoms only, renamed; for tleap, which rebuilds the H).

The reassignments (chain resid: STD -> AMBER) and the detected disulfides are
recorded in the log.

ALL OF THIS IS THE DEFAULT, AND ALL OF IT CAN BE CHANGED (the defaults are the
ones above, which is what was used in 5G6R and 3ZDN):
  --ph 7.4                pH PROPKA titrates at
  --titration propka|none PROPKA (default) or no pKa calculation at all:
                          pdb2pqr leaves the standard states of the residue
  --res-state ...         force residues by hand, any of the titratable ones:
                          'A:45=HIP,A:200=ASH,B:12=LYN,A:88=CYM'. It wins over
                          PROPKA and over the rules below. --his-override is the
                          old name, only for His, and it still works
  --his-default HIE|HID|HIP  what a His falls back to when pdb2pqr does not
                          leave a clear ring H (default HIE)
  --ss-cutoff 2.5         SG-SG distance (A) that counts as a disulfide bridge
  --review-his            review the His by hand (needs a terminal)
  --pdb2pqr-extra "..."   pass raw flags to pdb2pqr30 (escape hatch)
"""

from __future__ import annotations

import logging
import math
import re
from collections import OrderedDict
from pathlib import Path

from . import bonds, inputs, pdbio
from .context import Ctx
from .defaults import value
from .errors import StageError
from .preflight import check_files, has_content
from .shell import run

LOG = logging.getLogger("molechestra")

#: pH of the protocol (PROJECT.md §2): protonate, ligprep, recprep, param and
#: methods use it. A single source (F106).
DEFAULT_PH = value("ph")       # molechestra/defaults.py (F370)


def ph_of(args) -> float:
    """The --ph that was asked for, or DEFAULT_PH. An explicit 0 is a pH, not
    "nothing"."""
    ph = getattr(args, "ph", None)
    return DEFAULT_PH if ph is None else float(ph)

SS_CUTOFF = 2.5  # A, SG-SG distance for a disulfide bridge (default)

#: alternative states AMBER (ff14SB/ff19SB) has for each titratable residue. It
#: is the list --res-state is validated against: asking for a name tleap does
#: not know breaks the 'tleap' stage 7 steps later, not here.
VALID_STATES: dict[str, tuple[str, ...]] = {
    "HIS": ("HID", "HIE", "HIP"),
    "HID": ("HID", "HIE", "HIP"),
    "HIE": ("HID", "HIE", "HIP"),
    "HIP": ("HID", "HIE", "HIP"),
    "ASP": ("ASP", "ASH"),
    "ASH": ("ASP", "ASH"),
    "GLU": ("GLU", "GLH"),
    "GLH": ("GLU", "GLH"),
    "LYS": ("LYS", "LYN"),
    "LYN": ("LYS", "LYN"),
    "CYS": ("CYS", "CYM", "CYX"),
    "CYM": ("CYS", "CYM", "CYX"),
    "CYX": ("CYS", "CYM", "CYX"),
}

#: the modified residues with an AmberTools library also have states
#: (di- or monoanionic phosphoserine, etc.). See modres.py.
from .modres import AMBER_STATES as _MODRES_STATES

VALID_STATES.update(_MODRES_STATES)

#: every state name that can be asked for through --res-state
ALL_STATES = sorted({e for v in VALID_STATES.values() for e in v})


def _resid_key(atom):
    """(chain, resseq), or (chain, resseq, icode) if there is an insertion code.

    F57 (2026-09-30): without the icode, 52 and 52A (Kabat numbering in
    antibodies, chymotrypsin numbering in the serine proteases) were ONE residue
    and were renamed together. The 2-element form is kept for the normal case:
    that way neither the --res-state nor what is left in state.json changes."""
    ic = (atom.icode or "").strip()
    return (atom.chain, atom.resseq, ic) if ic else (atom.chain, atom.resseq)


def _num(key) -> str:
    """'52' or '52A'."""
    return f"{key[1]}{key[2] if len(key) > 2 else ''}"


def _label(key) -> str:
    """'A52' or 'A52A'."""
    return f"{key[0]}{_num(key)}"


def protonate(ctx: Ctx) -> None:
    a = ctx.args
    p = ctx.paths
    protein_in = Path(a.protein) if getattr(a, "protein", None) else p.protein_raw
    check_files([(protein_in, "raw protein (output of 'separate')")])
    # F232: with --protein the protein pdb2pqr protonates came from a path
    # outside and nothing was left of it (not even the path: it was not in
    # STAGE_ARGS). It is copied byte for byte to the work dir and the stage
    # works against the copy. Without --protein, protein_raw.pdb already is in
    # the work dir and there is nothing to persist.
    protein_original = None
    if getattr(a, "protein", None):
        protein_original = protein_in.name
        protein_in = inputs.persist(
            p.work, protein_in, inputs.PROTEIN_STEM, stage="protonate",
            what="the raw protein (--protein) that goes into pdb2pqr")

    ph = ph_of(a)
    titration = (getattr(a, "titration", None) or "propka").lower()
    if titration not in ("propka", "none"):
        raise StageError(
            f"[protonate] --titration '{titration}' does not exist. Use "
            "'propka' (default: it computes a pKa per residue) or 'none' "
            "(standard states).")
    protein_H = ctx.work / "protein_H_pdb2pqr.pdb"

    # pdb2pqr does not know the ACE/NME/NH2 caps: they go outside and come back
    # afterwards (F117)
    caps, pdb2pqr_input = _split_caps(protein_in,
                                      ctx.work / "protein_no_caps.pdb")

    cmd = _pdb2pqr_executable(pdb2pqr_input) + ["--ff=AMBER"]
    if titration == "propka":
        cmd += ["--titration-state-method=propka", f"--with-ph={ph}"]
    else:
        LOG.warning("protonate: --titration none -> pKa are NOT computed. "
                    "pdb2pqr leaves the standard state of each residue and the "
                    "--ph %.1f is ignored. The His all fall to --his-default.",
                    ph)
    cmd += ["--keep-chain", "--pdb-output", str(protein_H)]
    extra = getattr(a, "pdb2pqr_extra", None)
    if extra:
        import shlex
        extra_flags = shlex.split(str(extra))
        LOG.info("protonate: extra flags for pdb2pqr -> %s",
                 " ".join(extra_flags))
        cmd += extra_flags
    cmd += [str(pdb2pqr_input), str(p.protein_pqr)]

    try:
        run(cmd, stage="protonate", tag="pdb2pqr")
    except StageError as e:
        raise _explain_pdb2pqr_failure(e, pdb2pqr_input) from e

    if not has_content(protein_H):
        raise StageError("[protonate] pdb2pqr did not generate the PDB with H "
                         f"({protein_H}).")

    # --- load the atoms grouped by residue (preserving the order) ---
    atoms = list(pdbio.iter_atoms(protein_H))
    residues: OrderedDict[tuple, list] = OrderedDict()
    for at in atoms:
        residues.setdefault(_resid_key(at), []).append(at)
    residues = _restore_caps(residues, caps, protein_in)

    # --- detect disulfides (SG-SG < --ss-cutoff) ---
    ss_cutoff = (getattr(a, "ss_cutoff", None)
                 if getattr(a, "ss_cutoff", None) is not None else SS_CUTOFF)
    sg = [at for at in atoms if at.resname == "CYS" and at.name == "SG"]
    disulfides = set()   # set of _resid_key
    ss_pairs = []
    for i in range(len(sg)):
        for j in range(i + 1, len(sg)):
            d = _dist(sg[i], sg[j])
            if d < ss_cutoff:
                disulfides.add(_resid_key(sg[i]))
                disulfides.add(_resid_key(sg[j]))
                ss_pairs.append((sg[i], sg[j], d))
    for x, y, d in ss_pairs:
        LOG.info("protonate: disulfide %s - %s  (SG-SG %.2f A)",
                 _label(_resid_key(x)), _label(_resid_key(y)), d)

    # --- overrides by hand: --res-state (any titratable one) and the old
    #     --his-override (His only). They are merged; if both touch the same
    #     residue --res-state wins, which is the general one. ---
    override = _parse_res_state(getattr(a, "his_override", None), his_only=True)
    override.update(_parse_res_state(getattr(a, "res_state", None)))

    # bonded metal sites: the state of the ones that coordinate is fixed by the
    # site (Cys through SG -> CYM, His through ND1 -> HIE, through NE2 -> HID).
    # It wins over PROPKA and over a --res-state (an H on the coordinating N is
    # impossible).
    from . import metalsites
    sites = metalsites.load(p.metal_sites_json)
    coordinate = metalsites.protein_renames(sites)
    for key, lig in coordinate.items():
        if key not in residues:
            raise StageError(
                f"[protonate] the residue {_label(key)} coordinates a metal "
                f"({lig['unidad']}) but pdb2pqr did not return it.")
        forced = metalsites.CLASS_STATE.get(lig["clase"])
        if forced is None:
            continue              # backbone O, Ser/Thr/Tyr...: not touched
        if key in override and override[key] != forced:
            LOG.warning("protonate: --res-state %s=%s is IGNORED: the residue "
                        "coordinates a metal and has to be %s.", _label(key),
                        override[key], forced)
        override[key] = forced
    # non-bonded crystal ions (--keep-ions, F114): the coordinating atom cannot
    # carry an H either, even though the metal goes through the 12-6 model.
    free_ions = _free_ions_coordinated(p.ions_pdb, protein_in)
    _force_free_ions(free_ions, override, residues, coordinate)
    his_default = (getattr(a, "his_default", None) or "HIE").upper()
    if his_default not in ("HID", "HIE", "HIP"):
        raise StageError(f"[protonate] --his-default '{his_default}' is "
                         "invalid: use HID, HIE or HIP.")

    # --- apply the renaming rules ---
    reassignments = []
    forced_list = []
    from . import modres as _modres
    for key, res_atoms in residues.items():
        std = res_atoms[0].resname
        names = {at.name for at in res_atoms}
        new = _amber_name(std, names, key, disulfides, override, his_default)
        if new and new != std:
            if std in _modres.AMBER_STATES:
                _modres.change_state(res_atoms, new)   # renames atoms
            else:
                for at in res_atoms:
                    at.resname = new
            reassignments.append((key, std, new))
        if key in override:
            forced_list.append((key, std, override[key]))

    # --- warn about overrides that were not applied (a residue that does not
    #     exist or a name that does not match the residue): an easy and silent
    #     typo ---
    _check_overrides(override, residues)

    if getattr(a, "review_his", False):
        _review_his_interactive(residues, reassignments)

    for key, std, new in reassignments:
        LOG.info("protonate: %s %-5s %s -> %s", key[0], _num(key), std, new)
    LOG.info("protonate: %d state reassignments, %d disulfides",
             len(reassignments), len(ss_pairs))

    # --- modified residues: pdb2pqr lets them through WITHOUT H. They are put
    #     in here only for the docking receptor (tleap rebuilds them from the
    #     .lib for the MD). ---
    extra_h, modres_final = _modres_docking_h(ctx, residues)

    # --- the ones that coordinate: crystal geometry and no H on the
    #     coordinating atom, BEFORE the PDB with H (it is the docking receptor;
    #     F114) ---
    _no_terminals(coordinate, residues)
    _restore_crystal_geometry({**free_ions, **coordinate}, residues,
                                   protein_in)
    _no_h_on_coordinating({**free_ions, **coordinate}, residues)

    # --- write the outputs (with H and heavy atoms only) ---
    all_atoms = []
    for key, res in residues.items():
        all_atoms.extend(res)
        all_atoms.extend(extra_h.get(key, []))
    pdbio.write_pdb(p.protein_amber_H, all_atoms)
    # the PDB with H (the docking receptor) keeps the standard names; the heavy
    # one, which is the one that goes to tleap, gets the unit of the metal site
    for key, lig in coordinate.items():
        if not lig.get("unidad"):
            continue              # MCPB site: 'param' decides the unit
        for at in residues[key]:
            at.resname = lig["unidad"]
        LOG.info("protonate: %s %s -> %s (it coordinates the metal through %s)",
                 _label(key), metalsites.CLASS_STATE.get(lig["clase"], "?"),
                 lig["unidad"], lig["atom"])
    bonds.replace_type(p.bonds_json, "metal",
                            metalsites.bonds_of(sites))
    heavy = [at for at in all_atoms if not _is_hydrogen(at)]
    pdbio.write_pdb(p.protein_amber, heavy)
    LOG.info("protonate: %s (with H, %d atoms), %s (heavy, %d atoms)",
             p.protein_amber_H.name, len(all_atoms),
             p.protein_amber.name, len(heavy))

    # F56: the disulfide has to be DECLARED in tleap (loadpdb does not deduce
    # it). It is recorded with the FINAL name of the residue: if a --res-state
    # took one of the two out of CYX, there is no bridge to declare (and it
    # warns).
    bridges = []
    for x, y, d in ss_pairs:
        if x.resname == "CYX" and y.resname == "CYX":
            bridges.append({"a": bonds.endpoint(x), "b": bonds.endpoint(y),
                            "dist": round(d, 3)})
        else:
            LOG.warning("protonate: %s%d (%s) and %s%d (%s) are %.2f A apart "
                        "but they did not both end up as CYX (--res-state): "
                        "the disulfide bridge is NOT declared.", x.chain,
                        x.resseq, x.resname, y.chain, y.resseq, y.resname, d)
    bonds.replace_type(p.bonds_json, "disulfuro", bridges)

    ctx.state.record("protonate",
                     inputs=[protein_in] + ([p.ions_pdb] if free_ions else []),
                     outputs=[p.protein_amber, p.protein_amber_H, p.protein_pqr],
                     extra={"ph": ph, "titration": titration,
                            "protein_copy": (protein_in.name
                                             if protein_original else None),
                            "protein_original": protein_original,
                            "his_default": his_default,
                            "ss_cutoff": ss_cutoff,
                            "forced": [f"{_label(k)}:{o}->{n}"
                                       for k, o, n in forced_list],
                            "reassignments": [f"{_label(k)}:{o}->{n}"
                                              for k, o, n in reassignments],
                            "disulfides": [f"{_label(_resid_key(x))}-"
                                           f"{_label(_resid_key(y))}"
                                           for x, y, _ in ss_pairs],
                            # F170: which prolines were protonated through the
                            # wrapper (an empty list = pdb2pqr ran as it is)
                            "nterm_pro_patch": _chain_opening_prolines(
                                pdb2pqr_input, without_cd=True),
                            "modified_residues": modres_final})


_TOO_FEW = re.compile(r"Too few atoms present to reconstruct or cap "
                      r"residue (\S+ \S+ \S+)")


def _explain_pdb2pqr_failure(err: StageError,
                            pdb2pqr_input: Path | None = None) -> StageError:
    """F143: the 'Too few atoms present' of pdb2pqr is a residue with a
    mutilated backbone. 'separate' already takes out the ones at the ends; if
    one gets here it is one in the middle (or next to a gap) and taking it out
    opens a gap: the user decides. `pdb2pqr_input` is the PDB pdb2pqr saw (to
    name the residue of F170)."""
    m = _TOO_FEW.search(str(err))
    if not m:
        if "Traceback" in str(err) and "rebuild_tetrahedral" in str(err):
            return _explain_n_terminal_proline(err, pdb2pqr_input)
        return _explain_pka_traceback(err)
    return StageError(
        f"{err}\n\n  WHAT HAPPENED: the residue {m.group(1)} has an incomplete "
        "backbone (N/CA/C atoms are missing) and pdb2pqr cannot rebuild it. It "
        "is not a chain gap: the residue is in the structure, but mutilated. "
        "'separate' takes the chain ends out on its own; this one is in the "
        "middle (or next to a gap).\n"
        "  WHAT TO DO: delete that residue from the input structure and run "
        "again; a gap of 1 residue is left, which is decided with --on-gaps "
        "(model = rebuild it with PDBFixer, ter = cut the chain there). Another "
        "option: complete it with an external modeller.")


#: marks of a Python traceback going through the computation or the application
#: of the pKa (pdb2pqr 3.6.1: main.run_propka -> Biomolecule.apply_pka_values)
_PKA_TRACEBACK = re.compile(r"apply_pka_values|run_propka|propka[/\\.]")


def _pdb2pqr_interpreter() -> str:
    """The Python that runs `pdb2pqr30`, read from its shebang (F170).

    The wrapper has to import pdb2pqr, and pdb2pqr may live in an environment
    other than the one running molechestra. If it cannot be found out, the current
    interpreter is used and the wrapper warns if it does not find it."""
    from .shell import python_of
    return python_of("pdb2pqr30")


def _pdb2pqr_executable(pdb2pqr_input: Path | None) -> list[str]:
    """How to invoke pdb2pqr for this input (F170).

    The normal thing is the `pdb2pqr30` binary. Only if some chain starts at a
    PRO that is MISSING the CD does it go through `pdb2pqr_worker.py`: that is
    the only case that breaks (with the CD present pdb2pqr chooses well and
    there is nothing to correct, so neither the code path is changed nor
    anything is said). The wrapper leaves the SAME NPRO unit (2 H on the N of
    the ring, +1) that pdb2pqr produces when the PRO is complete."""
    pros = _chain_opening_prolines(pdb2pqr_input, without_cd=True)
    if not pros:
        return ["pdb2pqr30"]
    worker = Path(__file__).with_name("pdb2pqr_worker.py")
    LOG.info("protonate: %s open(s) a chain WITHOUT the CD of the ring; that "
             "way pdb2pqr 3.6.1 counts a single heavy atom on the N, chooses "
             "the 3 H terminus and blows up when adding them. It is run through "
             "%s, which leaves the NPRO unit (2 H on the N, charge +1): the "
             "same one pdb2pqr gives with the complete PRO and the one tleap "
             "builds with ff14SB.", ", ".join(pros), worker.name)
    return [_pdb2pqr_interpreter(), "-I", str(worker)]


def _chain_opening_prolines(pdb2pqr_input: Path | None,
                               without_cd: bool = False) -> list[str]:
    """'PRO A33' for each chain whose first residue is a PRO (F170).

    With `without_cd=True`, only the ones that BESIDES do not carry the CD of the
    ring, which are the only ones that make pdb2pqr fail (with the CD it
    chooses the patch well)."""
    if pdb2pqr_input is None or not Path(pdb2pqr_input).is_file():
        return []
    first: dict[str, tuple] = {}
    atoms: dict[tuple, set] = {}
    for at in pdbio.iter_atoms(pdb2pqr_input):
        if at.chain not in first:
            first[at.chain] = (at.resname.strip().upper(), _resid_key(at))
        key = first[at.chain][1]
        if _resid_key(at) == key:
            atoms.setdefault(key, set()).add(at.name.strip().upper())
    out = []
    for name, key in first.values():
        if name != "PRO":
            continue
        if without_cd and "CD" in atoms.get(key, set()):
            continue
        out.append(f"PRO {_label(key)}")
    return out


def _explain_n_terminal_proline(err: StageError,
                                pdb2pqr_input: Path | None) -> StageError:
    """F170 ([REPRO] with pdb2pqr 3.6.1): `assign_termini` chooses the
    N-terminal patch by counting the HEAVY neighbours of the N. In a PRO the N
    always has two (CA, CD), but if the CD is not in the file -an incomplete
    side chain in the crystal, like the PRO 33 of 1UOU (REMARK 470)- only one is
    counted, it falls into NTERM (3 H) and blows up when placing them, after
    add_hydrogens had rebuilt the CD. It does not depend on PROPKA: it fails the
    same without titration. molechestra already works around this with
    `pdb2pqr_worker.py`; if the traceback gets this far, the way round was not
    enough (e.g. a PRO without a CD opening a segment split by an internal OXT,
    which `_chain_opening_prolines` does not see)."""
    txt = str(err)
    pros = _chain_opening_prolines(pdb2pqr_input)
    if pros:
        who = (f"the chain starts at {', '.join(pros)}, and pdb2pqr (3.6.1) "
               "gives the 3 H N-terminal patch to a proline that is missing "
               "the CD")
    else:
        who = ("no PRO was found at the beginning of a chain (the verified "
               "cause of this traceback), so molechestra does not know which "
               "residue triggers it")
    return StageError(
        f"{txt}\n\n  WHAT HAPPENED: pdb2pqr failed internally while adding "
        f"hydrogens (rebuild_tetrahedral); {who}. It is a defect of pdb2pqr, "
        "not of the structure: it chooses the patch BEFORE rebuilding the "
        "missing heavy atoms, and afterwards it is left with 3 H on a ring N. "
        "It does not depend on the pKa: --titration none fails the same. molechestra "
        "works around the normal case by going through pdb2pqr_worker.py (it "
        "leaves the NPRO unit, 2 H and charge +1); if you see this, the way "
        "round was not enough.\n"
        "  WHAT TO DO: choose deliberately, because it changes the end of the "
        "chain: (1) complete that PRO (the CG and the CD) with an external "
        "modeller, or the previous residues if they are missing (see SEQRES), "
        "so that pdb2pqr sees it whole; (2) take that PRO out of the input, and "
        "the chain then starts at the next residue. If the PRO had an ACE cap, "
        "molechestra takes it out before pdb2pqr and the problem is the same. To see "
        "the residue: --pdb2pqr-extra \"--log-level DEBUG\" ('PATCH INFO ... "
        "NTERM' lines).")


def _explain_pka_traceback(err: StageError) -> StageError:
    """An internal Python exception of pdb2pqr/PROPKA while computing or
    applying the pKa. The cause is not something of the structure molechestra can
    name; that is said, along with the way out that exists. (F170 was written
    thinking 1UOU fell here; the real traceback turned out to be another one:
    _explain_n_terminal_proline.)"""
    txt = str(err)
    if "Traceback" not in txt or not _PKA_TRACEBACK.search(txt):
        return err
    return StageError(
        f"{txt}\n\n  WHAT HAPPENED: pdb2pqr failed internally (a Python "
        "exception, not an error about the structure) while computing or "
        "applying the PROPKA pKa. molechestra does not know which part of the "
        "structure triggers it.\n"
        "  WHAT TO DO: (1) repeat with --pdb2pqr-extra \"--log-level DEBUG\" "
        "to see which residue it stops at and fix the input; (2) if that is "
        "not possible, --titration none (without PROPKA: standard states, the "
        "His fall to --his-default) and fix the titratable residues of the site "
        "that matter with --res-state (e.g. 'A:57=HIP,A:102=ASH'). That CHANGES "
        "the protonation with respect to the default: decide it deliberately.")


def _restore_crystal_geometry(coordinating: dict, residues,
                                   protein_in: Path) -> None:
    """Crystal coordinates for the heavy atoms of the residues that coordinate.

    pdb2pqr optimises the hydrogen bond network by TURNING His rings (and
    amides): it swaps ND1<->CD2 and CE1<->NE2. It runs without the metal, so it
    may turn exactly the His that coordinates it. Measured in 3KS3: His94 came
    out turned and the CE1 ended up 2.01 A from the Zn (and its H 1.15 A)
    instead of the NE2. The coordinating name was decided over the crystal:
    those coordinates are put back."""
    if not coordinating:
        return
    crystal: dict[tuple, dict] = {}
    for at in pdbio.iter_atoms(protein_in):
        crystal.setdefault(_resid_key(at), {})[at.name] = at
    for key in coordinating:
        ref = crystal.get(key, {})
        moved = 0.0
        for at in residues[key]:
            if _is_hydrogen(at) or at.name not in ref:
                continue
            r = ref[at.name]
            moved = max(moved, _dist(at, r))
            at.x, at.y, at.z = r.x, r.y, r.z
        if moved > 0.5:
            LOG.warning("protonate: pdb2pqr had moved %s by up to %.2f A (ring "
                        "turn): it coordinates a metal, the crystal geometry "
                        "is put back.", _label(key), moved)
            # the turn swaps ND1<->CD2 and CE1<->NE2: each H was left attached
            # to the atom that now has the other name (F114)
            swap = {"HD1": "HD2", "HD2": "HD1", "HE1": "HE2", "HE2": "HE1"}
            for at in residues[key]:
                if _is_hydrogen(at) and at.name in swap:
                    at.name = swap[at.name]


#: H hanging off each atom that can coordinate (pdb2pqr/AMBER names)
DONOR_H = {"SG": "HG", "ND1": "HD1", "NE2": "HE2"}


def _no_h_on_coordinating(coordinating: dict, residues) -> None:
    """Takes the H off the atom that coordinates the metal (F114). tleap
    rebuilds the H from the name of the residue, but the PDB with H is the
    docking receptor and there, for instance, the HD1 of His117 of 4AZU stayed
    1.17 A from the Cu."""
    for key, lig in coordinating.items():
        h = DONOR_H.get(lig.get("atom"))
        if not h or key not in residues:
            continue
        before = len(residues[key])
        residues[key][:] = [at for at in residues[key]
                            if not (_is_hydrogen(at) and at.name == h)]
        if len(residues[key]) < before:
            LOG.info("protonate: %s without %s (%s %s)", _label(key), h,
                     "thioether of the heme c through" if lig.get("clase")
                     == "T" else "it coordinates the metal through",
                     lig["atom"])
        names = {at.name for at in residues[key]}
        if lig.get("atom") == "ND1" and "HE2" not in names:
            LOG.warning("protonate: %s coordinates through ND1 (HIE) but the "
                        "docking receptor does not carry HE2; the MD is not "
                        "affected (tleap puts the H in).", _label(key))


def _split_caps(protein_in: Path, dest: Path):
    """Takes the caps of the ends (ACE/NME/NH2) out before pdb2pqr, which does
    not know them: it parses them as a new residue and aborts over a non-integer
    charge (2ZTA, 1HRC, 1PRW; F117). Returns ({key: heavy atoms}, the input for
    pdb2pqr); without caps, the input is the original file."""
    from .modres import AMBER_CAPS
    caps: OrderedDict = OrderedDict()
    rest = []
    for at in pdbio.iter_atoms(protein_in):
        if at.resname.strip().upper() in AMBER_CAPS:
            if not _is_hydrogen(at):
                caps.setdefault(_resid_key(at), []).append(at)
        else:
            rest.append(at)
    if not caps:
        return {}, protein_in
    pdbio.write_pdb(dest, rest)
    LOG.info("protonate: the caps %s go outside pdb2pqr (ff14SB carries them)",
             ", ".join(f"{a[0].resname} {_label(k)}" for k, a in caps.items()))
    LOG.warning("protonate: PROPKA computes the pKa WITHOUT the caps, that is, "
                "with NH3+/COO- ends the system does not have: the titratable "
                "residues near a capped end may come out shifted. Check them "
                "or fix them with --res-state.")
    return caps, dest


def _restore_caps(residues, caps: dict, protein_in: Path):
    """Puts the caps back in their place in the chain, heavy atoms only (tleap
    puts the H in) and with the name of the ff14SB unit (NH2 -> NHE)."""
    if not caps:
        return residues
    from .modres import AMBER_CAPS
    for ats in caps.values():
        for at in ats:
            at.resname = AMBER_CAPS[at.resname.strip().upper()]
    order = list(OrderedDict.fromkeys(_resid_key(at)
                                      for at in pdbio.iter_atoms(protein_in)))
    new: OrderedDict = OrderedDict()
    for key in order:
        if key in caps:
            new[key] = caps[key]
        elif key in residues:
            new[key] = residues[key]
    for key, ats in residues.items():        # what pdb2pqr added, at the end
        new.setdefault(key, ats)
    # pdb2pqr saw ends where there are caps: the residue following an N cap is
    # not N-terminal (out with H2/H3) and the one preceding a C cap does not
    # carry OXT (tleap aborts with an internal OXT)
    keys = list(new)
    for i, key in enumerate(keys):
        if key not in caps:
            continue
        n_term = caps[key][0].resname == "ACE"
        j = i + 1 if n_term else i - 1
        if not 0 <= j < len(keys) or keys[j][0] != key[0] or keys[j] in caps:
            continue
        if n_term:
            # a normal residue keeps the H of the amide; a PROLINE has none:
            # its ring N already has CA, CD and the C of the cap, so the H
            # pdb2pqr put on it as N-terminal leaves it pentavalent (scientific
            # review of F170)
            is_pro = new[keys[j]][0].resname.strip().upper() == "PRO"
            out = {"H", "H2", "H3"} if is_pro else {"H2", "H3"}
        else:
            out = {"OXT", "HXT"}
        new[keys[j]] = [a for a in new[keys[j]] if a.name not in out]
    return new


#: closed-shell, hard ions that prefer O: an N of a His or an S of a Cys in
#: their first shell is more likely an assignment error of the crystal than a
#: real coordination; nothing is forced because of them (review of F114)
ALKALI = frozenset({"LI", "NA", "K"})


def _free_ions_coordinated(ions_pdb: Path, protein_in: Path) -> dict:
    """Residues that coordinate a crystal metal ion going NON-bonded
    (ions_xtal.pdb, --keep-ions): {key: {clase, estado, atom, metal, dist}}.

    It is decided over the crystal (pdb2pqr runs without the metal and may turn
    the ring of the His). First shell = the same cutoff per METAL and per donor
    element as the generic MCPB site (``metalsites.generic_cutoff``,
    Harding 2006 + MESPEUS 2024), only with the metals of
    ``metalsites.MCPB_METALS`` (an anion such as Cl- deprotonates nothing) and
    only the classes with a fixed state (``metalsites.CLASS_STATE``: Cys
    through SG -> CYM, His through ND1 -> HIE, through NE2 -> HID, Asp/Glu). A metal without a published cutoff aborts if
    it has any donor nearby (``metalsites.ion_cutoff``)."""
    from . import metalsites as ms
    if not has_content(ions_pdb):
        return {}
    ions = [i for i in pdbio.iter_atoms(ions_pdb)
            if ms._elem(i) in ms.MCPB_METALS]
    donors = [a for a in pdbio.iter_atoms(protein_in)
              if ms._generic_class(a) in ms.CLASS_STATE]
    cutoffs = [ms.ion_cutoff(i, donors, "protonate") for i in ions]
    out: dict = {}
    doubtful: list[str] = []
    for at in donors:
        e = ms._elem(at)
        cls = ms._generic_class(at)
        for ion, cutoff in zip(ions, cutoffs):
            if cutoff is None or e not in cutoff:
                continue
            d = ms._d(at, ion)
            if d > cutoff[e]:
                # F189: a little beyond the first-shell cutoff nothing is
                # forced, but neither is it dropped silently: the long axial of
                # a Jahn-Teller Cu2+ falls there. F190: the window is
                # `ms.warning_window` because with a cutoff larger than the
                # cut_off of MCPB.py (Cd-S 2.9) the old band was empty
                if d <= ms.warning_window(cutoff[e]):
                    doubtful.append(f"{_label(_resid_key(at))} {at.name} "
                                    f"{d:.2f} A from a {ion.resname}")
                continue
            key = _resid_key(at)
            if ms._elem(ion) in ALKALI:
                # the warning is about the N/S: an O of a carboxylate on a
                # Na+/K+ is the normal thing (Harding, Table 1), not a doubtful
                # assignment
                if e in ("N", "S"):
                    LOG.warning(
                        "protonate: %s %s is %.2f A from a %s of the crystal: "
                        "its state is NOT forced (an alkali coordinating an N/S "
                        "is usually a doubtful assignment: water or a buffer "
                        "ion). If it is real, fix it with --res-state.",
                        _label(key), at.name, d, ion.resname)
                continue
            previous = out.get(key)
            if previous and previous["estado"] != ms.CLASS_STATE[cls]:
                raise StageError(
                    f"[protonate] {_label(key)} coordinates metals through "
                    f"{previous['atom']} and through {at.name}: no standard "
                    "state leaves both without an H. That residue has to be "
                    "prepared by hand.")
            out[key] = {"clase": cls, "estado": ms.CLASS_STATE[cls],
                        "atom": at.name, "metal": ion.resname, "dist": round(d, 2)}
    if doubtful:
        LOG.warning(
            "protonate: these are OUTSIDE the first shell of the ion "
            "(published cutoffs, Harding 2006 / MESPEUS 2024) but inside the "
            "window that gets warned about (the cut_off of MCPB.py, %.1f A, or "
            "the cutoff of the metal + %.1f A), "
            "so their state is NOT fixed: %s. If any of them really does "
            "coordinate (e.g. the long axial of a Jahn-Teller Cu2+), fix it "
            "with --res-state.", ms.CUTOFF_MCPB, ms.OUTLIER_MARGIN,
            "; ".join(doubtful))
    return out


def _force_free_ions(free: dict, override: dict, residues,
                         bonded: dict) -> None:
    """Fixes in ``override`` the state of the ones coordinating a non-bonded ion
    (F114). It always wins over PROPKA. Over a --res-state, only for Cys and His
    (an H on the coordinating S or N is impossible); a protonated Asp/Glu can
    coordinate through the carbonyl O, so there the console wins."""
    for key, lig in free.items():
        if key in bonded:
            continue
        if key not in residues:
            LOG.warning("protonate: %s coordinates a %s ion but pdb2pqr did "
                        "not return it; its state is not fixed.", _label(key),
                        lig["metal"])
            continue
        forced = lig["estado"]
        if key in override and override[key] != forced and lig["clase"] in ("D", "E"):
            LOG.warning("protonate: %s=%s (--res-state) is honoured even "
                        "though it coordinates the %s ion through %s: a "
                        "protonated carboxylate can coordinate through the "
                        "carbonyl O.", _label(key), override[key],
                        lig["metal"], lig["atom"])
            continue
        if key in override and override[key] != forced:
            LOG.warning("protonate: --res-state %s=%s is IGNORED: the residue "
                        "coordinates a %s ion (non-bonded) through %s and has "
                        "to be %s.", _label(key), override[key], lig["metal"],
                        lig["atom"], forced)
        override[key] = forced
        LOG.info("protonate: %s -> %s (it coordinates the non-bonded %s ion "
                 "through %s, %.2f A)", _label(key), forced, lig["metal"],
                 lig["atom"], lig["dist"])


def _no_terminals(coordinating: dict, residues) -> None:
    """The units of the metal sites are INTERNAL residues of the chain (they
    carry neither OXT nor the terminal NH3+): a coordinating residue at an end
    cannot be built with them."""
    first, last = {}, {}
    for key in residues:
        first.setdefault(key[0], key)
        last[key[0]] = key
    for key, lig in coordinating.items():
        if key in (first.get(key[0]), last.get(key[0])):
            raise StageError(
                f"[protonate] {_label(key)} coordinates a metal "
                f"({lig['unidad']}) and is the end of its chain: the unit of "
                "the package has no terminal variant. Options: --metal-sites "
                "off (and --keep-ions or --ignore-het).")


def _modres_docking_h(ctx: Ctx, residues) -> tuple[dict, list]:
    """H of the modified residues for the docking receptor, and the final list
    of those residues with the name they ended up with (after --res-state)."""
    from . import modres
    plans = modres.load(ctx.paths.modres_json)
    if not plans:
        return {}, []
    final = []
    for pl in plans:
        ic = (pl.get("icode") or "").strip()
        res = residues.get((pl["chain"], pl["resseq"], ic) if ic
                           else (pl["chain"], pl["resseq"]))
        final.append(f"{pl['chain']}{pl['resseq']}:{pl['codigo']}->"
                     f"{res[0].resname if res else '?'}"
                     + (f"({pl['variante']})" if pl.get("variante") else ""))
        if res is None:
            LOG.warning("protonate: the modified residue %s %s:%d did not come "
                        "out of pdb2pqr. Check protein_H_pdb2pqr.pdb.",
                        pl["codigo"], pl["chain"], pl["resseq"])
    everything = [at for res in residues.values() for at in res]
    try:
        from .modres_param import docking_hydrogens
        by_key = docking_hydrogens(ctx, everything, plans)
    except ImportError as e:                          # without RDKit
        LOG.info("protonate: without RDKit (%s): the modified residues are "
                 "left without H in the docking receptor.", e)
        by_key = {}
    out = {(k[0], k[1]): v for k, v in by_key.items()}
    LOG.info("protonate: modified residues in the chain: %s", ", ".join(final))
    return out, final


def _amber_name(std, names, key, disulfides, override,
                his_default: str = "HIE") -> str | None:
    """AMBER name of a residue. A user override ALWAYS wins over PROPKA and over
    the rules; the rest is spec §5.2."""
    if key in override and std in VALID_STATES:
        asked = override[key]
        if asked in VALID_STATES[std]:
            return asked
        # a valid name but not for this residue: _check_overrides warns about it
    if std == "HIS":
        hd1 = "HD1" in names
        he2 = "HE2" in names
        if hd1 and he2:
            return "HIP"
        if hd1:
            return "HID"
        if he2:
            return "HIE"
        return his_default  # pdb2pqr did not leave a clear ring H
    if std == "ASP":
        if names & {"HD2", "HD1"}:
            return "ASH"
        return "ASP"
    if std == "GLU":
        if names & {"HE2", "HE1"}:
            return "GLH"
        return "GLU"
    if std == "LYS":
        hz = sum(1 for n in names if n.startswith("HZ"))
        if hz < 3:
            return "LYN"
        return "LYS"
    if std == "CYS":
        if key in disulfides:
            return "CYX"
        if "HG" not in names and "HG1" not in names:
            return "CYM"
        return "CYS"
    return None


def _check_overrides(override: dict, residues) -> None:
    """Warns about the --res-state that did nothing.

    There are two typical and silent typos: asking for a residue that is not in
    the structure (PDB numbering vs tleap numbering, or the wrong chain) and
    asking for a state that does not correspond to that residue ('A:45=ASH'
    when 45 is a His). Both ended up ignored without a word, and the user
    believing they had forced the active site."""
    for key, asked in sorted(override.items(), key=lambda kv: str(kv[0])):
        chain, resid = key[0], _num(key)
        if key not in residues:
            present = sorted({k[0] for k in residues})
            LOG.warning(
                "protonate: --res-state %s:%s=%s WAS NOT APPLIED: there is no "
                "residue %s in chain '%s' (chains present: %s). Careful with "
                "the numbering, the insertion code (52A) and with --chains.",
                chain, resid, asked, resid, chain, ", ".join(present) or "-")
            continue
        std = residues[key][0].resname
        if std not in VALID_STATES:
            LOG.warning(
                "protonate: --res-state %s:%s=%s WAS NOT APPLIED: residue %s of "
                "chain %s is %s, which is not titratable (AMBER has no "
                "alternative states for it).",
                chain, resid, asked, resid, chain, std)
        elif asked not in VALID_STATES[std]:
            LOG.warning(
                "protonate: --res-state %s:%s=%s WAS NOT APPLIED: the residue "
                "is %s and its possible states are %s.",
                chain, resid, asked, std, "/".join(VALID_STATES[std]))


def _is_hydrogen(atom) -> bool:
    if atom.element:
        return atom.element.upper() == "H"
    n = atom.name.lstrip("0123456789")
    return n[:1] == "H"


def _dist(a, b) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def _parse_res_state(spec: str | None, *, his_only: bool = False) -> dict:
    """Parses 'A:45=HIP,A:200=ASH,H:52A=ASH' -> {(chain,resid[,icode]): NAME}.

    It forces the protonation state of specific residues, above PROPKA
    (spec §5.2: in PRO3 His45=HIP, His75/236/242=HID). `his_only` is for the old
    --his-override, which only accepted His states."""
    out = {}
    if not spec:
        return out
    flag = "--his-override" if his_only else "--res-state"
    allowed = ("HID", "HIE", "HIP") if his_only else ALL_STATES
    for token in str(spec).split(","):
        token = token.strip()
        if not token:
            continue
        try:
            loc, name = token.split("=")
            chain, resid = loc.split(":")
            m = re.fullmatch(r"\s*(-?\d+)([A-Za-z]?)\s*", resid)
            if not m:
                raise ValueError(resid)
            # 'A:52A' -> insertion code (F57)
            key = ((chain.strip(), int(m.group(1)), m.group(2).upper())
                   if m.group(2) else (chain.strip(), int(m.group(1))))
            state = name.strip().upper()
        except ValueError:
            raise StageError(
                f"[protonate] {flag} invalid format: '{token}'. "
                f"Use 'CHAIN:RESID=STATE', e.g. 'A:45=HIP,A:200=ASH'. "
                f"States: {'|'.join(allowed)}.")
        if state not in allowed:
            raise StageError(
                f"[protonate] {flag}: '{state}' is not a valid state. "
                f"States AMBER knows: {', '.join(allowed)}.\n"
                "  His: HID (H on ND1) / HIE (H on NE2) / HIP (doubly "
                "protonated, +1)\n"
                "  Asp: ASP (-1) / ASH (neutral)   Glu: GLU (-1) / GLH "
                "(neutral)\n"
                "  Lys: LYS (+1) / LYN (neutral)   "
                "Cys: CYS / CYM (thiolate, -1) / CYX (disulfide)")
        out[key] = state
    return out


def _review_his_interactive(residues, reassignments) -> None:
    """Optional interactive mode: show the His and allow the state to be
    forced."""
    his = [(k, res[0].resname) for k, res in residues.items()
           if res[0].resname in ("HID", "HIE", "HIP", "HIS")]
    if not his:
        return
    print("\n=== His review (protonate stage) ===")
    print("States assigned by PROPKA + AMBER rules. Enter = keep.")
    for key, name in his:
        try:
            ans = input(f"  His {_label(key)} = {name}  -> [HID/HIE/HIP/enter]: ")
        except EOFError:
            ans = ""
        ans = ans.strip().upper()
        if ans in ("HID", "HIE", "HIP") and ans != name:
            for at in residues[key]:
                at.resname = ans
            LOG.info("protonate: His %s forced by the user -> %s",
                     _label(key), ans)
