"""multilig.py - OPT-IN docking of SEVERAL DIFFERENT ligands at once
(`--extra-ligand`).

WHAT IT IS, AND WHAT IT IS NOT
------------------------------
`Vina.set_ligand_from_file` of 1.2.7 takes a LIST of pdbqt and docks them
TOGETHER in the same box: one search, one score, one pose of the SET. That is
what this is.

It is not any of the three things molechestra already had, and it does not replace
them:

  * `--n-lig-copies N` (F10) puts N copies of the SAME ligand, one per
    equivalent site, and it does not dock them: it carries the pose of site 1
    to each site by superposition of the cofactor copies;
  * `pool` / `crossdock` are SEPARATE runs (N proteins x M substrates), each
    with its own box and its own score;
  * here there are two or more DIFFERENT molecules inside one and the same
    box, competing for it and seeing each other.

THE SCORE IS OF THE SET, NOT OF EACH LIGAND
--------------------------------------------
Vina writes ONE `REMARK VINA RESULT` per MODEL, which is the affinity of the
whole set. It does not decompose it per ligand, and molechestra does not invent the
decomposition: `dock_energies.json` keeps saying what Vina says, and the record
declares which ligands were in the box. Likewise, pose #k is pose #k OF THE
SET: the conformation of every ligand in it travels together, and `placepose`
chooses one pose for all of them.

THE FORMAT (measured on the GPU station on 2026-11-23, vina 1.2.7)
------------------------------------------------------------
Inside each MODEL the ligands come one after another, in the order they were
given, each with its own `REMARK SMILES` block and its own ROOT/BRANCH tree,
and each ending in its `TORSDOF n` line. The atom serial numbers restart at 1
for each ligand and they are all UNL/1, so the ONLY reliable separator is that
`TORSDOF` line. That is what is used here.
"""

from __future__ import annotations

import logging
import re

from .errors import PreflightError, StageError
from .resnames import RESERVED

LOG = logging.getLogger("molechestra")

#: 'SMILES:RESNAME'. The resname is what names the .lib, the .frcmod and the
#: residue in the complex, so it has to be a legal AMBER one (<= 4 characters,
#: letters and digits) and different from the main ligand's.
_RE_RESNAME = re.compile(r"^[A-Za-z][A-Za-z0-9]{0,3}$")

#: resnames AMBER already uses: the 20 amino acids with their protonation
#: variants and caps, the waters and the ions molechestra can put in the box. A
#: ligand with one of these could not be told apart in the topology, and the
#: residue count of `validate` would be counting the wrong ones.
#:
#: F324: the names of the SOLVENT CUT are in here too (a ligand called SOL,
#: T3P or IOD was left out of the trajectory and out of every mask). The set
#: lives in `resnames.RESERVED`, derived from the same sets the cut and the
#: analysis read, so adding a name to one of them cannot open the hole again.
RESERVED_RESNAMES = RESERVED

#: the line that closes a ligand inside a MODEL
TORSDOF = "TORSDOF"

#: remarks that belong to the MODEL and not to one ligand: the affinity Vina
#: writes is the one of the WHOLE SET (measured: one REMARK VINA RESULT per
#: MODEL, not one per ligand). They are repeated in every ligand's file.
SET_REMARKS = ("REMARK VINA RESULT", "REMARK INTER", "REMARK INTRA",
               "REMARK UNBOUND")


def parse_one(spec: str) -> tuple[str, str]:
    """'CCO:ETH' -> ('CCO', 'ETH'). The resname is NOT optional: without it
    there is no way to name the .lib nor the residue of the complex, and
    guessing one would collide with the main ligand's."""
    raw = str(spec).strip()
    if ":" not in raw:
        raise PreflightError(
            f"--extra-ligand '{raw}' has no resname. It is written "
            "'SMILES:RESNAME', e.g. --extra-ligand \"CCO:ETH\".\n"
            "  The resname is what names its .lib, its .frcmod and its "
            "residue in the complex: molechestra does not invent one.")
    smiles, _, resname = raw.rpartition(":")
    smiles, resname = smiles.strip(), resname.strip().upper()
    if not smiles:
        raise PreflightError(
            f"--extra-ligand '{raw}': the SMILES is empty.")
    _check_reserved(resname, f"--extra-ligand '{raw}'")
    if not _RE_RESNAME.match(resname):
        raise PreflightError(
            f"--extra-ligand '{raw}': '{resname}' is not a usable resname "
            "(1 to 4 characters, starting with a letter), e.g. 'ETH'.")
    return smiles, resname


def _check_reserved(resname: str, where: str) -> None:
    if resname.upper() in RESERVED_RESNAMES:
        raise PreflightError(
            f"{where}: '{resname}' is a resname AMBER already "
            "uses (water, an ion or an amino acid). Two different things with "
            "the same resname cannot be told apart in the topology, and "
            "'validate' would be counting the wrong ones.\n"
            "  Choose another resname for your ligand.")


def check_main_resname(args) -> None:
    """F366: the MAIN ligand's --resname goes through the same check as an
    --extra-ligand. Until 2026-11-24 only the extras were checked, and a
    `--resname SOL` (or WAT, Na, ...) produced a ligand that the ntwprt cut,
    the restraint mask and `analyze` read as solvent, with no warning."""
    resname = getattr(args, "resname", None)
    if resname:
        _check_reserved(str(resname).strip(), f"--resname '{resname}'")


def wanted(args) -> list[tuple[str, str]]:
    """The extra ligands asked for, validated. Empty = the usual single-ligand
    run and nothing changes."""
    specs = getattr(args, "extra_ligand", None) or []
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    main = (getattr(args, "resname", None) or "LIG").upper()
    for spec in specs:
        smiles, resname = parse_one(spec)
        if resname == main:
            raise PreflightError(
                f"--extra-ligand: the resname '{resname}' is the one of the "
                "main ligand (--resname). Each ligand needs its own: they "
                "end up as different residues of the same complex.")
        if resname in seen:
            raise PreflightError(
                f"--extra-ligand: the resname '{resname}' is repeated.")
        seen.add(resname)
        out.append((smiles, resname))
    return out


def of_run(ctx) -> list[tuple[str, str]]:
    """The extra ligands of THIS run as the CONSOLE declares them, validated.

    `wanted()` taking a context instead of the args, which is what every stage
    has. It exists because the four stages that act on `--extra-ligand`
    (`ligprep`, `dock`, `placepose` and `assemble`) all opened the same way -
    ask for the set, and if there is none do nothing, so a single-ligand run
    goes down exactly the route it always did - and that preamble was written
    four times (F872).

    It is the CONSOLE half of the set. The other half is `recorded`/
    `resnames_in_system`, what `state.json` remembers months later when the
    console no longer repeats `--extra-ligand`; the two must not drift apart,
    so they start from the same reader.

    What each stage DOES with an empty set stays at the stage: `assemble`
    hands back the atom serial it was given, the others a list, and those are
    not the same "nothing".
    """
    return wanted(getattr(ctx, "args", None))


def describe(extras: list[tuple[str, str]]) -> str:
    return ", ".join(f"{rn} ({sm})" for sm, rn in extras)


# --------------------------------------------------------------------------- #
# WHICH ligand of the set is measured, and which one is left out (F420-F422)   #
# --------------------------------------------------------------------------- #
#: `--analyze-ligand each`: every ligand of the set gets its own series.
EACH = "each"

#: `--exclude-ligand none`: explicitly NO ligand left out. It exists because
#: the choice is recorded in the state (F446): without it, a value written
#: once could only be undone by editing `state.json` by hand.
NONE = "NONE"


def ligands_of(main: str, extras) -> list[str]:
    """Every ligand of the set, the MAIN one first and the rest sorted.

    That order is not cosmetic: it is the one the series of `analyze` are
    written in, and the first one keeps the historic names (`ligando`,
    `hb_lig_don`, `mmgbsa/`), so a single-ligand run keeps exactly the same
    masks, dataset names and output files it always had."""
    main = str(main or "").upper()
    rest = sorted({str(r).upper() for r in (extras or ())} - {main})
    return ([main] if main else []) + rest


def _of_the_set(args, attr: str, flag: str, ligands: list[str]) -> list[str]:
    """The resnames `attr` names: upper-cased, de-duplicated and checked
    against the ligands of THIS system.

    Naming a cofactor, a crystal het group or a typo would otherwise do
    nothing and say nothing.
    """
    asked = getattr(args, attr, None) or []
    known = [str(x).upper() for x in ligands]
    out: list[str] = []
    for raw in asked:
        name = str(raw).strip().upper()
        if name == NONE and NONE not in known:
            # F446 (review of 2026-11-28): the escape. A measurement choice
            # is recorded in the state, so without a way of saying 'none from
            # the console' the preparation would fix the analyst's
            # measurement for good and the only way back would be editing
            # state.json by hand - the very coupling the split broke.
            # A ligand really called NONE still wins: then it is a resname.
            if len(asked) > 1:
                raise PreflightError(
                    f"{flag} none: 'none' means 'no ligand at all', so it "
                    "cannot be combined with a resname.")
            return []
        if name not in known:
            raise PreflightError(
                f"{flag} '{raw}': it is not a ligand of this "
                "system. The ligands are: " + (", ".join(known) or "none")
                + ".\n  Only a ligand of the set can be named here: the "
                "cofactor, the crystal het groups and the solvent are not "
                "ligands of the set.")
        if name not in out:
            out.append(name)
    return out


def excluded(args, ligands: list[str]) -> list[str]:
    """`--exclude-ligand`: ligands of the set left OUT of the MEASUREMENT.

    OUT is not DELETED. The molecule stays in the prmtop, in the box and in
    the trajectory; what it leaves is what is measured: the binding site
    (`mask_ligand_set`) and the choice of analyte. It keeps its RMSD and its
    clustering, and in the MM/GBSA it is still part of the receptor, because
    it is physically there.

    F446: it does NOT touch the restraint mask of `md-inputs` any more. A
    choice of ANALYSIS must not change the ensemble that is sampled; leaving a
    ligand unrestrained during minimisation, heating and equilibration is
    `--unrestrained-ligand`, which is a decision about the MD.
    """
    known = [str(x).upper() for x in ligands]
    out = _of_the_set(args, "exclude_ligand", "--exclude-ligand", ligands)
    if known and len(out) == len(known):
        raise PreflightError(
            "--exclude-ligand leaves every ligand of the system out ("
            + ", ".join(out) + "): there would be nothing to measure.\n"
            "  To analyse a system without a ligand it is built with "
            "--no-ligand.")
    return out


def unrestrained(args, ligands: list[str]) -> list[str]:
    """`--unrestrained-ligand` (F446): ligands of the set that `md-inputs`
    leaves OUT of the positional restraint mask.

    That is PHYSICS, not bookkeeping: during minimisation, heating and
    equilibration that molecule moves freely while the rest of the solute is
    held, so it can relax -or leave the site- before production starts.

    There is no 'all of them' guard like `excluded`'s: a system whose every
    ligand relaxes freely while the protein is held is a legitimate protocol,
    and molechestra does not invent a limit nobody asked for. What IS checked is
    the same as there (it has to be a ligand of this system) plus, in
    `md-inputs`, that the resname exists in the prmtop: a mask only frees what
    it NAMES (review R3 of 2026-11-26, same criterion as F383).
    """
    return _of_the_set(args, "unrestrained_ligand", "--unrestrained-ligand",
                       ligands)


def analyte(args, ligands: list[str], left_out=()) -> str | None:
    """`--analyze-ligand`: WHICH ligand of the set the analyses that measure
    ONE molecule are about (contacts, hydrogen bonds, reactive distance,
    MM/GBSA). `EACH` = each of them on its own; None = it was not asked for.

    molechestra does not choose it: with more than one ligand in the site, the
    caller of `analyze` decides and the program aborts until it does."""
    spec = getattr(args, "analyze_ligand", None)
    if spec in (None, ""):
        return None
    name = str(spec).strip()
    if name.lower() == EACH:
        return EACH
    name = name.upper()
    known = [str(x).upper() for x in ligands]
    out = [str(x).upper() for x in (left_out or ())]
    if name in out:
        raise PreflightError(
            f"--analyze-ligand {name}: that ligand was left out with "
            f"--exclude-ligand {name}. The two flags contradict each other: "
            "either it is the one that is measured, or it is the one that is "
            "left out.")
    if name not in known:
        raise PreflightError(
            f"--analyze-ligand {name}: there is no such ligand in this "
            "system. The ones there are: " + (", ".join(known) or "none")
            + f", or '{EACH}' to analyse each of them on its own.")
    return name


def recorded(ctx) -> list[dict]:
    """What `ligprep` recorded about the set in state.json, or [].

    It is what lets `analyze` know the set MONTHS later, when the console no
    longer repeats `--extra-ligand` (the prmtop only has resnames, and a
    resname on its own does not say whether it is a ligand or a crystal het
    group)."""
    meta = getattr(getattr(ctx, "state", None), "data", {}) or {}
    out = meta.get("meta", {}).get("extra_ligands") or []
    return [d for d in out if isinstance(d, dict) and d.get("resname")]


def resnames_in_system(ctx) -> list[str]:
    """Resnames of the extra ligands of THIS system: the console first
    (--extra-ligand), state.json afterwards. Empty = single-ligand run."""
    asked = of_run(ctx)
    if asked:
        return [rn for _s, rn in asked]
    return [str(d["resname"]).upper() for d in recorded(ctx)]


#: `meta` key the MEASUREMENT half of the choice lives in (F446, scientific
#: review of 2026-11-28). It is `meta` and NOT the `args` of a stage on
#: purpose: it must not be part of the identity of `md-inputs`, or re-deciding
#: what to measure would re-run the stage and rewrite the protocol (F449).
META_EXCLUDED = "excluded_ligands"


def excluded_in_system(ctx, ligands: list[str]) -> list[str]:
    """`--exclude-ligand` of THIS system: the console first, `state.json`
    afterwards. Same rule as `resnames_in_system`, and for the same reason.

    Until the flag was split this travelled by ACCIDENT: it lived in
    `STAGE_ARGS['md-inputs']`, and `pipeline.inherit_args` hands back every
    stored stage, so an `analyze` run months later inherited it. Taking it out
    of there (F449) left the choice with NO home, and a bare
    `molechestra analyze -o SYS` then measured something else without a word:
    another binding site and, with `--mmgbsa-extra-ligand ligand`, another
    analyte mask. A decision travels between stages in the state (PROJECT §2).
    """
    if getattr(getattr(ctx, "args", None), "exclude_ligand", None):
        return record_excluded(ctx, excluded(ctx.args, ligands))
    meta = (getattr(getattr(ctx, "state", None), "data", {}) or {}).get(
        "meta", {}) or {}
    known = {str(x).upper() for x in ligands}
    stored = [str(r).upper() for r in (meta.get(META_EXCLUDED) or [])]
    out = [r for r in stored if r in known]
    gone = [r for r in stored if r not in known]
    if gone:
        # NOT fatal: the state may describe a system that was rebuilt with
        # other ligands, and `analyze` must not die on history it did not
        # write. But it is not silent either: this also fires whenever the
        # SET is not known at all, and then the run measures something other
        # than what it was set up to measure - the very failure F446 is about
        # (review of 2026-11-28).
        LOG.warning(
            "analyze: state.json says %s was left out of the measurement "
            "(--exclude-ligand), but %s not a ligand of this system now (the "
            "ligands are: %s), so it is IGNORED and this run measures it. "
            "Either the system was rebuilt with other ligands, or the set is "
            "not declared here - pass --extra-ligand, or --exclude-ligand "
            "(or 'none') to say it on the console.",
            ", ".join(gone), "it is" if len(gone) == 1 else "they are",
            ", ".join(sorted(known)) or "none")
    return out


def record_excluded(ctx, left_out: list[str]) -> list[str]:
    """Writes the MEASUREMENT choice to `meta`, and returns it unchanged.

    Any command that takes `--exclude-ligand` on the console records it, not
    just the preparation: deciding what to measure AFTER the MD is the natural
    case, and until the review of 2026-11-28 that decision evaporated -two
    `analyze` runs in a row over the same directory measured differently
    depending on whether the flag had been repeated.
    """
    state = getattr(ctx, "state", None)
    if state is None or not hasattr(state, "set_meta"):
        return left_out
    if list((state.data.get("meta") or {}).get(META_EXCLUDED) or []) \
            == left_out:
        return left_out
    state.set_meta(**{META_EXCLUDED: left_out})
    return left_out


# --------------------------------------------------------------------------- #
# --extra-lig-reactive: the reactive atom of a ligand of the set that is NOT   #
# the main one (F328)                                                          #
# --------------------------------------------------------------------------- #
def parse_reactive(spec: str) -> tuple[str, str]:
    """'ETH@C1' -> ('ETH', 'C1')."""
    raw = str(spec).strip()
    if "@" not in raw:
        raise PreflightError(
            f"--extra-lig-reactive '{raw}': it is written 'RESNAME@ATOM' "
            "(e.g. 'ETH@C1'), with the resname of the extra ligand and the "
            "name of the atom in its .lib (or its RDKit index).")
    resname, _, atom = raw.partition("@")
    resname, atom = resname.strip().upper(), atom.strip()
    if not resname or not atom:
        raise PreflightError(
            f"--extra-lig-reactive '{raw}': it is written 'RESNAME@ATOM', "
            "e.g. 'ETH@C1'.")
    return resname, atom


def reactive_atoms(args, declared=None) -> dict[str, str]:
    """{RESNAME: atom} of --extra-lig-reactive, checked against the ligands
    that were actually declared with --extra-ligand.

    `declared` overrides that list: `analyze` runs months later, when the
    console no longer repeats --extra-ligand and the set comes from
    state.json."""
    specs = getattr(args, "extra_lig_reactive", None) or []
    if declared is None:
        declared = {rn for _s, rn in wanted(args)}
    else:
        declared = {str(r).upper() for r in declared}
    return reactive_atoms_from(specs, declared)


def reactive_atoms_from(specs, declared: set[str]) -> dict[str, str]:
    """`reactive_atoms` on a plain list of 'RESNAME@ATOM'.

    It is the same validation for the console and for what `placepose`
    recorded in state.json, which is where `analyze` reads it from months
    later (review of 2026-11-26: without this the reactive distance of a
    ligand of the set was lost on re-entry, while --lig-reactive survived)."""
    specs = list(specs or [])
    out: dict[str, str] = {}
    for spec in specs:
        resname, atom = parse_reactive(spec)
        if resname not in declared:
            raise PreflightError(
                f"--extra-lig-reactive '{spec}': '{resname}' is not one of "
                "the ligands of the set. Declared with --extra-ligand: "
                + (", ".join(sorted(declared)) or "none")
                + ".\n  The reactive atom of the MAIN ligand is "
                "--lig-reactive.")
        if resname in out:
            raise PreflightError(
                f"--extra-lig-reactive: '{resname}' is repeated. One reactive "
                "atom per ligand: molechestra does not combine distances.")
        out[resname] = atom
    return out


def check_reactive_against_params(args, extra_params: list) -> None:
    """A reactive atom given as an INTEGER is only safe on parameters computed
    in this run (scientific review of 2026-11-24).

    `--extra-lig-reactive RES@3` is an index in the order of the .mol2 that
    `param` wrote. Since F326 that .mol2 can come from the parameter library,
    whose key is the InChIKey: 'CCO' and 'OCC' are the same entry, and the
    stored atom order is the one of whoever created it, not the one of this
    SMILES. The index would then point at ANOTHER atom and the pose would be
    chosen by the wrong distance, silently. By .lib NAME there is no such
    problem, so that is what is demanded in that case.
    """
    reused = {str(d.get("resname")).upper(): d.get("reused_from")
              for d in (extra_params or []) if d.get("resname")}
    for resname, atom in reactive_atoms(args).items():
        if not str(atom).lstrip("+-").isdigit():
            continue
        if reused.get(resname):
            raise PreflightError(
                f"--extra-lig-reactive '{resname}@{atom}': the parameters of "
                f"{resname} were REUSED from the library "
                f"({reused[resname]}), so the atom order of its .mol2 is the "
                "one of the stored entry and not necessarily the one of this "
                "SMILES (the library key is the InChIKey, and 'CCO' and "
                "'OCC' are the same molecule written in two orders).\n"
                "  An index could land on another atom without a word: pass "
                f"the atom NAME of the .lib (e.g. '{resname}@C1'), or "
                "re-parameterise with --refresh-params.")


def selection_ligand(args, select_by: str | None = None) -> str | None:
    """Which ligand of the set the PRODUCTIVE DISTANCE of `--select-by
    distance` is measured on. None = the main one (the historic behaviour).

    `select_by` is the criterion that is really going to be used: with
    'affinity' no distance is measured at all, so none of this applies and
    nothing here can abort (scientific review of 2026-11-24).

    The rule is explicit and does not combine anything: if the main ligand
    declares its reactive atom (--lig-reactive), it keeps deciding and the
    extra ones are only MEASURED; if it does not and exactly one extra ligand
    declares one, that one decides; with more than one candidate it aborts,
    because a criterion built out of two distances (the smallest? the sum?)
    would be invented here.
    """
    if select_by is not None and select_by != "distance":
        return None
    atoms = reactive_atoms(args)
    if not atoms:
        return None
    if getattr(args, "lig_reactive", None) is not None:
        return None
    if len(atoms) > 1:
        raise PreflightError(
            "--select-by distance: the main ligand has no --lig-reactive and "
            f"{len(atoms)} ligands of the set declare a reactive atom "
            f"({', '.join(sorted(atoms))}): which of the distances the pose "
            "has to be chosen by is not decided by molechestra.\n"
            "  Either declare --lig-reactive (the main ligand decides and the "
            "others are measured), or leave --extra-lig-reactive on a single "
            "ligand.")
    return next(iter(atoms))


# --------------------------------------------------------------------------- #
# Splitting the output                                                         #
# --------------------------------------------------------------------------- #
def split_ligands(text: str, n_ligands: int) -> list[str]:
    """One pdbqt per ligand, each with ALL the poses, in the order they were
    given to Vina.

    The header lines of each MODEL (the `REMARK VINA RESULT` and company) go
    to EVERY ligand: the score is of the set, and repeating it is what lets
    each file be read on its own without losing the datum. The ones that
    belong to one ligand (`REMARK SMILES`, `REMARK H PARENT`...) go with it,
    because they come after the first `TORSDOF` only for the second ligand
    onwards.
    """
    if n_ligands < 1:
        raise ValueError("n_ligands must be >= 1")
    out = [[] for _ in range(n_ligands)]
    which = 0
    inside = False
    for line in text.splitlines():
        if line.startswith("MODEL"):
            inside, which = True, 0
            for buf in out:
                buf.append(line)
            continue
        if inside and which == 0 and line.startswith(SET_REMARKS):
            # the score is OF THE SET: it goes to every ligand's file, so that
            # each one can be read on its own without losing it
            for buf in out:
                buf.append(line)
            continue
        if line.startswith("ENDMDL"):
            inside = False
            for buf in out:
                buf.append(line)
            continue
        if not inside:
            out[0].append(line)
            continue
        if which >= n_ligands:
            raise StageError(
                f"[dock] the output carries more ligands than the "
                f"{n_ligands} that were docked: there is a block after the "
                f"{n_ligands}th '{TORSDOF}'. molechestra does not guess which is "
                "which; re-run 'dock'.")
        out[which].append(line)
        if line.startswith(TORSDOF):
            which += 1
    if which != 0 and which != n_ligands:
        raise StageError(
            f"[dock] the last MODEL of the output closes with {which} "
            f"ligand(s) out of {n_ligands}: the pdbqt is truncated.")
    return ["\n".join(buf) + "\n" for buf in out]


def count_ligands_per_model(text: str) -> int:
    """How many ligands the first MODEL of a pdbqt carries (one `TORSDOF` each).

    It is the guard that says that what Vina returned is what was asked for:
    with a single ligand it is 1, and the usual route does not change.
    """
    n = 0
    inside = False
    for line in text.splitlines():
        if line.startswith("MODEL"):
            if inside:
                break
            inside = True
            continue
        if line.startswith("ENDMDL"):
            break
        if inside and line.startswith(TORSDOF):
            n += 1
    return n
