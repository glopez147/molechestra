"""analysis/cpptraj.py

Talking to cpptraj: run a .in and check its log, strip the solvent ONCE, locate
the binding site and build the common headers of the scripts.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from ..errors import PreflightError, StageError
from ..paths import legacy
from ..shell import run_script
from . import imaging, solvent
from .constants import SITE_MIN_RES
from .fingerprint import file_sig, forget, stale_reason, write_fingerprint
from .topology import _res_name, parse_mask_residues, parse_residue_list

if TYPE_CHECKING:  # only for the type annotations
    from .config import AnaCfg

LOG = logging.getLogger("molechestra")


# --------------------------------------------------------------------------- #
# Running cpptraj                                                              #
# --------------------------------------------------------------------------- #
def _cpptraj(cfg: AnaCfg, name: str, script: str, *, tag: str | None = None):
    """Writes a .in into analysis/cpptraj/ and runs it.

    The .in stays on disk on purpose: it is the record of WHAT was computed, and
    it can be re-run by hand without going through molechestra.

    LC_ALL=C: on a machine with an es_* locale, the tools that read the .dat
    files take the comma as the decimal separator and truncate the numbers.
    cpptraj always writes with a dot, so the C locale is forced for the whole
    step."""
    in_path = cfg.scripts / f"{name}.in"
    in_path.write_text(script, encoding="utf-8", newline="\n")
    log_path = cfg.scripts / f"{name}.log"
    # run_script already runs with cwd=<work>, so there is NO need to 'cd' (a cd
    # to a relative path would resolve against work: 'systems/X/systems/X'). The
    # paths of the .in are relative to work, which is where cpptraj starts.
    shell = (f'export LC_ALL=C\n'
             f'{cfg.cpptraj} -i {_q(in_path)} 2>&1 | tee {_q(log_path)}\n')
    run_script(shell, stage="analyze", work=cfg.work,
               name=f"analyze_{name}", amber=True, tag=tag or name)
    _check_cpptraj_log(log_path, name, cfg.work)
    return log_path


def _q(p) -> str:
    return "'" + str(p).replace("'", "'\\''") + "'"


#: Warnings that mean "this file ended up empty, or it is not what was asked
#: for" and that otherwise go unnoticed. `is missing atoms` is F980: cpptraj
#: says it ONCE per residue and carries on, and `secstruct` (DSSP) without the
#: amide hydrogens then returns every H-bond-based assignment as zero
#: (measured on tz2.ortho with AmberTools 26: Extended 1.0000 with hydrogens,
#: 0.0000 without them, rc=0).
#: `Setup incomplete for` is the ONLY line every action prints when its mask
#: selects nothing: each one words the cause differently and only some say
#: "selects no atoms" (measured with cpptraj V7.6.2: `distance` -> "One or
#: both masks have no atoms", `rms` -> "No atoms in mask", `radgyr` ->
#: "Mask contains 0 atoms", `nativecontacts` -> "Nothing selected for",
#: `atomicfluct` -> "No atoms selected for mask", `hbond` -> "DonorMask has no
#: atoms"; all of them then print `Warning: Setup incomplete for [<action>]:
#: Skipping`). Without it an empty mask went through unnoticed in `hbonds`,
#: `contacts`, `natcontacts` and the site check (scientific review of F980).
EMPTY_OUTPUT_WARNINGS = ("selects no atoms", "contains no data",
                         "has no sets containing data",
                         "Coordinates out of bounds", "is missing atoms",
                         "Setup incomplete for")

#: Failures cpptraj prints WITHOUT an `Error:`/`Warning:` prefix, in the middle
#: of the progress bar (F980). `reroute(): cusp edge mismatch` is the one
#: `molsurf` prints on the frame where its surface fails; that frame comes out
#: as -1.0000 in the .dat and the return code stays 0 (measured on tz2.ortho,
#: frame 3 of 10).
BARE_FAILURE_MESSAGES = ("reroute(): cusp edge mismatch",)

#: cpptraj actions whose value CANNOT be negative, because of WHAT THEY
#: COMPUTE, and whose tables are therefore the ones where a negative number is
#: the mark of a failed action. The decision is the ACTION's, never the shape
#: of the data: a rule of "negative in a minority of the column" aborts an
#: ordinary analysis of dihedrals (measured on tz2.ortho, `multidihedral chip`
#: gives the TRP 11 dihedral living at 180 degrees and crossing to the other
#: side in 3 of the 10 frames) and at the same time lets the real failure
#: through when it hits more than half the frames, which is the opposite of
#: what is wanted (scientific review of F980).
#:
#: An action that is NOT here is not judged: its negatives say nothing and its
#: zeros say nothing. That is the safe side -a new analysis does not abort a
#: run on its own- and it is why the ones that ARE here have to be added by
#: hand, with what they compute:
#:   rms/rmsd, atomicfluct (RMSF)  root mean square -> >= 0
#:   radgyr                        a radius -> >= 0
#:   distance                      a distance -> >= 0
#:   angle                         cpptraj reports it in [0, 180]
#:   molsurf, surf                 an area -> >= 0
#:   nativecontacts, hbond         counts and fractions -> >= 0
#:   secstruct                     fraction of frames -> [0, 1] (its per-frame
#:                                 table is a CLASS number, 0-7, also >= 0;
#:                                 and a DSSP of all zeros is exactly the
#:                                 failure of F980, so the warning is wanted)
#:   watershell                    counts of waters -> >= 0
#: `dihedral`, `cluster` (the cluster number is a LABEL: it starts at 0 and
#: cpptraj writes -1 for a frame that belongs to no cluster, measured with
#: `dbscan minpoints 5 epsilon 0.3`) and the PCA projections are deliberately
#: out.
NONNEGATIVE_ACTIONS = frozenset({
    "rms", "rmsd", "atomicfluct", "rmsf", "radgyr", "distance", "angle",
    "molsurf", "surf", "nativecontacts", "hbond", "secstruct", "watershell",
})

#: A .dat bigger than this is not read looking for sentinels: it would be the
#: data of a whole trajectory and the check is not worth the memory. 64 MB is
#: ~2 million frames of three columns.
MAX_DAT_BYTES = 64 * 1024 * 1024


def _check_cpptraj_log(log: Path, name: str, work: Path | None = None) -> None:
    """cpptraj returns 0 even when an action fails: the log has to be read.

    Without this, a badly set mask (e.g. a reactive atom that does not exist)
    leaves an empty .dat and the analysis 'finishes fine' with results that are
    not there.

    Reading the log is not enough either (F980): there are failures that write
    a WRONG NUMBER instead of leaving the file empty, and that say so without
    a prefix the log check could key on, or do not say so at all. With `work`
    -the directory cpptraj ran in- the tables it declares having written are
    read as well, looking for impossible values. Without it that part is
    skipped, because the names of the DATAFILES section are resolved against
    that directory and guessing it would read the wrong files."""
    if not log.exists():
        return
    txt = log.read_text(encoding="utf-8", errors="replace")
    errors = [l.strip() for l in txt.splitlines()
              if re.search(r"^\s*Error:", l) or "CPPTRAJ: Error" in l]
    if errors:
        raise StageError(
            f"[analyze] cpptraj reported errors in step '{name}':\n  "
            + "\n  ".join(errors[:10])
            + f"\n  Full log: {log}\n"
              "  Typical cause: a mask selects nothing (wrong atom name or "
              "resname).")
    warnings = [l.strip() for l in txt.splitlines()
                if "Warning:" in l and any(s in l
                                           for s in EMPTY_OUTPUT_WARNINGS)]
    for w in warnings[:10]:
        LOG.warning("analyze[%s]: %s", name, w)
    if warnings:
        LOG.warning("analyze[%s]: %d warning(s) of empty output. Check %s",
                    name, len(warnings), log)
    for b in _bare_failures(txt):
        LOG.warning("analyze[%s]: cpptraj reported a failure WITHOUT an "
                    "Error:/Warning: prefix: '%s'. The frame it happened on "
                    "comes out with a sentinel value (-1.0) in the .dat. "
                    "Check %s", name, b, log)
    if work is not None:
        _check_output_data(txt, Path(work), name, log)


def _bare_failures(txt: str) -> list[str]:
    """The failure messages of BARE_FAILURE_MESSAGES that the log carries.

    They are printed in the middle of the progress bar (' 0% 11% reroute():
    cusp edge mismatch'), so the line is not read: the message is looked for
    inside it."""
    return [m for m in BARE_FAILURE_MESSAGES if m in txt]


# --------------------------------------------------------------------------- #
# Checking the numbers cpptraj wrote (F980)                                    #
# --------------------------------------------------------------------------- #
def _datafiles(txt: str) -> list[str]:
    """The tables cpptraj says it wrote, from its own DATAFILES section.

    It is the only list that does not have to be kept in step with the .in by
    hand. Only the 'Standard Data File' ones are taken: a Gnuplot matrix, a
    .nmd of modes or a repout .pdb are not columns of numbers.

        DATAFILES (3 total):
          ms_all.dat (Standard Data File):  ms_all
          ss.gnu (Gnuplot File):  SER:1 TRP:2 ...

    A script with more than one `run` (the two passes of the RMSF) prints one
    section per run, and all of them are read.

    LIMIT (measured): what `runanalysis` writes -the PCA, the clustering- is
    NOT in any DATAFILES section, so those tables go unchecked. The cheap part
    of the analysis is covered; the one that is not is where the signed
    quantities live anyway.
    """
    out, inside = [], False
    for line in txt.splitlines():
        if line.startswith("DATAFILES"):
            inside = True
            continue
        if not inside:
            continue
        if not line.startswith("  "):
            inside = False             # end of the section; there may be more
            continue
        m = re.match(r"\s+(\S.*?) \(([^)]*)\)", line)
        if m and m.group(2) == "Standard Data File" and m.group(1) not in out:
            out.append(m.group(1))
    return out


def _resolve_datafile(rel: str, work: Path,
                      log: Path) -> tuple[Path | None, str | None]:
    """Where the table cpptraj named in DATAFILES is, and WHICH ACTION wrote it.

    cpptraj reports in that section the BASE NAME of the file, not the path it
    was given (measured on a real run: the .in says
    `out analysis/data/rep1_rmsd_bb.dat` and the log says `rep1_rmsd_bb.dat`),
    so the .in of the step -which sits next to the log, with the same name- is
    read: it gives both the path that was asked for and the action that wrote
    it, which is the first word of its line. Without the .in the path is only
    looked for next to the work dir and the action is unknown, which leaves
    the file unjudged."""
    direct = work / rel
    path = direct if direct.is_file() else None
    base = Path(rel).name
    try:
        script = log.with_suffix(".in").read_text(encoding="utf-8",
                                                  errors="replace")
    except OSError:
        return path, None
    # cpptraj continues a line with a trailing backslash (the `cluster` of
    # _ana_cluster is written that way)
    for line in script.replace("\\\n", " ").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        hit = next((t for t in tokens if Path(t).name == base), None)
        if hit is None:
            continue
        if path is None and (work / hit).is_file():
            path = work / hit
        return path, tokens[0].lower()
    return path, None


def _columns(text: str) -> tuple[list[str], list[list[tuple[int, str]]]]:
    """(names, columns) of a cpptraj table, with the row index of each value.

    The first column is the X of the set (#Frame, #Residue...) and is not a
    measurement: it is used as the label of the row and left out. Values that
    are not numbers (the names of the `mask` action, for instance) stay as
    they are and the caller ignores them."""
    names: list[str] = []
    cols: list[list[tuple[int, str]]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.lstrip().startswith("#"):
            if not names:
                names = line.lstrip().lstrip("#").split()
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            row = int(float(parts[0]))
        except ValueError:
            row = len(cols[0]) + 1 if cols else 1
        for j, tok in enumerate(parts[1:]):
            while len(cols) <= j:
                cols.append([])
            cols[j].append((row, tok))
    return names, cols


def _check_output_data(txt: str, work: Path, name: str, log: Path) -> None:
    """Reads the tables of the step looking for values that cannot be true.

    What is looked for:
      * `nan`/`inf`, in any table: a number that is not a number never goes
        into a mean.
      * a NEGATIVE value in a table written by an action of NONNEGATIVE_ACTIONS:
        that is what a failed action leaves behind (molsurf writes -1.0000 on
        the frame where its surface fails and returns 0, F980). What decides
        is the action, not the shape of the data.
      * a table of such an action that comes out ALL ZEROS: either the masks
        did not select what was meant or there is genuinely nothing there. It
        only warns, and says both readings: a ligand that left the pocket
        gives exactly this, and so does a DSSP column with no alpha helix.

    A table of an action that is NOT in the registry is only checked for
    `nan`/`inf`: its negatives and its zeros say nothing (a dihedral, a PCA
    projection, a cluster NUMBER).
    """
    for rel in _datafiles(txt):
        path, action = _resolve_datafile(rel, work, log)
        if path is None:
            continue
        try:
            if path.stat().st_size > MAX_DAT_BYTES:
                continue
            names, cols = _columns(path.read_text(encoding="utf-8",
                                                  errors="replace"))
        except OSError:
            continue
        magnitude = action in NONNEGATIVE_ACTIONS
        zeros, numbers = True, 0
        for j, col in enumerate(cols):
            label = names[j + 1] if len(names) > j + 1 else f"column {j + 2}"
            vals = []
            for row, tok in col:
                try:
                    v = float(tok)
                except ValueError:
                    continue
                if v != v or v in (float("inf"), float("-inf")):
                    _impossible(name, rel, label, row, tok, log,
                                "a number that is not a number")
                vals.append((row, v, tok))
            numbers += len(vals)
            if any(v != 0.0 for _r, v, _t in vals):
                zeros = False
            if not magnitude:
                continue
            bad = [(r, t) for r, v, t in vals if v < 0.0]
            if bad:
                r, tok = bad[0]
                _impossible(name, rel, label, r, tok, log,
                            f"'{action}' computes a magnitude that cannot be "
                            "negative")
        if magnitude and numbers and zeros:
            LOG.warning(
                "analyze[%s]: %s came out ALL ZEROS (%d values). Either there "
                "is genuinely nothing there (a ligand that left the pocket "
                "gives exactly this) or the masks did not select what you "
                "meant: cpptraj only warns when a mask selects NOTHING, and "
                "one that selects the WRONG atoms says nothing. Check %s",
                name, rel, numbers, log)


def _impossible(name: str, rel: str, label: str, row: int, tok: str,
                log: Path, why: str) -> None:
    raise StageError(
        f"[analyze] cpptraj wrote an impossible value in step '{name}':\n"
        f"  {rel}, column '{label}', row {row} = {tok} ({why}).\n"
        "  cpptraj returns 0 even when an action fails on ONE frame and "
        "leaves a sentinel in its place\n"
        "  (measured with molsurf: 'reroute(): cusp edge mismatch' in the log "
        "and -1.0000 in the .dat),\n"
        "  and that value would go into the published mean.\n"
        f"  Full log: {log}\n"
        "  The row is the index in the STRIPPED trajectory: with --stride or "
        "--start-frame it is not\n"
        "  the frame number of the production (frame = start + "
        "(row-1)*stride).\n"
        "  Look at that frame and at the action; if the quantity really can "
        "be negative, the action\n"
        "  does not belong in NONNEGATIVE_ACTIONS of analysis/cpptraj.py.")


# --------------------------------------------------------------------------- #
# Step 0 / 1: stripping the solvent                                            #
# --------------------------------------------------------------------------- #
def _parm_for_cpptraj(cfg: AnaCfg) -> Path:
    """The prmtop given to cpptraj: the system's one, or a copy WITHOUT the C4
    term of the 12-6-4 if it carries one (F105).

    cpptraj 7.6.2 segfaults (rc=139) when stripping any prmtop with
    LENNARD_JONES_CCOEF (measured on the GPU station with 2AHJ_A: parmstrip and
    strip). Nothing the analysis computes with cpptraj uses the LJ (RMSD, RMSF,
    distances, clustering, PCA), so the copy gives the same result; the only
    thing that changes is that strip.prmtop -and the MM/GBSA that comes out of
    it- is left without C4, and sander with GB ignores it anyway (measured by
    the review of F105)."""
    from ..s09_tleap import has_c4
    if not has_c4(cfg.prmtop):
        return cfg.prmtop
    target = Path(cfg.outdir) / f"{cfg.prmtop.stem}.no_c4.parm7"
    cached = legacy(target)            # .sin_c4.parm7 before 2026-11-22
    if (cached.exists()
            and cached.stat().st_mtime >= cfg.prmtop.stat().st_mtime):
        return cached
    lines, skipping = [], False
    with open(cfg.prmtop, encoding="utf-8", errors="replace") as fh:
        for l in fh:
            if l.startswith("%FLAG"):
                skipping = l.startswith("%FLAG LENNARD_JONES_CCOEF")
            if not skipping:
                lines.append(l)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(lines), encoding="utf-8", newline="\n")
    LOG.warning("analyze: %s carries the C4 term of the 12-6-4; cpptraj 7.6.2 "
                "crashes when stripping it, so the analysis uses a copy "
                "without C4 (%s). The geometry does not change; the MM/GBSA "
                "with GB does not use the C4.",
                cfg.prmtop.name, target.name)
    return target


def _prep_stripped(cfg: AnaCfg) -> None:
    """Topology and reference without solvent (or with the water that was
    asked for, F990).

    By default the stripped system is what is worked on: 95 % of the atoms are
    water and none of those metrics uses it. An 18 GB trajectory comes down to
    ~1 GB and everything that follows is much faster. `--keep-water` keeps all
    of it, or the N closest molecules (`analysis/solvent.py`).

    Both are cached with the fingerprint of their source (F294): a prmtop or a
    reference regenerated after the first `analyze` redoes them, and so does a
    change of the solvent or of the imaging, which make another trajectory out
    of the same frames (F991/F992)."""
    _resolve_anchor(cfg)
    solvent.announce(cfg.water, cfg.topo)
    imaging.announce(cfg.image)
    strip = cfg.topo.mask_strip
    src = {"prmtop": file_sig(cfg.prmtop, cfg.work), "strip_mask": strip,
           **solvent.source(cfg.water, cfg.topo),
           **imaging.source(cfg.image)}
    redo = cfg.force or not cfg.strip_prmtop.exists()
    if not redo and _stripped_with_other_mask(cfg):
        cfg.redo_stripped = True
        redo = True
    if not redo:
        reason = stale_reason(cfg.strip_prmtop, src)
        if reason:
            LOG.warning("analyze: %s is not reused: %s. Generating it again.",
                        cfg.strip_prmtop.name, reason)
            redo = True
    if not redo:
        LOG.info("analyze: strip.prmtop already exists (--force to redo it)")
    else:
        if not strip:
            LOG.info("analyze: the topology has no solvent to strip.")
        LOG.info("analyze: generating the analysis topology (solvent: %s)",
                 solvent.describe(cfg.water, cfg.topo))
        forget(cfg.strip_prmtop)
        _cpptraj(cfg, "00_topology", _topology_script(cfg))
        write_fingerprint(cfg.strip_prmtop, src)

    _detect_ntwprt(cfg)
    if cfg.water.keeps_water and cfg.traj_without_solvent:
        raise PreflightError(
            "[analyze] --keep-water: these trajectories were written with "
            "ntwprt (solute only), so there is no water in them to keep.\n"
            "  The water of a run has to be saved while the MD runs; a "
            "trajectory without it cannot get it back.")

    if cfg.ref is None:
        return
    src_ref = {"reference": file_sig(cfg.ref, cfg.work),
               "prmtop": file_sig(cfg.prmtop, cfg.work), "strip_mask": strip,
               **solvent.source(cfg.water, cfg.topo),
               **imaging.source(cfg.image)}
    if (cfg.strip_ref.exists() and not cfg.force
            and not cfg.redo_stripped):
        reason = stale_reason(cfg.strip_ref, src_ref)
        if not reason:
            LOG.info("analyze: reference already stripped (%s)",
                     cfg.strip_ref.name)
            return
        LOG.warning("analyze: %s is not reused: %s. Stripping the reference "
                    "again.", cfg.strip_ref.name, reason)
    LOG.info("analyze: preparing the reference %s", cfg.ref.name)
    script = (f"parm {_rel(_parm_for_cpptraj(cfg), cfg.work)}\n"
              f"trajin {_rel(cfg.ref, cfg.work)}\n"
              + imaging.line(cfg.image)
              + solvent.trajectory_actions(cfg.water, cfg.topo)
              + f"trajout {_rel(cfg.strip_ref, cfg.work)} restart\n"
              "run\nquit\n")
    forget(cfg.strip_ref)
    _cpptraj(cfg, "00_reference", script)
    write_fingerprint(cfg.strip_ref, src_ref)


def _topology_script(cfg: AnaCfg) -> str:
    """The .in that writes the analysis topology.

    `parmstrip` works on the topology alone, but `closest` is an action on
    COORDINATES: its topology is only written while a frame is being read
    (`parmout`, cpptraj.lyx section `closest`). So with `--keep-water N` this
    step reads ONE frame -the reference, or the first of the first replica-
    and writes the topology of solute + N waters that every later pass uses.
    """
    head = f"parm {_rel(_parm_for_cpptraj(cfg), cfg.work)}\n"
    if not solvent.needs_a_frame_for_the_topology(cfg.water):
        return (head + solvent.parm_actions(cfg.water, cfg.topo)
                + f"parmwrite out {_rel(cfg.strip_prmtop, cfg.work)}\n"
                "quit\n")
    frame = _one_frame(cfg)
    if frame is None:
        raise StageError(
            "[analyze] --keep-water N needs one frame to write the topology "
            "of the kept system, and there is neither a reference nor a "
            "trajectory to read it from.")
    return (head + f"trajin {_rel(frame, cfg.work)} 1 1\n"
            + imaging.line(cfg.image)
            + solvent.trajectory_actions(
                cfg.water, cfg.topo,
                parmout=_rel(cfg.strip_prmtop, cfg.work))
            + "run\nquit\n")


def _one_frame(cfg: AnaCfg):
    """A single frame of this system: the reference, or the first one of the
    first replica when the run has no reference (`--ref first`)."""
    if cfg.ref is not None:
        return cfg.ref
    if cfg.trajs and cfg.trajs[0]:
        return cfg.trajs[0][0]
    return None


# --------------------------------------------------------------------------- #
# The autoimage anchor (F992)                                                  #
# --------------------------------------------------------------------------- #
def _resolve_anchor(cfg: AnaCfg) -> None:
    """Fills in `cfg.image.anchor` when it was left to `auto`.

    The manual recommends, for the systems where the default anchor (the
    entire first molecule) may not be appropriate, "a small region which
    should lie near the center of your system". WHICH residue that is, is a
    geometric fact of each system: it is measured, not guessed."""
    ic = cfg.image
    if ic.resolved:
        return
    ic.resolved = True
    why = imaging.wants_a_measured_anchor(
        cfg.topo, membrane=cfg.membrane,
        protein_molecules=cfg.protein_molecules)
    if not why:
        ic.reason = ("cpptraj's default (the entire first molecule): one "
                     "soluble chain, which the manual calls sufficient for "
                     "most cases")
        return
    res = _central_residue(cfg)
    if res is None:
        LOG.warning(
            "analyze: %s, and the cpptraj manual recommends anchoring the "
            "autoimage on a small central region; the central residue could "
            "NOT be measured, so the imaging stays on cpptraj's default (the "
            "entire first molecule). Pass one with --autoimage-anchor.", why)
        ic.reason = "could not be measured; cpptraj's default"
        return
    ic.anchor = f":{res}"
    ic.reason = (f"measured: {_res_name(cfg, res)} is the protein residue "
                 f"closest to the centre of mass of the protein, and {why}")
    LOG.info("analyze: autoimage anchored on %s (%s). cpptraj manual, "
             "`autoimage`: for a densely packed system \"it is recommended "
             "to choose as the anchor a small region which should lie near "
             "the center of your system\".", _res_name(cfg, res), why)


def _central_residue(cfg: AnaCfg) -> int | None:
    """The protein residue closest to the centre of mass of the protein.

    One cpptraj pass over ONE frame: a default `autoimage` puts the solute
    back together (without it the centre of mass of a solute split by the
    periodic boundary is meaningless) and then one `distance` per protein
    residue measures it against the whole solute. cpptraj's `distance`
    measures between centres of mass unless `geom` is given, so each number
    is residue-COM to solute-COM.

    It is cached with the fingerprint of the frame it was measured on
    (F294): another reference, or a re-simulated rep1, measures it again."""
    t = cfg.topo
    frame = _one_frame(cfg)
    if frame is None or not t.protein:
        return None
    cache = cfg.data / "anchor.dat"
    src = {"frame": file_sig(frame, cfg.work), "protein": t.mask_protein}
    if cache.exists() and not cfg.force and not stale_reason(cache, src):
        res = _read_anchor(cache)
        if res is not None:
            LOG.info("analyze: cached autoimage anchor (%s)", cache.name)
            return res[0]
    out = _rel(cache, cfg.work)
    script = (f"parm {_rel(_parm_for_cpptraj(cfg), cfg.work)}\n"
              f"trajin {_rel(frame, cfg.work)} 1 1\n"
              "autoimage\n"
              # `noimage`: with a solute that came out whole it changes
              # nothing, and with one broken by the periodic boundary it lets
              # the distances come out absurd instead of hiding them behind
              # the minimum image (scientific review, 2026-12-30)
              + "".join(f"distance a_{r} {t.mask_protein} :{r} noimage "
                        f"out {out}\n" for r in t.protein)
              # the sanity check of the measurement: for a compact body there
              # is always a residue within its radius of gyration of the
              # centre of mass. If the nearest one is further away, the frame
              # that was measured has the protein in pieces and the centre of
              # mass is in the middle of nothing
              + f"radgyr rog {t.mask_protein} mass out {out}\n"
              + "run\nquit\n")
    forget(cache)
    _cpptraj(cfg, "00a_anchor", script, tag="autoimage anchor")
    read = _read_anchor(cache)
    if read is None:
        return None
    res, near, far, rog = read
    if rog is not None and near > rog:
        LOG.warning(
            "analyze: the autoimage anchor could NOT be measured: the "
            "nearest protein residue to the centre of mass is %.1f A away "
            "and the radius of gyration of the protein is only %.1f A, so "
            "in the frame that was measured (%s) the protein is not in one "
            "piece and its centre of mass means nothing. Leaving cpptraj's "
            "own anchor; pass --autoimage-anchor ':<residue>' if you know "
            "which region is at the centre.", near, rog, frame.name)
        return None
    LOG.info("analyze: anchor measured on %s: the nearest protein residue is "
             "%.1f A from the centre of mass of the protein and the farthest "
             "is %.1f A (radius of gyration %.1f A).", frame.name, near, far,
             rog if rog is not None else float("nan"))
    write_fingerprint(cache, src)
    return res


def _read_anchor(path: Path):
    """The one-row table of `_central_residue`.

    -> (residue, nearest distance, farthest distance, radius of gyration) or
    None if the file is not the table that was expected. `rog` is None when
    the column is not there (a cache written before the check existed)."""
    try:
        lines = [ln for ln in path.read_text(encoding="utf-8",
                                             errors="replace").splitlines()
                 if ln.strip()]
    except OSError:
        return None
    if len(lines) < 2 or not lines[0].lstrip().startswith("#"):
        return None
    names = lines[0].lstrip("#").split()[1:]       # the first one is Frame
    try:
        values = [float(x) for x in lines[1].split()[1:]]
    except ValueError:
        return None
    cols = dict(zip(names, values))
    pairs = sorted((v, n) for n, v in cols.items() if n.startswith("a_"))
    if not pairs:
        return None
    try:
        res = int(pairs[0][1][2:])
    except ValueError:
        return None
    return res, pairs[0][0], pairs[-1][0], cols.get("rog")


def _stripped_with_other_mask(cfg: AnaCfg) -> bool:
    """The cached strip.prmtop does not have the atoms the current mask leaves.

    It happens with one left behind by a failed attempt or by an earlier version
    of analyze (F120: the crystal metal used to be stripped). Reusing it
    repeated the mistake or left the analysis without the metal without saying
    so."""
    from .. import prmtop as prmtop_io
    if cfg.water.mode == solvent.KEEP_CLOSEST:
        # how many atoms a kept water has depends on the model (3 for TIP3P,
        # 4 for TIP4P): it is not counted here. The fingerprint of F991
        # already redoes the topology when the water choice changes.
        return False
    try:
        pointers = prmtop_io.residue_pointers(cfg.prmtop)
        n_full = prmtop_io.natom(cfg.prmtop)
        n_old = prmtop_io.natom(cfg.strip_prmtop)
    except (OSError, ValueError, StageError):
        return False                  # cannot be compared: let it carry on
    if len(pointers) != len(cfg.topo.resnames):
        return False
    bounds = pointers + [n_full + 1]
    stripped = [] if cfg.water.mode == solvent.KEEP_ALL else cfg.topo.solvent
    n_expected = n_full - sum(bounds[i] - bounds[i - 1]
                              for i in stripped)
    if n_old == n_expected:
        return False
    LOG.warning("analyze: the strip.prmtop that was there has %d atoms and "
                "with the current mask (%s) there are %d: it comes from an "
                "earlier attempt. Redoing the topology, the reference and the "
                "stripped trajectories.",
                n_old, cfg.topo.mask_strip or "nothing", n_expected)
    return True


def _detect_ntwprt(cfg: AnaCfg) -> None:
    """Sets cfg.traj_without_solvent if the trajectories come trimmed.

    It happens when the MD ran with `--ntwprt` (D#21): the .nc has only the
    atoms of the solute. The number of atoms declared by the NetCDF header is
    compared against the full prmtop and against the stripped one, and the
    decision is made. Without this cpptraj aborts with an atom-count mismatch
    message that does not say the cause was ntwprt."""
    if not cfg.trajs or not cfg.trajs[0]:
        return
    n_traj = netcdf_atoms(cfg.trajs[0][0])
    if n_traj is None:
        return                       # not classic NetCDF: let cpptraj decide
    from ..s10_validate import _natom_prmtop

    n_full = _natom_prmtop(cfg.prmtop)
    if n_full and n_traj == n_full:
        return                       # the normal case: the full system
    n_strip = (_natom_prmtop(cfg.strip_prmtop)
               if cfg.strip_prmtop.exists() else None)
    if n_strip and n_traj == n_strip:
        cfg.traj_without_solvent = True
        LOG.info("analyze: the trajectories carry %d atoms and not %d: they "
                 "were run with ntwprt (solute only). Using the stripped "
                 "topology and skipping the stripping step.", n_traj, n_full)
        return
    raise StageError(
        f"[analyze] the trajectory {cfg.trajs[0][0].name} has {n_traj} atoms, "
        f"but the prmtop has {n_full} and the stripped one "
        f"{n_strip}.\n"
        "  If the MD ran with ntwprt, the topology has to be the one of the "
        "same trimming.\n"
        "  Check that the prmtop is the one of the system that was simulated "
        "(--prmtop) and that it was not regenerated after running the MD.")


def _strip_trajs(cfg: AnaCfg) -> None:
    """One trajectory per replica, with the solvent and the stride asked for.

    autoimage BEFORE strip: if the solute crossed the edge of the box, it has to
    be rebuilt using the box information, which is lost when the water is thrown
    away. cpptraj works the same way ("When a frame is modified by an Action,
    it is modified for every Action that follows", cpptraj.lyx), and its own
    examples put `autoimage` right after `trajin`.
    """
    for i, parts in enumerate(cfg.trajs, 1):
        dst = cfg.strip_traj(i)
        src = strip_source(cfg, parts)
        if (dst.exists() and dst.stat().st_size > 0 and not cfg.force
                and not cfg.redo_stripped):
            reason = stale_reason(dst, src)
            if not reason:
                LOG.info("analyze: rep%d already stripped (%s, %.1f GB) - "
                         "reused", i, dst.name, dst.stat().st_size / 1e9)
                continue
            # F294: a production re-run in the same folder left the old
            # stripped .nc, and everything after it described the old MD
            LOG.warning("analyze: %s is not reused: %s. Stripping rep%d "
                        "again (and redoing what depends on it).",
                        dst.name, reason, i)
        size = sum(t.stat().st_size for t in parts)
        if cfg.traj_without_solvent:
            LOG.info("analyze: rep%d already comes without solvent (%d "
                     "chunk(s), %.1f GB -> stride %d).", i, len(parts),
                     size / 1e9, cfg.stride)
        else:
            LOG.info("analyze: stripping rep%d (%d chunk(s), %.1f GB -> "
                     "stride %d). This takes a while.", i, len(parts),
                     size / 1e9, cfg.stride)
        trajin = _trajin_lines(cfg, parts, rep=i)
        # With ntwprt the trajectory carries only the solute, so it has to be
        # loaded with the STRIPPED topology (with the full one cpptraj aborts
        # over the atom count) and there is nothing to strip. The box is written
        # though, so autoimage still works.
        parm = (cfg.strip_prmtop if cfg.traj_without_solvent
                else _parm_for_cpptraj(cfg))
        actions = ("" if cfg.traj_without_solvent
                   else solvent.trajectory_actions(
                       cfg.water, cfg.topo,
                       closestout=_rel(cfg.data / f"closest_rep{i}.dat",
                                       cfg.work)))
        script = (f"parm {_rel(parm, cfg.work)}\n"
                  + trajin
                  + imaging.line(cfg.image)
                  + actions
                  + f"trajout {_rel(dst, cfg.work)} netcdf\n"
                  "run\nquit\n")
        forget(dst)
        _cpptraj(cfg, f"01_strip_rep{i}", script, tag=f"strip rep{i}")
        if not dst.exists() or dst.stat().st_size == 0:
            raise StageError(
                f"[analyze] {dst.name} was not generated. Check "
                f"{cfg.scripts / f'01_strip_rep{i}.log'}")
        write_fingerprint(dst, src)


def strip_source(cfg: AnaCfg, parts: list) -> dict:
    """Everything a stripped replica depends on (F294): its md.nc chunks, the
    topology, the solvent mask, the frame selection and -since F991/F992- the
    solvent and imaging choices, which make a DIFFERENT trajectory out of the
    same frames.

    The two new pieces are empty for a default run on purpose: adding a key
    would declare every `rep*_strip.nc` on disk stale and re-strip 18 GB for
    nothing."""
    return {"trajectory": [file_sig(t, cfg.work) for t in parts],
            "prmtop": file_sig(cfg.prmtop, cfg.work),
            "strip_mask": cfg.topo.mask_strip,
            "without_solvent": cfg.traj_without_solvent,
            "start": cfg.start, "stop": cfg.stop, "stride": cfg.stride,
            **solvent.source(cfg.water, cfg.topo),
            **imaging.source(cfg.image)}


# --------------------------------------------------------------------------- #
# Which frames are read (F996)                                                 #
# --------------------------------------------------------------------------- #
def _trajin_lines(cfg: AnaCfg, parts: list, *, rep: int) -> str:
    """The `trajin` of one replica, with --start-frame/--stop-frame applied to
    the replica AS A WHOLE.

    With `--chunk-ns` a replica is md.001.nc + md.002.nc + ..., and cpptraj
    numbers the frames of EACH file from 1 ("trajin <filename> [<start>
    [<stop> | last] [<offset>]]"), so one window per file is needed. Until
    F996 the same window was given to every chunk: `--start-frame 100` threw
    away the first 100 frames of each piece, and `--stride 10` restarted its
    lattice at every cut, which made the spacing between the kept frames
    uneven across the boundary. The number of frames of each chunk is read
    from the NetCDF header (`netcdf_frames`); when it cannot be read the old
    per-chunk behaviour stays and it is SAID."""
    stop = None if str(cfg.stop).strip().lower() in ("", "last") \
        else int(cfg.stop)
    if len(parts) == 1:
        n = netcdf_frames(parts[0])
        if n is not None and int(cfg.start) > n:
            raise PreflightError(
                f"[analyze] --start-frame {cfg.start}: rep{rep} has {n} "
                f"frames, so that window leaves nothing to analyse.")
        return (f"trajin {_rel(parts[0], cfg.work)} {cfg.start} {cfg.stop} "
                f"{cfg.stride}\n")
    counts = [netcdf_frames(t) for t in parts]
    windows = (chunk_windows(counts, cfg.start, stop, cfg.stride)
               if all(c for c in counts) else None)
    if windows is None:
        if cfg.start != 1 or stop is not None or cfg.stride != 1:
            LOG.warning(
                "analyze: rep%d comes in %d chunks and the number of frames "
                "of at least one of them cannot be read, so --start-frame / "
                "--stop-frame / --stride are applied to EACH CHUNK and not "
                "to the replica as a whole.", rep, len(parts))
        return "".join(
            f"trajin {_rel(t, cfg.work)} {cfg.start} {cfg.stop} "
            f"{cfg.stride}\n" for t in parts)
    if cfg.start != 1 or stop is not None or cfg.stride != 1:
        LOG.info("analyze: rep%d: frames %s-%s (of %d, over the %d chunks "
                 "together) every %d.", rep, cfg.start,
                 stop if stop is not None else "last", sum(counts),
                 len(parts), cfg.stride)
    out = ""
    for t, win in zip(parts, windows):
        if win is None:
            LOG.info("analyze: rep%d: %s is outside the window asked for and "
                     "is not read.", rep, t.name)
            continue
        a, b, step = win
        out += f"trajin {_rel(t, cfg.work)} {a} {b} {step}\n"
    if not out:
        # cpptraj with no `trajin` exits 0 and writes nothing (measured):
        # without this the run would fail later saying the trajectory "was
        # not generated", which does not point at the flag that caused it
        raise PreflightError(
            f"[analyze] --start-frame {cfg.start}"
            + (f" / --stop-frame {cfg.stop}" if str(cfg.stop) != "last"
               else "")
            + f": that window leaves no frame of rep{rep}, which has "
              f"{sum(counts)} frames in {len(parts)} chunks.")
    return out


def chunk_windows(counts: list, start: int, stop, stride: int) -> list:
    """Window of each chunk -> [(start, stop, stride) | None], 1-based.

    `counts` are the frames of each chunk and `start`/`stop` number the
    frames of the replica as a whole (`stop=None` = to the end). The chunk
    windows keep the GLOBAL stride lattice: with chunks of 95 frames and
    stride 10 the second one starts at its frame 6, which is global frame
    101, and not at its frame 1."""
    total = sum(counts)
    end = total if stop is None else min(int(stop), total)
    out: list = []
    offset = 0
    for n in counts:
        first, last = offset + 1, offset + n
        base = max(int(start), first)
        delta = (base - int(start)) % int(stride)
        g0 = base + ((int(stride) - delta) % int(stride))
        g1 = min(end, last)
        out.append(None if g0 > g1 else (g0 - offset, g1 - offset,
                                         int(stride)))
        offset += n
    return out


def _resolve_site(cfg: AnaCfg) -> None:
    """Sets in cfg.site_residues the protein residues of the binding site.

    It is computed ONCE, on a single frame (the reference), and stays as a list
    of numbers. The cpptraj distance mask (`:LIG<:5.0`) is deliberately not used
    inside the `rms`: cpptraj re-evaluates distance masks ON EVERY FRAME, so the
    set of atoms the fitting is done on would change along the trajectory and
    the resulting RMSD would mean nothing."""
    t = cfg.topo
    if cfg.site_residues:                     # it came through --site-residues
        outside = [r for r in cfg.site_residues if r not in t.protein]
        if outside:
            LOG.warning("analyze: --site-residues includes residues that are "
                        "not protein (%s); leaving them because you asked for "
                        "them.", ", ".join(map(str, outside[:10])))
        LOG.info("analyze: binding site given by hand: %d residues",
                 len(cfg.site_residues))
        return
    if not t.ligand:
        return
    if "rmsd" not in cfg.analyses:
        return

    cache = cfg.outdir / "site.dat"
    frame = cfg.strip_ref if cfg.ref is not None else cfg.strip_traj(1)
    # the site is measured on one frame: if that frame was redone (another
    # reference, a re-simulated rep1) or the radius changed, so is the site
    # (F294)
    # --extra-ligand (F325): the pocket holds the WHOLE set, so the site is
    # the residues near ANY ligand of it. Without extra ligands the mask is the
    # one of always and nothing changes.
    site_lig = t.mask_ligand_set
    src = {"frame": file_sig(frame, cfg.work), "ligand": site_lig,
           "radius": cfg.site_radius}
    # with redo_stripped the cached site was computed on another solute
    # (e.g. without the crystal metal, F120)
    if cache.exists() and not cfg.force and not cfg.redo_stripped:
        cached = parse_residue_list(
            cache.read_text(encoding="utf-8").split("#")[0])
        reason = stale_reason(cache, src)
        if cached and not reason:
            cfg.site_residues = cached
            LOG.info("analyze: cached binding site: %d residues (--force to "
                     "recompute it)", len(cfg.site_residues))
            return
        if cached:
            LOG.warning("analyze: site.dat is not reused: %s. Recomputing the "
                        "binding site.", reason)
    out = cfg.data / "site_mask.dat"
    lig = site_lig
    s = (f"parm {_rel(cfg.strip_prmtop, cfg.work)}\n"
         f"trajin {_rel(frame, cfg.work)} 1 1 1\n"
         f"mask ({lig}<:{cfg.site_radius:g})&!({lig}) "
         f"maskout {_rel(out, cfg.work)}\n"
         "run\nquit\n")
    _cpptraj(cfg, "01b_site", s, tag="binding site")

    near = set(parse_mask_residues(out))
    cfg.site_residues = [r for r in t.protein if r in near]
    if len(cfg.site_residues) < SITE_MIN_RES:
        LOG.warning(
            "analyze: the binding site ended up with %d protein residue(s) "
            "closer than %.1f A to the ligand: not enough to define a local "
            "frame, skipping the RMSD referred to the site. If the ligand is on "
            "the surface or at an interface, raise --site-radius or pass the "
            "residues with --site-residues.",
            len(cfg.site_residues), cfg.site_radius)
        cfg.site_residues = []
        return

    LOG.info("analyze: binding site -> %d residues closer than %.1f A to the "
             "ligand: %s", len(cfg.site_residues), cfg.site_radius,
             ", ".join(_res_name(cfg, r) for r in cfg.site_residues[:15])
             + (" ..." if len(cfg.site_residues) > 15 else ""))
    cache.write_text(
        ",".join(map(str, cfg.site_residues))
        + f"\n# residues closer than {cfg.site_radius:g} A to the ligand "
          f"{site_lig} in the reference. Delete it (or run with --force) "
          "to recompute it.\n",
        encoding="utf-8", newline="\n")
    write_fingerprint(cache, src)


def netcdf_atoms(path: Path) -> int | None:
    """How many atoms a NetCDF trajectory has, reading only the header.

    It is needed to detect the trajectories written with `ntwprt`, which carry
    ONLY the solute: loading them with the full topology makes cpptraj abort
    with 'Number of atoms in NetCDF file (7483) does not match ... (60903)'.

    The classic NetCDF format (CDF-1 and CDF-2) is parsed, which is what AMBER
    writes, and only up to the list of dimensions -which is at the beginning- so
    it does not matter that the file weighs 18 GB. No dependencies: netCDF4 is
    not in the environment and it is not worth pulling it in to read one
    integer.

    Format: 'CDF' + version(1B) + numrecs(4B) + NC_DIMENSION tag (0x0A) +
    nelems(4B) + per dimension: name length(4B) + name (padded to 4) +
    size(4B). All big-endian."""
    import struct
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096)
    except OSError:
        return None
    if len(head) < 16 or head[:3] != b"CDF" or head[3] not in (1, 2):
        return None
    off = 8                                   # magic (4) + numrecs (4)
    tag, nelems = struct.unpack_from(">ii", head, off)
    off += 8
    if tag != 0x0A:                           # NC_DIMENSION
        return None
    for _ in range(nelems):
        if off + 4 > len(head):
            return None
        (length,) = struct.unpack_from(">i", head, off)
        off += 4
        name = head[off:off + length]
        off += length + (-length % 4)         # padded to a multiple of 4
        if off + 4 > len(head):
            return None
        (size,) = struct.unpack_from(">i", head, off)
        off += 4
        if name == b"atom":
            return size
    return None


def netcdf_frames(path: Path) -> int | None:
    """How many frames a classic NetCDF trajectory has, from its header.

    `numrecs` is the second 4-byte big-endian integer of the file (the same
    header `netcdf_atoms` walks): the number of records, which in an AMBER
    trajectory is the number of frames. A file left as STREAMING by an
    interrupted write carries 0xFFFFFFFF there, and a file that is not classic
    NetCDF (NetCDF-4/HDF5, .mdcrd) carries nothing: both come back None and
    the caller falls back to the per-chunk behaviour, saying so."""
    import struct
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
    except OSError:
        return None
    if len(head) < 8 or head[:3] != b"CDF" or head[3] not in (1, 2):
        return None
    (numrecs,) = struct.unpack_from(">I", head, 4)
    if numrecs in (0, 0xFFFFFFFF):
        return None
    return int(numrecs)


def _rel(p: Path, work: Path) -> str:
    """Path for a cpptraj .in: relative to the work dir when possible.

    cpptraj runs with cwd=work and its parser does not handle quotes, so paths
    with spaces have to be avoided; relative and short is the safest."""
    p = Path(p)
    try:
        return str(p.resolve().relative_to(Path(work).resolve())).replace(
            "\\", "/")
    except ValueError:
        return str(p).replace("\\", "/")


def _header(cfg: AnaCfg, *, with_ref: bool = True,
            extra_ref: bool = False) -> str:
    """Common header of the analysis .in files: stripped topology + reference.

    `extra_ref` adds the EXTERNAL structure of `--extra-ref` (F994), with its
    own topology: `reference <filename> ... [parm <name> | parmindex <#>]`
    (cpptraj.lyx, section `reference`). It goes under the tag
    `XTAL_TAG` so that an `rms` can name it without depending on the order
    the references were read in."""
    h = f"parm {_rel(cfg.strip_prmtop, cfg.work)}\n"
    if extra_ref and cfg.extra_ref is not None:
        parm = cfg.extra_ref_parm or cfg.extra_ref
        h += (f"parm {_rel(parm, cfg.work)}\n"
              f"reference {_rel(cfg.extra_ref, cfg.work)} "
              f"parm {_rel(parm, cfg.work)} {XTAL_TAG}\n")
    if with_ref and cfg.ref is not None:
        h += f"reference {_rel(cfg.strip_ref, cfg.work)} [ini]\n"
    return h


def _trajin_all(cfg: AnaCfg) -> str:
    return "".join(f"trajin {_rel(cfg.strip_traj(i), cfg.work)}\n"
                   for i in range(1, cfg.n_reps + 1))


#: COORDS set of `--rmsd-ref average` and tag of `--extra-ref` (F994)
AVG_SET = "AVG"
XTAL_TAG = "[xtal]"


def _ref_tag(cfg: AnaCfg) -> str:
    """How to refer to the reference in an 'rms' action.

    This is the ALIGNMENT reference (PCA, clustering): the structure every
    frame is put in the same frame of reference as. It does not follow
    `--rmsd-ref`, which chooses what the RMSD is MEASURED against."""
    return "ref [ini]" if cfg.ref is not None else "first"


def _rmsd_ref_tag(cfg: AnaCfg) -> str:
    """How the `rms` of the rmsd analysis names its reference (F994).

    cpptraj's reference keywords, verbatim from `help rms` of V7.6.2:
    `first | reference | ref <name> | refindex <#> | previous | reftraj
    <name>`. There is no `average` keyword: fitting to the average structure
    is the two-pass `average crdset <name>` + `run` + `rms ref <name>`
    documented in the `average` section, which is what `_average_pass`
    emits."""
    mode = getattr(cfg, "rmsd_ref", "start")
    if mode == "average":
        return f"ref {AVG_SET}"
    if mode in ("first", "previous"):
        return mode
    return _ref_tag(cfg)
