"""'continue' subcommand - a new production segment from a restart (F471).

The MD is run in batches: 100 ns, analyse, 100 ns more. Two ways in, one
single command:

* **extending a run of our own** (`molechestra continue -o work --add-ns 100`).
  The topology, the last restart of each replica and the production settings
  are taken from the work dir: the new chunks CARRY ON the numbering in the
  same `rep*/`, which is what makes `analyze` read the two batches as one
  trajectory;
* **from a prmtop and a restart from anywhere**
  (`molechestra continue --prmtop X.prmtop --rst last.rst --add-ns 100 -o seg`),
  even from another machine. The segment is self-contained: the topology and
  the starting restart are copied into it, and `analyze -o seg` works on it.

This stage only WRITES files (md.in + continue.sh + CONTINUE.json); running
them is `bash <segment>/continue.sh`, the same division of labour as
'md-inputs' and 'run'.

Nothing is assumed about the restart: `restart.check` aborts if it does not
belong to the topology, if it is truncated or if it has no velocities (see
molechestra/restart.py). How many ns came before is MEASURED from the .out of each
production piece, and a piece whose run did not finish is refused (F474). And
the time step is MEASURED on the prmtop handed over, not remembered from a
flag: `--hmr` replaces the topology with one that has the same number of atoms
and another dt.

SEEDS. Every production CHUNK gets its own `ig` (F485; the rule is in
molechestra/seeds.py): ig = s_r + k, with s_r the seed of the replica in this
segment (`SEED_STRIDE` above the base seed) and k the global chunk number.
Every value is written into continue.sh and down in `CONTINUE.json`. An Amber
restart carries coordinates, velocities, box and time, and NO state of the
pseudo-random generator, and every chunk is an engine call from a restart: a
chunk run with the same `ig` as the previous one replays the same stream of
Langevin random forces. Sindhikara et al. (2009) J. Chem. Theory Comput. 5,
1624, doi 10.1021/ct800573m, measured the trajectory synchronisation that
reusing a seed causes; their abstract names "sequential restart simulations"
among the situations where it happens.
"""

from __future__ import annotations

import json
import logging
import math
import re
from datetime import datetime
from pathlib import Path

from . import restart as restart_io
from . import seeds as seed_rule
from . import sitecheck
from .context import Ctx
from .errors import PreflightError
from .shell import copy_file, file_sha256, make_executable

LOG = logging.getLogger("molechestra")

TEMPLATES = Path(__file__).parent / "templates"

#: how much a segment moves the seeds. Larger than any default base seed
#: (11111 * k, k <= 9), so segment and replica never land on the same ig.
SEED_STRIDE = seed_rule.SEED_STRIDE

#: rep*/md.NNN.rst of a chunked production
RE_CHUNK_RST = re.compile(r"^md\.(\d+)\.rst$")


# --------------------------------------------------------------------------- #
# Entry point                                                                  #
# --------------------------------------------------------------------------- #
def continue_cmd(ctx: Ctx) -> Path:
    """Writes the next production segment. Returns the segment folder."""
    a = ctx.args
    work = ctx.work
    add_ns = getattr(a, "add_ns", None)
    if add_ns is None:
        raise PreflightError(
            "continue: --add-ns is required (how many ns to add to each "
            "replica). There is no default: how much more to simulate is not "
            "something molechestra can decide.")
    add_ns = float(add_ns)
    if add_ns <= 0:
        raise PreflightError(f"continue: --add-ns {add_ns} has to be > 0.")

    given = [Path(p) for p in (getattr(a, "rst", None) or [])]
    mode = "foreign" if given else "own"
    _refuse_gamd(ctx)
    if mode == "own":
        _warn_ignored(a)
    prmtop = _topology(ctx, mode)
    prmtop_source = prmtop.resolve()
    if mode == "own":
        _same_topology_as_before(ctx, prmtop)
        starts = _own_starts(ctx, prmtop)
    else:
        _guard_membrane(ctx, prmtop)
        starts = _foreign_starts(ctx, prmtop, given)
        # F480: from here on the segment uses ITS copy. The path the user
        # typed is relative to the folder they were in, and continue.sh runs
        # from the segment: pointing at it aborted on pmemd.cuda (the GPU station).
        prmtop = ctx.work / prmtop.name

    dt_ps, chunk_steps, previous = _timing(ctx, mode, add_ns)
    for s in starts:
        LOG.info("continue: %s starts from %s (%s, %d atoms, the file says "
                 "t = %s ps)", s["rep"], s["rst"], s["format"], s["natom"],
                 _ns(s["time_ps"]) if s["time_ps"] is not None else "nothing")
    chunk_ns = chunk_steps * dt_ps / 1000.0
    n_chunks = max(1, math.ceil(add_ns / chunk_ns - 1e-9))
    ns_added = n_chunks * chunk_ns
    if abs(ns_added - add_ns) > 1e-6:
        LOG.info("continue: %s ns were asked for and the chunk of this "
                 "segment is %s ns: %d chunks = %s ns are run (a segment has "
                 "ONE md.in; what is recorded is the %s ns that are run).",
                 _ns(add_ns), _ns(chunk_ns), n_chunks, _ns(ns_added),
                 _ns(ns_added))

    for s in starts:
        s["first_chunk"] = s["chunks_before"] + 1
    first = min(s["first_chunk"] for s in starts)
    segment = len(_history(ctx)) + 1
    tag = f"{segment:03d}"
    seeds = _seeds(ctx, a, len(starts), segment)
    # F485: one ig per CHUNK, not per segment (molechestra/seeds.py)
    chunk_nums = [list(range(s["first_chunk"], s["first_chunk"] + n_chunks))
                  for s in starts]
    chunk_table, chunk_raised = seed_rule.chunk_seeds(
        seeds, chunk_nums, used=_used_seeds(ctx) | set(seeds))
    chunk_rec = seed_rule.as_record([s["rep"] for s in starts], chunk_nums,
                                    chunk_table)
    engine = (getattr(a, "engine", None)
              or (ctx.state.data.get("stages", {}).get("md-inputs", {})
                  .get("extra", {}) or {}).get("engine")
              or "pmemd.cuda")

    seg = work / f"continue_{tag}"
    seg.mkdir(parents=True, exist_ok=True)
    md_in = _write_md_in(ctx, seg, mode, chunk_steps, dt_ps, chunk_ns,
                         n_chunks, segment, starts)
    _check_disang(work, md_in)

    script = seg / "continue.sh"
    script.write_text(_orchestrator(
        segment=segment, tag=tag, engine=engine, prmtop=prmtop, seg=seg,
        work=work, md_in=md_in, starts=starts, seeds=seeds,
        chunk_table=chunk_table, n_chunks=n_chunks),
        encoding="utf-8", newline="\n")
    make_executable(script)

    info = _record(ctx, seg, mode, segment, prmtop, starts, seeds, previous,
                   dt_ps, chunk_steps, chunk_ns, n_chunks, first, add_ns,
                   ns_added, engine, script, md_in,
                   prmtop_source=prmtop_source,
                   chunk_rec=chunk_rec, chunk_raised=chunk_raised)

    LOG.info("continue: segment %d written in %s: %d replica(s) x %d chunk(s) "
             "of %s ns = %s ns more per replica (chunks %03d..%03d), segment "
             "seeds %s", segment, seg.name, len(starts), n_chunks,
             _ns(chunk_ns), _ns(ns_added), first, first + n_chunks - 1,
             ", ".join(str(s) for s in seeds))
    LOG.info("continue: ig per chunk (%s): %s%s", seed_rule.RULE,
             "; ".join(f"{rep} " + ", ".join(f"{k}:{v}" for k, v in row.items())
                       for rep, row in chunk_rec.items()),
             f" ({chunk_raised} raised to avoid a repeat)"
             if chunk_raised else "")
    if info["ns_before"] is not None:
        LOG.info("continue: each replica had %s ns; after this segment it is "
                 "%s ns, which is %s + %s and NOT one continuous run "
                 "(CONTINUE.json and state.json say so).",
                 _ns(info["ns_before"]), _ns(info["ns_total"]),
                 _ns(info["ns_before"]), _ns(ns_added))
    elif mode == "own":
        # F489: replicas at different points, or some not measured. One
        # number for all of them would be false for some, so per replica.
        LOG.info("continue: ns per replica, before -> after this segment "
                 "(+%s each, NOT one continuous run): %s.", _ns(ns_added),
                 "; ".join(
                     f"{rep} {_ns(b)} -> {_ns(info['ns_total_by_replica'][rep])}"
                     " ns" if b is not None else f"{rep} not measured"
                     for rep, b in info["ns_before_by_replica"].items()))
    LOG.info("continue: run it with  bash %s",
             _rel(script, Path.cwd()) if _rel(script, Path.cwd()) else script)
    if mode == "own":
        LOG.info("continue: the new chunks go into the same rep*/ and carry "
                 "on the numbering, so 'molechestra analyze -o %s' reads the whole "
                 "production (the two batches) as one trajectory.", work.name)
    else:
        LOG.info("continue: 'molechestra analyze -o %s' measures THIS segment "
                 "only: the trajectory of the previous batch is not here. "
                 "To analyse them together pass both with --traj, the OLD "
                 "batch FIRST: this segment numbers its chunks from 001 again "
                 "and the order given is the time axis.", work.name)
    return seg


# --------------------------------------------------------------------------- #
# Topology and starting restarts                                               #
# --------------------------------------------------------------------------- #
#: ensemble flags that 'continue' does NOT apply in 'own' mode: the segment
#: copies the md.in of the batch being continued, which is the point (the two
#: halves of a production have to be the same simulation). dest -> flag.
_IGNORED_IN_OWN_MODE = {
    "thermostat": "--thermostat", "barostat": "--barostat",
    "gamma_ln": "--gamma-ln", "temp": "--temp", "ntwx": "--ntwx",
    "ntwr": "--ntwr", "ntpr": "--ntpr", "ntwe": "--ntwe",
    "ntwprt": "--ntwprt", "membrane": "--membrane", "replicas": "--replicas",
    "prod_ns": "--prod-ns",
}


def _warn_ignored(a) -> None:
    given = [flag for dest, flag in _IGNORED_IN_OWN_MODE.items()
             if getattr(a, dest, None) not in (None, False, "")]
    if given:
        LOG.warning(
            "continue: %s do NOT apply here. The segment runs with the md.in "
            "of the batch it continues (same ensemble, same frequencies, same "
            "number of replicas): changing them halfway would make the two "
            "halves different simulations. Use --add-ns and, if you really "
            "want another chunk length, --chunk-ns. To change the protocol, "
            "that is a NEW production ('molechestra md-inputs' + 'molechestra run').",
            ", ".join(sorted(given)))


def _refuse_gamd(ctx: Ctx) -> None:
    """GaMD is not continued from here (F471).

    `md-inputs --gamd` writes `gamd.in` with `irest_gamd=0`, i.e. the boost
    parameters are computed IN THAT RUN. Continuing a GaMD production needs
    `irest_gamd=1` plus the `gamd_restart.dat` it left, and the trajectory is
    `gamd.nc`, not `md.nc`. Carrying on with the md.in of the segment would
    run plain cMD, or recompute the boost from scratch, and the reweighting of
    `analyze --gamd` would be built on two different boosts without a word.
    """
    work = ctx.work
    evidence = sorted(p.name for p in work.glob("rep*/gamd.*"))
    if getattr(ctx.args, "gamd", False) or evidence or (work / "gamd.in").is_file():
        raise PreflightError(
            "continue: this work dir is a GaMD one and 'continue' does not "
            "continue GaMD.\n"
            "  The boost parameters of gamd.in are computed in the run that "
            "writes them (irest_gamd=0); carrying on needs irest_gamd=1 and "
            "the gamd_restart.dat of the previous run, and the trajectory is "
            "rep*/gamd.nc, not rep*/md.nc.\n"
            "  Running it anyway would reweight two different boosts as if "
            "they were one. See GAMD_README.md in the work dir.")


def _guard_membrane(ctx: Ctx, prmtop: Path) -> None:
    """Foreign mode: a bilayer is not continued with an isotropic barostat
    (F482).

    In 'own' mode the segment copies the md.in of the batch, ntp included. In
    foreign mode the md.in is built from the template, and `_barostat_block`
    only switches to ntp=3 with --membrane. The user who hands over a prmtop
    and a restart expects to carry on the run they had; with ntp=1 the box of
    a bilayer scales equally along the three axes and the membrane deforms
    (molechestra/membrane.py, point 1). The lipids are recognised with the same
    list of Lipid21 residues the rest of molechestra uses
    (`membrane.lipid_residues`).
    """
    from . import membrane

    lipids = membrane.lipid_residues()
    found = membrane.lipid_codes_in_prmtop(prmtop)
    asked = bool(getattr(ctx.args, "membrane", None))
    listed = ", ".join(f"{k} x{v}" for k, v in sorted(found.items()))
    # Lipid21 is MODULAR (membrane.is_bilayer): one single code is not a
    # bilayer.
    if found and not membrane.is_bilayer(found) and not asked:
        LOG.warning(
            "continue: %s carries %s, a Lipid21 code, and no other: it is "
            "taken as NOT a bilayer (a Lipid21 phospholipid is a head plus "
            "tails) and gets ntp=1. If it IS a membrane, pass --membrane.",
            prmtop.name, listed)
        return
    if found and not asked:
        raise PreflightError(
            f"continue: {prmtop.name} carries Lipid21 residues ({listed}): "
            "it is a bilayer, and without --membrane the segment would get "
            "the isotropic barostat (ntp=1), which deforms it.\n"
            "  Pass --membrane with the lipids of the bilayer (e.g. "
            "--membrane POPC). Here it only sets the ensemble, the same one "
            "'md-inputs --membrane' writes: ntp=3 (x-y coupled, z free) and "
            "the Berendsen barostat the Lipid21 paper recommends; --barostat "
            "overrides the latter.\n"
            "  If the run you are continuing used other settings, check its "
            "mdin: the segment should be the same simulation.")
    if asked and not found:
        LOG.warning(
            "continue: --membrane was given and %s has no Lipid21 lipid "
            "residue (%s): the segment gets the semi-isotropic barostat "
            "(ntp=3) because it was asked for, on a system that does not look "
            "like a bilayer.", prmtop.name, ", ".join(sorted(lipids)))
    if found and asked:
        LOG.info("continue: bilayer (%s) -> semi-isotropic barostat (ntp=3).",
                 ", ".join(sorted(found)))


def _topology(ctx: Ctx, mode: str) -> Path:
    given = getattr(ctx.args, "prmtop", None)
    if given:
        p = Path(given)
        if not p.is_file():
            raise PreflightError(f"continue: --prmtop {p} does not exist.")
        return p
    cand = [c for c in sorted(ctx.work.glob("*.prmtop"))
            if c.name != "strip.prmtop"]
    if not cand:
        raise PreflightError(
            f"continue: there is no *.prmtop in {ctx.work}.\n"
            "  Pass the topology with --prmtop (together with --rst, to "
            "continue a run that is not in this folder).")
    if len(cand) > 1:
        raise PreflightError(
            f"continue: there is more than one topology in {ctx.work} "
            f"({', '.join(c.name for c in cand)}): say which one with "
            "--prmtop. Continuing with the wrong one gives numbers all the "
            "same.")
    return cand[0]


def _own_starts(ctx: Ctx, prmtop: Path) -> list[dict]:
    """The last restart of each rep*/ of this work dir, with how many ns of
    production the replica has, MEASURED piece by piece (F474)."""
    reps = sorted((d for d in ctx.work.glob("rep*") if d.is_dir()),
                  key=lambda d: _natural(d.name))
    out = []
    for rep in reps:
        chunks = sorted(int(m.group(1)) for m in
                        (RE_CHUNK_RST.match(f.name) for f in rep.glob("md.*.rst"))
                        if m)
        # every production piece of the replica, in the order 'analyze'
        # concatenates them (F472): md.rst first, then the numbered chunks
        pieces = ([rep / "md.rst"] if (rep / "md.rst").is_file() else []) + [
            rep / f"md.{k:03d}.rst" for k in chunks]
        stopped = sitecheck.gate_stopped(rep)
        if chunks:
            last, n_before = rep / f"md.{chunks[-1]:03d}.rst", chunks[-1]
        elif pieces:
            last, n_before = rep / "md.rst", 1
        else:
            LOG.warning("continue: %s has no production restart (md.rst or "
                        "md.NNN.rst): that replica is left out.%s", rep.name,
                        _gate_note(rep, stopped))
            continue
        if stopped:
            _refuse_gated(ctx, rep, stopped, f"{rep.name}/{last.name}")
        start = _start(prmtop, last, rep.name, n_before, ctx.work)
        start.update(_measure_replica(rep, pieces))
        out.append(start)
    if not out:
        raise PreflightError(
            f"continue: there is no production finished in {ctx.work} "
            "(no rep*/md.rst and no rep*/md.NNN.rst).\n"
            "  'continue' extends a production that is already there. To run "
            "the first one: 'molechestra md-inputs' + 'molechestra run'.\n"
            "  To continue a run that lives somewhere else, pass --prmtop and "
            "--rst.")
    sizes = {s["chunks_before"] for s in out}
    if len(sizes) > 1:
        LOG.warning("continue: the replicas are not at the same point "
                    "(chunks done: %s). Each one carries on from ITS last "
                    "restart and numbers its new chunks from its own next "
                    "number, so none is left with a hole; they all get the "
                    "same number of chunks, so the ones that lag behind stay "
                    "behind.",
                    ", ".join(f"{s['rep']}={s['chunks_before']}" for s in out))
    if any(s["rst"].endswith("md.rst") for s in out):
        LOG.info("continue: the previous batch ran WITHOUT --chunk-ns, so it "
                 "left rep*/md.nc: that one counts as chunk 001 and the new "
                 "ones start at 002. 'analyze' loads md.nc first and then the "
                 "numbered ones.")
    return out


def _gate_note(rep: Path, rec: dict | None) -> str:
    """The F595 part of a warning: why a replica has no production."""
    if not rec:
        return ""
    return (f" The site gate of run_replicas.sh STOPPED it (F595, "
            f"{rep.name}/{sitecheck.GATE_RECORD}: verdict "
            f"'{rec.get('verdict')}' on {rec.get('rst')}): its free ligand "
            "left the site during the equilibration, or could not be "
            "measured.")


def _refuse_gated(ctx: Ctx, rep: Path, rec: dict, what: str) -> None:
    """F595: a replica the site gate stopped does not reach production
    through `continue` in silence. --no-site-gate lets it through, said."""
    msg = (f"continue: {what} belongs to a replica the site gate STOPPED "
           f"before its production (F595, {rep.name}/"
           f"{sitecheck.GATE_RECORD}: verdict '{rec.get('verdict')}' measured "
           f"on {rec.get('rst')}"
           + (f"; {rec['reason']}" if rec.get("reason") else "") + ").")
    if getattr(ctx.args, "no_site_gate", False):
        LOG.warning("%s --no-site-gate: continued on purpose all the same; "
                    "this production is not of the complex that was "
                    "prepared.", msg)
        return
    raise PreflightError(
        msg + "\n  Its free ligand left the site during the equilibration "
        "(or its position could not be measured): a production from there "
        "is not of the complex that was prepared.\n  To extend it anyway, "
        "on purpose: add --no-site-gate.")


def _measure_replica(rep: Path, pieces: list[Path]) -> dict:
    """{ns_before, pieces} of one replica, from the .out of each piece.

    What a piece ran is the time of its restart minus the time its .out says
    it began at, NOT nstlim x dt of an md.in: that is what was asked for, and a
    run killed between two restart writes (walltime) leaves a COMPLETE restart
    of an intermediate step that no check on the file can tell apart (F474).
    Summing the pieces also makes the count independent of the chunk length,
    which may have changed between segments (F475).

    Aborts if a piece verifiably did NOT finish: continuing from there would
    record ns that were not run, and the trajectory of that piece may carry
    frames written after its last restart, which the next chunk would repeat.
    A piece with no .out is not invented: ns_before is None and it is said.
    """
    measured = [restart_io.measure_run(p, p.with_suffix(".out"))
                for p in pieces]
    bad = [m for m in measured if m["finished"] is False]
    if bad:
        detail = "\n".join(
            f"  {rep.name}/{m['rst']}: {m['why']}"
            + (f"; that restart holds {_ns(round(m['ns'], 6))} ns"
               if m["ns"] is not None else "")
            for m in bad)
        head = (
            f"continue: a production run of {rep.name} did NOT finish, and "
            "its restart is complete all the same: the engine rewrites the "
            "WHOLE file every ntwr steps, so a run killed between two writes "
            "leaves a valid restart of an intermediate step."
            if any(m["problem"] == "unfinished" for m in bad) else
            f"continue: a production restart of {rep.name} is not the one "
            "its run wrote at its end (the .out finished at another time).")
        raise PreflightError(
            head + "\n" + detail + "\n"
            "  Carrying on from it would record the ns that were asked for "
            "and not those that were run, and its .nc may hold frames written "
            "after that restart, which the next chunk would repeat.\n"
            "  Run that piece again (for a production without --chunk-ns: "
            "'bash run_replicas.sh' with the same inputs), or, if you do want "
            "to carry on from that point, continue BY PATH into another "
            "folder (--prmtop + --rst + -o), which does not claim the ns "
            "before it.")
    unknown = [m for m in measured if m["ns"] is None]
    for m in unknown:
        LOG.warning("continue: %s/%s: %s. The ns this replica has could not "
                    "be measured: CONTINUE.json records them as null instead "
                    "of nstlim x dt.", rep.name, m["rst"], m["why"])
    ns = None if unknown else round(sum(m["ns"] for m in measured), 6)
    return {"ns_before": ns,
            "pieces": [{"rst": m["rst"], "out": m["out"],
                        "finished": m["finished"], "ns": m["ns"]}
                       for m in measured]}


def _foreign_starts(ctx: Ctx, prmtop: Path, given: list[Path]) -> list[dict]:
    """--rst: one restart per replica, copied into the segment's work dir so
    that it is self-contained (and so that what was continued from is still
    there in six months)."""
    work = ctx.work
    _foreign_target_is_free(ctx, prmtop, given)
    # EVERY pair is checked BEFORE copying anything: the message has to name
    # the file the user passed, and a segment folder must not be left with a
    # restart that was already rejected.
    checked = []
    for src in given:
        if not src.is_file():
            raise PreflightError(f"continue: --rst {src} does not exist.")
        # F595: the eq .rst of a replica the gate stopped, handed over by path
        rec = sitecheck.gate_stopped(src.parent)
        if rec and Path(str(rec.get("rst", ""))).name == src.name:
            _refuse_gated(ctx, src.parent, rec, f"--rst {src}")
        checked.append(restart_io.check(prmtop, src))

    work.mkdir(parents=True, exist_ok=True)
    here = work / prmtop.name
    if not here.exists() or not _same_file(here, prmtop):
        copy_file(prmtop, here)
        LOG.info("continue: %s copied into %s (the segment carries its own "
                 "topology).", prmtop.name, work)
    out = []
    for i, (src, r) in enumerate(zip(given, checked), 1):
        rep = work / f"rep{i}"
        rep.mkdir(exist_ok=True)
        dst = rep / "start.rst"
        if not dst.exists() or not _same_file(dst, src):
            copy_file(src, dst)
        out.append({"rep": rep.name, "rst": _rel(dst, work) or str(dst),
                    "rst_abs": str(dst.resolve()),
                    "source": str(src.resolve()),
                    "sha256": file_sha256(dst), "natom": r.natom, "format": r.fmt,
                    "time_ps": r.time_ps, "periodic": r.periodic,
                    "chunks_before": 0, "ns_before": None,
                    "source_run": _source_run(src)})
    return out


def _foreign_target_is_free(ctx: Ctx, prmtop: Path, given: list[Path]) -> None:
    """A segment by path goes into a folder with no production and no
    segment in it (F487).

    It numbers its chunks from 001 (chunks_before = 0, nothing is measured
    before it) and continue.sh skips every chunk whose .rst is already there.
    Into a folder that already ran, the script did not run a single step and
    CONTINUE.json/state.json recorded the ns all the same; on the way it
    overwrote rep*/start.rst, which the previous segment had recorded as its
    starting point, and the prmtop if it had the same name. Nothing is
    written before this check.
    """
    work = ctx.work
    problems = []
    hist = _history(ctx)
    if hist:
        problems.append(
            "it already holds segment(s) "
            + ", ".join(f"continue_{int(h.get('segment', 0)):03d}"
                        for h in hist)
            + " (state.json, meta.continuations)")
    done = sorted(_rel(p, work) or str(p) for p in work.glob("rep*/md*.rst")
                  if p.name == "md.rst" or RE_CHUNK_RST.match(p.name))
    if done:
        shown = ", ".join(done[:6]) + (f" (+{len(done) - 6})"
                                       if len(done) > 6 else "")
        problems.append(f"it already holds production restarts: {shown}")
    here = work / prmtop.name
    if here.is_file() and not _same_file(here, prmtop):
        problems.append(
            f"its {here.name} is another topology (sha256 "
            f"{file_sha256(here)[:16]}... against {file_sha256(prmtop)[:16]}... of "
            f"{prmtop}), and it would be overwritten")
    for i, src in enumerate(given, 1):
        dst = work / f"rep{i}" / "start.rst"
        if dst.is_file() and src.is_file() and not _same_file(dst, src):
            problems.append(
                f"its rep{i}/start.rst is another restart than {src}, and "
                "it would be overwritten")
    if problems:
        raise PreflightError(
            f"continue: --prmtop/--rst write a self-contained segment, and "
            f"{work} is not a free folder for one:\n"
            + "".join(f"  - {p}\n" for p in problems)
            + "  A segment by path numbers its chunks from 001 and its script "
            "skips every chunk whose .rst exists: here it would run nothing, "
            "or overwrite what an earlier segment recorded, and still record "
            "the ns as added.\n"
            "  Give ANOTHER folder with -o (a new one, or one with no "
            "production and no segment). To carry on from the last restart "
            f"of this one: --prmtop {work / prmtop.name} --rst <its last "
            "rep*/md.NNN.rst> -o <another folder>, and pass both folders to "
            "'analyze --traj', the older one first.")


def _source_run(src: Path) -> dict:
    """Did the run that wrote a foreign restart finish? (F474)

    Read from the .out with the same stem next to it (md.010.rst ->
    md.010.out), if there is one. It is NOT refused: the segment is
    self-contained and does not claim how many ns came before (ns_before is
    null), and carrying on from an intermediate point is a valid dynamics.
    But the user who passes the md.rst of a run killed at 30 of 50 ns
    believes they have 50, so it is said and recorded.
    """
    m = restart_io.measure_run(src, src.with_suffix(".out"))
    if m["finished"] is False:
        LOG.warning(
            "continue: the run that wrote %s did NOT finish: %s%s. Its "
            "restart is complete all the same (pmemd rewrites the whole file "
            "every ntwr steps), so the segment carries on from THAT point, "
            "not from the end that run was asked to reach. Recorded in "
            "CONTINUE.json (source_run).", src, m["why"],
            f"; that restart holds {_ns(round(m['ns'], 6))} ns of that run"
            if m["ns"] is not None else "")
    elif m["finished"] is None:
        LOG.warning("continue: %s. Whether the run that wrote %s finished, "
                    "or was killed between two restart writes (which leaves "
                    "a complete restart of an intermediate step), could not "
                    "be checked.", m["why"], src.name)
    return {"out": str(src.with_suffix(".out")) if m["out"] else None,
            "finished": m["finished"], "ns": m["ns"], "why": m["why"]}


def _start(prmtop: Path, rst: Path, rep: str, chunks_before: int,
           work: Path) -> dict:
    """Checks the restart against the topology and describes it."""
    r = restart_io.check(prmtop, rst)
    return {"rep": rep, "rst": _rel(rst, work) or str(rst),
            "rst_abs": str(rst.resolve()),
            "sha256": file_sha256(rst), "natom": r.natom, "format": r.fmt,
            "time_ps": r.time_ps, "periodic": r.periodic,
            "chunks_before": chunks_before}


# --------------------------------------------------------------------------- #
# Time step and chunk length                                                   #
# --------------------------------------------------------------------------- #
def _timing(ctx: Ctx, mode: str, add_ns: float) -> tuple[float, int, dict]:
    """(dt in ps, steps per chunk, what the previous batch was).

    In 'own' mode the chunk is the one ALREADY IN USE, read from the md.in of
    the work dir: not recomputed from --prod-ns, which is exactly what F470
    was about. `--chunk-ns` overrides it for this segment, loudly.
    """
    a = ctx.args
    previous: dict = {}
    md_in = ctx.work / "md.in"
    dt_ps = getattr(a, "dt", None)
    chunk_steps = None

    if mode == "own":
        if not md_in.is_file():
            raise PreflightError(
                f"continue: {md_in} is missing: it is the production input "
                "of the batch being continued, and the segment copies it so "
                "that the new chunks run with exactly the same settings.\n"
                "  Run 'molechestra md-inputs' in this folder, or continue by "
                "path into another folder: --prmtop + --rst + -o <another "
                "folder> (a segment by path does not go into a folder that "
                "already holds a production, F487).")
        # The chunk IN USE is the one of the last segment, if there was one:
        # a segment written with --chunk-ns changed it, and going back to the
        # one of work/md.in would switch the length again without a word
        # (F475).
        last = _last_own_segment(ctx)
        if last is not None and last.get("chunk_steps") and last.get("dt_ps"):
            nstlim, dt_in = int(last["chunk_steps"]), float(last["dt_ps"])
            src = f"continue_{int(last['segment']):03d}/CONTINUE.json"
        else:
            text = md_in.read_text(encoding="utf-8")
            nstlim = _field(text, "nstlim")
            dt_in = _field(text, "dt", real=True)
            src = md_in.name
            if nstlim is None or dt_in is None:
                raise PreflightError(
                    f"continue: nstlim/dt could not be read from {md_in}.")
        previous = {"nstlim": int(nstlim), "dt_ps": float(dt_in),
                    "chunk_ns": int(nstlim) * float(dt_in) / 1000.0,
                    "source": src}
        LOG.info("continue: the chunk in use is %s ns (nstlim %d x dt %s ps, "
                 "from %s).", _ns(previous["chunk_ns"]), int(nstlim),
                 _ns(float(dt_in)), src)
        if dt_ps is not None and abs(float(dt_ps) - float(dt_in)) > 1e-12:
            LOG.warning(
                "continue: --dt %s ps and the batch being continued ran with "
                "%s ps. The segment runs with the one asked for, and the "
                "chunk keeps its %d steps, so it lasts %s ns instead of %s. "
                "Changing the time step in the middle of a production is a "
                "change of protocol: it goes into CONTINUE.json.",
                _ns(float(dt_ps)), _ns(float(dt_in)), int(nstlim),
                _ns(int(nstlim) * float(dt_ps) / 1000.0),
                _ns(int(nstlim) * float(dt_in) / 1000.0))
        dt_ps = float(dt_ps) if dt_ps is not None else float(dt_in)
        chunk_steps = int(nstlim)

    hmr = restart_io.hmr_in_prmtop(_topology(ctx, mode))
    if dt_ps is None:
        from .s11_mdinputs import DEFAULT_DT_PS, HMR_DT_PS
        dt_ps = HMR_DT_PS if hmr else DEFAULT_DT_PS
        LOG.info("continue: dt = %s ps, from the MASSES of the topology "
                 "(%srepartitioned). --dt overrides it.", _ns(dt_ps),
                 "" if hmr else "not ")
    elif hmr is not None:
        from .s11_mdinputs import DEFAULT_DT_PS, HMR_DT_PS
        expected = HMR_DT_PS if hmr else DEFAULT_DT_PS
        if abs(float(dt_ps) - expected) > 1e-9:
            LOG.warning(
                "continue: dt = %s ps and the topology is %srepartitioned "
                "(HMR), where %s ps is what goes with it. A repartitioned "
                "prmtop and one that is not have the SAME number of atoms: "
                "nothing else is going to warn you.",
                _ns(dt_ps), "" if hmr else "NOT ", _ns(expected))

    chunk_ns = getattr(a, "chunk_ns", None)
    if chunk_ns:
        if float(chunk_ns) <= 0:
            raise PreflightError("--chunk-ns has to be > 0 (or be left out).")
        steps = round(float(chunk_ns) * 1000.0 / float(dt_ps))
        if chunk_steps is not None and steps != chunk_steps:
            LOG.info("continue: --chunk-ns %s: the chunks of THIS segment are "
                     "%s ns, and those of the previous batch were %s ns. The "
                     "ones already done are not touched.", _ns(float(chunk_ns)),
                     _ns(steps * float(dt_ps) / 1000.0),
                     _ns(previous.get("chunk_ns", 0.0)))
        chunk_steps = steps
    if chunk_steps is None:
        chunk_steps = round(add_ns * 1000.0 / float(dt_ps))
    return float(dt_ps), int(chunk_steps), previous


def _field(text: str, name: str, real: bool = False):
    m = re.search(rf"\b{name}\s*=\s*([0-9.eEdD+-]+)", text)
    if not m:
        return None
    try:
        return float(m.group(1)) if real else int(float(m.group(1)))
    except ValueError:                                        # pragma: no cover
        return None


# --------------------------------------------------------------------------- #
# md.in of the segment                                                         #
# --------------------------------------------------------------------------- #
def _write_md_in(ctx: Ctx, seg: Path, mode: str, chunk_steps: int,
                 dt_ps: float, chunk_ns: float, n_chunks: int, segment: int,
                 starts: list[dict]) -> Path:
    dst = seg / "md.in"
    label = (f"Segment {segment}: {_ns(chunk_ns)} ns per chunk x {n_chunks} "
             f"chunk(s), continued from "
             f"{', '.join(s['rst'] for s in starts)} "
             f"[ig is replaced per replica and chunk by continue.sh]")
    if mode == "own":
        text = (ctx.work / "md.in").read_text(encoding="utf-8")
        lines = text.splitlines()
        lines[0] = label
        text = "\n".join(lines) + "\n"
        text = re.sub(r"\bnstlim\s*=\s*\d+", f"nstlim={chunk_steps}", text)
        text = re.sub(r"\bdt\s*=\s*[0-9.]+", f"dt={_num(dt_ps)}", text)
        if "IG_PLACEHOLDER" not in text:
            raise PreflightError(
                f"continue: {ctx.work / 'md.in'} does not carry "
                "IG_PLACEHOLDER: it is not an md.in written by molechestra (the "
                "seed of each replica is substituted there).")
    else:
        from .s11_mdinputs import (BERENDSEN_TAU, DEFAULT_CUT, MEMBRANE_CUT,
                                   MEMBRANE_SKINNB, MEMBRANE_TAUP,
                                   _barostat_block, _ensemble_opts,
                                   _thermostat_block)
        a = ctx.args
        thermostat, barostat, gamma_ln, temp = _ensemble_opts(a)
        membrane = bool(getattr(a, "membrane", None))
        tmpl = (TEMPLATES / "md.in.tmpl").read_text(encoding="utf-8")
        # F521/F525: a bilayer continues with the same taup, cutoff and skin
        # as the md.in that md-inputs writes for it (one source: s11)
        text = tmpl.format(
            nstlim=chunk_steps, prod_label=label, iwrap=1, dt=_num(dt_ps),
            temp=_num(temp),
            thermostat=_thermostat_block(thermostat, gamma_ln,
                                         BERENDSEN_TAU["md"]),
            barostat=_barostat_block(barostat,
                                     MEMBRANE_TAUP if membrane
                                     else BERENDSEN_TAU["md"],
                                     membrane=membrane),
            cut=_num(MEMBRANE_CUT if membrane else DEFAULT_CUT),
            skinnb=_num(MEMBRANE_SKINNB if membrane else 1.0),
            ntpr=_opt(a, "ntpr", 1000), ntwr=_opt(a, "ntwr", 1000),
            ntwx=_opt(a, "ntwx", 1000), ntwe=_opt(a, "ntwe", 1000),
            ntwprt="")
        if getattr(a, "restraint", None) or getattr(a, "restraints_file", None):
            raise PreflightError(
                "continue: user restraints (--restraint/--restraints-file) "
                "are not resolved here: their iat= are atom numbers of ONE "
                "topology.\n"
                "  Prepare them with 'molechestra md-inputs' on the system and "
                "continue that work dir (without --rst), which copies its "
                "md.in with the restraints already in it.")
    dst.write_text(text, encoding="utf-8", newline="\n")
    return dst


def _opt(a, name: str, default):
    v = getattr(a, name, None)
    return default if v is None else v


def _check_disang(work: Path, md_in: Path) -> None:
    """If the production carries user restraints, the DISANG file has to be
    where the engine is going to look for it (the work dir): the .in names it
    by a relative path."""
    text = md_in.read_text(encoding="utf-8")
    m = re.search(r"DISANG\s*=\s*(\S+)", text)
    if not m:
        return
    name = m.group(1)
    if not (work / name).is_file():
        raise PreflightError(
            f"continue: the production carries user restraints and "
            f"{work / name} is missing (the md.in names it as DISANG={name} "
            "and the engine resolves it against the folder it runs in).\n"
            "  Run 'molechestra md-inputs' in this work dir, which writes it.")
    LOG.info("continue: the segment keeps the user restraints of the previous "
             "batch (DISANG=%s). The production is restrained, as it was.",
             name)


# --------------------------------------------------------------------------- #
# Seeds                                                                        #
# --------------------------------------------------------------------------- #
def _seeds(ctx: Ctx, a, n: int, segment: int) -> list[int]:
    """One ig per replica, different from every one already used.

    See the module docstring: the restart does not carry the state of the
    generator, so repeating ig replays the same stream of random forces
    (Sindhikara 2009). `--seeds` wins, as always.
    """
    from .s11_mdinputs import _parse_seeds

    used = _used_seeds(ctx)
    base = (ctx.state.data.get("stages", {}).get("md-inputs", {})
            .get("extra", {}) or {}).get("seeds") or []

    if getattr(a, "seeds", None):
        seeds = _parse_seeds(a.seeds, n)
        clash = sorted(set(seeds) & used)
        if clash:
            LOG.warning("continue: --seeds repeats %s, which this system has "
                        "already used. They are kept as the s_r of this "
                        "segment, but no chunk runs with them: each chunk "
                        "runs with s_r + k, raised if that ig was already "
                        "used (F485; a repeated ig would replay the same "
                        "Langevin forces, Sindhikara 2009, doi "
                        "10.1021/ct800573m).", clash)
        return seeds

    base = [int(s) for s in base] or _parse_seeds(None, n)
    while len(base) < n:
        base.append(11111 * (len(base) + 1))
    seeds = []
    for b in base[:n]:
        cand = b + SEED_STRIDE * segment
        while cand in used or cand in seeds:
            cand += 1
        seeds.append(cand)
    LOG.info("continue: seeds of this segment (s_r of the rule per chunk): "
             "%s (%d ig already recorded for this system). A restart does "
             "not carry the state of the random number generator: a chunk "
             "with the same ig as the previous one would repeat the same "
             "Langevin forces (Sindhikara et al. 2009, doi "
             "10.1021/ct800573m).",
             ", ".join(str(s) for s in seeds), len(used))
    return seeds


def _used_seeds(ctx: Ctx) -> set[int]:
    """Every ig this system has recorded: the replica seeds of md-inputs, the
    ig of each of its heat/eq stages (F486) and of each of its production
    chunks (F485), and the same for every segment of 'continue'. Records
    older than F485/F486 have no chunk_seeds/equil_seeds; their chunks and
    stages ran with the replica/segment seed, which is in the set already."""
    used: set[int] = set()
    extra = (ctx.state.data.get("stages", {}).get("md-inputs", {})
             .get("extra", {}) or {})
    used.update(int(s) for s in extra.get("seeds") or [])
    used |= seed_rule.recorded(extra.get("chunk_seeds"))
    used |= seed_rule.recorded(extra.get("equil_seeds"))
    for h in _history(ctx):
        used.update(int(s) for s in h.get("seeds", []))
        used |= seed_rule.recorded(h.get("chunk_seeds"))
    return used


# --------------------------------------------------------------------------- #
# Orchestrator and record                                                      #
# --------------------------------------------------------------------------- #
def _orchestrator(*, segment: int, tag: str, engine: str, prmtop: Path,
                  seg: Path, work: Path, md_in: Path, starts: list[dict],
                  seeds: list[int], chunk_table: list[list[int]],
                  n_chunks: int) -> str:
    tmpl = (TEMPLATES / "continue.sh.tmpl").read_text(encoding="utf-8")
    # Relative to the work dir (the script cd's there) when it is inside it;
    # otherwise ABSOLUTE: a relative path is relative to the folder the user
    # was in, not to the one the script runs from (F480).
    prmtop_rel = _rel(prmtop, work) or Path(prmtop).resolve().as_posix()
    return (tmpl
            .replace("__SEGMENT__", str(segment))
            .replace("__SEG_TAG__", tag)
            .replace("__ENGINE__", engine)
            .replace("__PRMTOP__", prmtop_rel)
            .replace("__IN__", _rel(md_in, work) or str(md_in))
            .replace("__NCHUNK__", str(n_chunks))
            .replace("__FIRSTS__",
                     " ".join(str(s["first_chunk"]) for s in starts))
            .replace("__REPS__", " ".join(f'"{s["rep"]}"' for s in starts))
            .replace("__STARTS__", " ".join(f'"{s["rst"]}"' for s in starts))
            .replace("__SEEDS__", " ".join(str(s) for s in seeds))
            .replace("__CHUNK_SEEDS__",
                     " ".join(str(v) for row in chunk_table for v in row)))


def _record(ctx: Ctx, seg: Path, mode: str, segment: int, prmtop: Path,
            starts: list[dict], seeds: list[int], previous: dict,
            dt_ps: float, chunk_steps: int, chunk_ns: float, n_chunks: int,
            first: int, add_ns: float, ns_added: float, engine: str,
            script: Path, md_in: Path, *, chunk_rec: dict,
            chunk_raised: int, prmtop_source: Path | None = None) -> dict:
    """CONTINUE.json + state.json. Six months later it has to be possible to
    reconstruct that 200 ns are 100 + 100 and not one continuous run."""
    old_ns = previous.get("chunk_ns")
    # How many ns each replica had is MEASURED (F474/F475): in 'own' mode
    # `_measure_replica` already summed, piece by piece, the time of each
    # restart minus the time its .out says the run began at. Not chunks x
    # chunk length: that is what was asked for, it breaks when a segment
    # changed the chunk, and a run killed between two restart writes leaves a
    # complete restart that does not hold the ns of its label. Continuing
    # from somebody else's restart, molechestra does not know how many ns came
    # before, and it says so (null) instead of guessing.
    # F489: per replica. The single `ns_before` is kept only when it is TRUE
    # for every replica (all measured and equal); with replicas at different
    # points the minimum used to be recorded and logged as "each replica had".
    by_rep = {s["rep"]: s.get("ns_before") for s in starts}
    known = set(by_rep.values())
    ns_before = (next(iter(known)) if len(known) == 1 and None not in known
                 else None)
    total_by_rep = {rep: (round(b + ns_added, 6) if b is not None else None)
                    for rep, b in by_rep.items()}

    info = {
        "mode": mode,
        "segment": segment,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "molechestra_work": str(ctx.work),
        "engine": engine,
        "prmtop": {"path": str(prmtop.resolve()), "name": prmtop.name,
                   "source": str(prmtop_source or prmtop.resolve()),
                   "sha256": file_sha256(prmtop),
                   "hmr": restart_io.hmr_in_prmtop(prmtop)},
        "dt_ps": dt_ps, "chunk_steps": chunk_steps, "chunk_ns": chunk_ns,
        "chunks": n_chunks, "first_chunk": first,
        "last_chunk": first + n_chunks - 1,
        "ns_requested": add_ns, "ns_added": ns_added,
        "ns_before": ns_before,
        "ns_total": (ns_before + ns_added) if ns_before is not None else None,
        "ns_before_by_replica": by_rep,
        "ns_total_by_replica": total_by_rep,
        "previous_chunk_ns": old_ns,
        # the s_r of each replica in this segment; the ig each chunk really
        # runs with is chunk_seeds (F485)
        "seeds": seeds,
        "chunk_seeds": chunk_rec,
        "chunk_seed_rule": seed_rule.RULE,
        "chunk_seeds_raised": chunk_raised,
        "replicas": starts,
        "md_in": md_in.name, "script": script.name,
    }
    (seg / "CONTINUE.json").write_text(json.dumps(info, indent=2),
                                       encoding="utf-8", newline="\n")
    hist = _history(ctx)
    hist.append(info)
    ctx.state.set_meta(continuations=hist)
    ctx.state.record("continue",
                     inputs=[Path(s["rst_abs"]) for s in starts],
                     outputs=[md_in, script, seg / "CONTINUE.json"],
                     extra=info)
    return info


def _history(ctx: Ctx) -> list[dict]:
    return list((ctx.state.data.get("meta") or {}).get("continuations") or [])


def _last_own_segment(ctx: Ctx) -> dict | None:
    own = [h for h in _history(ctx) if h.get("mode") == "own"]
    return own[-1] if own else None


def _same_topology_as_before(ctx: Ctx, prmtop: Path) -> None:
    """Own mode: the prmtop has to be the one the previous segment ran with
    (F476).

    The geometry check of restart.py cannot see a topology with the same
    atoms and bonds and other parameters (other charges, another force
    field): the restarts fit it all the same. The sha256 that the previous
    segment recorded can, and it used to be only recorded. A prmtop
    regenerated with tleap is also refused even if nothing changed in it
    (tleap writes the date in %VERSION): there is no way to tell that apart
    from the file alone, and the two halves of one production must have run
    with the same topology.
    """
    last = _last_own_segment(ctx)
    if last is None:
        return
    before = (last.get("prmtop") or {}).get("sha256")
    if not before:
        return
    now = file_sha256(prmtop)
    if now != before:
        raise PreflightError(
            f"continue: {prmtop.name} is not the topology segment "
            f"{last.get('segment')} ran with: its sha256 is {now[:16]}... and "
            f"continue_{int(last.get('segment', 0)):03d}/CONTINUE.json "
            f"recorded {before[:16]}...\n"
            "  Restarts are checked against the topology by the geometry of "
            "the bonds with hydrogen, and that does NOT see other charges or "
            "another force field on the same atoms: the sha256 is what does.\n"
            "  Put back the prmtop that ran (its path is in that "
            "CONTINUE.json). If the change is intended, that is a NEW "
            "production, or a segment by path into another folder (--prmtop "
            "+ --rst + -o).")


# --------------------------------------------------------------------------- #
# Small helpers                                                                #
# --------------------------------------------------------------------------- #
def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve() or (
            a.stat().st_size == b.stat().st_size and file_sha256(a) == file_sha256(b))
    except OSError:                                           # pragma: no cover
        return False


def _rel(p: Path, base: Path) -> str:
    try:
        return Path(p).resolve().relative_to(Path(base).resolve()).as_posix()
    except ValueError:
        return ""


def _natural(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _ns(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{float(v):g}"


def _num(v: float) -> str:
    from .s11_mdinputs import _num as n
    return n(v)
