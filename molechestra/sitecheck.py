"""Did the ligand stay in the site during the equilibration? (F461)

THE PROBLEM. A ligand without positional restraints (`--unrestrained-ligand`,
F446-F449) can leave the pocket BEFORE production starts, and
`run_replicas.sh` goes from the equilibration straight into the 50 ns without
pausing: by the time anybody reads the warning, the production has already
run. That a molecule moves during a restrained equilibration is measured in
this project: in the 1CA2 control of F383 an unrestrained water MOVED AWAY
from the Zn in the second equilibration stage in 3 of 3 replicas, from 2.087 A
to 6.4 / 4.3 / 3.07 A, with the solute still held at 2 kcal/mol A^2
(ANALISIS.md, F383). Two honest caveats about that precedent: losing the
coordination of a metal is not the same as leaving the site -at 3.07 A that
water still had contacts-, and this check would not have measured it anyway,
because a kept crystal water is WAT: `multilig` forbids it as a ligand resname
(F366, `resnames.RESERVED`) and, even if it were forced past that, cpptraj
excludes the solvent from the masks of `nativecontacts` ("Mask selection will
not include solvent"), so the mask would select nothing and the replica would
come back `not_checked`. It is the reason to look, not an example of what this
check catches. There is no measured example of the latter yet.

WHAT IT DOES. It compares the contacts the ligand has in the STARTING geometry
(the `.inpcrd`, before minimisation, heating and equilibration) with the ones
it still has in the LAST `.rst` of the equilibration, which is the structure
that enters production. This check MARKS the result; it does not stop
anything (project decision, 2026-11-28: stopping would break chained
queues). The mark goes to `site_check.json`, next to the run, and `analyze`
puts it at the top of SUMMARY.md and of the HTML report, which is where it
gets read anyway.

THE GATE (F595, project decision of 2026-12-09). For a ligand left out of
the restraints with `--unrestrained-ligand`, `run_replicas.sh` now runs the
SAME measurement on each replica between its last eq stage and its
production (`gate_main`, called by the script with `python3`), and does not
run the production of a replica whose free ligand left - or whose position
could not be measured. The other replicas carry on; the script exits with
`GATE_EXIT` at the end. Same criterion, same threshold, same code: `gate`
only calls `_script`, `_run_cpptraj` and `_read_replica` of this module.
`--no-site-gate` (md-inputs) or `SKIP_SITE_GATE=1` (environment) turn it off
on purpose, and that is written down too.

THE CRITERION. Contacts, not a distance in angstroms: a threshold in A would
be a number with no source, and this project does not invent numbers. A ligand
is declared to have LEFT when it keeps <= `RETAINED_MIN` of the residues it
was in contact with at the start. The 10 % is the project decision of
2026-11-28 ("when it breaks 90 % of the contacts with the residues we take it
to have separated"); it has NO bibliographic source and none is claimed.

WHAT A CONTACT IS. The one the `contacts` analysis already defines: cpptraj's
`nativecontacts` action between heavy atoms (`!@/H`, by element: F982) at
`constants.LIG_CONTACT_DISTANCE`, ligand against protein + cofactor, with the
native set taken from the reference (`ref [ini]` = the `.inpcrd`). Inventing a
second cut-off would be inventing a second definition of contact. The ratio
makes the verdict insensitive to the cut-off while `retained` sits in the
middle, but NOT in the regime where it actually fires: with the N of a real
pocket (10 in the 5G6R run), `retained <= 10 %` means "at most one residue
left", and there the 4.5 A IS the criterion (scientific review of
2026-11-28). It is the project's own cut-off, with no bibliographic source.

The environment is protein + cofactor, as in `contacts`: a crystal metal or
het group that is not part of a bonded model falls in `topo.others` and does
NOT count as contact, so a ligand held by a metal alone can be marked `left`.

IT IS FOR EVERY LIGAND, not only the one that was asked for unrestrained
(project decision, 2026-11-28): a restrained ligand that left is a worse
piece of news, not a better one.

WHEN IT CANNOT BE DONE it says so, per replica, with the reason. A check that
stays quiet when it did not run is worse than no check.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from .analysis.constants import HEAVY_ATOMS, LIG_CONTACT_DISTANCE
from .defaults import value

LOG = logging.getLogger("molechestra")

#: cut-off (A) between heavy atoms of a contact. ONE definition, the one the
#: `contacts` analysis already uses.
CONTACT_DISTANCE = LIG_CONTACT_DISTANCE

#: fraction of the starting contacts a ligand has to keep NOT to be marked as
#: having left. molechestra/defaults.py carries the number and its source.
RETAINED_MIN = value("site_contacts_retained_min")

#: where the 10 % comes from. It travels inside site_check.json: a verdict
#: whose criterion the reader cannot check is not a result.
SOURCE = ("project decision, 2026-11-28: 'when it breaks 90 % of the "
          "contacts with the residues we take it to have separated'. No "
          "bibliographic source is claimed for it.")

#: the file left next to the run
FILENAME = "site_check.json"

#: folder with the cpptraj inputs, logs and raw data of the check
WORKDIR = "site_check"

_RE_EQ = re.compile(r"^eq(\d+)\.rst$", re.IGNORECASE)
_RE_REP = re.compile(r"^rep(\d+)$", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# The criterion                                                                #
# --------------------------------------------------------------------------- #
def _resname_of(topo, res: int) -> str:
    """'ALA12' instead of a bare '12'.

    F32 of this project: a table of residue NUMBERS says nothing to anybody,
    and the numbers are the prmtop's, not the crystal's.
    """
    names = list(getattr(topo, "resnames", None) or [])
    if 1 <= res <= len(names):
        return f"{names[res - 1]}{res}"
    return str(res)


def _verdict(kept: int, start: int):
    """(retained, verdict) of ONE molecule."""
    if not start:
        # with no contact in the reference there is no fraction to compute: it
        # is not "it left", it is "there is nothing to compare"
        return None, "no_contacts"
    retained = kept / start
    return (round(retained, 4),
            "left" if retained <= RETAINED_MIN else "in_site")


def retention(natives, name=None, expected: int | None = None) -> dict:
    """From the native contacts of cpptraj to the verdict.

    `natives` = [(ligand residue, environment residue, Frac), ...], one entry
    per NATIVE atom pair, which is what `writecontacts` writes (including the
    pairs with Frac 0: that is why their count is the N of the reference).
    Over a single frame Frac is 0 or 1, so "Frac > 0" is "still in contact".

    The criterion counts RESIDUES, which is what the decision says ("the
    contacts with the residues"): a residue that keeps one of its five atom
    pairs is still in contact with the ligand. The atom-pair counts go in the
    result as well, because they are what cpptraj actually measured.

    ONE VERDICT PER COPY. `--n-lig-copies` puts the same resname in several
    sites and `--unrestrained-ligand` frees all of them, so the mask covers
    every copy. Pooling their residues would let three copies that stayed
    cover for one that left and the report would say "every ligand stayed"
    (scientific review of 2026-11-28). They are grouped by ligand residue,
    each gets its own verdict, and the ligand's verdict is the worst of them.
    `expected` is how many copies the topology has: a copy with NO native
    contact at all never appears in `writecontacts`, so without being told it
    would quietly drop out of the report instead of being declared unjudged.

    Careful with the totals when there is more than one copy: `retained` is
    pooled (all the residues of all the copies) while `verdict` is the worst
    copy's, so a `left` with a high `retained` is not a contradiction - read
    `copies`. And `residues_kept`/`residues_lost` are the copies' lists one
    after another, NOT a set: a residue can repeat, and it can be in both
    lists when one copy kept it and another lost it.
    """
    per_copy: dict[int, dict[int, bool]] = {}
    n_atom_pairs = kept_pairs = 0
    for lig, res, frac in natives:
        n_atom_pairs += 1
        present = frac > 0
        kept_pairs += 1 if present else 0
        d = per_copy.setdefault(lig, {})
        d[res] = d.get(res, False) or present

    copies: list[dict] = []
    kept_names: list = []
    lost_names: list = []
    n_start = n_kept = 0
    for lig in sorted(per_copy):
        d = per_copy[lig]
        kept = sorted(r for r, ok in d.items() if ok)
        lost = sorted(r for r, ok in d.items() if not ok)
        n_start += len(d)
        n_kept += len(kept)
        kept_names += [name(r) if name else r for r in kept]
        lost_names += [name(r) if name else r for r in lost]
        ret, verdict = _verdict(len(kept), len(d))
        copies.append({"ligand_residue": name(lig) if name else lig,
                       "residues_start": len(d), "residues_end": len(kept),
                       "retained": ret, "verdict": verdict})
    out = {
        "residues_start": n_start,
        "residues_end": n_kept,
        "contacts_start": n_atom_pairs,
        "contacts_end": kept_pairs,
        # prmtop residue numbers (with their resname when `name` is given).
        # With several copies these are the copies' lists CONCATENATED, not a
        # set: a residue can repeat and can be in both lists. The exact
        # per-copy figures are in `copies`.
        "residues_kept": kept_names,
        "residues_lost": lost_names,
        "copies": copies,
        # how many molecules of this resname the topology has, and how many of
        # them had no contact at all in the reference (they are NOT in
        # `copies`: cpptraj does not write a native contact that never was)
        "copies_expected": expected if expected is not None else len(copies),
        "copies_without_contacts": (max(0, expected - len(copies))
                                    if expected is not None else 0),
    }
    out["retained"], _ = _verdict(n_kept, n_start)
    judged = [c["verdict"] for c in copies if c["retained"] is not None]
    out["verdict"] = ("no_contacts" if not judged else
                      "left" if "left" in judged else "in_site")
    return out


# --------------------------------------------------------------------------- #
# Running cpptraj                                                              #
# --------------------------------------------------------------------------- #
def _rel(p, work) -> str:
    """Path for a cpptraj .in, relative to the work dir when possible."""
    from .analysis.cpptraj import _rel as rel
    return rel(Path(p), Path(work))


def _script(work: Path, prmtop: Path, inpcrd: Path, rst: Path,
            blocks: list[tuple[str, str, str]]) -> str:
    """The cpptraj input of one replica.

    `blocks` = [(resname, ligand mask, environment mask), ...]: one
    `nativecontacts` action per ligand, all over the same single frame.
    """
    s = (f"# F461: contacts of each ligand at the start ({inpcrd.name}) "
         f"against the end of the equilibration ({rst.name})\n")
    s += f"parm {_rel(prmtop, work)}\n"
    s += f"reference {_rel(inpcrd, work)} [ini]\n"
    s += f"trajin {_rel(rst, work)}\n\n"
    # The shape of the call is the one of `_ana_natcontacts`, which is the
    # only invocation of this action with a reference that has been run for
    # real (1UBQ, PROJECT.md §5.28): named dataset, byresidue, distance, ref,
    # out + writecontacts + resout. Only the masks and the cut-off change.
    for rn, lig, env in blocks:
        d = f"{WORKDIR}/{rst.parent.name}_{rn}"
        s += (f"nativecontacts name sc_{rn} {lig}{HEAVY_ATOMS} "
              f"{env}{HEAVY_ATOMS} "
              f"byresidue distance {CONTACT_DISTANCE} ref [ini] \\\n"
              f"  out {d}.dat writecontacts {d}_natives.dat "
              f"resout {d}_res.dat\n")
    s += "run\nquit\n"
    return s


def _environment(topo) -> str:
    """What the ligand's contacts are counted against: protein + cofactor,
    as in `contacts`. One expression for the check (F461) and the gate
    (F595)."""
    return topo.mask_protein + (f",{topo.mask_cofactor.lstrip(':')}"
                                if topo.cofactor else "")


def _clear_outputs(work: Path, rep: str, blocks) -> None:
    """Deletes the writecontacts of an earlier measurement of `rep`.

    `_read_replica` reads whatever `<rep>_<RESNAME>_natives.dat` it finds: a
    cpptraj that failed without writing it would otherwise hand back the
    verdict of the PREVIOUS run (F595: the gate re-measures on every
    relaunch, so a stale file there would be read as today's answer)."""
    for rn, _lig, _env in blocks:
        for suffix in (".dat", "_natives.dat", "_res.dat"):
            (Path(work) / WORKDIR / f"{rep}_{rn}{suffix}").unlink(
                missing_ok=True)


def _run_cpptraj(work: Path, cpptraj: str, name: str, script: str) -> None:
    """Writes <work>/site_check/<name>.in and runs it.

    The .in and its log stay on disk on purpose: the criterion has to be
    re-runnable by hand, without going through molechestra.
    """
    from .analysis.cpptraj import _check_cpptraj_log, _q
    from .shell import run_script
    d = Path(work) / WORKDIR
    d.mkdir(parents=True, exist_ok=True)
    # ABSOLUTE: run_script runs the script with cwd=work, so a relative -o
    # ('systems/X') would resolve against itself ('systems/X/systems/X/...').
    # What goes INSIDE the .in stays relative to work, which is where cpptraj
    # starts.
    in_path = (d / f"{name}.in").resolve()
    in_path.write_text(script, encoding="utf-8", newline="\n")
    log_path = (d / f"{name}.log").resolve()
    shell = (f"export LC_ALL=C\n"
             f"{cpptraj} -i {_q(in_path)} 2>&1 | tee {_q(log_path)}\n")
    run_script(shell, stage="site-check", work=Path(work),
               name=name, amber=True, tag=name)
    _check_cpptraj_log(log_path, name, Path(work))


# --------------------------------------------------------------------------- #
# The check                                                                    #
# --------------------------------------------------------------------------- #
def _last_eq(repdir: Path, n_eq_stages: int | None) -> tuple[Path | None, str]:
    """The .rst the production starts from: the last equilibration stage.

    Returns (path, reason). The reason is only filled in when there is no
    path, and it names what was looked for: "it was not checked" without
    saying why is not a report.
    """
    found = {}
    for f in sorted(repdir.glob("*.rst")) if repdir.is_dir() else []:
        m = _RE_EQ.match(f.name)
        if m:
            found[int(m.group(1))] = f
    if n_eq_stages:
        want = repdir / f"eq{n_eq_stages}.rst"
        if want.exists():
            return want, ""
        if found:
            last = max(found)
            return None, (
                f"{repdir.name}/eq{n_eq_stages}.rst is missing (the last "
                f"equilibration stage of this system): the last one on disk "
                f"is eq{last}.rst, so this replica has not reached the stage "
                f"production starts from.")
        return None, (f"{repdir.name}/eq{n_eq_stages}.rst is missing: this "
                      "replica has not reached the end of the equilibration.")
    if found:
        return found[max(found)], ""
    legacy = repdir / "eq.rst"
    if legacy.exists():
        return legacy, ""
    return None, (f"there is no {repdir.name}/eq*.rst: this replica has not "
                  "run the equilibration, or it was not run with molechestra's "
                  "inputs.")


#: what the equilibration .rst of a replica may still be, and why
_UNFINISHED = (
    "the equilibration of {rep} could not be confirmed to have finished "
    "(there is no {rep}/md* newer than {rst}). eq.in carries ntwr=500, so the "
    "engine REWRITES {rst} every 500 steps while the stage runs: this may be "
    "an intermediate snapshot of the last stage and not the structure "
    "production starts from.")


def _production_started(repdir: Path, rst: Path) -> bool:
    """Did this replica get past the equilibration that wrote `rst`?

    The only signal that does not depend on parsing an engine log: the
    production of that replica left something behind. `run_replicas.sh` runs
    heat -> eq* -> md inside one iteration per replica, so an md* means every
    eq stage finished.

    It has to be NEWER than the .rst, though. `run_replicas.sh` deletes rep*/
    only with CLEAN=1 (`--no-clean` turns that off) and nothing stops heat and
    the eq stages from being run again, so a re-run leaves last time's md.out
    sitting next to an equilibration that is running right now (scientific
    review of 2026-11-28).
    """
    # `any(repdir.glob(p) for p in ...)` would be ALWAYS true: glob returns a
    # generator, and a generator is truthy even when it yields nothing.
    try:
        when = rst.stat().st_mtime
    except OSError:                                    # pragma: no cover
        return False
    for pat in ("md.out", "md.nc", "md.rst",
                "md.*.out", "md.*.nc", "md.*.rst"):
        for f in repdir.glob(pat):
            try:
                if f.stat().st_mtime >= when:
                    return True
            except OSError:                            # pragma: no cover
                continue
    return False


def _replica_dirs(work: Path) -> list[Path]:
    reps = [(int(m.group(1)), d) for d in sorted(Path(work).glob("rep*"))
            if d.is_dir() and (m := _RE_REP.match(d.name))]
    return [d for _n, d in sorted(reps)]


def _criterion(inpcrd: Path | None) -> dict:
    return {
        "contact": (f"cpptraj nativecontacts between heavy atoms (!@/H) "
                    f"closer than {CONTACT_DISTANCE} A, byresidue; ligand "
                    f"against protein + cofactor, native set taken from the "
                    f"reference. The same definition as the `contacts` "
                    f"analysis."),
        "distance": CONTACT_DISTANCE,
        "retained_min": RETAINED_MIN,
        "rule": (f"a ligand is marked as having LEFT when it keeps "
                 f"<= {RETAINED_MIN:.0%} of the residues it was in contact "
                 f"with in the starting geometry"),
        "source": SOURCE,
        "start": inpcrd.name if inpcrd else None,
        # NOT "what production starts from" unconditionally: that is only
        # true once the stage has finished, and the engine rewrites the .rst
        # every ntwr steps while it runs (scientific review of 2026-11-28).
        # Each replica says whether that could be confirmed.
        "end": "the last .rst of the equilibration (rep*/eqN.rst), which is "
               "what production starts from once that stage has finished",
    }


def check(work, *, prmtop, inpcrd, topo, cpptraj,
          n_eq_stages: int | None = None) -> dict:
    """Runs the check on every replica and every ligand of `work`.

    It never raises: anything that stops it from measuring comes back as
    `status: not_checked` with a reason, because `analyze` must not fall over
    because of a check.
    """
    work = Path(work)
    result: dict = {"finding": "F461", "criterion": _criterion(inpcrd),
                    "verdict": "unknown", "replicas": {}}
    ligands = list(getattr(topo, "ligand_resnames", []) or [])
    if not ligands:
        # NOT 'not_checked': a system built with --no-ligand (F167) is not a
        # measurement that failed, and putting an alarm at the top of every
        # report of a bare protein trains the reader to skip the block
        # (scientific review of 2026-11-28).
        result["status"] = "not_applicable"
        result["reason"] = ("the system has no ligand to follow (nothing is "
                            "classified as a ligand in the topology).")
        return result
    if inpcrd is None or not Path(inpcrd).exists():
        result["status"] = "not_checked"
        result["reason"] = (
            "there is no *.inpcrd in the system folder: the starting geometry "
            "is what the contacts at the end of the equilibration are "
            "compared against, so there is nothing to compare.")
        return result
    reps = _replica_dirs(work)
    if not reps:
        result["status"] = "not_checked"
        result["reason"] = (f"there is no rep*/ folder in {work}: the "
                            "equilibration has not run.")
        return result

    env = _environment(topo)
    result["ligands"] = ligands
    result["environment_mask"] = env
    verdicts: list[str] = []
    for repdir in reps:
        rep = repdir.name
        rst, why = _last_eq(repdir, n_eq_stages)
        if rst is None:
            result["replicas"][rep] = {"status": "not_checked", "reason": why}
            continue
        blocks = [(rn, topo.mask_of_ligand(rn), env) for rn in ligands]
        blocks = [b for b in blocks if b[1]]
        if not blocks:
            result["replicas"][rep] = {
                "status": "not_checked",
                "reason": ("no ligand of the set has residues in this "
                           "topology.")}
            continue
        script = _script(work, Path(prmtop), Path(inpcrd), rst, blocks)
        _clear_outputs(work, rep, blocks)
        try:
            _run_cpptraj(work, cpptraj, f"site_check_{rep}", script)
        except Exception as e:                                   # noqa: BLE001
            result["replicas"][rep] = {
                "status": "not_checked",
                "reason": f"cpptraj could not measure {rep}: {e}"}
            continue
        result["replicas"][rep] = _read_replica(work, rep, rst, blocks,
                                                verdicts, topo)
    measured = [r for r in result["replicas"].values()
                if r.get("status") == "ok"]
    if not measured:
        result["status"] = "not_checked"
        result["reason"] = ("no replica could be measured; see the reason of "
                            "each one.")
        return result
    result["status"] = "ok"
    result["verdict"] = ("left" if "left" in verdicts
                         else "in_site" if "in_site" in verdicts
                         else "unknown")
    result["message"] = _message(result)
    return result


def _read_replica(work: Path, rep: str, rst: Path, blocks, verdicts,
                  topo, finished: bool | None = None) -> dict:
    """`finished=True` is for the gate (F595): run_replicas.sh calls it only
    after the last eq stage renamed its .rst.tmp, so the stage HAS finished.
    Otherwise it is worked out from what is on disk."""
    from .analysis.summary import _read_natives
    gated = gate_record(rst.parent, rst)
    if finished is None:
        # a gate record of THIS .rst also says the stage had finished: the
        # orchestrator measures only after renaming the .rst (F595)
        finished = _production_started(rst.parent, rst) or gated is not None
    out: dict = {"status": "ok", "rst": _rel(rst, work),
                 "equilibration_finished": finished, "ligands": {}}
    if gated is not None and gated.get("decision") == "stopped":
        out["production_stopped_by_gate"] = True
    if not finished:
        out["caveat"] = _UNFINISHED.format(rep=rep, rst=rst.name)
    for rn, _lig, _env in blocks:
        path = Path(work) / WORKDIR / f"{rep}_{rn}_natives.dat"
        if not path.exists():
            out["ligands"][rn] = {
                "verdict": "unknown",
                "reason": (f"cpptraj did not write {path.name}: the ligand "
                           "mask may select nothing.")}
            continue
        r = retention(_read_natives(path),
                      name=lambda res: _resname_of(topo, res),
                      expected=len(topo.residues_of_ligand(rn)) or None)
        out["ligands"][rn] = r
        verdicts.append(r["verdict"])
    if not any(v.get("verdict") in ("left", "in_site")
               for v in out["ligands"].values()):
        out["status"] = "not_checked"
        out["reason"] = ("nothing could be measured for this replica; see "
                         "each ligand.")
    return out


def _message(result: dict) -> str:
    """One line: which ligand left, and in how many of how many replicas."""
    total = sum(1 for r in result["replicas"].values()
                if r.get("status") == "ok")
    gone = []
    for rn in result.get("ligands", []):
        reps = [(r.get("ligands") or {}).get(rn, {})
                for r in result["replicas"].values()]
        n = sum(1 for d in reps if d.get("verdict") == "left")
        if not n:
            continue
        # with --n-lig-copies the resname covers several molecules: saying
        # which copies left is the difference between a verdict and a rumour
        copies = max((sum(1 for c in (d.get("copies") or [])
                          if c["verdict"] == "left") for d in reps),
                     default=0)
        of = max((d.get("copies_expected") or 0 for d in reps), default=0)
        detail = (f" (up to {copies} of its {of} copies in one replica)"
                  if of > 1 else "")
        gone.append(f"{rn} in {n} of {total} replica(s){detail}")
    if gone:
        return ("LEFT THE SITE before production started: " + "; ".join(gone)
                + f" measured (it kept <= {RETAINED_MIN:.0%} of the residues "
                  "it was in contact with in the starting geometry).")
    return (f"every ligand stayed in the site: in all {total} measured "
            f"replica(s) it kept more than {RETAINED_MIN:.0%} of the residues "
            "it was in contact with in the starting geometry.")


# --------------------------------------------------------------------------- #
# From a Ctx: the 'site-check' subcommand and the call inside 'analyze'        #
# --------------------------------------------------------------------------- #
def _n_eq_stages(ctx) -> int | None:
    """How many equilibration stages this system was prepared with.

    It comes from what `md-inputs` recorded, so the file that is looked for is
    the last stage of THIS protocol and not whatever eq*.rst happens to be
    around. Without it, `_last_eq` falls back to the highest one on disk.
    """
    try:
        stages = (ctx.state.data.get("stages") or {})
    except AttributeError:                             # pragma: no cover
        return None
    extra = (stages.get("md-inputs") or {}).get("extra") or {}
    eq = extra.get("eq_stages")
    if not eq:
        return None
    # F566: a bilayer runs one more (unrestrained) stage after the ramp
    return len(eq) + (1 if extra.get("membrane_eq_stage") else 0)


def _find_inpcrd(ctx, work: Path) -> tuple[Path | None, str]:
    """The starting geometry. Returns (path, reason-if-there-is-none)."""
    named = getattr(getattr(ctx, "args", None), "inpcrd", None)
    if named:
        p = Path(named)
        return (p, "") if p.exists() else (
            None, f"--inpcrd {p} does not exist.")
    paths = getattr(ctx, "paths", None)
    if paths is not None and Path(paths.inpcrd).exists():
        return Path(paths.inpcrd), ""
    cand = sorted(Path(work).glob("*.inpcrd"))
    if len(cand) == 1:
        return cand[0], ""
    if not cand:
        return None, (f"there is no *.inpcrd in {work}: the starting geometry "
                      "is what the end of the equilibration is compared "
                      "against.")
    return None, (f"there is more than one *.inpcrd in {work} "
                  f"({', '.join(p.name for p in cand)}): which one the "
                  "system started from cannot be guessed. Pass it with "
                  "--inpcrd.")


def check_system(ctx, *, cfg=None) -> dict:
    """Runs the check on the system of `ctx` and leaves the mark on disk.

    `cfg` is the AnaCfg `analyze` has already built: passing it avoids reading
    the prmtop and re-classifying the residues a second time. Without it the
    configuration is built the same way `analyze` builds it, but without
    demanding production trajectories (F461: the check is answered as soon as
    the equilibration ends).
    """
    from .analysis.config import _build_cfg
    if cfg is None:
        cfg = _build_cfg(_for_every_ligand(ctx), require_trajs=False)
    inpcrd, why = _find_inpcrd(ctx, cfg.work)
    if inpcrd is None:
        res = {"finding": "F461", "criterion": _criterion(None),
               "status": "not_checked", "reason": why, "verdict": "unknown",
               "replicas": {}}
    else:
        res = check(cfg.work, prmtop=cfg.prmtop, inpcrd=inpcrd, topo=cfg.topo,
                    cpptraj=cfg.cpptraj, n_eq_stages=_n_eq_stages(ctx))
    write(cfg.work, res)
    log(res)
    return res


def _for_every_ligand(ctx):
    """A copy of the Ctx whose analyte is 'each'.

    `analyze` refuses to pick which ligand of a set it measures (F420), and it
    is right to. This check does not have to pick: it is for EVERY ligand
    (project decision, 2026-11-28), so it answers that question instead of
    aborting on it. The copy is so that nothing else sees the change.
    """
    import copy

    from . import multilig
    if getattr(getattr(ctx, "args", None), "analyze_ligand", None):
        return ctx
    out = copy.copy(ctx)
    out.args = copy.copy(ctx.args)
    out.args.analyze_ligand = multilig.EACH
    return out


# --------------------------------------------------------------------------- #
# The mark next to the run                                                     #
# --------------------------------------------------------------------------- #
def write(work, result: dict) -> Path:
    """Leaves site_check.json next to the run (prmtop, inpcrd, rep*/)."""
    path = Path(work) / FILENAME
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path


def load(work) -> dict | None:
    path = Path(work) / FILENAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):                      # pragma: no cover
        return None


def log(result: dict) -> None:
    """Says it on the console, at the level the verdict deserves."""
    if result.get("status") == "not_applicable":
        LOG.info("site check: does not apply to this system: %s",
                 result.get("reason", ""))
        return
    if result.get("status") != "ok":
        LOG.warning("site check: it could NOT be checked whether the ligand "
                    "stayed in the site during the equilibration: %s",
                    result.get("reason", "no reason given"))
        return
    if result.get("verdict") == "left":
        LOG.warning("site check: %s", result.get("message", ""))
        LOG.warning("site check: the production that follows is NOT of the "
                    "complex that was prepared. Criterion: %s (%s)",
                    result["criterion"]["rule"], result["criterion"]["source"])
    else:
        LOG.info("site check: %s", result.get("message", ""))


# --------------------------------------------------------------------------- #
# The mark in the report                                                       #
# --------------------------------------------------------------------------- #
def report_lines(result: dict) -> list[str]:
    """The block that goes at the TOP of SUMMARY.md (and of the HTML)."""
    if not result:
        return []
    L = ["## Ligand in the site at the end of the equilibration", ""]
    crit = result.get("criterion") or {}
    if result.get("status") == "not_applicable":
        L += [f"This check **does not apply** to this system: "
              f"{result.get('reason', '')}", ""]
        return L
    if result.get("status") != "ok":
        L += [("**It could not be checked** whether the ligand was still in "
               "the site when production started: "
               + str(result.get("reason", "no reason given"))),
              "",
              ("This is NOT a result saying the ligand stayed: it is a "
               "measurement that could not be made."), ""]
        return L + _replica_reasons(result)
    left = result.get("verdict") == "left"
    if left:
        L += [f"**{result.get('message', '')}**", "",
              ("The production that follows is not of the complex that was "
               "prepared: whatever is quoted from it (MM/GBSA dG, reactive "
               "distance, contacts) is about another system."), ""]
    else:
        L += [f"The ligand **stayed** in the site. {result.get('message','')}",
              ""]
    if crit:
        L += [f"- Criterion: {crit.get('rule', '')}",
              f"- Source of the threshold: {crit.get('source', '')}",
              f"- Contact: {crit.get('contact', '')}",
              f"- Compared: `{crit.get('start', '?')}` (starting geometry) "
              f"against {crit.get('end', '?')}", ""]
    L += ["| replica | ligand | residues in contact at the start | at the end "
          "| kept | verdict |", "|---|---|---|---|---|---|"]
    for rep, data in (result.get("replicas") or {}).items():
        for rn, r in (data.get("ligands") or {}).items():
            # one row per COPY when the resname covers several molecules
            # (--n-lig-copies): a copy that left must not be averaged away
            copies = r.get("copies") or []
            rows = ([(rn, r)] if len(copies) <= 1 else
                    [(f"{rn} ({c['ligand_residue']})", c) for c in copies])
            for label, d in rows:
                if d.get("retained") is None:
                    L.append(f"| {rep} | {label} | "
                             f"{d.get('residues_start', '-')} | "
                             f"{d.get('residues_end', '-')} | - | "
                             f"{d.get('verdict', 'unknown')} |")
                    continue
                mark = "**LEFT**" if d["verdict"] == "left" else "stayed"
                L.append(f"| {rep} | {label} | {d['residues_start']} | "
                         f"{d['residues_end']} | {d['retained']:.0%} | "
                         f"{mark} |")
    L.append("")
    blind = [(rep, rn, r["copies_without_contacts"], r["copies_expected"])
             for rep, data in (result.get("replicas") or {}).items()
             for rn, r in (data.get("ligands") or {}).items()
             if r.get("copies_without_contacts")]
    if blind:
        L += ["Copies that had **no contact at all** in the starting geometry, "
              "so there is nothing to compare for them:", ""]
        L += [f"- `{rep}`: {n} of {of} copies of {rn}"
              for rep, rn, n, of in blind]
        L.append("")
    stopped = [rep for rep, data in (result.get("replicas") or {}).items()
               if data.get("production_stopped_by_gate")]
    if stopped:
        L += [f"Replicas whose production was **NOT run**: the site gate of "
              f"run_replicas.sh ({GATE_FINDING}) stopped them before it "
              f"started (see `rep*/{GATE_RECORD}`): "
              + ", ".join(f"`{r}`" for r in stopped), ""]
    caveats = [(rep, data["caveat"])
               for rep, data in (result.get("replicas") or {}).items()
               if data.get("caveat")]
    if caveats:
        L += ["Replicas whose equilibration may have been **still running** "
              "when this was measured:", ""]
        L += [f"- `{rep}`: {why}" for rep, why in caveats]
        L.append("")
    return L + _replica_reasons(result)


def _replica_reasons(result: dict) -> list[str]:
    rows = [(rep, data.get("reason", ""))
            for rep, data in (result.get("replicas") or {}).items()
            if data.get("status") != "ok"]
    if not rows:
        return []
    L = ["Replicas that could not be checked:", ""]
    L += [f"- `{rep}`: {why}" for rep, why in rows]
    return L + [""]


# --------------------------------------------------------------------------- #
# The gate before production (F595)                                            #
# --------------------------------------------------------------------------- #
#: the finding that introduced it
GATE_FINDING = "F595"

#: what md-inputs leaves next to the .in files for the gate: the ligands to
#: follow and how to classify the prmtop (`analysis.config.topology_names`)
GATE_CONFIG = "site_gate.conf.json"

#: the verdict of the gate, inside each rep*/ (rewritten on every launch)
GATE_RECORD = "site_gate.json"

#: exit codes of `gate_main`, read by run_replicas.sh. Anything else (python3
#: missing, an import error) is treated as "could not be measured".
GATE_RC_LEFT = 20
GATE_RC_UNMEASURED = 21

#: exit code of run_replicas.sh when the gate stopped at least one replica.
#: 10-16 are taken by the other aborts of the script.
GATE_EXIT = 17


def gate_config(names: dict, ligands: list[str]) -> dict:
    """The content of GATE_CONFIG. `names` = `analysis.config.topology_names`.

    The threshold is NOT copied in: the gate reads it from this module at run
    time, the one number in one place (`defaults.py`), and records the value
    it used next to its verdict.
    """
    return {"finding": GATE_FINDING, "check": "F461",
            "ligands": [str(r).upper() for r in ligands],
            "topology": {k: names[k] for k in
                         ("lig_resname", "cof_resname", "extra_protein",
                          "extra_ligands", "require_ligand")}}


def _sha256(path: Path) -> str | None:
    import hashlib
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def gate_record(repdir, rst=None) -> dict | None:
    """The gate verdict left in `repdir`, or None.

    With `rst`, only if it was measured on THAT file as it is now (same
    sha256): an equilibration redone after the gate makes the record stale,
    and a stale verdict must neither stop nor excuse anything.
    """
    path = Path(repdir) / GATE_RECORD
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict):
        return None
    if rst is not None and rec.get("rst_sha256") != _sha256(Path(rst)):
        return None
    return rec


def gate_stopped(repdir) -> dict | None:
    """The record of a replica the gate STOPPED, if it still applies.

    For `molechestra continue` (F471): a replica the gate stopped must not reach
    production by another door without saying so. It applies while the
    restart it measured is still the one on disk.
    """
    rec = gate_record(repdir)
    if not rec or rec.get("decision") != "stopped":
        return None
    rst = Path(repdir) / Path(str(rec.get("rst", ""))).name
    if not rst.is_file() or rec.get("rst_sha256") != _sha256(rst):
        return None
    return rec


def gate(work, *, config: dict, rep: str, rst, prmtop, inpcrd,
         cpptraj: str | None = None) -> dict:
    """Measures ONE replica before its production. Never raises.

    The measurement is the F461 one, piece by piece: `_script` (the same
    cpptraj input), `_run_cpptraj`, `_read_replica` -> `retention` (the same
    criterion and threshold). What changes is what is done with the verdict:
    `decision` is "allowed" only if EVERY ligand followed was measured and
    stayed. A replica that could not be measured is stopped as well: an
    unmeasured gate is not a pass (PROJECT §2, nothing silent).
    """
    work = Path(work).resolve()
    rst, prmtop, inpcrd = (Path(p).resolve() for p in (rst, prmtop, inpcrd))
    ligands = [str(r).upper() for r in config.get("ligands") or []]
    res: dict = {"finding": GATE_FINDING, "check": "F461",
                 "criterion": _criterion(inpcrd), "rep": rep,
                 "rst": _rel(rst, work), "rst_sha256": _sha256(rst),
                 "ligands_followed": ligands, "decision": "stopped",
                 "verdict": "unknown"}
    try:
        from .analysis.topology import map_topology
        if not ligands:
            raise ValueError(f"{GATE_CONFIG} names no ligand to follow")
        t = dict(config.get("topology") or {})
        topo = map_topology(
            prmtop, lig_resname=t.get("lig_resname") or "LIG",
            cof_resname=t.get("cof_resname"),
            extra_protein=set(t.get("extra_protein") or ()),
            extra_ligands=set(t.get("extra_ligands") or ()),
            require_ligand=bool(t.get("require_ligand", True)))
        env = _environment(topo)
        blocks = [(rn, topo.mask_of_ligand(rn), env) for rn in ligands]
        missing = [rn for rn, mask, _env in blocks if not mask]
        if missing:
            raise ValueError(f"{prmtop.name} has no residue of "
                             f"{', '.join(missing)}")
        if cpptraj is None:
            from .analysis.config import _pick_cpptraj
            cpptraj = _pick_cpptraj()
        res["environment_mask"] = env
        _clear_outputs(work, rep, blocks)
        _run_cpptraj(work, cpptraj, f"site_gate_{rep}",
                     _script(work, prmtop, inpcrd, rst, blocks))
        r = _read_replica(work, rep, rst, blocks, [], topo, finished=True)
    except Exception as e:                                       # noqa: BLE001
        res["reason"] = f"the position of the ligand could not be measured: {e}"
        return res
    res["ligands"] = r.get("ligands") or {}
    verdicts = [d.get("verdict") for d in res["ligands"].values()]
    if r.get("status") != "ok" or any(v not in ("left", "in_site")
                                      for v in verdicts):
        res["reason"] = (r.get("reason") or "; ".join(
            f"{rn}: {d.get('reason') or d.get('verdict')}"
            for rn, d in res["ligands"].items()
            if d.get("verdict") not in ("left", "in_site")))
        res["no_contacts"] = "no_contacts" in verdicts
        return res
    if "left" in verdicts:
        res["verdict"] = "left"
        return res
    # a copy with NO contact in the starting geometry never reaches `copies`:
    # one that stayed must not let it through unjudged (scientific review of
    # 2026-12-09)
    blind = {rn: d["copies_without_contacts"]
             for rn, d in res["ligands"].items()
             if d.get("copies_without_contacts")}
    if blind:
        res["reason"] = ("no contact in the starting geometry, so nothing to "
                         "compare, for " + ", ".join(
                             f"{n} copy(ies) of {rn}"
                             for rn, n in blind.items()))
        res["no_contacts"] = True
        return res
    res["verdict"] = "in_site"
    res["decision"] = "allowed"
    return res


def _gate_lines(res: dict) -> list[str]:
    """What the log of run_replicas.sh says: what was measured, the value, the
    threshold, its source, and what to do."""
    rep, crit = res.get("rep", "?"), res.get("criterion") or {}
    L = []
    for rn, d in (res.get("ligands") or {}).items():
        copies = d.get("copies") or []
        rows = [(rn, d)] if len(copies) <= 1 else [
            (f"{rn} ({c['ligand_residue']})", c) for c in copies]
        for label, c in rows:
            ret = c.get("retained")
            L.append(f"  {rep} {label}: in contact with {c.get('residues_start')} "
                     f"residue(s) in {crit.get('start')}, "
                     f"{c.get('residues_end')} at {res.get('rst')} -> kept "
                     + (f"{ret:.0%}" if ret is not None else "-")
                     + f" -> {c.get('verdict')}")
        if d.get("copies_without_contacts"):
            L.append(f"  {rep} {rn}: {d['copies_without_contacts']} of "
                     f"{d.get('copies_expected')} copies had no contact in "
                     f"{crit.get('start')} -> not judged")
    L.append(f"  criterion (F461): {crit.get('rule')}")
    L.append(f"  contact: {crit.get('contact')}")
    L.append(f"  source of the threshold: {crit.get('source')}")
    return L


def _gate_what_to_do(res: dict) -> list[str]:
    rep = res.get("rep", "?")
    if res.get("verdict") == "left":
        head = [f"SITE GATE ({GATE_FINDING}): the free ligand of {rep} LEFT "
                "THE SITE during the equilibration. The production of "
                f"{rep} is NOT run: it would not be of the complex that was "
                "prepared."]
    else:
        head = [f"SITE GATE ({GATE_FINDING}): it could NOT be measured "
                f"whether the free ligand of {rep} is still in the site "
                f"({res.get('reason', 'no reason given')}). The production "
                f"of {rep} is NOT run: an unmeasured gate is not a pass."]
    return head + [
        "  What to do:",
        f"  - the other replicas carry on; this script exits with "
        f"{GATE_EXIT} at the end, and {rep}/{GATE_RECORD} keeps the verdict.",
        "  - a ligand that leaves when it is free IS a result of that choice: "
        "write it down, do not replace the replica in silence.",
        "  - to hold it like the rest of the solute during minimisation, "
        "heating and the restrained eq stages, prepare again WITHOUT "
        "--unrestrained-ligand (that does not promise it stays: the last eq "
        "stage and the production run without restraints).",
        "  - to run this production anyway, knowing what it is: relaunch with "
        "SKIP_SITE_GATE=1 in the environment (or regenerate with md-inputs "
        "--no-site-gate). Finished stages are skipped on a relaunch with "
        "CLEAN off (--no-clean, or any --chunk-ns run).",
        ("  - the ligand had NO contact in the starting geometry: there is "
         "nothing to compare and a relaunch will not change it; check the "
         "pose, or skip the gate on purpose."
         if res.get("no_contacts") else
         "  - if it could not be measured: fix the cause (python3 able to "
         "import molechestra from MOLECHESTRA_ROOT, cpptraj on the PATH) and relaunch; "
         "the gate measures again every time.")]


def gate_main(argv=None) -> int:
    """Entry point of the gate inside run_replicas.sh.

    0 = production may run; GATE_RC_LEFT = the ligand left; GATE_RC_UNMEASURED
    = it could not be measured. The verdict goes to <rep>/site_gate.json.
    """
    import argparse

    from .shell import setup_console_logging
    p = argparse.ArgumentParser(prog="run_replicas.sh site gate (F595)")
    p.add_argument("--config", required=True)
    p.add_argument("--rep", required=True)
    p.add_argument("--rst", required=True)
    p.add_argument("--prmtop", required=True)
    p.add_argument("--inpcrd", required=True)
    p.add_argument("--work", default=".")
    ns = p.parse_args(argv)
    setup_console_logging()
    try:
        config = json.loads(Path(ns.config).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        config = {}
        reason = f"{ns.config} could not be read ({e})"
    else:
        reason = ""
    res = gate(ns.work, config=config, rep=ns.rep, rst=ns.rst,
               prmtop=ns.prmtop, inpcrd=ns.inpcrd)
    if reason:
        res["reason"] = reason
    res["retained_min"] = RETAINED_MIN
    repdir = Path(ns.work) / ns.rep
    try:
        (repdir / GATE_RECORD).write_text(
            json.dumps(res, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
    except OSError as e:                               # pragma: no cover
        LOG.error("site gate: could not write %s/%s: %s", ns.rep,
                  GATE_RECORD, e)
    if res["decision"] == "allowed":
        LOG.info("SITE GATE (%s): the free ligand of %s stayed in the site; "
                 "production goes ahead.", GATE_FINDING, ns.rep)
        for line in _gate_lines(res):
            LOG.info(line)
        return 0
    for line in _gate_what_to_do(res)[:1]:
        LOG.error(line)
    if res.get("ligands"):
        for line in _gate_lines(res):
            LOG.error(line)
    for line in _gate_what_to_do(res)[1:]:
        LOG.error(line)
    return GATE_RC_LEFT if res["verdict"] == "left" else GATE_RC_UNMEASURED
