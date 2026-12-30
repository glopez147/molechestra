"""One `ig` per engine call (F485, F486): the single source of the rules.

An Amber restart carries coordinates, velocities, box and time and NO state of
the pseudo-random generator. Every chunk of a production run is a new engine
call from a restart, so a chunk that reads the same `ig` as the previous one
replays the same stream of Langevin random forces. Sindhikara, Kim, Voter and
Roitberg (2009) J. Chem. Theory Comput. 5, 1624, doi 10.1021/ct800573m,
measured the trajectory synchronisation that reusing a seed causes; their
abstract names "neglecting to specifically indicate different random seeds in
either parallel or sequential restart simulations" as one way to fall into it.

The rule, the same for the first batch (`md-inputs`) and for every segment of
`continue`:

    ig(replica r, chunk k) = s_r + k

* `k` is the GLOBAL number of the chunk, the NNN of `rep*/md.NNN.nc` (1 when
  the production is a single `md.nc`); inside one work dir it never repeats
  in a replica, across batches either. A `continue --rst` from a foreign
  restart into a NEW work dir starts again at k = 1 with no history to check
  against, so two such continuations with the same base seeds get the same
  ig: there, pass `--seeds`;
* `s_r` is the seed of replica r IN THAT BATCH: in the first batch, the `ig`
  of the replica (the one heat and eq use, so production never shares it with
  them); in a segment of `continue`, the seed of the segment
  (`continue_md.SEED_STRIDE` above the previous one);
* if `s_r + k` is already an `ig` recorded for this system, or already handed
  to another (replica, chunk) of the same table, it is raised by 1 until it is
  free. The table is computed once, written into the script and recorded, so
  relaunching the script gives every chunk the same `ig` again.

Heating and equilibration (F486) are the same kind of chain: heat starts from
mini3.rst and every eq stage from the restart of the one before, each one a new
engine call. Before F486 all of them read the seed of the replica. The rule:

    heat:                     ig = s_r
    equilibration stage n:    ig = s_r + EQUIL_OFFSET + n     (n = 1, 2, ...)

* `s_r` is the seed of the replica (`--seeds`, or 11111, 22222, ...), which
  keeps its meaning: "the seed of heating";
* `EQUIL_OFFSET` is half of `SEED_STRIDE`: far above every production chunk of
  the first batch (s_r + k, k = 1 .. chunks + 1 with GaMD) and far below the
  first segment of `continue` (s_r + SEED_STRIDE), so for any sane number of
  chunks the three families do not meet. It is an index, not a physical
  parameter: any value with that property would do;
* the same collision rule as the chunks: raised by 1 while the value is
  already an `ig` of the table (seeds of the replicas, other stages, and
  production chunks, which are computed AFTER the equilibration and avoid it);
* a stage that ALREADY RAN keeps the `ig` it ran with (`fixed`): the record
  has to say what ran, and a stage under finished production chunks is never
  redone (F490). Those values may repeat (before F486 they were all s_r).
"""

from __future__ import annotations

#: how much a segment of `continue` moves the seeds (continue_md uses it).
#: Larger than any default base seed (11111 * k, k <= 9), so segment and
#: replica never land on the same ig.
SEED_STRIDE = 100_000

#: where the eq stages of a replica start: ig = s_r + EQUIL_OFFSET + n (F486).
EQUIL_OFFSET = SEED_STRIDE // 2

EQUIL_RULE = ("heat: ig = s_r (the seed of the replica); equilibration stage "
              f"n: ig = s_r + {EQUIL_OFFSET} + n; raised by 1 while it "
              "collides with an ig already used; a stage that already ran "
              "keeps the ig it ran with")

RULE = ("ig(replica r, chunk k) = s_r + k, with k the global chunk number "
        "(md.NNN) and s_r the seed of the replica in that batch; raised by 1 "
        "while it collides with an ig already used")


def chunk_seeds(bases: list[int], chunks: list[list[int]],
                used: set[int]) -> tuple[list[list[int]], int]:
    """The `ig` of every (replica, chunk). Returns the table, in the order of
    `bases`/`chunks`, and how many values had to be raised (0 means the rule
    holds as written for every chunk)."""
    if len(bases) != len(chunks):
        raise ValueError("one list of chunks per replica")
    taken = set(int(u) for u in used)
    table: list[list[int]] = []
    raised = 0
    for base, ks in zip(bases, chunks):
        row = []
        for k in ks:
            cand = int(base) + int(k)
            if cand in taken:
                raised += 1
                while cand in taken:
                    cand += 1
            taken.add(cand)
            row.append(cand)
        table.append(row)
    return table, raised


def as_record(reps: list[str], chunks: list[list[int]],
              table: list[list[int]]) -> dict[str, dict[str, int]]:
    """{"rep1": {"001": ig, ...}, ...}: what state.json and CONTINUE.json
    carry."""
    return {rep: {f"{k:03d}": ig for k, ig in zip(ks, row)}
            for rep, ks, row in zip(reps, chunks, table)}


def recorded(rec: dict | None) -> set[int]:
    """Every ig of a record written by `as_record`."""
    out: set[int] = set()
    for row in (rec or {}).values():
        out.update(int(v) for v in row.values())
    return out


def equil_seeds(reps: list[str], bases: list[int], stages: list[str],
                used: set[int],
                fixed: dict[str, dict[str, int]] | None = None
                ) -> tuple[dict[str, dict[str, int]], int]:
    """The `ig` of heat and of every eq stage of every replica (F486).

    `stages` is the run order, heat first ("heat", "eq1", ...): stage n of the
    list (n >= 1) gets s_r + EQUIL_OFFSET + n. `fixed` = {rep: {stage: ig}} of
    the stages that already ran: kept as they are. Returns the record
    ({"rep1": {"heat": ig, "eq1": ig, ...}, ...}) and how many values had to
    be raised."""
    if len(reps) != len(bases):
        raise ValueError("one base seed per replica")
    fixed = fixed or {}
    taken = set(int(u) for u in used)
    taken |= recorded(fixed)
    rec: dict[str, dict[str, int]] = {}
    raised = 0
    for rep, base in zip(reps, bases):
        row: dict[str, int] = {}
        for n, stage in enumerate(stages):
            if stage in (fixed.get(rep) or {}):
                row[stage] = int(fixed[rep][stage])
                continue
            if n == 0:
                # heat: the seed of the replica, as asked for (repeated
                # --seeds are respected, with a warning, by _parse_seeds)
                row[stage] = int(base)
                taken.add(int(base))
                continue
            cand = int(base) + EQUIL_OFFSET + n
            if cand in taken:
                raised += 1
                while cand in taken:
                    cand += 1
            taken.add(cand)
            row[stage] = cand
        rec[rep] = row
    return rec, raised


#: F537: where the restart stretches of an eq stage start. A stage that
#: pmemd.cuda halts with "Periodic box dimensions have changed too much" is
#: continued from its last restart in a new engine call (a STRETCH, F536);
#: that call needs its own ig like any other (the restart does not carry the
#: generator state). Stretch t (t = 2, 3, ...; stretch 1 is the stage itself,
#: with the ig of `equil_seeds`) of eq stage n gets
#:     ig = s_r + EQUIL_OFFSET + RESTART_OFFSET * (t - 1) + n
#: An index, not a physical parameter, like EQUIL_OFFSET: it keeps the
#: stretches above the eq stages of the replica (s_r + EQUIL_OFFSET + n, n
#: well below RESTART_OFFSET) and, for t - 1 <= MAX_RESTART_INDEX, below the
#: first segment of `continue` (s_r + SEED_STRIDE).
RESTART_OFFSET = 1000
MAX_RESTART_INDEX = (SEED_STRIDE - EQUIL_OFFSET) // RESTART_OFFSET - 1

RESTART_RULE = ("restart stretch t (t >= 2) of equilibration stage n: ig = "
                f"s_r + {EQUIL_OFFSET} + {RESTART_OFFSET}*(t-1) + n; raised "
                "by 1 while it collides with an ig already used")


def restart_seeds(reps: list[str], bases: list[int], eq_stages: list[str],
                  max_restarts: int, used: set[int]
                  ) -> tuple[dict[str, dict[str, list[int]]], int]:
    """The ig of every restart stretch an eq stage MAY need (F537).

    `eq_stages` = ["eq1", "eq2", ...] (heat is NVT and never restarted).
    Returns ({rep: {stage: [ig of stretch 2, 3, ..., max_restarts + 1]}},
    how many values had to be raised). The table is computed for the maximum
    number of restarts, written into the script and recorded, so a relaunch
    hands every stretch the same ig again; the stretches that never run simply
    do not use theirs."""
    if len(reps) != len(bases):
        raise ValueError("one base seed per replica")
    if max_restarts < 0:
        raise ValueError("max_restarts must be >= 0")
    if max_restarts > MAX_RESTART_INDEX:
        raise ValueError(
            f"at most {MAX_RESTART_INDEX} restarts per stage keep the "
            "stretches below the seeds of 'continue'")
    taken = set(int(u) for u in used)
    rec: dict[str, dict[str, list[int]]] = {}
    raised = 0
    for rep, base in zip(reps, bases):
        row: dict[str, list[int]] = {}
        for n, stage in enumerate(eq_stages, start=1):
            igs = []
            for t in range(2, max_restarts + 2):
                cand = int(base) + EQUIL_OFFSET + RESTART_OFFSET * (t - 1) + n
                if cand in taken:
                    raised += 1
                    while cand in taken:
                        cand += 1
                taken.add(cand)
                igs.append(cand)
            row[stage] = igs
        rec[rep] = row
    return rec, raised


def recorded_restarts(rec: dict | None) -> set[int]:
    """Every ig of a record written by `restart_seeds`."""
    out: set[int] = set()
    for row in (rec or {}).values():
        for igs in row.values():
            out.update(int(v) for v in igs)
    return out
