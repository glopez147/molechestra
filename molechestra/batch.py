"""batch.py - prepare (and run) SEVERAL substrates in one go.

Use case: one protein with N substrates -- a series of analogues, the two
enantiomers of a racemate, a small screen. Instead of repeating the same
command with a different SMILES each time, you pass a file with all of them:

    molechestra batch --smiles-file substrates.smi --structure prot.cif \\
                 --cofactor-resname FAD --cof-reactive N5 --center-atom N5 \\
                 --lig-reactive C7 -o systems

The file is in **.smi** format (the standard one: SMILES, whitespace, name):

    # the two enantiomers of the racemate
    [nH]1c2ccccc2[N@]3[C@@H]1CS[C@@H]3CS    RR
    [nH]1c2ccccc2[N@]3[C@H]1CS[C@H]3CS      SS
    CC(=O)Oc1ccccc1C(=O)[O-]                aspirin

The name is optional (missing names are numbered s01, s02...) and gives the
folder name: `<output>/<name>`. Empty lines and `#` are ignored.

Three things make this useful rather than just a bash `for` loop:

1. **It validates ALL the SMILES before starting.** A typo in substrate 7 is
   found at second 0, not after three hours of sqm.
2. **A failing substrate does not bring the batch down** (`--continue-on-error`),
   and at the end it prints what happened to each one.
3. **It runs the MD serially** (`--run`): a GPU is not shared, and launching
   the runs in parallel makes both go at half speed and fight for memory.

It combines with `--from/--to` like `all`, which allows the two-step workflow:
`--to dock` to get everything docked, look at the poses calmly, and then
continue from `placepose` with the pose you chose (`--use-pose N`).
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path

from . import STAGES
from .errors import MolechestraError, PreflightError, with_context
from .paths import Paths
from .state import State

LOG = logging.getLogger("molechestra")


# --------------------------------------------------------------------------- #
# Reading the substrate file                                                   #
# --------------------------------------------------------------------------- #
def read_smiles_file(path: str | Path) -> list[tuple[str, str]]:
    """Read a .smi file and return [(name, smiles)] in file order.

    Standard .smi format: the SMILES first and the name after it, separated by
    spaces or tabs. It is what RDKit, Open Babel and ChemDraw export, so the
    file can be built in any of them."""
    p = Path(path)
    if not p.exists():
        raise PreflightError(f"[batch] the substrate file does not exist: {p}")

    rows: list[tuple[str, str]] = []
    seen: dict[str, int] = {}
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        smiles = parts[0]
        name = parts[1] if len(parts) > 1 else f"s{len(rows) + 1:02d}"
        name = _safe_name(name)
        if name in seen:
            raise PreflightError(
                f"[batch] {p}:{line_no}: the name '{name}' is already used on "
                f"line {seen[name]}. Each substrate needs its own folder, so "
                f"the names must be distinct.")
        seen[name] = line_no
        rows.append((name, smiles))

    if not rows:
        raise PreflightError(
            f"[batch] {p} contains no substrate (only comments or empty "
            f"lines).")
    return rows


def _safe_name(name: str) -> str:
    """Folder name: no path separators or odd characters."""
    clean = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name)
    return clean.strip("._") or "sustrato"


def validate_smiles(rows: list[tuple[str, str]]) -> None:
    """Parse every SMILES BEFORE touching anything and abort listing the bad ones.

    Finding a typo after three substrates have been parameterised throws hours
    of sqm away."""
    try:
        from rdkit import Chem, RDLogger
    except ImportError:                       # pragma: no cover - RDKit is always there
        LOG.warning("batch: without RDKit the SMILES cannot be validated up front.")
        return

    RDLogger.DisableLog("rdApp.*")            # we report the errors ourselves
    try:
        bad, keys = [], {}
        for name, smiles in rows:
            m = Chem.MolFromSmiles(smiles)
            if m is None:
                bad.append((name, smiles))
                continue
            try:
                key = Chem.MolToInchiKey(m)
            except Exception:                 # noqa: BLE001 - InChI is optional
                key = None
            if key:
                keys.setdefault(key, []).append(name)
    finally:
        RDLogger.EnableLog("rdApp.*")

    if bad:
        detail = "\n".join(f"    {n}: {s}" for n, s in bad)
        raise PreflightError(
            f"[batch] RDKit could not parse {len(bad)} SMILES:\n{detail}\n"
            "  Nothing was prepared. Fix them and run again.")

    for key, names in keys.items():
        if len(names) > 1:
            LOG.warning("batch: %s are the SAME molecule (same InChIKey %s). "
                        "They are prepared anyway, but you will pay for the MD "
                        "twice for the same thing.", " and ".join(names), key)


# --------------------------------------------------------------------------- #
# The batch                                                                    #
# --------------------------------------------------------------------------- #
def batch_cmd(ctx) -> None:
    from .pipeline import persist_config, run_all

    a = ctx.args
    if getattr(a, "proteins_file", None) or getattr(a, "proteins_dir", None):
        from .pool import pool_cmd  # N proteins x M substrates
        return pool_cmd(ctx)
    base = Path(a.output or "systems")
    rows = read_smiles_file(a.smiles_file)
    validate_smiles(rows)

    start = a.from_stage or STAGES[0]
    end = a.to_stage or STAGES[-1]
    if STAGES.index(start) > STAGES.index(end):
        raise PreflightError(f"--from '{start}' comes after --to '{end}'.")

    LOG.info("batch: %d substrate(s) from %s | stages %s -> %s | output in %s/",
             len(rows), a.smiles_file, start, end, base)
    for name, smiles in rows:
        LOG.info("batch:   %-16s %s", name, smiles)

    keep_going = bool(getattr(a, "continue_on_error", False))
    results: list[tuple[str, str, Path, str]] = []

    for i, (name, smiles) in enumerate(rows, 1):
        dest = base / name
        LOG.info("")
        LOG.info("############ [%d/%d] %s ############", i, len(rows), name)
        sub = _substrate_args(a, name, smiles, dest)
        try:
            csub = _ctx_for(sub, dest)
            persist_config(csub)       # F377: each system keeps its copy
            run_all(csub)
            results.append((name, "OK", dest, ""))
        except MolechestraError as e:
            results.append((name, "FAILED", dest, str(e).splitlines()[0]))
            LOG.error("batch: '%s' failed: %s", name, e)
            if not keep_going:
                _summary(results, rows, base, start, end, a)
                # F375: same class and exit code as the cause (§9)
                raise with_context(
                    e, f"[batch] stopped at '{name}': "
                    f"{str(e).splitlines()[0]}\n  With --continue-on-error "
                    "the batch goes on with the remaining ones.") from e

    ok = [r for r in results if r[1] == "OK"]

    # --- the MD runs, one after the other -------------------------------- #
    if getattr(a, "run", False) and end == STAGES[-1]:
        if not ok:
            LOG.error("batch: no system was prepared; no MD is run.")
        else:
            LOG.info("")
            LOG.info("############ serial MD: %d system(s) ############",
                     len(ok))
            LOG.info("batch: serial on purpose - a GPU is not shared; in "
                     "parallel each run would go at half speed.")
            for j, (name, _e, dest, _m) in enumerate(ok, 1):
                LOG.info("")
                LOG.info("---- MD [%d/%d]: %s ----", j, len(ok), name)
                try:
                    _run_md(a, dest)
                except MolechestraError as e:
                    LOG.error("batch: the MD of '%s' failed: %s", name, e)
                    if not keep_going:
                        raise
    elif getattr(a, "run", False):
        LOG.warning("batch: --run is ignored because the batch ends at '%s' and "
                    "not at '%s'. Complete the preparation first.", end,
                    STAGES[-1])

    _summary(results, rows, base, start, end, a)


def _substrate_args(a, name: str, smiles: str, dest: Path):
    """Copy of the arguments with this system's substrate and folder."""
    sub = copy.copy(a)
    sub.smiles = smiles
    sub.output = str(dest)
    sub.system_name = a.system_name or name
    sub.command = "all"
    return sub


def _ctx_for(sub, dest: Path):
    from .context import Ctx
    dest.mkdir(parents=True, exist_ok=True)
    state = State(dest)
    state.args = sub
    return Ctx(args=sub,
               paths=Paths(dest,
                           system_name=sub.system_name or "SYS",
                           resname_lib=sub.resname or "LIG"),
               state=state, work=dest)


def _run_md(a, dest: Path) -> None:
    """The MD of ONE system, with its own run_replicas.sh (each system may
    have its own replicas/ns)."""
    from .context import Ctx
    from .preflight import for_stage
    from .run_md import run_md

    sub = copy.copy(a)
    sub.output = str(dest)
    sub.systems = [str(dest)]
    sub.command = "run"
    state = State(dest)
    state.args = sub
    ctx = Ctx(args=sub,
              paths=Paths(dest, system_name=sub.system_name or "SYS",
                          resname_lib=sub.resname or "LIG"),
              state=state, work=dest)
    for_stage("run", strict_env=sub.strict_env, args=sub)
    run_md(ctx)


def _summary(results, rows, base: Path, start: str, end: str, a) -> None:
    done = {r[0] for r in results}
    LOG.info("")
    LOG.info("================ batch summary ================")
    for name, _smiles in rows:
        row = next((r for r in results if r[0] == name), None)
        if row is None:
            LOG.info("  %-16s NOT RUN", name)
        elif row[1] == "OK":
            LOG.info("  %-16s OK        %s", name, row[2])
        else:
            LOG.info("  %-16s FAILED    %s", name, row[3])
    ok = sum(1 for r in results if r[1] == "OK")
    LOG.info("  %d of %d ready", ok, len(rows))

    # how to continue, with the concrete commands
    if end != STAGES[-1] and ok:
        next_stage = STAGES[STAGES.index(end) + 1]
        LOG.info("")
        LOG.info("To continue after looking at the results:")
        # --use-pose only makes sense if the next step is choosing the pose
        choosing = next_stage == "placepose"
        if choosing:
            LOG.info("  The poses of each substrate are in "
                     "<system>/dock_out.pdbqt and their energies in "
                     "dock_energies.json.")
            LOG.info("  Pick one by hand with --use-pose N; if you do not pass "
                     "it, the automatic criterion (--select-by) decides.")
        extra = " [--use-pose N]" if choosing else ""
        for name, _s in rows:
            if name in done:
                LOG.info("    molechestra all --from %s -o %s/%s%s [other flags]",
                         next_stage, base, name, extra)
