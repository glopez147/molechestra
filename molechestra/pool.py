"""pool.py - N proteins x M substrates (reverse docking, enzyme pool).

`molechestra batch` with `--proteins-file` or `--proteins-dir`. Cases:
  * reverse docking: 1 substrate against a panel of enzymes;
  * cross screening: a pool of enzymes against a pool of substrates.

Proteins, in two ways:
  * `--proteins-dir DIR`: every structure in the folder (.cif, .mmcif, .pdb,
    .ent), with the command-line options. The name is the file's.
  * `--proteins-file enzymes.tsv`: one row per protein. The first two columns
    are `nombre` and `estructura` (or `name` and `structure`; path relative to
    the TSV); the remaining columns are molechestra OPTIONS by name
    (`cofactor_resname`, `cof-reactive`, `center_on`, `center_xyz`, `chains`,
    `zn_water`...). An empty cell = the command-line value; the row wins over
    the command line.

        nombre   estructura   cofactor_resname  cof_reactive  center_on  center_residues
        IRED1    5G6R.cif     NDP               C4N           cofactor
        MAON     3ZDN.cif     FAD               N5            cofactor
        LIPA     lipase.cif                                   residues   A:87,A:176

What belongs to the PROTEIN (separate, protonate, recprep) is done ONCE, in
`<output>/<protein>/_proteina`; every pair `<output>/<protein>/<substrate>`
starts from a copy and carries on from ligprep (the cofactor, the modified
residues and the metal sites -MCPB included- are reused from the parameter
library). With 10 enzymes x 50 substrates that is 10 protein preparations,
not 500.

THE WARNING THAT GOES INTO THE SUMMARY: the Vina score is NOT comparable
between different proteins. Every pocket has its own bias (size, exposure,
charges): an enzyme with a large apolar pocket "wins" with any substrate.
That is why the matrix carries, besides the raw affinity, the rank of each
substrate WITHIN its protein, a per-protein z-score (with >= 3 substrates)
and, with `--control NAME`, the difference against a common control ligand.
"""
from __future__ import annotations

import copy
import json
import logging
import math
from pathlib import Path

from . import STAGES
from .config import coerce, parser_actions
from .errors import MolechestraError, PreflightError, with_context
from .shell import copy_tree

LOG = logging.getLogger("molechestra")

PROTEIN_STAGES = ("separate", "protonate", "recprep")
EXTENSIONS = (".cif", ".mmcif", ".pdb", ".ent")
BASE = "_proteina"


# --------------------------------------------------------------------------- #
# Reading the proteins                                                        #
# --------------------------------------------------------------------------- #


#: options that can NOT be set per protein (they belong to the batch, not to
#: the system)
NOT_PER_PROTEIN = {"output", "smiles", "smiles_file", "proteins_file",
                   "proteins_dir", "from_stage", "to_stage", "run",
                   "continue_on_error", "command", "control"}


def read_proteins(a) -> list[dict]:
    """[{'nombre', 'estructura': Path, 'opciones': {dest: value}}]"""
    from .batch import _safe_name
    table = getattr(a, "proteins_file", None)
    folder = getattr(a, "proteins_dir", None)
    if table and folder:
        raise PreflightError("[pool] --proteins-file or --proteins-dir, not "
                             "both.")
    out: list[dict] = []
    if folder:
        d = Path(folder)
        if not d.is_dir():
            raise PreflightError(f"[pool] folder {d} does not exist")
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in EXTENSIONS:
                out.append({"nombre": _safe_name(f.stem), "estructura": f,
                            "opciones": {}})
        if not out:
            raise PreflightError(f"[pool] {d} contains no structures "
                                 f"({', '.join(EXTENSIONS)}).")
    else:
        f = Path(table)
        if not f.exists():
            raise PreflightError(f"[pool] {f} does not exist")
        rows = [l.rstrip("\n") for l in f.read_text(encoding="utf-8")
                .splitlines() if l.strip() and not l.lstrip().startswith("#")]
        if not rows:
            raise PreflightError(f"[pool] {f} is empty.")
        header = [c.strip().lstrip("-").replace("-", "_").lower()
                  for c in rows[0].split("\t")]
        if header[:2] not in (["nombre", "estructura"], ["name", "structure"]):
            raise PreflightError(
                f"[pool] {f.name}: the first two columns have to be "
                "'name' and 'structure' (or 'nombre' and 'estructura'), "
                "TAB-separated.")
        acts = parser_actions()
        # case-insensitive (salt_mM): mapped back to the real name
        by_lowercase = {k.lower(): k for k in acts}
        header = header[:2] + [by_lowercase.get(c, c) for c in header[2:]]
        bad = [c for c in header[2:] if c not in acts or c in NOT_PER_PROTEIN]
        if bad:
            raise PreflightError(
                f"[pool] {f.name}: columns that are not per-protein molechestra "
                f"options: {', '.join(bad)}. Use the option name "
                "(e.g. cofactor_resname, cof_reactive, center_on).")
        for n, l in enumerate(rows[1:], 2):
            cells = l.split("\t")
            if len(cells) < 2 or not cells[0].strip():
                raise PreflightError(f"[pool] {f.name}:{n}: name or "
                                     "structure missing.")
            struct = Path(cells[1].strip())
            if not struct.is_absolute():
                struct = f.parent / struct
            opts = {}
            for c, v in zip(header[2:], cells[2:]):
                if v.strip():
                    # F374: the same coercer as --config/state.json
                    opts[c] = coerce(acts[c], v.strip(),
                                     origin=f"[pool] {f.name}:{n}")
            out.append({"nombre": _safe_name(cells[0].strip()),
                        "estructura": struct, "opciones": opts})
    names = [p["nombre"] for p in out]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise PreflightError(f"[pool] repeated protein names: {dup}")
    missing = [str(p["estructura"]) for p in out
               if not p["estructura"].exists()]
    if missing:
        raise PreflightError(f"[pool] these do not exist: {', '.join(missing)}")
    return out


# --------------------------------------------------------------------------- #
# The batch                                                                   #
# --------------------------------------------------------------------------- #
def _protein_args(a, prot: dict, dest: Path):
    sub = copy.copy(a)
    sub.structure = str(prot["estructura"].resolve())
    for k, v in prot["opciones"].items():
        setattr(sub, k, v)
    sub.output = str(dest)
    sub.command = "all"
    return sub


def pool_cmd(ctx) -> None:
    from .batch import (_ctx_for, _run_md, base_dir, read_smiles_file,
                        validate_smiles)
    from .pipeline import persist_config, run_all

    a = ctx.args
    base = base_dir(a)                 # F965: one definition of the default
    proteins = read_proteins(a)
    substrates = read_smiles_file(a.smiles_file)
    validate_smiles(substrates)
    control = getattr(a, "control", None)
    if control and control not in {n for n, _ in substrates}:
        raise PreflightError(f"[pool] --control {control}: it is not any of "
                             "the substrates in the file.")
    start = a.from_stage or STAGES[0]
    end = a.to_stage or STAGES[-1]
    if STAGES.index(start) > STAGES.index(end):
        raise PreflightError(f"--from '{start}' comes after --to '{end}'.")
    plan = STAGES[STAGES.index(start):STAGES.index(end) + 1]
    keep_going = bool(getattr(a, "continue_on_error", False))

    LOG.info("pool: %d protein(s) x %d substrate(s) = %d systems | stages "
             "%s -> %s | output in %s/", len(proteins), len(substrates),
             len(proteins) * len(substrates), start, end, base)
    for p in proteins:
        LOG.info("pool:   %-14s %s %s", p["nombre"], p["estructura"].name,
                 " ".join(f"{k}={v}" for k, v in p["opciones"].items()))

    results: dict[tuple, dict] = {}
    for ip, prot in enumerate(proteins, 1):
        dprot = base / prot["nombre"]
        dbase = dprot / BASE
        LOG.info("")
        LOG.info("############ protein [%d/%d] %s ############", ip,
                 len(proteins), prot["nombre"])
        # --- the protein part, ONCE ---
        base_stages = [e for e in PROTEIN_STAGES
                       if STAGES.index(start) <= STAGES.index(e)
                       <= STAGES.index(end)]
        try:
            if base_stages:
                sub = _protein_args(a, prot, dbase)
                sub.smiles = substrates[0][1]
                sub.skip_existing = True
                cbase = _ctx_for(sub, dbase)
                persist_config(cbase)                  # F377
                LOG.info("======== %s: %s ========", prot["nombre"],
                         " -> ".join(base_stages))
                # F376: the same path as `all` (inheritance on --from, the
                # checks of the WHOLE plan: dock waters F157, no-ligand,
                # restraints) before spending the protein stages. Before,
                # they ran with `run_stage` alone and those checks came only
                # with the first substrate, after separate/protonate/recprep.
                run_all(cbase, stages=base_stages, checked_for=plan)
        except MolechestraError as e:
            LOG.error("pool: protein '%s' failed: %s", prot["nombre"], e)
            for n, _s in substrates:
                results[(prot["nombre"], n)] = {
                    "estado": "FALLO", "error": "protein: "
                    + str(e).splitlines()[0]}
            if not keep_going:
                _summary(results, proteins, substrates, base, control)
                raise with_context(
                    e, f"[pool] stopped at protein '{prot['nombre']}': "
                    f"{str(e).splitlines()[0]}\n  With --continue-on-error "
                    "the batch carries on with the others.") from e
            continue

        # --- each substrate from a copy ---
        if STAGES.index(end) <= STAGES.index("recprep") and \
                end in PROTEIN_STAGES:
            for n, _s in substrates:
                results[(prot["nombre"], n)] = {"estado": "OK",
                                                "dir": str(dbase)}
            continue
        for js, (name, smiles) in enumerate(substrates, 1):
            dest = dprot / name
            LOG.info("")
            LOG.info("---- [%s %d/%d] %s ----", prot["nombre"], js,
                     len(substrates), name)
            if not (dest / "state.json").exists() and dbase.exists():
                copy_tree(dbase, dest, ignore=("logs",))
            sub = _protein_args(a, prot, dest)
            sub.smiles = smiles
            sub.system_name = a.system_name or name
            sub.from_stage = STAGES[max(STAGES.index(start),
                                        STAGES.index("ligprep"))]
            sub.to_stage = end
            # what was copied from the protein (recprep) is skipped by
            # hash+args (F7)
            sub.skip_existing = True
            try:
                cpair = _ctx_for(sub, dest)
                persist_config(cpair)                  # F377
                run_all(cpair)
                results[(prot["nombre"], name)] = {"estado": "OK",
                                                   "dir": str(dest)}
            except MolechestraError as e:
                results[(prot["nombre"], name)] = {
                    "estado": "FALLO", "error": str(e).splitlines()[0]}
                LOG.error("pool: %s x %s failed: %s", prot["nombre"], name, e)
                if not keep_going:
                    _summary(results, proteins, substrates, base, control)
                    raise with_context(
                        e, f"[pool] stopped at {prot['nombre']} x {name}: "
                        f"{str(e).splitlines()[0]}\n  With "
                        "--continue-on-error the batch carries on.") from e

    if getattr(a, "run", False) and end == STAGES[-1]:
        ok = [r["dir"] for r in results.values() if r["estado"] == "OK"]
        LOG.info("############ MD in series: %d system(s) ############",
                 len(ok))
        for j, d in enumerate(ok, 1):
            LOG.info("---- MD [%d/%d]: %s ----", j, len(ok), d)
            try:
                _run_md(a, Path(d))
            except MolechestraError as e:
                LOG.error("pool: the MD of %s failed: %s", d, e)
                if not keep_going:
                    raise
    _summary(results, proteins, substrates, base, control)


# --------------------------------------------------------------------------- #
# The matrix                                                                  #
# --------------------------------------------------------------------------- #
def _pair_data(d: Path) -> dict:
    out = {}
    try:
        de = json.loads((d / "dock_energies.json").read_text(encoding="utf-8"))
        afs = de.get("affinities") or []
        out["afinidad"] = afs[0] if afs else None
        conv = de.get("convergence") or {}
        out["convergio"] = conv.get("converged")
    except (OSError, json.JSONDecodeError):
        pass
    try:
        st = json.loads((d / "state.json").read_text(encoding="utf-8"))
        pp = st.get("stages", {}).get("placepose", {}).get("extra") or {}
        if pp:
            out["pose"] = pp.get("chosen_pose")
            out["afinidad_pose"] = pp.get("affinity")
            out["dist_reactiva"] = pp.get("dist_reactive")
    except (OSError, json.JSONDecodeError):
        pass
    return out


def matrix(results: dict, proteins: list, substrates: list,
           control: str | None) -> list[dict]:
    """Long rows (protein, substrate, ...) with ranks, z and delta-control.

    The row keys stay in Spanish: they are the columns of matrix.tsv."""
    rows = []
    for p in proteins:
        for n, _s in substrates:
            r = results.get((p["nombre"], n), {"estado": "SIN CORRER"})
            row = {"proteina": p["nombre"], "sustrato": n,
                   "estado": r["estado"], "error": r.get("error", "")}
            if r["estado"] == "OK" and r.get("dir"):
                row.update(_pair_data(Path(r["dir"])))
            rows.append(row)
    for p in proteins:
        own = [f for f in rows if f["proteina"] == p["nombre"]
               and f.get("afinidad") is not None]
        for k, f in enumerate(sorted(own, key=lambda f: f["afinidad"]), 1):
            f["rango_en_proteina"] = k
        if len(own) >= 3:
            v = [f["afinidad"] for f in own]
            m = sum(v) / len(v)
            sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
            for f in own:
                f["z_en_proteina"] = (round((f["afinidad"] - m) / sd, 2)
                                      if sd > 0 else 0.0)
        if control:
            c = next((f for f in own if f["sustrato"] == control), None)
            if c:
                for f in own:
                    f["delta_control"] = round(f["afinidad"] - c["afinidad"], 3)
    for n, _s in substrates:
        theirs = [f for f in rows if f["sustrato"] == n
                  and f.get("afinidad") is not None]
        for k, f in enumerate(sorted(theirs, key=lambda f: f["afinidad"]), 1):
            f["rango_entre_proteinas"] = k
    return rows


COLUMNS = ("proteina", "sustrato", "estado", "afinidad", "convergio",
            "rango_en_proteina", "z_en_proteina", "delta_control",
            "rango_entre_proteinas", "pose", "afinidad_pose", "dist_reactiva",
            "error")


def _summary(results, proteins, substrates, base: Path,
             control: str | None) -> list[dict]:
    rows = matrix(results, proteins, substrates, control)
    base.mkdir(parents=True, exist_ok=True)
    tsv = ["\t".join(COLUMNS)]
    for f in rows:
        tsv.append("\t".join("" if f.get(c) is None else str(f.get(c))
                             for c in COLUMNS))
    (base / "matrix.tsv").write_text("\n".join(tsv) + "\n", encoding="utf-8")

    substrate_names = [n for n, _ in substrates]
    md = ["# Proteins x substrates matrix", "",
          ("> **The Vina score is NOT comparable between proteins.** Every "
          "pocket has its own bias (size, exposure): an enzyme with a large "
          "apolar pocket scores better with almost any substrate. To compare "
          "proteins use the **rank within each protein**, the **per-protein "
          "z-score** (with >= 3 substrates) or the **delta against a control "
          "ligand** (`--control`). The raw affinity is good for ranking "
          "substrates WITHIN one and the same protein."), "",
          "## Affinity of the best pose (kcal/mol)", "",
          "| protein | " + " | ".join(substrate_names) + " |",
          "|---|" + "---|" * len(substrate_names)]
    for p in proteins:
        cells = []
        for n in substrate_names:
            f = next(x for x in rows if x["proteina"] == p["nombre"]
                     and x["sustrato"] == n)
            if f["estado"] != "OK":
                cells.append(f["estado"])
            elif f.get("afinidad") is None:
                cells.append("-")
            else:
                extra = (f" (z {f['z_en_proteina']:+.1f})"
                         if f.get("z_en_proteina") is not None else "")
                cells.append(f"{f['afinidad']:.2f}{extra}")
        md.append(f"| {p['nombre']} | " + " | ".join(cells) + " |")
    if control:
        md += ["", (f"## Delta against the control `{control}` (kcal/mol; "
               "negative = better than the control in THAT protein)"), "",
               "| protein | " + " | ".join(substrate_names) + " |",
               "|---|" + "---|" * len(substrate_names)]
        for p in proteins:
            cells = []
            for n in substrate_names:
                f = next(x for x in rows if x["proteina"] == p["nombre"]
                         and x["sustrato"] == n)
                v = f.get("delta_control")
                cells.append("-" if v is None else f"{v:+.2f}")
            md.append(f"| {p['nombre']} | " + " | ".join(cells) + " |")
    failures = [f for f in rows if f["estado"] == "FALLO"]
    if failures:
        md += ["", "## Failures", ""]
        md += [f"- {f['proteina']} x {f['sustrato']}: {f['error']}"
               for f in failures]
    (base / "MATRIX.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    ok = sum(1 for f in rows if f["estado"] == "OK")
    LOG.info("")
    LOG.info("================ pool summary ================")
    LOG.info("  %d of %d systems ready | matrix in %s and %s", ok, len(rows),
             base / "matrix.tsv", base / "MATRIX.md")
    LOG.warning("pool: the Vina affinity is NOT compared between proteins: "
                "use the per-protein rank/z or --control (see MATRIX.md).")
    return rows
