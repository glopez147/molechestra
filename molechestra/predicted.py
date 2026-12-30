"""Predicted structures (AlphaFold, ESMFold, Boltz): pLDDT and its consequences.

A predicted structure **is not a crystal**, and treating it as if it were is the
quickest way to publish an MD run over an invented region. Two differences that
change what has to be done:

* **The B-factor column is NOT a B-factor: it is the pLDDT** (0-100, higher is
  better). Numerically it looks the same, so nothing fails; it is just that
  everything that interprets B-factors is reading something else. AlphaFold
  writes the pLDDT per atom, every atom of a residue with the same value.
* **Confidence is not uniform.** Long loops and tails usually come with
  pLDDT < 50, which the AlphaFold paper explicitly describes as "probably
  disordered". Simulating that as if it were structure gives huge fluctuations
  in a region that never existed.

Conventional scale (Jumper et al. 2021):

    >= 90   very high     side chain is reliable
    70-90   high          the backbone is right
    50-70   low           the backbone is doubtful
    < 50    very low      probably disordered; do NOT interpret

What molechestra does: it **detects** that the structure is predicted, **reports**
the pLDDT distribution and, if asked, **trims** the very-low-confidence tails.
What it does not do is decide for you: trimming a whole domain changes the
system, and that is a decision for whoever signs the paper.
"""
from __future__ import annotations

import logging
from pathlib import Path

LOG = logging.getLogger("molechestra")

#: cuts of the pLDDT scale
VERY_HIGH, HIGH, LOW = 90.0, 70.0, 50.0

#: below this, trimming is offered (tails only, never the middle)
DEFAULT_TRIM = 50.0


def _bfactor(line: str) -> float | None:
    """Columns 61-66 of an ATOM/HETATM. In a prediction, the pLDDT."""
    try:
        return float(line[60:66])
    except (ValueError, IndexError):
        return None


def plddt_per_residue(pdb: Path) -> list[tuple[str, int, float]]:
    """[(chain, resseq, pLDDT)] in file order.

    It is averaged per residue: AlphaFold repeats the value on every atom, but
    averaging costs nothing and tolerates files that do not."""
    acc: dict[tuple[str, int], list[float]] = {}
    order: list[tuple[str, int]] = []
    for line in Path(pdb).read_text(encoding="utf-8",
                                    errors="replace").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        b = _bfactor(line)
        if b is None:
            continue
        try:
            key = (line[21], int(line[22:26]))
        except ValueError:
            continue
        if key not in acc:
            acc[key] = []
            order.append(key)
        acc[key].append(b)
    return [(c, r, sum(acc[(c, r)]) / len(acc[(c, r)])) for c, r in order]


def looks_predicted(values: list[float]) -> bool:
    """Heuristic to tell a pLDDT from real B-factors.

    A pLDDT lives in [0, 100] and in a useful prediction most of it is above
    70. A typical crystallographic B-factor is around 10-60 but has a long tail
    and **often goes past 100** in the mobile regions; besides, it almost never
    piles up close to 100.

    All of it is required to be in [0,100] and half of it to be above 70. Being
    conservative is deliberate: being wrong by saying "this is a prediction"
    about a well-resolved, low-mobility crystal is annoying, but it changes no
    result; the warning can be ignored."""
    if len(values) < 20:
        return False
    if any(v < 0.0 or v > 100.0 for v in values):
        return False
    high = sum(1 for v in values if v >= HIGH)
    return high >= 0.5 * len(values)


def summary(per_residue: list[tuple[str, int, float]]) -> dict:
    vals = [v for _, _, v in per_residue]
    if not vals:
        return {}
    n = len(vals)
    bands = {
        "muy_alta_90_100": sum(1 for v in vals if v >= VERY_HIGH),
        "alta_70_90": sum(1 for v in vals if HIGH <= v < VERY_HIGH),
        "baja_50_70": sum(1 for v in vals if LOW <= v < HIGH),
        "muy_baja_bajo_50": sum(1 for v in vals if v < LOW),
    }
    return {
        "n_residuos": n,
        "plddt_medio": round(sum(vals) / n, 1),
        "plddt_min": round(min(vals), 1),
        "plddt_max": round(max(vals), 1),
        "tramos": bands,
        "pct": {k: round(100.0 * v / n, 1) for k, v in bands.items()},
    }


def tails_to_trim(per_residue, threshold: float) -> list[tuple[str, int]]:
    """Residues of the TAILS of each chain with a pLDDT below the threshold.

    Tails only: a low-confidence stretch in the MIDDLE of a chain cannot be
    taken out without breaking the protein in two, and that decision -the same
    one a crystallographic gap raises- is not taken on its own."""
    by_chain: dict[str, list[tuple[int, float]]] = {}
    for chain, res, v in per_residue:
        by_chain.setdefault(chain, []).append((res, v))
    out: list[tuple[str, int]] = []
    for chain, residues in by_chain.items():
        i = 0
        while i < len(residues) and residues[i][1] < threshold:
            out.append((chain, residues[i][0]))
            i += 1
        j = len(residues) - 1
        while j > i and residues[j][1] < threshold:
            out.append((chain, residues[j][0]))
            j -= 1
    return out


def trim_tails(pdb_in: Path, pdb_out: Path, to_remove: set[tuple[str, int]]) -> int:
    """Write the PDB without the given residues. Returns how many atoms it
    took out."""
    removed = 0
    out = []
    for line in Path(pdb_in).read_text(encoding="utf-8",
                                       errors="replace").splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            try:
                key = (line[21], int(line[22:26]))
            except ValueError:
                key = None
            if key in to_remove:
                removed += 1
                continue
        out.append(line)
    Path(pdb_out).write_text("\n".join(out) + "\n", encoding="utf-8",
                             newline="\n")
    return removed


def check(pdb: Path, trim: float | None = None) -> dict:
    """Detect, report and (if asked) trim. Returns what gets recorded.

    `trim` None = report only."""
    per_res = plddt_per_residue(pdb)
    vals = [v for _, _, v in per_res]
    if not looks_predicted(vals):
        return {}

    r = summary(per_res)
    LOG.warning(
        "separate: the B-factor column of %s looks like a **pLDDT**, not a "
        "B-factor: this is a PREDICTED structure. Mean %.1f, range "
        "%.1f-%.1f.", Path(pdb).name, r["plddt_medio"], r["plddt_min"],
        r["plddt_max"])
    LOG.info("separate: confidence per residue -> very high (>=90) %s %%, high "
             "(70-90) %s %%, low (50-70) %s %%, very low (<50) %s %%",
             r["pct"]["muy_alta_90_100"], r["pct"]["alta_70_90"],
             r["pct"]["baja_50_70"], r["pct"]["muy_baja_bajo_50"])

    n_low = r["tramos"]["baja_50_70"] + r["tramos"]["muy_baja_bajo_50"]
    if n_low:
        worst = sorted(per_res, key=lambda x: x[2])[:10]
        LOG.warning(
            "separate: %d residue(s) with pLDDT < 70 (doubtful backbone), %d "
            "of them < 50 (probably disordered). The worst: %s",
            n_low, r["tramos"]["muy_baja_bajo_50"],
            ", ".join(f"{c}:{res} ({v:.0f})" for c, res, v in worst))
        LOG.warning(
            "separate: an MD run over a region of pLDDT < 50 measures the "
            "fluctuation of something the predictor could not model. Look at "
            "them before interpreting RMSF or loop motions, and check whether "
            "they fall near the active site.")

    r["recortado"] = []
    if trim is not None:
        drop = tails_to_trim(per_res, trim)
        if not drop:
            LOG.info("separate: --trim-plddt %.0f: there are no tails below "
                     "that threshold, nothing is trimmed.", trim)
        else:
            backup = Path(str(pdb) + ".pre-trim")
            if not backup.exists():
                backup.write_bytes(Path(pdb).read_bytes())
            n = trim_tails(pdb, pdb, set(drop))
            r["recortado"] = [f"{c}:{res}" for c, res in drop]
            LOG.warning(
                "separate: --trim-plddt %.0f trimmed %d residue(s) off the "
                "TAILS (%d atoms): %s. The original was left in %s.",
                trim, len(drop), n,
                ", ".join(r["recortado"][:15])
                + (" ..." if len(drop) > 15 else ""), backup.name)
            LOG.warning(
                "separate: the low-confidence stretches that sit in the MIDDLE "
                "of a chain are NOT touched: taking them out would break the "
                "protein, and that decision is the same one a crystallographic "
                "gap raises (see --on-gaps).")
    return r
