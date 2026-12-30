"""pockets.py - cavity detection with fpocket (active site WITHOUT a cofactor).

When the protein has NO cofactor to anchor the active site to, there is no
centre atom defining the docking box. In that case molechestra runs **fpocket** over
the protein and offers:

  * dock in the most likely cavity (rank 1)                   -> --pockets 1
  * dock in the N most likely ones and keep the best          -> --pockets 2
  * choose it by hand looking at the table                    -> --review-pocket
  * skip fpocket because you know the cavity and give the box -> --center-on xyz
                                                                 --center-xyz X,Y,Z --box A,B,C

fpocket sorts the cavities by their Score (higher = more likely as a binding
site); it also reports a Druggability Score and a volume. molechestra takes the
centroid of the alpha spheres as the centre of the box and sizes the box to the
extent of the cavity + padding (or honours --box if you pass it).

Output: list of Pocket sorted by rank (1 = best) + a table in the log.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .errors import PreflightError, StageError
from .shell import copy_file, run

LOG = logging.getLogger("molechestra")

#: padding (A) added on each side of the extent of the cavity
DEFAULT_PAD = 4.0
#: the box is never smaller than this (protocol default) nor larger than that
MIN_BOX = 20.0
MAX_BOX = 30.0


@dataclass
class Pocket:
    rank: int
    center: list[float]
    box: list[float]
    score: float | None = None
    druggability: float | None = None
    volume: float | None = None
    n_alpha: int | None = None
    extent: list[float] = field(default_factory=list)
    files: dict = field(default_factory=dict)

    def as_candidate(self) -> dict:
        d = asdict(self)
        d["source"] = (f"fpocket: cavity #{self.rank} "
                       f"(score={_f(self.score)}, drug={_f(self.druggability)}, "
                       f"vol={_f(self.volume)} A^3)")
        return d


def _f(v) -> str:
    return f"{v:.3f}" if isinstance(v, (int, float)) else "n/a"


# --------------------------------------------------------------------------- #
def check_fpocket() -> None:
    if shutil.which("fpocket") is None:
        raise PreflightError(
            "fpocket is not in the PATH and it is needed to look for the "
            "cavity (protein without a cofactor).\n"
            "  Install it:  conda install -n molechestra -c conda-forge fpocket\n"
            "               (or simply:  molechestra install)\n"
            "  Alternative without fpocket: if you already know the site, pass "
            "the box by hand:\n"
            "    molechestra separate --center-on xyz --center-xyz X,Y,Z --box 20,20,20")


# --------------------------------------------------------------------------- #
def find_pockets(protein_pdb: Path, work: Path, *, pad: float = DEFAULT_PAD,
                 box_override: list[float] | None = None,
                 min_score: float | None = None) -> list[Pocket]:
    """Run fpocket over `protein_pdb` and return the cavities sorted by rank
    (1 = best score). The raw results are left in <work>/fpocket/."""
    check_fpocket()
    protein_pdb = Path(protein_pdb)
    if not protein_pdb.exists() or protein_pdb.stat().st_size == 0:
        raise StageError(f"[pockets] {protein_pdb} does not exist (or is empty)")

    # fpocket writes <stem>_out/ NEXT TO the input -> we work in a subfolder of
    # our own so as not to litter the work dir.
    fdir = Path(work) / "fpocket"
    fdir.mkdir(parents=True, exist_ok=True)
    local = fdir / protein_pdb.name
    if local.resolve() != protein_pdb.resolve():
        copy_file(protein_pdb, local)
    out_dir = fdir / f"{local.stem}_out"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    run(["fpocket", "-f", local.name], stage="pockets", cwd=fdir, tag="fpocket")

    if not out_dir.exists():
        raise StageError(
            f"[pockets] fpocket did not generate {out_dir.name}. Check that "
            f"{protein_pdb.name} has valid protein atoms.")

    info = _parse_info(out_dir / f"{local.stem}_info.txt")
    geoms = _pocket_geometries(out_dir)
    if not geoms:
        raise StageError(
            "[pockets] fpocket found no cavity at all.\n"
            "  Options: check the structure (is it only a fragment?), or pass "
            "the box by hand:\n"
            "    --center-on xyz --center-xyz X,Y,Z --box 20,20,20")

    pockets: list[Pocket] = []
    for rank, (pid, center, extent, files) in enumerate(geoms, start=1):
        props = info.get(rank, {})
        box = list(box_override) if box_override else _suggest_box(extent, pad)
        pockets.append(Pocket(
            rank=rank, center=[round(c, 3) for c in center],
            box=[round(b, 1) for b in box],
            score=props.get("score"), druggability=props.get("druggability"),
            volume=props.get("volume"), n_alpha=props.get("n_alpha"),
            extent=[round(e, 2) for e in extent], files=files))

    if min_score is not None:
        keep = [p for p in pockets if (p.score or 0.0) >= min_score]
        if not keep:
            raise StageError(
                f"[pockets] no cavity clears --pocket-min-score "
                f"{min_score} (the best one was {_f(pockets[0].score)}). Lower "
                f"the threshold or define the box by hand (--center-on xyz).")
        pockets = keep

    (Path(work) / "pockets.json").write_text(
        json.dumps([p.as_candidate() for p in pockets], indent=2),
        encoding="utf-8")
    return pockets


# --------------------------------------------------------------------------- #
def _parse_info(info_file: Path) -> dict[int, dict]:
    """Parse <prot>_info.txt: a 'Pocket N :' block with 'key : value'."""
    props: dict[int, dict] = {}
    if not info_file.exists():
        LOG.warning("pockets: could not find %s (carrying on with the geometry "
                    "alone)", info_file.name)
        return props
    cur = None
    head = re.compile(r"^\s*Pocket\s+(\d+)\s*:", re.IGNORECASE)
    for line in info_file.read_text(encoding="utf-8",
                                    errors="replace").splitlines():
        m = head.match(line)
        if m:
            cur = int(m.group(1))
            props[cur] = {}
            continue
        if cur is None or ":" not in line:
            continue
        key, _, val = line.partition(":")
        key = key.strip().lower()
        try:
            num = float(val.strip())
        except ValueError:
            continue
        if key == "score":
            props[cur]["score"] = num
        elif "druggability" in key:
            props[cur]["druggability"] = num
        elif "alpha spheres" in key and "apolar" not in key:
            props[cur]["n_alpha"] = int(num)
        elif key.startswith("volume"):
            props[cur]["volume"] = num
    return props


def _pocket_geometries(out_dir: Path):
    """[(id, center, extent, files)] per cavity, in fpocket's ranking order
    (the pocketN_* files are numbered by rank; the index may start at 0 or at 1
    depending on the version, which is why they are sorted numerically)."""
    pockets_dir = out_dir / "pockets"
    if not pockets_dir.exists():
        return []
    verts = sorted(pockets_dir.glob("pocket*_vert.pqr"),
                   key=lambda f: _num(f.name))
    atms = {(_num(f.name)): f for f in pockets_dir.glob("pocket*_atm.pdb")}
    geoms = []
    for v in verts:
        pid = _num(v.name)
        coords = _pqr_coords(v)
        if not coords and pid in atms:
            coords = _pdb_coords(atms[pid])
        if not coords:
            LOG.warning("pockets: cavity %s has no readable coordinates; "
                        "skipped", v.name)
            continue
        center = [sum(c[i] for c in coords) / len(coords) for i in range(3)]
        extent = [max(c[i] for c in coords) - min(c[i] for c in coords)
                  for i in range(3)]
        files = {"vert": str(v)}
        if pid in atms:
            files["atm"] = str(atms[pid])
        geoms.append((pid, center, extent, files))
    return geoms


def _num(name: str) -> int:
    m = re.search(r"pocket(\d+)_", name)
    return int(m.group(1)) if m else 10**6


def _pqr_coords(pqr: Path) -> list[tuple[float, float, float]]:
    """Coordinates of the alpha spheres. In a PQR the last 5 fields are
    x y z charge radius (the column widths vary between versions, which is why
    they are read as tokens from the end)."""
    coords = []
    for line in pqr.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        try:
            x, y, z = (float(parts[-5]), float(parts[-4]), float(parts[-3]))
        except ValueError:
            continue
        coords.append((x, y, z))
    return coords


def _pdb_coords(pdb: Path) -> list[tuple[float, float, float]]:
    from . import pdbio
    return [(a.x, a.y, a.z) for a in pdbio.iter_atoms(pdb)]


def _suggest_box(extent: list[float], pad: float) -> list[float]:
    """Box = extent of the cavity + padding on each side, clamped to
    [MIN_BOX, MAX_BOX] so as not to leave the validated regime of the
    protocol."""
    return [min(MAX_BOX, max(MIN_BOX, e + 2 * pad)) for e in extent]


# --------------------------------------------------------------------------- #
def table_lines(pockets: list[Pocket], chosen: list[int] | None = None
                ) -> list[str]:
    out = [("  rank | score  | drug  | volume(A^3)  | n_alpha | "
           "centre (x, y, z)            | box (A)"),
           ("  -----+--------+-------+--------------+---------+"
           "-----------------------------+-----------------")]
    for p in pockets:
        mark = " <=" if chosen and p.rank in chosen else ""
        out.append(
            f"  {p.rank:>4} | {_f(p.score):>6} | {_f(p.druggability):>5} | "
            f"{_f(p.volume):>12} | {p.n_alpha or '-'!s:>7} | "
            f"{p.center[0]:8.3f},{p.center[1]:8.3f},{p.center[2]:8.3f} | "
            f"{p.box[0]:.0f},{p.box[1]:.0f},{p.box[2]:.0f}{mark}")
    return out


def log_table(pockets: list[Pocket], chosen: list[int] | None = None) -> None:
    LOG.info("pockets: cavities detected by fpocket (sorted by score):")
    for line in table_lines(pockets, chosen):
        LOG.info("%s", line)


def review_interactive(pockets: list[Pocket], default: list[int]) -> list[int]:
    """Let the cavities be chosen by hand (or hand over to manual
    coordinates)."""
    print("\n=== Candidate cavities (fpocket) ===")
    for line in table_lines(pockets, default):
        print(line)
    print("  Options: <enter> accepts the marked one | '1,2' several | "
          "'x X,Y,Z' manual box")
    try:
        ans = input(f"  Choose cavity(ies) [default {','.join(map(str, default))}]: "
                    ).strip()
    except EOFError:
        return default
    if not ans:
        return default
    if ans.lower().startswith("x"):
        raise PreflightError(
            "Manual box asked for in the review. Run again with:\n"
            f"    molechestra separate --center-on xyz --center-xyz "
            f"{ans[1:].strip() or 'X,Y,Z'} --box 20,20,20")
    picks = []
    for tok in ans.replace(" ", ",").split(","):
        if tok.isdigit():
            r = int(tok)
            if any(p.rank == r for p in pockets):
                picks.append(r)
    return picks or default


# --------------------------------------------------------------------------- #
def pockets_cmd(ctx) -> None:
    """Subcommand `molechestra pockets`: runs fpocket and shows the table, to
    inspect cavities (and copy centre/box into --center-xyz/--box)."""
    a = ctx.args
    p = ctx.paths
    protein = None
    for cand in (getattr(a, "protein", None), getattr(a, "structure", None)):
        if cand:
            protein = Path(cand)
            break
    if protein is None:
        protein = p.protein_raw
    if not protein.exists():
        raise PreflightError(
            "pockets needs a protein: pass --protein FILE.pdb (or "
            "--structure), or run 'molechestra separate' first so that "
            f"{p.protein_raw.name} is in the work dir.")
    if protein.suffix.lower() in (".cif", ".mmcif"):
        # F350: to a file of its own. On top of full.pdb it wiped the
        # structure with the loops that 'separate' had already modelled.
        converted = p.pockets_input_pdb
        run(["gemmi", "convert", str(protein), str(converted)],
            stage="pockets", tag="gemmi")
        protein = converted

    n = int(getattr(a, "pockets", None) or 5)
    found = find_pockets(protein, ctx.work,
                         pad=float(getattr(a, "pocket_pad", None) or DEFAULT_PAD),
                         box_override=_box_override(a))
    # F16: the subcommand ignored --pocket-min-score, so the table the user was
    # looking at was not the one 'dock' would then use.
    min_score = getattr(a, "pocket_min_score", None)
    if min_score is not None:
        before = len(found)
        found = [c for c in found if c.score is None or c.score >= float(min_score)]
        LOG.info("pockets: --pocket-min-score %.3f -> %d of %d cavities",
                 float(min_score), len(found), before)
        if not found:
            raise PreflightError(
                f"no cavity reaches --pocket-min-score {min_score}. "
                "Lower the threshold or fix the box by hand with "
                "--center-on xyz.")
    log_table(found[:max(n, 1)])
    print()
    print(f"Cavities written to {ctx.work / 'pockets.json'} "
          f"(fpocket raw output in {ctx.work / 'fpocket'}).")
    best = found[0]
    print("\nTo dock in the best cavity:")
    print("  molechestra all --center-on pocket --pockets 1 ...")
    print("To fix it by hand (the exact equivalent of #1):")
    print(f"  molechestra all --center-on xyz --center-xyz "
          f"{best.center[0]:.3f},{best.center[1]:.3f},{best.center[2]:.3f} "
          f"--box {best.box[0]:.0f},{best.box[1]:.0f},{best.box[2]:.0f} ...")


def _box_override(a) -> list[float] | None:
    box = getattr(a, "box", None)
    if not box:
        return None
    try:
        vals = [float(v) for v in str(box).split(",")]
        assert len(vals) == 3
    except (ValueError, AssertionError):
        raise PreflightError("--box must be 'X,Y,Z' (A), e.g. 20,20,20")
    return vals
