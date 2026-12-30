"""flexres.py - OPT-IN docking with flexible side chains (`--flex-residues`).

WHAT IT IS
----------
By default molechestra docks against a COMPLETELY RIGID receptor: `obabel -xr` over
`recN.pdb` (protein + cofactor + metals + the waters of `--dock-waters`). That
is the receptor **the whole validation of the project is measured with** (Astex
Diverse Set, top-1 58.1 %), so it does not move.

`--flex-residues "A:45,B:23"` opens a SECOND route, used only when it is asked
for: the chosen side chains are sampled by Vina together with the ligand, and
the conformation they end up in travels to the complex that goes to MD.

WHY IT IS NOT THE DEFAULT, AND WHY IT IS NOT A FAIR COMPARISON EITHER
----------------------------------------------------------------------
The flexible route needs a receptor split into a rigid part and a flexible
part, and the only tool in the stack that writes that pair is Meeko
(`mk_prepare_receptor.py -f`, meeko 0.7.1). Meeko is NOT obabel: it perceives
residues from chemical templates and assigns Gasteiger charges, where
`obabel -xr` types by element/neighbours and leaves the charges at 0 (measured
in F102: the types match except S->SA and some C->A, and the Vina/Vinardo score
of 35 poses was identical, max |dE| = 0.0 kcal/mol).

  -> So a run with `--flex-residues` differs from the default one in TWO
     things at once: the side chains move AND the receptor was prepared by
     another tool. Any difference in score cannot be attributed to
     "flexibility" alone. molechestra SAYS SO (a WARNING in the stage and a note in
     dock_energies.json) instead of letting it pass as if it were the same
     receptor.

KNOWN LIMITATION OF THE MEEKO ROUTE (F102, measured on 2026-11-19)
-------------------------------------------------------------------
`mk_prepare_receptor.py` REJECTS the H of the cofactors of 5G6R_holo (NADPH)
and 3ZDN_SS (FAD) even with a template of its own. Everything molechestra puts in
the receptor that is not a standard residue -cofactor, metals, the waters of
`--dock-waters`- is in that position. When that happens the stage ABORTS with
the reason and the ways out (`--flex-templates`, or the rigid default); it does
not silently dock against a receptor missing the cofactor, which would be
another system.

HOW THE SIDE CHAINS COME BACK
-----------------------------
Vina writes the flexible residues inside each MODEL of the output pdbqt,
between `BEGIN_RES` and `END_RES`. molechestra splits that file: the ligand models
go to `dock_out.pdbqt` (byte for byte what the rest of the pipeline already
read, so nothing downstream changes) and the side chains to
`flex_sidechains.json`, one entry per pose.

`assemble` reads `protein_amber.pdb`, replaces IN MEMORY the coordinates of
those atoms with the ones of the CHOSEN pose, and writes the result to
`complex.pdb`. **The file `protein_amber.pdb` is NOT touched**: it keeps the
crystal rotamer, which is what `placepose`, `crossdock` and `metal_mcpb` go on
reading. It works cleanly because it carries HEAVY ATOMS ONLY and tleap
rebuilds the hydrogens: the H of a side chain that moved are built in the new
geometry, not dragged from the old one.

If an atom of the moved side chain cannot be found in `protein_amber.pdb`, the
stage ABORTS: ignoring it would send to MD a side chain half in one
conformation and half in the other.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from .errors import PreflightError, StageError

LOG = logging.getLogger("molechestra")

#: what Meeko appends to the basename of `-p/--write_pdbqt` when there are
#: flexible residues (meeko 0.7.1, `--write_pdbqt`: "adds _rigid/_flex with
#: flexible residues")
MEEKO_RIGID_SUFFIX = "_rigid.pdbqt"
MEEKO_FLEX_SUFFIX = "_flex.pdbqt"

#: `-f/--flexres` of mk_prepare_receptor.py: "specify the flexible residues by
#: the chain ID and residue number, e.g. -f ':42,B:23' ... (leave chain ID
#: empty if omitted in input PDB or mmCIF)"
_RE_RES = re.compile(r"^([A-Za-z0-9]?):(-?\d+)$")

#: Vina wraps each flexible residue of the output in these records (the
#: AutoDock flexible-residue format)
BEGIN_RES = "BEGIN_RES"
END_RES = "END_RES"


# --------------------------------------------------------------------------- #
# The specification                                                            #
# --------------------------------------------------------------------------- #
def parse_spec(spec: str | None) -> list[tuple[str, int]]:
    """'A:45,B:23' -> [('A', 45), ('B', 23)]. ':42' -> [('', 42)].

    It is validated here and not by Meeko so that a typo aborts BEFORE
    preparing anything, which is the invariant of the project.
    """
    if not spec:
        return []
    out: list[tuple[str, int]] = []
    for raw in str(spec).split(","):
        token = raw.strip()
        if not token:
            continue
        m = _RE_RES.match(token)
        if not m:
            raise PreflightError(
                f"--flex-residues '{token}' is not a residue: it is written "
                "'<chain>:<number>', separated by commas, e.g. "
                "--flex-residues \"A:45,B:23\".\n"
                "  Leave the chain empty (':42') only if the PDB has no chain "
                "identifier.")
        chain, resseq = m.group(1).upper(), int(m.group(2))
        if (chain, resseq) in out:
            raise PreflightError(
                f"--flex-residues: '{token}' is repeated.")
        out.append((chain, resseq))
    if not out:
        raise PreflightError(
            "--flex-residues was passed empty. Either name at least one "
            "residue ('A:45') or drop the option (the default receptor is "
            "completely rigid).")
    return out


def normalise_spec(residues: list[tuple[str, int]]) -> str:
    """Back to the canonical text, which is what goes to Meeko and to
    state.json (so that two different spellings of the same thing do not look
    like two different runs)."""
    return ",".join(f"{c}:{r}" for c, r in residues)


def wanted(args) -> list[tuple[str, int]]:
    """The flexible residues asked for on the console/state.json (empty =
    the default rigid route)."""
    return parse_spec(getattr(args, "flex_residues", None))


# --------------------------------------------------------------------------- #
# Preparing the receptor with Meeko                                            #
# --------------------------------------------------------------------------- #
#: the script of meeko that writes the rigid/flexible pair
MEEKO_BIN = "mk_prepare_receptor.py"


def meeko_argv(src_pdb: Path, basename: Path, residues: list[tuple[str, int]],
               templates: str | None = None) -> list[str]:
    """The exact argv. Apart so it can be tested without meeko installed.

    `--read_pdb` and not `-i`: `-i` goes through ProDy, which is not a
    dependency of molechestra.
    """
    argv = [MEEKO_BIN,
            "--read_pdb", str(src_pdb),
            "-o", str(basename),
            "-p",
            "-f", normalise_spec(residues)]
    if templates:
        argv += ["--add_templates", str(templates)]
    return argv


def prepare_receptor(ctx, residues: list[tuple[str, int]]) -> tuple[Path, Path]:
    """recN.pdb -> (receptor_mk_rigid.pdbqt, receptor_mk_flex.pdbqt).

    Returns the pair Vina has to be given. Aborts with the reason if Meeko
    cannot read the receptor (the usual case: a cofactor it has no template
    for, F102).
    """
    from .shell import run
    p = ctx.paths
    src = p.receptor_combined
    if not src.is_file():
        raise StageError(
            f"[recprep] {src.name} is missing: the combined receptor is built "
            "before the flexible route.")
    base = p.receptor_meeko_base
    rigid, flex = p.receptor_mk_rigid, p.receptor_mk_flex
    # leftovers of a failed attempt must not be taken for today's output
    for old in (rigid, flex):
        if old.exists():
            old.unlink()

    argv = meeko_argv(src, base, residues,
                      getattr(ctx.args, "flex_templates", None))
    try:
        run(argv, stage="recprep", tag="meeko")
    except StageError as e:
        raise StageError(f"{e}\n{meeko_failure_hint(ctx)}") from e

    missing = [f.name for f in (rigid, flex) if not f.is_file()
               or f.stat().st_size == 0]
    if missing:
        raise StageError(
            f"[recprep] {MEEKO_BIN} finished successfully but did not leave "
            f"{', '.join(missing)}.\n"
            f"  It was asked for the pair with '-p' and "
            f"'-f {normalise_spec(residues)}'; without a _flex file there are "
            "no flexible side chains to dock.\n"
            "  Check that those residues EXIST in the receptor with those "
            "chain identifiers and numbers (they are the ones of "
            f"{src.name}).")
    check_flex_residues(flex, residues)
    return rigid, flex


def meeko_failure_hint(ctx) -> str:
    """Why Meeko usually fails here, and what to do. It is not a guess: it was
    measured in F102 with the cofactors of 5G6R_holo and 3ZDN_SS."""
    return (
        f"  {MEEKO_BIN} could not prepare the receptor. The usual cause "
        "(measured, F102) is that molechestra puts into the docking receptor "
        "things meeko has no chemical template for:\n"
        "    the cofactor with its H, the structural metals, and the waters "
        "of --dock-waters.\n"
        "  Ways out, in order:\n"
        "    * drop --flex-residues: the default receptor (obabel -xr, "
        "completely rigid) is the one all the validation of the project is "
        "measured with;\n"
        "    * pass --flex-templates <file.json|RESNAME:file.sdf>, which goes "
        f"straight to '{MEEKO_BIN} --add_templates';\n"
        "    * dock without that component in the receptor (e.g. "
        "--dock-waters none), knowing that it is ANOTHER system.\n"
        "  What molechestra does NOT do is carry on without the cofactor: that "
        "would be docking against a different receptor without saying so.")


def check_not_bonded(ctx, residues: list[tuple[str, int]]) -> None:
    """Abort if a residue asked for as flexible takes part in a bond that
    tleap DECLARES (`bonds.json`: disulfide, bonded metal, covalent cofactor)
    or belongs to an MCPB unit.

    Why it matters: tleap builds those bonds with a `bond mol.i.SG mol.j.SG`
    over whatever coordinates arrive. If Vina rotated that side chain, the two
    atoms end up wherever the search left them and the bond is built STRETCHED,
    without a word (F56 is exactly this mechanism, the other way round). The
    docking does not know the bond exists, so it cannot respect it.
    """
    from . import bonds, metalsites
    p = ctx.paths
    wanted_keys = {(c.upper(), int(r)) for c, r in residues}
    culprits: list[str] = []
    # The metal sites are looked at DIRECTLY and not only through bonds.json:
    # `metalsites.bonds_of()` deliberately skips the MCPB ones (it is 'param'
    # that writes their bonds, two stages later), so at `recprep` time an MCPB
    # site leaves no bond and no mcpb_sites.json behind. Without this, a His
    # that coordinates the metal went through as flexible and the QM model was
    # derived on one rotamer while the complex carried another.
    for s in metalsites.load(p.metal_sites_json):
        for lig in s.get("ligandos", []):
            if "chain" not in lig:
                continue
            key = ((lig.get("chain") or "").upper(), int(lig.get("resseq", -1)))
            if key in wanted_keys:
                culprits.append(
                    f"{lig.get('resname', '?')} {key[0]}:{key[1]} "
                    f"(coordinates {s.get('descripcion', 'a metal site')}"
                    + (", MCPB" if s.get("paquete") == "mcpb" else "") + ")")
    for b in bonds.load(p.bonds_json):
        for end in ("a", "b"):
            e = b.get(end) or {}
            key = ((e.get("chain") or "").upper(), int(e.get("resseq", -1)))
            if key in wanted_keys:
                culprits.append(
                    f"{e.get('resname', '?')} {key[0]}:{key[1]} "
                    f"({b.get('tipo', 'bond')} through {e.get('atom', '?')})")
    if not culprits:
        return
    raise PreflightError(
        "--flex-residues asks for side chains that take part in a bond tleap "
        f"declares: {'; '.join(sorted(set(culprits)))}.\n"
        "  tleap builds those bonds over whatever coordinates arrive. If Vina "
        "turns that side chain, the bond comes out STRETCHED and nothing says "
        "so (the mechanism of F56).\n"
        "  The docking does not know the bond is there, so it cannot respect "
        "it: those residues cannot be flexible.\n"
        "  Options: take them out of --flex-residues, or prepare the system "
        "without that bond if it is not real.")


def check_flex_residues(flex_pdbqt: Path, residues) -> None:
    """That the _flex file really carries the residues that were asked for.

    Meeko does not fail if a residue of `-f` does not exist: it writes the file
    without it, and the docking would come out rigid where flexibility was
    asked for.
    """
    present = {(c, r) for c, r, _ in flex_blocks(
        flex_pdbqt.read_text(encoding="utf-8", errors="replace"))}
    missing = [f"{c}:{r}" for c, r in residues if (c, r) not in present]
    if missing:
        raise StageError(
            f"[recprep] {flex_pdbqt.name} does not carry "
            f"{', '.join(missing)}: {MEEKO_BIN} did not make "
            f"{'them' if len(missing) > 1 else 'it'} flexible.\n"
            f"  It does carry: "
            f"{', '.join(f'{c}:{r}' for c, r in sorted(present)) or '(none)'}.\n"
            "  The chain and the number have to be the ones of the receptor "
            "PDB. A residue with no rotatable side chain (GLY, ALA, PRO) "
            "cannot be flexible either.")


# --------------------------------------------------------------------------- #
# Reading the BEGIN_RES/END_RES blocks                                         #
# --------------------------------------------------------------------------- #
def flex_blocks(text: str):
    """Yields (chain, resseq, [lines]) for each BEGIN_RES ... END_RES block.

    The header is 'BEGIN_RES <resname> <chain> <resseq>'; with no chain
    identifier Vina leaves the field out, so the number is taken from the END
    of the record and the chain from what is left.
    """
    chain = ""
    resseq = None
    buf: list[str] = []
    inside = False
    for line in text.splitlines():
        if line.startswith(BEGIN_RES):
            parts = line.split()
            if len(parts) < 3:
                raise StageError(
                    f"[dock] a '{BEGIN_RES}' record of the output cannot be "
                    f"read: '{line}'. It is expected to be "
                    f"'{BEGIN_RES} <resname> [<chain>] <resseq>'.")
            try:
                resseq = int(parts[-1])
            except ValueError as e:
                raise StageError(
                    f"[dock] the residue number of '{line}' is not a "
                    "number.") from e
            chain = parts[2].upper() if len(parts) >= 4 else ""
            buf, inside = [], True
            continue
        if line.startswith(END_RES):
            if inside:
                yield chain, resseq, buf
            inside = False
            buf = []
            continue
        if inside:
            buf.append(line)


def split_poses(text: str) -> tuple[str, list[dict]]:
    """Separates the output of a flexible docking.

    Returns (ligand_pdbqt, sidechains), where `ligand_pdbqt` is the same file
    WITHOUT the flexible-residue blocks (which is what the rest of the pipeline
    already knows how to read) and `sidechains` has one entry per MODEL:

        {"pose": 1, "residues": [{"chain": "A", "resseq": 45,
                                  "resname": "TYR",
                                  "atoms": [{"name": "CB",
                                             "x": .., "y": .., "z": ..}]}]}

    A pdbqt with no BEGIN_RES at all comes back with an empty list: it is the
    caller who knows whether flexibility had been asked for.
    """
    lig_lines: list[str] = []
    poses: list[dict] = []
    current: list[dict] | None = None
    inside_res = False
    res_head: tuple[str, str, int] | None = None
    atoms: list[dict] = []

    for line in text.splitlines():
        if line.startswith("MODEL"):
            current = []
            poses.append({"pose": len(poses) + 1, "residues": current})
            lig_lines.append(line)
            continue
        if line.startswith(BEGIN_RES):
            parts = line.split()
            if len(parts) < 3:
                raise StageError(
                    f"[dock] a '{BEGIN_RES}' record of the output cannot be "
                    f"read: '{line}'.")
            resname = parts[1]
            try:
                resseq = int(parts[-1])
            except ValueError as e:
                raise StageError(
                    f"[dock] the residue number of '{line}' is not a "
                    "number.") from e
            chain = parts[2].upper() if len(parts) >= 4 else ""
            res_head = (chain, resname, resseq)
            atoms = []
            inside_res = True
            continue
        if line.startswith(END_RES):
            if inside_res and res_head is not None:
                if current is None:          # a pdbqt with a single model
                    current = []
                    poses.append({"pose": 1, "residues": current})
                chain, resname, resseq = res_head
                current.append({"chain": chain, "resname": resname,
                                "resseq": resseq, "atoms": atoms})
            inside_res = False
            res_head, atoms = None, []
            continue
        if inside_res:
            if line.startswith(("ATOM", "HETATM")):
                atoms.append(_atom_of(line))
            continue
        lig_lines.append(line)

    if not any(p["residues"] for p in poses):
        poses = []
    return "\n".join(lig_lines) + "\n", poses


def _atom_of(line: str) -> dict:
    """One PDBQT atom line -> dict. The columns are the PDB ones; the AutoDock
    type is at 78 onwards and is not needed here (what travels to the complex
    are the coordinates, and tleap rebuilds the H)."""
    try:
        return {"name": line[12:16].strip(),
                "x": float(line[30:38]), "y": float(line[38:46]),
                "z": float(line[46:54])}
    except ValueError as e:
        raise StageError(
            f"[dock] an atom of a flexible residue cannot be read: "
            f"'{line}'.") from e


# --------------------------------------------------------------------------- #
# Persisting and applying                                                      #
# --------------------------------------------------------------------------- #
def write_sidechains(path: Path, poses: list[dict], *, residues,
                     poses_file: str) -> None:
    """flex_sidechains.json: the record of what moved, pose by pose.

    `poses_file` is the pdbqt these conformations came out of: pose #3 of this
    file is pose #3 of that one, and nothing else.
    """
    Path(path).write_text(json.dumps(
        {"flex_residues": normalise_spec(residues),
         "poses_file": poses_file,
         "poses": poses}, indent=2), encoding="utf-8")


def load_sidechains(path: Path) -> dict | None:
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        raise StageError(
            f"[assemble] {path.name} cannot be read ({e}): it is what carries "
            "the conformation of the flexible side chains. Re-run 'dock'."
        ) from e


#: a side chain that Vina moved by more than this is worth saying out loud: it
#: is no longer a rotamer tweak, it is another conformation of the site. It is
#: a CHOSEN number, not a measured one: it is roughly the displacement a chi1
#: rotation gives at CG, so beyond it the change is no longer a tweak. It only
#: decides a WARNING; nothing in the preparation depends on it.
BIG_MOVE = 2.0

#: the anchor of a flexible residue does NOT move: it is the rigid part the
#: side chain hangs off. Measured in the output of vina 1.2.7 (the GPU station,
#: 2026-11-23): the block's ROOT is CA and CB is the first BRANCH, whose
#: position the rigid CA-CB bond fixes; N, C and O do not even come back.
#: The tolerance is the round-trip error of the PDBQT, which carries three
#: decimals (<= 0.001 A), with a wide margin; it is not a physical threshold.
ANCHOR_TOLERANCE = 0.1
ANCHOR_ATOMS = ("N", "CA", "C", "O", "CB")

#: backbone atoms that are NOT part of the side chain: they are what is left
#: out when checking that the whole side chain came back (OXT only shows up on
#: a terminal residue).
BACKBONE = ("N", "C", "O", "OXT")


def apply_to_atoms(atoms: list, sidechains: list[dict]) -> list[dict]:
    """Overwrites, in the list of `pdbio.Atom` of the protein, the coordinates
    of the side chains that Vina moved. Returns one report per residue.

    It works on `protein_amber.pdb`, which carries HEAVY ATOMS ONLY: tleap
    rebuilds the H of the moved side chain in its new geometry, instead of
    dragging them from the old one.

    An atom of the pose that is not in the protein ABORTS: a side chain half
    moved is not a conformation of anything.
    """
    import math

    index = {}
    by_residue: dict[tuple, list] = {}
    for at in atoms:
        key = ((at.chain or "").upper(), int(at.resseq))
        index[(*key, at.name.strip())] = at
        by_residue.setdefault(key, []).append(at.name.strip())

    report: list[dict] = []
    for res in sidechains:
        chain = (res.get("chain") or "").upper()
        resseq = int(res["resseq"])
        moved = 0
        worst = 0.0
        missing: list[str] = []
        for a in res.get("atoms", []):
            key = (chain, resseq, a["name"])
            target = index.get(key)
            if target is None:
                missing.append(a["name"])
                continue
            d = math.dist((target.x, target.y, target.z),
                          (a["x"], a["y"], a["z"]))
            if a["name"] in ANCHOR_ATOMS and d > ANCHOR_TOLERANCE:
                raise StageError(
                    f"[assemble] the backbone atom {a['name']} of "
                    f"{res.get('resname', '?')} {chain}:{resseq} moved "
                    f"{d:.2f} A between the receptor and the docked pose, and "
                    f"it should not move at all (it is the anchor of the "
                    f"flexible side chain).\n"
                    "  Applying it would deform the backbone. It means that "
                    "the receptor of 'dock' and protein_amber.pdb are not the "
                    "same structure: re-run 'recprep' and 'dock'.")
            worst = max(worst, d)
            target.x, target.y, target.z = a["x"], a["y"], a["z"]
            moved += 1
        if missing:
            raise StageError(
                f"[assemble] the flexible side chain of "
                f"{res.get('resname', '?')} {chain}:{resseq} carries atoms "
                f"that protein_amber.pdb does not have: {', '.join(missing)}.\n"
                "  Writing the rest would leave half the side chain in the "
                "docked conformation and half in the crystal one.\n"
                "  It usually means that 'protonate' and 'recprep' ran over "
                "different structures: re-run the pipeline from 'protonate'.")
        # the WHOLE side chain has to have come back. The check the other way
        # round (an atom of the pose that is not in the protein) is above; this
        # one catches the opposite, which the format allows: a block with fewer
        # atoms would leave part of the side chain in the docked conformation
        # and part in the crystal one, with stretched C-C bonds that the 2.5 A
        # check of 'validate' does not see.
        came_back = {a["name"] for a in res.get("atoms", [])}
        expected = [n for n in by_residue.get((chain, resseq), [])
                    if n not in BACKBONE]
        absent = [n for n in expected if n not in came_back]
        if absent:
            raise StageError(
                f"[assemble] the pose brings back only {len(came_back)} atoms "
                f"of the side chain of {res.get('resname', '?')} "
                f"{chain}:{resseq}, and {', '.join(absent)} "
                f"{'are' if len(absent) > 1 else 'is'} missing.\n"
                "  Moving only part of it would leave the side chain half in "
                "the docked conformation and half in the crystal one, with "
                "stretched bonds that nothing downstream detects.\n"
                "  Check that the residue really came out flexible in "
                "receptor_mk_flex.pdbqt and that 'dock' and 'protonate' ran "
                "over the same structure.")
        report.append({"chain": chain, "resseq": resseq,
                       "resname": res.get("resname"),
                       "atoms_moved": moved,
                       "max_displacement": round(worst, 3)})
    return report


def describe(report: list[dict]) -> str:
    return "; ".join(
        f"{r['resname'] or '?'} {r['chain']}:{r['resseq']} "
        f"{r['atoms_moved']} atoms, max {r['max_displacement']:.2f} A"
        for r in report)
