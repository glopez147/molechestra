"""Stage 8 - Assemble the complex for tleap (spec §5.8).

Concatenate into a single PDB: protein (heavy atoms, AMBER names) + cofactor
block(s) (names of the .prep through a map) + placed ligand(s).

The cofactor of the structure usually comes with PDB names (e.g. NDP) that do
NOT match those of the .prep (e.g. NPH of Ryde). An atom MAP 'prep_name
pdb_name' is used (spec §8.3). tleap rebuilds the H of the cofactor from the
.prep; only heavy atoms are handed over. If the names already match, the map is
the identity and can be left out (--cofactor-map).
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

from . import pdbio, reskey
from .context import Ctx, ligand_copies, has_cofactor, no_ligand
from .errors import PreflightError, StageError, ValidationError
from .preflight import check_files
from .resnames import TLEAP_WATER

LOG = logging.getLogger("molechestra")


def _parse_map(map_path: Path) -> list[tuple[str, str]]:
    """Reads the 'prep pdb' map (pairs per line, in the ORDER of the .prep)."""
    tokens = []
    for line in map_path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        tokens.extend(line.split())
    if len(tokens) % 2 != 0:
        raise StageError(f"[assemble] the map {map_path.name} has an odd "
                         "number of tokens; they must be 'prep pdb' pairs.")
    return [(tokens[i], tokens[i + 1]) for i in range(0, len(tokens), 2)]


def unit_atom_names(path, unit: str) -> list[str]:
    """Atom names of `unit` in an AMBER .prep or .lib/.off.

    Empty list when the file cannot be read or does not hold that unit: this
    feeds a CHECK, and a file that could not be parsed is not evidence that
    the names are wrong (F501).

    .prep: the unit is declared on a line `<UNIT>  INT  1`, then come the
    `CORR OMIT DU BEG` line and the charge line, and then one line per atom
    (index, name, type, ...) until a blank line. The three DUMM atoms are not
    atoms of the residue.
    .lib/.off: the `!entry.<UNIT>.unit.atoms table` section, one line per atom
    with the name quoted first.
    """
    import re

    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    names: list[str] = []
    if p.suffix.lower() in (".lib", ".off"):
        want = f"!entry.{unit}.unit.atoms table"
        inside = False
        for line in text.splitlines():
            if line.startswith("!"):
                inside = line.strip().startswith(want)
                continue
            if inside:
                m = re.match(r'\s*"([^"]+)"', line)
                if m:
                    names.append(m.group(1))
        return names
    head = re.compile(rf"^\s*{re.escape(unit)}\s+INT\s+\d+\s*$")
    # F503 (scientific review of 2026-12-06): the topological column also
    # takes '4'. With [MESB3] that line was not an atom, was read as the end
    # of the unit, and the list came back TRUNCATED: the guard then aborted a
    # legitimate run blaming the names.
    atom = re.compile(r"^\s*\d+\s+(\S+)\s+(\S+)\s+[MESB34]\s")
    # what legitimately ends the atom block of a unit in a .prep
    ends = ("LOOP", "IMPROPER", "DONE", "CHARGE", "STOP")
    state = 0           # 0 = looking for the unit, 1 = header lines, 2 = atoms
    for line in text.splitlines():
        if state == 0:
            if head.match(line):
                state = 1
            continue
        if state == 1:
            # 'CORR OMIT DU BEG' and the charge line, then the atoms start
            if atom.match(line):
                state = 2
            else:
                continue
        if state == 2:
            m = atom.match(line)
            if not m:
                if line.strip() and not line.strip().upper().startswith(ends):
                    # a line in the middle of the atoms that was not
                    # understood: the honest answer is 'I could not read it',
                    # never half a unit
                    return []
                break
            if m.group(2).upper() != "DU":
                names.append(m.group(1))
    return names


def check_cofactor_names(written, *, prep, unit: str, chain: str) -> None:
    """F501: do the names being handed to tleap exist in the cofactor's unit?

    The cofactor of a structure comes with the names of the PDB (NAP: O5B,
    C1D, O1N...) and the published units use their own (Ryde's NPD: C'A1,
    OPN1...). Without `--cofactor-map`, `assemble` assumes the identity, and
    tleap then builds the atoms it does not recognise WITHOUT A TYPE: the run
    dies in the second pass -after the docking and after the charges- with a
    wall of `does not have a type` and no instruction. Measured preparing 1RA2
    with `--cofactor nadp-ryde` (the lab server, 2026-12-06).

    It looks in BOTH directions (F503, scientific review of 2026-12-06):

    * a name the unit does not have -> tleap builds it without a type;
    * a heavy atom of the unit that nobody writes -> tleap does NOT die: it
      builds it with the internal geometry of the .prep, in the orientation
      the Z-matrix gives it and not the one of the crystal. The system comes
      out with the right NATOM and the right charge and nothing says a word.
      Measured: `nad.map` (44 atoms) on the unit NPD (48) assembles a NADP+
      whose 2'-phosphate was INVENTED.

    It only speaks when the unit could be read; what it cannot read, it does
    not judge.
    """
    known = set(unit_atom_names(prep, unit))
    if not known:
        return None
    heavy = {n for n in known if not n.upper().startswith(("H", "D"))}
    written = list(written)
    missing = [n for n in written if n not in known]
    absent = sorted(n for n in heavy if n not in set(written))
    if not missing and not absent:
        return None
    head = f"[assemble] the cofactor of chain {chain}, unit {unit} of " \
           f"{Path(prep).name} ({len(known)} atoms, {len(heavy)} of them " \
           f"heavy):\n"
    body = ""
    if missing:
        hs = all(n.upper().startswith(("H", "D")) for n in missing)
        body += (
            f"  * {len(missing)} name(s) being written that the unit does "
            "NOT have: " + ", ".join(missing[:12])
            + ("..." if len(missing) > 12 else "") + "\n"
            + ("    They are all HYDROGENS: the cofactor is handed over with "
               "heavy atoms only and tleap rebuilds the H from the unit. "
               "Take them out of the structure's cofactor instead of writing "
               "a map for them.\n" if hs else
               "    tleap would create them WITHOUT A TYPE and abort in the "
               "second pass, after the docking and the charges.\n"))
    if absent:
        body += (
            f"  * {len(absent)} heavy atom(s) of the unit that NOBODY "
            "writes: " + ", ".join(absent[:12])
            + ("..." if len(absent) > 12 else "") + "\n"
            "    tleap does not fail on these: it would BUILD them with the "
            "internal geometry of the .prep instead of the coordinates of "
            "the structure, and the system would come out with the right "
            "NATOM and the right charge without a word. The usual cause is "
            "a map of another member of the same family (NAD(H) has four "
            "atoms fewer than NADP(H)).\n")
    raise PreflightError(
        head + body
        + "  The correspondence is given with --cofactor-map FILE "
          "('prep_name pdb_name' per heavy atom, in the order of the .prep; "
          "see molechestra/cofactors/nadph.map), or with a package whose names "
          "are already those of the structure.")


def apply_mcpb_units(atoms: list, mcpb_data: dict | None) -> int:
    """Renames each residue of the site to the MCPB unit that 'param' decided.

    Returns how many residues were renamed, and warns if a declared unit
    matched nothing.

    F408: the map was keyed by the RAW `icode` of the JSON on disk and looked
    up with the NORMALISED one of the atom. A unit written with `icode: null`
    (or with `resseq` as a string) did not match, and the residue reached tleap
    as a free CYS instead of as its MCPB unit, with the wrong parameters and
    without a word. Both sides go through `reskey` now.
    """
    units = (mcpb_data or {}).get("unidades", [])
    # a unit with no name does not rename: `ren.get(k)` + `if u` was the
    # old guard, and it is kept (scientific review of F408)
    ren = {k: u["unidad"] for k, u in reskey.index(units).items()
           if u.get("unidad")}
    if not ren:
        return 0
    renamed = set()
    for at in atoms:
        k = reskey.of(at)
        if k in ren:
            at.resname = ren[k]
            renamed.add(k)
    if len(renamed) != len(ren):
        LOG.warning(
            "assemble: %d MCPB unit(s) match no residue of the protein: %s. "
            "Those residues keep their crystal name and tleap is going to give "
            "them the parameters of a free residue (F408).",
            len(ren) - len(renamed),
            ", ".join(sorted(k.label() for k in ren if k not in renamed)))
    return len(renamed)

def assemble(ctx: Ctx) -> None:
    a = ctx.args
    p = ctx.paths

    protein_heavy = p.protein_amber
    check_files([(protein_heavy, "AMBER heavy-atom protein (output of "
                                 "'protonate')")])

    # cofactor blocks (none in apo mode)
    apo = not has_cofactor(ctx)
    chains: list[str] = []
    if p.cof_chains_json().exists():
        chains = [c["chain"] for c in json.loads(p.cof_chains_json().read_text())]
    elif not apo:
        raise StageError("[assemble] cof_chains.json is missing (run "
                         "'separate'). If the system carries no cofactor, use "
                         "--no-cofactor.")
    lib_resname = _cofactor_lib_resname(ctx) if chains else None
    if not chains:
        LOG.info("assemble: no cofactor (apo mode).")

    atom_map = None
    mp_original = None
    if getattr(a, "cofactor_map", None):
        mp = Path(a.cofactor_map)
        check_files([(mp, "cofactor prep<->PDB atom map")])
        # F219: the path was left in state.json, the file was not. The map
        # decides which atom of the .prep is which in the PDB: without it the
        # assembly can be neither redone nor audited.
        from . import inputs
        mp_original = mp.name
        mp = inputs.persist(ctx.paths.work, mp, inputs.COFACTOR_MAP_STEM,
                               stage="assemble",
                               what="the cofactor atom map "
                                   "(--cofactor-map)")
        atom_map = _parse_map(mp)
        LOG.info("assemble: cofactor map '%s' (%d heavy atoms)",
                 mp.name, len(atom_map))
    else:
        LOG.info("assemble: no --cofactor-map -> the identity is assumed "
                 "(names of the .prep == names of the PDB).")

    out_lines: list[str] = []
    serial = 0

    # 1) protein heavy atoms (it already has its own TER/END: re-emitted clean)
    prot_atoms = [at for at in pdbio.iter_atoms(protein_heavy)]
    # MCPB sites: the units were decided by 'param' (metal_mcpb.py)
    from . import metal_mcpb
    mcpb_data = metal_mcpb.load(ctx)
    n_renamed = apply_mcpb_units(prot_atoms, mcpb_data)
    # --flex-residues: the side chains Vina moved in the CHOSEN pose come back
    # into the protein here. It works because protein_amber.pdb carries heavy
    # atoms only: tleap rebuilds the H of the moved side chain in its new
    # geometry instead of dragging them from the crystal one (flexres.py).
    flex_report = _apply_flex_sidechains(ctx, prot_atoms)
    prev_chain = None
    for at in prot_atoms:
        if prev_chain is not None and at.chain != prev_chain:
            out_lines.append("TER")
        serial += 1
        out_lines.append(pdbio.format_atom(at, serial=serial))
        prev_chain = at.chain
    out_lines.append("TER")
    LOG.info("assemble: protein %d heavy atoms", len(prot_atoms))

    # 1bis) bonded metal sites (metal_sites.json): the metal/cluster and the
    # water that coordinates it, each with its own TER (without a TER, tleap
    # would chain them to the protein with a peptide bond). The bond to the
    # residue is declared by tleap.
    from . import metalsites
    for s in metalsites.load(p.metal_sites_json):
        if s.get("paquete") == "mcpb":
            continue                     # it goes below, with the MCPB names
        for r in s["residuos"]:
            for x in r["atoms"]:
                serial += 1
                at = pdbio.Atom("HETATM", serial, x["name"], r["resname"],
                                r["chain"], r["resseq"], x["x"], x["y"], x["z"],
                                x["element"])
                out_lines.append(pdbio.format_atom(at, serial=serial))
            out_lines.append("TER")
        LOG.info("assemble: bonded metal site %s (%d residue(s))",
                 s["descripcion"], len(s["residuos"]))
    for r in (mcpb_data or {}).get("extra", []):
        for x in r["atoms"]:
            serial += 1
            at = pdbio.Atom("HETATM", serial, x["name"], r["resname"],
                            r["chain"], r["resseq"], x["x"], x["y"], x["z"],
                            x["element"])
            out_lines.append(pdbio.format_atom(at, serial=serial))
        out_lines.append("TER")
    if mcpb_data:
        LOG.info("assemble: MCPB site(s): %d renamed residue(s), %d "
                 "metal/water residue(s)", n_renamed,
                 len(mcpb_data.get("extra", [])))

    # 2) cofactor(s): one block per copy, resseq 901+, chain A,B,...
    block_chain = ord("A")
    for k, chain in enumerate(chains):
        cof_raw = p.cof_raw(chain)
        check_files([(cof_raw, f"cofactor chain {chain} (output of "
                               f"'separate')")])
        coords_by_name = {at.name: at for at in pdbio.iter_atoms(cof_raw)}
        resseq = 901 + k
        ch = chr(block_chain + k)

        if atom_map:
            order = atom_map
        else:
            # identity: heavy atoms in file order
            order = [(at.name, at.name) for at in pdbio.iter_atoms(cof_raw)
                     if not _is_h(at)]
        # F501: before writing them, do those names exist in the unit the
        # parameters define? Without this the mismatch only shows up in the
        # second tleap pass, as atoms 'without a type'.
        cof_params = (getattr(a, "cofactor_prep", None)
                      or getattr(a, "cofactor_lib", None))
        if cof_params and lib_resname:
            check_cofactor_names([n for n, _ in order], prep=cof_params,
                                 unit=lib_resname, chain=chain)
        n_written = 0
        for prep_name, pdb_name in order:
            src = coords_by_name.get(pdb_name)
            if src is None:
                raise StageError(
                    f"[assemble] the map asks for the PDB atom '{pdb_name}' "
                    f"(-> prep '{prep_name}') in the cofactor of chain {chain}, "
                    f"but it does not exist. Atoms present: "
                    f"{sorted(coords_by_name)[:20]}...")
            serial += 1
            at = pdbio.Atom("HETATM", serial, prep_name, lib_resname, ch,
                            resseq, src.x, src.y, src.z, src.element or "")
            out_lines.append(pdbio.format_atom(at, serial=serial))
            n_written += 1
        out_lines.append("TER")
        LOG.info("assemble: cofactor copy %d (chain %s, resname %s, resseq "
                 "%d) = %d atoms", k + 1, ch, lib_resname, resseq, n_written)

    # 3) placed ligand(s). F165: --n-lig-copies 0 was silently 1; with no
    # ligand (--no-ligand) there is no pose to read
    n_lig = ligand_copies(ctx)
    lig_atoms: list = []
    copies: list = []
    if n_lig:
        check_files([(p.lig_pose, "LIG_pose.pdb (output of 'placepose')")])
        lig_atoms = [at for at in pdbio.iter_atoms(p.lig_pose)]
        copies = _ligand_copies(ctx, lig_atoms, n_lig, chains)
    for c, coords in enumerate(copies):
        for at, (x, y, z) in zip(lig_atoms, coords):
            serial += 1
            na = pdbio.Atom(at.record, serial, at.name, at.resname,
                            chr(ord("L") + c), 801 + c, x, y, z,
                            at.element)
            out_lines.append(pdbio.format_atom(na, serial=serial))
        out_lines.append("TER")
    if n_lig:
        LOG.info("assemble: ligand %d copy/copies, %d atoms each", len(copies),
                 len(lig_atoms))
    else:
        LOG.info("assemble: no ligand (--no-ligand): complex = protein"
                 "%s.", " + cofactor" if chains else "")

    # 3bis) --extra-ligand: the OTHER ligands of the set, each as its own
    # residue with its own parameters. They go right after the main ligand so
    # that the solvent still ends up contiguous at the end of the system.
    extra_lig, serial = _write_extra_ligands(ctx, out_lines, serial,
                                             len(copies))

    # 4) structural ions that are kept (--keep-ions). They go before the water:
    # the solvent has to end up contiguous at the end of the system.
    n_ions = 0
    if p.ions_pdb.exists():
        for at in pdbio.iter_atoms(p.ions_pdb):
            serial += 1
            n_ions += 1
            out_lines.append(pdbio.format_atom(at, serial=serial))
            out_lines.append("TER")
        LOG.info("assemble: %d structural ion(s) taken in", n_ions)

    # 5) crystallographic waters that are kept (--keep-waters), at the end so
    # that they end up contiguous with the water solvateoct adds
    n_xtal = 0
    if p.waters_pdb.exists():
        # F58: a crystal water that the ligand DISPLACED cannot stay: tleap
        # does not relocate the waters that come in the PDB (measured on 3KS3:
        # a water 0.65 A from the docked ethanol, minimisation starting at
        # 1e8 kcal/mol)
        lig_heavy = [xyz for coords in copies
                     for at, xyz in zip(lig_atoms, coords)
                     if not (at.element == "H" or at.name.startswith("H"))]
        # --flex-residues: a side chain that Vina turned can end up where a
        # kept water was. tleap does NOT relocate the waters that come in the
        # PDB (F58), and the water is invisible to the docking unless
        # --dock-waters put it in the receptor (the default is 'none').
        for r in flex_report:
            for at in prot_atoms:
                if ((at.chain or "").upper() == r["chain"]
                        and int(at.resseq) == r["resseq"]
                        and at.name.strip() not in ("N", "C", "O", "CA")):
                    lig_heavy.append((at.x, at.y, at.z))
        # --extra-ligand: the other ligands of the set displace water too
        for d_extra in extra_lig:
            for at in pdbio.iter_atoms(p.extra_lig_pose(d_extra["resname"])):
                if at.element == "H" or at.name.startswith("H"):
                    continue
                lig_heavy.append((at.x, at.y, at.z))
        displaced = []
        for at in pdbio.iter_atoms(p.waters_pdb):
            d = min((math.dist((at.x, at.y, at.z), q) for q in lig_heavy),
                    default=99.0)
            if d < DISPLACED_WATER:
                displaced.append(f"{at.resname}{at.resseq} ({d:.2f} A)")
                continue
            serial += 1
            n_xtal += 1
            na = pdbio.Atom("ATOM", serial, "O", TLEAP_WATER, "W", 8000 + n_xtal,
                            at.x, at.y, at.z, "O")
            out_lines.append(pdbio.format_atom(na, serial=serial))
            out_lines.append("TER")
        LOG.info("assemble: %d crystallographic water(s) of the site kept; "
                 "tleap rebuilds their H", n_xtal)
        if displaced:
            LOG.warning("assemble: %d crystal water(s) were OVERLAPPING the "
                        "ligand (O closer than %.1f A to a heavy atom): the "
                        "ligand displaced them and they are NOT included: %s",
                        len(displaced), DISPLACED_WATER,
                        ", ".join(displaced))

    # --flex-residues: the side chains that moved are checked against the rest
    # of the system. They are not in `movable` (that is by resname, and the
    # resname of a side chain is a residue type), so without this nobody looks
    # at where Vina left them.
    _report_flex_contacts(prot_atoms, flex_report,
                          allow=getattr(ctx.args, "allow_clashes", False))

    out_lines.append("END")
    p.complex_pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    LOG.info("assemble: complex -> %s (%d atom lines)",
             p.complex_pdb.name, serial)

    # clashes: an overlapping pose goes through tleap without a murmur and is
    # found out late
    lig_res = (a.resname or "LIG") if n_lig else None
    movable = ({lig_res} if lig_res else set()) | (
        {lib_resname} if lib_resname else set()) | {
        d["resname"] for d in extra_lig}
    if getattr(ctx.args, "allow_clashes", False):
        clashes = find_clashes(p.complex_pdb, movable)
        if clashes.get("hard"):
            LOG.warning("assemble: --allow-clashes: there are %d pairs closer "
                        "than %.1f A and it carries on anyway (the shortest, "
                        "%.2f A).",
                        len(clashes["hard"]), CLASH_HARD, clashes["min_dist"])
    else:
        clashes = report_clashes(ctx, p.complex_pdb, movable,
                                 lig_resname=lig_res)

    ctx.state.record("assemble",
                     inputs=[protein_heavy] + ([p.lig_pose] if n_lig else [])
                     # F219: the copy of the map, with its hash: against it we
                     # decide whether today's --cofactor-map is another one
                     + ([mp] if mp_original else []),
                     outputs=[p.complex_pdb],
                     extra={"cofactor_copies": len(chains), "lig_copies": n_lig,
                            # --extra-ligand: which other ligands of the set
                            # ended up in the complex, and with how many atoms
                            "extra_ligands": extra_lig,
                            "cofactor_lib_resname": lib_resname,
                            # F219: the map the cofactor atoms were renamed
                            # with, already in the work dir
                            "cofactor_map_original": mp_original,
                            "crystal_waters": n_xtal,
                            "structural_ions": n_ions,
                            # --flex-residues: which side chains travelled
                            # from the pose to the complex, and how far
                            "flex_sidechains": flex_report,
                            "min_contact": clashes.get("min_dist"),
                            "n_clashes_hard": len(clashes.get("hard", [])),
                            "n_clashes_soft": len(clashes.get("soft", []))})


#: chain identifiers for the extra ligands. The main ligand takes L and its
#: copies L, M, N... (see _ligand_copies), so the extras start after the
#: letters a copy could use; W is the crystal water's and is left out.
EXTRA_LIG_CHAINS = "NOPQRSTUVXYZ"


def _report_flex_contacts(prot_atoms: list, flex_report: list[dict],
                          *, allow: bool = False) -> None:
    """Shortest contact between a side chain that MOVED and the rest of the
    protein. Vina does not see the hydrogens of the receptor and molechestra does
    not re-minimise, so a bad rotamer arrives at tleap as it is."""
    if not flex_report:
        return
    moved_keys = {(r["chain"], r["resseq"]) for r in flex_report}
    moved, rest = [], []
    for at in prot_atoms:
        if at.element == "H" or at.name.startswith("H"):
            continue
        key = ((at.chain or "").upper(), int(at.resseq))
        if key in moved_keys and at.name.strip() not in ("N", "C", "O", "CA"):
            moved.append(at)
        elif key not in moved_keys:
            rest.append(at)
    if not moved or not rest:
        return
    worst = min(
        (math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)), a, b)
        for a in moved for b in rest)
    d, a, b = worst
    LOG.info("assemble: shortest contact of a moved side chain <-> the rest "
             "of the protein = %.2f A (%s%d@%s ... %s%d@%s)",
             d, a.resname, a.resseq, a.name, b.resname, b.resseq, b.name)
    if d < CLASH_HARD and allow:
        LOG.warning("assemble: --allow-clashes: the moved side chain of %s%d "
                    "is at %.2f A from %s%d@%s and it carries on anyway.",
                    a.resname, a.resseq, d, b.resname, b.resseq, b.name)
        return
    if d < CLASH_HARD:
        raise ValidationError(
            f"[assemble] the side chain of {a.resname}{a.resseq} that the "
            f"docking moved is {d:.2f} A from {b.resname}{b.resseq}@{b.name} "
            f"(below {CLASH_HARD} A): it is overlapping the protein.\n"
            "  Vina does not see the hydrogens of the receptor and molechestra "
            "does not re-minimise, so that rotamer would reach tleap as it "
            "is.\n"
            "  What to do: choose another pose (--use-pose N), take that "
            "residue out of --flex-residues, or -if the contact is "
            "legitimate- carry on with --allow-clashes.")
    if d < CLASH_SOFT:
        LOG.warning(
            "assemble: the moved side chain of %s%d is at %.2f A from "
            "%s%d@%s: a very short contact.",
            a.resname, a.resseq, d, b.resname, b.resseq, b.name)


def _write_extra_ligands(ctx: Ctx, out_lines: list, serial: int,
                         n_main_copies: int) -> tuple[list[dict], int]:
    """--extra-ligand: one block per extra ligand of the set.

    Each one is a residue of its own (its resname, its own .lib), in its own
    chain and with its own resseq, so tleap cannot chain it to anything. The
    pose comes from 'placepose', which placed it in the SAME pose of the set
    as the main ligand.

    `--n-lig-copies` is NOT applied to them: that option copies the pose of
    the main ligand into equivalent sites by superposing the cofactor copies,
    and nobody measured that the other ligands of a co-docking have an
    equivalent in every site. Doing it would be inventing positions.
    """
    from . import multilig
    extras = multilig.of_run(ctx)
    if not extras:
        return [], serial
    p = ctx.paths
    if n_main_copies > 1:
        raise PreflightError(
            f"--extra-ligand together with --n-lig-copies {n_main_copies} is "
            "not supported: the copies are built by carrying the pose of the "
            "main ligand to each equivalent site, and there is no measured "
            "way to say where the OTHER ligands of the set go in those "
            "sites.\n"
            "  Options: --n-lig-copies 1, or prepare one system per site.")
    if len(extras) > len(EXTRA_LIG_CHAINS):
        raise PreflightError(
            f"--extra-ligand: {len(extras)} extra ligands, and there are only "
            f"{len(EXTRA_LIG_CHAINS)} chain identifiers left for them "
            f"({EXTRA_LIG_CHAINS}). Beyond that the PDB would carry "
            "characters that are not chain identifiers.")
    out: list[dict] = []
    for k, (_smiles, resname) in enumerate(extras):
        pose = p.extra_lig_pose(resname)
        check_files([(pose, f"{resname}_pose.pdb (output of 'placepose' with "
                            f"--extra-ligand)")])
        atoms = list(pdbio.iter_atoms(pose))
        chain = EXTRA_LIG_CHAINS[k]      # the main ligand uses L
        for at in atoms:
            serial += 1
            na = pdbio.Atom(at.record, serial, at.name, resname, chain,
                            851 + k, at.x, at.y, at.z, at.element)
            out_lines.append(pdbio.format_atom(na, serial=serial))
        out_lines.append("TER")
        LOG.info("assemble: extra ligand %s (chain %s, resseq %d) = %d atoms",
                 resname, chain, 851 + k, len(atoms))
        out.append({"resname": resname, "chain": chain, "resseq": 851 + k,
                    "n_atoms": len(atoms)})
    return out, serial


def _apply_flex_sidechains(ctx: Ctx, prot_atoms: list) -> list[dict]:
    """--flex-residues: put the side chains of the CHOSEN pose into the
    protein. Returns the report per residue ([] if the run was rigid).

    Which pose is the chosen one is decided by 'placepose' (pose_table.json);
    'dock' leaves one conformation per pose in flex_sidechains.json. Mixing
    them up would send to MD the side chains of one pose with the ligand of
    another.
    """
    from . import flexres
    p = ctx.paths
    data = flexres.load_sidechains(p.flex_sidechains)
    if not data:
        return []
    check_files([(p.pose_table, "pose_table.json (output of 'placepose'): it "
                                "says which pose was chosen, and the flexible "
                                "side chains have to be the ones of THAT "
                                "pose")])
    chosen = int(json.loads(p.pose_table.read_text(encoding="utf-8"))
                 ["chosen_pose"])
    entry = next((q for q in data.get("poses", [])
                  if int(q.get("pose", 0)) == chosen), None)
    if entry is None:
        raise StageError(
            f"[assemble] {p.flex_sidechains.name} has no side chains for pose "
            f"#{chosen}, which is the one 'placepose' chose "
            f"(it has {len(data.get('poses', []))}).\n"
            "  'dock' and 'placepose' ran over different outputs: re-run "
            "'dock' and 'placepose'.")
    report = flexres.apply_to_atoms(prot_atoms, entry.get("residues", []))
    LOG.warning(
        "assemble: --flex-residues %s -> the side chain(s) of pose #%d are "
        "applied to the protein, NOT the crystal conformation: %s. tleap "
        "rebuilds their H in the new geometry.",
        data.get("flex_residues", "?"), chosen, flexres.describe(report))
    big = [r for r in report if r["max_displacement"] > flexres.BIG_MOVE]
    if big:
        LOG.warning(
            "assemble: %d side chain(s) moved more than %.1f A from the "
            "crystal (%s). That is no longer a rotamer tweak: check that the "
            "site makes chemical sense before going to MD.",
            len(big), flexres.BIG_MOVE,
            "; ".join(f"{r['resname']} {r['chain']}:{r['resseq']} "
                      f"{r['max_displacement']:.2f} A" for r in big))
    return report


def _is_h(at) -> bool:
    if at.element:
        return at.element.upper() == "H"
    return at.name.lstrip("0123456789")[:1] == "H"


def _ligand_copies(ctx: Ctx, lig_atoms, n_lig: int, chains: list) -> list:
    """Coordinates of each copy of the ligand (F10).

    Writing the SAME pose N times leaves N molecules superimposed atom on atom:
    tleap accepts them and the minimisation blows up (or shoots them far away).
    One copy per site is only well defined if the system has N equivalent
    sites, and that happens when there are N copies of the cofactor: the pose
    of site 1 is carried to each site with the rigid superposition (Kabsch)
    that takes copy 1 of the cofactor to copy k. Without that, there is nowhere
    to get the position from and it stops."""
    base = [(at.x, at.y, at.z) for at in lig_atoms]
    if n_lig <= 1:
        return [base]

    if len(chains) < n_lig:
        raise PreflightError(
            f"--n-lig-copies {n_lig} but the system does not have {n_lig} "
            f"equivalent sites to take the position of each copy from "
            f"(cofactors found: {len(chains)}).\n"
            "  Writing them all in the same place would give superimposed "
            "molecules.\n"
            "  Options: prepare one system per site (one run each), or "
            "use a structure that has one copy of the cofactor per site.")

    import numpy as np

    from .geometry import kabsch

    p = ctx.paths
    ref_chain = chains[0]
    ref_at = {a.name: (a.x, a.y, a.z) for a in pdbio.iter_atoms(p.cof_raw(ref_chain))}
    copies = [base]
    for ch in chains[1:n_lig]:
        other = {a.name: (a.x, a.y, a.z) for a in pdbio.iter_atoms(p.cof_raw(ch))}
        common = [n for n in ref_at if n in other]
        if len(common) < 3:
            raise PreflightError(
                f"--n-lig-copies {n_lig}: the copies of the cofactor (chains "
                f"{ref_chain} and {ch}) share {len(common)} atom names; "
                "at least 3 are needed to superimpose the sites.")
        A = np.array([ref_at[n] for n in common], float)
        B = np.array([other[n] for n in common], float)
        R, cA, cB, rmsd = kabsch(A, B)
        LOG.info("assemble: site %s <- site %s (Kabsch over %d atoms of the "
                 "cofactor, RMSD %.2f A)", ch, ref_chain, len(common), rmsd)
        moved = (np.array(base, float) - cA) @ R.T + cB
        copies.append([tuple(float(v) for v in row) for row in moved])
    return copies

def _cofactor_lib_resname(ctx) -> str:
    """Resname the cofactor lives under in the .prep/.lib.

    Order: --cofactor-lib-resname (the console wins) -> the one the 'param'
    stage left in state.json (automatic parameterisation: the .lib uses the
    same resname as the PDB) -> --cofactor-resname."""
    a = ctx.args
    name = (getattr(a, "cofactor_lib_resname", None)
            or getattr(a, "resname_lib", None)
            or ctx.state.data.get("meta", {}).get("cofactor_lib_resname")
            or getattr(a, "cofactor_resname", None))
    if not name:
        raise PreflightError(
            "assemble needs the resname of the cofactor in the .prep/.lib.\n"
            "  * run the 'param' stage (it parameterises the cofactor and "
            "notes it down), or\n"
            "  * pass --cofactor-lib-resname (e.g. NPH for the NADPH of "
            "Ryde).")
    return str(name).upper()[:4]


# --------------------------------------------------------------------------- #
# Steric clashes                                                               #
# --------------------------------------------------------------------------- #
#: below this two non-bonded heavy atoms are overlapping. 2.0 A is deliberately
#: generous (a strong O-O hydrogen bond runs around 2.6 A): the idea is to give
#: away a pose STUCK INSIDE the protein, not to argue about contacts.
#: resnames that take no part in the clash check (see find_clashes).
#: Intentionally NOT resnames.SALT_IONS: 'assemble' runs before tleap, so there
#: is no box salt yet; what can be here are CRYSTAL metals (coordinated at
#: 2.0-2.2 A by definition) and the monovalent ions a crystal may carry.
NON_CLASHING_IONS = {"ZN", "MG", "MN", "FE", "FE2", "CU", "CU1", "NI", "CO",
                   "CA", "CD", "HG", "K", "NA", "Na+", "Cl-", "K+"}

CLASH_HARD = 2.0

#: a kept water with its O closer than this to a heavy atom of the ligand is in
#: the place of the ligand (an O...O hydrogen bond measures 2.6-3.0 A)
DISPLACED_WATER = 2.2
#: between 2.0 and 2.4 A it is still a very short contact: it is warned about,
#: not aborted on.
CLASH_SOFT = 2.4


def find_clashes(complex_pdb: Path, movable: set[str], *,
                 hard: float = CLASH_HARD, soft: float = CLASH_SOFT) -> dict:
    """Looks for overlapping heavy atoms between the `movable` residues
    (ligand, cofactor) and the rest of the system.

    It runs on complex.pdb, BEFORE tleap: a pose that goes inside the protein
    passes tleap without a murmur, blows up in mini1 or -worse- settles down by
    deforming the ligand, and that is only found out by looking at the
    trajectory.

    Returns {'hard': [...], 'soft': [...], 'min_dist': float|None}. Each entry
    is (description_a, description_b, distance).
    """
    try:
        import numpy as np
    except ImportError:                                   # pragma: no cover
        LOG.debug("assemble: no numpy, clashes are not looked for")
        return {"hard": [], "soft": [], "min_dist": None}

    lig, rest = [], []
    for at in pdbio.iter_atoms(complex_pdb):
        if at.element == "H" or at.name.startswith("H"):
            continue
        if at.resname == TLEAP_WATER:
            # a kept water 2.6 A from the ligand is a hydrogen bond, not a
            # clash. The ones that were IN the place of the ligand were already
            # taken out by 'assemble' (F58): tleap does NOT relocate the waters
            # that come in the PDB.
            continue
        if at.resname in NON_CLASHING_IONS:
            # a coordinated metal is 2.0-2.2 A from its ligands BY DEFINITION:
            # counting that as a clash would be giving away the right chemistry
            continue
        (lig if at.resname in movable else rest).append(at)
    if not lig or not rest:
        return {"hard": [], "soft": [], "min_dist": None}

    A = np.array([[a.x, a.y, a.z] for a in lig])
    B = np.array([[b.x, b.y, b.z] for b in rest])
    # the ligand + the cofactor are ~100 heavy atoms and the rest ~10k: the
    # full matrix is small, and this way min_dist is the REAL shortest contact
    # (with a box prefilter it would be lost when there is no contact at all).
    D = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)

    out = {"hard": [], "soft": [], "min_dist": round(float(D.min()), 3)}
    for i, j in zip(*np.nonzero(D < soft)):
        a, b = lig[i], rest[j]
        pair = (f"{a.resname}{a.resseq}@{a.name}",
                f"{b.resname}{b.resseq}@{b.name}",
                round(float(D[i, j]), 3))
        out["hard" if D[i, j] < hard else "soft"].append(pair)
    out["hard"].sort(key=lambda p: p[2])
    out["soft"].sort(key=lambda p: p[2])
    return out


def report_clashes(ctx: Ctx, complex_pdb: Path, movable: set[str],
                   *, lig_resname: str | None = None) -> dict:
    """find_clashes + the matching warning/abort.

    `lig_resname` is the resname of the LIGAND inside `movable` (the others are
    cofactors). If no hard clash touches it, the problem is in the input
    structure and not in the chosen pose (F129)."""
    res = find_clashes(complex_pdb, movable)
    if res["min_dist"] is None:
        return res
    LOG.info("assemble: shortest contact ligand/cofactor <-> rest = %.2f A",
             res["min_dist"])
    if res["soft"]:
        LOG.warning("assemble: %d very short contacts (%.1f-%.1f A), e.g. %s",
                    len(res["soft"]), CLASH_HARD, CLASH_SOFT,
                    "; ".join(f"{a}...{b} {d} A" for a, b, d in res["soft"][:3]))
    if res["hard"]:
        detail = "\n  - ".join(f"{a} ... {b} : {d} A"
                               for a, b, d in res["hard"][:10])
        more = (f"\n  ... and {len(res['hard']) - 10} more"
                if len(res["hard"]) > 10 else "")
        culprits = sorted({a.split("@")[0] for a, _, _ in res["hard"]}
                          | {b.split("@")[0] for _, b, _ in res["hard"]})
        # with no ligand (F165) there is no pose to blame
        touches_lig = not no_ligand(ctx) and (lig_resname is None or any(
            x.startswith(lig_resname)
            for a, b, _ in res["hard"] for x in (a, b)))
        if touches_lig:
            what = "the pose is overlapping the rest of the system"
            todo = ("choose another pose (--use-pose N or --review-pose), "
                    "check the centre of the box, or -if you know it is a "
                    "legitimate contact- carry on with --allow-clashes")
        else:
            # no clash touches the ligand: it comes from the INPUT STRUCTURE
            # (cofactor of the crystal or grafted in by superposition) and
            # changing the pose does not fix it (F129)
            what = (f"the COFACTOR is overlapping the protein "
                    f"({', '.join(culprits)}); "
                    + ("the system carries no ligand (--no-ligand)"
                       if no_ligand(ctx) else
                       "the docked ligand takes NO part in any hard clash, so "
                       "it is not the pose"))
            todo = ("check the INPUT STRUCTURE: a cofactor grafted in by "
                    "superposition, or modelled in another conformation, "
                    "clashes with a side chain. Changing the pose does not fix "
                    "it. If the contact is legitimate, --allow-clashes")
        raise ValidationError(
            f"[assemble] there are {len(res['hard'])} pairs of heavy atoms "
            f"closer than {CLASH_HARD} A: {what}.\n  - {detail}{more}\n"
            f"  What to do: {todo}.")
    return res
