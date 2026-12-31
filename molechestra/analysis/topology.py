"""analysis/topology.py

Read the prmtop and translate what the user asks for into cpptraj masks: which
residues are the protein, the ligand, the cofactor; atom pairs and triplets.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ..errors import PreflightError, StageError
from .constants import AMINO_ACIDS, IONS, SOLVENT

if TYPE_CHECKING:  # only for the type annotations
    from .config import AnaCfg

LOG = logging.getLogger("molechestra")


# --------------------------------------------------------------------------- #
# Map of the topology                                                          #
# --------------------------------------------------------------------------- #
@dataclass
class TopoMap:
    """Which residue is what, deduced from the prmtop."""
    resnames: list[str] = field(default_factory=list)   # 1-based -> resname
    protein: list[int] = field(default_factory=list)
    ligand: list[int] = field(default_factory=list)
    cofactor: list[int] = field(default_factory=list)
    solvent: list[int] = field(default_factory=list)
    others: dict[str, list[int]] = field(default_factory=dict)
    #: --extra-ligand (F325): the OTHER ligands of the set, {resname: [resnum]}.
    #: They are ligands, not het groups of the crystal: without this they fell
    #: into `others` ("part of the receptor") and nothing measured them.
    extra_ligands: dict[str, list[int]] = field(default_factory=dict)
    #: --exclude-ligand (F421): ligands of the set left OUT of the
    #: MEASUREMENT. They are still in `ligand`/`extra_ligands` because they are
    #: still in the prmtop and in the trajectory: what they leave is what is
    #: measured (their own series, the site, the choice of analyte).
    excluded_ligands: set[str] = field(default_factory=set)
    lig_resname: str = "LIG"
    cof_resname: str | None = None
    chains: list[tuple[int, int]] = field(default_factory=list)

    # ---- cpptraj masks ----
    @property
    def mask_protein(self) -> str:
        return _mask(self.protein)

    @property
    def mask_ligand(self) -> str:
        return _mask(self.ligand)

    def mask_extra_ligand(self, resname: str) -> str:
        return _mask(self.extra_ligands.get(resname.upper(), []))

    @property
    def extra_ligand_residues(self) -> list[int]:
        return sorted(i for v in self.extra_ligands.values() for i in v)

    # ---- one ligand of the set at a time (F420-F422) ----
    @property
    def ligand_resnames(self) -> list[str]:
        """Every ligand of the set, the MAIN one first and the rest sorted.

        The order matters: the first one keeps the historic names of a
        single-ligand run and the others carry their resname."""
        from ..multilig import ligands_of
        if not self.ligand and not self.extra_ligands:
            return []
        main = self.lig_resname if self.ligand else ""
        return ligands_of(main, self.extra_ligands)

    @property
    def included_ligands(self) -> list[str]:
        """The ligands of the set minus those of `--exclude-ligand`.

        It is what DEFINES the binding site and what can be chosen as the
        analyte. It is NOT "what is measured": an excluded ligand keeps its
        own RMSD and its own clustering on purpose (F421, scientific review of
        2026-11-26). It is still physically there -it is in the receptor of
        the MM/GBSA- and those series are exactly what says whether it stayed
        where it was put. Without them that dG could not be defended, and
        `warn_about_the_set` sends the reader to them.
        """
        out = {r.upper() for r in self.excluded_ligands}
        return [rn for rn in self.ligand_resnames if rn.upper() not in out]

    def series_tag(self, resname: str) -> str:
        """Suffix that names what is measured on ONE ligand of the set.

        EMPTY for the MAIN ligand and `_<RESNAME>` for every other one. That
        is what keeps a single-ligand run on exactly the same masks,
        dataset names and output files it always had (`ligando`,
        `clust_lig.dat`, `hb_lig_don`, `mmgbsa/`) while every
        other molecule carries its name in the file and in the key of
        summary.json, so a series of the set cannot be read as the main
        ligand's."""
        rn = str(resname).upper()
        return "" if rn == str(self.lig_resname).upper() else f"_{rn}"

    def residues_of_ligand(self, resname: str) -> list[int]:
        """Residue numbers of ONE ligand of the set, main or extra."""
        rn = str(resname).upper()
        if self.ligand and rn == str(self.lig_resname).upper():
            return list(self.ligand)
        return list(self.extra_ligands.get(rn, []))

    def mask_of_ligand(self, resname: str) -> str:
        return _mask(self.residues_of_ligand(resname))

    @property
    def mask_ligand_set(self) -> str:
        """Every ligand of the set that is MEASURED: the main one + those of
        --extra-ligand, minus those of --exclude-ligand.

        It is what defines the binding SITE (the pocket holds the whole set,
        not one molecule) and what the MM/GBSA uses when the analyte is
        declared to be the set.
        """
        return _mask([i for rn in self.included_ligands
                      for i in self.residues_of_ligand(rn)])

    @property
    def mask_cofactor(self) -> str:
        return _mask(self.cofactor) if self.cofactor else ""

    @property
    def mask_solute(self) -> str:
        everything = sorted(self.protein + self.ligand + self.cofactor +
                            self.extra_ligand_residues +
                            [i for v in self.others.values() for i in v])
        return _mask(everything)

    def _solvent_mask(self, nums: list[int]) -> str:
        """Mask of a part of the solvent, by resname when that is unambiguous.

        By name so that it does not depend on the numbering. The crystal ions
        that come before the solvent stay in 'others' and are not thrown away
        (F120); if one of them has the same name as something in the solvent
        (crystal MG and --salt-cation MG), by name both would go, and the mask
        falls back to residue numbers."""
        names = sorted({self.resnames[i - 1] for i in nums})
        if not names:
            return ""
        if set(names) & set(self.others):
            return _mask(nums)
        return ":" + ",".join(names)

    @property
    def mask_strip(self) -> str:
        """What is thrown away when stripping: solvent + box ions."""
        return self._solvent_mask(self.solvent)

    @property
    def solvent_water(self) -> list[int]:
        """The solvent residues that are WATER (F990: `--keep-water` keeps
        these and throws away the ions next to them)."""
        return [i for i in self.solvent if self.resnames[i - 1] in SOLVENT]

    @property
    def solvent_ions(self) -> list[int]:
        """The box ions: the solvent that is not water."""
        return [i for i in self.solvent if self.resnames[i - 1] not in SOLVENT]

    @property
    def mask_strip_ions(self) -> str:
        """Only the box ions (F990). Empty if the box carries none."""
        return self._solvent_mask(self.solvent_ions)

    @property
    def ions_by_number(self) -> bool:
        """The ion mask had to fall back to residue NUMBERS (the F120 case).

        It matters for `closest`, which renumbers what it keeps: a mask of
        numbers taken on the full topology would mean other residues."""
        mask = self.mask_strip_ions
        return bool(mask) and mask[1:2].isdigit()

    def describe(self) -> str:
        parts = [f"protein {self.mask_protein} ({len(self.protein)} res"
                 + (f", {len(self.chains)} chains)" if self.chains else ")")]
        if self.cofactor:
            parts.append(f"cofactor {self.cof_resname} {self.mask_cofactor} "
                         f"({len(self.cofactor)} "
                         f"{'copies' if len(self.cofactor) > 1 else 'copy'})")
        if self.ligand:
            parts.append(f"ligand {self.lig_resname} {self.mask_ligand} "
                         f"({len(self.ligand)} "
                         f"{'copies' if len(self.ligand) > 1 else 'copy'})")
        else:
            parts.append("no ligand")
        for rn, nums in sorted(self.extra_ligands.items()):
            parts.append(f"extra ligand {rn} {_mask(nums)}")
        if self.excluded_ligands:
            parts.append("NOT measured (--exclude-ligand, still in the "
                         "system): " + ", ".join(sorted(self.excluded_ligands)))
        if self.others:
            parts.append("others: " + ", ".join(
                f"{k} {_mask(v)}" for k, v in sorted(self.others.items())))
        parts.append(f"solvent/ions {len(self.solvent)} res")
        return " | ".join(parts)


def _mask(nums: list[int]) -> str:
    """List of residue numbers -> compact cpptraj mask (':1-288,580')."""
    if not nums:
        return ""
    nums = sorted(set(nums))
    ranges, start, prev = [], nums[0], nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        ranges.append((start, prev))
        start = prev = n
    ranges.append((start, prev))
    return ":" + ",".join(f"{a}-{b}" if b > a else f"{a}" for a, b in ranges)


def read_prmtop_residues(prmtop: Path) -> list[str]:
    """RESIDUE_LABEL of a prmtop, in order (1-based). It is read by the common
    reader (molechestra/prmtop.py), which cuts by the width of the %FORMAT."""
    from .. import prmtop as prmtop_io
    return prmtop_io.residue_labels(prmtop)


def map_topology(prmtop: Path, *, lig_resname: str,
                 cof_resname: str | None,
                 extra_protein: set | None = None,
                 extra_ligands: set | None = None,
                 excluded_ligands: set | None = None,
                 require_ligand: bool = True) -> TopoMap:
    """Classifies the residues of the prmtop into protein / ligand / cofactor /
    solvent. It is what lets the masks not be written by hand.

    The modified amino acids of the chain (LLP, SEP, KCX, MIO...) count as
    protein: otherwise each one split the chain into two stretches and the
    backbone RMSD was badly defined. `extra_protein` adds those that are not in
    the catalogue of modres.py ('separate' records them in state.json).

    `require_ligand=False` is for a system declared without a ligand
    (--no-ligand, F167): there, having no `lig_resname` is what is expected.

    `extra_ligands` are the resnames of the OTHER ligands of the set
    (--extra-ligand, F325). They are DECLARED, not guessed: a resname of the
    prmtop on its own does not say whether it is a co-docked ligand or a het
    group of the crystal, and treating them the same would change what goes
    into the receptor of the MM/GBSA without anyone asking.

    `excluded_ligands` (--exclude-ligand, F421) are ligands of the set that are
    NOT measured. They are classified exactly like the others -they are in the
    prmtop and in the trajectory, and the stripping must not touch them-: the
    exclusion only reaches what DEFINES the site and what can be the
    analyte (`included_ligands`, `mask_ligand_set`): the RMSD and the
    clustering of an excluded ligand are still computed."""
    from ..metalsites import AMINO_ACID_UNITS
    from ..modres import PROTEIN_RESNAMES
    # the Cys/His/Asp that coordinate a bonded metal (CYA, CY1, HD1...) are
    # still chain: otherwise each one would split it into two stretches
    protein_names = (AMINO_ACIDS | PROTEIN_RESNAMES | AMINO_ACID_UNITS
                     | set(extra_protein or ()))
    labels = read_prmtop_residues(prmtop)
    if not labels:
        raise StageError(
            f"[analyze] could not read RESIDUE_LABEL from {prmtop}. "
            "Is it a valid AMBER prmtop?")

    tm = TopoMap(resnames=labels, lig_resname=lig_resname,
                 cof_resname=cof_resname,
                 excluded_ligands={str(r).upper()
                                   for r in (excluded_ligands or ())})
    # tleap builds complex.pdb (protein, cofactor, ligand, crystal ions) before
    # addions/solvateoct: an ion BEFORE the first solvent is a crystal one (Zn
    # of 1CA2, Ca of 1CLL) and is solute. ntwprt treats it the same way
    # (s11_mdinputs.solute_atoms), and if the prmtop were stripped it would not
    # match the trajectory (F120).
    from ..resnames import BULK_SOLVENT     # the same cut as ntwprt
    first_solvent = next((i for i, r in enumerate(labels, 1)
                          if r in BULK_SOLVENT), len(labels) + 1)
    wanted_extra = {str(r).upper() for r in (extra_ligands or ())}
    for i, name in enumerate(labels, 1):
        if name == lig_resname:
            tm.ligand.append(i)
        elif name.upper() in wanted_extra:
            tm.extra_ligands.setdefault(name.upper(), []).append(i)
        elif cof_resname and name == cof_resname:
            tm.cofactor.append(i)
        elif name in protein_names:
            tm.protein.append(i)
        elif name in IONS and i < first_solvent:
            tm.others.setdefault(name, []).append(i)
        elif name in SOLVENT or name in IONS:
            tm.solvent.append(i)
        else:
            tm.others.setdefault(name, []).append(i)

    if not tm.protein:
        raise StageError(
            f"[analyze] found no protein residue in {prmtop.name}. "
            f"Resnames present: {sorted(set(labels))[:20]}")
    if not tm.ligand and require_ligand:
        raise StageError(
            f"[analyze] there is no '{lig_resname}' residue in "
            f"{prmtop.name}.\n"
            f"  Non-standard resnames present: "
            f"{sorted(set(labels) - AMINO_ACIDS - SOLVENT - IONS)}\n"
            f"  Pass the right one with --lig-resname (and the cofactor with "
            f"--cof-resname).")
    missing = sorted(wanted_extra - set(tm.extra_ligands))
    if missing:
        raise StageError(
            f"[analyze] the set declares the extra ligand(s) "
            f"{', '.join(missing)} (--extra-ligand) and there is no such "
            f"residue in {prmtop.name}.\n"
            f"  Non-standard resnames present: "
            f"{sorted(set(labels) - AMINO_ACIDS - SOLVENT - IONS)}\n"
            "  Either the topology is not the one of this system, or the MD "
            "ran with one molecule fewer: do not analyse it as if it were "
            "there.")
    tm.chains = _chains_from_runs(tm.protein)
    return tm


def protein_molecules(prmtop: Path, tm: TopoMap) -> int | None:
    """In how many MOLECULES of the prmtop the protein comes (F992).

    It is not the same as `chains`, which splits by jumps in the residue
    NUMBERING: in a dimer the two monomers are usually numbered one after the
    other (1-288, 289-576) with no gap, and they are still two molecules of
    the topology. What autoimage anchors on by default is the first MOLECULE,
    so this is the number that decides whether that anchor is the whole
    protein or just a piece of it.

    `ATOMS_PER_MOLECULE` is what tleap writes and what cpptraj reads. None if
    the topology does not carry it (a prmtop written by hand, the fixtures of
    the tests): the caller then falls back to the chains."""
    import bisect

    from .. import prmtop as prmtop_io
    if not tm.protein:
        return None
    try:
        counts = [int(x)
                  for x in prmtop_io.field(prmtop, "ATOMS_PER_MOLECULE")]
        pointers = prmtop_io.residue_pointers(prmtop)
    except (OSError, ValueError, StageError):
        return None
    if not counts or len(pointers) != len(tm.resnames):
        return None
    starts, total = [], 0
    for c in counts:                      # first atom of each molecule
        starts.append(total + 1)
        total += c
    mols = {bisect.bisect_right(starts, pointers[r - 1]) for r in tm.protein}
    return len(mols)


def _chains_from_runs(protein: list[int]) -> list[tuple[int, int]]:
    """Contiguous stretches of protein residues = chains (or segments split by
    --on-gaps ter). Useful to give one RMSD per chain in a dimer."""
    if not protein:
        return []
    stretches, start, prev = [], protein[0], protein[0]
    for n in protein[1:]:
        if n == prev + 1:
            prev = n
            continue
        stretches.append((start, prev))
        start = prev = n
    stretches.append((start, prev))
    return stretches


# --------------------------------------------------------------------------- #
# The binding site (C#16)                                                      #
# --------------------------------------------------------------------------- #
def parse_residue_list(spec: str, flag: str = "--site-residues"
                       ) -> list[int]:
    """'12-20,45,60' -> [12,...,20,45,60]. Residue numbers of the prmtop.
    `flag` is the option named in the error messages."""
    out: list[int] = []
    for tok in re.split(r"[,\s]+", str(spec).strip()):
        if not tok:
            continue
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", tok)
        if m:
            start, end = int(m.group(1)), int(m.group(2))
            if end < start:
                raise PreflightError(
                    f"{flag}: the range '{tok}' is the wrong way round.")
            out.extend(range(start, end + 1))
            continue
        if not tok.isdigit():
            raise PreflightError(
                f"{flag}: cannot make sense of '{tok}'. Residue numbers of the "
                "prmtop are expected, e.g. '12-20,45,60'.")
        out.append(int(tok))
    return sorted(set(out))


def parse_mask_residues(path: Path) -> list[int]:
    """Residue numbers from the 'maskout' of the cpptraj `mask` action.

    The file holds one line per selected ATOM, with the header
    '#Frame AtomNum Atom ResNum Res MolNum'. The column is looked up by NAME in
    the header and not by position: if a version of cpptraj adds or moves a
    column, reading position 3 blindly would return atom numbers as if they were
    residues and the site would come out wrong without warning."""
    if not path.exists():
        return []
    col = None
    res: set[int] = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if col is None:
                header = [c.lower() for c in line.lstrip("#").split()]
                if "resnum" in header:
                    col = header.index("resnum")
                else:
                    col = 3
                    LOG.warning(
                        "analyze: the cpptraj maskout has no 'ResNum' column "
                        "(header: %s); using position 3.", header)
            continue
        parts = line.split()
        if col is None or len(parts) <= col:
            continue
        try:
            res.add(int(parts[col]))
        except ValueError:
            continue
    return sorted(res)


def _sanitise(name: str) -> str:
    """A dataset name that cpptraj accepts (no odd characters)."""
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def parse_angle_range(spec) -> tuple[float, float] | None:
    """'150' -> (150, 180) ; '90:130' -> (90, 130). None if it was not asked
    for."""
    if spec in (None, ""):
        return None
    txt = str(spec).strip()
    try:
        if ":" in txt:
            lo, _, hi = txt.partition(":")
            rng = (float(lo), float(hi))
        else:
            rng = (float(txt), 180.0)
    except ValueError as e:
        raise PreflightError(
            f"--nac-angle '{spec}': 'MIN' or 'MIN:MAX' in degrees is expected "
            f"(e.g. 150 or 90:130).") from e
    lo, hi = rng
    if not (0.0 <= lo < hi <= 180.0):
        raise PreflightError(
            f"--nac-angle '{spec}': the range has to satisfy "
            f"0 <= MIN < MAX <= 180 (read {lo}-{hi}).")
    return rng


def parse_atom_tuples(spec: str, topo: TopoMap, n: int,
                      flag: str) -> list[tuple]:
    """Parses 'RES@AT:RES@AT:...' with n atoms -> [(name, mask1, ..., maskN)].

    It reuses `_expand`, which is the same resname -> residue number
    translator that --reactive-pair uses, so it works the same with several
    copies of the cofactor or of the ligand.

    With several copies they are paired by position (copy 1 with copy 1):
    crossing all against all would give triplets between different molecules,
    which are not a reaction coordinate.
    """
    out: list[tuple] = []
    for token in re.split(r"[,\s]+", str(spec).strip()):
        if not token:
            continue
        parts = token.split(":")
        if len(parts) != n:
            raise PreflightError(
                f"[analyze] {flag} '{token}': {n} atoms separated by ':' are "
                f"expected ({len(parts)} were read).")
        expanded = [_expand(part, topo) for part in parts]
        labels = [p.replace("@", "") for p in parts]
        n_copies = max(len(e) for e in expanded)
        for k in range(n_copies):
            masks = [e[k][1] if len(e) > k else e[0][1] for e in expanded]
            suffix = f"_{k + 1}" if n_copies > 1 else ""
            out.append((_sanitise("_".join(labels) + suffix), *masks))
    return out


def parse_reactive_pairs(spec: str, topo: TopoMap) -> list[tuple[str, str, str]]:
    """Parses --reactive-pair 'FAD@N5:LIG@C7,NDP@C4N:LIG@C1'.

    The resnames are translated into residue numbers with the map of the
    topology, so it works even when there are several copies (all the pairs are
    generated)."""
    pairs: list[tuple[str, str, str]] = []
    for token in re.split(r"[,\s]+", spec.strip()):
        if not token:
            continue
        if token.count(":") != 1:
            raise PreflightError(
                f"[analyze] --reactive-pair '{token}' is invalid. Format: "
                "'RES@ATOM:RES@ATOM', e.g. 'FAD@N5:LIG@C7'.")
        left, right = token.split(":")
        m1 = _expand(left, topo)
        m2 = _expand(right, topo)
        for a in m1:
            for b in m2:
                name = _sanitise(f"d_{left}_{right}"
                              + (f"_{a[0]}_{b[0]}"
                                 if len(m1) > 1 or len(m2) > 1 else ""))
                pairs.append((name, a[1], b[1]))
    return pairs


def _expand(spec: str, topo: TopoMap) -> list[tuple[int, str]]:
    """'FAD@N5' or ':578@N5' -> [(resnum, ':578@N5'), ...]"""
    if "@" not in spec:
        raise PreflightError(
            f"[analyze] --reactive-pair: '{spec}' does not say the atom. "
            "Use 'RESNAME@ATOM' or ':RESNUM@ATOM'.")
    res, atom = spec.split("@", 1)
    res = res.strip().lstrip(":")
    if res.isdigit():
        return [(int(res), f":{int(res)}@{atom}")]
    nums = [i for i, n in enumerate(topo.resnames, 1) if n == res.upper()]
    if not nums:
        raise PreflightError(
            f"[analyze] --reactive-pair: there is no '{res}' residue in the "
            f"topology. Non-standard resnames: "
            f"{sorted(set(topo.resnames) - AMINO_ACIDS - SOLVENT - IONS)}")
    return [(n, f":{n}@{atom}") for n in nums]


def _res_name(cfg: AnaCfg, num: int) -> str:
    """'206' -> 'LEU206', using the resnames of the prmtop."""
    names = cfg.topo.resnames
    if 1 <= num <= len(names):
        return f"{names[num - 1]}{num}"
    return str(num)
