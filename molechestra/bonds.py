"""Covalent bonds BETWEEN residues that tleap does not work out on its own.

F56 (2026-09-30). tleap's `loadpdb` joins the atoms INSIDE each residue (from
the template) and the peptide bond between consecutive residues, and nothing
else: it neither reads CONECT nor looks at distances. A disulfide bridge only
exists in the topology if the script declares it with `bond mol.<i>.SG
mol.<j>.SG`. Measured on the GPU station with crambin (1CRN, 3 disulfides): CYX
residues without `bond` -> 0 S-S bonds in the prmtop, with no error and no
warning; with `bond` -> 3.

`protonate` did detect the disulfides and rename to CYX, but the pair stayed
noted down in `state.json` and never reached tleap: the two sulfurs were left
loose at ~2 A, pushing each other away with Lennard-Jones.

Same mechanism for any bond between residues (the bonded metal sites, for
instance): one stage notes it down in `bonds.json` and `tleap` declares it.

Format of bonds.json (a list; `enlaces.json` in work dirs made before
2026-11-22, still read):
    {"tipo": "disulfuro",
     "a": {"chain": "A", "resseq": 3, "icode": "", "resname": "CYX", "atom": "SG"},
     "b": {...}, "dist": 2.03}
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from . import pdbio, reskey
from .errors import StageError
from .paths import legacy

LOG = logging.getLogger("molechestra")


def endpoint(at, resname: str | None = None) -> dict:
    """One end of the bond, from a pdbio.Atom."""
    return {"chain": at.chain, "resseq": at.resseq, "icode": at.icode or "",
            "resname": resname or at.resname, "atom": at.name}


def load(path: Path) -> list[dict]:
    # a work dir made before 2026-11-22 has it as enlaces.json
    path = legacy(path)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        raise StageError(f"[bonds] could not read {path.name}: {e}")
    return data if isinstance(data, list) else []


def replace_type(path: Path, kind: str, new_bonds: list[dict]) -> None:
    """Leaves in `path` the bonds of the other types + `new_bonds` (of type
    `kind`).

    That way re-running a stage neither duplicates its bonds nor deletes
    another stage's."""
    others = [e for e in load(path) if e.get("tipo") != kind]
    everything = others + [dict(e, tipo=kind) for e in new_bonds]
    if everything:
        path.write_text(json.dumps(everything, indent=1), encoding="utf-8")
        return
    if path.exists():
        path.unlink()
    if legacy(path) != path:
        # an old enlaces.json is there: an empty list under the new name
        # shadows it (it is not deleted), so its bonds are not read again
        path.write_text("[]", encoding="utf-8")


def _key(d: dict) -> tuple:
    """F408: the identity of a residue plus its NAME, which is what the
    tleap index is keyed by (two residues of the same number cannot have
    different names, and the name is what the error message says)."""
    return (*reskey.of(d), d["resname"])


def tleap_indices(pdb: Path) -> dict[tuple, int]:
    """(chain, resseq, icode, resname) -> tleap residue number (1-based).

    tleap numbers the residues STRAIGHT THROUGH in the order of the PDB,
    crossing chains, starting from the resseq of the first residue of the file
    (measured on the GPU station). That is why 'tleap' hands it a copy with the first
    residue at 1 (s09_tleap._complex_for_tleap): its number then matches this
    index. A new one starts every time the residue changes (or after a TER).
    A key that shows up twice is marked as ambiguous (value -1)."""
    out: dict[tuple, int] = {}
    n, previous = 0, None
    with open(pdb, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("TER"):
                previous = None
                continue
            if not line.startswith(("ATOM", "HETATM")):
                continue
            at = pdbio.parse_atom(line)
            key = (*reskey.of(at), at.resname)
            if key != previous:
                n += 1
                out[key] = -1 if key in out else n
                previous = key
    return out


def resolve(bond_list: list[dict], pdb: Path) -> list[dict]:
    """Translates each bond into tleap residue numbers. Aborts if one end is
    not in the PDB or is ambiguous: a `bond` to the wrong residue is worse than
    no bond at all.

    The same pair noted down by two stages (the disulfide from 'protonate' and
    the one MCPB copies from its SITE_tleap.in, F80) goes in only once: tleap
    aborts with "1-4: cannot add bond" if it gets the `bond` twice."""
    idx = tleap_indices(pdb)
    out = []
    seen: set[frozenset] = set()
    for e in bond_list:
        pair = []
        for side in ("a", "b"):
            k = _key(e[side])
            i = idx.get(k)
            if i is None or i < 0:
                raise StageError(
                    f"[tleap] the {e.get('tipo', '?')} bond "
                    f"{label(e)} cannot be declared: residue "
                    f"{k[3]} {k[0]}{k[1]}{k[2]} "
                    f"{'is not in' if i is None else 'shows up twice in'} "
                    f"{pdb.name}.")
            pair.append(i)
        key = frozenset({(pair[0], e["a"]["atom"]), (pair[1], e["b"]["atom"])})
        if key in seen:
            LOG.debug("bonds: %s (%s) was already declared; it goes in once",
                      label(e), e.get("tipo", "?"))
            continue
        seen.add(key)
        out.append(dict(e, ia=pair[0], ib=pair[1]))
    return out


def commands(resolved: list[dict], mol: str = "mol") -> list[str]:
    """The `bond` lines for ONE copy of the solute.

    F907. The indices come from `resolve`, counted from 1 over complex.pdb,
    which holds a single copy. If what tleap loads carried the solute more than
    once -packmol-memgen duplicates it for a double bilayer with a single
    --pdb: `self.pdb = self.pdb*2`, main.py of AmberTools 26- every copy but
    the first would be built without its disulfide bridges, without the
    covalent bond of the cofactor and without its metal sites, with no error.
    This module cannot tell: it never sees the packed file, only the complex.
    The guard is `membrane.check_solute_order`, which counts the copies in the
    packed PDB and stops before the topology is built. Emitting the bonds of
    every copy is left for when the double bilayer is implemented (F669): a
    system whose bonds are right but whose leaflet QC, background salt and
    charge balance still assume one bilayer is not something to hand over.
    """
    return [f"bond {mol}.{e['ia']}.{e['a']['atom']} "
            f"{mol}.{e['ib']}.{e['b']['atom']}" for e in resolved]


def label(e: dict) -> str:
    def side(d):
        return (f"{d['resname']}{d['chain']}{d['resseq']}{d.get('icode') or ''}"
                f"@{d['atom']}")
    return f"{side(e['a'])}-{side(e['b'])}"


def missing_in_topology(resolved: list[dict], prmtop: Path,
                           inpcrd: Path, st=None) -> list[str] | None:
    """Declared bonds that are NOT in the prmtop (None if there is no parmed).
    `st`: the parmed Structure already loaded by the caller (F354), so the
    files are not read again."""
    if not resolved:
        return []
    if st is None:
        try:
            import parmed as pmd
            st = pmd.load_file(str(prmtop), str(inpcrd))
        except Exception as e:                            # pragma: no cover  # noqa: BLE001
            LOG.debug("bonds: could not read the topology with parmed (%s)", e)
            return None
    present = set()
    for b in st.bonds:
        x = (b.atom1.residue.idx + 1, b.atom1.name)
        y = (b.atom2.residue.idx + 1, b.atom2.name)
        present.add((x, y))
        present.add((y, x))
    return [label(e) for e in resolved
            if ((e["ia"], e["a"]["atom"]), (e["ib"], e["b"]["atom"])) not in present]
