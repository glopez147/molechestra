"""ccd.py - bond orders from the chemical dictionary carried by the mmCIF.

Besides the coordinates, RCSB mmCIF files include the `_chem_comp_bond` block
of the *Chemical Component Dictionary*: for each component (amino acids,
ligands, cofactors) the list of bonds with their ORDER (sing/doub/trip) and
their aromatic character. It is the authoritative source for the chemical
connectivity of a cofactor.

Why it matters: a crystallographic cofactor arrives WITHOUT hydrogens and
WITHOUT bond orders. If Open Babel or antechamber are left to perceive them
from the geometry, they get it wrong exactly where it hurts most. Real case
(5G6R, NDP = NADPH):

    obabel perceives  C4N  as sp2  -> GAFF type 'cf', 1 hydrogen
    the CCD says      C3N-C4N sing, C2N=C3N doub -> C4N is sp3, 2 hydrogens

that is, the OXIDISED form (NADP+) instead of the reduced one (NADPH), which is
the one that transfers the hydride. The parameters would come from another
molecule.

This module only READS what already comes in the input file; it invents
nothing.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

LOG = logging.getLogger("molechestra")

# _chem_comp_bond.value_order -> numeric order
ORDERS = {"sing": 1, "doub": 2, "trip": 3, "quad": 4,
          "SING": 1, "DOUB": 2, "TRIP": 3, "QUAD": 4}


def component_bonds(cif: Path, comp_id: str) -> list[dict]:
    """Bonds of component `comp_id` according to the mmCIF `_chem_comp_bond`.

    Returns [{"a1", "a2", "order", "aromatic"}], or [] if the file does not
    carry the block (e.g. if the input was a .pdb instead of a .cif)."""
    cif = Path(cif)
    if not cif.exists() or cif.suffix.lower() not in (".cif", ".mmcif"):
        return []
    rows = _read_with_gemmi(cif) or _read_by_hand(cif)
    comp = comp_id.strip().upper()
    out = []
    for r in rows:
        if r[0].strip().upper() != comp:
            continue
        order = ORDERS.get(r[3].strip())
        if order is None:
            continue
        out.append({"a1": r[1].strip(), "a2": r[2].strip(), "order": order,
                    "aromatic": (r[4].strip().upper() == "Y")
                    if len(r) > 4 else False})
    if out:
        LOG.debug("ccd: %d bonds of %s read from %s", len(out), comp, cif.name)
    return out


def _read_with_gemmi(cif: Path):
    try:
        from gemmi import cif as gcif
    except ImportError:
        return None
    try:
        doc = gcif.read(str(cif))
        rows = []
        for block in doc:
            tab = block.find("_chem_comp_bond.",
                             ["comp_id", "atom_id_1", "atom_id_2", "value_order",
                              "pdbx_aromatic_flag"])
            for row in tab:
                rows.append([gcif.as_string(row[i]) for i in range(5)])
        return rows or None
    except Exception as e:                        # pragma: no cover - defensive  # noqa: BLE001
        LOG.debug("ccd: gemmi could not read %s (%s); using our own parser",
                  cif.name, e)
        return None


def _cif_fields(line: str) -> list[str]:
    """Split a row of a loop_ honouring the CIF quoting rules.

    F147: in the CCD the primed names are quoted ("C1'", "O5'"). With a bare
    `split()` the quotes stayed INSIDE the name and no sugar bond matched the
    atoms of the structure. Per CIF 1.1 a quote only delimits if it opens at
    the start of a field and the closing one is followed by a space or the end
    of the line, so the apostrophe of C1' does not confuse it."""
    out: list[str] = []
    i, n = 0, len(line)
    while i < n:
        if line[i].isspace():
            i += 1
            continue
        if line[i] in "'\"":
            q, j = line[i], i + 1
            close = -1
            while j < n:
                j = line.find(q, j)
                if j < 0:
                    break
                if j + 1 >= n or line[j + 1].isspace():
                    close = j
                    break
                j += 1
            if close > 0:
                out.append(line[i + 1:close])
                i = close + 1
                continue
        j = i
        while j < n and not line[j].isspace():
            j += 1
        out.append(line[i:j])
        i = j
    return out


def _read_by_hand(cif: Path) -> list[list[str]]:
    """Minimal parser of the _chem_comp_bond loop_ (no dependencies)."""
    rows: list[list[str]] = []
    columns: list[str] = []
    in_loop = False
    for line in cif.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("_chem_comp_bond."):
            columns.append(s.split(".", 1)[1].split()[0])
            in_loop = True
            continue
        if not in_loop:
            continue
        if not s or s.startswith(("#", "loop_", "_", "data_")):
            if columns and rows:
                break
            if s.startswith("_"):
                in_loop = False
                columns = []
            continue
        fields = _cif_fields(s)
        if len(fields) < len(columns):
            continue
        row = dict(zip(columns, fields))
        rows.append([row.get("comp_id", ""), row.get("atom_id_1", ""),
                     row.get("atom_id_2", ""), row.get("value_order", ""),
                     row.get("pdbx_aromatic_flag", "N")])
    return rows


# --------------------------------------------------------------------------- #
# Build the .mol2 that antechamber understands                                 #
# --------------------------------------------------------------------------- #
# Neutral valences per element (the ones used to deduce H and charge).
VALENCES = {"C": 4, "N": 3, "O": 2, "S": 2, "P": 5, "SE": 2, "B": 3, "SI": 4,
             "F": 1, "CL": 1, "BR": 1, "I": 1, "H": 1}


def protonation_from_bonds(atoms: list[dict], bonds: list[dict]):
    """Deduce, for each heavy atom, how many H it carries and its formal charge.

    Rules (standard textbook chemistry, at physiological pH; there is NO free
    adjustment):
      * sum = sum of the bond orders to heavy neighbours;
      * C/Si: nH = valence - sum;
      * N: sum 4 -> +1 without H; otherwise nH = 3 - sum;
      * terminal O/S (sum 1): if it hangs off a P or S (phosphate/sulfate) or
        off a C that already has another double O (carboxylate) ->
        DEPROTONATED (charge -1); otherwise -> hydroxyl (1 H);
      * P: no H (phosphates are deprotonated at pH 7.4);
      * halogens: no H.

    Returns (info, total_charge) where info[name] = {"nH", "charge"}.
    """
    neighbours: dict[str, list[tuple[str, int]]] = {a["name"]: [] for a in atoms}
    elem = {a["name"]: a["element"].strip().upper() for a in atoms}
    for b in bonds:
        if b["a1"] in neighbours and b["a2"] in neighbours:
            neighbours[b["a1"]].append((b["a2"], b["order"]))
            neighbours[b["a2"]].append((b["a1"], b["order"]))

    info: dict[str, dict] = {}
    total = 0
    for a in atoms:
        n = a["name"]
        el = elem[n]
        order_sum = sum(o for _, o in neighbours[n])
        val = VALENCES.get(el, 0)
        nH, q = 0, 0
        if el in ("C", "SI"):
            nH = max(0, val - order_sum)
        elif el == "N":
            if order_sum >= 4:
                q, nH = 1, 0
            else:
                nH = max(0, 3 - order_sum)
        elif el in ("O", "S"):
            if order_sum >= 2:
                nH = 0
            elif order_sum == 1:
                neighbour, _ = neighbours[n][0]
                if elem.get(neighbour) in ("P", "S"):
                    q = -1                      # phosphate / sulfate
                elif _is_carboxylate(neighbour, neighbours, elem):
                    q = -1
                else:
                    nH = 1                      # hydroxyl
            else:
                q, nH = -1, 0                   # isolated oxygen: anion
        elif el == "P" or el in ("F", "CL", "BR", "I"):
            nH = 0
        else:
            nH = max(0, val - order_sum)
        info[n] = {"nH": nH, "charge": q}
        total += q
    return info, total


def _is_carboxylate(carbon: str, neighbours: dict, elem: dict) -> bool:
    """Is `carbon` a C with a double O besides the terminal O we are asking
    about?"""
    if elem.get(carbon) != "C":
        return False
    return any(elem.get(v) == "O" and o == 2
               for v, o in neighbours.get(carbon, []))


def mol2_from_component(atoms: list[dict], bonds: list[dict], *, resname: str,
                        hydrogens: list[dict] | None = None,
                        h_bonds: list[dict] | None = None) -> str:
    """Build a .mol2 with the explicit BOND ORDERS and the PDB atom names. The
    type column carries only the element symbol: antechamber deduces the atomic
    number from it and assigns the GAFF type itself (-j 5, which honours the
    bond orders that already come defined)."""
    everything = list(atoms) + list(hydrogens or [])
    idx = {a["name"]: i + 1 for i, a in enumerate(everything)}
    all_bonds = list(bonds) + list(h_bonds or [])

    out = ["@<TRIPOS>MOLECULE", resname,
           f" {len(everything)} {len(all_bonds)} 1 0 0", "SMALL", "NO_CHARGES",
           "", "@<TRIPOS>ATOM"]
    for i, a in enumerate(everything, 1):
        out.append(f"{i:>7} {a['name']:<8}{a['x']:>10.4f}{a['y']:>10.4f}"
                   f"{a['z']:>10.4f} {a['element'].strip().capitalize():<6}"
                   f"    1 {resname:<8}   0.000000")
    out.append("@<TRIPOS>BOND")
    for i, b in enumerate(all_bonds, 1):
        out.append(f"{i:>6}{idx[b['a1']]:>6}{idx[b['a2']]:>6} {b['order']}")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# Generic readers (F841): a whole component definition, atoms + bonds         #
# --------------------------------------------------------------------------- #
def read_loop(cif: Path, category: str) -> list[dict]:
    """Rows of the `loop_` of `category` (e.g. '_chem_comp_atom') as dicts
    keyed by the column name. No dependencies; a row may wrap onto several
    lines (the tokens are accumulated until the row is complete).
    Semicolon text fields are not supported: the categories read here
    (atoms, bonds, revision history) do not use them."""
    prefix = category.rstrip(".") + "."
    rows: list[dict] = []
    columns: list[str] = []
    state = "out"                     # out | header | rows
    pending: list[str] = []
    for line in Path(cif).read_text(encoding="utf-8",
                                    errors="replace").splitlines():
        s = line.strip()
        if state == "rows":
            if not s or s.startswith(("#", "loop_", "_", "data_")):
                break
            pending.extend(_cif_fields(s))
            while len(pending) >= len(columns):
                rows.append(dict(zip(columns, pending[:len(columns)])))
                pending = pending[len(columns):]
            continue
        if s == "loop_":
            state, columns = "header", []
            continue
        if state == "header":
            if s.startswith(prefix):
                columns.append(s[len(prefix):].split()[0])
                continue
            if columns:
                state = "rows"
                pending = _cif_fields(s)
                while len(pending) >= len(columns):
                    rows.append(dict(zip(columns, pending[:len(columns)])))
                    pending = pending[len(columns):]
                continue
            state = "out"
    return rows


def read_item(cif: Path, tag: str) -> str | None:
    """Value of a key-value item (`_chem_comp.pdbx_modified_date 2011-06-04`)
    outside a loop; None if absent or '?'/'.'."""
    for line in Path(cif).read_text(encoding="utf-8",
                                    errors="replace").splitlines():
        if line.startswith(tag + " ") or line.startswith(tag + "\t"):
            v = _cif_fields(line)[1:]
            if v and v[0] not in ("?", "."):
                return v[0]
    return None


def component_definition(cif: Path, comp_id: str) -> dict | None:
    """The CCD definition of `comp_id` carried by `cif`: an RCSB entry mmCIF
    (its `_chem_comp_atom` + `_chem_comp_bond`) or a CCD component file
    (files.rcsb.org/ligands). Hydrogens included: they are what fixes the
    protonation of the definition.

    Returns {"atoms": [{"name", "element", "charge" (int or None)}],
    "bonds": [{"a1", "a2", "order"}]} or None if the file does not define the
    component (or defines no atom)."""
    cif = Path(cif)
    if not cif.exists() or cif.suffix.lower() not in (".cif", ".mmcif"):
        return None
    comp = comp_id.strip().upper()
    atoms = []
    for r in read_loop(cif, "_chem_comp_atom"):
        if r.get("comp_id", "").strip().upper() != comp:
            continue
        q = r.get("charge")
        try:
            charge = int(q) if q not in (None, "?", ".") else None
        except ValueError:
            charge = None
        stereo = r.get("pdbx_stereo_config", "").strip().upper()
        atoms.append({"name": r.get("atom_id", "").strip(),
                      "element": r.get("type_symbol", "").strip(),
                      "charge": charge,
                      "stereo": stereo if stereo in ("R", "S") else None})
    if not atoms:
        return None
    bonds, unreadable = [], []
    for r in read_loop(cif, "_chem_comp_bond"):
        if r.get("comp_id", "").strip().upper() != comp:
            continue
        a1 = r.get("atom_id_1", "").strip()
        a2 = r.get("atom_id_2", "").strip()
        order = ORDERS.get(r.get("value_order", "").strip())
        if order is None:      # AROM, DELO, POLY...: not a Kekule order
            unreadable.append(f"{a1}-{a2} {r.get('value_order', '?')}")
            continue
        stereo = r.get("pdbx_stereo_config", "").strip().upper()
        bonds.append({"a1": a1, "a2": a2, "order": order,
                      "stereo": stereo if stereo in ("E", "Z") else None})
    return {"atoms": atoms, "bonds": bonds, "unreadable_bonds": unreadable,
            "formula": component_formula(cif, comp)}


def component_formula(cif: Path, comp_id: str) -> str | None:
    """`_chem_comp.formula` of `comp_id` ('C6 H15 N4 O2 1': hydrogens and,
    last, the net charge if it is not zero), from the `_chem_comp` loop of an
    entry mmCIF or the key-value item of a component file; None if absent."""
    comp = comp_id.strip().upper()
    for r in read_loop(cif, "_chem_comp"):
        if r.get("id", "").strip().upper() == comp:
            f = r.get("formula", "").strip()
            return f if f not in ("", "?", ".") else None
    if (read_item(cif, "_chem_comp.id") or "").upper() == comp:
        return read_item(cif, "_chem_comp.formula")
    return None


def parse_formula(formula: str) -> tuple[dict[str, int], int]:
    """('C6 H15 N4 O2 1') -> ({'C': 6, 'H': 15, 'N': 4, 'O': 2}, +1): the
    CCD convention, a trailing bare integer is the net charge."""
    counts: dict[str, int] = {}
    charge = 0
    for tok in formula.replace("'", "").split():
        m = re.fullmatch(r"([A-Za-z]+)(\d*)", tok)
        if m:
            counts[m.group(1).upper()] = int(m.group(2) or 1)
        else:
            charge = int(tok)
    return counts, charge
