"""mol2io.py - minimal reading/writing of Tripos mol2.

There used to be five readers of the @<TRIPOS>ATOM section spread over the
package (modres_param, s06_param, s07_placepose, paramcache...), and the
'param' stage depended on the modified-residues module just to read a mol2.
This is the common part; each module keeps what is its own.
"""

from __future__ import annotations

from pathlib import Path

from .errors import StageError


def read(path: Path) -> tuple[list, list]:
    """-> (atoms [{"id","name","x","y","z","type","charge"}], bonds
    [(id1, id2, order_txt)])."""
    atoms, bonds, section = [], [], None
    for line in Path(path).read_text(encoding="utf-8",
                                     errors="replace").splitlines():
        if line.startswith("@<TRIPOS>"):
            section = line.strip()
            continue
        f = line.split()
        if not f:
            continue
        if section == "@<TRIPOS>ATOM" and len(f) >= 9:
            atoms.append({"id": int(f[0]), "name": f[1], "x": float(f[2]),
                          "y": float(f[3]), "z": float(f[4]), "type": f[5],
                          "charge": float(f[8])})
        elif section == "@<TRIPOS>BOND" and len(f) >= 4:
            bonds.append((int(f[1]), int(f[2]), f[3]))
    return atoms, bonds


def write(path: Path, atoms: list, bond_list: list, resname: str) -> None:
    ids = {a["id"]: i + 1 for i, a in enumerate(atoms)}
    bonds = [(ids[i], ids[j], o) for i, j, o in bond_list if i in ids and j in ids]
    out = ["@<TRIPOS>MOLECULE", resname, f" {len(atoms)} {len(bonds)} 1 0 0",
           "SMALL", "USER_CHARGES", "", "@<TRIPOS>ATOM"]
    for i, a in enumerate(atoms, 1):
        out.append(f"{i:>7} {a['name']:<8}{a['x']:>10.4f}{a['y']:>10.4f}"
                   f"{a['z']:>10.4f} {a['type']:<6}    1 {resname:<8}"
                   f"{a['charge']:>10.6f}")
    out.append("@<TRIPOS>BOND")
    for k, (i, j, o) in enumerate(bonds, 1):
        out.append(f"{k:>6}{i:>6}{j:>6} {o}")
    out += ["@<TRIPOS>SUBSTRUCTURE",
            (f"     1 {resname:<8}      1 RESIDUE           0 ****  ****    0 "
            "ROOT")]
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def names(path: Path) -> list[str]:
    """Atom names in order (the ones the .lib will use). [] if it does not
    exist."""
    path = Path(path)
    if not path.exists():
        return []
    return [a["name"] for a in read(path)[0]]


def atom_lines(lines: list[str]) -> list[int]:
    """Indices of the lines of the @<TRIPOS>ATOM section."""
    out, inside = [], False
    for i, line in enumerate(lines):
        if line.startswith("@<TRIPOS>ATOM"):
            inside = True
            continue
        if line.startswith("@<TRIPOS>"):
            inside = False
            continue
        if inside and len(line.split()) >= 9:
            out.append(i)
    return out


def rewrite_charges(mol2: Path, charges: list[float]) -> None:
    """Replaces the charge column, atom by atom and in order, with the column
    format of antechamber. The rest of the file is left untouched."""
    lines = Path(mol2).read_text(encoding="utf-8").splitlines()
    idx = atom_lines(lines)
    if len(idx) != len(charges):
        raise StageError(f"[param] {Path(mol2).name} has {len(idx)} atoms "
                         f"and {len(charges)} charges arrived.")
    for i, q in zip(idx, charges):
        c = lines[i].split()
        lines[i] = (f"{c[0]:>7} {c[1]:<8}{float(c[2]):>10.4f}"
                    f"{float(c[3]):>10.4f}{float(c[4]):>10.4f} "
                    f"{c[5]:<6}{c[6]:>4} {c[7]:<8}{q:>10.6f}")
    Path(mol2).write_text("\n".join(lines) + "\n", encoding="utf-8")
