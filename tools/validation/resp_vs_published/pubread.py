"""Minimal reader of Amber .lib/.off and .prep files: atoms, charges and bonds."""
import sys
from pathlib import Path


POS = {}   # {unit: [(x,y,z)]} filled by read_off


def read_off(path, unit=None):
    """{unit: (atoms[(name,type,charge,elem)], bonds[(i,j)] 0-based)}"""
    lines = Path(path).read_text().splitlines()
    out, sec, cur = {}, None, None
    for l in lines:
        if l.startswith("!"):
            f = l.split()
            ent = f[0]
            if ent.startswith("!entry.") and ent.endswith(".unit.atoms"):
                cur = ent.split(".")[1]
                out.setdefault(cur, ([], []))
                sec = "atoms"
            elif ent.startswith("!entry.") and ent.endswith(".unit.connectivity"):
                cur = ent.split(".")[1]
                sec = "conn"
            elif ent.startswith("!entry.") and ent.endswith(".unit.positions"):
                cur = ent.split(".")[1]
                sec = "pos"
                POS.setdefault(cur, [])
            else:
                sec = None
            continue
        if sec == "pos":
            POS[cur].append(tuple(float(x) for x in l.split()[:3]))
            continue
        if sec == "atoms":
            f = l.split()
            el = int(f[6])
            atype = f[1].strip('"')
            if el <= 0:   # e.g. Suhnel's fmn.off: HO2/HO3/HO4 with elmnt -1
                el = {"H": 1, "C": 6, "N": 7, "O": 8, "P": 15,
                      "S": 16}[atype[0].upper()]
            out[cur][0].append((f[0].strip('"'), atype, float(f[7]), el))
        elif sec == "conn":
            f = l.split()
            out[cur][1].append((int(f[0]) - 1, int(f[1]) - 1))
    if unit:
        return out[unit]
    return out


def read_prep(path):
    """{unit: (atoms[(name,type,charge,None)], bonds)} from a .prep.
    Tree bonds (NA) + LOOP; DUMM excluded."""
    lines = Path(path).read_text().splitlines()
    out = {}
    k = 0
    while k < len(lines):
        f = lines[k].split()
        # unit header: line with the name, then 'NAME INT 0'
        if len(f) == 3 and f[1] in ("INT", "XYZ") and f[2] in ("0", "1"):
            unit = f[0]
            k += 3                       # CORR..., charge line
            rows = []
            while k < len(lines):
                g = lines[k].split()
                if len(g) < 11:
                    break
                rows.append(g)
                k += 1
            idx = {int(g[0]): g for g in rows}
            atoms, num = [], {}
            for g in rows:
                if g[1] == "DUMM":
                    continue
                num[int(g[0])] = len(atoms)
                atoms.append((g[1], g[2], float(g[10]), None))
            bonds = []
            for g in rows:
                i, na = int(g[0]), int(g[4])
                if i in num and na in num:
                    bonds.append((num[na], num[i]))
            # LOOP
            name_to_i = {a[0]: i for i, a in enumerate(atoms)}
            while k < len(lines) and lines[k].strip() != "DONE":
                h = lines[k].split()
                if lines[k].strip() == "LOOP":
                    k += 1
                    while k < len(lines) and lines[k].strip():
                        h = lines[k].split()
                        bonds.append((name_to_i[h[0]], name_to_i[h[1]]))
                        k += 1
                    continue
                k += 1
            out[unit] = (atoms, bonds)
            del idx
        k += 1
    return out


def summary(atoms, bonds):
    nbr = {i: [] for i in range(len(atoms))}
    for i, j in bonds:
        nbr[i].append(j)
        nbr[j].append(i)
    is_h = [(a[3] == 1) if a[3] is not None else
            (a[1].upper().startswith("H") and not a[1].upper().startswith("HG"))
            for a in atoms]
    q = sum(a[2] for a in atoms)
    print(f"  {len(atoms)} atoms, {sum(is_h)} H, charge {q:+.4f}")
    for i, a in enumerate(atoms):
        if is_h[i]:
            continue
        hs = [atoms[j][0] for j in nbr[i] if is_h[j]]
        if a[0][0] in "NOP" or hs and a[0][0] in "NO":
            print(f"   {a[0]:6s} {a[1]:3s} {a[2]:+.4f} H={hs} nbr="
                  f"{[atoms[j][0] for j in nbr[i] if not is_h[j]]}")


if __name__ == "__main__":
    p = Path(sys.argv[1])
    d = read_prep(p) if p.suffix == ".prep" else read_off(p)
    for u, (at, en) in d.items():
        print(u)
        summary(at, en)
