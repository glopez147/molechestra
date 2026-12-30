"""Verification table of the regenerated prmtops (regen6).

For each system: natom (POINTERS), presence of LENNARD_JONES_CCOEF (C4),
ion frcmod / ion_model / salt from state.json, salt and charge from validation.json,
and the LJ parameters (Rmin/2, eps) left in the prmtop for each multivalent
ion (the ion's resname), read from ACOEF/BCOEF.
Usage: python3 prmtop_ions_table.py DIR [DIR ...]
The JSON keys of the output ("sistema", "pares", "carga_validate", ...) are kept as they
were, so that new lines can be compared with the ones already saved.
"""
import json
import sys
from pathlib import Path


def read_flags(prmtop):
    flags, current, fmt = {}, None, None
    with open(prmtop, encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()
    for line in lines:
        if line.startswith("%FLAG"):
            current = line.split()[1]
            flags[current] = []
        elif line.startswith("%FORMAT"):
            fmt = line[line.index("(") + 1:line.index(")")]
            flags[current + "__fmt"] = fmt
        elif current and not line.startswith("%"):
            fmt = flags[current + "__fmt"]
            # fixed width
            w = int(fmt.replace("a", "X").replace("E", "X").replace("I", "X")
                    .split("X")[1].split(".")[0])
            s = line.rstrip("\n")
            for i in range(0, len(s), w):
                tok = s[i:i + w].strip()
                if tok:
                    flags[current].append(tok)
    return flags


def main():
    for d in sys.argv[1:]:
        d = Path(d)
        f = read_flags(d / "SYS.prmtop")
        natom = int(f["POINTERS"][0])
        ntypes = int(f["POINTERS"][1])
        c4 = "LENNARD_JONES_CCOEF" in f
        st = json.loads((d / "state.json").read_text())
        tl = st["stages"]["tleap"]["extra"]
        va = json.loads((d / "validation.json").read_text())
        # multivalent ions: one-atom residues with charge >= 1.5
        res = f["RESIDUE_LABEL"]
        ptr = [int(x) for x in f["RESIDUE_POINTER"]] + [natom + 1]
        q = [float(x) / 18.2223 for x in f["CHARGE"]]
        types = [int(x) for x in f["ATOM_TYPE_INDEX"]]
        nbidx = [int(x) for x in f["NONBONDED_PARM_INDEX"]]
        A = [float(x) for x in f["LENNARD_JONES_ACOEF"]]
        B = [float(x) for x in f["LENNARD_JONES_BCOEF"]]
        ions = {}
        for i, r in enumerate(res):
            if ptr[i + 1] - ptr[i] == 1 and abs(q[ptr[i] - 1]) >= 1.5:
                t = types[ptr[i] - 1]
                k = nbidx[(t - 1) * ntypes + (t - 1)] - 1
                a, b = A[k], B[k]
                rmin = (2 * a / b) ** (1 / 6) if b else float("nan")
                eps = b * b / (4 * a) if a else float("nan")
                ions.setdefault(r, (round(rmin / 2, 3), round(eps, 8),
                                    round(q[ptr[i] - 1], 3)))
                ions[r + "_n"] = ions.get(r + "_n", 0) + 1
        print(json.dumps({
            "sistema": d.name, "natom": natom, "C4": c4,
            "ion_model": tl.get("ion_model"), "ions_frcmod": tl.get("ions_frcmod"),
            "salt_seed": tl.get("salt_seed"), "pares": tl.get("nacl_pairs"),
            "n_waters_tleap": tl.get("n_waters"), "hmr": tl.get("hmr"),
            "sal_mM_validate": va.get("salt_conc_mM"),
            "carga_validate": va.get("net_charge"),
            "validate_ok": va.get("ok", va.get("passed")),
            "errores": va.get("errors"), "avisos": va.get("warnings"),
            "iones_multi(Rmin/2,eps,q)": ions}, ensure_ascii=False))


if __name__ == "__main__":
    main()
