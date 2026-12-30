#!/usr/bin/env python3
"""Compares the hydration dG of control molecules with the FreeSolv computed value.

  python3 verdict.py DIR ID [ID ...]   (reads DIR/ID/dG.json and ~/src/FreeSolv/database.txt)

Same criterion as validate_protocol.sh: |dG - calc_FreeSolv| <= 0.2 + 2*sqrt(err^2 + calc_u^2)
kcal/mol, with 0.2 kcal/mol = agreement between AMBER, CHARMM, GROMACS and SOMD for hydration
(Loeffler et al., JCTC 14:5567, 2018, doi 10.1021/acs.jctc.8b00544). Exits with 0 if all are OK,
with 1 if any fails or has no result.

The last line "VEREDICTO: OK|FALLA" is kept in Spanish on purpose: batch_cpu.sh and the GPU queue
scripts grep for it in the VEREDICTO.txt files already on disk.
"""
import json
import math
import sys
from pathlib import Path


def main(argv):
    d, ids = Path(argv[0]), argv[1:]
    ref = {}
    for line in open(Path.home() / "src/FreeSolv/database.txt"):
        if line.startswith("#"):
            continue
        c = [x.strip() for x in line.split(";")]
        ref[c[0]] = (float(c[5]), float(c[6]))
    ok = True
    for i in ids:
        p = d / i / "dG.json"
        if not p.exists():
            print(f"{i}: NO RESULT")
            ok = False
            continue
        r = json.loads(p.read_text())
        c, cu = ref[i]
        tol = 0.2 + 2 * math.sqrt(r["err"] ** 2 + cu ** 2)
        diff = r["dG_hid"] - c
        good = abs(diff) <= tol
        ok &= good
        print(f"{i}: ours {r['dG_hid']:.3f} +- {r['err']:.3f} | FreeSolv {c:.2f} +- {cu:.2f} | "
              f"diff {diff:+.3f} tol {tol:.3f} | halves {r['dG_mitad1']:.2f}/{r['dG_mitad2']:.2f} | "
              f"overlap_min {r['overlap_min']:.3f} | {r.get('ps_por_ventana', '?')} ps/window "
              f"-> {'OK' if good else 'FAIL'}")
    print("VEREDICTO:", "OK" if ok else "FALLA")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
