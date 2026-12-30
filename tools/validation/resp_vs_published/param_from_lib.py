"""molechestra's RESP on the GEOMETRY and the set of H of a published .lib/.off.

For species that molechestra cannot generate from a crystal (FADH-: there is no
CCD code for the reduced anion and molechestra's protonation comes from fixed
rules). Writes a PDB with elements from the .lib and calls the SAME
s06_param._run_antechamber(resp=True) that param_cofactor uses (ABCG2 for the
types -> Psi4 RESP HF/6-31G(d) + respgen/resp -> parmchk2 -> saveoff).

Usage: python param_from_lib.py LIB UNIT RESNAME CHARGE -- <'molechestra param' args>
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pubread  # noqa: E402

from molechestra import s06_param  # noqa: E402
from molechestra.cli import make_ctx, build_parser  # noqa: E402
from molechestra.shell import setup_logging  # noqa: E402

ELEM = {1: "H", 6: "C", 7: "N", 8: "O", 15: "P", 16: "S"}

lib, unit, resname, charge = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rest = sys.argv[sys.argv.index("--") + 1:]
args = build_parser().parse_args(rest)
work = Path(args.output)
work.mkdir(parents=True, exist_ok=True)
setup_logging(work, "paramlib", verbose=args.verbose, quiet=args.quiet)
ctx = make_ctx(args)

atoms, _bonds = pubread.read_off(lib, unit)
pos = pubread.POS[unit]
assert len(pos) == len(atoms), (len(pos), len(atoms))
lines = []
for i, ((name, _t, _q, el), (x, y, z)) in enumerate(zip(atoms, pos), 1):
    e = ELEM[el]
    nm = name if len(name) == 4 else f" {name:<3s}"
    lines.append(f"HETATM{i:5d} {nm:4s} {resname:3s} A   1    "
                  f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {e:>2s}")
ref = work / f"{resname}_in.pdb"
ref.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
print(f"{ref}: {len(atoms)} atoms, requested charge {charge:+d}")

gaff, cm = s06_param.resolve_ligand_ff(args)
t0 = time.time()
level, meta = s06_param._run_antechamber(
    ctx, ref=ref, out_mol2=work / f"{resname}.mol2",
    out_frcmod=work / f"{resname}.frcmod", out_lib=work / f"{resname}.lib",
    resname=resname, charge=charge, gaff=gaff, charge_model=cm,
    tag=f"cofactor {resname} (geometry of {Path(lib).name})", fmt="pdb",
    resp=True)
print(f"level reached: {level}; {time.time() - t0:.0f} s")
if level != "resp":
    sys.exit(3)
