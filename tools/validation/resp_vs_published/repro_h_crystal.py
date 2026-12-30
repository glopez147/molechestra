"""Minimal reproduction: crystallographic H on the cofactor -> duplicated H in
the mol2 built by s06_param._mol2_from_ccd (runs no QM). Usage: after
'molechestra separate', python repro_h_crystal.py param -o DIR --structure X.cif
--cofactor-resname RES"""
import math
import sys
from collections import Counter

from molechestra import mol2io, s06_param
from molechestra.cli import make_ctx, build_parser

args = build_parser().parse_args(sys.argv[1:])
ctx = make_ctx(args)
raw = sum(1 for a in s06_param._iter_atoms(ctx.work / "cof_A.pdb")
            if (a.element or "").strip().upper() == "H")
ref, fmt, q, n = s06_param._cofactor_geometry(ctx, args.cofactor_resname)
at, _ = mol2io.read(ref)
dup = [k for k, v in Counter(a["name"] for a in at).items() if v > 1]
hs = [a for a in at if a["type"].upper() == "H"]
close = sum(1 for i, a in enumerate(hs) for b in hs[i + 1:]
            if math.dist((a["x"], a["y"], a["z"]), (b["x"], b["y"], b["z"])) < 0.1)
print(f"H in cof_A.pdb (crystal): {raw}; mol2 {ref.name}: {n} atoms, "
      f"{len(hs)} H, charge {q:+d}; duplicated names {dup}; "
      f"H pairs closer than 0.1 A: {close}")
