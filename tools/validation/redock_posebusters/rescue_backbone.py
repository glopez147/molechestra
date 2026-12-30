#!/usr/bin/env python3
"""Removes from the mmCIF the chain residues with an incomplete backbone.

Why: pdb2pqr30 aborts with "Too few atoms present to reconstruct or cap
residue ... you must use an external program to complete gaps" when a residue
of the chain does not have enough backbone atoms (1UNL: GLY D 294 without
C, O, OXT or CA; only the N). It is not a chain GAP -the residue is there, but
mutilated-, so `--on-gaps model` does not cover it: molechestra has nothing to
rebuild because the residue appears present.

The sensible way out WITHOUT touching molechestra's code is to filter the structure
from outside: the mutilated residue is deleted and the filtered mmCIF is handed
to molechestra. If the residue was at a chain end no gap is created; if it was in
the middle, a 1-residue gap is left and it has to be decided with --on-gaps
(this script says which of the two cases it is).

Criterion for "mutilated": it is missing one of N, CA, C (the three atoms that
define the backbone; the O is rebuilt by pdb2pqr without trouble).

Usage: rescue_backbone.py <in.cif> <out.cif>
"""
from __future__ import annotations

import sys
from pathlib import Path

BACKBONE = {"N", "CA", "C"}


def main() -> int:
    import gemmi
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    st = gemmi.read_structure(str(src))
    st.setup_entities()
    removed = []
    for model in st:
        for ch in model:
            to_remove = []
            for res in ch:
                info = gemmi.find_tabulated_residue(res.name)
                if info is None or not info.is_amino_acid():
                    continue
                present = {a.name for a in res}
                missing = BACKBONE - present
                if missing:
                    to_remove.append(res.seqid.num)
                    removed.append((ch.name, res.name, res.seqid.num,
                                    sorted(missing), len(res)))
            for num in to_remove:
                for i, res in enumerate(ch):
                    if res.seqid.num == num:
                        del ch[i]
                        break
    if not removed:
        print(f"{src.name}: no residue with an incomplete backbone")
    for ch, name, num, missing, nat in removed:
        # terminal or internal: if residues with a higher and a lower number
        # remain in the same chain, the deletion leaves an internal gap
        ch_obj = next(c for c in st[0] if c.name == ch)
        nums = [r.seqid.num for r in ch_obj
                if gemmi.find_tabulated_residue(r.name) is not None
                and gemmi.find_tabulated_residue(r.name).is_amino_acid()]
        internal = bool(nums) and min(nums) < num < max(nums)
        print(f"{src.name}: REMOVED {name} {ch} {num} "
              f"({nat} atoms, missing {','.join(missing)}) -> "
              f"{'INTERNAL GAP (--on-gaps needed)' if internal else 'chain end, no gap'}")
    st.setup_entities()
    doc = st.make_mmcif_document()
    doc.write_file(str(dst))
    print(f"-> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
