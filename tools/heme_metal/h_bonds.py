# Counts the bonds of the site residues (HM1/CM1) that the prmtop puts in
# BONDS_INC_HYDROGEN (the ones SHAKE constrains) and those it does not.
import sys
import parmed
for f in sys.argv[1:]:
    p = parmed.load_file(f)
    for rn in ("HM1", "CM1"):
        idx = {a.idx for a in p.atoms if a.residue.name == rn}
        d = p.parm_data
        def count(sec):
            v = d[sec]
            return sum(1 for i in range(0, len(v), 3) if v[i] // 3 in idx or v[i + 1] // 3 in idx)
        print(f, rn, "with H:", count("BONDS_INC_HYDROGEN"), "without H:", count("BONDS_WITHOUT_HYDROGEN"))
