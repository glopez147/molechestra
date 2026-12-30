#!/usr/bin/env bash
# 1CA2 with ZAFF centre 6 (s_1CA2_zn_zaff_f180, P9z_11b): what was still to be measured according to
# the scientific review of PROJECT 12.16 point B.
#  - heavy atoms at <= 3.0 A from the Zn and Zn-OE1/OE2(Glu106), Zn-OG1(Thr199), same as
#    zn_occupancy_sitewater.sh (control A), to compare with the same criterion;
#  - H bond WT1 -> Thr199 OG1: O-OG1 distance and cpptraj 'hbond' with its default criteria
#    (3.0 A, 135 degrees; 'help hbond' of cpptraj V7.6.2);
#  - the 6 L-Zn-L angles (NE2 His94, NE2 His96, ND1 His119, O WT1);
#  - the same values in the crystal (1CA2.cif, gemmi), with author numbering.
# prmtop numbering (checked with resinfo/atominfo on 2026-11-17): His94 = :91 (HD4) NE2 @1417,
# His96 = :93 (HD5) NE2 @1454, Glu106 = :103, His119 = :116 (HE2) ND1 @1797, Thr199 = :195 OG1 @3026,
# Zn = :257 @4033, WT1 = :258 O @4035. Re-checked below (chequeo.log).
# Stride 25 over the .nc (500 frames per replica), as in control A.
# CPU, 1 thread. Usage: setsid nohup bash zn_occupancy_zaff.sh > zn_ocupa_zaff.out 2>&1 < /dev/null &
source ~/anaconda3/etc/profile.d/conda.sh; conda activate molechestra
export OMP_NUM_THREADS=1 LC_ALL=C
B="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/md_metales"
S=$B/s_1CA2_zn_zaff_f180
O=$S/analysis/metal/ocupacion; mkdir -p $O; cd $O || { echo "rc=2"; exit 2; }
RC=0
{ echo "parm $S/SYS.prmtop"; echo "resinfo :91,93,103,116,195,257,258"
  echo "atominfo @1417,1454,1797,3026,4033,4035"; } > chequeo.in
cpptraj -i chequeo.in > chequeo.log 2>&1 || RC=1
for r in 1 2 3; do
  { echo "parm $S/SYS.prmtop"
    for c in 1 2 3 4 5; do echo "trajin $S/rep$r/md.00$c.nc 1 last 25"; done
    echo "autoimage"
    echo "mask \"(@4033<@3.0)&!@4033&!@H=\" maskout tray_rep$r.dat"
    echo "distance oe1 @4033 :103@OE1 out glu_rep$r.dat"
    echo "distance oe2 @4033 :103@OE2 out glu_rep$r.dat"
    echo "distance og1 @4033 :195@OG1 out glu_rep$r.dat"
    echo "distance wt1_og1 @4035 @3026 out hbwt_rep$r.dat"
    echo "hbond hbwt :258,195 out hbwt_n_rep$r.dat avgout hbwt_avg_rep$r.dat"
    echo "angle a94_96 @1417 @4033 @1454 out ang_rep$r.dat"
    echo "angle a94_119 @1417 @4033 @1797 out ang_rep$r.dat"
    echo "angle a94_wt @1417 @4033 @4035 out ang_rep$r.dat"
    echo "angle a96_119 @1454 @4033 @1797 out ang_rep$r.dat"
    echo "angle a96_wt @1454 @4033 @4035 out ang_rep$r.dat"
    echo "angle a119_wt @1797 @4033 @4035 out ang_rep$r.dat"
    echo "run"; } > tray_rep$r.in
  nice -n 10 cpptraj -i tray_rep$r.in > tray_rep$r.log 2>&1 || RC=1
  grep -qi "error" tray_rep$r.log && RC=1
done
python3 - "$B/1CA2.cif" <<'PY' > resumen_zaff.txt || RC=1
import collections, sys
import numpy as np
import gemmi

st = gemmi.read_structure(sys.argv[1])
st.setup_entities()
mod = st[0]

def at(res, num, name):
    for ch in mod:
        for r in ch:
            if r.name == res and r.seqid.num == num:
                a = r.find_atom(name, "*")
                if a:
                    return a.pos
    raise SystemExit(f"{res}{num}@{name} is not in the cif")

zn = at("ZN", 262, "ZN")
L = {"His94": at("HIS", 94, "NE2"), "His96": at("HIS", 96, "NE2"),
     "His119": at("HIS", 119, "ND1"), "WT1": at("HOH", 263, "O")}
xtal_ang = {}
for k, (a, b) in {"a94_96": ("His94", "His96"), "a94_119": ("His94", "His119"),
                  "a94_wt": ("His94", "WT1"), "a96_119": ("His96", "His119"),
                  "a96_wt": ("His96", "WT1"), "a119_wt": ("His119", "WT1")}.items():
    xtal_ang[k] = np.degrees(gemmi.calculate_angle(L[a], zn, L[b]))
xtal_d = {"Glu106 OE1": zn.dist(at("GLU", 106, "OE1")), "Glu106 OE2": zn.dist(at("GLU", 106, "OE2")),
          "Thr199 OG1": zn.dist(at("THR", 199, "OG1")),
          "WT1 O-Thr199 OG1": L["WT1"].dist(at("THR", 199, "OG1"))}
print(f"# crystal: {sys.argv[1]} (gemmi {gemmi.__version__}), chain with ZN 262, author numbering")

def stats(x):
    return f"{x.mean():.2f} +- {x.std(ddof=1):.2f} [{x.min():.2f}, {x.max():.2f}]"

for r in (1, 2, 3):
    fr = collections.defaultdict(set)
    for l in open(f"tray_rep{r}.dat"):
        p = l.split()
        if not p or p[0].startswith("#"):
            continue
        fr[int(p[0])].add((p[4], p[3], p[2]))  # (Res, ResNum, Atom)
    d = np.loadtxt(f"glu_rep{r}.dat", ndmin=2)
    nfr = len(d)
    counts = collections.Counter()
    nwat, ntot = [], []
    for f in range(1, nfr + 1):
        s = fr.get(f, set())
        counts.update({x for x in s if x[0] != "WAT"})
        nwat.append(sum(1 for x in s if x[0] == "WAT"))
        ntot.append(len(s))
    print(f"\nrep{r}: n = {nfr} frames; waters (WAT) at <= 3.0 A: mean {np.mean(nwat):.2f}, range "
          f"[{min(nwat)}, {max(nwat)}]; heavy neighbours: mean {np.mean(ntot):.2f}, range "
          f"[{min(ntot)}, {max(ntot)}]")
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"   {k[0]}{k[1]} {k[2]} (prmtop): {v}/{nfr} frames")
    for i, n in enumerate(["Glu106 OE1", "Glu106 OE2", "Thr199 OG1"], 1):
        print(f"   Zn-{n}: {stats(d[:, i])} n={nfr} | crystal {xtal_d[n]:.2f}")
    h = np.loadtxt(f"hbwt_rep{r}.dat", ndmin=2)[:, 1]
    print(f"   WT1 O-Thr199 OG1: {stats(h)} n={len(h)}; <= 3.0 A in {np.mean(h <= 3.0):.3f} "
          f"of the frames | crystal {xtal_d['WT1 O-Thr199 OG1']:.2f}")
    for l in open(f"hbwt_avg_rep{r}.dat"):
        if "WT1" in l or l.startswith("#"):
            print("   hbond: " + l.rstrip())
    a = np.loadtxt(f"ang_rep{r}.dat", ndmin=2)
    for i, k in enumerate(["a94_96", "a94_119", "a94_wt", "a96_119", "a96_wt", "a119_wt"], 1):
        print(f"   angle {k}: {stats(a[:, i])} | crystal {xtal_ang[k]:.1f}")
PY
echo "rc=$RC"
