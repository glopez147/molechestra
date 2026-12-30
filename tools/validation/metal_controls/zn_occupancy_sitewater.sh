#!/usr/bin/env bash
# 1CA2 with the site water (s_1CA2_zn_aguasitio, --ntwprt off): what occupies the first shell of the Zn.
# Heavy atoms at <= 3.0 A from the Zn (stride 25 over stride 1 of the .nc -> 500 frames per replica) and
# Zn-OE1/OE2(Glu106) and Zn-OG1(Thr199) distances, like zn_ocupa.sh/zn_glu.sh of s_1CA2_zn_f114.
# prmtop numbering: Zn @4042, Glu106 = :103, Thr199 = :195 (checked below with resinfo).
# CPU, 1 thread. Usage: setsid nohup bash zn_occupancy_sitewater.sh > zn_ocupa_aguasitio.out 2>&1 &
source ~/anaconda3/etc/profile.d/conda.sh; conda activate molechestra
export OMP_NUM_THREADS=1 LC_ALL=C
S="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/md_metales/s_1CA2_zn_aguasitio"
O=$S/analysis/metal/ocupacion; mkdir -p $O; cd $O || { echo "rc=2"; exit 2; }
RC=0
{ echo "parm $S/SYS.prmtop"; echo "resinfo :103,195"; echo "atominfo @4042"; } > chequeo.in
cpptraj -i chequeo.in > chequeo.log 2>&1 || RC=1
for r in 1 2 3; do
  { echo "parm $S/SYS.prmtop"
    for c in 1 2 3 4 5; do echo "trajin $S/rep$r/md.00$c.nc 1 last 25"; done
    echo "autoimage"
    echo "mask \"(@4042<@3.0)&!@4042&!@H=\" maskout tray_rep$r.dat"
    echo "distance oe1 @4042 :103@OE1 out glu_rep$r.dat"
    echo "distance oe2 @4042 :103@OE2 out glu_rep$r.dat"
    echo "distance og1 @4042 :195@OG1 out glu_rep$r.dat"
    echo "run"; } > tray_rep$r.in
  nice -n 10 cpptraj -i tray_rep$r.in > tray_rep$r.log 2>&1 || RC=1
  grep -qi "error" tray_rep$r.log && RC=1
done
python3 - <<'PY' > resumen_ocupacion.txt || RC=1
import collections, numpy as np
for r in (1, 2, 3):
    fr = collections.defaultdict(set)
    for l in open(f"tray_rep{r}.dat"):
        p = l.split()
        if not p or p[0].startswith("#"):
            continue
        fr[int(p[0])].add((p[4], p[3], p[2]))  # (Res, ResNum, Atom)
    nfr = len(np.loadtxt(f"glu_rep{r}.dat", ndmin=2))
    counts = collections.Counter()
    nwat, ntot = [], []
    for f in range(1, nfr + 1):
        s = fr.get(f, set())
        prot = {(a, b, c) for a, b, c in s if a != "WAT"}
        counts.update(prot)
        nwat.append(sum(1 for a, b, c in s if a == "WAT"))
        ntot.append(len(s))
    print(f"rep{r}: n = {nfr} frames; waters at <= 3.0 A: mean {np.mean(nwat):.2f}, range "
          f"[{min(nwat)}, {max(nwat)}]; total heavy neighbours: mean {np.mean(ntot):.2f}, "
          f"range [{min(ntot)}, {max(ntot)}]")
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"   {k[0]}{k[1]} {k[2]} (prmtop): {v}/{nfr} frames")
    d = np.loadtxt(f"glu_rep{r}.dat", ndmin=2)
    for i, n in enumerate(["Glu106 OE1", "Glu106 OE2", "Thr199 OG1"], 1):
        print(f"   Zn-{n}: {d[:, i].mean():.2f} +- {d[:, i].std(ddof=1):.2f} "
              f"[{d[:, i].min():.2f}, {d[:, i].max():.2f}] n={len(d)}")
PY
echo "rc=$RC"
