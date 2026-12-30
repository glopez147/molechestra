#!/bin/bash
# F568 campaign on the GPU station (ANALISIS F568): per-leaflet lipid counts by equal leaflet
# areas (SA) for 1AFO in POPC:CHL1//POPC:POPE:POPS, Lipid21.
#   1. A_p: protein cross-section per leaflet on the existing sys_lo12n200 trajectory.
#   2. md inputs from molechestra (same protocol as the asymmetric system) for 3 replicas,
#      100 ns bilayer eq stage + 100 ns production (Dickson et al. 2022, Lipid21:
#      100 ns equilibration; doi 10.1021/acs.jctc.1c01217).
#   3. two protein-free symmetric bilayers (one per leaflet composition), packed with
#      the same packmol-memgen options and tleap script as molechestra, 3 replicas each.
#   4. area per molecule of each composition -> upper-leaflet count (sa_counts.py).
#   5. the SA system with molechestra (--membrane-count), 3 replicas, run + analyze + A_p.
# Usage (detached): setsid nohup bash chain_gpustation.sh > chain.log 2>&1 < /dev/null &
# The log ends in rc=.
set -u
B=$HOME/f568
SRC=$HOME/e2e_membeq/sys_lo12n200
CIF=$HOME/e2e_membeq/1afo.cif
T=$B/code/tools/f568
MEMB="POPC:CHL1//POPC:POPE:POPS"
# packmol-memgen packs the FIRST '//' group at z < 0 (F526): POPC:CHL1 is the z < 0
# leaflet (adjusted by SA), POPC:POPE:POPS the z > 0 one (kept as packed).
LOW_COUNTS="59:30:30"      # FIXED leaflet (second group, z > 0) of sys_lo12n200
UP_RATIO="4:1"             # ratio of the ADJUSTED leaflet (first group, z < 0)
RUNFLAGS="--replicas 3 --prod-ns 100 --chunk-ns 25 --membrane-eq-ns 100 --ntwx 5000"
DISTXY=64                  # symmetric patch side (A): ~64 lipids per leaflet, Dickson 2022 size

source ~/miniconda3/etc/profile.d/conda.sh
conda activate molechestra
source ~/amber26/amber.sh
export PYTHONPATH=$B/code
export OMP_NUM_THREADS=4
step() { echo; echo "=== $* ($(date '+%F %T'))"; }
fail() { echo "FAILED: $1"; echo "rc=$2"; exit "$2"; }
cd "$B" || fail "no $B" 2
echo "code: $(cat $B/code/.git_head 2>/dev/null)"

# ------------------------------------------------------------------ 1. A_p (short)
step "1. protein cross-section on sys_lo12n200 (eq6 + 2 ns)"
TR=$(ls $SRC/rep1/eq6.nc $SRC/rep1/eq6.t[0-9][0-9].nc $SRC/rep1/md.nc 2>/dev/null)
if [ -s $B/ap_short.json ]; then
  echo "reusing $B/ap_short.json (P31 planes, 865c72d)"; cat $B/ap_short.json | head -c 400; echo
else
  python3 $T/protein_area.py $SRC/SYS.prmtop $B/ap_short $TR || fail "protein_area" 3
fi

# ------------------------------------------------------------------ 2. md inputs
step "2. md inputs (molechestra, same protocol), template work dir"
rm -rf $B/tpl && mkdir -p $B/tpl
( cd $SRC && cp -p SYS.prmtop SYS.inpcrd state.json *.pdb *.json packmol.inp $B/tpl/ ) \
  || fail "copy template" 4
python3 -m molechestra all --from md-inputs -o $B/tpl --structure $CIF --chains A,B \
  --no-cofactor --no-ligand --membrane $MEMB --membrane-ratio 4:1//2:1:1 \
  --membrane-lip-offset 1.2 $RUNFLAGS || fail "md-inputs" 5
grep -H "nstlim\|ntwx" $B/tpl/eq6.in $B/tpl/md.in

# protein-free inputs: the restraints of heat/eq1-4 hold the SOLUTE (the protein,
# mask '!:WAT,<ions>,<lipids>'); without protein there is nothing to hold -> ntr=0.
rm -rf $B/sym_inputs && mkdir -p $B/sym_inputs
cp $B/tpl/*.in $B/tpl/run_replicas.sh $B/sym_inputs/
python3 - "$B/sym_inputs" <<'PY' || fail "patch inputs" 6
import re, sys
from pathlib import Path
d = Path(sys.argv[1])
for f in sorted(d.glob("*.in")):
    if f.name.startswith("mini") or f.name.startswith("md"):
        continue
    t = f.read_text()
    t2 = re.sub(r"\s*restraintmask='[^']*',\s*restraint_wt=[0-9.]+,", "", t)
    t2 = t2.replace("ntr=1,", "ntr=0,")
    if "restraintmask" in t2 or "ntr=1" in t2:
        sys.exit(f"{f.name}: restraint left")
    f.write_text(t2)
    print(f"{f.name}: positional restraints removed" if t2 != t else f"{f.name}: unchanged")
rr = d / "run_replicas.sh"
s = rr.read_text()
s = re.sub(r'^IN_DIR="[^"]*"', f'IN_DIR="{d}"', s, flags=re.M)
rr.write_text(s)
PY
sed -i "s#^MOLECHESTRA_ROOT=\"[^\"]*\"#MOLECHESTRA_ROOT=\"$B/code\"#" $B/sym_inputs/run_replicas.sh
grep -n "^IN_DIR\|^MOLECHESTRA_ROOT\|^NREP\|^NCHUNK\|^EQ_STAGES" $B/sym_inputs/run_replicas.sh

# ------------------------------------------------------------------ 3. symmetric bilayers
build_sym() {  # $1 name  $2 lipids  $3 ratio  $4 water layer (A, --dist_wat)  $5 cation
  # F569: packmol-memgen only NEUTRALISES (no --salt); the 150 mM pairs go on top with
  # molechestra's own rule (s09_tleap.membrane_salt: N = round(0.150 * waters / 55.5) pairs
  # on waters chosen with SALT_SEED), as in every molechestra system.
  # Cation K+ = control with the K+ of Aqvist (frcmod.ionsff99_tip3p of AmberTools 26,
  # "Aqvist JPC 1990,94,8021 (adapted)"), the ion Lipid21 used for anionic bilayers
  # (Dickson et al. 2022); only the K+ lines are taken, so Cl- stays Joung-Cheatham and
  # the control changes ONE thing.
  local n=$1 d=$B/sym_$1 cat=$5
  # a bilayer already built with F569 salt and checked (net charge 0) is reused
  if [ -s $d/SYS.prmtop ] && [ -s $d/salt_placement.json ] \
     && grep -q "Total unperturbed charge: *-\?0\.000000" $d/tleap.log 2>/dev/null; then
    echo "reusing $d (SYS.prmtop, F569 salt, net charge 0)"; rm -rf $d/rep*; return 0
  fi
  rm -rf $d && mkdir -p $d && cd $d || return 1
  local base="--lipids $2 --ratio $3 --distxy_fix $DISTXY --dist_wat $4 --output bilayer.pdb --fflip lipid21 --ffwat tip3p --overwrite --noprogress --salt_c $cat --salt_a Cl- --nloop 200 --nloop_all 1000"
  local off=""
  for try in 1 2; do
    echo "packmol-memgen $base $off" | tee packmol_cmd.txt
    packmol-memgen $base $off > packmol-memgen.log 2>&1 || { echo "packmol-memgen rc!=0"; return 1; }
    if python3 -c "from pathlib import Path; from molechestra import membrane; print(membrane.check_packing(Path('bilayer.pdb'), Path('packmol.log'), nloop=200))"; then
      break
    fi
    [ $try = 2 ] && { echo "packing still overlaps with $off"; return 1; }
    off="--lip_offset 1.2"   # F565 advice
  done
  python3 - "$cat" <<'PY' || return 1
import json, sys
from pathlib import Path
from molechestra.s09_tleap import membrane_salt, SALT_SEED
cat = sys.argv[1]
info = membrane_salt(Path("bilayer.pdb"), Path("bilayer_salt.pdb"), 150.0, cat, "Cl-", SALT_SEED)
heads, prev = 0, None
for l in open("bilayer.pdb"):
    if l.startswith(("ATOM", "HETATM")) and l[17:20].strip() in ("PC", "PE", "PS", "CHL"):
        if l[17:27] != prev:
            heads += 1
        prev = l[17:27]
    elif l.startswith("TER"):
        prev = None
info["lipids"] = heads
info["waters_per_lipid"] = round(info["n_waters"] / heads, 1)
Path("salt_placement.json").write_text(json.dumps(info, indent=1))
print(f"lipids {heads}, waters {info['n_waters']} ({info['waters_per_lipid']} per lipid), "
      f"{info['pairs']} {cat}/Cl- pairs on top of the counterions, seed {SALT_SEED}")
PY
  local kmod=""
  if [ "$cat" = "K+" ]; then
    local src=$AMBERHOME/dat/leap/parm/frcmod.ionsff99_tip3p
    [ -s $src ] || { echo "no $src"; return 1; }
    { echo "K+ of Aqvist, lines copied from $(basename $src) (F568 control)"
      echo "MASS"; grep -E "^K\+ " $src; echo; echo "NONBON"; grep -E "^ +K\+ " $src; echo; } > frcmod.k_aqvist
    cat frcmod.k_aqvist
    [ "$(grep -c 'K+' frcmod.k_aqvist)" = 3 ] || { echo "K+ lines not found in $src"; return 1; }
    kmod="loadamberparams frcmod.k_aqvist"
  fi
  tleap -f - > tleap.log 2>&1 <<EOF
source leaprc.protein.ff14SB
source leaprc.water.tip3p
source leaprc.gaff2
source leaprc.lipid21
loadamberparams frcmod.ionsjc_tip3p
$kmod
mol = loadpdb bilayer_salt.pdb
check mol
charge mol
setBox mol vdw
savepdb mol solv.pdb
saveamberparm mol SYS.prmtop SYS.inpcrd
quit
EOF
  [ -s SYS.prmtop ] || { echo "tleap wrote no prmtop"; return 1; }
  # the net charge must be 0 (packmol-memgen neutralises; revisor-cientifico 2026-12-08)
  python3 - <<'PY' || return 1
import re, sys
q = re.findall(r"Total unperturbed charge:\s*(-?[0-9.]+)", open("tleap.log").read())
print("net charge", q[-1] if q else None)
sys.exit(0 if q and abs(float(q[-1])) < 0.01 else 1)
PY
  if [ "$cat" = "K+" ]; then
    # the prmtop must carry Aqvist's K+ (R*=2.658), not Joung-Cheatham's
    python3 - <<'PY' || return 1
import parmed, sys
s = parmed.load_file("SYS.prmtop")
k = {round(a.rmin, 3) for a in s.atoms if a.residue.name == "K+"}
print("K+ rmin in prmtop", k)
sys.exit(0 if k == {2.658} else 1)
PY
  fi
  # same check as molechestra after tleap: minimum image in the prmtop box (F528)
  python3 - <<'PY' || return 1
from pathlib import Path
from molechestra import membrane
box = [float(x) for x in Path("SYS.inpcrd").read_text().splitlines()[-1].split()[:3]]
print("box", box, membrane.check_packing(Path("bilayer.pdb"), Path("packmol.log"), nloop=200, box=box))
PY
  cd $B
}
# Water layer: ~46 waters per lipid in every bilayer, like sys_lo12n200 (project decision,
# 2026-12-08). packmol-memgen fills the water from the membrane surface to the box edge,
# so the waters scale with --dist_wat. Measured packings (2026-12-08): POPC:CHL1 at
# 17.5 A -> 34 waters/lipid; POPC:POPE:POPS at 45 A -> 96 waters/lipid. Scaled:
# 17.5 x 46/34 = 23.7 A and 45 x 46/96 = 21.6 A. The real number is in
# salt_placement.json and is reported.
step "3a. build symmetric POPC:CHL1 4:1 (Na+)"
build_sym pcchl POPC:CHL1 4:1 23.7 Na+ || fail "build pcchl" 7
step "3b. build symmetric POPC:POPE:POPS 2:1:1 (Na+)"
build_sym pcpeps POPC:POPE:POPS 2:1:1 21.6 Na+ || fail "build pcpeps" 8
step "3b'. build symmetric POPC:POPE:POPS 2:1:1 (K+ Aqvist control)"
build_sym pcpeps_k POPC:POPE:POPS 2:1:1 21.6 K+ || fail "build pcpeps_k" 8
grep -H waters_per_lipid $B/sym_*/salt_placement.json

step "3c. MD of the three symmetric bilayers (pmemd.cuda, concurrently)"
PIDS=""
for n in pcchl pcpeps pcpeps_k; do
  ( bash $B/sym_inputs/run_replicas.sh $B/sym_$n > $B/run_$n.log 2>&1; echo "rc=$?" >> $B/run_$n.log ) &
  PIDS="$PIDS $!"
done
wait $PIDS
for n in pcchl pcpeps pcpeps_k; do
  tail -n 2 $B/run_$n.log
  grep -q "^rc=0" $B/run_$n.log || fail "MD $n" 9
done

# ------------------------------------------------------------------ 4. SA counts
step "4. area per molecule and SA counts"
python3 $T/symmetric_apl.py $B/sym_pcchl eq6 $B/apl_pcchl.json || fail "apl pcchl" 11
python3 $T/symmetric_apl.py $B/sym_pcpeps eq6 $B/apl_pcpeps.json || fail "apl pcpeps" 12
python3 $T/symmetric_apl.py $B/sym_pcpeps_k eq6 $B/apl_pcpeps_k.json || fail "apl pcpeps_k" 12
python3 $T/sa_counts.py $B/apl_pcchl.json $B/apl_pcpeps.json $B/ap_short.json \
  $LOW_COUNTS $UP_RATIO $B/counts.json || fail "sa_counts" 13
CNT=$(python3 -c "import json; print(json.load(open('$B/counts.json'))['membrane_count'])")
echo "membrane-count: $CNT"

# ------------------------------------------------------------------ 5. SA system
step "5a. packmol-memgen --lipnum (F396): numpy import"
M=$(python3 -c "import packmol_memgen, os; print(os.path.join(os.path.dirname(packmol_memgen.__file__), 'main.py'))")
OK=$(python3 -c "from molechestra.membrane import lipnum_supported; print(lipnum_supported()[0])")
if [ "$OK" != "True" ]; then
  echo "before: $(md5sum $M)"
  sed -i '0,/^import math$/s//import math\nimport numpy as np  # F396 way out (b), F568 campaign/' $M
  echo "after:  $(md5sum $M)"
  OK=$(python3 -c "from molechestra.membrane import lipnum_supported; print(lipnum_supported()[0])")
  [ "$OK" = "True" ] || fail "lipnum still unsupported" 14
fi

step "5b. SA system: molechestra all ($CNT)"
SA=$B/sys_sa
python3 -m molechestra all -o $SA --structure $CIF --chains A,B --no-cofactor --no-ligand \
  --membrane $MEMB --membrane-count $CNT --membrane-nloop 200 $RUNFLAGS
rc=$?
if [ $rc -ne 0 ]; then
  echo "rc=$rc without offset; retrying with --membrane-lip-offset 1.2 (F565 advice)"
  SA=$B/sys_sa_lo12
  python3 -m molechestra all -o $SA --structure $CIF --chains A,B --no-cofactor --no-ligand \
    --membrane $MEMB --membrane-count $CNT --membrane-nloop 200 --membrane-lip-offset 1.2 \
    $RUNFLAGS || fail "molechestra all SA" 15
fi
step "5c. SA system: MD (3 replicas)"
python3 -m molechestra run -o $SA --systems $SA --engine pmemd.cuda || fail "run SA" 16
step "5d. SA system: analyze + A_p per replica"
python3 -m molechestra analyze -o $SA || fail "analyze SA" 17
for r in $SA/rep*; do
  python3 $T/protein_area.py $SA/SYS.prmtop $B/ap_sa_$(basename $r) $(ls $r/md.[0-9][0-9][0-9].nc) \
    || fail "protein_area $(basename $r)" 18
done
step "done"
echo "rc=0"
