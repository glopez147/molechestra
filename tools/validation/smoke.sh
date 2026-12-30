#!/usr/bin/env bash
# CPU smoke test with the system's OWN inputs: mini1 -> mini2 ->
# mini3 (with its restraints, -ref = inpcrd) and the first 1000 steps of
# heat.in. It is what run_replicas.sh runs, but with serial pmemd.
# Origin: the 3ZDN_*_loop_m* (2026-10-06) passed validate and died at
# step 0 of heat on the GPU; after mini3 they had VDW 4.4e6 and 1-4 VDW 4.6e7.
# Usage: smoke.sh <system> <output-dir>  ->  <output-dir>/resultado.txt
S=$1; O=$2
mkdir -p "$O"; cd "$O" || exit 1
source ~/amber26/amber.sh 2>/dev/null
P="$S/SYS.prmtop"; C="$S/SYS.inpcrd"
for f in "$P" "$C" "$S/mini1.in" "$S/heat.in"; do
  [ -f "$f" ] || { echo "NO_INPUTS $(basename "$f")" > resultado.txt; exit 0; }
done
final_energy() {  # energy $2 from the FINAL RESULTS block of $1
  grep -A12 "FINAL RESULTS" "$1" | grep -o "$2 *= *[-0-9.E+]*" | head -1 | awk -F= '{gsub(/ /,"",$2); print $2}'
}
prev="$C"
for m in mini1 mini2 mini3; do
  [ -f "$S/$m.in" ] || continue
  pmemd -O -i "$S/$m.in" -p "$P" -c "$prev" -ref "$C" -o $m.out -r $m.rst > $m.log 2>&1
  rc=$?
  if [ $rc -ne 0 ] || ! grep -q "FINAL RESULTS" $m.out; then
    echo "FAILED $m (rc=$rc): $(tail -2 $m.log $m.out 2>/dev/null | tr '\n' ' ' | cut -c1-200)" > resultado.txt; exit 0
  fi
  prev=$m.rst
done
vdw=$(final_energy mini3.out VDWAALS); v14=$(final_energy mini3.out "1-4 VDW"); ep=$(final_energy mini3.out ENERGY)
sed -e 's/IG_PLACEHOLDER/-1/' -e 's/nstlim=[0-9]*/nstlim=1000/' -e 's/ntpr=[0-9]*/ntpr=100/' \
    -e 's/ntwx=[0-9]*/ntwx=0/' "$S/heat.in" > heat.in
pmemd -O -i heat.in -p "$P" -c "$prev" -ref "$C" -o heat.out -r heat.rst > heat.log 2>&1; rh=$?
temp=$(grep "TEMP(K)" heat.out 2>/dev/null | tail -3 | head -1 | grep -o "TEMP(K) = *[0-9.]*" | awk '{print $3}')
if [ $rh -ne 0 ] || ! grep -q "Final Performance Info" heat.out 2>/dev/null || grep -q "\*\*\*\*\*\|NaN" heat.out; then
  status="FAILED_heat(rc=$rh)"
else
  status=OK
fi
# a healthy system ends with 1-4 VDW in the thousands and total VDW in the tens of thousands
python3 -c "import sys; sys.exit(0 if float('${v14:-1e99}')<5e4 and float('${vdw:-1e99}')<5e5 else 1)" 2>/dev/null \
  || status="$status+HIGH_ENERGY"
echo "$status mini3: ENERGY=$ep VDW=$vdw 1-4VDW=$v14 | heat T=$temp" > resultado.txt
