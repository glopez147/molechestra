#!/usr/bin/env bash
# fisica_integrador P9 (GPU, lab server queue; < 1 h at the P1 throughput): settles the reading of P1.
# Questions (see PROJECT §14.3, P1):
#  A. The exponent of the Etot fluctuation vs dt comes out < 2 (0.65 without HMR) because of a floor
#     that does not depend on dt (~0.35 kcal/mol). If the floor is SHAKE/precision/cutoff, tightening
#     those tolerances should bring the exponent over 0.5-1-2 fs close to 2 (Merz & Shirts 2018,
#     integrator.convergence).
#     One factor at a time (scientific review of 2026-11-13), without HMR, 0.5/1/2 fs:
#       A0 DPFP (default tol) ; A1 DPFP + tol=1e-7 (SHAKE) ; A2 A1 + dsum_tol=1e-7 ;
#       A3 A1 + fswitch=7.0 (soft vdW) ; A4 A1 + nscm=0.
#     These variants change the Hamiltonian on purpose: they only serve the integrator test.
#     H: with HMR, DPFP + tol=1e-7 at 1 and 2 fs, to see whether the -51/-56 kcal/mol/ns drift of P1
#     (almost independent of dt and only with HMR) comes from SHAKE/precision.
#  B. With HMR at 4 fs the mean EPtot rises +291 kcal/mol over no HMR at 2 fs (equivalent to ~+7 K
#     with the dEP/dT slope of the T1/T2 runs) and NVE at 1-2 fs from that state gives 306-308 K.
#     Separate HMR from dt: NVT 300 K 10 ns with HMR at 2 fs, without HMR at 1 fs (reference dt) and,
#     if pmemd.cuda accepts it, HMR at 4 fs with ischeme=1 ("middle" Langevin scheme).
# Same system, same molechestra md.in and same sub() function as P1_physics_c (checked substitution).
# The md.in title is "Produccion..." in runs before the translation and "Production..." after.
set -u
W="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/fisica_integrador"
PY=$HOME/anaconda3/envs/molechestra/bin/python
unset CONDA_PREFIX
set +u; source $HOME/amber26/amber.sh; set -u || { echo "rc=2"; exit 2; }
for s in sin_hmr con_hmr; do
  [ -s $W/$s/rep1/md.rst ] || { echo "missing $W/$s/rep1/md.rst"; echo "rc=3"; exit 3; }
done
mkdir -p $W/p9 && cd $W/p9 || { echo "rc=2"; exit 2; }
RC=0
# sub fails only that run (return), not the whole queue
sub() { grep -qE -- "$2" "$1" || { echo "pattern '$2' absent from $1"; RC=1; return 1; }; sed -i -E "s/$2/$3/" "$1"; }
run_md() {  # run_md <engine> <tag> <system>
  local eng=$1 t=$2 s=$3
  echo "[$(date -Is)] $eng $t"
  $eng -O -i $t.in -o $t.out -p $W/$s/SYS.prmtop -c $W/$s/rep1/md.rst -r $t.rst -inf $t.mdinfo
  local r=$?
  grep -q "Final Performance Info" $t.out 2>/dev/null || { [ $r -eq 0 ] && r=1; }
  [ $r -eq 0 ] || { echo "  $t rc=$r"; RC=1; }
  return $r
}

# ------------------------------------------------- A. NVE with tightened tolerances ---
nve_in() {  # nve_in <system> <dt_ps> <tag> <variant A0..A4|H>; 100 ps, energy every 0.04 ps
  local s=$1 dt=$2 t=$3 v=$4
  local n=$(awk -v d=$dt 'BEGIN{printf "%d", 100/d + 0.5}') p=$(awk -v d=$dt 'BEGIN{printf "%d", 0.04/d + 0.5}')
  cp $W/$s/md.in $t.in
  sub $t.in "ntb=2, ntp=1, barostat=2, mcbarint=100," "ntb=1, ntp=0," || return 1
  sub $t.in "ntt=3, gamma_ln=2.0," "ntt=0," || return 1
  sub $t.in "dt=0\.00[24]," "dt=$dt," || return 1
  sub $t.in "nstlim=[0-9]+," "nstlim=$n," || return 1
  sub $t.in "ntpr=1000, ntwr=1000, ntwx=1000, ntwe=1000," "ntpr=$p, ntwr=$n, ntwx=0, ntwe=0," || return 1
  sub $t.in "IG_PLACEHOLDER" "4242" || return 1
  sub $t.in "^Produc(cion|tion).*" "P9 NVE $s dt=$dt ps $v, 100 ps" || return 1
  [ $v = A0 ] && return 0
  sub $t.in "ntb=1, ntp=0," "ntb=1, ntp=0, tol=0.0000001," || return 1
  case $v in
    A2) sub $t.in "ew_type=0," "ew_type=0, dsum_tol=0.0000001," || return 1 ;;
    A3) sub $t.in "cut=9\.0," "cut=9.0, fswitch=7.0," || return 1 ;;
    A4) sub $t.in "nscm=[0-9]+," "nscm=0," || return 1 ;;
  esac
  return 0
}
for v in A0 A1 A2 A3 A4; do
  for dt in 0.0005 0.001 0.002; do
    t=nve_${v}_${dt}
    [ -f $t.done ] && continue
    nve_in sin_hmr $dt $t $v && run_md pmemd.cuda_DPFP $t sin_hmr && touch $t.done
  done
done
for dt in 0.001 0.002; do
  t=nve_H_${dt}
  [ -f $t.done ] && continue
  nve_in con_hmr $dt $t H && run_md pmemd.cuda_DPFP $t con_hmr && touch $t.done
done
# the SHAKE tolerance pmemd says it used (it may print it with few digits)
grep -H -m1 -E "tol *=" nve_A1_0.001.out nve_H_0.001.out > tol_impresa.txt 2>/dev/null

# ------------------------------------------------------- B. HMR vs dt (NVT 300 K) ---
nvt_in() {  # nvt_in <system> <dt_ps> <tag> [ischeme]; 10 ns, energy every 1 ps
  local s=$1 dt=$2 t=$3 sch=${4:-}
  local n=$(awk -v d=$dt 'BEGIN{printf "%d", 10000/d + 0.5}') p=$(awk -v d=$dt 'BEGIN{printf "%d", 1/d + 0.5}')
  cp $W/$s/md.in $t.in
  sub $t.in "ntb=2, ntp=1, barostat=2, mcbarint=100," "ntb=1, ntp=0," || return 1
  sub $t.in "dt=0\.00[24]," "dt=$dt," || return 1
  sub $t.in "nstlim=[0-9]+," "nstlim=$n," || return 1
  sub $t.in "ntpr=1000, ntwr=1000, ntwx=1000, ntwe=1000," "ntpr=$p, ntwr=$n, ntwx=0, ntwe=0," || return 1
  sub $t.in "IG_PLACEHOLDER" "7101" || return 1
  sub $t.in "^Produc(cion|tion).*" "P9 NVT $s dt=$dt ps T=300 K, 10 ns ${sch:+ischeme=$sch}" || return 1
  if [ -n "$sch" ]; then sub $t.in "gamma_ln=2\.0," "gamma_ln=2.0, ischeme=$sch," || return 1; fi
  return 0
}
for pair in con_hmr:0.002: sin_hmr:0.001: con_hmr:0.004:1; do
  IFS=: read s dt sch <<< "$pair"
  t=nvt_${s}_${dt}${sch:+_ischeme$sch}
  [ -f $t.done ] && continue
  nvt_in $s $dt $t $sch && run_md pmemd.cuda $t $s && touch $t.done
done

# ------------------------------------------------------------------ analysis ---
$PY -I $W/p9_analysis.py --dir $W > $W/p9/p9_analisis.log 2>&1 || RC=1
[ -s $W/RESUMEN_P9.txt ] || RC=1
echo "rc=$RC"; exit $RC
