#!/usr/bin/env bash
# fisica_integrador (c): GPU, P1 queue. Needs a/b finished (rep1/md.rst of each system).
#  1. NVE 100 ps from the equilibrated state (rep1/md.rst, 20.6 ns of NPT):
#     no HMR dt 0.5/1/2 fs, with HMR dt 1/2/4 fs (SPFP) + DPFP control without HMR 2 fs.
#  2. Ensemble (physical_validation): NVT at T1=300 K and T2 (estimated) without and with HMR;
#     NPT (MC, 1 bar) at T1 and T2 without HMR. 10 ns each; the analysis discards the first ns.
#  3. final_analysis.sh -> RESUMEN.txt
# The .in files come from the md.in written by molechestra (same cut, SHAKE, ewald, gamma_ln,
# barostat); only ntb/ntp/ntt/dt/nstlim/temp0/ntpr change, and each substitution is checked.
# The md.in title is "Produccion..." in runs before the translation and "Production..." after.
set -u
W="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/fisica_integrador"
PY=$HOME/anaconda3/envs/physval/bin/python
unset CONDA_PREFIX
set +u; source $HOME/amber26/amber.sh; set -u || { echo "rc=2"; exit 2; }
cd $W || { echo "rc=2"; exit 2; }
RC=0
for s in sin_hmr con_hmr; do
  [ -s $s/rep1/md.rst ] || { echo "missing $s/rep1/md.rst (jobs a/b)"; echo "rc=3"; exit 3; }
done
mkdir -p nve ens

# sub <file> <regex> <replacement>: substitutes and aborts if the pattern was not there
sub() { grep -qE -- "$2" "$1" || { echo "pattern '$2' absent from $1"; exit 4; }; sed -i -E "s/$2/$3/" "$1"; }
run_md() {  # run_md <engine> <tag> <system> <coords>  (in the cwd)
  local eng=$1 t=$2 s=$3 c=$4
  echo "[$(date -Is)] $eng $t"
  $eng -O -i $t.in -o $t.out -p $W/$s/SYS.prmtop -c $c -r $t.rst -inf $t.mdinfo
  local r=$?
  grep -q "Final Performance Info" $t.out 2>/dev/null || r=${r:-0}; [ $r -eq 0 ] || { echo "  $t rc=$r"; RC=1; }
  return $r
}

# ---------------------------------------------------------------- 1. NVE ---
cd $W/nve
nve_in() {  # nve_in <system> <dt_ps> <tag>; 100 ps, energy every 0.04 ps
  local s=$1 dt=$2 t=$3
  local n=$(awk -v d=$dt 'BEGIN{printf "%d", 100/d + 0.5}') p=$(awk -v d=$dt 'BEGIN{printf "%d", 0.04/d + 0.5}')
  cp $W/$s/md.in $t.in
  sub $t.in "ntb=2, ntp=1, barostat=2, mcbarint=100," "ntb=1, ntp=0,"
  sub $t.in "ntt=3, gamma_ln=2.0," "ntt=0,"
  sub $t.in "dt=0\.00[24]," "dt=$dt,"
  sub $t.in "nstlim=[0-9]+," "nstlim=$n,"
  sub $t.in "ntpr=1000, ntwr=1000, ntwx=1000, ntwe=1000," "ntpr=$p, ntwr=$n, ntwx=0, ntwe=0,"
  sub $t.in "IG_PLACEHOLDER" "4242"
  sub $t.in "^Produc(cion|tion).*" "NVE $s dt=$dt ps, 100 ps (integrator validation)"
}
for pair in sin_hmr:0.0005 sin_hmr:0.001 sin_hmr:0.002 con_hmr:0.001 con_hmr:0.002 con_hmr:0.004; do
  s=${pair%%:*}; dt=${pair#*:}; t=nve_${s}_${dt}
  [ -f $t.done ] && continue
  nve_in $s $dt $t && run_md pmemd.cuda $t $s $W/$s/rep1/md.rst && touch $t.done
done
t=nve_sin_hmr_0.002_DPFP
if [ ! -f $t.done ]; then
  nve_in sin_hmr 0.002 $t && run_md pmemd.cuda_DPFP $t sin_hmr $W/sin_hmr/rep1/md.rst && touch $t.done
fi

# ------------------------------------------------------------- 2. ensemble ---
cd $W/ens
ens_in() {  # ens_in <system> <NVT|NPT> <T> <ig> <tag>; 10 ns, energy every 1 ps
  local s=$1 e=$2 T=$3 ig=$4 t=$5 dt n p
  dt=$(grep -oE "dt=0\.00[24]" $W/$s/md.in | cut -d= -f2)
  n=$(awk -v d=$dt 'BEGIN{printf "%d", 10000/d + 0.5}'); p=$(awk -v d=$dt 'BEGIN{printf "%d", 1/d + 0.5}')
  cp $W/$s/md.in $t.in
  [ $e = NVT ] && sub $t.in "ntb=2, ntp=1, barostat=2, mcbarint=100," "ntb=1, ntp=0,"
  sub $t.in "temp0=300\.0," "temp0=$T,"
  sub $t.in "nstlim=[0-9]+," "nstlim=$n,"
  sub $t.in "ntpr=1000, ntwr=1000, ntwx=1000, ntwe=1000," "ntpr=$p, ntwr=$n, ntwx=0, ntwe=0,"
  sub $t.in "IG_PLACEHOLDER" "$ig"
  sub $t.in "^Produc(cion|tion).*" "$e $s T=$T K, 10 ns (ensemble validation)"
}
pair_T() {  # pair_T <system> <NVT|NPT>: runs T1=300, estimates T2 with physical_validation, runs T2
  local s=$1 e=$2 t1=ens_${1}_${2}_T1 t2=ens_${1}_${2}_T2 T2
  if [ ! -f $t1.done ]; then
    ens_in $s $e 300.0 7101 $t1 && run_md pmemd.cuda $t1 $s $W/$s/rep1/md.rst && touch $t1.done || return 1
  fi
  if [ ! -s $t2.T ]; then
    $PY $W/pv_physics.py estimate --ens $e --mdout $t1.out --discard-ps 1000 > $t2.T.log 2>&1 \
      && tail -1 $t2.T.log | grep -E "^T2=" | cut -d= -f2 > $t2.T
    [ -s $t2.T ] || { echo "  could not estimate T2 ($t2.T.log)"; RC=1; return 1; }
  fi
  T2=$(cat $t2.T)
  if [ ! -f $t2.done ]; then
    ens_in $s $e $T2 7202 $t2 && run_md pmemd.cuda $t2 $s $W/$s/rep1/md.rst && touch $t2.done
  fi
}
pair_T sin_hmr NVT
pair_T con_hmr NVT
pair_T sin_hmr NPT

# ------------------------------------------------------------- 3. analysis ---
cd $W
bash $W/final_analysis.sh > analisis_final.out 2>&1 || RC=1
echo "rc=$RC"; exit $RC
