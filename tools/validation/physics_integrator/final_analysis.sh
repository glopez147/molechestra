#!/usr/bin/env bash
# fisica_integrador: final analysis (CPU). cpptraj (molechestra env) on the productions of
# sin_hmr/con_hmr + pv_physics.py (physval env) -> RESUMEN.txt. Can be relaunched by hand.
set -u
W="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/fisica_integrador"
CPPTRAJ=$HOME/anaconda3/envs/molechestra/bin/cpptraj
PY=$HOME/anaconda3/envs/physval/bin/python
export LC_ALL=C OMP_NUM_THREADS=4
mkdir -p $W/analisis && cd $W/analisis || exit 2
RC=0
for s in sin_hmr con_hmr; do
  # frames at 2 ns: ntwx=1000 steps -> 2 ps (dt 2 fs) or 4 ps (dt 4 fs)
  [ $s = sin_hmr ] && f0=1001 || f0=501
  for i in 1 2 3; do
    nc=$W/$s/rep$i/md.nc
    [ -s $nc ] || { echo "missing $nc"; RC=1; continue; }
    cat > ${s}_rep$i.cpptraj <<EOC
parm $W/$s/SYS.prmtop
trajin $nc
reference $W/$s/SYS.inpcrd [ref]
autoimage
rms ref [ref] :1-46@CA out ${s}_rep$i.dat
radgyr :1-46 nomax out ${s}_rep$i.dat
lie :LIG :1-46 out ${s}_rep$i.dat
distance :LIG :1-46 out ${s}_rep$i.dat
run
clear trajin
trajin $nc $f0 last
rms ref [ref] :1-46@CA
atomicfluct :1-46@CA byres out ${s}_rep${i}_rmsf.dat
run
EOC
    $CPPTRAJ -i ${s}_rep$i.cpptraj > ${s}_rep$i.cpptraj.log 2>&1
    if grep -q "Error" ${s}_rep$i.cpptraj.log || [ ! -s ${s}_rep${i}_rmsf.dat ]; then
      echo "cpptraj failed on $s rep$i (${s}_rep$i.cpptraj.log)"; RC=1
    fi
  done
done
$PY -I $W/pv_physics.py analyse --dir $W > pv_analizar.log 2>&1 || RC=1
[ -s $W/RESUMEN.txt ] || RC=1
echo "rc=$RC"; exit $RC
