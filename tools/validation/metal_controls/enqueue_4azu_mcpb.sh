#!/usr/bin/env bash
# Queues the 4AZU MD with MCPB once its QM on the GPU station has finished.
# The GPU station and the lab server cannot see each other: the system is passed through the PC
# (Git Bash), with <gpu-station> and <lab-server> the ssh aliases of each machine:
#   ssh <gpu-station> 'tar -C ~/pruebas_mdprep/metales_20261113 -cf - s_4AZU_cu_mcpb prep_4azu_mcpb.log' \
#     | ssh <lab-server> 'mkdir -p ~/regen_tmp_metales && tar -C ~/regen_tmp_metales -xf -'
#   ssh <lab-server> 'cd $MOLECHESTRA_VALIDATION_BASE/validacion_20261111/md_metales && setsid nohup bash \
#     enqueue_4azu_mcpb.sh > encolar_4azu_mcpb.out 2>&1 < /dev/null &'
# Does: copy to the NTFS, md-inputs with the final path (same recipe as
# s_4AZU_cu), validate, checks that the Cu is called CU and that residues 45/121
# of the prmtop are GLY/MET, and only then leaves P9z_12_4AZU_mcpb.sh in pendientes/.
unset AMBERHOME
source ~/anaconda3/etc/profile.d/conda.sh; conda activate molechestra
BASE="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}"
M=$BASE/validacion_20261111/md_metales
C=$BASE/validacion_20261111/cola_gpu
export PYTHONPATH=$M/src_metales OMP_NUM_THREADS=4 LC_ALL=C
cd $M
T=~/regen_tmp_metales/s_4AZU_cu_mcpb
S=$M/s_4AZU_cu_mcpb
[ -f $T/SYS.prmtop ] || { echo "missing $T/SYS.prmtop (copy it from the GPU station)"; echo "rc=2"; exit 2; }
grep -q "rc=0" $T/../prep_4azu_mcpb.log 2>/dev/null || echo "warning: the GPU station log is not alongside; carrying on with validate"
rm -rf $S; cp -r $T $S 2>/dev/null
taskset -c 0-3 python -m molechestra md-inputs -o $S --hmr --ntwprt auto --chunk-ns 10 \
  --prod-ns 50 --replicas 3 > $M/prep_s_4AZU_cu_mcpb.log 2>&1
r=$?; echo "md-inputs rc=$r"; [ $r -ne 0 ] && { echo "rc=$r"; exit $r; }
taskset -c 0-3 python -m molechestra validate -o $S >> $M/prep_s_4AZU_cu_mcpb.log 2>&1
r=$?; echo "validate rc=$r"; [ $r -ne 0 ] && { echo "rc=$r"; exit $r; }
python - "$S/SYS.prmtop" <<'EOF'
import sys, parmed as pmd
t = pmd.load_file(sys.argv[1])
cu = [a for a in t.atoms if a.name == "CU"]
r45, r121 = t.residues[44], t.residues[120]
print("Cu:", [(a.residue.name, a.residue.idx + 1) for a in cu],
      "| 45:", r45.name, "| 121:", r121.name)
ok = len(cu) == 1 and r45.name == "GLY" and r121.name == "MET"
sys.exit(0 if ok else 3)
EOF
r=$?; echo "mask check rc=$r"; [ $r -ne 0 ] && { echo "rc=$r"; exit $r; }
cp $M/P9z_12_4AZU_mcpb.sh $C/pendientes/ && echo "queued: $C/pendientes/P9z_12_4AZU_mcpb.sh"
echo "rc=0"
