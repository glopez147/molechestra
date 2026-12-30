#!/usr/bin/env bash
# P7 (NMR): prepares ubiquitin (1UBQ) and GB3 (2OED) with molechestra on the lab server, on CPU
# (taskset, 2 cores). molechestra had no "protein only" mode: it required --smiles and
# validate required 1 ligand. Workaround: build with a filler ligand (ethanol,
# AM1-BCC, cheap docking), remove LIG from complex.pdb and re-enter from
# tleap; validate is run anyway to record that it fails ONLY on the
# ligand count. Project defaults except pH (that of the NMR samples; see
# LEEME) and what the budget fixes (100 ns x 3, HMR, ntwx 2500).
# Launch: (setsid nohup bash prep_nmr.sh > prep_rmn.out 2>&1 < /dev/null &)
set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
set +u; conda activate molechestra; set -u
export PYTHONPATH= OMP_NUM_THREADS=2 LC_ALL=C
R="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/rmn"
cd $R
TS="taskset -c 0,1"
MD="--hmr --prod-ns 100 --chunk-ns 20 --replicas 3 --ntwx 2500 --ntwprt off"
rc_total=0
for pdb in 1UBQ 2OED; do
  [ -s $pdb.cif ] || curl -s -m 60 -o $pdb.cif https://files.rcsb.org/download/$pdb.cif
  [ -s $pdb.pdb ] || curl -s -m 60 -o $pdb.pdb https://files.rcsb.org/download/$pdb.pdb
done

prepare () {  # $1 name  $2 pdb  $3 pH  $4 centre residues
  local S=$R/$1
  echo "[$(date -Is)] $1: assemble with filler ethanol"
  (cd ~/mdprep && $TS python -m molechestra all --no-cofactor --structure $R/$2.cif \
     --chains A --smiles CCO --am1bcc --center-on residues --center-residues "$4" \
     --exhaustiveness 8 --ph $3 $MD --to assemble -o $S) > $R/prep_$1_assemble.log 2>&1
  local rc=$?; echo "  assemble rc=$rc"; [ $rc -ne 0 ] && return $rc
  cp $S/complex.pdb $S/complex_con_LIG.pdb
  # resname in columns 18-20 (HETATM has 6 letters: do not use an offset regex)
  awk '!((/^ATOM/ || /^HETATM/) && substr($0,18,3)=="LIG")' $S/complex_con_LIG.pdb > $S/complex.pdb
  nlig () { awk '(/^ATOM/ || /^HETATM/) && substr($0,18,3)=="LIG"' "$1" | wc -l; }
  echo "  LIG removed: $(nlig $S/complex_con_LIG.pdb) -> $(nlig $S/complex.pdb) atoms"
  [ "$(nlig $S/complex.pdb)" -eq 0 ] && [ "$(nlig $S/complex_con_LIG.pdb)" -gt 0 ] || return 3
  (cd ~/mdprep && $TS python -m molechestra all --from tleap --to tleap --ph $3 $MD -o $S) \
     > $R/prep_$1_tleap.log 2>&1
  rc=$?; echo "  tleap rc=$rc"; [ $rc -ne 0 ] && return $rc
  (cd ~/mdprep && $TS python -m molechestra validate -o $S) > $R/prep_$1_validate.log 2>&1
  echo "  validate rc=$? (expected != 0 only because of 'ligand copies LIG=0'):"
  grep -E "ligand copies|copias de ligando|ERROR|Error" $R/prep_$1_validate.log | head -5 | sed 's/^/    /'
  (cd ~/mdprep && $TS python -m molechestra all --from md-inputs --to md-inputs $MD -o $S) \
     > $R/prep_$1_mdinputs.log 2>&1
  rc=$?; echo "  md-inputs rc=$rc"; [ $rc -ne 0 ] && return $rc
  grep -E "nstlim|dt *=|ntwx|temp0" $S/md.in | tr -s ' ' | head -4 | sed 's/^/    /'
  echo "  atoms: $(grep -A2 '%FLAG POINTERS' $S/SYS.prmtop | tail -1 | awk '{print $1}')"
  return 0
}

prepare s_1UBQ 1UBQ 4.7 "A:8,A:44,A:70" || rc_total=1
prepare s_2OED 2OED 7.4 "A:6,A:42,A:53" || rc_total=1

echo "[$(date -Is)] static controls (parser + phi convention):"
python $R/analyse_nmr.py control --pdb $R/1UBQ.pdb --exp $R/datos/ubq_3j_hnha.tsv --karplus wangbax1996_xray
python $R/analyse_nmr.py control --pdb $R/1UBQ.pdb --exp $R/datos/ubq_3j_hnha.tsv --karplus vogeli2007
python $R/analyse_nmr.py control --pdb $R/2OED.pdb --exp $R/datos/gb3_3j_hnha.tsv --karplus vogeli2007
echo "rc=$rc_total"
