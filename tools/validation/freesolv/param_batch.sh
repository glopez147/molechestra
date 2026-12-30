#!/usr/bin/env bash
# P5 FreeSolv: parameterises each molecule of seleccion.tsv with the molechestra code
# (ligprep: RDKit ETKDGv3 seed 42 + MMFF; param: GAFF2 + charges), just like a ligand.
#   bash param_batch.sh resp   -> RESP HF/6-31G(d) (molechestra default; the GPU station, Psi4 6 threads)
#   bash param_batch.sh abcg2  -> --am1bcc (AM1-BCC/ABCG2, default of the AM1 mode; the lab server)
#   bash param_batch.sh bcc    -> --am1bcc --charge-model bcc (classic AM1-BCC, the FreeSolv one)
# Variables: MOLECHESTRA_REPO (molechestra repo), CONDA_SH, BASE (working folder).
# The parameter library is a PRIVATE one (lib_<level>): it does not touch the shared one.
set -u
LEVEL=${1:?resp|abcg2|bcc}
BASE=${BASE:-$PWD}
MOLECHESTRA_REPO=${MOLECHESTRA_REPO:?path to the molechestra repo}
source ${CONDA_SH:?path to conda.sh}
conda activate molechestra
cd "$BASE" || exit 1
LIB=$BASE/lib_$LEVEL; mkdir -p $LIB sys_$LEVEL
export MOLECHESTRA_PARAMS_DIR=$LIB
case $LEVEL in
  resp)  EXTRA="--resp-cores ${RESP_CORES:-6}" ;;
  abcg2) EXTRA="--am1bcc" ;;
  bcc)   EXTRA="--am1bcc --charge-model bcc" ;;
esac
echo "=== param $LEVEL start $(date -Is) $(hostname) molechestra=$(git -C $MOLECHESTRA_REPO log -1 --format=%h 2>/dev/null)"
failures=0
tail -n +2 seleccion.tsv | while IFS=$'\t' read -r id smi rest; do
  [ -z "$id" ] && continue
  d=sys_$LEVEL/$id
  if [ -s $d/OK ]; then echo "$id already done"; continue; fi
  mkdir -p $d; t0=$(date +%s)
  ( cd $MOLECHESTRA_REPO && python -m molechestra ligprep -o $BASE/$d --smiles "$smi" --resname MOL --params-dir $LIB \
      && python -m molechestra param -o $BASE/$d --smiles "$smi" --resname MOL --params-dir $LIB $EXTRA ) > $d/param.log 2>&1
  rc=$?
  model=$(python - "$d" <<'PY'
import json,sys,pathlib
p=pathlib.Path(sys.argv[1])/"state.json"
try:
    s=json.loads(p.read_text()); print(s.get("meta",{}).get("ligand_charge_model","?"))
except Exception as e: print("?")
PY
)
  echo "$id rc=$rc level=$model t=$(( $(date +%s)-t0 ))s"
  [ $rc -eq 0 ] && echo "$model" > $d/OK
done
echo "=== end $(date -Is)"
echo "rc=0"
