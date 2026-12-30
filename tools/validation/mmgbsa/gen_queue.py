"""Generates the self-contained .sh jobs of the lab server GPU queue for P6.

Two jobs of 6 complexes (P6_p38_1.sh, P6_p38_2.sh) so that an outage does not
take all 12 and so that the first batch can be analysed sooner. Each one runs
`run_replicas.sh` of each system (5 replicas x 2 ns, HMR, pmemd.cuda) and is
resumable: mini and each replica are skipped if already done. The last one
triggers the detached CPU analysis.

Usage: gen_queue.py set/lista.tsv
"""
import os
import sys

HEADER = '''#!/usr/bin/env bash
# ==========================================================================
# P6 (%(k)d/%(ktot)d) - MD of the p38alpha + ligand complexes for the MM/GBSA
# ranking (PROJECT sec. 14.3). 5 independent replicas x 2 ns per complex
# (Genheden & Ryde, doi:10.1517/17460441.2015.1032936: many short independent
# simulations instead of one long one), HMR -> dt 4 fs, pmemd.cuda.
# Prepared by prep_p38.sh; inputs from 'molechestra md-inputs'.
# RESUMABLE: mini3.rst and every segment already done are skipped.
# Run by the single queue: $MOLECHESTRA_VALIDATION_BASE/validacion_20261111/cola_gpu/cola_gpu.sh
# ==========================================================================
set -uo pipefail
unset AMBERHOME PYTHONPATH
source ~/anaconda3/etc/profile.d/conda.sh
conda activate molechestra
source ~/amber26/amber.sh
export OMP_NUM_THREADS=4 LC_ALL=C
BASE="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/mmgbsa"
ST=$BASE/md_p38_%(k)d.status
cd $BASE || exit 2
say () { echo "[$(date -Is)] $*" | tee -a "$ST"; }
say "starting batch %(k)d/%(ktot)d. engine: $(command -v pmemd.cuda) | mini1: $(command -v pmemd)"

SIS=(%(sis)s)
rc_total=0
T0=$(date +%%s)
for i in "${!SIS[@]}"; do
  s=${SIS[$i]}
  S=$BASE/sys/$s
  if [ ! -f "$S/run_replicas.sh" ]; then
    say "($((i + 1))/${#SIS[@]}) $s NO run_replicas.sh -> skipped"
    rc_total=1
    continue
  fi
  t0=$(date +%%s)
  say "($((i + 1))/${#SIS[@]}) starting $s"
  CLEAN=0 bash "$S/run_replicas.sh" "$S" >> $BASE/md_p38_%(k)d.log 2>&1
  rc=$?
  say "($((i + 1))/${#SIS[@]}) $s rc=$rc in $(( ($(date +%%s) - t0) / 60 )) min"
  [ $rc -ne 0 ] && rc_total=$rc
  if [ -f "$S/rep5/md.out" ]; then
    say "   $s rep5: $(grep -h 'ns/day' $S/rep5/md.out | tail -1 | tr -s ' ')"
  fi
done
say "END batch %(k)d: rc_total=$rc_total, $(( ($(date +%%s) - T0) / 60 )) min"
'''

ANALYSIS_TAIL = '''
# The analysis (MM/GBSA on CPU + RESUMEN.txt) goes DETACHED so the GPU queue
# does not wait for sander. It takes every complex that is ready.
say "launching the detached CPU analysis"
(setsid nohup bash $BASE/analyse.sh > $BASE/analizar.out 2>&1 < /dev/null &)
'''

FOOTER = '''
rc=$rc_total
exit $rc
'''


def main():
    listing = sys.argv[1]
    names = []
    with open(listing) as f:
        f.readline()
        for ln in f:
            names.append(ln.split("\t")[0])
    batches = [names[:6], names[6:]]
    os.makedirs("cola", exist_ok=True)
    for k, batch in enumerate(batches, 1):
        body = HEADER % {"k": k, "ktot": len(batches),
                        "sis": " ".join(batch)}
        if k == len(batches):
            body += ANALYSIS_TAIL
        body += FOOTER
        p = "cola/P6_p38_%d.sh" % k
        open(p, "w", newline="\n").write(body)
        print("wrote %s with %d systems: %s" % (p, len(batch),
                                                  ", ".join(batch)))


if __name__ == "__main__":
    main()
