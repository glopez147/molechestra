# F745 review: same input, same seed, twice -> identical outputs?
source ~/anaconda3/etc/profile.d/conda.sh; conda activate molechestra
cd ~/bench_orient_20261216
export PYTHONPATH=$PWD/molechestra NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf "5um1\n4m5b\n7udy\n4fqe\n" | xargs -P 4 -I{} python tools/run_entry.py {} results_repeat --seeds 42
for id in 5um1 4m5b 7udy 4fqe; do
  for f in input_ppm3.pdb memembed_s42/inin_EMBED_ligs.pdb; do
    a=$(grep -E "^(ATOM|HETATM)" results/$id/$f | md5sum | cut -c1-12); b=$(grep -E "^(ATOM|HETATM)" results_repeat/$id/$f | md5sum | cut -c1-12)
    echo "$id $f $a $b $([ "$a" = "$b" ] && echo SAME || echo DIFF)"
  done
done
echo rc=$?
