#!/usr/bin/env bash
# Reproducible check of F135 in batch_cpu.sh, without GROMACS: fake base in /tmp with 5 molecules and
# a toy fe_molecule.sh. Case A: everything fails -> stops after 3 failures and exits with rc!=0.
# Case B: everything works -> rc=0. Run on the lab server (needs the fesolv env for analysis.py):
#   bash tools/validation/freesolv/check_batch_cpu.sh
set -u
HERE=$(dirname "$(readlink -f "$0")")
T=$(mktemp -d); trap 'rm -rf $T' EXIT
mkdir -p $T/scripts $T/validacion $T/validacion_cpu500
cp $HERE/batch_cpu.sh $HERE/analysis.py $T/scripts/
echo "VEREDICTO: OK" > $T/validacion/VEREDICTO.txt; echo "VEREDICTO: OK" > $T/validacion_cpu500/VEREDICTO.txt
printf "id\tsmiles\tnombre\tn_pesados\texpt\texpt_u\tcalc_fs\tcalc_fs_u\n" > $T/seleccion.tsv
for k in 1 2 3 4 5; do
  printf "mobley_$k\tC\tm$k\t1\t-$k.0\t0.6\t-$k.2\t0.02\n" >> $T/seleccion.tsv
  for j in resp abcg2; do mkdir -p $T/fe/$j/mobley_$k; echo x > $T/fe/$j/mobley_$k/topol.top; done
done
ok=0
# A: toy fe_molecule that fails like the undetected GPU
printf '#!/usr/bin/env bash\necho "Cannot run short-ranged nonbonded interactions on a GPU because no GPU is detected."\nexit 1\n' > $T/scripts/fe_molecule.sh
P5_BASE=$T JUEGOS="resp abcg2" NJ=1 bash $T/scripts/batch_cpu.sh > $T/a.out 2>&1; ra=$?
na=$(ls $T/lote_cpu/rc | wc -l)
if [ $ra -ne 0 ] && [ $na -eq 3 ] && grep -q "SYSTEMATIC FAILURE" $T/a.out; then echo "A OK: rc=$ra, stopped after $na jobs"
else echo "A WRONG: rc=$ra jobs=$na"; tail -5 $T/a.out; ok=1; fi
# B: toy fe_molecule that writes a dG.json
cat > $T/scripts/fe_molecule.sh <<'EOT'
#!/usr/bin/env bash
echo '{"dG_hid": -1.0, "err": 0.05, "dG_mitad1": -1.0, "dG_mitad2": -1.0, "overlap_min": 0.1}' > $1/dG.json
EOT
P5_BASE=$T JUEGOS="resp abcg2" NJ=2 bash $T/scripts/batch_cpu.sh > $T/b.out 2>&1; rb=$?
if [ $rb -eq 0 ]; then echo "B OK: rc=0"; else echo "B WRONG: rc=$rb"; tail -5 $T/b.out; ok=1; fi
echo "rc=$ok"; exit $ok
