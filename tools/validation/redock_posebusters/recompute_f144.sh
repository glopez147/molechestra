#!/bin/bash
# F144: Astex rates without 1GPK and 1OF6 (SMILES = enantiomer of the crystal).
# Same method (Wilson 95 % CI), same data directories; only the list of entries
# that count changes.
set -u
source ~/anaconda3/etc/profile.d/conda.sh
D="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/redock_posebusters/f144"
cd "$D"
conda activate pbval
python3 "$D/analyse_pb.py" --exclude 1GPK,1OF6 --output "$D/RESUMEN_F144.txt" \
    ~/redock_astex/ph74 ~/redock_astex/ccd ~/redock_pb25/sys > "$D/analisis_f144.log" 2>&1
echo "analyse_pb rc=$?"
# control: without --exclude it has to reproduce the old RESUMEN.txt
python3 "$D/analyse_pb.py" --output "$D/RESUMEN_control.txt" \
    ~/redock_astex/ph74 ~/redock_astex/ccd ~/redock_pb25/sys > /dev/null 2>&1
echo "control rc=$?"
# (the F144 note added at the foot of the old RESUMEN is left out of the diff)
diff -B <(awk '/RECALCULO POR F144/{exit} {print}' ../RESUMEN.txt | sed -n "/^=====/,\$p") \
        <(sed -n "/^=====/,\$p" "$D/RESUMEN_control.txt") > /dev/null \
  && echo "control: identical to the old RESUMEN" || echo "control: DIFFERS"
conda activate molechestra
# analyse_redock rewrites tabla_rmsd.csv (full table, unfiltered): it is checked not to change
md5sum ~/redock_astex/ph74/tabla_rmsd.csv ~/redock_astex/ccd/tabla_rmsd.csv > "$D/md5_antes.txt"
python3 "$D/analyse_redock.py" --exclude 1GPK,1OF6 ~/redock_astex/ph74 ~/redock_astex/ccd \
    > "$D/RESULTADOS_F144.txt" 2>&1
echo "analyse_redock rc=$?"
md5sum ~/redock_astex/ph74/tabla_rmsd.csv ~/redock_astex/ccd/tabla_rmsd.csv | diff - "$D/md5_antes.txt" && echo "tabla_rmsd.csv unchanged"
