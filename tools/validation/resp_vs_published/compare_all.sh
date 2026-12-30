#!/usr/bin/env bash
# Compares molechestra's RESP for each cofactor against the published charges.
# Output: cmp/resumen.txt and one .json per comparison. Fast (seconds).
source ~/miniconda3/etc/profile.d/conda.sh
conda activate molechestra
B=~/pruebas_mdprep/resp_vs_publicados_20261111
C=~/Escritorio/mdprep/molechestra/cofactors
P=$C/published
cd "$B" || exit 1
mkdir -p cmp
cmp_ () { python scripts/cmp_published.py "$@"; echo; }
{
cmp_ --molechestra ~/pruebas_mdprep/resp_test/5G6R/NDP.mol2 --pub $P/nad-ryde/nadph.prep \
     --unit NPH --map $C/nadph.map --json cmp/NDP_5G6R_vs_ryde.json \
     --label "CONTROL: NADPH 5G6R (RESP 2026-09-28) vs Ryde NPH"
cmp_ --molechestra sys/FMN_2XOD/FMN.mol2 --pub $P/fmn-suhnel/fmn.off --unit FMN \
     --json cmp/FMN_2XOD_vs_suhnel.json --label "FMN 2XOD vs Suhnel FMN"
cmp_ --molechestra sys/NAD_1ZJZ/NAD.mol2 --pub $P/nad-ryde/nad+.prep --unit NAD \
     --map $C/nadph.map --json cmp/NAD_1ZJZ_vs_ryde.json --label "NAD+ 1ZJZ vs Ryde NAD"
cmp_ --molechestra sys/NAD_1ZJZ/NAD.mol2 --pub $P/nad-walker/NAD+.lib --unit NDP \
     --json cmp/NAD_1ZJZ_vs_walker.json --label "NAD+ 1ZJZ vs Walker NAD+ (unit NDP)"
cmp_ --molechestra sys/NAI_1ZJY/NAI.mol2 --pub $P/nad-ryde/nadh.prep --unit NAH \
     --map $C/nadph.map --json cmp/NAI_1ZJY_vs_ryde.json --label "NADH 1ZJY vs Ryde NAH"
cmp_ --molechestra sys/NAI_1ZJY/NAI.mol2 --pub $P/nad-walker/NADH.lib --unit NAD \
     --json cmp/NAI_1ZJY_vs_walker.json --label "NADH 1ZJY vs Walker NADH (unit NAD)"
cmp_ --molechestra sys/NAP_4LBS/NAP.mol2 --pub $P/nad-ryde/nadp+.prep --unit NPD \
     --map $C/nadph.map --json cmp/NAP_4LBS_vs_ryde.json --label "NADP+ 4LBS vs Ryde NPD"
cmp_ --molechestra sys/FDH_lib/FDH.mol2 --pub $P/fadh-stuchebrukhov/FADH-.lib --unit FAD \
     --json cmp/FDH_lib_vs_stuchebrukhov.json \
     --label "FADH- (geometry of the .lib, charge -3) vs Stuchebrukhov"
# reference scale: two published sets against each other
cmp_ --molechestra $P/nad-walker/NAD+.lib --unit-molechestra NDP --pub $P/nad-ryde/nad+.prep \
     --unit NAD --json cmp/walker_vs_ryde_NAD.json --label "REFERENCE: Walker NAD+ vs Ryde NAD+"
cmp_ --molechestra $P/nad-walker/NADH.lib --unit-molechestra NAD --pub $P/nad-ryde/nadh.prep \
     --unit NAH --json cmp/walker_vs_ryde_NADH.json --label "REFERENCE: Walker NADH vs Ryde NADH"
} > cmp/resumen.txt 2>&1
echo "rc=$?"
grep -E "^###|RESULT|same number|DIFFERENT|NO ISO|Error|Traceback" cmp/resumen.txt
