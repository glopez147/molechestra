#!/usr/bin/env bash
# 4AZU (azurin, Cu2+) with the BONDED model (--metal-sites mcpb, MCPB.py + Psi4),
# control of PROJECT 12.16 (with 12-6 the Cu shell contracts). Same recipe as
# md_metales/s_4AZU_cu on the lab server (chain A, CCO probe, screen, am1bcc, HMR, res-state
# A:112=CYM,A:117=HIE) changing only the metal model of the Cu of A:
# --metal-sites mcpb, Cu2+ doublet (UKS). wt/metales code (f7af104) in src/.
# --keep-ions + --mcpb-metals CU: without them the metal guard aborts because of the Cu of
# chains B-D that --chains A discards (F156). The Cu of A is bonded all the same.
# QM with 6 cores (machine cap: 20 in total across everything).
# Ends at validate; md-inputs is regenerated on the lab server with the final path.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate molechestra
W=~/pruebas_mdprep/metales_20261113
cd $W
export PYTHONPATH=$W/src OMP_NUM_THREADS=6 LC_ALL=C
echo "[$(date -Is)] starting 4AZU mcpb"
python3 -m molechestra all --structure 4AZU.cif -o s_4AZU_cu_mcpb --chains A \
  --center-on residues --center-residues A:46,A:112,A:117 --no-cofactor \
  --smiles CCO --dock-preset screen --am1bcc --res-state A:112=CYM,A:117=HIE \
  --keep-ions --mcpb-metals CU --metal-sites mcpb --metal-charge CU=2 --metal-spin CU=2 --resp-cores 6 \
  --hmr --to validate
rc=$?
echo "[$(date -Is)] rc=$rc"
