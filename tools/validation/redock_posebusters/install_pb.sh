#!/bin/bash
# SEPARATE env for PoseBusters (it does not touch the 'molechestra' env).
set -u
source ~/anaconda3/etc/profile.d/conda.sh
echo "[pb] $(date) creating env pbval"
conda create -y -n pbval -c conda-forge python=3.11 rdkit=2024.03.5 pandas numpy pyyaml
echo "[pb] conda rc=$?"
conda activate pbval
pip install posebusters
echo "[pb] pip rc=$?"
python -c "import posebusters, rdkit; print('posebusters', posebusters.__version__); print('rdkit', rdkit.__version__)"
which bust
bust --version 2>&1 | head -3
echo "[pb] FINISHED rc=0"
