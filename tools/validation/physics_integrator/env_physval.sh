#!/usr/bin/env bash
# separate env for physical_validation (Merz et al. JOSS 2022), does not touch 'molechestra'
source ~/anaconda3/etc/profile.d/conda.sh || exit 2
conda create -y -n physval -c conda-forge python=3.11 numpy scipy pymbar netcdf4 > /dev/null || { echo rc=3; exit 3; }
conda activate physval && pip install physical_validation || { echo rc=4; exit 4; }
python -c "import physical_validation as pv, pymbar, scipy, numpy; print('pv', pv.__version__, 'pymbar', pymbar.__version__)"
echo rc=$?
