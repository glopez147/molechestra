#!/usr/bin/env bash
# Hydration free energy of ONE already built molecule (build.sh), FreeSolv protocol
# (gromacs_mdpfiles/DG_mdp of the MobleyLab/FreeSolv repo; Duarte Ramos Matos 2017,
# doi 10.1021/acs.jced.7b00104): 20 states (5 charge, 15 vdW), decoupling with
# couple-intramol=no (intramolecular interactions do not change => no vacuum leg),
# Beutler softcore alpha 0.5 / sigma 0.3 / p 1, sd 298.15 K, PME 1.2 nm, LJ with switch 0.9-1.0 nm
# and dispersion correction. Per window: min 2500 steps, NVT 50 ps, NPT 50 ps, NPT 50 ps, prod.
# Differences from FreeSolv (documented in README.md): Verlet + potential-switch (the 'group'
# scheme no longer exists), pme-order 4 (the only one PME on GPU accepts), C-rescale instead of
# Berendsen in the 1st NPT, fixed seeds, production PROD_PS (FreeSolv: 5000 ps).
#   fe_molecule.sh BUILT_DIR PROD_PS NTOMP [MAX_EPOCH]
# Resumable: a window with prod.gro is skipped. If MAX_EPOCH (date +%s) is passed, exits with 99.
set -u
D=$(readlink -f "$1"); PROD_PS=$2; NT=$3; MAXE=${4:-0}
# F740: `readlink -f` prints nothing when the parent does not exist, and `cd ""` is a no-op:
# the windows would be created in the cwd.
[ -n "$D" ] && [ -d "$D" ] || { echo "F740: BUILT_DIR '$1' is not a directory (run build.sh first)" >&2; exit 2; }
source ~/anaconda3/etc/profile.d/conda.sh
set +u; conda activate gmxval; set -u
# F136: the conda-forge ocl-icd looks for the .icd files in $CONDA_PREFIX/etc/OpenCL/vendors (empty in
# gmxval), not in /etc/OpenCL/vendors where the NVIDIA driver leaves nvidia.icd: without this, OpenCL
# GROMACS sees no GPU ("no GPU is detected"). Only if the env does not ship its own vendors.
if [ -z "${OCL_ICD_VENDORS:-}" ] && ! ls "$CONDA_PREFIX"/etc/OpenCL/vendors/*.icd >/dev/null 2>&1 \
   && ls /etc/OpenCL/vendors/*.icd >/dev/null 2>&1; then export OCL_ICD_VENDORS=/etc/OpenCL/vendors; fi
cd "$D" || exit 1
FEP="0.0 0.25 0.5 0.75 1.0 1.00 1.0 1.0 1.0 1.0 1.0 1.0 1.0  1.0 1.0  1.0 1.0  1.0 1.0  1.0"
VDW="0.0 0.00 0.0 0.00 0.0 0.05 0.1 0.2 0.3 0.4 0.5 0.6 0.65 0.7 0.75 0.8 0.85 0.9 0.95 1.0"
common() {  # $1 = lambda state, $2 = ld-seed (different per stage: an SD continuation must not repeat the noise)
cat <<EOF
cutoff-scheme   = Verlet
nstlist         = 10
pbc             = xyz
coulombtype     = PME
rcoulomb        = 1.2
vdwtype         = Cut-off
vdw-modifier    = Potential-switch
rvdw-switch     = 0.9
rvdw            = 1.0
DispCorr        = AllEnerPres
fourierspacing  = 0.10
pme-order       = 4
ewald-rtol      = 1e-06
constraints     = h-bonds
constraint-algorithm = lincs
lincs-order     = 12
tc-grps         = System
tau-t           = 2.0
ref-t           = 298.15
ld-seed         = $2
free-energy     = yes
init-lambda-state = $1
fep-lambdas     = $FEP
vdw-lambdas     = $VDW
couple-moltype  = MOL
couple-lambda0  = vdw-q
couple-lambda1  = none
couple-intramol = no
sc-alpha        = 0.5
sc-sigma        = 0.3
sc-power        = 1
sc-coul         = no
nstdhdl         = 100
calc-lambda-neighbors = -1
nstcalcenergy   = 100
nstenergy       = 1000
nstlog          = 5000
EOF
}
# F163: on the lab server NTFS (ntfs-3g), GROMACS cannot rename X.cpt to X_prev.cpt: with the
# periodic checkpoint (15 min) or with an old .cpt, mdrun exits with rc=1 and no X.gro. -cpt 100000
# (min) avoids the periodic one and leaves only the final one; -cpt -1 does not work (it writes no
# .gro). Resuming is per window and relies on prod.gro, not on the .cpt files.
mdrun() { gmx mdrun -deffnm $1 -cpt 100000 -ntmpi 1 -ntomp $NT -pin off -nb ${GMXNB:-${GMXDEV:-auto}} -pme ${GMXDEV:-auto} > $1.mdrun.log 2>&1; }
run_step() { # name (mdp) input
  rm -f $1.cpt $1_prev.cpt $1_step*.cpt  # F163: a .cpt from an earlier attempt also breaks the rename
  gmx grompp -f $1.mdp -c $2 -p ../topol.top -o $1.tpr -maxwarn 1 > $1.grompp.log 2>&1 \
    || { echo "grompp $1 failed in $PWD"; tail -20 $1.grompp.log; return 1; }
  mdrun $1 || { echo "mdrun $1 failed in $PWD"; tail -20 $1.mdrun.log; return 1; }
}
NPROD=$(( PROD_PS * 500 ))
for i in $(seq 0 19); do
  w=$(printf "lambda_%02d" $i); mkdir -p $w; cd $w
  if [ -s prod.gro ]; then cd ..; continue; fi
  if [ "$MAXE" -gt 0 ] && [ "$(date +%s)" -gt "$MAXE" ]; then echo "time ran out before $w"; exit 99; fi
  t0=$(date +%s)
  { common $i 42; printf "integrator = steep\nnsteps = 2500\nemtol = 100\nemstep = 0.01\n"; } > min.mdp
  { common $i 42; printf "integrator = sd\ndt = 0.002\nnsteps = 25000\ngen-vel = yes\ngen-temp = 298.15\ngen-seed = 42\npcoupl = no\n"; } > nvt.mdp
  { common $i 43; printf "integrator = sd\ndt = 0.002\nnsteps = 25000\ncontinuation = yes\npcoupl = C-rescale\npcoupltype = isotropic\ntau-p = 1.0\nref-p = 1.01325\ncompressibility = 4.5e-5\n"; } > npt.mdp
  { common $i 44; printf "integrator = sd\ndt = 0.002\nnsteps = 25000\ncontinuation = yes\npcoupl = Parrinello-Rahman\npcoupltype = isotropic\ntau-p = 10\nref-p = 1.01325\ncompressibility = 4.5e-5\n"; } > npt2.mdp
  { common $i 45; printf "integrator = sd\ndt = 0.002\nnsteps = $NPROD\ncontinuation = yes\npcoupl = Parrinello-Rahman\npcoupltype = isotropic\ntau-p = 10\nref-p = 1.01325\ncompressibility = 4.5e-5\n"; } > prod.mdp
  run_step min ../conf.gro && run_step nvt min.gro && run_step npt nvt.gro && run_step npt2 npt.gro && run_step prod npt2.gro || exit 1
  echo "$w $(( $(date +%s) - t0 )) s ($(grep -m1 -oE 'Performance: +[0-9.]+' prod.log | awk '{print $2}') ns/day prod; $(grep -m1 -iE 'GPU.*selected|On host.*GPU|1 GPU' prod.log | head -c 120))"
  cd ..
done
conda activate fesolv
python "$(dirname "$(readlink -f "$0")")/mbar.py" "$D" > mbar.out 2>&1; rc=$?
cat mbar.out
exit $rc
