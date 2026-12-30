#!/usr/bin/env bash
# F640: ddCOSMO energy of ONE fixed density (the BS guess orbitals of an MCPB
# run) for the ddX discretisations of the F640 table, without an SCF.
#
#   setsid nohup bash f640_fixed_density_scan.sh RUN_DIR WORK_DIR CODE_DIR > log 2>&1 < /dev/null &
#
# RUN_DIR: the `molechestra mcpb` run (read only). CODE_DIR: checkout with
# tools/fes_mcpb/. Needs F341_PYTHON with pyddx (venv over molechestra-qm).
# Threads: F341_THREADS (default 10). One JSON line per case; log ends rc=.
set -u
# F740: `readlink -f` prints nothing when the parent does not exist: create
# WORK_DIR first and stop here if any path does not resolve.
[ $# -eq 3 ] || { echo "usage: f640_fixed_density_scan.sh RUN_DIR WORK_DIR CODE_DIR" >&2; exit 2; }
mkdir -p -- "$2" || { echo "F740: cannot create WORK_DIR '$2'" >&2; exit 2; }
RUN=$(readlink -f "$1"); WORK=$(readlink -f "$2"); CODE=$(readlink -f "$3")
[ -n "$WORK" ] && [ -d "$WORK" ] || { echo "F740: WORK_DIR '$2' does not resolve to a directory" >&2; exit 2; }
[ -n "$RUN" ] && [ -d "$RUN" ] || { echo "F740: RUN_DIR '$1' is not a directory" >&2; exit 2; }
[ -n "$CODE" ] && [ -d "$CODE" ] || { echo "F740: CODE_DIR '$3' is not a directory" >&2; exit 2; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate molechestra-qm
cd "$WORK" || exit 1
export F341_THREADS=${F341_THREADS:-10} OMP_NUM_THREADS=${F341_THREADS:-10}
${F341_PYTHON:-python} "$CODE/tools/fes_mcpb/f640_ddx_fixed_density.py" "$RUN" \
  l6=ddx_lmax:6 l7=ddx_lmax:7 l8=ddx_lmax:8 l9= l10=ddx_lmax:10 l11=ddx_lmax:11 \
  l12n2030=ddx_lmax:12,ddx_n_lebedev:2030 \
  l13n590=ddx_lmax:13,ddx_n_lebedev:590 \
  l9n590=ddx_n_lebedev:590 \
  l9nofmm=ddx_fmm:false \
  l12n2030nofmm=ddx_lmax:12,ddx_n_lebedev:2030,ddx_fmm:false \
  l9sol75x302=ddx_solute_radial_points:75,ddx_solute_spherical_points:302 \
  l12n2030sol75x302=ddx_lmax:12,ddx_n_lebedev:2030,ddx_solute_radial_points:75,ddx_solute_spherical_points:302 \
  l12n2030sol99x590=ddx_lmax:12,ddx_n_lebedev:2030,ddx_solute_radial_points:99,ddx_solute_spherical_points:590 \
  r12l6=ddx_radii_scaling:1.2,ddx_lmax:6 \
  r12l8=ddx_radii_scaling:1.2,ddx_lmax:8 \
  r12l9=ddx_radii_scaling:1.2 \
  r12l10=ddx_radii_scaling:1.2,ddx_lmax:10 \
  r12l11=ddx_radii_scaling:1.2,ddx_lmax:11 \
  r12l12n2030=ddx_radii_scaling:1.2,ddx_lmax:12,ddx_n_lebedev:2030
echo "rc=$?"
