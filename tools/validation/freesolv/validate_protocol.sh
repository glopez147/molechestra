#!/usr/bin/env bash
# Validates the protocol (build.sh + fe_molecule.sh + mbar.py) BEFORE spending GPU time: runs two
# small molecules with the FREESOLV PARAMETERS (GAFF 1 + AM1-BCC, mol2files_gaff + amber/*.frcmod)
# and compares with the FreeSolv computed value. On the lab server CPU (2 x 2 threads, cap of 4).
# Criterion: |dG_ours - calc_FreeSolv| <= 0.2 + 2*sqrt(err^2 + calc_u^2) kcal/mol.
#   0.2 kcal/mol = agreement between AMBER, CHARMM, GROMACS and SOMD for hydration
#   (Loeffler et al., JCTC 14:5567, 2018, doi 10.1021/acs.jctc.8b00544).
# Writes validacion/VEREDICTO.txt with OK or FALLA (tokens kept: other scripts grep for them);
# the P5_*.sh of the GPU queue do not run without OK.
set -u
B="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/freesolv"
S=$B/scripts; FS=~/src/FreeSolv; PROD_PS=${PROD_PS:-250}
cd $B || exit 1
source ~/anaconda3/etc/profile.d/conda.sh
until conda activate fesolv 2>/dev/null && python -c "import alchemlyb,pymbar,parmed" 2>/dev/null; do
  grep -q "^rc=" crear_env_fesolv.out 2>/dev/null && { echo "fesolv env is not right"; echo "rc=1"; exit 1; }
  sleep 60; done
mkdir -p fuente validacion
[ -d fuente/mol2files_gaff ] || tar xzmf $FS/mol2files_gaff.tar.gz --no-same-permissions -C fuente
[ -d fuente/amber ] || tar xzmf $FS/amber.tar.gz --no-same-permissions -C fuente
run() {
  id=$1; d=validacion/$id
  bash $S/build.sh fuente/mol2files_gaff/$id.mol2 fuente/amber/$id.frcmod gaff $d > validacion/$id.armar.log 2>&1 \
    || { echo "build of $id failed"; return 1; }
  GMXDEV=cpu bash $S/fe_molecule.sh $d $PROD_PS 2 > validacion/$id.fe.log 2>&1
}
echo "start $(date -Is) PROD_PS=$PROD_PS"
run mobley_1636752 & p1=$!     # methanol, FreeSolv calc -3.49 +- 0.02
run mobley_1963873 & p2=$!     # N-methylacetamide, calc -8.28 +- 0.02
wait $p1; r1=$?; wait $p2; r2=$?
echo "rc methanol=$r1 NMA=$r2 $(date -Is)"
python - <<'EOF' | tee validacion/VEREDICTO.txt
import json, math, pathlib
ref = {}
for l in open(pathlib.Path.home() / "src/FreeSolv/database.txt"):
    if l.startswith("#"): continue
    c = [x.strip() for x in l.split(";")]
    ref[c[0]] = (float(c[5]), float(c[6]))
ok = True
for i in ("mobley_1636752", "mobley_1963873"):
    p = pathlib.Path("validacion") / i / "dG.json"
    if not p.exists():
        print(f"{i}: NO RESULT"); ok = False; continue
    r = json.loads(p.read_text()); c, cu = ref[i]
    tol = 0.2 + 2 * math.sqrt(r["err"] ** 2 + cu ** 2)
    d = r["dG_hid"] - c
    good = abs(d) <= tol
    ok &= good
    print(f"{i}: ours {r['dG_hid']:.3f} +- {r['err']:.3f} | FreeSolv {c:.2f} +- {cu:.2f} | "
          f"diff {d:+.3f} tol {tol:.3f} | halves {r['dG_mitad1']:.2f}/{r['dG_mitad2']:.2f} | "
          f"overlap_min {r['overlap_min']:.3f} -> {'OK' if good else 'FAIL'}")
print("VEREDICTO:", "OK" if ok else "FALLA")
EOF
echo "rc=0"
