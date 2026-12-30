#!/usr/bin/env bash
# ==========================================================================
# Ions in TIP3P water: --ion-model 126 against 1264 (PROJECT.md §14.3).
# Zn2+, Ca2+, Mg2+, each one alone in a cubic TIP3P box.
#
# Topology: the same as molechestra builds it (s09_tleap._build_header + ion_frcmods +
# _add_c4): leaprc.protein.ff14SB, leaprc.water.tip3p, leaprc.gaff2,
# frcmod.ionsjc_tip3p + frcmod.ions234lm_{126|1264}_tip3p; with 1264, parmed
# add12_6_4 :ION watermodel TIP3P (explicit mask, like mask_1264).
# The ion comes in through loadpdb with resname ZN/CA/MG (atomic_ions.lib).
#
# Protocol: Li, Roberts, Chakravorty, Merz, JCTC 2013, 9, 2733 ("Method 2",
# the one of the final IOD/CN) and Li & Merz, JCTC 2014, 10, 289 (the 12-6-4 one):
# one ion in a cubic TIP3P box without counterions (2013: ~43 A with 2439
# waters; here solvatebox iso 20.25 A -> 2456-2575 waters depending on the ion's
# radius); 2000 minimisation steps (1000 SD + 1000 CG), 500 ps NVT
# heating 0 -> 300 K, 500 ps NPT equilibration (as in 2014; in 2013
# it was NVT, but the tleap box starts at ~0.73 g/cc and pmemd.cuda aborts if
# the volume changes a lot within one run: it goes in 25 restarted segments
# of 20 ps) and 2 ns NPT production with one snapshot per ps; dt 1 fs,
# SHAKE, cutoff 10 A, PME, Langevin gamma 5 ps^-1, 300 K. The papers run
# ONE trajectory; here 3 replicas (molechestra seeds 11111/22222/33333) to
# have n and spread. Barostat: MC (barostat=2, the molechestra default); the
# papers do not specify it in what was read.
#
# IOD = position of the first peak of the ion-O(water) g(r); CN = integral of g(r)
# up to the first minimum (the paper's definition). 0.01 A bins.
#
# Launch: (setsid nohup bash cola_iones.sh > cola_iones.out 2>&1 < /dev/null &)
#         (the remote copy on the lab server keeps its old name, cola_iones.sh, and calls
#         ions_water_summary.py under its old name, resumen_iones.py)
# ==========================================================================
set -uo pipefail
unset AMBERHOME PYTHONPATH
source ~/anaconda3/etc/profile.d/conda.sh; conda activate molechestra
source ~/amber26/amber.sh
export OMP_NUM_THREADS=4 LC_ALL=C
D="${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}/validacion_20261111/iones_agua"
cd $D
ST=$D/iones.status
log () { echo "[$(date -Is)] $*" | tee -a $ST; }
echo $$ > $D/iones.pid
BUFFER=20.25
SEEDS=(11111 22222 33333)

# ---------------- MD inputs ----------------
cat > min.in <<'EOF'
Minimisation 1000 SD + 1000 CG (Li 2013)
 &cntrl
  imin=1, maxcyc=2000, ncyc=1000, ntb=1, cut=10.0, ntpr=100,
 &end
EOF
cat > heat.in.tmpl <<'EOF'
NVT heating 0 -> 300 K in 500 ps (Li 2013)
 &cntrl
  imin=0, irest=0, ntx=1, nstlim=500000, dt=0.001, ntc=2, ntf=2,
  ntb=1, cut=10.0, ntt=3, gamma_ln=5.0, tempi=0.0, temp0=300.0,
  ig=SEED, nmropt=1, ntpr=5000, ntwx=0, ntwr=50000,
 &end
 &wt type='TEMP0', istep1=0, istep2=500000, value1=0.0, value2=300.0, &end
 &wt type='END' &end
EOF
cat > eq.in.tmpl <<'EOF'
NPT equilibration, 20 ps segment (25 segments = 500 ps; Li & Merz 2014)
 &cntrl
  imin=0, irest=1, ntx=5, nstlim=20000, dt=0.001, ntc=2, ntf=2,
  ntb=2, ntp=1, barostat=2, pres0=1.0, cut=10.0, ntt=3, gamma_ln=5.0,
  temp0=300.0, ig=SEED, ntpr=5000, ntwx=0, ntwr=20000,
 &end
EOF
cat > prod.in.tmpl <<'EOF'
NPT production 2 ns at 300 K and 1 atm, one frame per ps (Li 2013)
 &cntrl
  imin=0, irest=1, ntx=5, nstlim=2000000, dt=0.001, ntc=2, ntf=2,
  ntb=2, ntp=1, barostat=2, pres0=1.0, cut=10.0, ntt=3, gamma_ln=5.0,
  temp0=300.0, ig=SEED, ntpr=5000, ntwx=1000, ntwr=50000, ioutfm=1,
 &end
EOF

# ---------------- topologies ----------------
for ion in ZN CA MG; do
  for m in 126 1264; do
    w=$D/${ion}_${m}; mkdir -p $w; cd $w
    if [ ! -s sys.prmtop ]; then
      printf "HETATM    1 %-4s %-3s A   1       0.000   0.000   0.000  1.00  0.00          %2s\nEND\n" \
        $ion $ion $ion > ion.pdb
      tleap -f - > tleap.log 2>&1 <<EOF
source leaprc.protein.ff14SB
source leaprc.water.tip3p
source leaprc.gaff2
loadamberparams frcmod.ionsjc_tip3p
loadamberparams frcmod.ions234lm_${m}_tip3p
mol = loadpdb ion.pdb
solvatebox mol TIP3PBOX $BUFFER iso
saveamberparm mol sys0.prmtop sys.inpcrd
quit
EOF
      [ -s sys0.prmtop ] || { log "$ion $m: tleap failed"; exit 2; }
      if [ $m = 1264 ]; then
        rm -f sys.prmtop
        parmed -n -p sys0.prmtop > parmed.log 2>&1 <<EOF
add12_6_4 :$ion watermodel TIP3P
outparm sys.prmtop
quit
EOF
        grep -q "LENNARD_JONES_CCOEF" sys.prmtop || { log "$ion $m: no C4"; exit 3; }
      else
        cp sys0.prmtop sys.prmtop
      fi
      log "$ion $m: topology ready ($(grep 'Added' tleap.log | tr -s ' '))"
    fi
    cd $D
  done
done

# ---------------- MD ----------------
run () {  # dir in out cin rst [nc]
  local args=(-O -i "$2" -o "$3" -p sys.prmtop -c "$4" -r "$5" -inf "${3%.out}.mdinfo")
  [ -n "${6:-}" ] && args+=(-x "$6")
  (cd "$1" && pmemd.cuda "${args[@]}")
}
for ion in ZN CA MG; do
  for m in 126 1264; do
    w=$D/${ion}_${m}
    [ -f $w/min.rst ] || run $w ../min.in min.out sys.inpcrd min.rst || { log "$ion $m min FAILED"; continue; }
    for r in 1 2 3; do
      rd=$w/rep$r; mkdir -p $rd
      if [ -f $rd/prod.rst ]; then continue; fi
      s=${SEEDS[$((r-1))]}
      rm -f $rd/eq.* $rd/prod.*
      for f in heat prod; do sed "s/SEED/$s/" $D/$f.in.tmpl > $rd/$f.in; done
      t0=$(date +%s)
      run $w rep$r/heat.in rep$r/heat.out min.rst rep$r/heat.rst
      rc=$?
      prev=rep$r/heat.rst
      # NPT in segments: each restart rebuilds the pmemd.cuda grid; a different
      # ig per segment (Langevin: repeating ig repeats the random force)
      for k in $(seq 1 25); do
        [ $rc -eq 0 ] || break
        sed "s/SEED/$((s + k))/" $D/eq.in.tmpl > $rd/eq.$k.in
        run $w rep$r/eq.$k.in rep$r/eq.$k.out $prev rep$r/eq.$k.rst
        rc=$?; prev=rep$r/eq.$k.rst
      done
      if [ $rc -eq 0 ]; then
        run $w rep$r/prod.in rep$r/prod.out $prev rep$r/prod.rst.tmp rep$r/prod.nc \
          && mv $rd/prod.rst.tmp $rd/prod.rst
        rc=$?
      fi
      log "$ion $m rep$r rc=$rc in $(( ($(date +%s)-t0)/60 )) min"
      # RDF ion-O
      if [ $rc -eq 0 ]; then
        cpptraj -p $w/sys.prmtop > $rd/rdf.log 2>&1 <<EOF
trajin $rd/prod.nc
radial $rd/rdf.dat 0.01 6.0 :WAT@O :$ion intrdf $rd/intrdf.dat
run
EOF
        grep -q "Error" $rd/rdf.log && log "$ion $m rep$r: cpptraj with Error"
      fi
    done
  done
done
python $D/resumen_iones.py $D > $D/resumen_iones.txt 2>&1
log "END; summary in $D/resumen_iones.txt"
echo "rc=0"
