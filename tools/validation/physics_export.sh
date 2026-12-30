#!/usr/bin/env bash
# PROJECT.md §14.3, "export AMBER/OpenMM/GROMACS": single-point energy by
# components of the same system in
#   sander (prmtop) | OpenMM (prmtop) | OpenMM (exported topol.top, GromacsTopFile) | GROMACS (gmx, if present)
# with the same coordinates and, with PME, the same alpha/grid/order.
# Usage: physics_export.sh <molechestra-dir with gromacs/ and openmm/> <output-dir> [conda-env-with-gmx]
# Run with the molechestra env active (sander, parmed, openmm). <=4 threads.
set -u
SRC=$(realpath "${1:?usage: physics_export.sh <molechestra-dir> <output-dir> [gmx-env]}")
OUT=$(realpath -m "${2:?missing output-dir}")
GMXENV=${3:-}
HERE=$(dirname "$(realpath "$0")")
EM="python3 $HERE/engine_energies.py"
export LC_ALL=C OMP_NUM_THREADS=4 OPENMM_CPU_THREADS=4
mkdir -p "$OUT" && cd "$OUT" || exit 2
cp "$SRC/SYS.prmtop" "$SRC/SYS.inpcrd" "$SRC/gromacs/topol.top" "$SRC/gromacs/conf.gro" . || { echo rc=2; exit 2; }
cmp -s "$SRC/SYS.prmtop" "$SRC/openmm/SYS.prmtop" && cmp -s "$SRC/SYS.inpcrd" "$SRC/openmm/SYS.inpcrd" \
  && echo "openmm/: SYS.prmtop and SYS.inpcrd identical (cmp) to the system's" \
  || echo "WARNING: openmm/SYS.* differ from the system's"

# topology without a box (vacuum) and conf.gro coordinates in AMBER format
python3 - <<'EOF' || { echo rc=1; exit 1; }
import parmed as pmd, numpy as np
s = pmd.load_file("SYS.prmtop", "SYS.inpcrd")
g = pmd.load_file("conf.gro")
na = [a.name for a in s.atoms]; ng = [a.name for a in g.atoms]
print("conf.gro: atoms", len(ng), "| same names and order as the prmtop:", na == ng)
d = g.coordinates - s.coordinates
print("conf.gro - inpcrd: mean shift (A) =", np.round(d.mean(0), 3),
      "| max deviation from that shift (A) =", round(float(np.abs(d - d.mean(0)).max()), 4))
print("inpcrd box", np.round(s.box, 4), "| gro box", np.round(g.box, 4))
s2 = pmd.load_file("SYS.prmtop", "SYS.inpcrd")
s2.coordinates = g.coordinates
# .gro rounds the angles (109.4713) and sander demands the exact octahedron ones: the inpcrd ones are used
s2.box = list(g.box[:3]) + list(s.box[3:])
s2.save("gro.rst7", overwrite=True)
s.box = None
s.save("SYS_nobox.prmtop", overwrite=True); s.save("nobox.rst7", overwrite=True)
EOF

cat > vac.in <<'EOF'
single point in vacuum (no cutoff)
 &cntrl
  imin=1, maxcyc=1, ncyc=1, ntb=0, igb=0, cut=999.0, ntpr=1,
 /
EOF
cat > pme4.in <<'EOF'
single point PME like molechestra's md.in (cut 9, order 4 by default)
 &cntrl
  imin=1, maxcyc=1, ncyc=1, ntb=1, cut=9.0, ntpr=1,
 /
EOF
cat > pme5.in <<'EOF'
single point PME, order-5 B-splines (OpenMM's)
 &cntrl
  imin=1, maxcyc=1, ncyc=1, ntb=1, cut=9.0, ntpr=1,
 /
 &ewald
  order=5,
 /
EOF
sander -O -i vac.in  -p SYS_nobox.prmtop -c nobox.rst7 -o s_vac.out  -r /dev/null -inf /dev/null
sander -O -i pme4.in -p SYS.prmtop -c SYS.inpcrd -o s_pme4.out -r /dev/null -inf /dev/null
sander -O -i pme5.in -p SYS.prmtop -c SYS.inpcrd -o s_pme5.out -r /dev/null -inf /dev/null
sander -O -i pme5.in -p SYS.prmtop -c gro.rst7   -o s_pme5_gro.out -r /dev/null -inf /dev/null
ALPHA=$(grep -m1 "Ewald Coefficient" s_pme5.out | awk '{print $NF}')
NFFT=$(grep -m1 "NFFT1" s_pme5.out | awk '{print $3","$6","$9}')
echo "sander PME: alpha=$ALPHA 1/A nfft=$NFFT order=5 (and order 4 in s_pme4.out)"

{
$EM --prmtop SYS_nobox.prmtop --coords nobox.rst7 --mode vac --label omm_prmtop_vac
$EM --top topol.top --coords SYS.inpcrd --mode vac --label omm_gmxtop_vac
$EM --prmtop SYS.prmtop --coords SYS.inpcrd --mode pme --alpha "$ALPHA" --nfft "$NFFT" --label omm_prmtop_pme5
$EM --top topol.top --coords SYS.inpcrd --mode pme --alpha "$ALPHA" --nfft "$NFFT" --label omm_gmxtop_pme5
$EM --prmtop SYS.prmtop --coords gro.rst7 --mode pme --alpha "$ALPHA" --nfft "$NFFT" --label omm_prmtop_pme5_gro
$EM --top topol.top --coords conf.gro --mode pme --alpha "$ALPHA" --nfft "$NFFT" --label omm_gmxtop_pme5_gro
$EM --prmtop SYS.prmtop --coords SYS.inpcrd --mode pme --label omm_prmtop_pme_default_como_run_md
} > omm.jsonl || { echo "openmm failed"; echo rc=1; exit 1; }

if [ -n "$GMXENV" ]; then
  NX=${NFFT%%,*}; R=${NFFT#*,}; NY=${R%%,*}; NZ=${R#*,}
  # GROMACS sets beta with erfc(beta*rc) = ewald-rtol; sander with erfc(beta*rc)/rc ~ dsum_tol.
  # To use the SAME beta as sander, ewald-rtol = erfc(alpha*cut) is passed.
  RTOL=$(python3 -c "import math; print('%.10e' % math.erfc($ALPHA*9.0))")
  cat > sp.mdp <<EOF
; single point with sander's parameters (pme5.in)
integrator      = md
nsteps          = 0
nstcalcenergy   = 1
nstenergy       = 1
cutoff-scheme   = Verlet
verlet-buffer-tolerance = -1
rlist           = 0.9
pbc             = xyz
coulombtype     = PME
coulomb-modifier = None
rcoulomb        = 0.9
vdwtype         = Cut-off
vdw-modifier    = None
rvdw            = 0.9
DispCorr        = EnerPres
ewald-rtol      = $RTOL
pme-order       = 5
fourier-nx      = $NX
fourier-ny      = $NY
fourier-nz      = $NZ
constraints     = none
EOF
  (
    set +u  # GMXRC (gromacs activation) uses undefined variables
    source "${CONDA_EXE%/bin/conda}/etc/profile.d/conda.sh" && conda activate "$GMXENV" || exit 3
    gmx grompp -f sp.mdp -c conf.gro -p topol.top -o sp.tpr > grompp.log 2>&1 || { tail -20 grompp.log; exit 4; }
    gmx mdrun -s sp.tpr -rerun conf.gro -deffnm sp -nt 4 -ntmpi 1 -nb cpu -pme cpu > mdrun.log 2>&1 || { tail -20 mdrun.log; exit 5; }
    gmx --version 2>/dev/null | grep -E "GROMACS version|Precision"
  ); echo "gmx rc=$?"
  grep -iE "warning|note" grompp.log | sort | uniq -c | head
  grep -m2 -iE "Gaussian width|beta" sp.log
fi

python3 - <<'EOF'
import json, re
T = ["BOND", "ANGLE", "DIHED", "1-4 VDW", "1-4 EEL", "VDWAALS", "EEL"]
def sander(f):
    txt = open(f).read().split("FINAL RESULTS")[-1]
    d = {k: float(v) for k, v in re.findall(r"(?<![A-Z])(BOND|ANGLE|DIHED|1-4 VDW|1-4 EEL|VDWAALS|EEL)\s*=\s*(-?\d+\.\d+)", txt)}
    d["TOTAL"] = sum(d[k] for k in T); return d
def gmx(f):
    lines = open(f).read().splitlines()
    i = max(k for k, l in enumerate(lines) if "Energies (kJ/mol)" in l)
    vals = {}
    k = i + 1
    while k + 1 < len(lines) and lines[k].strip():
        nam, num = lines[k], lines[k + 1]
        for c in range(0, len(nam), 15):
            n = nam[c:c + 15].strip()
            if n:
                vals[n] = float(num[c:c + 15]) / 4.184
        k += 2
    d = {"BOND": vals.get("Bond", 0), "ANGLE": vals.get("Angle", 0),
         "DIHED": vals.get("Proper Dih.", 0) + vals.get("Improper Dih.", 0) + vals.get("Per. Imp. Dih.", 0),
         "1-4 VDW": vals.get("LJ-14", 0), "1-4 EEL": vals.get("Coulomb-14", 0),
         "VDWAALS": vals.get("LJ (SR)", 0) + vals.get("Disper. corr.", 0),
         "EEL": vals.get("Coulomb (SR)", 0) + vals.get("Coul. recip.", 0)}
    d["TOTAL"] = sum(d[k] for k in T)
    d["_crudo"] = vals
    return d
rows = {"sander_vac": sander("s_vac.out"), "sander_pme4": sander("s_pme4.out"),
        "sander_pme5": sander("s_pme5.out"), "sander_pme5_gro": sander("s_pme5_gro.out")}
for l in open("omm.jsonl"):
    j = json.loads(l); rows[j["etiqueta"]] = j
    if abs(j["chequeo_NB"]) > 1e-3 or j["fuerzas_no_mapeadas"] or abs(j["OTRAS"]) > 1e-6:
        print("WARNING", j["etiqueta"], "chequeo_NB", j["chequeo_NB"], j["fuerzas_no_mapeadas"], j["OTRAS"])
try:
    rows["gmx_pme5_gro"] = gmx("sp.log")
    print("raw gmx (kcal/mol):", {k: round(v, 4) for k, v in rows["gmx_pme5_gro"]["_crudo"].items()})
except Exception as e:
    print("no GROMACS:", e)
json.dump(rows, open("energias.json", "w"), indent=1)
def table(ref, others):
    print(f"\n{'term':8s} {ref:>16s} " + " ".join(f"{o:>24s}" for o in others))
    for k in T + ["TOTAL"]:
        r = rows[ref][k]
        cells = []
        for o in others:
            v = rows[o][k]; rel = (v - r) / abs(r) if r else float("nan")
            cells.append(f"{v - r:+11.4f} ({rel:+.1e})")
        print(f"{k:8s} {r:16.4f} " + " ".join(f"{c:>24s}" for c in cells))
print("Differences = other - reference, kcal/mol (relative)")
table("sander_vac", ["omm_prmtop_vac", "omm_gmxtop_vac"])
table("sander_pme5", ["omm_prmtop_pme5", "omm_gmxtop_pme5", "sander_pme4", "omm_prmtop_pme_default_como_run_md"])
others = ["omm_prmtop_pme5_gro", "omm_gmxtop_pme5_gro"] + (["gmx_pme5_gro"] if "gmx_pme5_gro" in rows else [])
table("sander_pme5_gro", others)
for k in ("omm_prmtop_pme5", "omm_prmtop_pme_default_como_run_md"):
    print(k, "PME in context (alpha 1/A, nx, ny, nz):", rows[k]["pme_en_contexto"])
EOF
echo rc=0
