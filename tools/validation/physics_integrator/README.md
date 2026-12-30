# fisica_integrador: physical validity of the integrator, the thermostat/barostat and HMR

What it measures, on the base system of the battery (1CRN + ethanol, `cli_battery.sh`), built by
molechestra without and with `--hmr` (`build.sh`; same coordinates, only the masses change):

1. **NVE** 100 ps from an equilibrated state (rep1 after 20 ns of production), pmemd.cuda SPFP:
   no HMR dt 0.5/1/2 fs, with HMR dt 1/2/4 fs, and a DPFP control at 2 fs. Etot drift and scaling
   of its fluctuation with dt^2 (Braun et al., LiveCoMS 1:5957, 2019; Merz & Shirts, PLoS One
   13:e0202764, 2018; `physical_validation.integrator.convergence`).
2. **Ensemble**: NVT at T1 = 300 K and T2 (estimated with `ensemble.estimate_interval`) without and
   with HMR; NPT (MC, 1 bar) at T1/T2 without HMR. 10 ns each. `kinetic_energy.distribution` and
   `ensemble.check` (Merz et al., JOSS 2022, doi 10.21105/joss.03981).
3. **2 fs vs 4 fs + HMR**: 3 replicas x 20 ns with the molechestra `run_replicas.sh`; CA RMSD, Rg,
   LIG-protein energy (cpptraj `lie`), LIG-protein distance, EPtot, density, T and RMSF per
   residue; Welch t on replica means (n = 3) and K-S on decorrelated samples
   (Hopkins et al., JCTC 11:1864, 2015).

The NVE and ensemble .in files come from the molechestra `md.in` by checked substitution (same cut,
SHAKE, ewald, gamma_ln, barostat). kB = 8.31441e-3 kJ/mol/K, the pmemd 26 one.

How to run (on the lab server): `build.sh` (CPU), `env_physval.sh` (separate `physval` conda env), and in the
GPU queue `P1_physics_a_no_hmr.sh`, `P1_physics_b_hmr.sh`, `P1_physics_c_nve_ensemble.sh`; the last
one calls `final_analysis.sh`, which leaves `RESUMEN.txt` (`pv_physics.py analyse`; the old
subcommand names `estimar`/`analizar` still work as aliases).

How to read `RESUMEN.txt`: section 1, the ratio of fluctuations against (dt_i/dt_j)^2 and the
log-log exponent (expected 2); section 2, distances in standard deviations from the estimate to
the analytical value; section 3, the 2 fs vs 4 fs table with Welch and K-S p values. No threshold
of our own: physval sets no default tolerances, and alpha = 0.05 is only the usual convention.

P9 (settling the reading of P1, see PROJECT §12.17): `P9_physics_dt_hmr.sh` in the GPU queue (NVE
without HMR changing one factor at a time: DPFP, SHAKE tol, dsum_tol, fswitch, nscm; NVE with HMR
in DPFP; NVT with HMR at 2 fs, without HMR at 1 fs and HMR 4 fs with ischeme=1) and
`p9_analysis.py`, which leaves `RESUMEN_P9.txt`.
