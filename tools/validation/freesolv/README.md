# P5: hydration free energy with molechestra's charges (FreeSolv)

Literature validation of 2026-11-11 (PROJECT §14.3). Question: do the RESP HF/6-31G(d) charges
that molechestra gives a ligand by default (and AM1-BCC/ABCG2 for comparison) give reasonable
hydration ΔG with GAFF2 + TIP3P?

## Sources
- FreeSolv v0.52 (MobleyLab/FreeSolv repo, commit 6c7d19b4, cloned at `~/src/FreeSolv` on the lab server):
  Mobley & Guthrie, JCAMD 28:711 (2014), doi 10.1007/s10822-014-9747-x; Duarte Ramos Matos et al.,
  J Chem Eng Data 62:1559 (2017), doi 10.1021/acs.jced.7b00104. `database.txt` holds the
  experimental and the computed ΔG (GAFF + AM1-BCC + TIP3P, GROMACS) per molecule.
- Protocol: `gromacs_mdpfiles/DG_mdp/*.X.mdp` from the same repo.
- Validation criterion: Loeffler et al., JCTC 14:5567 (2018), doi 10.1021/acs.jctc.8b00544
  (AMBER, CHARMM, GROMACS and SOMD agree within ~0.2 kcal/mol for hydration).
- Diagnostics (halves, overlap): Mey et al., LiveCoMS 2:18378 (2020),
  doi 10.33011/livecoms.2.1.18378.

## Database reference (computed from `database.txt`, not a number from the paper)
RMSE of the FreeSolv computed value against experiment: 1.542 kcal/mol over the whole database
(n = 642); 1.949 over the chosen subset (n = 38).

## Subset (`select_molecules.py` → `seleccion.tsv`, fixed before running)
Eligible: no formal charges, 3-25 heavy atoms, elements C H N O S P F Cl Br (no I: the 6-31G(d)
basis does not define it), experimental uncertainty ≤ 0.6 kcal/mol (the default value FreeSolv
assigns when the source gives none). Base order: ids shuffled with seed 42. Greedy coverage of
the functional groups of `groups.txt` (59 groups) + 3 alkanes. Result: 38 molecules.

## Parameterisation (molechestra code, as for a ligand)
`param_batch.sh LEVEL`: `molechestra ligprep` (RDKit ETKDGv3 seed 42 + MMFF) and `molechestra param
--resname MOL` (GAFF2), with a private library (`--params-dir`, the shared one is not touched).
- `resp`: RESP HF/6-31G(d) (default), the GPU station, `--resp-cores 6`. 38/38 at level `resp`, ~10 min.
- `abcg2`: `--am1bcc` (default of the AM1 mode); `bcc`: `--am1bcc --charge-model bcc`. The lab server, 38/38.
The input geometry (`lig_ref.pdb`) came out identical (md5) on the GPU station and the lab server: the sets
differ only in the charges.

## Free energy (`build.sh`, `fe_molecule.sh`, `mbar.py`)
tleap (GAFF2 + TIP3P, cubic box with 14 Å of water) → parmed → GROMACS 2026.3 (env `gmxval`).
FreeSolv protocol: 20 states (5 charge, 15 vdW), `couple-intramol = no` (intramolecular
interactions do not change, so there is no vacuum leg), Beutler softcore
α 0.5 / σ 0.3 nm / p 1, `sd` at 298.15 K, PME 1.2 nm, LJ with switch 0.9-1.0 nm and dispersion
correction; per window min 2500 steps + NVT 50 ps + NPT 50 ps + NPT 50 ps + production.
MBAR with alchemlyb 2.5 / pymbar 4.2 (env `fesolv`), decorrelated data.

Differences from the FreeSolv mdp (because of the GROMACS version or of cost):
- Verlet scheme with `vdw-modifier = Potential-switch` (the `group` scheme no longer exists);
- `pme-order 4` (FreeSolv: 6), the only one PME on GPU accepts;
- C-rescale in the first NPT (FreeSolv: Berendsen, obsolete); fixed seeds (42);
- 500 ps of production per window (FreeSolv: 5000 ps); CPU validation with 250 ps.

## Order of execution
1. `prepare.sh` (lab server CPU): builds the 114 boxes and runs `validate_protocol.sh`: methanol and
   N-methylacetamide with the FreeSolv parameters (GAFF 1 + AM1-BCC) against their computed ΔG.
   Criterion: |Δ| ≤ 0.2 + 2·√(err² + err_FS²). Writes `validacion/VEREDICTO.txt`.
2. `batch_cpu.sh` (lab server CPU, outside the GPU queue, detached:
   `setsid nohup bash scripts/batch_cpu.sh > lote_cpu.out 2>&1 < /dev/null &`). Without
   `VEREDICTO: OK` it does not run (rc=3). First a control: methanol with the FreeSolv parameters at
   500 ps/window and 8 threads, `verdict.py` with the same criterion → `validacion_cpu500/VEREDICTO.txt`;
   if it fails, it stops (rc=4). Then 4 parallel jobs of 2 threads (8 cores): per molecule
   RESP and ABCG2, and at the end the 38 AM1-BCC ones. Resumable (molecules with `dG.json` are skipped).
   rc≠0 if any job fails, if any charge set is missing a molecule, or if the first 3 jobs fail
   without a single success (stops at once). rc per job in `lote_cpu/rc/`.
   Performance (`bench_cpu.sh`, λ window 10 with 5875 atoms, Ryzen 7 3700X): 1×8 threads 81 ns/day,
   2×4 110 in total, 4×2 156 in total. Each molecule-set is 20 × 0.65 ns = 13 ns.
   `check_batch_cpu.sh` checks the failure logic with a toy `fe_molecule.sh`.
   F163: on the lab server NTFS GROMACS cannot rotate checkpoints (`X.cpt` → `X_prev.cpt`), so
   `fe_molecule.sh` runs `mdrun -cpt 100000` and removes old `.cpt` files before each step;
   `check_cpt_ntfs.sh` checks it on the NTFS (the old version fails, the new one writes the `.gro`).
   `custodian_p5.sh PID` (also detached) notes every 30 min in `lote_cpu.status` whether the batch
   is still alive, the verdict of the control and the OK/failed jobs, and the final `rc=`.
3. `analysis.py BASE [--require resp,abcg2,bcc]` (`--exigir` still accepted): `RESUMEN.txt` (or
   `RESUMEN_PARCIAL.txt`) and `tabla_dG.tsv`: RMSE, MUE, signed error and R² against experiment and
   against FreeSolv, 95 % bootstrap CI (10000, seed 42), and the paired RESP − ABCG2 difference. With
   `--require` it exits with 2 if any named set is missing a molecule. At harvest time (19/11) these
   were added, with a separate generator (seed 43) so as not to move any number of the sections above:
   - **propagated MBAR σ**: the same bootstrap over molecules but perturbing each computed ΔG
     with N(0, σ_MBAR_i), plus the floor `sqrt(<σ_MBAR²>)`, the σ implied by halves
     (median|h1−h2|/1.349, the check of whether the MBAR σ underestimates) and the experimental
     floor `sqrt(<u_expt²>)` of the selection.
   - **paired** RESP−BCC, ABCG2−BCC and RESP−ABCG2 over the **same** molecules (same resampled
     indices in both sets, each with its own MBAR σ), with dRMSE, dMUE and mean d|err|.
   - **sensitivity**: the same metrics and pairings removing the molecule with the largest |error|.
   - the **10 worst** of each set with their error, that of the FreeSolv computed value and their groups.

GPU route (not used for P5): `P5_freesolv_a_resp_abcg2.sh` and `P5_freesolv_b_bcc.sh` for the lab server
GPU queue, same rc rules. The GROMACS of the `gmxval` env is OpenCL and its `ocl-icd` only finds the
system's `nvidia.icd` with `OCL_ICD_VENDORS=/etc/OpenCL/vendors`, which `fe_molecule.sh` exports
(F136); detection is verified, `mdrun` performance on the GPU was not measured.

Folders: `$MOLECHESTRA_VALIDATION_BASE/validacion_20261111/freesolv/` on the lab server, `~/pruebas_mdprep/freesolv_20261111/` on the GPU station.
