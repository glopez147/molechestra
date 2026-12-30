# P7: protein prepared by molechestra against NMR observables

Narrow goal: that a small protein built with molechestra (ff14SB + TIP3P, project defaults)
reproduces ³J(HN,Hα) and N-H S² with the known quality of the ff99SB family. It serves to
detect preparation errors (protonation, termini, box, salt), not to assess the force field.

## Systems
| system | PDB | preparation pH | why |
|---|---|---|---|
| ubiquitin | 1UBQ (X-ray, 1.8 Å) | 4.7 | pH of the Wang & Bax 1996 and Tjandra 1995 (BMRB 6470) samples |
| GB3 | 2OED | 7.4 (default) | the pH of the Vögeli 2007 sample was not checked; GB3 has no His |

Lindorff-Larsen 2012 started from 1D3Z and 1P7E (NMR structures); here crystal structures are
used to exercise molechestra's normal path. MD temperature 300 K (default); the ubiquitin ³J were
measured at 30 °C and the S² at 300 K.

MD: 3 replicas × 100 ns, HMR (4 fs), 20 ns segments, one frame every 10 ps (`--ntwx 2500`), `--ntwprt off`.
The rest: molechestra defaults (10 Å octahedron, 150 mM NaCl with the F111 salt, Langevin 2 ps⁻¹, MC).

## No "protein only" mode
molechestra required `--smiles` (ligprep) and `validate` required 1 ligand copy
(`--n-lig-copies 0` became 1). `prep_nmr.sh` works around it like this: it builds up to `assemble`
with a filler ethanol (AM1-BCC, cheap docking), removes the `LIG` lines from `complex.pdb` (keeping
`complex_con_LIG.pdb`), re-enters with `--from tleap --to tleap` and writes `md-inputs`. `validate`
is run anyway and its log must fail ONLY because of "ligand copies LIG=0" ("copias de ligando
LIG=0" in the Spanish-era logs). `--keep-waters` is `none` by default, so the filler ligand does
not displace crystal waters.

## Experimental data (the tables are built with `exp_data.py`)
- Ubiquitin ³J(HN,Hα): Wang & Bax, JACS 118:2483 (1996), SI Table 3, CT-HMQC-J column
  (n = 63). The SI (ACS figshare, file 5747991) is a scan: `pdftotext -layout`, and the
  parser fixes the OCR of the labels and checks them against the sequence. **The ACS SI is not
  redistributed: the table does not go into the repo** (it stays on the lab server in `rmn/datos/`).
- Ubiquitin N-H S²: BMRB 6470 (Tjandra, Feller, Pastor & Bax, JACS 117:12562, 1995), n = 63.
- GB3 ³J(HN,Hα): `GB3.cco` from Vögeli et al., Data in Brief 5:99 (2015), CC BY (values from
  Vögeli et al., JACS 129:9377, 2007), n = 49. No downloadable GB3 S² table was found
  (BMRB 5839, Hall & Fushman 2003, only has R1/R2/NOE): GB3 goes with ³J only.

## Karplus and S²
- ³J = A cos²θ + B cosθ + C, θ = φ − 60°. Main set `vogeli2007`: A = 8.754, B = −1.222,
  C = 0.111 (coefficients inside `GB3.cco`; Vögeli 2007, the set cited by Lindorff-Larsen
  2012). Secondary `wangbax1996`: 6.98/−1.38/1.72 (Wang & Bax 1996, Table 1, NMR/X-ray).
- Static control: with the 1UBQ φ and `wangbax1996_xray` (6.64/−1.43/1.86) the control gives **0.745 Hz**
  (n = 63, no exclusions). That is the floor, not a failure: **the free fit of A, B and C on the
  crystal φ recovers the Table 1 coefficients (minimum rms 0.744 over n = 63)**, so the φ
  convention and the parser are verified and no three-parameter Karplus goes below that with
  these residues (F164). With `--exclude 2,73,74` (old spelling `--excluir`, still accepted), the
  residues Wang & Bax leave out for flexibility (SI, table 2, note e), n = 60, rms 0.708 and mean
  absolute error 0.531. That 0.531 is the paper's «0.53 Hz»: it is a mean absolute error, not an
  rms. If the control departs from 0.745 (n = 63) or from 0.708/0.531 (n = 60), look at the parser
  or the φ convention.
- S² = 3/2 Σ⟨uₐu_b⟩² − 1/2 per window, after fitting the CA (ubiquitin 1-70, GB3 1-56).
  Windows of 2, 5, 10 ns and the whole replica: a sensitivity sweep. Lindorff-Larsen took the
  correlation function "at times close to the experimental τc", without giving the number. No
  τc was chosen here.
- Uncertainty: mean ± SD across replicas and 95% CI with Student's t (n = 3, 2 dof).

## Published reference (read off the plot, approximate)
Lindorff-Larsen 2012, Fig. 1, ff99SB-ILDN: ubiquitin ³J RMSD ≈ 0.6 Hz and S² RMSD ≈ 0.045; GB3
³J ≈ 0.47 Hz and S² ≈ 0.07. The ³J RMSD combines HNHA, HNCO, HNCB (and HACO for ubiquitin): it is
not the same number as HNHA alone. ff14SB is not in that paper.

## Files
- `exp_data.py`: builds `ubq_3j_hnha.tsv`, `ubq_s2.tsv` and `gb3_3j_hnha.tsv` from the sources.
- `prep_nmr.sh`: CPU preparation (the lab server, 2 cores) + static controls.
- `P7_nmr.sh`: GPU queue job (`cola_gpu/pendientes/`): MD and analysis → `rmn/RESUMEN.txt`.
- `analyse_nmr.py`: `control` (static structure) and `system` (MD, alias `sistema`; uses cpptraj
  to extract N/CA/C/H with autoimage and fitting, and numpy for φ, ³J and S²).
