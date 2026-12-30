# molechestra and ProPrep: membrane systems

[ProPrep](https://github.com/mjgplab/proprep) (MIT license) is an interactive,
prompt-driven workflow manager for preparing proteins and metalloproteins for
Amber MD and QM/MM; a version of it ships with AmberTools 26. molechestra is a
non-interactive CLI pipeline (protein + cofactor + ligand from SMILES, docking,
parameterisation, AMBER inputs). The two overlap where both build a
protein-in-bilayer system with packmol-memgen and Lipid21. This page compares
only that overlap, point by point, with the file each statement comes from.

**Versions compared.** ProPrep **v1.23.0** (tag `v1.23.0`, commit `a8b0b0d`,
the latest release when this page was written) and, where noted, ProPrep
**1.0.0** as installed by AmberTools 26 (`pip show proprep`). molechestra: this
repository. Where a row says ProPrep has no such step, it means the step was not
found in `src/proprep/` at `v1.23.0`, not that it cannot be done by hand.

## Summary table

| Topic | ProPrep v1.23.0 | molechestra |
|---|---|---|
| Lipid compositions | Built from packmol-memgen's lipid database or a raw lipid string. The ten preset compositions were removed in 1.18.0 because they had "no literature source behind them" (CHANGELOG, 1.18.0, *Removed*). | No presets. The user gives the lipids and, for a mixture, `--membrane-ratio`; without a ratio molechestra aborts (MANUAL §6.6). Both tools leave the composition to the user. |
| Asymmetric bilayers | Supported: `LIPIDS//LIPIDS` from the builder menu or a raw string (`membrane_prep/membrane_builder.py`). | Supported: `--membrane A:B//C:D:E --membrane-ratio ...`. After packing and in `validate`, molechestra also reports the area per molecule of each leaflet and its mismatch with packmol-memgen's tabulated areas (report only, never aborts; MANUAL §6.6, "Asymmetric bilayers"). |
| Protein orientation | MEMEMBED (with its algorithm and barrel options), PPM3, or pre-oriented input (`membrane_prep/membrane_config.py`). Since 1.22.0 ProPrep runs PPM3 itself and moves the complete structure as a rigid body (CHANGELOG, 1.22.0). | MEMEMBED, or `--membrane-preoriented` for a structure already in the membrane frame (e.g. from OPM). PPM3 is not offered. |
| Check against OPM | Since 1.23.0, when PPM3 orients a PDB entry that OPM holds, the placement is compared with OPM's (same way up, angle between normals, depth); report only, needs internet (`membrane_prep/opm_check.py`; CHANGELOG, 1.23.0). | Not available. |
| Protein in one leaflet only | Since 1.23.0, a warning when packmol-memgen reports protein volume in one leaflet only (`membrane_prep/packmol_runner.py`, `_LeafletVolumes`). | Not available. |
| Packing quality | Packing progress is shown loop by loop. An "ENDED WITHOUT PERFECT PACKING" outcome is reported as packmol-memgen's normal outcome; the message says "the close contacts left in it are for the minimization to relax" (`membrane_prep/packmol_progress.py`). No measurement of interatomic contacts in the packed file was found in `membrane_prep/`. | The packed coordinates are measured: if two heavy atoms of different molecules are closer than 1.5 Å (the same cut-off as `validate`), the run aborts, once on the packed PDB and again after `tleap` with the minimum-image convention (ANALISIS F234, F540; MANUAL §6.6). The advice on abort (`--membrane-lip-offset 1.2 --membrane-nloop 200`) is what was measured to pack clean on one asymmetric 1AFO system, n = 1 per variant (F565). |
| Background salt | packmol-memgen's `--salt` (plus `--saltcon` when it is not 0.15 M, and `--salt_override`); default ions K⁺/Cl⁻ (`membrane_prep/membrane_config.py`). packmol-memgen counts the neutralising counterions inside that concentration (its `main.py`, AmberTools 26), so a charged system gets fewer background pairs than the nominal concentration suggests. | packmol-memgen only neutralises; the background pairs are added in the `tleap` stage as N = round(`--salt-mM` × waters / 55 500) on top of the counterions, the same rule as for a water box (ANALISIS F569; MANUAL §6.6, "Counterions and salt"). |
| Force field and water | Lipid21 by default, Lipid17 selectable; the water model is a user choice passed to packmol-memgen as `--ffwat` (`membrane_prep/membrane_config.py`; CHANGELOG, 1.22.0). | Lipid21 with TIP3P by default: Lipid21 was parameterised and validated with TIP3P (Dickson et al., JCTC 2022, doi:10.1021/acs.jctc.1c01217). SPC/E, TIP4P-Ew, OPC or OPC3 only with `--membrane-allow-unvalidated-water`, each with its own ion set, and the run then declares the combination unvalidated in the log, `validation.json` and methods. packmol-memgen's `--ffwat` is only used by its own `--parametrize` (its `main.py`, AmberTools 26), so the water is set by molechestra's `tleap`. Lipid17 is not offered: AmberTools 26 installs it under `dat/leap/cmd/oldff/`, and the Amber lipid page calls Lipid21 "the latest and recommended lipid force field" (ANALISIS F665, F666; MANUAL §6.6). |
| Membrane minimisation | Built-in workflow `membrane_minimization`: a restrained stage and an unrestrained one. The restrained stage is described as relaxing "water, ions, and lipid tails", but its mask, `(!:WAT,Na+,Cl-,K+,Cs+ & !@H=) \| @P31`, selects every non-solvent heavy atom, lipid tails included (`md_templates/builtin/membrane_protein/00_restrained_minimization.mdin`, `md_workflows/builtin/membrane_minimization.json`; identical in 1.0.0). | Three minimisations: the first two hold the solute and the lipids; from the third on, the restrained stages hold only the solute (Amber tutorial 38; MANUAL §6.6, "The MD protocol of a membrane system"). |
| Barostat | The MD wizard offers semi-isotropic pressure scaling as a user choice (`md_prep/amber_wizard.py`); the built-in staged-equilibration templates use isotropic scaling (`ntp = 1`). | With `--membrane`, semi-isotropic `ntp=3`, `csurften=3`, Berendsen, as in the Lipid21 paper, set automatically (MANUAL §6.6). |
| Bilayer equilibration | No built-in membrane equilibration workflow (the built-in membrane workflow is the minimisation above). | After the restrained ramp, one NPT stage without positional restraints, 5 ns by default (`--membrane-eq-ns`), following Amber tutorial 38; stated as a floor, not a guarantee (ANALISIS F566; MANUAL §6.6). |
| Area plateau check | No area-per-lipid time series or plateau check found in `md_prep/`. | `analyze` checks whether the *xy* area reached a plateau in the bilayer stage and in production, and warns if not. The decision rule is molechestra's own (no published drift threshold exists) and its error rates are measured and documented (ANALISIS F567, F605; MANUAL §8). |
| Other packmol-memgen options | Exposed: curvature, double bilayers, solvent mixtures, charge imbalance, fixed box dimensions, time limit, live packing progress (`membrane_prep/membrane_config.py`, `membrane_builder.py`). | Exposed: fixed box dimensions (`--membrane-dims`, with a check that the solute stays at least the 10 Å cutoff away from its own periodic image) and a time limit (`--membrane-time-limit`, coreutils `timeout`; it is not a packmol-memgen option in ProPrep either). Not exposed: curvature, double bilayers with charge imbalance and solvent mixtures, because molechestra's leaflet QC, area per lipid, salt rule and plateau check assume one flat bilayer in water; what each would need is in ANALISIS F669. Live progress does not apply: molechestra writes the packing log to a file and passes `--noprogress`, as packmol-memgen's help recommends for that case. Also passed: lipids, ratio or counts, distances, `--lip_offset`, `--nloop`, `--pbc` (MANUAL §6.6). |

## Scope beyond membranes

The tools are built for different uses. ProPrep is interactive, records every
answer for replay and batch templates, and covers structure repair with
MODELLER, PROPKA protonation, redox-site templates, a reimplementation of the
MCPB.py methodology, and QM/MM and ONIOM set-up (ProPrep README, "What it
does"). molechestra is a non-interactive pipeline whose state between stages is files
on disk, and covers docking of a ligand given as SMILES, RESP or AM1-BCC
parameterisation, a published-parameter library and post-MD analysis (this
repository's README). Neither list is a ranking: a membrane project may need
PPM3 orientation and the OPM check (ProPrep), or the contact measurement, the
salt convention, the bilayer stage and the plateau check (molechestra).

## Sources

- ProPrep repository, tag `v1.23.0` (commit `a8b0b0d`): `README.md`,
  `CHANGELOG.md` (sections 1.18.0, 1.22.0, 1.23.0), `src/proprep/membrane_prep/`
  (`membrane_config.py`, `membrane_builder.py`, `packmol_progress.py`,
  `packmol_runner.py`, `opm_check.py`), `src/proprep/md_templates/builtin/membrane_protein/`,
  `src/proprep/md_workflows/builtin/membrane_minimization.json`,
  `src/proprep/md_prep/amber_wizard.py`.
- ProPrep 1.0.0 as installed with AmberTools 26: the same minimisation template
  and mask; `--salt`/`--saltcon` in `membrane_prep/membrane_config.py`.
- packmol-memgen (AmberTools 26) `main.py`: the salt computation quoted in
  ANALISIS F569.
- molechestra: [`MANUAL.md`](../MANUAL.md) §6.6 and §8; [`ANALISIS.md`](../ANALISIS.md)
  F234, F540, F565, F566, F567, F569, F605, F665-F672.
