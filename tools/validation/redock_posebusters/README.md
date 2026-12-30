# PoseBusters on the redocking, and the full Astex (PROJECT.md §14.3)

Second pass over `tools/validation/redock_astex/`: the **PoseBusters**
criterion is added to the RMSD against the crystal and n is widened.

Source of the criterion: Buttenschoen, Morris, Deane, *PoseBusters: AI-based
docking methods fail to generate physically valid poses or generalise to novel
sequences*, **Chem. Sci. 2024, 15, 3130**, doi:10.1039/d3sc04185a. A prediction
counts as good if it has **RMSD ≤ 2 Å AND is "PB-valid"** (it passes every check
of their Table 4: chemical validity, intramolecular validity -bond lengths and
angles, planarity, internal clashes, energy ratio- and intermolecular validity
-minimum distance and volume overlap with protein, cofactors and waters-).

Published figures for **AutoDock Vina on the Astex Diverse Set** (85 complexes,
**cubic box of 25 Å** centred on the **geometric centre of the heavy atoms of
the crystal ligand**, their Table 3): **58 % RMSD ≤ 2 Å** and **56 % RMSD ≤ 2 Å
and PB-valid** (checked in the text of the paper, not invented).

## The scripts

| Script | What it does | Where it runs |
|--------|--------------|---------------|
| `install_pb.sh` | **separate** conda env `pbval` with `posebusters` (the `molechestra` env is not touched) | the lab server |
| `export_sdf.py` | from an `molechestra redock` directory takes out `pb/{cristal,pose_top1,pose_best}.sdf` + `proteina.pdb` | `molechestra` env |
| `run_pb.sh` | exports and runs `bust` (redock mode) over every system of a variant → `pb_top1.csv`, `pb_best.csv` | the lab server |
| `prepare_pb25.py` | plan of the widened Astex: one copy of the ligand per entry, its geometric centre, SMILES at pH 7.4 and the A/B/C stratum | `molechestra` env |
| `run_pb25.sh` | the molechestra protocol with `--box 25,25,25` and the centre of the crystal ligand, 6 cores | the lab server |
| `rescue_backbone.py` | takes out of the mmCIF the chain residues with a mutilated backbone (what makes pdb2pqr abort) | `molechestra` env |
| `analyse_pb.py` | rates for RMSD ≤ 2 Å, PB-valid and both together, with **Wilson 95 % CIs**, per stratum, and which checks fail | `pbval` env |
| `job_chain_pb.sh`, `job_chain_rescue.sh` | chain everything detached from the session and leave `RESUMEN.txt` only when finished | the lab server |

```bash
bash install_pb.sh                                   # once
bash run_pb.sh ~/redock_astex/ph74 ~/redock_astex/ccd
python3 prepare_pb25.py <redock_astex_sel> ~/redock_pb25
(setsid nohup bash run_pb25.sh > pb25.out 2>&1 < /dev/null &)
(setsid nohup bash job_chain_pb.sh  > cadena_pb.out  2>&1 < /dev/null &)
```

## Decisions of the widening (and their limits)

The conservative criterion of `redock_astex` left 21 entries out of 85. Here
**84** are included: the only one left out is **1S3V**, whose CCD SMILES has an
unassigned stereocentre (ETKDG would pick an arbitrary enantiomer and the RMSD
would measure that). Since F144 (2026-11-13) `prepare_pb25.py` also requires
the configuration of the SMILES to be the crystal's (InChI layers `/b`, `/t`,
`/m`, crystal stereo taken from the coordinates of the copy used): that
excludes **1GPK** (`/m0` vs `/m1`) and **1OF6** (`/m1` vs `/m0`), which in the
previous run were included and gave an RMSD that did not measure the protocol.
To get there, **without touching the code of `molechestra/`**:

* **several copies of the ligand**: ONE is used (the first chain/seqid with
  every heavy atom of the CCD), written to `refs/<PDB>.pdb`, as the box centre
  (`--center-xyz`) and as the reference of `molechestra redock` (`--redock-ref`).
  The centroid of all the copies, which is what `--center-on ligand` would do,
  falls in no active site.
* **metals**: `--keep-ions` (non-bonded 12-6 model of Li/Merz); they stay in
  the docking receptor, like the *inorganic cofactors* of PoseBusters.
* **organic cofactor** (HEM, NAP, FAD, ADP, SAH, PLP, H4B…): in apo mode molechestra
  **discards** it from the receptor. The site is left incomplete and the
  comparison with PoseBusters, which does include it, **is not direct**. Hence
  the strata:

| stratum | what it is | comparable with Vina's 58 % |
|---------|-----------|------------------------------|
| A | no metal and no organic cofactor | yes |
| B | with metal, no organic cofactor (`--keep-ions`) | yes |
| C | with organic cofactor (molechestra discards it) | **no**, reported apart |

## Conventions of the analysis

* Everything without hydrogens (`Chem.RemoveHs`) in pose, crystal and protein:
  the `molecular_formula` check of PoseBusters compares the formula of the pose
  against that of the crystal, and the crystal carries no H. PoseBusters adds
  the H it needs.
* The protein PoseBusters sees is `protein_raw.pdb` (the crystal one, without
  ligand or waters), which is the preparation of the paper ("removing solvent
  and the ligand of interest").
* `pose_top1` = pose 1 of Vina (the best by score, the one the pipeline would
  use); `pose_best` = the one with the lowest RMSD of the 20 (it measures the
  search and not the ranking). Both are reported.
* The 95 % CI is **Wilson's**, which is the one that corresponds to a binomial
  proportion with small n.
* PB-valid = AND of the 27 boolean tests of the `bust` report, without the RMSD
  one.
