# Redocking against the crystal on the Astex Diverse Set (PROJECT.md §14.3)

`molechestra redock` only validates the protocol if the reference is a crystal
ligand from a **different** structure from the one that generated the pose.
These scripts build that experiment on a public subset of the **Astex Diverse
Set** (Hartshorn, Verdonk, Chessari, Brewerton, Mooij, Mortenson, Murray,
*Diverse, high-quality test set for the validation of protein-ligand docking
performance*, J. Med. Chem. 2007, 50, 726-741, doi:10.1021/jm061277y), whose 85
entries are in `astex85.txt`.

## The four steps

| Script | What it does | Input / output |
|--------|--------------|----------------|
| `select_astex.py` | Downloads the mmCIFs from RCSB and the CCD data and applies the criteria below | `astex85.txt` → `screening.csv`, `cif/` |
| `protonate.py` | CCD SMILES → species at pH 7.4 with `obabel -p 7.4` | `screening.csv` → `ligandos.csv` |
| `run_redock.sh` | Per system: `molechestra all --to dock` (box centred on the crystal ligand) + `molechestra redock` | `ligandos.csv` → one directory per PDB |
| `analyse_redock.py` | RMSD table and success rates with a 95 % Wilson interval | `*/redock.json` → `tabla_rmsd.csv` |

```bash
# on the lab server or the GPU station, detached from the session
python3 select_astex.py && python3 protonate.py
setsid nohup bash run_redock.sh ph74 > ph74.out 2>&1 < /dev/null &
python3 analyse_redock.py <variant_dir>
```

`run_redock.sh ccd` repeats everything with the **neutral** CCD SMILES instead
of the species at pH 7.4: the difference between the two runs measures how much
of the error is ligand protonation and not search or scoring.

## Selection criteria (`select_astex.py`, applied BEFORE running)

An Astex Diverse Set entry is included only if it meets **all** of them:

1. Combined resolution (`rcsb_entry_info.resolution_combined`) ≤ 2.5 Å.
2. **A single copy** of the ligand in the asymmetric unit. With two or more,
   the comparison against the crystal is ambiguous and `molechestra redock` compares
   against all the atoms of that resname at once.
3. **No metals**: no atom of a metallic element in the entry (neither in the
   site nor far away). With metals, `separate` aborts on purpose and the
   non-bonded model is a different scientific decision.
4. **No cofactor** or CCD prosthetic group in the entry (`COFACTORS` list).
5. **Unambiguous CCD SMILES**: there is an isomeric canonical SMILES, RDKit
   reads it, it has the same heavy atoms the CCD declares and **no unassigned
   stereocentre** (an undefined centre would make ETKDG pick an arbitrary
   enantiomer and the RMSD would measure that). And, since F144 (2026-11-13),
   the configuration of the SMILES has to be **the crystal's** (InChI layers
   `/b`, `/t`, `/m`, with the crystal stereo taken from the coordinates): the
   CCD SMILES of 1GPK assigns everything and is the enantiomer. 1GPK leaves the
   selection.
6. **Complete ligand in the crystal**: the heavy atoms present are those of the
   CCD (no atoms missing because of disorder).
7. **Non-covalent** ligand (no `_struct_conn` of type `covale` touching it).
8. Between 10 and 50 heavy atoms.

There is no filter on flexibility or on the size of the site: flexibility is
one of the causes of failure the experiment has to measure, not an entry
criterion.

## Docking protocol

The project's own, untouched: `publication` preset (exhaustiveness 32,
20 poses, `energy_range` 4, 3 runs with seeds 42/7961/15880 and a convergence
measurement), 20 Å box (or whatever a long ligand asks for) **centred on the
centroid of the crystal ligand** (`--center-on ligand`), rigid receptor
protonated at pH 7.4 with pdb2pqr/PROPKA, ligand always from SMILES.

The RMSD is the one `molechestra redock` computes: RDKit's `rdMolAlign.CalcRMS`
(symmetry-aware correspondence) over heavy atoms and **without superposition**,
because both molecules are already in the receptor frame. The success
threshold is 2.0 Å, the one in Hartshorn et al. 2007 and the default of
`molechestra.redock.SUCCESS_THRESHOLD`.

## Operating note

On the lab server NTFS (`$MOLECHESTRA_VALIDATION_BASE`) the `dock` stage aborts: `shutil.copy` does a
`chmod` of the destination and that mount does not allow it. That is why
`run_redock.sh` works in `~/redock_astex` (ext4).
