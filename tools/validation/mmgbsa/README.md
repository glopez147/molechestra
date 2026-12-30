# Does molechestra's MM/GBSA rank known affinities? (P6, PROJECT.md §14.3)

End-to-end test of the whole pipeline —preparation + MD + `analyze
--mmgbsa`— against a set of ligands with published experimental affinity.

Sources of the design:

* Hou, Wang, Li, Wang, *Assessing the performance of the MM/PBSA and MM/GBSA
  methods. 1*, J. Chem. Inf. Model. 2011, 51, 69-82,
  doi:[10.1021/ci100275a](https://doi.org/10.1021/ci100275a). 59 ligands in 6
  proteins; the Onufriev-Case GB (GB_OBC1, which is `igb=2`, the molechestra
  default) was the best at ranking. Its MM/GBSA **r** per system ranges from
  **0.35** (cytochrome c peroxidase) to **0.93** (avidin). It does not include
  p38α: the comparison is against the range of the method, not the same target.
* Genheden, Ryde, *The MM/PBSA and MM/GBSA methods to estimate ligand-binding
  affinities*, Expert Opin. Drug Discov. 2015, 10, 449-461,
  doi:[10.1517/17460441.2015.1032936](https://doi.org/10.1517/17460441.2015.1032936):
  **many short independent simulations** are better than one long one.
  Hence the 5 replicas × 2 ns.
* Ranking statistics: Hahn et al., *Best practices for constructing,
  preparing, and evaluating protein-ligand binding affinity benchmarks*,
  LiveCoMS 2022, 4, 1497,
  doi:[10.33011/livecoms.4.1.1497](https://doi.org/10.33011/livecoms.4.1.1497):
  Kendall τ-b and Spearman ρ with a 95% CI by bootstrap over the ligands.

## The set and why (criterion fixed BEFORE running)

**p38α MAP kinase (MAPK14)**, 12 of the 29 `p38` ligands of the
[OpenFF protein-ligand-benchmark](https://github.com/openforcefield/protein-ligand-benchmark).
The full criterion, with the table of the set, is written to `set/SELECCION.md`
when `prepare_set.py` runs. In short:

1. IC50 ± error from **a single** publication and **a single** assay
   (doi:10.1021/jm101423y). Mixing papers or assays would make the correlation
   measure the spread between assays.
2. **No metals** and **no cofactor** anywhere in the entry.
3. **A single protein chain**. This and point 2 rule out the other
   candidates with ≥ 10 ligands and a single DOI: cdk2/1H1Q is CDK2 + cyclin A2,
   cdk8/5HNB is CDK8 + cyclin C, thrombin/2ZFF is 3 chains + Na⁺, eg5/3L9H
   has ADP, pde2/6EZF has Zn and Mg, pfkfb3/6HVI has F6P and POP.
4. **Neutral ligands** (in ptp1b and mcl1 the 22 and 25 ligands are anionic, the
   case where MM/GBSA does worst).
5. 347 residues, ~46k solvated atoms: it fits the GPU budget.
6. There is a **reference pose** for each ligand in the receptor frame.

Receptor: the benchmark one, derived from the **3FLY** crystal (1.80 Å) with the
internal 2-residue chain gap (184-185) already modelled and ACE/NME caps. Checked
against `files.rcsb.org/download/3FLY.cif`: the CA match the crystal within
~0.1 Å, so the reference poses are in the crystal frame. The benchmark receptor
is used instead of the raw .cif **on purpose**: with `--on-gaps model` each
system would rebuild its own loop and the 12 receptors would not be
identical, which is exactly the confounder to avoid in a ranking.

**The pose is not a crystal pose.** The benchmark poses come from Glide with a
core restraint (`s_glide_core_constrain_type` in the SDF), not experimental
coordinates ligand by ligand. And molechestra does not accept an external pose
(closed decision: the docking ligand always comes from the SMILES). So the
pose is chosen **by docking and keeping the one with the lowest RMSD to that
reference** (`molechestra redock --redock-ref`, `choose_pose.py`), and the ligand is
**discarded** if none of the 20 poses is within ≤ 2.0 Å (the Hartshorn 2007
threshold, that of `molechestra.crossdock.SUCCESS_THRESHOLD`): without the right pose
MM/GBSA does not measure what we want to compare.

## The steps

| Script | What it does | Where |
|--------|----------|-------|
| `prepare_set.py` | Downloads the benchmark and builds `set/` (lista.tsv, ref/*.sdf, receptor.pdb, centro.txt, SELECCION.md) | PC |
| `prep_p38.sh` | Per ligand: `molechestra all --to dock` + `molechestra redock` + `choose_pose.py` + `molechestra all --from param --to md-inputs --use-pose N` | the lab server, 4 cores |
| `choose_pose.py` | From `redock.json`, the pose with the lowest RMSD; 0 = excluded | the lab server |
| `gen_queue.py` | Writes `P6_p38_1.sh` and `P6_p38_2.sh` for the single GPU queue | PC |
| `analyse.sh` | `molechestra analyze --analyses mmgbsa --mmgbsa-interval 10` and `--analyses rmsd` per complex, then the summary | the lab server, CPU |
| `summary_p6.py` | `RESUMEN.txt`: ΔG_MMGBSA ± error between replicas, Kendall τ-b, Spearman ρ and Pearson r with a bootstrap 95% CI | the lab server or PC |

```bash
# PC
python3 prepare_set.py && python3 gen_queue.py set/lista.tsv
# the lab server (detached from the session)
(setsid nohup bash prep_p38.sh > prep.out 2>&1 < /dev/null &)
cp cola/P6_p38_*.sh $MOLECHESTRA_VALIDATION_BASE/validacion_20261111/cola_gpu/pendientes/
# the last job of the queue launches analyse.sh by itself
cat $MOLECHESTRA_VALIDATION_BASE/validacion_20261111/mmgbsa/RESUMEN.txt
```

## Protocol

The project one, with nothing changed except what is stated: ff14SB + TIP3P +
Joung-Cheatham ions, 10 Å truncated octahedron, 150 mM salt, GAFF2, Langevin
(`gamma_ln` 2) + MC barostat, equilibration 5→2→1→0.5→0 kcal/mol, MM/GBSA
`igb=2` + `mbondi2` with `saltcon` 0.150 M and **one run per replica**.

Two departures from the defaults, both deliberate and both the same for the 12
ligands (a common bias does not change a ranking):

* **`--am1bcc`**: the lab server env has no Psi4, so the RESP HF/6-31G(d) that has
  been the default since 2026-09-28 cannot be used.
* **5 replicas × 2 ns with `--hmr`** (dt 4 fs) instead of 3 × 50 ns, which is what
  Genheden & Ryde recommend and what fits the budget: 12 × (5 × 2 ns +
  5 × 0.6 ns of heating and equilibration) ≈ 156 ns.

## What this test can and cannot conclude

The MANUAL itself warns that in 3ZDN_RR the **range between replicas was 5.3
kcal/mol**, larger than almost any difference one may want to measure. The
experimental range of this set is **3.81 kcal/mol** (IC50 from 1 to 594 nM). That
is: it is perfectly possible that the honest result is "it does not rank", and in
that case the number that matters is not τ but the range between replicas
compared with the range of the set. `RESUMEN.txt` prints both.

## Finding made while building this

`--center-xyz` **is silently ignored** unless `--center-on xyz` is passed as
well: `s01_separate` resolves `mode = a.center_on or ("pocket" if apo)`, so
in apo mode the box goes to the fpocket cavity even though the user gave an
explicit centre. Measured: with `--center-xyz 21.779,10.497,31.381` the
log said `caja #1 | centro=[19.755, 17.623, 29.289] (fpocket: cavidad #1)`,
7.6 Å away from what was asked. It contradicts "nothing silent" (PROJECT §2).
Nothing was changed; it is reported.
