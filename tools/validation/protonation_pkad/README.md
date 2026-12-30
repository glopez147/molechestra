# P4: molechestra protonation against experimental pKa values (PKAD-R)

Question: does the `protonate` stage (pdb2pqr + PROPKA + molechestra's own rules for renaming,
disulphides, F114 metals, chains, insertions) leave each residue in the state that corresponds to
pH 7.4, and does it do so without mapping errors? This is not a validation of PROPKA.

Data: PKAD-R (curated successor of PKAD, Pahari et al. 2019, Database baz024; the original PKAD
site returns 404). Public JSON behind the table at https://compbio.clemson.edu/pkad-r/
(`file?kind=dt&name=PKAD-R-250211.json`). The subset criterion is in the docstring of
`select_pkad.py` and is written to `sel/criterio.txt`.

| Script | What it does |
|---|---|
| `select_pkad.py JSON OUTPUT` | reproducible subset (Main, wild type, no Warning, 6 types, exact pKa, X-ray ≤ 2.5 Å via the RCSB API) |
| `run_one.sh PDB BASE` | downloads the mmCIF and runs `molechestra separate --no-cofactor` + `protonate --ph 7.4`; if molechestra asks for it, retries with `--keep-ions` and then `--ignore-het` |
| `queue_pkad.sh BASE` | every PDB (4 at a time) and the analysis; ends with `rc=` |
| `analyse_pkad.py BASE` | `RESUMEN.txt`, `residuos.tsv`, `discrepancias.tsv` |

Metrics: (0) molechestra state against the one implied by the PROPKA pKa (the direct check of the
mapping), (a) confusion matrix and Cohen's κ against the state expected from the experimental pKa,
(b) RMSD of PROPKA against experiment, compared with Olsson et al. 2011 (JCTC 7:525), and
(c) every unambiguous discrepancy (|pKa_exp − 7.4| > 1) with its cause. 95% CI by bootstrapping
proteins (B = 2000, seed 42).

```bash
# on the lab server
(setsid nohup bash scripts/queue_pkad.sh $MOLECHESTRA_VALIDATION_BASE/validacion_20261111/protonacion_pkad \
    > cola.out 2>&1 < /dev/null &)
```

Exclusions in the analysis (written by `analyse_pkad.py` per class): PDB entries where `protonate`
does not finish (2026-11-11: 1HRC, 1PRW, 2ZTA, because of the crystal's ACE cap; bug reported), Cys
that the crystal has in a disulphide (measured in the reduced form) and positions where the crystal
residue is not the PKAD one (e.g. CSD). Result of 2026-11-11 on the lab server:
`$MOLECHESTRA_VALIDATION_BASE/validacion_20261111/protonacion_pkad/RESUMEN.txt` (copy in `RESUMEN_20261111.txt`,
written by the Spanish version of the scripts).
