# tools/

Scripts of the scientific validation of molechestra and utilities of the repository. They are **not**
part of the installable package: `pip install molechestra` does not ship them and nothing in
`molechestra/` imports from here. They are kept in the tree because they are the evidence behind the
numbers reported in `PROJECT.md` and `ANALISIS.md`: each campaign can be re-run and checked.

## `MOLECHESTRA_VALIDATION_BASE`

The root under which the working trees of the validation live. Default
`$HOME/mdprep_validation`. Every script reads it as
`"${MOLECHESTRA_VALIDATION_BASE:-${MDPREP_VALIDATION_BASE:-$HOME/mdprep_validation}}"`, so a campaign is pointed at another disk
without editing anything (the former name `MDPREP_VALIDATION_BASE` is still read as a fallback):

```bash
MOLECHESTRA_VALIDATION_BASE=/scratch/molechestra bash tools/validation/freesolv/prepare.sh
```

Inside that root each campaign keeps the layout the scripts expect
(`validacion_20261111/freesolv`, `validacion_20261111/md_metales`, ...). The **input data of each
campaign are not in the repository**: benchmarks, structures, published tables and trajectories
are downloaded or rebuilt following the README of each subfolder, which names the source, the
version and the citation.

## The machines

The measurements were taken on three machines, named here by their hardware, because that is what
a reader can compare against. Their ssh aliases are private and are not written in the tree:

- **the GPU station** (RTX 5080) - production MD and QM.
- **the lab server** (RTX 2080 SUPER) - GPU queue of the validation campaigns, shared.
- **the shared workstation** (RTX 4080) - overflow, shared desktop.

A run that says "measured on the lab server" is reporting provenance of a number, not an address.

The audit that enforces this (`tests/test_f570_no_private_paths.py`) knows the aliases only by
their SHA-256, and also rebuilds what the code builds by joining string literals, so a name split
in pieces is still found (F922).

## Subfolders

- `antimicrobial_library/` - imports the published RESP charges of 54 antimicrobials into the
  parameter library (validation set of the charge protocol).
- `bench_orient/` - benchmark of the membrane orientation of the protein: entries, runs and
  comparison between seeds and between naming schemes.
- `f568/` - campaign on per-leaflet lipid counts by equal leaflet areas (asymmetric bilayers).
- `fes_mcpb/` - Fe-S sites with MCPB: ESP/RESP in solvent, convergence of the ddCOSMO
  discretisation and comparison with the published parameters.
- `heme_metal/` - heme sites (b and c): parameterisation, comparison with the published models
  and the tie-breaking controls.
- `manual_docx/` - generates `MANUAL.docx` from `MANUAL.md`.
- `publish/` - builds the tree of the public repository from a commit of the development one
  (`git archive`, leaving out what `tests/publication_policy.py` marks internal) and scans it for
  private data (`scan_export.py`, plus gitleaks with `gitleaks.toml` when it is installed; the reviewed
  false positives of the scan, each with its reason, are in `scan_allow.txt`). Two steps:
  - the first time, `export_public.sh --init "Name <email>" <commit> <new-directory>` exports,
    scans and makes the single initial commit of the public history (nothing is pushed);
  - after that, `sync_public.sh` brings a later commit to a clone of the public repository: it
    exports and scans it with `export_public.sh` (the clone is not touched if the scan finds
    anything), checks that the clone is on `main`, clean and not behind `origin/main`, and that the
    private commit named by the clone's HEAD is an ancestor of the one being published, replaces
    the clone's tree with the export (deletions included, modes from the private commit), commits
    it with the given author as author and committer and a message that ends with the full hash of
    the exported commit, checks that the committed tree is the export, and pushes only with
    `--push` (never forced). For example, from the development repository:

    ```
    tools/publish/sync_public.sh --patterns <private-patterns-file> \
        --author "Name <email>" --message "<summary of the change>" \
        main <path-to-public-clone>
    ```

    `--help` lists the rest (`--allow`, `--assume-provenance`, `--no-provenance-check`).
- `validation/` - the literature-validation campaigns of `PROJECT.md` §14.3, one subfolder each:
  `freesolv/` (hydration free energies), `metal_controls/` (MD of metal sites), `mmgbsa/`
  (MM/GBSA ranking), `nmr/` (NMR observables), `physics_integrator/` (integrator and ensemble),
  `protonation_pkad/` (protonation against PKAD), `redock_astex/` and `redock_posebusters/`
  (redocking) and `resp_vs_published/` (own RESP charges against published ones).

Three folders of the development repository are internal and are not published (see
`tests/publication_policy.py`): `acceptance/` (inputs of an unpublished project), `presentation/`
(an internal talk) and `sync/` (copies the tree to the lab machines).
