# CLI validation (PROJECT.md §14.3, first block)

`cli_battery.sh` runs on the GPU station the cheap tests that catch defects like
those of F102-F108:

- **A. Fault injection.** Invalid SMILES, wrong charge, a structure that does
  not exist, a chain gap with `--on-gaps abort`, `--protein-h` without H, and
  empty `LIG.frcmod`/`.mol2`/`.lib` or `SYS.inpcrd`, or a truncated `SYS.prmtop`.
  Each case passes only if it gives rc ≠ 0 **and** the log names the cause.
- **B. Re-entry and idempotence.** Each stage twice, `all` twice (identical
  prmtop and inpcrd), `tleap --force` twice (deterministic?), and changing an
  input without `--force` (a flag, or the structure file at the same path). A
  change silently ignored is a FAIL.
- **C. Every option end to end.** `--water` (all 5), `--box-shape box`,
  `--hmr`, `--thermostat/--barostat berendsen`, `--sf vinardo`, `--ion-model`
  (all 4, with TIP3P and OPC on 1CA2 with Zn), and `export` to OpenMM (run on CPU
  for a few steps) and GROMACS (files only: the GPU station has no `gmx`). Each system
  reaches pmemd with `smoke.sh`: three-step minimisation and 1000 steps of
  `heat.in`, with its own inputs.

Systems: crambin `1CRN` + ethanol (small, no metals) and a copy of
`~/pruebas_mdprep/campania/s_1CA2_zn` (paths can be changed with `CRN_CIF` and `CA2_DIR`).

```bash
# on the GPU station, detached (ends with an rc= line)
setsid nohup bash ~/Escritorio/mdprep/tools/validation/cli_battery.sh \
    ~/pruebas_mdprep/bateria_<date> > bateria.out 2>&1 < /dev/null &
```

The result is left in `<dir>/resultados.tsv` (case, OK/FAIL/INFO, detail). Each
real FAIL is recorded as an `F-NN` finding in `ANALISIS.md`, with its test.
