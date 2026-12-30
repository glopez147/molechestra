# cofactors/ — parameter library

This folder is molechestra's **parameter library** (README §6, MANUAL §9).

```
cofactors/
  published/            # parameters from the LITERATURE (Ryde, Walker, Suhnel,
                        #   Stuchebrukhov), already parameterised residues and
                        #   metal packages; they are distributed with molechestra
  ligands/<KEY>/        # ligands parameterised by 'param' (automatic)
  cofactors/<KEY>/      # cofactors parameterised by 'param' (automatic)
                        #   or registered with 'molechestra params --add'
  structures/<KEY>/     # 3D geometries of ligands (they fix the atom names)
  residues/<KEY>/       # modified amino acids and covalent adducts
  metal_mcpb/<KEY>/     # metal sites built with MCPB.py + Psi4
  nadph.prep / nadph.frcmod / nadph.map / nadph.json   # the NADPH template
```

- Everything `param` computes is stored and **reused**: the key identifies the
  species (InChIKey or resname, charge, force field, **charge level**
  `resp`/`abcg2` and, for cofactors, number of atoms), e.g.
  `LIG-<InChIKey>-qp1-gaff2-resp` or `ndp-qm4-gaff2-resp-n74`. To switch it off:
  `--no-param-cache`. To recompute: `--refresh-params`.
- **`published/`** is used by name (`--cofactor nadph-ryde`); `molechestra params
  --list` lists it with its citation. Provenance and name traps in
  `published/README.md`.
- A package of your own is registered once and then used by name, instead of
  repeating `--cofactor-prep/--cofactor-frcmod/--cofactor-map/--cofactor-lib-resname`:

  ```bash
  molechestra params --add my_cofactor --cofactor-prep X.prep --cofactor-frcmod X.frcmod \
                --cofactor-map X.map --cofactor-lib-resname RES --cofactor-charge -2
  molechestra params --list
  ```

- A cofactor stored as loose files (`<name>.prep/.frcmod/.map`) can carry a
  `<name>.json` sidecar with `lib_resname`, `charge`, `reactive` and `note`
  (see `nadph.json`).

Another location: `--params-dir DIR` or `$MOLECHESTRA_PARAMS_DIR` (useful if molechestra
ended up installed somewhere that cannot be written to; the fallback is
`~/.molechestra/cofactors`).

---

## What molechestra needs per cofactor (if you pass it parameters of your own)

1. **Source of parameters**: Amber-style `.prep` + `.frcmod`, or `.lib` + `.frcmod`.
2. **Residue name** in the `.prep`/`.lib` (`--cofactor-lib-resname`, e.g. `NPH`).
3. **Atom name map** structure→prep (`--cofactor-map`), or identity.
4. **Net charge**.
5. **Centre/reactive atom** (`--center-atom` / `--cof-reactive`, e.g. `C4N`).

Without parameters of your own none of this is needed: `param` reads the
chemistry from the `_chem_comp_bond` of the mmCIF and parameterises the
cofactor on its own (GAFF2 + RESP).

## The NADPH template (`nadph.*`)

- `nadph.map` — **included and verified** (the exact map of §8.3 of the
  protocol): NPH (Ryde's prep) ↔ NDP (PDB), 48 heavy atoms.
- `nadph.prep`, `nadph.frcmod` — **documented PLACEHOLDERS**, on purpose:
  their values are not in the specification and fabricating them would be
  incorrect. `tleap` **aborts** if they are ever used. Ryde's real parameters
  (NADPH `NPH`, charge −4; Ryde, *Proteins* **21** (1995) 40; *J. Comput.
  Chem.* **17** (1996) 1326) come in `published/nad-ryde/`:

```bash
molechestra all ... --cofactor-resname NDP --cofactor nadph-ryde
```
