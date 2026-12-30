# `published/residues/` — modified amino acids parameterised by molechestra

This folder is **different from its sibling `published/`**. There you find
parameters taken from the literature; here you find parameters **molechestra
computed** and that are distributed with the package so that the calculation
does not have to be repeated.

They are published for three reasons: running `antechamber`/`sqm` on an adduct
of 111 atoms takes minutes (optimising in the gas phase, more than 45), the
result is deterministic, and this way anybody can reproduce or audit the
systems we prepare.

> **They are not literature parameters**: molechestra computed them, at the charge
> level of ff14SB (RESP HF/6-31G(d)). For LLP there is
> a published set of a higher level (see below). If you are going to publish
> energies, read the table of alternatives before using these.

---

## Levels of accuracy

Each entry has a **level**, and `param` uses the most accurate one it finds:

| level | charges | how much it costs to compute |
|---|---|---|
| `resp` | **two-stage RESP on the HF/6-31G(d) ESP**, which is the level ff14SB was fitted at. Psi4 for the ESP + AmberTools' `respgen`/`resp` for the fit | minutes to hours |
| `abcg2` | AM1-BCC/ABCG2 on GAFF2: a fast approximation to RESP — it is the **backup** | seconds |

The level is in the key (`...-gaff2-resp-...` against `...-gaff2-abcg2-...`) and
in `index.json`. `molechestra params --list` marks it with `***`.

**If an entry was superseded by another one of the same residue at a more
accurate level, it is withdrawn** and noted in `index.json → superseded`, with
how to recompute it. With both of them there, `param` would never pick the
lower one. The real backup is not that file but the **recipe**: a residue
without a RESP set gets AM1-BCC on the fly.

At the `resp` level, two differences with the recipe below that are not the
level of theory:

- the backbone charges (**N, H, C, O**; not CA/HA) go in as a **restraint of
  the fit** instead of being overwritten afterwards, so the side chain is not
  deformed to plug an accounting hole and `correccion_carga` is **0**;
- the two ACE/NME caps are forced to **add up to zero separately**, which is
  what leaves the residue with an integer charge.

It is validated against ACE-ALA-NME, where ff14SB publishes the answer: the
charge of the methyl group agrees to **0.0001 e**. The detail and the declared
limits (a single conformation, a single orientation, the CA up to ~0.15 e off
ff14SB) are in PROJECT.md §5.18.

---

## How they were generated (level `abcg2`, the backup)

The recipe is in `molechestra/modres_param.py` and documented in PROJECT.md §5.14 and
§5.16. In short, for each residue:

1. The residue is taken **from the crystal** and given ACE/NME caps built with
   the atoms of the real neighbours (CA/C/O of the previous one, N/CA of the
   next one): the geometry of the junction is not invented.
2. The chemistry comes from the `_chem_comp_bond` block of the RCSB mmCIF (bond
   orders from the Chemical Component Dictionary) plus the **protonation
   variant** chosen from the catalogue of `modres.py`, which is where the
   literature is. If the resulting charge is not the one the variant declares,
   molechestra aborts.
3. `antechamber` with **GAFF2** and **ABCG2** charges on the capped molecule
   (`-j 5 -dr no`, so that it respects the bond orders and does not perceive
   them again).
4. **The backbone goes to ff14SB**: N, H, CA, HA, C, O take the types
   (N, H, CX, H1, C, O) and the **charges of the parent amino acid read from
   AmberTools' `amino12.lib`**. That way the phi/psi of the residue uses the
   same torsions as the rest of the protein. The difference from the integer
   charge is spread over the side chain and noted in `correccion_carga`.
5. `parmchk2 -a Y` **and it is filtered**: the terms whose types are all from
   ff14SB are discarded, because loaded after the force field they would
   redefine the peptide bond of the **whole** protein (see F39 in ANALISIS.md).
6. `tleap` with `head`/`tail`/`connect0`/`connect1` and `restype protein` → `.lib`.

### And what changes at the `resp` level

Only steps 3 and 4, and 4 is the one that matters most:

- **3′.** The ESP is computed with **Psi4** at HF/6-31G(d) on the capped
  molecule, and the two-stage RESP fit (qwt 0.0005 and 0.001) is done by
  **AmberTools' `respgen` and `resp`** — the programs AMBER's charges were
  derived with. The ABCG2 charges are computed all the same, because they give
  the GAFF2 types along the way, but they are discarded.
- **4′.** The backbone **is not overwritten afterwards: it goes in as a
  restraint of the fit**. **N, H, C and O** are fixed (not CA/HA, which in
  ff14SB vary from residue to residue) to their ff14SB values, and each cap is
  forced to add up to zero. That is why a `resp` residue has
  `correccion_carga = 0` and its side chain is not deformed to plug an
  accounting hole.

Fixing CA/HA as well has been measured and is worse: in sulfinic Cys it pushed
the CB from −0.485 to **−1.182 e**.

Steps 1, 2, 5 and 6 are the same, and the `.frcmod` comes out identical.

**The ABCG2 charges are computed on the crystal geometry**
(`sqm maxcyc=0`) from 90 atoms upwards. It is a decision, not a shortcut: in the
gas phase the phosphates of a large cofactor fold back onto the rest of the
molecule looking for hydrogen bonds that do not exist inside the protein.
Measured on the His–FAD adduct of 1VAO (111 atoms), the optimisation went down
**31 kcal/mol** —that is the folding— and was still running at 45 minutes. The
`sqm` column of the index says which one was used in each entry.

### What has to be declared in the methods

`molechestra methods` writes it on its own —and writes a different paragraph
depending on the level— but it is worth knowing.

At the **`resp`** level (that of everything in here):

- charges from a **two-stage RESP fit to the HF/6-31G(d) ESP** on the residue
  capped with ACE/NME, with the atoms of the peptide bond restrained to their
  ff14SB values and each cap forced to add up to zero;
- **Merz-Singh-Kollman** grid, four shells, 6 points/Å²;
- on the **crystallographic geometry, not optimised**;
- atom types and bonded parameters of the side chain from **GAFF2** +
  `parmchk2`;
- and the **limits**: a single conformation and a single orientation. Cornell's
  protocol uses several of both.

At the **`abcg2`** level (backup):

- side chain **GAFF2 + ABCG2**, backbone **ff14SB**: it is the usual practice
  for non-standard residues, but it is **not** a jointly fitted set such as
  `phosaa14SB` or `xFPchromophores`;
- for the large adducts, charges on the **crystallographic geometry**; AM1-BCC
  was parameterised on AM1-optimised geometries, so this departs from that
  recipe (on purpose, and for the reason above).

In both: the protonation state chosen, which for PLP **depends on the fold of
the enzyme** and is a decision with literature behind it, not a given.

---

## What is here (8 entries; the charges were redone on 2026-09-28)

**All at the `resp` level**: two-stage RESP on the HF/6-31G(d) ESP, computed on
the **crystallographic geometry** (not optimised; see why below), with a
Merz-Singh-Kollman grid of four shells at 6 points/Å².

| unit | what it is | charge | atoms | is there anything better published? |
|---|---|---|---|---|
| `LLP` | Lys–PLP (internal aldimine), variant `tipo-I` | −2 | 54 | **yes**, Chen 2022 |
| `KCX` | carbamylated Lys | −1 | 35 | no |
| `MDO` | MIO (cyclised Ala-Ser-Gly) | 0 | 34 | no |
| `CSO` | sulfenic Cys | 0 | 24 | partly (LJ) |
| `CSD` | sulfinic Cys | −1 | 24 | partly (LJ) |
| `TPQ` | topaquinone | −1 | 32 | no |
| `FHI` ×2 | covalent adduct 8α-histidyl-flavin | −2 | 111 | no |

**How much it changed with respect to the backup level** (RMS over the atoms of
the residue): CSO 0.065 · TPQ 0.123 · CSD 0.141 · KCX 0.175 · FHI 0.195 · LLP
0.201 · MDO 0.257 e, with maxima of up to 0.7 e. And they fall right on the
atoms that matter: the C2 of the PLP (the one that forms the Schiff base), the
CA3 of the MIO (the electrophile), the C5X of the flavin (where the hydride
goes). The `.frcmod` came out **byte for byte identical**: only the
electrostatics moved.

**Why the crystal geometry and not an optimised one.** It has been measured on
ACE-ALA-NME: with the input geometry the agreement with ff14SB is 0.049 e and
optimising in the gas phase it gets worse, to 0.111 e, taking 9 times longer.
The isolated dipeptide folds into an intramolecular hydrogen bond that does not
exist inside a protein. With `--resp-geometry full` it can be optimised all the
same.

**What it cost**: 15–45 s the residues of 24–35 atoms, 4 min the `LLP` (54) and
~30 min each `FHI` adduct (111). Almost all of it is the ESP.

**Why there are two `FHI`.** They are the same kind of adduct but **not the same
molecule**: one comes from 1VAO (bonded through NE2) and the other from 3D2H
(bonded through ND1, and with the C6 hydrogenated because its second covalent
bond is not modelled). The library key carries a fingerprint of the
**connectivity**, so each one has its own and molechestra picks the right one
without being told.

The systems they were generated and verified with are in PROJECT.md §12.12 and
§12.13: 7XG6 (LLP), 1K55 (KCX), 3CZO (MIO), 2AHJ (CSO+CSD), 1OAC (TPQ), 1VAO
and 3D2H (FHI). In all of them, `tleap` with `Errors = 0`, an exact integer
charge, a peptide bond to the neighbours with ff14SB parameters and
minimisation without deforming the residue.

---

## Are there better published parameters? (reviewed on 2026-09-27)

A search was done for each residue in the **AMBER Parameter Database** of the
Bryce group (<http://amber.manchester.ac.uk/>), in the sets AmberTools
distributes (`AmberModels_modified.php`) and in the literature through PubMed.

| residue | is there anything better published? | what to do |
|---|---|---|
| **LLP** (Lys–PLP) | **YES** — Chen *et al.* 2022 (below): HF/6-31G\*, compatible with ff14SB, four states | **consider it** if you are going to publish energies of the PLP site. Careful: it comes in **Xplor/NAMD** format, not `.lib`/`.frcmod`, so it has to be converted |
| **KCX** (carbamylated Lys) | None dedicated was found | use ours |
| **MDO** (MIO) | No | use ours |
| **CSO / CSD / OCS** (oxidised Cys) | **Partly** — Pedron *et al.* 2023 publishes **Lennard-Jones** for Cys/Sec in several oxidation and protonation states (not charges) | if your result depends on the solvation of the sulfur, look at those LJ. The charges are still ours |
| **TPQ** (topaquinone) | No | use ours |
| **FHI** (8α-histidyl-FAD adduct) | No | use ours |
| MSE, ALY, SEP, TPO, PTR, phospho-His, GFP chromophores | **YES, and molechestra uses them** | they are not parameterised: `ff14SB_modAA`, `phosaa14SB` or `xFPchromophores` is loaded |

**What AmberTools distributes officially** for modified residues is
`ff14SB_modAA`/`ff19SB_modAA` (MSE, AZF, CYF, CNX, ALY), `phosaa10/14SB/19SB`
(phosphorylated) and `xFPchromophores`. Nothing in this folder overlaps with
that: molechestra uses the official ones when they exist (§5.14).

**Bryce's database** has haem, FADH⁻, NAD⁺/NADH and NADP⁺/NADPH —the ones
already in `published/`— and **nothing** of PLP, TPQ, MIO, carbamylated Lys,
covalent FAD, oxidised Cys, lipoyl-Lys or biotinyl-Lys. Verified on 2026-09-27.

### The references

- **PLP (Lys–PLP, internal aldimine).** Chen X, Briozzo P, Machover D, Simonson
  T. *A computational model for the PLP-dependent enzyme methionine γ-lyase.*
  Front Mol Biosci 2022;9:886358.
  [doi:10.3389/fmolb.2022.886358](https://doi.org/10.3389/fmolb.2022.886358)
  (PMID 35558556).
  HF/6-31G\* charges, compatible with ff14SB, for **four states**: two
  protonations of the phosphate × two tautomers of the Schiff base (keto and
  enol), all of them covalently bonded to the Lys.
  **Two things that matter and that agree with ours or qualify it:**
  - their computed pKa of the phosphate is **5.7**, that is, the **−2** form is
    the one that predominates. It is the one molechestra uses by default: **it
    agrees**;
  - they find a moderate preference for the **keto** tautomer (zwitterionic:
    protonated Schiff base + phenolate) in methionine γ-lyase. Our default
    (`tipo-I`) has the Schiff base **neutral**, which is what is **seen by
    neutrons** in aspartate aminotransferase (Dajnowicz 2017, the citation of
    the catalogue). It is not a contradiction: the tautomer depends on the
    enzyme, and that is why `modres.py` offers both —
    `--modres-variant LLP=cetoenamina` gives the keto form.

- **Oxidised Cys (LJ).** Pedron FN, Messias A, Zeida A, Roitberg AE, Estrin DA.
  *Novel Lennard-Jones parameters for cysteine and selenocysteine in the AMBER
  force field.* J Chem Inf Model 2023;63:595-604.
  [doi:10.1021/acs.jcim.2c01104](https://doi.org/10.1021/acs.jcim.2c01104)
  (PMID 36630702).
  Lennard-Jones parameters for Cys and Sec in several oxidation and protonation
  states, fitted to reproduce radial distribution functions from ab initio DFT.
  They publish them at
  <https://github.com/MALBECC/AMBER-parameters-database>.
  They are **LJ, not charges**: they complement ours, they do not replace it.
  The authors show that the choice of LJ changes the structure and the dynamics
  near the catalytic site, so if your question depends on the solvation of the
  sulfur it is worth looking at them.

- **Covalent binding modes of flavin** (to understand what each adduct is, not
  parameters): Mewies M, McIntire WS, Scrutton NS. *Covalent attachment of FAD
  and FMN to enzymes: the current state of affairs.* Protein Sci 1998;7:7-20.
  [doi:10.1002/pro.5560070102](https://doi.org/10.1002/pro.5560070102)
  (PMID 9514256).

---

## And what if I want even more accuracy?

For **KCX, MIO, TPQ and the FHI adduct** there is nothing published: what is in
this folder is all there is, and it is already at the charge level of ff14SB
itself (RESP HF/6-31G(d), §5.18 of PROJECT.md).

What lies above it is what molechestra does **not** do: fit over **several
conformations and several orientations**, which is Cornell's complete protocol.
Here a single one of each is used, the one from the crystal. The tool to do it
properly by hand is **PyRED** (R.E.D. Server Development, free, with its own QM
licences; a cap of 250 atoms, and the largest one here has 111), which also
assigns the ff14SB types and generates the `frcmod`. The detail —which
keywords, how the caps are removed with charge restraints and why the geometry
optimisation has to be switched off on the adduct— is in **PROJECT.md §5.17**.

If that is done, the `.frcmod` goes in with `--modres-frcmod LLP=...` (it is
loaded after ours and its terms win) and the library is left here, with its
entry in `index.json` and `parametrizado_por` saying **with which tool and at
which level of theory**, instead of `"molechestra"`.

---

## How they are used

Nothing has to be done: if the structure brings one of these residues, `param`
finds it here and does not run `antechamber` again.

```bash
molechestra params --list          # lists them with their provenance
molechestra params --modres        # the catalogue of residues and their variants
molechestra params --covalent      # the catalogue of covalent bonds
```

To **force** a recomputation instead of reusing:

```bash
molechestra all ... --refresh-params
```

To replace the torsions `parmchk2` estimated by a loose analogy (molechestra says
which ones) with a QM scan of your own:

```bash
molechestra all ... --modres-frcmod LLP=my_torsions.frcmod
```

It is loaded **after** ours, so its terms win.
