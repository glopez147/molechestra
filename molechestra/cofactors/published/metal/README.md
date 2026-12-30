# Bonded metal sites — parameters of others and parameters derived here

Parameters for the **bonded** model of a metal centre: **seven packages** ship
with molechestra, and they are not all of the same kind.

- **three come from outside** and are redistributed here — `fe4s4-swart/` (the
  [Fe4S4(SCys)4] cluster of Carvalho & Swart, compiled by Szaleniec), `zaff/`
  (tetracoordinated Zn, ten centres) and `hemo-cys-4zf6/` (the pentacoordinated
  P450 haem b with an axial Cys). The first two have a parameters paper of
  their own; the third does not — it is the model of the official MCPB.py
  tutorial, and the paper its table cites is the one of the METHOD. Each
  section says where its files were taken from and when, and one of those
  sources —the Manchester database of `fe4s4-swart`— stopped answering in
  November 2026: that is a reason to keep the copy here, not a promise that it
  can be downloaded again today;
- **four are NOT published: they were derived here** with MCPB.py + Psi4
  (`molechestra mcpb`, PROJECT §5.25) — `fe2s2-ox-mcpb/`, `fe2s2-red-mcpb/`,
  `fe3s4-ox-mcpb/` and `fe3s4-red-mcpb/`, the [Fe2S2] and [Fe3S4] clusters with
  their Cys in two redox states each, because what is published for them is not
  enough to build a unit without inventing numbers (F260; the section below
  lists field by field what is missing).

Each section says which of the two its package is, and `methods` writes the
difference into the methods paragraph. Haem c has no package in this directory
and goes through MCPB.py + Psi4 (the section at the end says why).

`molechestra/metalsites.py` is what uses them: if the structure brings a site that
matches one of these packages, `separate` detects it, `protonate` renames the
coordinating residues, `assemble` puts the metal into the complex and `tleap`
declares the metal-ligand bonds. `--metal-sites off` switches it off.
(`metal_mcpb.py` also reads `hemo-cys-4zf6`, but only to take from it the
geometry of the hydrogens of a haem.)

Each package keeps in `original/` the files it started from, and they are not
the same thing in the two groups: in the three that come from outside they are
the files **as they were downloaded** —what molechestra uses is those same files
with the corrections below and, in ZAFF, one declared change of model (F180);
the difference is pinned by `tests/test_metalsites.py` (the Fe4S4 charge swap,
atom by atom, and the `LOOP` and the types of ZAFF) and by `tests/test_heme.py`
(every bond and angle of the 4ZF6 package keeps the published value under the
renamed type)— and in the four derived ones, **what MCPB.py left** before
`make_package.py` joined and renamed its units. Of the haem's list, one file is
not redistributed: the reference `4ZF6_solv.prmtop`, which is where the values
of its table are read from. `tools/heme_metal/equiv_4zf6.sh` rebuilds the
equivalence from a copy downloaded separately.

---

## `fe4s4-swart/` — [Fe4S4(SCys)4]2−

| | |
|---|---|
| Species | [Fe4S4]²⁺ cluster bonded to 4 Cys (thiolate); charge of the site **−2** |
| Source | A. T. P. Carvalho, M. Swart, *J. Chem. Inf. Model.* **54** (2014) 613–620, doi:10.1021/ci400718m (with the corrections of doi:10.1021/acs.jcim.5b00390); Fe LJ from Rappé *et al.*, *JACS* **114** (1992) 10024 |
| Compiled by | M. Szaleniec, AMBER Parameter Database (Bryce group, Manchester) |
| Downloaded from | `http://amber.manchester.ac.uk/cof/` (FES_antechamber.prepi, CYA–CYD.in, FE4S4_Cys4_NAP.frcmod), 2026-09-30. **HTTP only**. |
| Conditions | a public database for sharing parameters; the original work is cited |
| Units | `SF4` (FE1–FE4, SK–SN) and `CYA`–`CYD` (the Cys bonded to Fe1–Fe4) |
| Force field of origin | parm99 (the CA of the Cys is `CT`, not ff14SB's `CX`: the 4 Cys do not carry ff14SB's φ/ψ corrections) |

**Correction (2026-09-30).** In the four Cys that are distributed, the C and the
O of the carbonyl have their charges **swapped**: C = −0.575539 and O =
+0.653606. A negative carbonyl C with a positive O is not chemically possible
(in ff14SB, C +0.5973 and O −0.5679), and the sum does not change when they are
permuted: everything points to a transcription error. They were swapped. The
total charge of the site is still exactly −2.0000.

**Which redox state it is.** [Fe4S4]²⁺, the resting one of most ferredoxins. It
is **not** valid for the reduced cluster (1+) nor for the oxidised HiPIP (3+):
the charges are other ones. molechestra always warns about it.

**How the Fe are numbered.** The model is an asymmetric cubane: each Fe–S pair
has its own r₀ (2.22 or 2.35 Å) depending on the types. `metalsites.name_fe4s4`
tries the 24 numberings of the Fe and keeps the one that best reproduces the
distances of the crystal. Each S is named after the Fe facing it, exactly as the
connectivity of the `.prepi` says.

**Verified (the GPU station, 2FDN, 2 clusters):** Fe–S rmsd against the model of
0.05 Å; tleap `Errors = 0`; the 8 Fe–SG bonds in the prmtop; net charge 0 after
neutralising. After 2000 steps of minimisation, the 32 bonds of the cluster lie
between 2.18 and 2.36 Å, with a maximum change of 0.10 Å with respect to the
crystal.

**What is missing.** The reduced Fe4S4. Fe2S2 and Fe3S4 go through the
derivation of our own in the next section (F260): Carvalho & Swart do not
publish a complete set for them.

---

## `fe2s2-{ox,red}-mcpb/`, `fe3s4-{ox,red}-mcpb/` — [Fe2S2] and [Fe3S4] with their Cys (F260)

**They are not published parameters: they are DERIVED** with molechestra's protocol
(MCPB.py + Psi4, `molechestra mcpb`, PROJECT §5.25), because what is published is not
enough.

**What Carvalho & Swart publish** (*J. Chem. Inf. Model.* **54** (2014) 613–620,
doi:10.1021/ci400718m, and its Supporting Information), reviewed in full on
2026-11-23:

| Needed for the tleap unit | Published? | Where |
|---|---|---|
| Kr and r_eq of the Fe–S bonds (sulfide and Cys) | **yes**, all 4 states | SI, Table S1 |
| Atom types | yes (with errata: F2/FR are listed as belonging to Fe4S4 and are used in Fe2S2) | paper, Table 3 |
| Charge of each Fe (MDC-d, OPBE/TZP) | yes | paper, Table 2 |
| Charges of the sulfides and of the atoms of the Cys | **no** | — |
| Angle constants (Kθ) | **no** (only the QM/MD/X-ray values of angles, Table S2) | — |
| Dihedrals / impropers of the cluster | **no** | — |
| Lennard-Jones of the new types | **no** | — |

With half of the charges and without angles a unit cannot be built without
inventing numbers. The project authorised deriving them.

**What is used by default: the derived set, whole.** The project's rule is to
prefer what is published and verified, but here what is published is a subset
(the Fe–S bonds) and it was not verified in dynamics separately from the rest
of their model (MDC-d charges from OPBE, which they did not publish). Mixing their
Kr/r_eq with our RESP charges and Seminario angles would give a model that
nobody derived. The complete derived set is used and Table S1 is left as a
**comparison** (`tools/fes_mcpb/compare_table_s1.py`). Fe4S4 stays with the
published package (`fe4s4-swart`).

**How they were derived** (`tools/fes_mcpb/`, run on the GPU station):

- **Model:** NOT the crystal of the paper. In 1ZOY (Complex II, 2.4 Å) the
  clusters are distorted (measured: Fe–S 1.88–2.37 Å in the F3S and 1.95–2.31 in
  the FES, an Fe–Fe of 2.25 Å), and the ESP of the large model is computed on
  the geometry of the crystal (`large_opt 0`): the charges would come out of a
  deformed cluster (the scientific review flagged it). High-resolution
  ferredoxins are used: **1CZP** chain A (Fd I of *Anabaena* PCC 7119, 1.17 Å;
  FES with Cys 41, 46, 49, 79; Fe–S 2.18–2.29, Fe–SG 2.30–2.33) and **7FD1**
  chain A (Fd I of *A. vinelandii*, 1.30 Å; F3S with Cys 8, 16, 49; Fe–S
  2.19–2.29, Fe–SG 2.24–2.27). Small and large model of MCPB.py (side chain;
  whole residues with ACE/NME caps), `cut_off 2.6` (it covers every Fe–S and
  Fe–SG of those crystals; Fe···Fe is never bonded: pymsmt only bonds a metal to
  N, O, S, F, Cl, Br, I, `BIND_ATOMS` of `gene_model_files.py`).
- **Spin state: the one in Table 1 of the paper**, as a broken-symmetry (BS)
  determinant, the same as they do ("broken spin symmetry approximation"):

  | Package | Cluster | S | BS multiplicity | Starting high spin | Fe that is flipped |
  |---|---|---|---|---|---|
  | fe2s2-ox | [Fe2S2]²⁺ | 0 | 1 | 11 | Fe 2 (5 e⁻) |
  | fe2s2-red | [Fe2S2]⁺ | 1/2 (the EPR one; isoenergetic with 9/2 in Table 1) | 2 | 10 | Fe 1, the one of Cys 41/46 of 1CZP (4 e⁻: it is left as Fe(II); Dugad et al. 1990, F304) |
  | fe3s4-ox | [Fe3S4]⁺ | 5/2 (Table 1: 3/2 at 0.00 and 5/2 at 0.05 kcal/mol; with three d5 Fe(III), a determinant that flips whole ions can only give M_S 5/2 or 15/2: it is the usual BS of the experimental S=1/2) | 6 | 16 | Fe 1 (5 e⁻) |
  | fe3s4-red | [Fe3S4]⁰ | 2 | 5 | 15 | Fe 1 (5 e⁻: the Fe(III); which one it is, our decision with no source, F304) |

  The BS determinant is built (`molechestra/broken_symmetry.py`): a high-spin SCF
  from SAD → corresponding orbitals (Amos & Hall 1961) → the magnetic orbitals
  most localised on the chosen Fe go from α to β → that is the `guess read` of
  the low-multiplicity SCF, which is converged following any instability (in
  [Fe2S2]⁺ the guess only fell on a saddle point). After each SCF, the requested
  spin sign pattern and Psi4's stability analysis are required. **The signs are
  not enough in the reduced ones** (scientific review): when harvesting, one has
  to check that the flipped Fe has a |ρ| smaller than the other one and of high
  spin (in the harvested fe2s2-red, ESP: FE1 −3.61 / FE2 +3.91, high spin +3.77
  / +3.88; Table 2 of the paper 2.42 / −2.68).
- **Level:** that of MCPB/molechestra, B3LYP/6-31G\*, UKS (not the paper's OPBE/TZP
  with COSMO: ADF is not free). Seminario for the bonds and angles of the metal,
  RESP ChgModB for the charges, X–Fe dihedrals at 0 (MCPB).
- **Fe LJ:** the Fe³⁺ IOD for TIP3P that MCPB chooses (Li *et al.*) for ALL the
  Fe. MCPB's Fe²⁺ (`FE2`) does not work in AmberTools 26: `write_gau_mkf` takes
  the name of the atom as the symbol and aborts ("Could not find VDW
  parameters/radius for element Fe2"), measured. The sulfides start from ff14SB's
  `S` type (parm10.dat: LJ 2.0000/0.2500, the same as the SR of Fe4S4) and MCPB
  copies that LJ to the new type.
- **Names:** `make_package.py` joins the Fe and sulfides (MCPB leaves them one
  per residue) into ONE unit with the names of the PDB chemical component (FES:
  FE1 FE2 S1 S2; F3S: FE1 FE3 FE4 S1–S4) and renames MCPB's units and types (M1,
  Y1, CY1…, which repeat in every run and which the haem and `--metal-sites
  mcpb` use): units FSO/FSR/F3O/F3R and CJ1–4, CK1–4, CV1–3, CW1–3; types
  J*/K*/V*/W* (no file of AmberTools 26 uses them; Q and G are used), in the
  `NONB` lines too, which MCPB writes indented (F298). The numbers are copied
  untouched; `original/` keeps what MCPB left.

**How it is used.** `--fes-state ox|red` (the crystal does not show the redox
state; without the flag, a FES or F3S aborts asking for it). It is a
**transfer**, like ZAFF and Fe4S4: the log shows the distances of the crystal
next to those of the model.

**Which atom gets which parameters (F300).** The model is asymmetric: each Fe,
each sulfide and each Cys unit has its own charges and r₀ (in fe2s2-ox, Fe
+0.627 and +0.503; units CJ1–CJ4 add up to between −0.647 and −0.458; in
fe3s4-ox, which Fe is the flipped one). `separate` assigns them **by the
environment of the protein**, not by the geometry of the cluster:

- the Cys bonded to the cluster are sorted in sequence and the k-th one gets the
  unit of the k-th Cys of the derivation (fe2s2: Cys 41, 46, 49, 79 of 1CZP;
  fe3s4: Cys 8, 16, 49 of 7FD1);
- each Fe gets the Fe of the package whose Cys occupy the same positions (fe2s2:
  FE1 ← 1st and 2nd, FE2 ← 3rd and 4th; fe3s4: FE4 ← 1st, FE3 ← 2nd, FE1 ←
  3rd);
- the sulfides, by their bonds and, in Fe2S2 (a mirror pair), by their chirality
  with respect to the Fe and the 1st Cys, as in the crystal of the derivation.

That the role of each Fe is fixed by the position of its Cys has a source in the
plant Fd (the Fe(II) of the reduced one is the one of Cys 41/46; Dugad, La Mar,
Banci & Bertini, Biochemistry 29 (1990) 2263, doi:10.1021/bi00461a009); reading
the homology as an order in the sequence is our decision. With another pattern
(the Cys distributed differently among the Fe) or Cys from more than one chain,
`separate` aborts and shows the two patterns: if you know which Cys of your
protein plays the role of each Cys of the derivation, give them in that order
with `--fes-cys CHAIN:NUM,...` (once per cluster). In 1A70 and 6FDR the
assignment reproduces the names of the deposit (Fe and sulfides), and on the
crystal of the derivation, the identity (`test_f300_*` in
`tests/test_fes_sites_f260.py`). The criterion does not detect homology: a
cluster of another fold with the same distribution of Cys is assigned by order
all the same; the log says which Cys replaced which, and if the spacing of the
Cys is not that of the derivation (fe2s2: +5, +3, +30; fe3s4: +8, +33) a warning
comes out. A `--fes-cys` that touches no cluster, or two of them on the same
one, abort. For the reduced ones, `separate` aborts if the package was derived
flipping an Fe other than that of `FES_STATES` and, in [Fe2S2]⁺, if the flipped
Fe is not the one of the 1st and 2nd Cys (F304).

**Which packages there are.** A *derived* Fe-S package exists for molechestra only if
its folder has a `site.json`; if it is missing, `separate` says so and builds
nothing. (The three that come from outside carry no `site.json`: they are
declared in `metalsites.PACKAGES`.)

| Package | State | Charge of the site | QM model | Provenance |
|---|---|---|---|---|
| `fe2s2-ox-mcpb/` | [Fe2S2]²⁺, S = 0 (BS, mult. 1 from high spin 11, Fe 2 is flipped) | −2 | 1CZP A: small 36 atoms (opt + Hessian), large 110 (ESP, 50 710 points) | MCPB.py + Psi4 1.11, B3LYP/6-31G\*, the GPU station, finished 2026-11-23 |
| `fe3s4-ox-mcpb/` | [Fe3S4]⁺, M_S = 5/2 (BS, mult. 6 from high spin 16, Fe 1 is flipped) | −2 | 7FD1 A: small 31 atoms (opt + Hessian), large 73 (ESP, 42 824 points) | idem |
| `fe3s4-red-mcpb/` | [Fe3S4]⁰, S = 2 (BS, mult. 5 from high spin 15, Fe 1 is flipped, the one of Cys 49) | −3 | idem (7FD1 A, the same small and large models) | MCPB.py + Psi4 1.11, B3LYP/6-31G\*, the GPU station, finished 2026-11-24 (F340) |
| `fe2s2-red-mcpb/` | [Fe2S2]⁺, S = 1/2 (BS, mult. 2 from high spin 10, Fe 1 is flipped, the one of Cys 41/46: the Fe(II), F304) | −3 | 1CZP A, the same small and large models as fe2s2-ox | MCPB.py + Psi4 1.11, B3LYP/6-31G\*, the GPU station, finished 2026-11-24 (relaunched with the Fe of F304) |

`original/` keeps what MCPB left (mol2 one per atom of the cluster,
`SITE_mcpbpy.frcmod`, `SITE_tleap.in`, `site_map.json`) and the summary of the
QM (`psi4_mcpb.json`, which `site.json` repeats in `derivacion.qm`) and the
`{ref,opt,esp}_bs_guess.json` of each broken-symmetry SCF (energies and spins of
high spin and BS, stability eigenvalue): the two tables that follow come from
there.

**Mulliken spins of the Fe** (the BS was kept in the three geometries: reference
on the crystal, optimum of the small model and ESP of the large one; the values
are those of the ESP, in brackets the starting high spin):

| Package | Flipped Fe | The other Fe | Paper, Table 2 (OPBE/TZP, MDC) |
|---|---|---|---|
| fe2s2-ox | FE2 −3.90 (+3.98) | FE1 +3.91 (+3.98) | +2.58 / −2.58 |
| fe3s4-ox | FE1 −3.78 (+3.88) | FE3 +3.88, FE4 +3.86 (+3.92 / +3.93) | S = 5/2: +2.45 / −2.80 / −2.83 |
| fe3s4-red | FE1 −3.78 (+3.82) | FE3 +3.68, FE4 +3.71 (+3.79 / +3.90) | S = 2: +2.53 / −2.66 / −2.69 |
| fe2s2-red | FE1 −3.61 (+3.77) | FE2 +3.91 (+3.88) | Fe(II) 2.42 / Fe(III) −2.68 (the one with the smaller \|ρ\| is the Fe(II), as here) |

Opposite signs on the coupled Fe and |ρ| ≈ 3.8–3.9 on all of them: local high
spin on each Fe(III). In fe3s4-ox the lone Fe has a |ρ| smaller than the two
parallel ones, the same order as in Table 2. The magnitudes are not compared in
absolute value (Mulliken of B3LYP against MDC of OPBE). Psi4's stability
analysis gave a positive minimum eigenvalue in each SCF (0.041–0.070) and E(BS)
< E(high spin) in all six.

**fe3s4-red: where the electron ended up (F340).** With M_S = 2 from 15 the 5 e⁻
of one Fe are flipped: that Fe is the Fe(III), and the extra electron, β, only
fits on the two Fe with an α majority (the mixed-valence pair). That is what is
seen in the three geometries, against the same SCF of fe3s4-ox: the flipped one
keeps its |ρ| (crystal −3.78 against −3.79; optimum −3.94 against −3.94; ESP
−3.78 against −3.78) and the two Fe of the pair go down by almost the same
(crystal +3.69/+3.72 against +3.89/+3.86; optimum +3.85/+3.85 against
+4.01/+4.00; ESP +3.68/+3.71 against +3.88/+3.86): a delocalised pair, not a
localised Fe(II). Against Table 2 of the paper (S = 5/2 → S = 2: lone Fe +2.45 →
+2.53, pair −2.80/−2.83 → −2.66/−2.69, OPBE/MDC) the trend agrees: the pair goes
down by 0.14 each (here 0.15–0.21 in the ESP) and the spin outside the Fe goes
down by 0.64 (here 0.65: from 1.04 to 0.39 over the 5 and 4 net e⁻). What does
**not** agree is the order of |ρ| in the reduced one: in the paper the lone Fe
has less than each Fe of the pair (2.53 against 2.66/2.69) and here more (3.78
against 3.68/3.71); with a different functional, population scheme and solvent
it is not used as a criterion. A positive minimum stability eigenvalue in the
three (0.009–0.016, smaller than in the oxidised one), no rotations, E(BS) <
E(high spin), ⟨S²⟩ 10.5–10.8 (6 expected: normal in a BS). Which Fe of 7FD1 is
the Fe(III) is still our decision (F304): the flipped one is FE1, the one of Cys
49, the same as in the oxidised one. Test:
`test_f340_fe3s4_red_keeps_the_extra_electron_on_the_fe_pair`.

**Comparison with the SI, Table S1** (`tools/fes_mcpb/compare_table_s1.py`, by
bond class: the paper does not say which Fe of their model carries each type).
Kr in kcal/mol/Å², r₀ in Å; n = bonds of our model / rows of the table.

| Package | Class | n | our Kr | paper Kr | our r₀ | paper r₀ | Δr₀ |
|---|---|---|---|---|---|---|---|
| fe2s2-ox | Fe–μ2 S | 4 / 1 | 80.2–88.5 (mean 85.1) | 88.2 | 2.252–2.270 | 2.21 | +0.04 to +0.06 |
| fe2s2-ox | Fe–SCys | 4 / 1 | 65.1–73.6 (mean 68.4) | 63.3 | 2.338–2.360 | 2.32 | +0.02 to +0.04 |
| fe3s4-ox | Fe–μ2 S | 6 / 2 | 76.2–88.8 (mean 82.0) | 80.7–104.5 | 2.250–2.300 | 2.19–2.22 | +0.03 to +0.11 |
| fe3s4-ox | Fe–μ3 S | 3 / 2 | 44.8–55.0 (mean 48.3) | 63.0–66.6 | 2.343–2.420 | 2.26–2.28 | +0.06 to +0.16 |
| fe3s4-ox | Fe–SCys | 3 / 2 | 81.3–82.6 (mean 82.1) | 82.0 | 2.314–2.317 | 2.25 | +0.06 to +0.07 |
| fe3s4-red | Fe–μ2 S | 6 / 2 | 60.3–88.9 (mean 72.4) | 68.5–79.0 | 2.254–2.339 | 2.24–2.27 | −0.02 to +0.10 |
| fe3s4-red | Fe–μ3 S | 3 / 2 | 40.9–51.0 (mean 44.5) | 52.5–64.0 | 2.364–2.418 | 2.27–2.33 | +0.03 to +0.15 |
| fe3s4-red | Fe–SCys | 3 / 2 | 47.8–58.1 (mean 51.4) | 56.2–68.9 | 2.392–2.437 | 2.32–2.35 | +0.04 to +0.12 |
| fe2s2-red | Fe–μ2 S | 4 / 2 | 45.6–99.5 (mean 71.5) | 52.6–90.1 | 2.239–2.389 | 2.21–2.29 | −0.05 to +0.18 |
| fe2s2-red | Fe–SCys | 4 / 2 | 25.3–48.6 (mean 35.6) | 39.3–46.1 | 2.425–2.504 | 2.34–2.38 | +0.05 to +0.16 |

Our r₀ are longer in every class (B3LYP in the gas phase on a model with charge
−2, against OPBE/TZP with COSMO). What departs the most is the Fe–μ3 S of
[Fe3S4]⁺: the two parallel Fe (FE3, FE4) end up 2.42 Å from S3, **+0.14 and
+0.16 Å** over the crystal of 7FD1 (2.29/2.26), with Kr of 44.8 and 45.0 against
63.0–66.6 of the paper (29 to 33 % softer; F299). Against the crystal of the
derivation, the largest departure is +0.085 Å in fe2s2-ox, +0.163 Å in fe3s4-ox
and +0.198 Å in fe3s4-red
(`test_f299_r0_against_the_crystal_of_the_derivation`).

In fe3s4-red, going from the oxidised to the reduced one the paper lengthens the
Fe–SCys (2.25 → 2.32–2.35 Å) and so do we, but by more: the Fe–SG of the pair
that receives the electron (FE4–Cys 8, FE3–Cys 16) end up at 2.434 and 2.437 Å,
**+0.20 and +0.18 Å** over 7FD1 (+0.17 and +0.14 over 6FDR, the same Fd reduced
with dithionite at 1.4 Å; Schipke, Goodin, McRee & Stout, Biochemistry 38 (1999)
8228, doi:10.1021/bi983008i, whose title says that the [3Fe-4S] does not change
significantly between +1 and 0: the lengthening belongs to the model, not to the
cluster), with Kr of 48 against 56–69 of the paper; the one of the flipped
Fe(III), 2.392 Å (+0.12). Besides, the order by valence comes out the other way
round than in the paper: in Table S1 the Fe(III) (type FA) has the longest bonds
in the three classes and on reduction lengthens its Fe–SCys more (+0.10 against
+0.07 of FC); here the Fe(III) has the shortest Fe–SG and the pair goes up more
(+0.12 against +0.08). The Fe–μ3 S of FE3 and FE4 repeat those of F299 (2.418
Å). The Fe–Fe that r₀ and θ₀ imply through the μ3 S: the FE3–FE4 pair 2.695 Å
(within the range of the crystal, 2.64–2.70) and FE1–FE3 / FE1–FE4 2.940 / 2.923
Å, +0.30 and +0.26 Å over those same pairs in the crystal (2.639 / 2.663), as in
F310 (`test_f340_fe3s4_red_theta0_close_the_pair_and_open_the_rest`). Neither
minimisation nor MD was run with this package: how much it opens inside the
protein has not been measured (in the oxidised one, F299/F310, the Fe–S stayed
at the crystal and the Fe–Fe opened up).

**fe2s2-red (harvested on 2026-11-24, relaunched with the Fe of F304).** The BS
was kept in the three geometries and the flipped Fe is FE1, the one of Cys
41/46, with a |ρ| smaller than the other one in all three: reference −3.71
against +3.97, optimum −3.60 against +3.88, ESP −3.61 against +3.91 (starting
high spin in the ESP +3.77 / +3.88). That is what the review asked for (the
4 e⁻ Fe(II) has less spin than the Fe(III)). A positive minimum stability in the
three (0.007–0.011, smaller than in the oxidised one), no rotations, E(BS) <
E(high spin), ⟨S²⟩ 4.52 in the ESP (0.75 expected: normal in a BS). The
high-spin SCF of the reference needed SOSCF (171 iterations).

Against Table S1 the order by valence comes out as in the paper: the Fe(II) is
the longest and the softest in both classes (Fe–μ2 S 2.388/2.389 Å and Kr 46;
Fe–SCys 2.495/2.504 Å and Kr 25–26) and the Fe(III) the shortest and stiffest
(Fe–μ2 S 2.239/2.248, Kr 95–100; Fe–SCys 2.425/2.454, Kr 43–49); in the table,
the longest and softest type is F2 (2.29 and 52.6; 2.34 and 39.3) and the
shortest is FR (2.21 and 90.1; 2.38 and 46.1). If F2 is the Fe(II) (that order
suggests it; the paper does not say it in so many words), the Fe(III) agrees
(Δr₀ +0.03 to +0.07, Kr from −7 to +10 %) and what departs is the Fe(II):
Fe–SCys +0.16 Å and Kr 35 % softer. Against the crystal of the derivation, up to
**+0.204 Å** (FE1–SG of Cys 46;
`test_f299_r0_against_the_crystal_of_the_derivation`), but 1CZP is the
**oxidised** Fd: part of the lengthening of the Fe(II) is the reduction and how
much was not separated. The Fe–Fe that r₀ and θ₀ imply (78.97° / 79.12°): 2.950
Å, +0.20 over the crystal (2.749) and +0.09 over fe2s2-ox (2.859). Neither
minimisation nor MD was run with this package.

**The metal charge comes from an UNRESTRAINED RESP fit, and that is measured
(F400/F401; decision of 2026-11-25: it is left as it is and declared).** The ESP
determines a buried atom poorly, and how poorly depends on the site: on the
haem c of 1HRC, moving the Fe charge by **1.14 e** changes the quality of the
fit by only **1.13 %** in the first stage and the second one **improves**, so
the data does not determine it; on the Fe-S clusters it **does** restrain it, by
**+5 to +20 % per electron**, and on the Fe3S4 both stages get worse. That is
why some work **imposes** it instead of fitting it: Henriques et al. 2013 use
the Mulliken charge inside the fit. molechestra does **not**; since F402 it records
the Mulliken of its own calculation (`mulliken_metales`) and `methods` declares
it next to the value used, so that the reader can judge. Careful when comparing
"Mulliken" against "Mulliken": for 1HRC ours gives **+1.392** (B3LYP/6-31G\*,
all-electron) and the paper's gives **+0.666** (a basis with an **ECP** on the
Fe), which is not the same quantity. And a published value from another scheme
(the MDC-d of Carvalho & Swart) cannot be imposed inside a RESP fit either:
that would be mixing schemes.

**Charges of the Fe** (our RESP ChgModB against the MDC-d of Table 2; they are
different schemes and they are not expected to agree, n = 2 and n = 3):

| Package | Ours (RESP) | Paper (MDC-d) |
|---|---|---|
| fe2s2-ox | FE1 +0.627, FE2 +0.503 | +0.353, +0.353 |
| fe3s4-ox | FE1 (flipped) +0.602, FE3 +0.674, FE4 +0.688 | lone Fe +0.220, the others +0.306 / +0.306 |
| fe3s4-red | FE1 (flipped) +0.629, FE3 +0.829, FE4 +0.874 | lone Fe +0.284, the others +0.314 / +0.309 |
| fe2s2-red | FE1 (flipped, Fe(II)) +0.809, FE2 +0.614 | not transcribed |

RESP puts more charge on the Fe (+0.15 to +0.38 per Fe). The order of fe3s4-ox
agrees: the lone Fe is the one with the smallest charge. The sulfides of
fe2s2-ox come out asymmetric (S1 −0.599, S2 −0.380) although the cluster is
almost symmetric. Why was not measured: it may be RESP's poor determination on
buried atoms or the real polarisation by the environment of 1CZP, which the
large model includes (an untested hypothesis).

In fe3s4-red, RESP puts the extra charge (−1) outside the Fe: with respect to
the oxidised one, the sulfides add up to −0.75 and the three Cys units to −0.62,
and the Fe **go up** by +0.37 (the pair, from +0.67/+0.69 to +0.83/+0.87),
although the spin shows that the electron is on the pair. The paper also raises
the Fe on reduction (MDC, Table 2: lone 0.220 → 0.284, pair 0.306 →
0.314/0.309), but by much less. Whether the difference is RESP's poor
determination on buried atoms was not measured (a hypothesis). The −3 model in
vacuum also has occupied orbitals above zero (22 α and 22 β in the ESP; the
oxidised one too, to a lesser extent). **Measured sensitivity to continuum
solvent (F341):** the same ESP with C-PCM ε = 4.0 (the paper's COSMO, p. 614),
the same geometry and the same points, leaves 0 occupied orbitals above zero.
The charge of the whole cluster barely changes (0.067 e), but that of each Fe
does: up to **0.16 e** (+0.629/+0.829/+0.874 → +0.732/+0.727/+0.714, with the
order inverted). That of the Fe + its SG changes by up to **0.29 e**, and the
RMS per bonded atom not tied to ff14SB gives 0.10 e (n = 13). The package is
used with these vacuum charges because the available PCM cavity does not pass
its own numerical checks (F516). **A result that depends on the charge of an
individual Fe or of its first shell carries that uncertainty**; one that depends
on the charge of the whole cluster does not. n = 1 geometry.

In fe2s2-red the same happens: with respect to fe2s2-ox the unit of the cluster
changes by −0.21 (the Fe **go up** by +0.29: FE1 +0.627 → +0.809, FE2 +0.503 →
+0.614; the sulfides go down by −0.51) and the four Cys by −0.79, above all
those of the Fe(II) (Cys 41 −0.65 → −0.91, Cys 46 −0.58 → −0.82). The Fe(II),
which by the spin has the electron, is left with more positive charge than the
Fe(III). The −3 model has occupied orbitals above zero (F341): 19 α and 23 β in
the reference (HOMO +0.199 / +0.172 Ha), 18 and 18 in the ESP (+0.112 /
+0.087). How much that moves its charges has not been measured (in fe3s4-red,
0.086 e RMS with ε = 4; see above).

**Declared limitation of fe3s4-ox: the cubane is left open (F310).** The Fe–S–Fe
angles of the frcmod are those of the gas-phase B3LYP/6-31G\* optimum of the
small model: θ₀ from 76.4 to 83.7°, against 70.5 to 75.3° in the crystal of
7FD1, with k from 41 to 58 kcal/mol/rad² (those of the Fe4S4 of Carvalho & Swart
are from 8.5 to 10.5). Together with the r₀ they imply Fe–Fe of 2.94 to 3.07 Å,
against 2.64 to 2.70 Å in the crystal. Measured on 6FDR (a crystal reduced with
dithionite, whose [3Fe-4S] cluster does not change between ox and red according
to Schipke et al. 1999; MD with `--fes-state ox`; minimisation and 3 replicas of
10 ns, n = 5000 frames per replica): the Fe–S stay between −0.01 and +0.06 Å
from the crystal and the RMSD of the cluster is 0.175 ± 0.029 Å, but the Fe–Fe
lengthen by between +0.13 and +0.25 Å. As a yardstick, the published package
fe4s4-swart, in the same run, shortens them by between 0.06 and 0.17 Å (RMSD
0.24–0.25 Å; F311). It is used like that, uncorrected: taking the θ₀ from the
crystal has no published precedent that we know of, and that a re-optimisation
with continuum solvent would fix it is not proven. **Do not use this package**
where internal distances of the cluster below 0.3 Å matter (Fe–Fe,
Fe–substrate, electron transfer distances to the Fe, the starting point of QM/MM
or redox calculations on snapshots). The environment was measured: the residues
within 6 Å of the F3S stay 0.78 ± 0.06 Å from the crystal (SG 0.40 ± 0.04; n = 3
replicas), less than those of the published SF4 in the same run (1.16 ± 0.18; SG
0.63 ± 0.08).

**End to end (the GPU station, 2026-11-23, `--no-ligand --no-cofactor --to
validate`).** 6FDR (F3S + SF4) with `--fes-state ox`: tleap `Errors = 0`, the 7
bonds declared in the prmtop (3 Fe–SG of the F3S, 4 of the SF4), net charge 0;
Fe–S rmsd of the crystal against the model 0.065 Å. 1A70 (FES) with `--fes-state
ox`: the 4 bonds in the prmtop, net charge 0, Fe–S rmsd 0.032 Å; `validate`
stops at the ALA 1 of the deposit, which is **D** in the PDB (chiral volume
−2.71 against +1.9 to +2.6 of the other eight Ala), unrelated to the cluster:
with `--allow-bad-geometry` it reaches `validate` OK. It was neither minimised
nor run in dynamics. That run used the assignment by r₀ that preceded F300; with
the assignment by environment the Fe–S rmsd is 0.087 Å (6FDR) and 0.037 Å
(1A70), the topology and the charge are the same and only which atom carries
which charge and type changes. It was not run again on the GPU station.

**End to end of fe3s4-red (the laboratory server, 2026-11-24, commit `c24d366`,
4 threads, `--no-ligand --no-cofactor --fes-state red --to validate`).** 6FDR
(the Fd reduced with dithionite; F3S + SF4): assignment by environment FE1 ←
Cys 49 (CW3, the flipped Fe(III)), FE3 ← Cys 16 (CW2), FE4 ← Cys 8 (CW1), with
no spacing warnings; Fe–S rmsd of the crystal against the model 0.092 Å; tleap
`Errors = 0`; the 7 bonds declared in the prmtop; net charge 0 (37 Na⁺ and 14
Cl⁻; the `ox` run of the GPU station run of 23/11 had 36 Na⁺: the site has one
charge less); `validate` OK. It was neither minimised nor run in dynamics. 7FD1
was not run end to end: its assignment on its own crystal is fixed by
`test_f300_numbering_recovers_the_derivation_crystal`.

---

## `zaff/` — tetracoordinated Zn (ZAFF)

| | |
|---|---|
| Source | M. B. Peters, Y. Yang, B. Wang, L. Füsti-Molnár, M. N. Weaver, K. M. Merz Jr., *J. Chem. Theory Comput.* **6** (2010) 2935–2947, doi:10.1021/ct1002626 |
| Downloaded from | `https://ambermd.org/tutorials/advanced/tutorial20/files/zaff/` (ZAFF.prep, ZAFF.frcmod), 2026-09-30 |
| Conditions | public page of the AMBER tutorial ("please download it from this webpage for your modeling"); copyright of the authors; the original work is cited |
| Method | Seminario + ChgModB (MCPB); Zn LJ from Merz |

Centres molechestra builds. The table of the tutorial is an image, so it was
reconstructed from `ZAFF.prep` itself: in each centre, the units add up to an
exact integer charge.

| Centre | Ligands | Units | Charge |
|---|---|---|---|
| 1 | Cys₄ | CY1 ×4, ZN1 | −2 |
| 2 | Cys₃His (His through ND1 → HIE) | CY2 ×3, HE1, ZN2 | −1 |
| 3 | Cys₃His (His through NE2 → HID) | CY3 ×3, HD1, ZN3 | −1 |
| 4 | Cys₂His₂ (HID) | CY4 ×2, HD2 ×2, ZN4 | 0 |
| 5 | CysHis₃ (HID) | CY5, HD3 ×3, ZN5 | +1 |
| 6 | His₃ + H₂O (HID, HID, HIE) | HD4, HD5, HE2, WT1, ZN6 | +2 |
| 7 | His₃ + OH⁻ (HID, HID, HIE) | HD6, HD7, HE3, OH1, ZN7 | +1 |
| 8 | Asp₂His₂ (HIE) | AP1 ×2, HE4 ×2, ZN8 | 0 |
| 9 | AspHis₃ (HID, HID, HIE) | AP2, HD8, HD9, HE5, ZN9 | +1 |
| 10 | His₄ (HID) | HDD ×4, Z10 | +2 |

Centres 11 and 12 (with two and three waters) are **not** built: ZAFF itself
advises against using them bonded (the waters deform). For those sites
`--keep-ions` is left. Centres 6 and 7 differ only in whether the water is H₂O
or OH⁻, something the crystal does not show, so they require `--zn-water
h2o|oh`. In centres 6, 7 and 9 the two HID are assigned by order of sequence.
ZAFF recommends another criterion (the one that forms an H bond with the HIE
goes first), and molechestra warns about it.

**Correction (2026-09-30): types that clash with ff14SB.** ZAFF uses as its own
types `N2`, `N3`, `NT`, `NY` (the N of the coordinating His) and `O2` (the
hydroxide of centre 7), but **those five types already exist in ff14SB** (N of
Arg, of Lys, amine, NY and the O of every carboxylate), and its `NONB`
redefines them. Loaded as it is, as the tutorial says, it changes the
Lennard-Jones of the **whole protein**. The serious case is `O2`: 1.77/0.152
instead of 1.6612/0.2100 for all the Asp, Glu and C-termini. It is in the prmtop
the tutorial itself publishes (2GIV), measured. They were renamed:

| ZAFF | molechestra | where |
|---|---|---|
| N2 | Z2 | prep + frcmod |
| N3 | Z3 | prep + frcmod |
| NT | ZT | prep + frcmod |
| NY | ZY | prep + frcmod |
| O2 | ZO | only the O of the hydroxide (OH1) and the terms of the hydroxide |

`O2` is also, in ZAFF, the **non**-coordinating O of the Asp of AP1. There it
stays `O2`, and the terms that name it next to a type ff14SB does not have (e.g.
`O2-C -D1`) are kept, because they cannot overwrite anything of the protein.
Declared consequence: that OD1 of AP1 carries the LJ of ff14SB and not that of
ZAFF.

**Correction (F180): the waters WT1, WT2 and WT3 go without the H–H bond.** In
the original, each of them brings a `LOOP H1 H2`, and tleap turns it into an
HW–HW bond of 1.5136 Å: the same trick with which TIP3P is made rigid. pmemd
only treats as rigid water (SETTLE) the `WAT` residues with `O`/`H1`/`H2` atoms
(`shake.F90`, `shake_setup`). Any other residue goes to the hydrogen SHAKE of
pmemd.cuda, which does not accept an H with two bonds and aborts when starting
the dynamics: "appears to have multiple bonds … illegal for SHAKEH". The `LOOP`
was removed from the three waters. That way SHAKE restrains the two O–H, and the
H–O–H angle is left flexible with the `HW-O1-HW` term (100 kcal/mol/rad²,
104.52°) that `ZAFF.frcmod` already brings: they are the values of `HW-OW-HW`
("TIP3P water") of parm98.dat and parm99EP.dat of AmberTools. No parameter was
added or changed, but that term, which with rigid water was inert, now acts: the
flexible angle of the Zn water was validated in dynamics neither by TIP3P
(rigid) nor by ZAFF, whose topology assumed rigid water (it brings `HW-HW-O1`
with k = 0). In that degree of freedom, the model departs from ZAFF's.
`validate` stops any H with two bonds outside the `WAT`.

**Verified (the GPU station).**
- **2GIV** (the system of the tutorial, centre 3). Against the official prmtop
  of the tutorial, the charges of the site (3 CY3 + HD1 + ZN3), the 4
  Zn–ligand bonds, the 11 angles and the 28 dihedrals that touch the Zn are
  **identical**. The only thing that differs is the LJ of the carboxylates,
  which in ours is that of ff14SB. After minimising, the Zn–ligand distances
  lie between 2.07 and 2.43 Å.
- **3KS3** (carbonic anhydrase II, centre 7 with `--zn-water oh`). Zn–N between
  2.00 and 2.04 Å and Zn–O of 1.87 Å after minimising.

---

## `hemo-cys-4zf6/` — P450 haem b, high-spin Fe(III), axial Cys

| | |
|---|---|
| Species | pentacoordinated haem b: high-spin Fe(III) (sextet), porphyrin 2−, deprotonated propionates, Cys thiolate; charge of the site **−2** (sum of the three `.mol2`) |
| Source | model of the official MCPB.py tutorial "Bonded model for a heme group" (cytochrome P450 BM3 pentamutant, PDB 4ZF6; P. Li and K. M. Merz Jr.); MCPB.py: P. Li, K. M. Merz Jr., *J. Chem. Inf. Model.* **56** (2016) 599–604, doi:10.1021/acs.jcim.5b00674 |
| Method | B3LYP/6-31G\* (Gaussian 09); Seminario for the Fe; RESP ChgModB; haem with GAFF (1) and AM1-BCC as a starting point; Fe LJ: IOD of Fe³⁺ in TIP3P (Li *et al.*, *J. Phys. Chem. B* **119** (2015) 883) |
| Downloaded from | `https://ambermd.org/tutorials/advanced/tutorial20/files/mcpbpy_heme/` (HM1.mol2, CM1.mol2, FE1.mol2, 4ZF6_mcpbpy.frcmod, HEM.frcmod, 4ZF6_tleap.in, 4ZF6_solv.prmtop), 2026-11-12 |
| Conditions | public page of the AMBER tutorial, the same as ZAFF; the original work is cited |
| Units | `HM1` (haem without the Fe), `FE1` (Fe), `CM1` (the coordinating Cys) |
| Force field | ff14SB (the CA of CM1 is `CX`) and TIP3P water: `separate` stops with any other |

**What was changed (2026-11-12): only the NAMES of the haem types.** The haem of
the tutorial is typed with GAFF (1) (`source leaprc.gaff`), and molechestra loads
GAFF2 for the ligand. GAFF and GAFF2 use the same names (`c3`, `cc`, `ha`…) with
different values: loaded together, the last one overwrites the first. The ten
haem types were renamed and every term that touches them was written out
explicitly in `HEMO_4ZF6.frcmod`, with the values of the **official prmtop of the
tutorial** (`tools/heme_metal/convert_4zf6.py`):

| GAFF | molechestra | | GAFF | molechestra |
|---|---|---|---|---|
| c | cG | | cf | cM |
| c2 | cH | | ha | hG |
| c3 | cI | | hc | hH |
| cc | cJ | | o | oG |
| cd | cK | | | |
| ce | cL | | | |

Two conditions for the new names, measured: the **first letter** is that of the
original type (tleap decides whether a bond "has a hydrogen", which is what
SHAKE restrains, by the type and not by the element; with types `j7`/`j8` the 30
C–H of the haem were left out of SHAKE, F121) and the **alphabetical order**
between types is the same (tleap sorts the atoms of the impropers by type). The
second letter in upper case is used neither by GAFF, GAFF2, ff14SB nor Lipid21.
It is used by two force fields of AmberTools 26 that molechestra does **not** load:
`amberdyes.dat` (`cG`, `hG`) and LignAmb25 (`cH`, `cM`). A test verifies that
molechestra does not load them.

Why from the prmtop and not from `gaff.dat`: the `gaff.dat` of AmberTools 26
differs from the one the authors used in 88 angles of the haem (e.g. `o-c-o`
77.9 against 77.94), so rebuilding the haem with today's GAFF no longer gives
the published model.

**Verified (the GPU station, `tools/heme_metal/equiv_4zf6.sh`).** 4ZF6 built with
the renamed package and `leaprc.gaff2` loaded, against the official
`4ZF6_solv.prmtop` without solvent: 7532 bonds, 13 683 angles, 20 089 dihedrals,
the 30 impropers of the site and the charges and the LJ of the 83 atoms of the
site **identical**; charge of the site −2.0000; 30 C–H of the haem in
`BONDS_INC_HYDROGEN`, as in the official one.

**What it covers and what it does not.** Only the pentacoordinated P450 with
`--heme-state fe3-hs` (the form with substrate and without axial water; e.g.
2CPP). It is a transfer from another protein, like ZAFF, and `separate` prints
the distances of the crystal next to those of the model (r0 of Fe–S 2.32 Å; Fe–N
2.07–2.11 Å). The resting P450 (with axial water, low spin), the globins and the
bis-His cytochromes go through MCPB.py (`--metal-sites mcpb --heme-state ...`).

**Evaluated and not included:** the haem of Bryce's AMBER Parameter Database is
Giammona's (a 1984 thesis; Case and Bayly): with no declared spin species ("six-
coordinate ligand bound" Hb/Mb), charges with no documented method, types
`CX`/`CB`/`CC`/`NB` that exist in ff14SB (with `MASS CX 12.0` redefined) and
without a unit for the O₂/CO it assumes. The one of Shahrokh *et al.* (J.
Comput. Chem. 2012) is not in that database: it is in the supplementary material
of the journal.

---

## Haem c: there is no package; it goes through MCPB.py + Psi4

Haem c (`HEC`) is bonded to the chain by **two thioethers** (the SG of the Cys
of the CXXCH motif replace the leaving H1/H2 that the CCD gives to CAB and CAC).
There is no package for it in this directory: the review of 2026-11-23 (the
table below) found no AMBER parameters that were complete, free **and** with a
documented method. It is built with `--metal-sites mcpb --heme-state <state>`
from the mmCIF (the thioethers are read from the `_struct_conn`, never from the
geometry).

Model:

- the unit of the haem ends at CAB and CAC; the two Cys stay **whole** in the
  chain and the SG–CAB and SG–CAC bonds are declared in tleap;
- the two Cys enter MCPB's QM models as residues of the site
  (`additional_resids`): the small model carries their side chains (the CA as a
  methyl) and the large one, the stretch of chain up to the His, so the haem is
  fitted **with the real thioethers**. It is what the two published works that
  could be read do: Henriques 2013 cuts the Cys at the Cβ as a methyl (p. 7 of
  the manuscript) and Autenrieth 2004 uses "ethylthioethermethyl" groups. MCPB
  gives them a RESP charge and a unit of their own (`CX1`, `CX2`);
- antechamber needs a closed molecule for the starting AM1-BCC: the haem goes
  through it with a bonding H on CAB/CAC (C–H 1.09 Å, the CT–H1 of
  `parm10.dat`); that H comes off before MCPB, its charge goes to CAB/CAC and
  the H of CAB/CAC are retyped `hc` → `h1` (GAFF2's rule for a C with an S);
- the terms of the SG–CAB bond (`S-c3`, `2C-S-c3`, `X-S-c3-X`…) come from
  `parmchk2` on a fragment with the real types (the Cys with those of its unit,
  the haem with those of MCPB's unit), filtered as in the modified residues
  (only terms with a GAFF type). They are GAFF2 analogies, not a joint fit.

**Declared limitations.** The SG–CAB bond and its angles and dihedrals are GAFF2
analogies. With `--mcpb-no-opt` the r0 of the Fe are the distances of the
crystal. `methods` says so.

**Validation of charges.** Against Henriques 2013, Table 2, "RESP MC Fixed Opt"
(united atom: the apolar H are added to their carbon), atom by atom over the
macrocycle, its methyls and the C of the thioethers (n = 37; neither the axis
nor the Cys, which in 1HRC are other ones and in Henriques are cut at the Cβ).
A systematic bias that goes with the number: Henriques has no propionates (their
models add up to 0/+1) and their set is multiconformational over the four
haems; molechestra's carries the two carboxylates and is from a single haem, so C2A,
C3D and their neighbours come out polarised even when everything is right. It is
reported with the signed mean. The number goes in PROJECT §5.27 bis when the QM
finishes.

Multihaem: MCPB does not accept several open-shell Fe in one run. If all the
haems c are equivalent (state of the Fe, axial ligands by role, the two
thioethers, the same atoms), the QM is done for the first one in the order of
the structure and its parameters pass to the others, including the equilibrium
Fe–ligand distances of its geometry. Henriques 2013 warns that a single set of
charges for all the haems "can indeed be a significant approximation" (pp.
10-11) and at the same time finds that the multiconformational sets do not
improve much on the one from a single haem (p. 21). Non-equivalent haems abort.

## Sources of haems reviewed (2026-11-23)

Each DOI was verified against Crossref (title and authors). "Free" = it can be
downloaded without registration and with permission to use it.

| Source | What it covers | Access | Decision |
|---|---|---|---|
| Autenrieth, Tajkhorshid, Baudry, Luthey-Schulten, *J. Comput. Chem.* **25** (2004) 1613–1622, doi:10.1002/jcc.20079, with its supplementary (`v25.1613_new_par`, `_new_top`, `_resp_charge`, `_hf_mul_charge`) | haem c of cytochrome c (His/Met), reduced and oxidised. QM model: haem + imidazole + dimethyl sulfide + the two thioethers as "ethylthioethermethyl" groups (the S of the Cys **is** in the model); core optimised at B3LYP/6-31G*, side chains with HF. For AMBER: RESP on an HF/6-31G* ESP with the Fe **fixed** to its Mulliken charge and the N adjusted by hand | Wiley, paywalled; a private copy contributed to the project (2026-11-23) | not included: the bonded terms are from CHARMM; the RESP charges are only in a figure, with two decimals and the H added to their heavy atom (there are no whole-atom charges for AMBER). It serves as a comparison by groups |
| Shahrokh, Orendt, Yost, Cheatham, *J. Comput. Chem.* **33** (2012) 119–133, doi:10.1002/jcc.21922, with its supplementary (`jcc_21922_sm_suppinfo.doc`) | P450 haem b with Cys in four states of the cycle (high-spin penta, resting, dioxygen, compound I): `.mol2` of the haem and of the Cys and one `.frcmod` per state | the supplementary cannot be downloaded without PMC's browser challenge and has no open licence; a private copy contributed to the project (2026-11-23) | not included in the repository (it is not free and downloadable without registration). It is the only thing with AMBER parameters for a ligand on the Fe (O₂, compound I): a decision of the project if it is used outside the library. It is not haem c |
| Henriques, Costa, Calhorda, Machuqueiro, *J. Phys. Chem. B* **117** (2013) 70–82, doi:10.1021/jp3082134, with its supplementary | charges of the bis-His haem c of the cytochrome c3 of *D. vulgaris* Hildenborough (2CTH), ox/red, six schemes. QM model: haem c + side chains of the His + those of the Cys cut at the Cβ (methyl), **with the S**; without propionates; B3LYP, 6-31G(d) and LANL2TZ(f) on the Fe | ACS, paywalled; a private copy contributed to the project | united-atom charges for GROMOS: they are not an AMBER package. Table 2 ("RESP MC Fixed Opt") is the reference molechestra's haem c is validated against (`tools/heme_metal/compare_hemo_c_henriques.py`) |
| Crespo, Martí, Kalko, Morreale, Orozco, Gelpí, Luque, Estrin, *J. Am. Chem. Soc.* **127** (2005) 4433–4444, doi:10.1021/ja0450004, with its supplementary | a QM-MM study (SIESTA, PBE) of trHbN | ACS, paywalled; a private copy contributed to the project | it does **not** bring bonded terms of the haem: neither the article nor the supplementary contains those of `frcmod.conste`. The attribution to Crespo comes only from Cruzeiro 2018 |
| AmberTools `leaprc.conste` (`conste.lib` + `frcmod.conste`); Cruzeiro, Amaral, Roitberg 2018, doi:10.1063/1.5027379 (arXiv 1803.09652, read) | **bis-His** haem c (`HEH`), charges adapted from Henriques; the reduced state is in `parmed/amber/titratable_residues.py` (lines 1001-1023) | free (it comes with AmberTools) | **it is not offered as a package; it is left as a reference** (scientific review of 2026-11-23, measured with tleap and parmed): `frcmod.conste` is not traceable to any primary source (see Crespo) and the LJ of the Fe (1.20/0.05) has no source; it overwrites ff14SB in `CB-CB` (418/1.357 against 520/1.370), `X-CB-CB-X` and `MASS CX/CD/CY 12.0` (it changes the mass of every protein CA); the `PRN` propionate does not build (tleap: Errors = 12); the Cys have the CB as `CT`, while ff14SB's CYX uses `2C`/`CX`. The same criterion with which Giammona and BioDC were rejected |
| BioDC (Guberman-Pfeffer), `github.com/Mag14011/BioDC`, `V2.2/ForceFieldLib/` (MIT licence) | haem c and b, His/His and His/Met, ox/red: RESP `.lib` + frcmod from MCPB | free | **not included**: the method of those charges and frcmod is not documented in any accessible work (Guberman-Pfeffer *J. Phys. Chem. B* **126** (2022) 10083, doi:10.1021/acs.jpcb.2c06822, and its preprint use Crespo + Henriques; *Protein Sci.* 2024, PMC11232281, describes only the bis-His b), the LJ of the Fe is the IOD for **OPC**, the frcmod of the **oxidised** His/His haem c brings the LJ of **Fe²⁺**, and the porphyrinic one depends on `frcmod.conste`. The same criterion with which Giammona was rejected. It serves as a comparison |
| AMBER Parameter Database (Bryce, Manchester) | — | `amber.manchester.ac.uk` and `personalpages.manchester.ac.uk/.../amber/` do not respond (2026-11-23); in the archive.org copy (January 2026) the only haems are Giammona's | nothing new |
| Ahn, Seitz *et al.*, haems b/d of cytochrome bd oxidase (Zenodo 10.5281/zenodo.4742814; `github.com/shirleyahn/bd_oxidase_ff`) | haems b558, b595 and d | free | it is not haem c and it carries no ligands on the Fe |
| Li and Merz, "Parameterization of a dioxygen binding metal site using the MCPB.py program", *Methods Mol. Biol.* **2199** (2021) 257–275 | the MCPB procedure for an O₂ on a metal | a chapter (MCPB.py cites it when it runs) | a method, not haem parameters |

**Haems with a ligand on the Fe** (O₂, CO, NO, CN⁻, imidazole, OH⁻; compound I
of P450): no complete and free AMBER set was found. Shahrokh 2012 brings `.mol2`
and `.frcmod` of the dioxygen and of P450's compound I, but its supplementary is
neither free nor downloadable without registration; `frcmod.conste` brings
`FE-LO`/`FE-LC` terms (O₂/CO) with no source and with no units or charges for
the ligand. They still abort in `separate` and go through `molechestra mcpb` with an
entry written by hand.

---

## Outside the library: parameters the user supplies

What is not free is not redistributed in this directory, but whoever has the
files can use them with `--metal-site-params DIR`
(`molechestra/metal_external.py`; the format of the `site.json` is in the MANUAL).
molechestra checks that the heavy atoms of each unit are those of the crystal, that
the charges add up to the declared charge of the state and that every type has
an element; it copies the files to the working directory, renames the GAFF 1
types if need be (the rule of the 4ZF6 package, copying the `gaff.dat` lines of
those types, wildcards included, with no `parmchk2` analogies) and `methods`
writes the citation, "contributed by the user, not distributed with molechestra" and
the sha256 of each file.

The case that motivated it: **Shahrokh et al. 2012** (doi:10.1002/jcc.21922).
Their supplementary brings, as text inside a Word file, three files per state:
`HEM.mol2` (haem + Fe, and the O₂ inside the same unit in DIOXY; GAFF 1 types
and `fe`, `oa`, `ob`), `CYP.mol2` (the proximal Cys, CA `CT` and SG `SH`) and a
`.frcmod` (IC6, DIOXY, CPDI). Each block has to be copied to its file without
breaking the lines. The Cys with the CA as `CT` does not carry ff14SB's backbone
corrections (like the Cys of Fe4S4), and `methods` says so. Two things measured
on those files:

- in the `HEM.mol2` of DIOXY, `O2A` and `O1D` have their names swapped with
  respect to their own geometry (`O2A` is bonded to CGD, `O1D` to CGA): they
  have to be swapped in the user's copy; molechestra detects it (F273);
- the authors worked in the days of GAFF 1.4 (March 2010; a copy in
  `openmmforcefields`, `openmmforcefields/ffxml/amber/gaff/dat/gaff-1.4.dat`,
  whose `gaff-1.81.dat` is byte for byte identical to that of AmberTools 26). For
  their haem, 1.4 and 1.81 differ in 68 of 76 bonds and 100 of 130 angles (up to
  8.6° and 0.016 Å); impropers, charges and LJ the same. That is why the
  manifest accepts `gaff_dat` (F272).

With those two fixes, 1DZ8 (P450cam with O₂, chain A) reaches `validate` and the
site (HEM + CYP) is identical, term by term, to the one built as the authors did
(`leaprc.gaff` with 1.4 + DIOXY.frcmod): 92 bonds, 169 angles, 272 dihedral
terms, 2 impropers, 85 charges and LJ, 0 differences.

---

## Three traps molechestra solves

- **tleap numbers consecutively from the resseq of the first residue** of the
  file. In 2GIV, which starts at 4, `bond mol.34.SG` would point at another
  residue. tleap gets a copy of the complex with the first residue at 1
  (`complex_tleap.pdb`).
- **pdb2pqr turns His rings** to optimise H bonds, and it runs without the
  metal. In 3KS3 it turns His94 and leaves its CE1 2.01 Å from the Zn (and the H
  at 1.15 Å). `protonate` gives the coordinating residues back the geometry of
  the crystal and warns about it.
- **The docking receptor has to bring the metals**, or the ligand ends up on top
  of the Zn: `recprep` includes the bonded sites and the ions of `--keep-ions`.
