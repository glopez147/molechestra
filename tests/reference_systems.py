"""Expectations of the acceptance test (spec §13).

Real reference numbers from the Saccharomyces IRED project, except for the
`pinned` blocks, which are molechestra's own: see "F237: the two modes of the
suite" below, because it changes what it means for a system to "pass". The
acceptance suite (test_acceptance.py) reproduces these systems with
'molechestra all' and checks the results within tolerance. It needs the 'molechestra'
conda env active and the reference input structures (see INPUTS_DIR).
"""

# Force field and charge model with which these numbers were MEASURED.
# Since 2026-09-18 the molechestra default is gaff2 + ABCG2; these systems were
# run with gaff + AM1-BCC, and the difference is not cosmetic: `addions`
# places the neutralising ions on a grid that depends on the solute's vdW
# radii, so with GAFF2 the Na+ land elsewhere, the enclosing box changes and
# `solvateoct` adds more water (in 5G6R holo, 87337 -> 91290 atoms).
# Verified on the GPU station (RTX 5080) on 2026-09-18 by isolating the variable: with the
# SAME .lib files and the same complex.pdb, only changing leaprc.gaff ->
# leaprc.gaff2, the waters go from 26269 to 27592.
#
# That is why the suite pins the force field: its job is to reproduce
# documented measurements, not to follow the default. The new default is
# covered separately, with the '5G6R_holo_gaff2' system further down.
DEFAULT_ACCEPTANCE_FF = {"ff_ligand": "gaff", "charge_model": "bcc"}

# Tolerances (spec §13)
AFFINITY_TOL = 2.0          # kcal/mol (docking tolerance 1-2)
SALT_MIN_MM = 149.9
SALT_MAX_MM = 151.6
ATOM_TOL = 0                # number of atoms: exact (after the same preparation)
# F128: P53110/LYS9/DFR1 were measured on a prmtop from another preparation
# (the docked pose of the 2026-06 protocol is not the one molechestra picks), and
# `solvateoct` fills the box with a few waters more or fewer. The salt does
# not contribute: the NaCl pairs match and, with addionsrand seed 42 (F111),
# each pair replaces 2 waters (-4 atoms) equally on both sides. What remains
# is whole waters: the difference has to be a multiple of 3 (TIP3P). The cap
# has no theoretical basis: it is the MINIMUM difference that explains what
# was observed on the lab server on 2026-11-13 (DFR1 31038 vs 31023 = 15 atoms =
# 5 waters; P53110 87595 vs 87592 = 1 water; PRO3 exact).
ATOM_TOL_WATERS_IRED = 5    # TIP3P waters (3 atoms each)

# --- F237: the two modes of the suite --------------------------------------- #
# Vina CPU docking is NOT portable between machines (same binary, same
# inputs, same seed, the number of threads plays no part: ANALISIS F237).
# Since `placepose` picks by reactive distance from a list of nearly
# degenerate poses, the chosen pose changes from machine to machine and with
# it the solute envelope, i.e. how many waters `solvateoct` puts in.
#
# That is why the suite has TWO modes (MOLECHESTRA_ACCEPTANCE_POSE):
#
#   'pinned' (DEFAULT): the pose is pinned with `--use-pose` (the 'pinned'
#       block of each system). The number of atoms measures SOLVATION again
#       and not the docking lottery. Docking is still checked through the
#       affinity (+/-2 kcal/mol) and through the F19 check that all poses
#       were evaluated. What is lost: in this mode the suite does NOT
#       exercise the productive-geometry criterion of `placepose`, and pose
#       #1 (the best-scoring one) need not be productive -- in P53110 it is
#       at 7.0 A.
#       CAREFUL: `--use-pose` neutralises ONE of the two draws. With the
#       'publication' preset (3 runs with different seeds) `s05_dock`
#       promotes the BEST-scoring run as canonical, and that `min` could also
#       change between machines. In DFR1 it did not -- both machines
#       converged and both picked the run with seed 7961, with the same
#       -6.802 -- but the risk is there and this change does not cover it.
#
#   'auto' (optional): the automatic criterion, as until 2026-11-21. It is
#       the mode that compares against the numbers of the 2026-06 protocol,
#       and the one that DOES exercise `placepose`, at the cost of not being
#       portable between machines.
#
# Measured on 2026-11-21 on the GPU station (Ryzen 9 9900X3D, glibc 2.39) and
# on the lab server (Ryzen 7 3700X, glibc 2.35), same commit and same inputs
# (manifest md5s verified on both):
#
#   | system  | auto GPU st. | auto lab srv | pose 1 GPU st. | pose 1 lab srv |
#   |---------|--------------|--------------|----------------|----------------|
#   | P53110  | 87595        | 87595        | 87592          | 87592          |
#   | PRO3    | 89939        | 89939        | 89987          | 89990          |
#   | DFR1    | 31065        | 31038        | 30990          | 30990          |
#
# ('GPU st.' is the GPU station, 'lab srv' the lab server.)
#
# What matches between machines is the RANK, not the conformation: pose #1 of
# P53110 scores -7.446 on the GPU station and -7.434 on the lab server, and
# that of PRO3 -6.493 and -6.430 (with 4.519 and 4.571 A of reactive
# distance). They are different poses that give the same number of atoms.
# The only case with a proof of identity is DFR1, where `complex.pdb` comes
# out with the same md5 on both.
#
# Spread BETWEEN MACHINES, which is what decides each mode:
#
#   | system  | auto | pose 1 |
#   |---------|------|--------|
#   | P53110  |  0   |   0    |
#   | PRO3    |  0   |   1    |  <- here pinning the pose makes it WORSE
#   | DFR1    |  9   |   0    |  <- the only one that failed
#
# That is: pinning the pose fixes DFR1 (9 -> 0 waters), ties on P53110 and
# makes PRO3 WORSE (0 -> 1). It is not "the portable mode" in the abstract:
# it is the mode that bounds the spread to <= 1 water in all three, against
# 9 for the automatic one, with n = 2 machines and 3 systems.
ATOM_TOL_WATERS_PINNED = 1
# The 1 comes from a SINGLE non-zero observation (PRO3, 89987 vs 89990) and
# is fitted to the data with ZERO margin, just like the 5 of F128 -- which
# broke with the first new machine. A third machine may break this one too:
# if it does, measure again, do not loosen the number.
#: 'auto' mode, ONLY for DFR1: it is the only system whose spread between
#: machines exceeds the 5 waters of F128 (31065 on the GPU station against 31023 of
#: the protocol = 14). It does not apply to the others: P53110 differs by 1
#: water on both machines and loosening its tolerance to 14 would be
#: loosening without evidence. Used through the per-system key
#: `atom_tol_waters_auto`.
ATOM_TOL_WATERS_AUTO_DFR1 = 14

# Each system: inputs + expected numbers.
# 'inputs': resolved in tests/data/<key>/ (structure + smiles).
SYSTEMS = {
    "P53110": {
        "structure": "P53110.cif",
        "smiles": "C1=[NH+]CCc2c1[nH]c1ccccc21",   # DHbC iminium (+1)
        "cofactor_resname": "NDP",
        "cofactor_lib_resname": "NPH",
        "center_atom": "C4N",
        "lig_reactive": 1,               # iminium N (SMILES order)
        "select_by": "distance",
        # F128: prmtop WITH salt (87888 was the pre-salt one: 87888 - 4*74)
        "atoms": 87592,
        "atom_tol_waters": ATOM_TOL_WATERS_IRED,
        "lig_copies": 1, "cof_copies": 1,
        "charge": 0,
        "nacl_pairs": 74,
        # P53110_dock_out.pdbqt: the best of the 20 is -7.445 and the
        # protocol's DBC_pose.pdb is that same pose (#1, 0.17 A):
        # chosen = best (F130)
        "best_affinity": -7.45,
        "chosen_affinity": -7.45,
        "reactive_distance": 4.69,       # A, ligand -> C4N
        # F237. Pose #1 is the best of the 20 and is ALSO the protocol's (the
        # 2026-06 DBC_pose.pdb is that same pose, 0.17 A): pinning it gives
        # back the protocol number EXACTLY, and on both machines.
        # Careful: at 7.0 A from C4N, that pose is not the productive geometry.
        "pinned": {
            "use_pose": 1,
            "atoms": 87592,              # GPU station and lab server, 2026-11-21
            "chosen_affinity": -7.44,    # -7.446 GPU station / -7.434 lab server
            "reactive_distance": 7.02,   # 7.015 on both
        },
    },
    "PRO3": {
        "structure": "PRO3.cif",
        "smiles": "C1=[NH+]CCc2c1[nH]c1ccccc21",
        "cofactor_resname": "NDP",
        "cofactor_lib_resname": "NPH",
        "center_atom": "C4N",
        "lig_reactive": 1,
        "select_by": "distance",
        "his_override": "A:45=HIP,A:75=HID,A:236=HID,A:242=HID",
        "atoms": 89939,
        "lig_copies": 1, "cof_copies": 2,   # dimer: 2 NADPH
        "charge": 0,
        "nacl_pairs": 73,
        # F130: amber_prep/PRO3_dimer_work/pose_selection.txt. The best of the
        # 20 poses (all_poses) is -6.385; the one chosen by distance (pose 14,
        # 4.253 A) has -5.603.
        "best_affinity": -6.39,
        "chosen_affinity": -5.60,
        "reactive_distance": 4.25,
        # F237. PRO3 is the system where pinning the pose LOSES on both axes,
        # and it is worth saying so: with the automatic criterion both
        # machines give 89939, which is the protocol number EXACTLY (0 waters
        # of spread); with the pose pinned they give 89987 and 89990, i.e.
        # 1 water of spread and 16-17 waters away from the protocol. The
        # reason is that here the protocol did not use the best pose but the
        # one chosen by distance (its #14, 4.253 A). It goes into 'pinned'
        # mode anyway so that all three systems are measured by the same
        # rule; anyone who wants the comparison against the protocol has the
        # 'auto' mode.
        "pinned": {
            "use_pose": 1,
            "atoms": 89987,              # GPU station; lab server 89990 (1 water)
            # salt: 149.82 mM on both, 0.08 mM below the protocol band. Same
            # N-rounding effect as in 5G6R_holo_gaff2.
            "salt_min_mM": 149.7,
            "salt_max_mM": 150.0,
            "chosen_affinity": -6.46,    # -6.493 GPU station / -6.430 lab server
            "reactive_distance": 4.55,   # 4.519 GPU station / 4.571 lab server
        },
    },
    "LYS9": {
        # 2AXQ (crystal, chain A) + NADPH grafted by TM-align from 4OQY: the
        # protocol's real input is a PDB, not an mmCIF (see the input mapping
        # in ANALISIS.md F127). The new Boltz-2 LYS9 is another system
        # (64256 atoms) and is NOT the one behind these numbers.
        "structure": "LYS9.pdb",
        "smiles": "C1=[NH+]CCc2c1[nH]c1ccccc21",
        "cofactor_resname": "NDP",
        "cofactor_lib_resname": "NPH",
        "center_atom": "C4N",
        "lig_reactive": 1,
        "select_by": "distance",
        # F128: prmtop WITH salt (81016 was the pre-salt one: 81016 - 4*67)
        "atoms": 80748,
        "atom_tol_waters": ATOM_TOL_WATERS_IRED,
        "lig_copies": 1, "cof_copies": 1,
        "charge": 0,
        "nacl_pairs": 67,
        # F237: LYS9 has NO 'pinned' block on purpose. It aborts in `assemble`
        # (F129) because of clashes of the input COFACTOR, before reaching
        # tleap: pinning the pose changes nothing and the 'pinned' mode
        # numbers cannot be measured. It runs with the automatic criterion in
        # both modes.
        #
        # F336: the abort IS the expectation (project decision, 24/11).
        # 15 hard pairs, all NPH vs protein (adenine inside PHE79), already in
        # the protocol's input (F129): molechestra must refuse it with rc=4
        # (ValidationError) in `assemble` and blame the COFACTOR, not the pose.
        # The fragments are the stable part of report_clashes' message
        # (s08_assemble.py), not the whole sentence. 'atoms', 'nacl_pairs'
        # etc. above stay as the 2026-06 protocol record (F128); with an
        # expected abort they are not compared.
        "expect_abort": {
            "rc": 4,
            "stage": "assemble",
            "message": ["[assemble]",
                        "the COFACTOR is overlapping the protein",
                        "NPH"],
            "not_in_message": ["--use-pose"],
        },
    },
    "DFR1": {
        "structure": "DFR1.cif",
        "smiles": "C1=[NH+]CCc2c1[nH]c1ccccc21",
        "cofactor_resname": "NDP",
        "cofactor_lib_resname": "NPH",
        "center_atom": "C4N",
        "lig_reactive": 1,
        "select_by": "distance",
        # F128: prmtop WITH salt (31123 was the pre-salt one: 31123 - 4*25)
        "atoms": 31023,
        "atom_tol_waters": ATOM_TOL_WATERS_IRED,
        "atom_tol_waters_auto": ATOM_TOL_WATERS_AUTO_DFR1,   # F237
        "lig_copies": 1, "cof_copies": 1,
        "charge": 0,
        "nacl_pairs": 25,
        # F237. This is THE system that uncovered the problem: with the
        # automatic criterion it gives 31065 on the GPU station and 31038 on the lab server
        # (9 waters). With the pose pinned both machines give 30990 and
        # `complex.pdb` comes out with the SAME md5 (134bffbf...): the only
        # difference left was which pose each search found.
        "pinned": {
            "use_pose": 1,
            "atoms": 30990,              # GPU station and lab server, 2026-11-21
            # salt 151.82 mM: 0.22 above the protocol band, because of the
            # rounding of N over 9139 waters (one pair is worth ~6 mM here).
            "salt_min_mM": 151.7,
            "salt_max_mM": 151.9,
            "chosen_affinity": -6.80,    # -6.802 on both
            "reactive_distance": 4.45,   # 4.449 on both
        },
    },

    # --- 5G6R: the two cases that can run with what ships in the repo ------ #
    # The structure comes in tests/fixtures/ and molechestra parameterises the cofactor
    # by itself (Ryde's .prep/.frcmod are not needed). Numbers measured on
    # the GPU station on 2026-09-09 (internal deployment log).
    "5G6R_holo": {
        "structure": "5G6R.cif",
        "structure_dir": "tests/fixtures",  # relative to the repo root
        "smiles": "C1=[NH+]CCc2c1[nH]c1ccccc21",
        "cofactor_resname": "NDP",
        "auto_cofactor_params": True,    # antechamber + CCD, without Ryde
        "center_atom": "C4N",
        "lig_reactive": 0,               # iminium C (the one receiving the hydride)
        "select_by": "distance",
        "atoms": 87337,
        "lig_copies": 1, "cof_copies": 2,
        "cofactor_lib_resname": "NDP",
        "charge": 0,
        "nacl_pairs": 71,
        "best_affinity": -6.77,
        "reactive_distance": 3.51,
    },
    # --- the same 5G6R holo with the NEW DEFAULT (gaff2 + ABCG2) --------- #
    # Measured on the GPU station on 2026-09-18. Same docking (-6.77, pose #7,
    # 3.51 A) and complex.pdb byte-identical to the case above: the only
    # thing that changes is the solvated system, through the effect of the
    # vdW radii on addions described above.
    "5G6R_holo_gaff2": {
        "structure": "5G6R.cif",
        "structure_dir": "tests/fixtures",
        "smiles": "C1=[NH+]CCc2c1[nH]c1ccccc21",
        "cofactor_resname": "NDP",
        "auto_cofactor_params": True,
        "center_atom": "C4N",
        "lig_reactive": 0,
        "select_by": "distance",
        "ff_ligand": "gaff2",
        "charge_model": "abcg2",
        "atoms": 91290,
        "lig_copies": 1, "cof_copies": 2,
        "cofactor_lib_resname": "NDP",
        "charge": 0,
        "nacl_pairs": 75,
        # N = round(150 * 27592 / 55500) = 75, and addionsrand replaces 150
        # waters: 55500 * 75 / 27442 = 151.7 mM. That is 0.08 mM above the
        # protocol band [149.9, 151.6], which was measured on smaller boxes.
        # It is the same rounding effect already documented, not a failure:
        # one salt pair is worth ~2.0 mM in this system, so no N lands closer.
        "salt_min_mM": 151.5,
        "salt_max_mM": 151.9,
        "best_affinity": -6.77,
        "reactive_distance": 3.51,
    },

    "5G6R_apo": {
        "structure": "5G6R.cif",
        "structure_dir": "tests/fixtures",
        "smiles": "C1=[NH+]CCc2c1[nH]c1ccccc21",
        "apo": True,                     # --no-cofactor + fpocket
        "ignore_het": True,              # the crystal NDP is dropped on purpose
        "center_on": "pocket",
        "pockets": 2,
        "select_by": "affinity",
        "atoms": 84223,
        "lig_copies": 1, "cof_copies": 0,
        "charge": 0,
        "nacl_pairs": 68,
        "best_affinity": -5.89,
    },
}
