"""Regressions for findings F143-F150 (STATUS backlog, 2026-11-13)."""
from __future__ import annotations

import logging


# --------------------------------------------------------------------------- #
# F143: terminal residue with an incomplete backbone (1UNL, 2BSM)              #
# --------------------------------------------------------------------------- #
def _at(name, resname, chain, resseq, record="ATOM"):
    from molechestra.pdbio import Atom
    return Atom(record, 0, name, resname, chain, resseq, 0.0, 0.0, 0.0,
                name[0])


def _res(resname, chain, resseq, names=("N", "CA", "C", "O")):
    return [_at(n, resname, chain, resseq) for n in names]


def test_removes_terminal_residue_without_backbone_f143(caplog):
    """1UNL: GLY D 294 comes with only the N. pdb2pqr aborts with 'Too few atoms
    present'. It is the C-terminal end: it is removed with a warning."""
    from molechestra.s01_separate import _drop_ends_without_backbone
    atoms = (_res("MET", "D", 1, ("N",)) + _res("ALA", "D", 2)
             + _res("SER", "D", 3) + _res("GLY", "D", 294, ("N",))
             + _res("ALA", "E", 1) + _res("GLY", "E", 294, ("N",)))
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        kept, removed = _drop_ends_without_backbone(atoms)
    keys = {(x.chain, x.resseq) for x in kept}
    assert keys == {("D", 2), ("D", 3), ("E", 1)}
    assert [q["residuo"] for q in removed] == ["MET D1", "GLY D294",
                                                "GLY E294"]
    assert "GLY D294" in caplog.text and "pdb2pqr" in caplog.text


def test_touches_neither_caps_nor_complete_residues_f143():
    """ACE/NME have no N-CA-C and are NOT removed; neither is a complete residue."""
    from molechestra.s01_separate import _drop_ends_without_backbone
    atoms = (_res("ACE", "A", 0, ("C", "O", "CH3")) + _res("ALA", "A", 1)
             + _res("GLY", "A", 2) + _res("NME", "A", 3, ("N", "CH3")))
    kept, removed = _drop_ends_without_backbone(atoms)
    assert kept == atoms and removed == []


def test_interior_residue_without_backbone_is_not_removed_f143():
    """In the middle of the chain removing it opens a gap: it is not touched here
    (the user decides, with the protonate message)."""
    from molechestra.s01_separate import _drop_ends_without_backbone
    atoms = (_res("ALA", "A", 1) + _res("GLY", "A", 2, ("N",))
             + _res("ALA", "A", 3))
    kept, removed = _drop_ends_without_backbone(atoms)
    assert kept == atoms and removed == []


def test_pdb2pqr_too_few_atoms_explains_what_to_do_f143():
    from molechestra.errors import StageError
    from molechestra.s02_protonate import _explain_pdb2pqr_failure
    err = StageError(
        "[protonate] el comando externo fallo con exit code 1.\n"
        "    ValueError: Too few atoms present to reconstruct or cap residue "
        "GLY A 57 in structure! This error is generally the result of a "
        "residue missing a backbone atom")
    result = _explain_pdb2pqr_failure(err)
    assert "GLY A 57" in str(result)
    assert "--on-gaps" in str(result)
    other = StageError("[protonate] something else")
    assert _explain_pdb2pqr_failure(other) is other


# --------------------------------------------------------------------------- #
# F144: the CCD SMILES of 1GPK is the enantiomer of the crystal ligand        #
# --------------------------------------------------------------------------- #
#: Huperzine A, CCD SMILES (HUP, OpenEye; redock_astex/ligandos.csv) and its
#: enantiomer (both stereocentres inverted)
HUP = "C/C=C/1\[C@@H]2CC3=C([C@]1(CC(=C2)C)N)C=CC(=O)N3"
HUP_ENANT = "C/C=C/1\[C@H]2CC3=C([C@@]1(CC(=C2)C)N)C=CC(=O)N3"


def _in_3d(smi):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    assert AllChem.EmbedMolecule(m, randomSeed=42) == 0
    return Chem.RemoveHs(m)


def test_stereo_differs_detects_the_enantiomer_f144():
    import pytest
    pytest.importorskip("rdkit")
    from rdkit import Chem

    from molechestra.redock import stereo_differs
    smi = Chem.MolFromSmiles(HUP)
    # the crystal reference: coordinates, with no stereo assigned beforehand
    assert stereo_differs(smi, _in_3d(HUP)) is None
    diff = stereo_differs(smi, _in_3d(HUP_ENANT))
    assert diff is not None and "/m" in diff
    # without stereocentres there is nothing to compare
    assert stereo_differs(Chem.MolFromSmiles("CCO"), _in_3d("CCO")) is None


def test_redock_warns_if_the_reference_is_another_stereoisomer_f144(
        tmp_path, monkeypatch, caplog):
    import json

    import pytest
    pytest.importorskip("rdkit")
    from types import SimpleNamespace

    from molechestra import redock as R
    from molechestra.paths import Paths

    pose, ref = _in_3d(HUP), _in_3d(HUP_ENANT)
    args = SimpleNamespace(redock_resname="HUP", redock_ref=None,
                           redock_cutoff=None, ligand_ref_resname=None)
    paths = Paths(tmp_path)
    ctx = SimpleNamespace(args=args, paths=paths, work=tmp_path,
                          state=SimpleNamespace(record=lambda *a, **k: None))
    paths.dock_out.parent.mkdir(parents=True, exist_ok=True)
    paths.dock_out.write_text("x")
    monkeypatch.setattr("molechestra.s07_placepose._load_poses", lambda p: [pose])
    monkeypatch.setattr(R, "_reference", lambda *a, **k: (ref, "cristal"))
    with caplog.at_level("INFO", logger="molechestra"):
        R.redock_cmd(ctx)
    assert "STEREOISOMER" in caplog.text
    d = json.loads((tmp_path / "redock.json").read_text(encoding="utf-8"))
    assert d["estereo_coincide"] is False and "/m" in d["estereo_diferencia"]


# --------------------------------------------------------------------------- #
# F145: --center-on ligand with several copies of the ligand                   #
# --------------------------------------------------------------------------- #
def _copies(*keys):
    atoms = []
    for chain, resseq, x in keys:
        for j, n in enumerate(("C1", "C2")):
            a = _at(n, "HUP", chain, resseq, record="HETATM")
            a.x = x + j
            atoms.append(a)
    return atoms


def test_several_copies_without_choice_aborts_and_lists_them_f145():
    import pytest

    from molechestra.errors import PreflightError
    from molechestra.s01_separate import choose_ligand_copy
    atoms = _copies(("A", 401, 0.0), ("B", 401, 40.0))
    with pytest.raises(PreflightError) as e:
        choose_ligand_copy(atoms, "HUP", None)
    msg = str(e.value)
    assert "A:401" in msg and "B:401" in msg and "--ligand-ref-copy" in msg


def test_ligand_ref_copy_picks_one_copy_f145():
    import pytest

    from molechestra.errors import PreflightError
    from molechestra.s01_separate import choose_ligand_copy
    atoms = _copies(("A", 401, 0.0), ("B", 401, 40.0))
    label, sel = choose_ligand_copy(atoms, "HUP", "B:401")
    assert label == "B:401" and {a.x for a in sel} == {40.0, 41.0}
    label, sel = choose_ligand_copy(atoms, "HUP", "A")
    assert label == "A:401" and len(sel) == 2
    with pytest.raises(PreflightError):
        choose_ligand_copy(atoms, "HUP", "C:1")
    # a single copy: no need to choose
    label, sel = choose_ligand_copy(_copies(("A", 1, 0.0)), "HUP", None)
    assert label == "A:1" and len(sel) == 2


# --------------------------------------------------------------------------- #
# F146: sqm/AM1 that does not converge and the misleading --charge-model bcc hint #
# --------------------------------------------------------------------------- #
#: real antechamber output when sqm does not converge (NAP of 2J8T/4LBS,
#: the GPU station, RTX 5080, 2026-11-11,
#: resp_vs_publicados/sys/NAP_2J8T.param.log)
SQM_FAILURE = (
    "[param] el comando externo fallo con exit code 1.\n"
    "    Running: .../sqm -O -i sqm.in -o sqm.out\n"
    "    .../antechamber: Fatal Error!\n"
    '    Cannot properly run ".../sqm -O -i sqm.in -o sqm.out".')
SQM_OUT = ("QMMM: ERROR!\n"
           "QMMM: No convergence in SCF after   1000 steps.\n")


def test_unconverged_sqm_does_not_suggest_bcc_f146(tmp_path):
    """bcc uses the SAME AM1 (sqm): suggesting it after an sqm failure sends the
    user off to repeat the error."""
    from molechestra.errors import StageError
    from molechestra.s06_param import _antechamber_hint
    (tmp_path / "sqm.out").write_text(SQM_OUT, encoding="utf-8")
    result = _antechamber_hint(StageError(SQM_FAILURE), "abcg2", tmp_path)
    msg = str(result)
    assert "sqm" in msg and "did not converge" in msg.lower()
    assert "--charge-model bcc" not in msg
    assert "--cofactor" in msg          # published parameters


def test_abcg2_hint_remains_for_the_abcg2_case_f146(tmp_path):
    from molechestra.errors import StageError
    from molechestra.s06_param import _antechamber_hint
    err = StageError("[param] el comando externo fallo con exit code 1.\n"
                     "    Error: cannot recognize -c abcg2")
    msg = str(_antechamber_hint(err, "abcg2", tmp_path))
    assert "AmberTools >= 25" in msg and "--charge-model bcc" in msg
    # with another charge model, that hint does not apply
    assert "AmberTools" not in str(_antechamber_hint(err, "bcc", tmp_path))


def test_with_resp_requested_unconverged_sqm_retries_without_am1_f146(
        tmp_path, monkeypatch, caplog):
    """At the RESP level, the antechamber charges are thrown away anyway (RESP
    replaces them all): it makes no sense to abort over AM1. It retries with
    `-c gas` (Gasteiger, no sqm), which only serves to reach the GAFF2 types,
    and the final charges are the RESP ones."""
    import logging

    from molechestra import s06_param as P
    from molechestra.errors import StageError
    (tmp_path / "sqm.out").write_text(SQM_OUT, encoding="utf-8")
    scripts_run = []

    def fake_run(script, **kw):
        scripts_run.append(script)
        if "-c abcg2" in script:
            raise StageError(SQM_FAILURE)
        return None

    out_mol2 = tmp_path / "LIG.mol2"
    out_mol2.write_text("x", encoding="utf-8")
    (tmp_path / "LIG.frcmod").write_text("x", encoding="utf-8")
    (tmp_path / "LIG.lib").write_text("x", encoding="utf-8")
    monkeypatch.setattr(P, "run_script", fake_run)
    monkeypatch.setattr(P, "fix_mol2_charges", lambda *a, **k: None)
    monkeypatch.setattr(P, "_warn_missing_params", lambda *a, **k: None)
    monkeypatch.setattr(P, "_apply_resp", lambda *a, **k: {"resp_base": "x"})
    ctx = type("C", (), {"work": tmp_path})()
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        level, meta = P._run_antechamber(
            ctx, ref=tmp_path / "ref.pdb", out_mol2=out_mol2,
            out_frcmod=tmp_path / "LIG.frcmod", out_lib=tmp_path / "LIG.lib",
            resname="LIG", charge=-4, gaff="gaff2", tag="cofactor LIG",
            charge_model="abcg2", resp=True)
    assert level == "resp" and meta
    assert any("-c gas" in s for s in scripts_run)
    assert "sqm" in caplog.text


def test_if_resp_then_fails_no_gasteiger_charges_remain_f146(
        tmp_path, monkeypatch):
    """The usual fallback (if RESP fails, the antechamber charges remain) does
    NOT apply on this path: Gasteiger charges are not an acceptable model for MD."""
    import pytest

    from molechestra import s06_param as P
    from molechestra.errors import StageError
    (tmp_path / "sqm.out").write_text(SQM_OUT, encoding="utf-8")

    def fake_run(script, **kw):
        if "-c abcg2" in script:
            raise StageError(SQM_FAILURE)
        return None

    out_mol2 = tmp_path / "LIG.mol2"
    out_mol2.write_text("x", encoding="utf-8")
    monkeypatch.setattr(P, "run_script", fake_run)
    monkeypatch.setattr(P, "fix_mol2_charges", lambda *a, **k: None)
    monkeypatch.setattr(P, "_warn_missing_params", lambda *a, **k: None)

    def failing_resp(*a, **k):
        raise StageError("psi4 ran out of memory")

    monkeypatch.setattr(P, "_apply_resp", failing_resp)
    ctx = type("C", (), {"work": tmp_path})()
    with pytest.raises(StageError) as e:
        P._run_antechamber(
            ctx, ref=tmp_path / "ref.pdb", out_mol2=out_mol2,
            out_frcmod=tmp_path / "LIG.frcmod", out_lib=tmp_path / "LIG.lib",
            resname="LIG", charge=-4, gaff="gaff2", tag="cofactor LIG",
            charge_model="abcg2", resp=True)
    assert "Gasteiger" in str(e.value)


# --------------------------------------------------------------------------- #
# F147: ccd._read_by_hand kept the quotes around primed names                  #
# --------------------------------------------------------------------------- #
#: mmCIF fragment as RCSB writes it: primed names are QUOTED
CIF_PRIMES = """data_XXX
#
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
LIG "C1'" "C2'" SING N
LIG "C2'" O2    DOUB N
LIG N1     C2   SING Y
#
"""


def test_read_by_hand_strips_quotes_from_names_f147(tmp_path):
    from molechestra import ccd
    cif = tmp_path / "comp.cif"
    cif.write_text(CIF_PRIMES, encoding="utf-8")
    rows = ccd._read_by_hand(cif)
    assert [f[1] for f in rows] == ["C1'", "C2'", "N1"]
    assert [f[2] for f in rows] == ["C2'", "O2", "C2"]


def test_component_bonds_without_gemmi_uses_clean_names_f147(tmp_path,
                                                               monkeypatch):
    from molechestra import ccd
    cif = tmp_path / "comp.cif"
    cif.write_text(CIF_PRIMES, encoding="utf-8")
    monkeypatch.setattr(ccd, "_read_with_gemmi", lambda c: None)
    bonds = ccd.component_bonds(cif, "LIG")
    assert {b["a1"] for b in bonds} == {"C1'", "C2'", "N1"}
    assert not any('"' in b["a1"] or '"' in b["a2"] for b in bonds)
    assert bonds[1]["order"] == 2 and bonds[2]["aromatic"] is True


#: mol2 like the one `antechamber -c gas` leaves: Gasteiger does NOT honour -nc and
#: the charges add up to the formal charge of ITS types (with the NAP of 2J8T, -4 with -nc -3)
MOL2_GAS = """@<TRIPOS>MOLECULE
LIG
 2 1 1 0 0
SMALL
USER_CHARGES

@<TRIPOS>ATOM
      1 O1          0.0000    0.0000    0.0000 o         1 LIG      -2.000000
      2 O2          1.0000    0.0000    0.0000 o         1 LIG      -2.000000
@<TRIPOS>BOND
     1    1    2 1
"""


def test_gasteiger_mol2_is_not_charge_checked_f146(tmp_path,
                                                            monkeypatch):
    """Gasteiger does not honour -nc: checking the charge there aborted blaming
    --charge, which is correct. The real check is the RESP one."""
    from molechestra import s06_param as P
    (tmp_path / "sqm.out").write_text(SQM_OUT, encoding="utf-8")
    out_mol2 = tmp_path / "LIG.mol2"

    def fake_run(script, **kw):
        if "-c abcg2" in script:
            raise P.StageError(SQM_FAILURE)
        if "antechamber" in script:
            out_mol2.write_text(MOL2_GAS, encoding="utf-8")
        return None

    (tmp_path / "LIG.frcmod").write_text("x", encoding="utf-8")
    (tmp_path / "LIG.lib").write_text("x", encoding="utf-8")
    monkeypatch.setattr(P, "run_script", fake_run)
    monkeypatch.setattr(P, "_warn_missing_params", lambda *a, **k: None)
    applied = {}

    def fake_resp(ctx, **kw):
        applied["mol2"] = kw["mol2"]
        return {"resp_base": "6-31G(d)"}

    monkeypatch.setattr(P, "_apply_resp", fake_resp)
    ctx = type("C", (), {"work": tmp_path})()
    level, _meta = P._run_antechamber(
        ctx, ref=tmp_path / "ref.pdb", out_mol2=out_mol2,
        out_frcmod=tmp_path / "LIG.frcmod", out_lib=tmp_path / "LIG.lib",
        resname="LIG", charge=-3, gaff="gaff2", tag="cofactor LIG",
        charge_model="abcg2", resp=True)
    assert level == "resp" and applied["mol2"] == out_mol2


def test_stale_sqm_out_does_not_diagnose_the_next_failure_f146(tmp_path,
                                                              monkeypatch):
    """An sqm.out from an earlier attempt (another unit, or a re-run) made any
    later failure get classified as 'sqm did not converge'."""
    import pytest

    from molechestra import s06_param as P
    (tmp_path / "sqm.out").write_text(SQM_OUT, encoding="utf-8")

    def fake_run(script, **kw):
        raise P.StageError("[param] antechamber: unknown atomic number")

    monkeypatch.setattr(P, "run_script", fake_run)
    ctx = type("C", (), {"work": tmp_path})()
    with pytest.raises(P.StageError) as e:
        P._run_antechamber(
            ctx, ref=tmp_path / "ref.pdb", out_mol2=tmp_path / "LIG.mol2",
            out_frcmod=tmp_path / "LIG.frcmod", out_lib=tmp_path / "LIG.lib",
            resname="LIG", charge=-3, gaff="gaff2", tag="cofactor LIG",
            charge_model="abcg2", resp=True)
    assert "(am1) did not converge" not in str(e.value).lower()
    assert not (tmp_path / "sqm.out").exists()


# --------------------------------------------------------------------------- #
# F148: the GROMACS export did not set the potential modifiers                 #
# --------------------------------------------------------------------------- #
def _p_gromacs():
    return {"cutoff_nm": 0.9, "dt_ps": 0.002, "temp": 300.0, "gamma_ln": 2.0,
            "prod_steps": 1000, "ntwx": 500, "eq_stages": [5.0, 2.0],
            "restraint_wt": 5.0}


def test_mdp_sets_the_potential_modifiers_f148():
    from molechestra.export import _base_mdp
    d = _base_mdp(_p_gromacs())
    assert d["vdw-modifier"] == "none"
    assert d["coulomb-modifier"] == "none"


def test_run_gromacs_does_not_hide_grompp_warnings_f148(tmp_path):
    from molechestra.export import _run_sh
    sh = _run_sh(tmp_path, _p_gromacs(), [5.0, 2.0])
    txt = sh.read_text(encoding="utf-8")
    assert "grompp" in txt and "-maxwarn" not in txt


# --------------------------------------------------------------------------- #
# F170: 1UOU, pdb2pqr crashes with an internal AttributeError applying pKa    #
# --------------------------------------------------------------------------- #
def test_pdb2pqr_internal_error_in_pka_says_what_to_do_f170():
    """A Python traceback from pdb2pqr/propka is not a structure problem that
    molechestra knows how to name: the error must say so and give the way out
    (--titration none + --res-state), without hiding the original traceback."""
    from molechestra.errors import StageError
    from molechestra.s02_protonate import _explain_pdb2pqr_failure
    err = StageError(
        "[protonate] el comando externo fallo con exit code 1.\n"
        "    Traceback (most recent call last):\n"
        '    File ".../pdb2pqr/main.py", line 637, in non_trivial\n'
        "    biomolecule.apply_pka_values(\n"
        "    AttributeError: 'NoneType' object has no attribute 'x'")
    result = _explain_pdb2pqr_failure(err)
    assert result is not err
    txt = str(result)
    assert "AttributeError" in txt                 # the original traceback remains
    assert "--titration none" in txt
    assert "--res-state" in txt
    # a traceback that does not go through the pKa does not get that suggestion
    other = StageError("[protonate] fallo.\n    Traceback (most recent call "
                      "last):\n    KeyError: 'HB3'\n    in debump_biomolecule")
    assert "--titration none" not in str(_explain_pdb2pqr_failure(other))


#: the real tail of the 1UOU traceback (pdb2pqr 3.6.1, the lab server, 2026-11-11)
_TRACE_1UOU = (
    "[protonate] el comando externo fallo con exit code 1.\n"
    "    INFO:Adding hydrogens to biomolecule.\n"
    "    Traceback (most recent call last):\n"
    '      File ".../pdb2pqr/main.py", line 650, in non_trivial\n'
    "        biomolecule.add_hydrogens()\n"
    '      File ".../pdb2pqr/biomolecule.py", line 369, in add_hydrogens\n'
    "        if residue.rebuild_tetrahedral(atomname):\n"
    '      File ".../pdb2pqr/aa.py", line 230, in rebuild_tetrahedral\n'
    "        newcoords = hatom.coords\n"
    "    AttributeError: 'NoneType' object has no attribute 'coords'")


def _pdb_two_chains(path):
    """Chain A starts at PRO 33 (like 1UOU); chain B at LYS 1."""
    def at(serial, name, resname, chain, resseq, x):
        return (f"ATOM  {serial:5d} {name:<4} {resname:>3} {chain}{resseq:4d}    "
                f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           "
                f"{name[0]}\n")
    path.write_text(at(1, "N", "PRO", "A", 33, 0.0) + at(2, "CA", "PRO", "A", 33, 1.5)
                    + at(3, "N", "LYS", "A", 34, 3.0)
                    + at(4, "N", "LYS", "B", 1, 9.0) + at(5, "N", "PRO", "B", 2, 10.5),
                    encoding="utf-8")
    return path


def test_pdb2pqr_n_terminal_proline_is_named_f170(tmp_path):
    """F170 [REPRO]: the 1UOU traceback is not from the pKa but from add_hydrogens:
    pdb2pqr 3.6.1 cannot protonate a PRO that opens the chain (it applies the
    3-H NTERM patch). The error must name the residue, not point to
    --titration none (it does not avoid it) and keep the original traceback."""
    from molechestra.errors import StageError
    from molechestra.s02_protonate import _explain_pdb2pqr_failure
    pdb = _pdb_two_chains(tmp_path / "input.pdb")
    result = _explain_pdb2pqr_failure(StageError(_TRACE_1UOU), pdb)
    txt = str(result)
    assert "rebuild_tetrahedral" in txt            # the original traceback remains
    assert "PRO A33" in txt
    assert "B2" not in txt                          # PRO in the middle: not the problem
    assert "it does not depend on the pka" in txt.lower()  # --titration none does not avoid it
    assert "--res-state" not in txt                 # not the pKa recipe
    # without a leading PRO it does not invent a culprit
    no_pro = tmp_path / "no_pro.pdb"
    no_pro.write_text(pdb.read_text(encoding="utf-8").replace("PRO A  33",
                       "ALA A  33"), encoding="utf-8")
    txt2 = str(_explain_pdb2pqr_failure(StageError(_TRACE_1UOU), no_pro))
    assert "PRO A" not in txt2 and "does not know which" in txt2


def test_f170_wrapper_changes_the_patch_only_for_a_proline():
    """F170 [REPRO]: `set_termini` counts the HEAVY neighbours of the N to choose
    the patch. In a PRO the ring N always has two (CA, CD), but if the CD is
    missing in the crystal (1UOU: REMARK 470 'PRO A 33 CG CD') only one is
    counted, it falls into NTERM (3 H) and crashes placing them. The wrapper
    turns that NTERM into NEUTRAL-NTERM, which is the branch pdb2pqr itself takes
    with the complete PRO (unit NPRO: 2 H on the N, charge +1 in dat/AMBER.DAT).
    It touches no other residue and no other patch."""
    from molechestra.pdb2pqr_worker import n_terminal_patch
    assert n_terminal_patch("NTERM", "PRO") == "NEUTRAL-NTERM"
    assert n_terminal_patch("NTERM", "pro") == "NEUTRAL-NTERM"
    # any other N-terminal residue keeps its charged 3-H patch
    for res in ("ALA", "GLY", "LYS", "HIS"):
        assert n_terminal_patch("NTERM", res) == "NTERM"
    # and on a PRO the other patches are not touched
    for patch in ("CTERM", "NEUTRAL-NTERM", "NEUTRAL-CTERM", "PEPTIDE", "HIP"):
        assert n_terminal_patch(patch, "PRO") == patch


def test_f170_chain_opening_proline_runs_through_the_wrapper(tmp_path,
                                                                    caplog):
    """With a chain-opening PRO WITHOUT the CD, protonate calls pdb2pqr through
    the wrapper and says so; without it, the usual `pdb2pqr30` binary."""
    from molechestra.s02_protonate import _pdb2pqr_executable
    pdb = _pdb_two_chains(tmp_path / "input.pdb")   # PRO A33 without CD
    with caplog.at_level(logging.INFO, logger="molechestra"):
        cmd = _pdb2pqr_executable(pdb)
    assert cmd[0] != "pdb2pqr30"
    assert cmd[-1].endswith("pdb2pqr_worker.py")
    assert "-I" in cmd                       # without the script directory
    assert "PRO A33" in caplog.text          # stated in the log
    # no PRO at the start of any chain: the usual binary
    no_pro = tmp_path / "no_pro.pdb"
    no_pro.write_text(pdb.read_text(encoding="utf-8").replace("PRO A  33",
                       "ALA A  33"), encoding="utf-8")
    assert _pdb2pqr_executable(no_pro) == ["pdb2pqr30"]
    # a non-existent input does not invent a wrapper
    assert _pdb2pqr_executable(tmp_path / "missing.pdb") == ["pdb2pqr30"]


def test_f170_complete_n_terminal_proline_does_not_use_the_wrapper(tmp_path,
                                                                        caplog):
    """Scientific review of F170: with the CD present pdb2pqr picks the right
    patch, so there is nothing to fix. The wrapper is not used (nor is the code
    path changed) and the log does not claim a CD is missing."""
    from molechestra.s02_protonate import (_pdb2pqr_executable,
                                      _chain_opening_prolines)
    pdb = _pdb_two_chains(tmp_path / "input.pdb")
    lines = pdb.read_text(encoding="utf-8").splitlines(keepends=True)
    cd = lines[1].replace(" CA ", " CD ", 1)   # same PRO A33, now with CD
    assert cd != lines[1]
    complete = tmp_path / "complete.pdb"
    complete.write_text("".join(lines[:2] + [cd] + lines[2:]),
                        encoding="utf-8")
    # the PRO still opens the chain, but it is no longer the one that breaks
    assert _chain_opening_prolines(complete) == ["PRO A33"]
    assert _chain_opening_prolines(complete, without_cd=True) == []
    with caplog.at_level(logging.INFO, logger="molechestra"):
        assert _pdb2pqr_executable(complete) == ["pdb2pqr30"]
    assert "pdb2pqr_worker" not in caplog.text


def test_f170_ace_capped_proline_has_no_h_on_the_n(tmp_path):
    """Scientific review of F170: after an ACE cap the residue is no longer
    N-terminal. A normal one loses H2/H3 and keeps the amide H, but a PROLINE
    has none: its ring N already has CA, CD and the cap C, so that H would
    leave it PENTAVALENT in the receptor."""
    from collections import OrderedDict
    from molechestra.s02_protonate import _restore_caps, _resid_key
    def at(name, resname, resseq, record="ATOM"):
        from molechestra.pdbio import Atom
        return Atom(record, 0, name, resname, "A", resseq, 0.0, 0.0, 0.0,
                    name[0])
    from molechestra.pdbio import write_pdb
    raw = tmp_path / "raw.pdb"
    write_pdb(raw,
              [at("CH3", "ACE", 32, "HETATM"), at("C", "ACE", 32, "HETATM"),
               at("O", "ACE", 32, "HETATM")]
              + [at(n, "PRO", 33) for n in ("N", "CA", "CB", "CG", "CD", "C", "O")]
              + [at(n, "ALA", 34) for n in ("N", "CA")])
    caps = OrderedDict()
    caps[("A", 32)] = [at("CH3", "ACE", 32), at("C", "ACE", 32),
                        at("O", "ACE", 32)]
    # what pdb2pqr returns for that PRO: it treats it as N-terminal (H, H2)
    residues: OrderedDict = OrderedDict()
    pro = [at(n, "PRO", 33) for n in ("N", "CA", "CB", "CG", "CD", "C", "O",
                                      "H", "H2")]
    residues[_resid_key(pro[0])] = pro
    ala = [at(n, "ALA", 34) for n in ("N", "CA", "H")]
    residues[_resid_key(ala[0])] = ala
    result = _restore_caps(residues, caps, raw)
    names = [a.name for a in result[("A", 33)]]
    assert "H2" not in names and "H3" not in names
    assert "H" not in names, "the N of a capped PRO carries no amide H"
    assert "CD" in names and "N" in names       # the ring is still whole


# --------------------------------------------------------------------------- #
# F217: 1HZY deposits the OXT of SER A365 3.27 A away from its C              #
# --------------------------------------------------------------------------- #
def _xyz(name, resname, chain, resseq, xyz):
    from molechestra.pdbio import Atom
    return Atom("ATOM", 0, name, resname, chain, resseq, *xyz, name[0])


#: coordinates of the mmCIF of 1HZY (RCSB, downloaded 2026-11-24): SER A365
#: with the OXT that the deposit itself flags (C-OXT 3.273 A, z = 102) and
#: SER B365, whose OXT is a normal one (1.291 A from its C)
_SER_A365 = {"N": (41.803, 19.588, 8.182), "CA": (42.384, 19.480, 6.846),
             "C": (43.386, 20.591, 6.546), "O": (43.675, 21.460, 7.373),
             "CB": (41.360, 19.310, 5.729), "OG": (40.200, 20.052, 6.044),
             "OXT": (41.623, 18.562, 4.679)}
_SER_B365 = {"N": (41.553, -54.865, 26.686), "CA": (41.949, -54.923, 28.092),
             "C": (42.831, -56.141, 28.335), "O": (42.614, -57.204, 27.753),
             "CB": (40.725, -54.950, 28.996), "OG": (39.733, -55.723, 28.342),
             "OXT": (43.486, -56.086, 29.446)}


def test_f217_un_oxt_que_no_cuelga_del_carbono_carboxilico_se_nombra(caplog):
    """The OXT of SER A365 of 1HZY is 3.27 A from its C and 1.32 A from the CB
    (validate aborted, rc=4). It is removed and the log names the residue,
    the atom and the distance; the OXT of SER B365 (bonded, 1.29 A) stays."""
    from molechestra.s01_separate import _drop_detached_oxt
    atoms = ([_xyz(n, "SER", "A", 365, v) for n, v in _SER_A365.items()]
             + [_xyz(n, "SER", "B", 365, v) for n, v in _SER_B365.items()])
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        kept, removed = _drop_detached_oxt(atoms)
    gone = [(a.chain, a.name) for a in atoms if a not in kept]
    assert gone == [("A", "OXT")]
    assert removed == [{"residuo": "SER A365", "atomo": "OXT",
                        "d_C_OXT": 3.273}]
    assert "SER A365" in caplog.text and "OXT" in caplog.text
    assert "3.27" in caplog.text


def test_f217_bonded_oxt_and_residue_without_c_are_not_touched():
    """A normal carboxylate (SER B365 of 1HZY) and an OXT whose residue has no
    C (a mutilated end, F143's business) are left as they are."""
    from molechestra.s01_separate import _drop_detached_oxt
    atoms = [_xyz(n, "SER", "B", 365, v) for n, v in _SER_B365.items()]
    atoms += [_xyz(n, "GLY", "C", 1, v) for n, v in
              (("N", (0.0, 0.0, 0.0)), ("OXT", (9.0, 9.0, 9.0)))]
    kept, removed = _drop_detached_oxt(atoms)
    assert kept == atoms and removed == []


def test_f217_the_hxt_goes_with_its_detached_oxt():
    """If the input carries the H of the neutral carboxyl (HXT), it leaves with
    the OXT it hangs from: an HXT without its O would be an orphan atom."""
    from molechestra.s01_separate import _drop_detached_oxt
    atoms = [_xyz(n, "SER", "A", 365, v) for n, v in _SER_A365.items()]
    atoms.append(_xyz("HXT", "SER", "A", 365, (41.0, 18.0, 4.2)))
    kept, removed = _drop_detached_oxt(atoms)
    assert {a.name for a in kept} == set(_SER_A365) - {"OXT"}
    assert len(removed) == 1
