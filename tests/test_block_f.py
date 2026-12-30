"""Tests for block F: binding modes, redocking, pLDDT and GaMD.

What is protected:
  * that the RMSD between poses is computed WITH symmetry and WITHOUT
    superposition. With superposition, a self-docking gives nice values that
    mean nothing; without symmetry, a phenyl rotated 180 degrees counts as
    another pose;
  * that `modes` seeds with the best-GEOMETRY pose of each mode and not the
    best-score one: the Vina score knows nothing about the reaction;
  * that pLDDT is not mistaken for a B-factor, and that trimming touches ONLY
    the tails (removing a stretch from the middle would split the protein);
  * that GaMD warns, where it will be seen, that the trajectory is NOT in the
    Boltzmann ensemble and must be reweighted.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from molechestra.errors import PreflightError


# --------------------------------------------------------------------------- #
# F#26: binding modes                                                          #
# --------------------------------------------------------------------------- #
def test_nearby_poses_are_a_single_mode():
    from molechestra.modes import leader_clustering

    #   0 and 1 together, 2 alone, 3 and 4 together
    inf = 9.0
    m = [[0.0, 0.5, inf, inf, inf],
         [0.5, 0.0, inf, inf, inf],
         [inf, inf, 0.0, inf, inf],
         [inf, inf, inf, 0.0, 1.0],
         [inf, inf, inf, 1.0, 0.0]]
    g = leader_clustering(m, list(range(5)), 2.0)
    assert [sorted(x) for x in g] == [[0, 1], [2], [3, 4]]


def test_representative_is_the_first_visited():
    """The traversal goes by score, so the representative of each mode is its
    best pose."""
    from molechestra.modes import leader_clustering

    m = [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]
    assert leader_clustering(m, [2, 0, 1], 2.0)[0][0] == 2
    assert leader_clustering(m, [1, 0, 2], 2.0)[0][0] == 1


def test_large_cutoff_merges_all_and_small_one_splits_all():
    from molechestra.modes import leader_clustering

    m = [[0.0, 1.0, 3.0], [1.0, 0.0, 3.0], [3.0, 3.0, 0.0]]
    assert len(leader_clustering(m, [0, 1, 2], 5.0)) == 1
    assert len(leader_clustering(m, [0, 1, 2], 0.5)) == 3
    assert len(leader_clustering(m, [0, 1, 2], 2.0)) == 2


def test_clustering_leaves_no_pose_unassigned():
    from molechestra.modes import leader_clustering

    n = 7
    m = [[0.0 if i == j else 4.0 for j in range(n)] for i in range(n)]
    g = leader_clustering(m, list(range(n)), 2.0)
    assert sorted(i for group in g for i in group) == list(range(n))


def test_rmsd_between_poses_does_NOT_superpose():
    """The poses are already in the receptor frame. If they were aligned before
    comparing, two poses in different pockets would give RMSD ~0."""
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from molechestra.modes import _rmsd_matrix

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    mol = Chem.RemoveHs(mol)
    far = Chem.Mol(mol)
    conf = far.GetConformer()
    for i in range(far.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (pos.x + 10.0, pos.y, pos.z))

    m = _rmsd_matrix([mol, far])
    # translated 10 A: the RMSD without superposition must be 10, not 0
    assert m[0][1] == pytest.approx(10.0, abs=0.01)


def test_rmsd_takes_symmetry_into_account():
    """A benzene rotated 180 degrees about its axis is the SAME pose."""
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from molechestra.modes import _rmsd_matrix

    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    AllChem.MMFFOptimizeMolecule(mol)
    mol = Chem.RemoveHs(mol)
    # rotate 180 degrees about Z, centred on the centroid
    rot = Chem.Mol(mol)
    conf = rot.GetConformer()
    n = rot.GetNumAtoms()
    cx = sum(conf.GetAtomPosition(i).x for i in range(n)) / n
    cy = sum(conf.GetAtomPosition(i).y for i in range(n)) / n
    for i in range(n):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (2 * cx - p.x, 2 * cy - p.y, p.z))
    # without symmetry the RMSD would be large; with matching, ~0
    assert _rmsd_matrix([mol, rot])[0][1] < 0.3


def test_without_docking_says_so(tmp_path):
    from molechestra.modes import modes_cmd

    with pytest.raises(PreflightError, match="dock"):
        modes_cmd(_ctx(tmp_path))


def test_seeds_with_the_best_GEOMETRY_not_the_best_score():
    """Within a mode, the best-affinity pose may not be the one with the best
    reactive distance. The Vina score knows nothing about the reaction."""
    from molechestra.modes import _choose

    modes = [{"modo": 1, "afinidad": -8.0, "dist_reactiva": 6.0,
              "sembrar": 1, "n_poses": 1},
             {"modo": 2, "afinidad": -7.0, "dist_reactiva": 5.0,
              "sembrar": 2, "n_poses": 1},
             {"modo": 3, "afinidad": -6.0, "dist_reactiva": 3.0,
              "sembrar": 3, "n_poses": 1}]
    chosen = _choose(modes, 2)
    assert [m["modo"] for m in chosen] == [1, 2]


def test_warns_if_the_most_productive_mode_was_left_out(caplog):
    from molechestra.modes import _choose

    modes = [{"modo": 1, "afinidad": -8.0, "dist_reactiva": 6.0,
              "sembrar": 1, "n_poses": 1},
             {"modo": 2, "afinidad": -7.0, "dist_reactiva": 5.5,
              "sembrar": 2, "n_poses": 1},
             {"modo": 3, "afinidad": -6.0, "dist_reactiva": 3.0,
              "sembrar": 9, "n_poses": 1}]
    with caplog.at_level("WARNING"):
        _choose(modes, 2)
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "LEFT OUT of the script" in msg and "--use-pose 9" in msg


def test_single_mode_is_stated_clearly(caplog):
    from molechestra.modes import _log_modes

    modes = [{"modo": 1, "representante": 1, "n_poses": 9, "afinidad": -7.0,
              "dist_reactiva": 4.0, "rmsd_al_mejor": 0.0}]
    with caplog.at_level("WARNING"):
        _log_modes(modes, 9, 2.0, [[0.0]])
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "SINGLE binding mode" in msg and "adds nothing" in msg


# --------------------------------------------------------------------------- #
# F#25: redocking                                                              #
# --------------------------------------------------------------------------- #
def test_without_reference_no_redocking(tmp_path):
    from molechestra.redock import redock_cmd

    with pytest.raises(PreflightError) as e:
        redock_cmd(_ctx(tmp_path))
    assert "--redock-resname" in str(e.value)
    assert "--redock-ref" in str(e.value)


def test_without_docked_poses_says_so(tmp_path):
    from molechestra.redock import redock_cmd

    with pytest.raises(PreflightError, match="molechestra dock"):
        redock_cmd(_ctx(tmp_path, redock_resname="LIG"))


def test_reference_that_is_not_the_same_compound_fails_clearly(tmp_path):
    """A redocking compares a ligand against itself. If they are different
    molecules, that is cross-docking and the message must say so."""
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from molechestra.errors import StageError
    from molechestra.redock import _reference

    template = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(template, randomSeed=1)
    other = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1C(=O)O"))
    AllChem.EmbedMolecule(other, randomSeed=1)
    ref_pdb = tmp_path / "other.pdb"
    ref_pdb.write_text(Chem.MolToPDBBlock(other), encoding="utf-8")

    with pytest.raises(StageError) as e:
        _reference(_ctx(tmp_path), template, None, str(ref_pdb))
    assert "not the same molecule" in str(e.value)
    assert "cross-docking" in str(e.value)


def test_self_docking_caveat_always_appears(tmp_path, monkeypatch,
                                                    caplog):
    """Getting a self-docking right is easy: the box is centred on the ligand
    being searched for. The number cannot come out without that caveat."""
    pytest.importorskip("rdkit")
    import json

    from rdkit import Chem
    from rdkit.Chem import AllChem

    from molechestra import redock as R

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    mol = Chem.RemoveHs(mol)
    ctx = _ctx(tmp_path, redock_resname="LIG")
    ctx.paths.dock_out.parent.mkdir(parents=True, exist_ok=True)
    ctx.paths.dock_out.write_text("x")
    ctx.paths.pose_table.write_text(json.dumps(
        {"rows": [{"pose": 1, "affinity": -5.0}]}))

    monkeypatch.setattr("molechestra.s07_placepose._load_poses", lambda p: [mol])
    monkeypatch.setattr(R, "_reference", lambda *a, **k: (mol, "prueba"))
    with caplog.at_level("INFO"):
        R.redock_cmd(ctx)
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "SELF-DOCKING" in msg and "weak test" in msg
    # a pose identical to itself is a hit
    d = json.loads((tmp_path / "redock.json").read_text(encoding="utf-8"))
    assert d["rmsd_pose1"] == 0.0 and d["acierta_en_pose1"] is True


def test_finding_the_pose_and_ranking_it_are_two_things(tmp_path, monkeypatch,
                                                     caplog):
    pytest.importorskip("rdkit")
    import json

    from rdkit import Chem
    from rdkit.Chem import AllChem

    from molechestra import redock as R

    ref = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(ref, randomSeed=1)
    ref = Chem.RemoveHs(ref)
    far = Chem.Mol(ref)
    c = far.GetConformer()
    for i in range(far.GetNumAtoms()):
        p = c.GetAtomPosition(i)
        c.SetAtomPosition(i, (p.x + 8.0, p.y, p.z))

    ctx = _ctx(tmp_path, redock_resname="LIG")
    ctx.paths.dock_out.parent.mkdir(parents=True, exist_ok=True)
    ctx.paths.dock_out.write_text("x")
    ctx.paths.pose_table.write_text(json.dumps({"rows": [
        {"pose": 1, "affinity": -9.0}, {"pose": 2, "affinity": -5.0}]}))
    # pose 1 (best score) is far away; pose 2 is the correct one
    monkeypatch.setattr("molechestra.s07_placepose._load_poses",
                        lambda p: [far, ref])
    monkeypatch.setattr(R, "_reference", lambda *a, **k: (ref, "prueba"))
    with caplog.at_level("INFO"):
        R.redock_cmd(ctx)
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "does NOT rank it first" in msg
    d = json.loads((tmp_path / "redock.json").read_text(encoding="utf-8"))
    assert d["acierta_en_pose1"] is False and d["acierta_en_alguna"] is True
    assert d["mejor_pose"] == 2


# --------------------------------------------------------------------------- #
# F#28: predicted structures                                                   #
# --------------------------------------------------------------------------- #
def _pdb_plddt(path: Path, values):
    """A PDB with one CA per residue and the pLDDT in the B-factor column."""
    L = []
    for i, v in enumerate(values, 1):
        L.append(f"ATOM  {i:5d}  CA  ALA A{i:4d}    "
                 f"{i * 3.8:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00{v:6.2f}           C")
    L.append("END")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def test_detects_that_it_is_a_prediction(tmp_path):
    from molechestra.predicted import looks_predicted, plddt_per_residue

    f = _pdb_plddt(tmp_path / "af.pdb", [95.0] * 30 + [40.0] * 5)
    per_res = plddt_per_residue(f)
    assert len(per_res) == 35
    assert looks_predicted([v for _, _, v in per_res]) is True


def test_crystal_is_not_mistaken_for_a_prediction(tmp_path):
    """Typical B-factors: low, with a tail, and a few above 100."""
    from molechestra.predicted import looks_predicted, plddt_per_residue

    f = _pdb_plddt(tmp_path / "xtal.pdb",
                   [15.0, 22.0, 31.0, 45.0, 12.0] * 6 + [105.0] * 4)
    assert looks_predicted([v for _, _, v in plddt_per_residue(f)]) is False


def test_with_few_residues_does_not_guess(tmp_path):
    from molechestra.predicted import looks_predicted, plddt_per_residue

    f = _pdb_plddt(tmp_path / "short.pdb", [95.0] * 5)
    assert looks_predicted([v for _, _, v in plddt_per_residue(f)]) is False


def test_summary_splits_the_bands_correctly(tmp_path):
    from molechestra.predicted import plddt_per_residue, summary

    f = _pdb_plddt(tmp_path / "af.pdb",
                   [95.0] * 10 + [80.0] * 5 + [60.0] * 3 + [30.0] * 2)
    r = summary(plddt_per_residue(f))
    assert r["n_residuos"] == 20
    assert r["tramos"] == {"muy_alta_90_100": 10, "alta_70_90": 5,
                           "baja_50_70": 3, "muy_baja_bajo_50": 2}
    assert r["pct"]["muy_baja_bajo_50"] == 10.0


def test_only_the_TAILS_are_trimmed(tmp_path):
    """Removing a low-confidence stretch from the MIDDLE would split the protein
    in two, and that is the same decision a crystallographic gap poses."""
    from molechestra.predicted import tails_to_trim, plddt_per_residue

    # low - high - LOW IN THE MIDDLE - high - low
    f = _pdb_plddt(tmp_path / "af.pdb",
                   [30.0, 35.0] + [90.0] * 4 + [20.0, 25.0] + [90.0] * 4
                   + [40.0])
    to_remove = tails_to_trim(plddt_per_residue(f), 50.0)
    resids = sorted(r for _, r in to_remove)
    assert resids == [1, 2, 13]          # the two tails, NOT residues 7-8


def test_without_low_tails_nothing_is_trimmed(tmp_path):
    from molechestra.predicted import tails_to_trim, plddt_per_residue

    f = _pdb_plddt(tmp_path / "af.pdb", [90.0] * 10)
    assert tails_to_trim(plddt_per_residue(f), 50.0) == []


def test_trimming_keeps_the_original_and_warns(tmp_path, caplog):
    from molechestra.predicted import check

    f = _pdb_plddt(tmp_path / "af.pdb", [20.0, 30.0] + [95.0] * 30 + [15.0])
    with caplog.at_level("WARNING"):
        r = check(f, trim=50.0)
    assert r["recortado"] == ["A:1", "A:2", "A:33"]
    assert (tmp_path / "af.pdb.pre-trim").exists()
    txt = f.read_text()
    assert txt.count("ATOM") == 30
    msg = " ".join(x.getMessage() for x in caplog.records)
    assert "pLDDT" in msg and "trimmed 3" in msg
    assert "of a chain are NOT touched" in msg


def test_without_trim_only_reports(tmp_path, caplog):
    from molechestra.predicted import check

    f = _pdb_plddt(tmp_path / "af.pdb", [95.0] * 30 + [20.0] * 3)
    before = f.read_text()
    with caplog.at_level("WARNING"):
        r = check(f, trim=None)
    assert f.read_text() == before            # touches nothing
    assert r["recortado"] == []
    msg = " ".join(x.getMessage() for x in caplog.records)
    assert "PREDICTED structure" in msg
    assert "probably disordered" in msg or "pLDDT < 70" in msg


def test_on_a_crystal_says_nothing(tmp_path, caplog):
    from molechestra.predicted import check

    f = _pdb_plddt(tmp_path / "xtal.pdb", [15.0, 22.0, 31.0] * 10 + [110.0])
    with caplog.at_level("WARNING"):
        assert check(f, trim=50.0) == {}
    assert not caplog.records


# --------------------------------------------------------------------------- #
# F#27: GaMD                                                                   #
# --------------------------------------------------------------------------- #
def test_stages_are_multiples_of_ntave():
    """If they were not, pmemd truncates without warning and the boost
    statistics are computed over less data than requested."""
    from molechestra.gamd import parameters

    class A:
        igamd = None
        gamd_ie = None
        gamd_sigma0 = None
        gamd_cmd_ns = 2.3        # on purpose, does not divide evenly
        gamd_eq_ns = 7.7

    p = parameters(A(), 0.002, 1000, 300.0)
    assert p["ntcmd"] % p["ntave"] == 0
    assert p["nteb"] % p["ntave"] == 0
    assert p["ntcmdprep"] % p["ntave"] == 0
    assert p["ntebprep"] % p["ntave"] == 0
    # and the preparation is a fraction of the stage, not the whole stage
    assert 0 < p["ntcmdprep"] < p["ntcmd"]


def test_defaults_are_the_literature_ones():
    from molechestra.gamd import parameters

    class A:
        igamd = None
        gamd_ie = None
        gamd_sigma0 = None
        gamd_cmd_ns = None
        gamd_eq_ns = None

    p = parameters(A(), 0.002, 1000, 300.0)
    assert p["igamd"] == 3 and p["ie"] == 1         # dual boost
    assert p["sigma0p"] == 6.0 and p["sigma0d"] == 6.0
    assert p["cmd_ns"] == pytest.approx(2.0)
    assert p["eq_ns"] == pytest.approx(8.0)


def test_invalid_igamd_aborts():
    from molechestra.gamd import parameters

    class A:
        igamd = 7
        gamd_ie = None
        gamd_sigma0 = None
        gamd_cmd_ns = None
        gamd_eq_ns = None

    with pytest.raises(PreflightError, match="igamd"):
        parameters(A(), 0.002, 1000, 300.0)


def test_warning_says_reweighting_is_needed():
    """This is THE thing to know: without reweighting, any population measured
    on a GaMD trajectory is biased."""
    from molechestra.gamd import warning, parameters

    class A:
        igamd = None
        gamd_ie = None
        gamd_sigma0 = None
        gamd_cmd_ns = None
        gamd_eq_ns = None

    txt = " ".join(warning(parameters(A(), 0.002, 1000, 300.0)))
    assert "NOT in the Boltzmann ensemble" in txt
    assert "REWEIGHTED" in txt
    assert "molechestra analyze" in txt and "BIASED" in txt
    assert "cumulant" in txt


def test_without_gamd_nothing_is_written(tmp_path):
    from molechestra.s11_mdinputs import _gamd

    class A:
        gamd = False

    assert _gamd(A(), tmp_path, 1000, 0.002, 300.0, "langevin", "mc", 2.0,
                 1000, 0) is None
    assert not (tmp_path / "gamd.in").exists()


def test_gamd_in_is_valid_and_comes_with_the_readme(tmp_path, caplog):
    from molechestra.s11_mdinputs import _gamd

    class A:
        gamd = True
        igamd = 3
        gamd_ie = None
        gamd_sigma0 = None
        gamd_cmd_ns = 1.0
        gamd_eq_ns = 2.0

    with caplog.at_level("WARNING"):
        info = _gamd(A(), tmp_path, 500_000, 0.002, 300.0, "langevin", "mc",
                     2.0, 1000, 7483, seeds_by_rep={"rep1": 11112})
    s = (tmp_path / "gamd.in").read_text()
    assert "igamd=3" in s and "iE=1" in s and "irest_gamd=0" in s
    assert "sigma0P=6.0" in s and "sigma0D=6.0" in s
    assert "ntwprt=7483," in s
    assert "ntt=3" in s and "gamma_ln=2.0" in s
    # nstlim covers the three stages
    assert f"nstlim={info['ntcmd'] + info['nteb'] + 500_000}" in s

    readme = (tmp_path / "GAMD_README.md").read_text()
    assert "Boltzmann" in readme and "REWEIGHTED" in readme
    assert "pmemd.cuda -O -i gamd.rep1.in" in readme and "-gamd" in readme
    assert any("Boltzmann" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------- #
def _ctx(tmp_path, **extra):
    import argparse

    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    base = {"output": str(tmp_path), "mode_cutoff": None, "top_modes": None,
                "no_script": False, "redock_resname": None, "redock_ref": None,
                "redock_cutoff": None, "ligand_ref_resname": None,
                "system_name": None}
    base.update(extra)
    return Ctx(args=argparse.Namespace(**base), paths=Paths(tmp_path),
               state=State(tmp_path), work=tmp_path)


@pytest.mark.bash
def test_modes_script_copies_neither_topology_nor_minimisation(tmp_path):
    """The copy carried over 3ZDN_RR.prmtop and mini3.rst from the source; the
    orchestrator picked them up and simulated the original pose (or blew up,
    without HMR). The script's real find is run, with a fake 'molechestra'."""
    import os
    import subprocess

    from molechestra.modes import _script

    source = tmp_path / "3ZDN_RR"
    source.mkdir()
    kept = ["dock_out.pdbqt", "LIG.lib", "LIG.frcmod", "state.json",
             "complex.pdb", "heat.in"]
    excluded = ["3ZDN_RR.prmtop", "3ZDN_RR.inpcrd", "SYS.prmtop.pre-hmr",
          "mini1.rst", "mini3.rst", "mini3.out", "mini3.mdinfo", "md.nc",
          "run_replicas.sh", "correr_modos.sh", "mden"]
    for f in kept + excluded:
        # state.json has to be valid JSON: since F347 an unreadable one aborts
        (source / f).write_text("{}" if f == "state.json" else "x")
    modes = [{"modo": i, "afinidad": -7.0, "dist_reactiva": 4.0,
              "sembrar": i, "n_poses": 1} for i in (1, 2)]
    sh = _script(_ctx(source), modes)

    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "molechestra").write_text("#!/usr/bin/env bash\nexit 0\n",
                                 newline="\n")
    (bin_ / "molechestra").chmod(0o755)
    env = dict(os.environ)
    r = subprocess.run(["bash", "-c", (f'PATH="$(cd "{bin_.as_posix()}" && pwd)'
                        f':$PATH" bash "{sh.as_posix()}"')],
                       capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    copied = sorted(p.name for p in (tmp_path / "3ZDN_RR_m1").iterdir())
    assert copied == sorted(kept)


def test_redock_reads_affinities_from_dock_energies(tmp_path):
    """F115: dock_energies.json stores the list under 'affinities' (numbers), but
    _afinidades (now _affinities) looked for 'rows'/'poses': running redock after
    dock (without placepose) every pose came out with a null affinity in redock.json."""
    import json

    from molechestra.redock import _affinities
    ctx = _ctx(tmp_path)
    ctx.paths.dock_energies.write_text(
        json.dumps({"affinities": [-7.1, -6.8, -6.5]}), encoding="utf-8")
    assert _affinities(ctx) == {1: -7.1, 2: -6.8, 3: -6.5}
