"""--extra-ligand: the SCOPE that was missing after the 2026-11-23 run.

`--extra-ligand` prepared the system (ligprep -> validate), but everything
downstream kept following the MAIN ligand only: the masks of `analyze` and of
`md-inputs`, `--select-by distance`, the parameter library and `methods`.
What is pinned down here (F324-F328):

  * F324: a resname that the solute cut reads as solvent cannot be an extra
    ligand (ntwprt would cut the trajectory before it);
  * F325: `analyze` sees every ligand of the set (its own RMSD, and the
    MM/GBSA says explicitly on which side of the dG it put it);
  * F326: the parameter library is used for the extra ligands too;
  * F327: `methods` names the set;
  * F328: `--select-by distance` can measure the reactive distance of a
    ligand of the set that is not the main one.

Pure Python: neither AmberTools nor RDKit are needed here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from molechestra import cli, pipeline, multilig
from molechestra.errors import PreflightError


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _prmtop(work, resnames, name="sys.prmtop"):
    """A minimal prmtop: only RESIDUE_LABEL, which is what the masks read."""
    work.mkdir(parents=True, exist_ok=True)
    p = work / name
    lines = ["%VERSION  VERSION_STAMP = V0001.000",
             "%FLAG TITLE", "%FORMAT(20a4)", "fake",
             "%FLAG POINTERS", "%FORMAT(10I8)", "       1",
             "%FLAG RESIDUE_LABEL", "%FORMAT(20a4)"]
    row = ""
    for i, r in enumerate(resnames):
        row += f"{r:<4}"
        if (i + 1) % 20 == 0:
            lines.append(row)
            row = ""
    if row:
        lines.append(row)
    lines += ["%FLAG RADIUS_SET", "%FORMAT(1a80)", "modified"]
    p.write_text("\n".join(lines) + "\n")
    return p


def _system(tmp_path, resnames=("ALA",) * 4 + ("NDP", "LIG", "ETH", "WAT")):
    work = tmp_path / "S"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, list(resnames), name="S.prmtop")
    (work / "rep1" / "md.nc").write_text("x")
    return work


def _cfg(work, *argv):
    from molechestra.s12_analyze import _build_cfg
    args = cli.build_parser().parse_args(
        ["analyze", "-o", str(work), "--ref", "first", "--cpptraj", "cpptraj",
         *argv])
    return _build_cfg(pipeline.make_ctx(args))


# --------------------------------------------------------------------------- #
# F324: a resname that is read as solvent cannot be a ligand                   #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("resname", ["SOL", "T3P", "IOD", "MG", "CA"])
def test_f324_a_resname_read_as_solvent_or_ion_is_rejected(resname):
    with pytest.raises(PreflightError, match="AMBER already uses"):
        multilig.parse_one(f"CCO:{resname}")


def test_f324_every_name_of_the_solute_cut_is_reserved():
    """`ntwprt` cuts the solute at the FIRST residue whose name is in
    BULK_SOLVENT, and `analyze` classifies by SOLVENT/IONS. An extra ligand
    with one of those names would be left out of the trajectory and out of the
    masks without a word."""
    from molechestra.analysis.constants import IONS, SOLVENT
    from molechestra.s11_mdinputs import BULK_SOLVENT
    for name in (BULK_SOLVENT | SOLVENT | IONS):
        up = name.upper()
        if not up.isalnum():          # 'Na+', 'Cl-' cannot be a resname anyway
            continue
        assert up in multilig.RESERVED_RESNAMES, name


# --------------------------------------------------------------------------- #
# F325: analyze sees the whole set                                             #
# --------------------------------------------------------------------------- #
def test_f325_the_topology_separates_the_extra_ligand_from_the_het_groups(
        tmp_path):
    from molechestra.analysis.topology import map_topology
    p = _prmtop(tmp_path, ["ALA"] * 4 + ["NDP", "LIG", "ETH", "WAT"])
    tm = map_topology(p, lig_resname="LIG", cof_resname="NDP",
                      extra_ligands={"ETH"})
    assert tm.extra_ligands == {"ETH": [7]}
    assert "ETH" not in tm.others
    assert tm.mask_extra_ligand("ETH") == ":7"
    assert tm.mask_ligand_set == ":6-7"
    assert "ETH" in tm.describe()


def test_f325_the_extra_ligands_come_from_state_json(tmp_path):
    work = _system(tmp_path)
    (work / "state.json").write_text(json.dumps({
        "version": 1,
        "meta": {"cofactor_lib_resname": "NDP",
                 "extra_ligands": [{"resname": "ETH", "smiles": "CCO",
                                    "formal_charge": 0}]},
        "stages": {}}), encoding="utf-8")
    # F420: with two ligands the analyte has to be named; here it is the
    # main one, which is the behaviour this test is about
    cfg = _cfg(work, "--analyze-ligand", "LIG")
    assert cfg.topo.extra_ligands == {"ETH": [7]}


def test_f325_the_rmsd_of_every_ligand_of_the_set_is_computed(tmp_path,
                                                             monkeypatch):
    from molechestra.analysis import calculations
    work = _system(tmp_path)
    cfg = _cfg(work, "--cof-resname", "NDP", "--extra-ligand", "CCO:ETH",
               "--analyze-ligand", "LIG")      # F420: the analyte is named
    cfg.trajs = [[work / "rep1" / "md.nc"]]
    scripts = {}
    monkeypatch.setattr(calculations._cp, "_cpptraj",
                        lambda c, name, s, tag=None: scripts.update({name: s}))
    calculations._ana_rmsd(cfg)
    txt = "\n".join(scripts.values())
    assert "rms ligando_ETH" in txt
    assert ":7&!@H= nofit" in txt


def test_f325_mmgbsa_declares_on_which_side_the_extra_ligand_went(tmp_path):
    """The default is RECEPTOR (declared decision, there is no source): the
    analyte stays being the molecule of --smiles, which is the only dG that
    can be compared with a single-ligand run. It cannot be silent: it is in
    params.json, which is the cache key."""
    from molechestra.analysis import energy
    work = _system(tmp_path)
    cfg = _cfg(work, "--cof-resname", "NDP", "--extra-ligand", "CCO:ETH",
               "--analyze-ligand", "LIG")      # F420: the analyte is named
    lig, rec_extra = energy.mmgbsa_ligand_mask(cfg)
    assert lig == ":6" and rec_extra == {"ETH": ":7"}
    assert cfg.mmgbsa_extra_ligand == "receptor"

    cfg2 = _cfg(work, "--cof-resname", "NDP", "--extra-ligand", "CCO:ETH",
                "--analyze-ligand", "LIG",
                "--mmgbsa-extra-ligand", "ligand")
    lig2, rec_extra2 = energy.mmgbsa_ligand_mask(cfg2)
    assert lig2 == ":6-7" and rec_extra2 == {}


def test_f325_the_two_mmgbsa_treatments_do_not_share_the_cache(tmp_path):
    """Changing side changes the dG: the cached result cannot be reused."""
    from molechestra.analysis import energy
    work = _system(tmp_path)
    a = energy.mmgbsa_params(_cfg(work, "--cof-resname", "NDP",
                                  "--analyze-ligand", "LIG",
                                  "--extra-ligand", "CCO:ETH"))
    b = energy.mmgbsa_params(_cfg(work, "--cof-resname", "NDP",
                                  "--analyze-ligand", "LIG",
                                  "--extra-ligand", "CCO:ETH",
                                  "--mmgbsa-extra-ligand", "ligand"))
    assert a != b


# --------------------------------------------------------------------------- #
# Scientific review of 2026-11-24                                              #
# --------------------------------------------------------------------------- #
def test_review_the_two_treatments_are_not_claimed_to_be_comparable():
    """Saying that the dG with the extra ligand in the receptor is
    'comparable with a single-ligand run' is false: that receptor is another
    receptor, and the dG carries the ligand-ligand interaction and another
    desolvation (the lab server, same system: -3.055 vs -10.194 kcal/mol)."""
    import io
    from contextlib import redirect_stdout

    from molechestra.analysis import energy
    buf = io.StringIO()
    with redirect_stdout(buf), pytest.raises(SystemExit):
        cli.build_parser().parse_args(["analyze", "--help"])
    whole = (energy.mmgbsa_ligand_mask.__doc__ or "") + "\n" + buf.getvalue()
    assert "comparable" not in whole.lower()


def test_review_the_receptor_mode_warns_about_the_extra_ligand_leaving(
        tmp_path, caplog):
    """If the extra ligand leaves the site during the MD, the 'environment'
    changes between frames and the dG mixes two states."""
    import logging

    from molechestra.analysis import energy
    work = _system(tmp_path)
    cfg = _cfg(work, "--cof-resname", "NDP", "--extra-ligand", "CCO:ETH",
               "--analyze-ligand", "LIG")      # F420: the analyte is named
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        energy.warn_about_the_set(cfg)
    assert "rmsd" in caplog.text.lower() and "ETH" in caplog.text


def test_review_the_report_warns_about_the_extra_ligand_leaving():
    from molechestra.analysis.report import _mmgbsa_table
    res = {"mmgbsa": {"igb": 2, "radii": "mbondi2", "saltcon": 0.15,
                      "interval": 1, "ligand": ":6",
                      "extra_ligands_in": "receptor",
                      "replicas": {"rep1": {"components": {}}}}}
    txt = "\n".join(_mmgbsa_table(res)).lower()
    assert "rmsd" in txt and "leaves" in txt


def test_review_methods_does_not_claim_the_same_charges_if_they_differ():
    """With the main ligand reused from the library at RESP level and the
    extra computed with ABCG2 (no Psi4 on that machine), 'the same charges as
    the main ligand' was false."""
    from molechestra.methods import Data, _text
    state = {
        "version": 1,
        "stages": {
            "ligprep": {"status": "done", "extra": {"seed": 42},
                        "args": {"smiles": "CC"}},
            "param": {"status": "done",
                      "extra": {"charge": 0, "resname": "LIG", "ff": "gaff2",
                                "charge_model": "resp"},
                      "args": {}},
        },
        "meta": {"ligand_smiles": "CC", "ligand_resname": "LIG",
                 "ligand_charge_model": "resp",
                 "extra_ligands": [{"resname": "ETH", "smiles": "CCO",
                                    "formal_charge": 0}],
                 "extra_ligand_params": [{"resname": "ETH", "smiles": "CCO",
                                          "charge": 0, "ff": "gaff2",
                                          "charge_model": "abcg2"}]},
    }
    txt = "\n".join(_text(Data(Path("."), state, lang="en"), "en")[0])
    assert "charges as the main ligand" not in txt
    assert "ABCG2" in txt


def test_review_methods_says_which_molecule_the_mmgbsa_dg_is_of(tmp_path):
    from molechestra.methods import Data, _text
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis" / "summary.json").write_text(json.dumps(
        {"mmgbsa": {"igb": 2, "radii": "mbondi2", "saltcon": 0.15,
                    "ligand": ":47-48", "extra_ligands_in": "ligand"}}),
        encoding="utf-8")
    state = {"version": 1,
             "stages": {"ligprep": {"status": "done", "extra": {"seed": 42},
                                    "args": {"smiles": "CC"}}},
             "meta": {"ligand_smiles": "CC"}}
    txt = "\n".join(_text(Data(tmp_path, state, lang="en"), "en")[0])
    assert "--mmgbsa-extra-ligand" in txt and "set" in txt.lower()


def test_review_an_integer_reactive_atom_on_a_reused_extra_ligand_aborts():
    """F326 + F328: the .mol2 of a reused extra ligand comes from the library
    and nothing guarantees that its atom order is the one of THIS writing of
    the SMILES ('CCO' and 'OCC' share the InChIKey). An integer index could
    then point at another atom silently; the .lib NAME is safe."""
    args = argparse.Namespace(extra_ligand=["CCO:ETH"], resname="LIG",
                              extra_lig_reactive=["ETH@2"])
    with pytest.raises(PreflightError, match="(?i)name"):
        multilig.check_reactive_against_params(
            args, [{"resname": "ETH", "reused_from": "/params/ETH-x"}])
    multilig.check_reactive_against_params(
        args, [{"resname": "ETH", "reused_from": None}])
    by_name = argparse.Namespace(extra_ligand=["CCO:ETH"], resname="LIG",
                                 extra_lig_reactive=["ETH@C1"])
    multilig.check_reactive_against_params(
        by_name, [{"resname": "ETH", "reused_from": "/params/ETH-x"}])


def test_review_the_clusters_of_the_extra_ligand_reach_the_report():
    """cpptraj wrote clust_lig_<RN>_summary.dat and nobody showed it."""
    from molechestra.analysis.report import _extra_cluster_tables
    res = {"clusters_lig": [{"cluster": 1, "frames": 10, "fraction": 1.0}],
           "clusters_extra_lig": {
               "ETH": [{"cluster": 1, "frames": 7, "fraction": 0.7}]}}
    txt = "\n".join(_extra_cluster_tables(res))
    assert "extra ligand ETH" in txt and "clusters_lig_ETH/" in txt


def test_review_the_site_block_says_it_was_built_around_the_whole_set():
    """With the site detected around the set, `ligando_sitio` stops being
    comparable with the one of a single-ligand run."""
    from molechestra.analysis.report import _site_table
    res = {"topology": {"ligand_resname": "LIG", "site_radius": 5.0,
                        "site_residues": [1, 2, 3, 4],
                        "site_residue_names": ["ALA1", "ALA2", "ALA3", "ALA4"],
                        "extra_ligand_masks": {"ETH": ":7"}},
           "replicas": {"rep1": {"rmsd_site": {
               "ligando_sitio": {"mean": 1.0, "sd": 0.1, "min": 0.8,
                                 "max": 1.2, "final": 1.1}}}}}
    txt = "\n".join(_site_table(res))
    assert "WHOLE set" in txt and "ETH" in txt


def test_review_the_selection_rule_only_applies_to_select_by_distance():
    """With --select-by affinity none of this is in play: two extra reactive
    atoms must not abort a run that never measures a distance."""
    args = argparse.Namespace(extra_ligand=["CCO:ETH", "CCC:PRP"],
                              resname="LIG",
                              extra_lig_reactive=["ETH@C1", "PRP@C2"],
                              lig_reactive=None)
    assert multilig.selection_ligand(args, select_by="affinity") is None
    with pytest.raises(PreflightError):
        multilig.selection_ligand(args, select_by="distance")


@pytest.mark.parametrize(
    "side,expected",
    [("receptor", "RECEPTOR"), ("ligand", "WHOLE SET")])
def test_f325_the_report_says_which_side_was_used(side, expected):
    """A declared choice that only lived in the log would be a dG whose
    meaning the reader cannot know."""
    from molechestra.analysis.report import _mmgbsa_table
    res = {"mmgbsa": {"igb": 2, "radii": "mbondi2", "saltcon": 0.15,
                      "interval": 1, "ligand": ":6", "extra_ligands_in": side,
                      "replicas": {"rep1": {"components": {}}}}}
    txt = "\n".join(_mmgbsa_table(res))
    assert expected in txt and "--extra-ligand" in txt


# --------------------------------------------------------------------------- #
# md-inputs: the extra ligand is solute like the main one                      #
# --------------------------------------------------------------------------- #
def test_f325_ntwprt_counts_the_extra_ligand_as_solute(tmp_path):
    """With ntwprt the trajectory keeps only the first N atoms: if the cut
    fell before the extra ligand, `analyze` would never see it."""
    from molechestra import prmtop as prmtop_io
    from molechestra.s11_mdinputs import solute_atoms
    work = tmp_path / "w"
    work.mkdir()
    p = work / "sys.prmtop"
    labels = ["ALA", "LIG", "ETH", "WAT", "WAT"]
    pointers = [1, 11, 21, 30, 33]          # 1-based first atom of each residue
    p.write_text(
        "%FLAG RESIDUE_LABEL\n%FORMAT(20a4)\n"
        + "".join(f"{r:<4}" for r in labels) + "\n"
        "%FLAG RESIDUE_POINTER\n%FORMAT(10I8)\n"
        + "".join(f"{n:8d}" for n in pointers) + "\n", encoding="utf-8")
    assert prmtop_io.residue_labels(p) == labels
    assert solute_atoms(p) == 29            # everything up to the end of ETH


def test_f325_the_equilibration_restraint_holds_the_extra_ligand(tmp_path):
    """restraintmask='!:WAT,Na+,Cl-': everything that is not solvent or box
    ion is restrained, the extra ligand included."""
    from molechestra.s11_mdinputs import restraint_mask
    mask = restraint_mask("Na+", "Cl-")
    assert mask == "!:WAT,Na+,Cl-"
    for name in ("LIG", "ETH"):
        assert name not in mask


# --------------------------------------------------------------------------- #
# F326: the parameter library also serves the extra ligands                    #
# --------------------------------------------------------------------------- #
def test_f326_the_library_key_already_tells_two_ligands_apart():
    from molechestra.paramcache import ParamLibrary
    k1, _ = ParamLibrary.ligand_key(resname="LIG", charge=0, ff="gaff2-abcg2",
                                    smiles="CCO")
    k2, _ = ParamLibrary.ligand_key(resname="ETH", charge=0, ff="gaff2-abcg2",
                                    smiles="CCO")
    assert k1 != k2


def test_f326_an_extra_ligand_already_in_the_library_is_not_recomputed(
        tmp_path, monkeypatch):
    from molechestra import paths, s06_param
    from molechestra import state as state_mod

    class _Entry:
        dir = tmp_path / "entry"
        meta = {"stored_at": "2026-11-24", "n_atoms": 9, "resp_qm": None,
                "smiles": "CCO"}

    class _Lib:
        restored = []

        def find_ligand(self, _key):
            return _Entry()

        def restore_ligand(self, _entry, *, mol2, frcmod, lib):
            _Lib.restored.append(Path(mol2).name)
            for f in (mol2, frcmod, lib):
                f.write_text("reused\n", encoding="utf-8")

    monkeypatch.setattr(s06_param, "_library_keys",
                        lambda *a, **k: (_Lib(), {"abcg2": "key-ETH"}))
    monkeypatch.setattr(s06_param, "find_by_levels",
                        lambda _f, _levels, _a: (_Entry(), "abcg2"))
    monkeypatch.setattr(s06_param, "_check_same_species", lambda *a, **k: None)
    monkeypatch.setattr(s06_param, "_smiles_charge", lambda _s: 0)

    def _no_antechamber(*a, **k):
        raise AssertionError("antechamber was run for a ligand that was "
                             "already in the library")
    monkeypatch.setattr(s06_param, "_run_antechamber", _no_antechamber)

    work = tmp_path / "sys"
    work.mkdir()
    args = argparse.Namespace(
        resname="LIG", smiles="CC", extra_ligand=["CCO:ETH"],
        refresh_params=False, no_param_cache=False, params_dir=None,
        am1bcc=True, charge_model=None, system_name="SYS")

    class _Ctx:
        pass
    ctx = _Ctx()
    ctx.work = work
    ctx.paths = paths.Paths(work)
    ctx.state = state_mod.State(work)
    ctx.args = args
    ctx.state.args = args
    (work / "lig_ETH_ref.pdb").write_text("END\n", encoding="utf-8")

    out = s06_param.param_extra_ligands(ctx, "gaff2", "abcg2", ["abcg2"])
    assert out and out[0]["reused_from"]
    assert _Lib.restored == ["ETH.mol2"]


# --------------------------------------------------------------------------- #
# F327: methods names the set                                                  #
# --------------------------------------------------------------------------- #
def test_f327_methods_names_every_ligand_of_the_set():
    from molechestra.methods import Data, _text
    state = {
        "version": 1,
        "stages": {
            "ligprep": {"status": "done", "extra": {"seed": 42},
                        "args": {"smiles": "CC"}},
            "dock": {"status": "done",
                     "extra": {"best_affinity": -7.4, "n_poses": 20,
                               "extra_ligands": ["ETH"]},
                     "args": {}},
            "param": {"status": "done",
                      "extra": {"charge": 0, "resname": "LIG", "ff": "gaff2",
                                "charge_model": "abcg2"},
                      "args": {}},
        },
        "meta": {"ligand_smiles": "CC", "ligand_resname": "LIG",
                 "ligand_formal_charge": 0,
                 "extra_ligands": [{"resname": "ETH", "smiles": "CCO",
                                    "formal_charge": 0}],
                 "extra_ligand_params": [{"resname": "ETH", "smiles": "CCO",
                                          "charge": 0, "ff": "gaff2",
                                          "charge_model": "abcg2"}]},
    }
    d = Data(Path("."), state, lang="en")
    paragraphs, _refs = _text(d, "en")
    txt = "\n".join(paragraphs)
    assert "ETH" in txt and "CCO" in txt
    assert "set" in txt.lower()


# --------------------------------------------------------------------------- #
# F328: --select-by distance with a ligand of the set that is not the main one #
# --------------------------------------------------------------------------- #
def test_f328_the_reactive_atom_of_an_extra_ligand_is_parsed():
    assert multilig.parse_reactive("ETH@C1") == ("ETH", "C1")
    with pytest.raises(PreflightError, match="RESNAME@ATOM"):
        multilig.parse_reactive("C1")


def test_f328_the_reactive_atom_has_to_belong_to_a_declared_ligand():
    args = argparse.Namespace(extra_ligand=["CCO:ETH"], resname="LIG",
                              extra_lig_reactive=["XXX@C1"])
    with pytest.raises(PreflightError, match="XXX"):
        multilig.reactive_atoms(args)


def test_f328_without_a_reactive_atom_of_the_main_ligand_the_extra_one_decides():
    args = argparse.Namespace(extra_ligand=["CCO:ETH"], resname="LIG",
                              extra_lig_reactive=["ETH@C1"], lig_reactive=None)
    assert multilig.selection_ligand(args) == "ETH"


def test_f328_the_main_ligand_keeps_deciding_when_it_declares_its_atom():
    args = argparse.Namespace(extra_ligand=["CCO:ETH"], resname="LIG",
                              extra_lig_reactive=["ETH@C1"],
                              lig_reactive="C3")
    assert multilig.selection_ligand(args) is None


def test_f328_two_candidates_and_no_main_atom_abort_instead_of_combining():
    args = argparse.Namespace(extra_ligand=["CCO:ETH", "CCC:PRO1"],
                              resname="LIG",
                              extra_lig_reactive=["ETH@C1", "PRO1@C2"],
                              lig_reactive=None)
    with pytest.raises(PreflightError, match="which"):
        multilig.selection_ligand(args)


def test_f328_the_distance_is_measured_on_the_pose_of_that_ligand(tmp_path,
                                                                  monkeypatch):
    """The distance of the extra ligand is read from ITS pdbqt of the SAME
    run, with the .lib index translated into the meeko one (F25)."""
    from molechestra import paths, s07_placepose

    class _Pos:
        def __init__(self, xyz):
            self.x, self.y, self.z = xyz

    class _Conf:
        def __init__(self, xyz):
            self._xyz = xyz

        def GetAtomPosition(self, _i):          # noqa: N802 - RDKit API
            return _Pos(self._xyz)

    class _Pose:
        def __init__(self, xyz):
            self._xyz = xyz

        def GetConformer(self):                 # noqa: N802 - RDKit API
            return _Conf(self._xyz)

    work = tmp_path / "w"
    work.mkdir()
    p = paths.Paths(work)
    p.extra_dock_out("ETH").write_text("MODEL 1\nENDMDL\n", encoding="utf-8")
    p.extra_lig_mol2("ETH").write_text("@<TRIPOS>MOLECULE\n", encoding="utf-8")

    monkeypatch.setattr(s07_placepose, "_load_mol2",
                        lambda _f: (object(), ["C1", "C2", "O1"]))
    monkeypatch.setattr(s07_placepose, "_load_poses",
                        lambda _f: [_Pose((3.0, 0.0, 0.0)),
                                    _Pose((0.0, 4.0, 0.0))])
    monkeypatch.setattr(s07_placepose, "_reactive_index",
                        lambda _m, _s, _n: 0)
    monkeypatch.setattr(s07_placepose, "_map_ref_index_to_pose",
                        lambda _r, _p, i: i)

    class _Ctx:
        pass
    ctx = _Ctx()
    ctx.paths = p
    ctx.args = argparse.Namespace(extra_ligand=["CCO:ETH"], resname="LIG",
                                  extra_lig_reactive=["ETH@C1"])
    out = s07_placepose._extra_reactive_distances(ctx, (0.0, 0.0, 0.0), 2)
    assert out["ETH"] == pytest.approx([3.0, 4.0])


def test_f328_the_cli_takes_the_flag_and_it_is_part_of_the_identity():
    from molechestra.state import STAGE_ARGS
    args = cli.build_parser().parse_args(
        ["placepose", "--extra-ligand", "CCO:ETH",
         "--extra-lig-reactive", "ETH@C1"])
    assert args.extra_lig_reactive == ["ETH@C1"]
    assert "extra_lig_reactive" in STAGE_ARGS["placepose"]
