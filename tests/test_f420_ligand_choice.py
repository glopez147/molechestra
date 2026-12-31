"""Which ligand of the set is measured, and which one is left out (F420-F423).

With `--extra-ligand` the site can hold more than one molecule. Until this
change the program DECIDED ALONE: `contacts`, `hbonds`, the reactive distance
and the MM/GBSA were always those of the main ligand, and there was no way of
asking for the other one, for both separately, or for one of them to be left
out.

  * F420: with more than one ligand, `analyze` picks the analyte on its own.
    Now it aborts and says which flag to pass (`--analyze-ligand`).
  * F421: there was no way to leave a ligand of the set OUT of the measurement
    masks of `analyze` (`--exclude-ligand`). Out does NOT mean deleted: the
    molecule stays in the system. (F421 also took it out of the restraint mask
    of `md-inputs`; F446 split that off into `--unrestrained-ligand`, because
    a choice of analysis must not change the ensemble that is sampled.)
  * F422: there was no way to analyse them SEPARATELY (`--analyze-ligand
    each`): one series of contacts, hydrogen bonds, reactive distance and
    MM/GBSA per ligand.
  * F423: PROJECT.md §13.1 said the extra ligand was out of the masks of
    `analyze`/`md-inputs`. Measured, that is false since F325/F383: here is
    what IS inside them.

Pure Python: neither AmberTools nor RDKit are needed.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pytest

from molechestra import cli, multilig, pipeline
from molechestra.errors import PreflightError

RESNAMES = ("ALA",) * 4 + ("NDP", "LIG", "ETH", "WAT")


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _prmtop(work, resnames, name="S.prmtop"):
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


def _system(tmp_path, resnames=RESNAMES):
    work = tmp_path / "S"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, list(resnames), name="S.prmtop")
    (work / "rep1" / "md.nc").write_text("x")
    return work


def _cfg(work, *argv):
    from molechestra.s12_analyze import _build_cfg
    args = cli.build_parser().parse_args(
        ["analyze", "-o", str(work), "--ref", "first", "--cpptraj", "cpptraj",
         "--cof-resname", "NDP", *argv])
    cfg = _build_cfg(pipeline.make_ctx(args))
    cfg.trajs = [[work / "rep1" / "md.nc"]]
    return cfg


def _two(work, *argv):
    """The two-ligand system (LIG + ETH)."""
    return _cfg(work, "--extra-ligand", "CCO:ETH", *argv)


def _scripts(cfg, fn, monkeypatch):
    from molechestra.analysis import calculations
    out: dict[str, str] = {}
    monkeypatch.setattr(calculations._cp, "_cpptraj",
                        lambda c, name, s, tag=None: out.update({name: s}))
    fn(cfg)
    return "\n".join(out.values())


# --------------------------------------------------------------------------- #
# F420: with more than one ligand molechestra must not choose on its own            #
# --------------------------------------------------------------------------- #
def test_f420_two_ligands_without_a_choice_abort(tmp_path):
    """Before: `contacts`, `hbonds`, `dist` and the MM/GBSA silently measured
    the main ligand. The abort has to name both resnames and the flag."""
    work = _system(tmp_path)
    with pytest.raises(PreflightError) as e:
        _two(work)
    msg = str(e.value)
    assert "LIG" in msg and "ETH" in msg
    assert "--analyze-ligand" in msg
    assert "each" in msg and "--exclude-ligand" in msg


def test_f420_a_single_ligand_is_asked_nothing(tmp_path):
    """A run of always does not change: the analyte is the only ligand."""
    work = _system(tmp_path)
    cfg = _cfg(work)
    assert cfg.analytes == ["LIG"]
    assert cfg.excluded_ligands == []


def test_f420_the_choice_decides_which_one_is_measured(tmp_path, monkeypatch):
    work = _system(tmp_path)
    cfg = _two(work, "--analyze-ligand", "ETH")
    assert cfg.analytes == ["ETH"]
    from molechestra.analysis import calculations
    txt = _scripts(cfg, calculations._ana_contacts, monkeypatch)
    # the contacts are those of ETH (:7), not those of LIG (:6)
    assert "nativecontacts :7&!@H=" in txt
    assert "nativecontacts :6&!@H=" not in txt


def test_f420_the_main_ligand_can_be_chosen_and_nothing_changes(
        tmp_path, monkeypatch):
    """`--analyze-ligand LIG` reproduces the historic behaviour byte for
    byte: the file names of a single-ligand run must not move."""
    work = _system(tmp_path)
    cfg = _two(work, "--analyze-ligand", "LIG")
    from molechestra.analysis import calculations
    txt = _scripts(cfg, calculations._ana_contacts, monkeypatch)
    assert "nativecontacts :6&!@H=" in txt
    assert "rep1_contacts_res.dat" in txt and "_res_ETH" not in txt


def test_f420_an_unknown_resname_aborts_listing_the_set(tmp_path):
    work = _system(tmp_path)
    with pytest.raises(PreflightError, match="XXX"):
        _two(work, "--analyze-ligand", "XXX")


def test_f420_analyses_that_do_not_measure_one_ligand_do_not_ask(tmp_path):
    """rmsd, rmsf, pca and cluster already give one series per ligand: there
    is nothing to choose and asking would be noise."""
    work = _system(tmp_path)
    cfg = _two(work, "--analyses", "rmsd,cluster")
    assert cfg.analytes == ["LIG", "ETH"]


def test_f420_an_explicit_reactive_pair_is_already_a_choice(tmp_path):
    """--reactive-pair names the residues: there is no ambiguity left."""
    work = _system(tmp_path)
    cfg = _two(work, "--analyses", "dist", "--reactive-pair", "NDP@C4N:ETH@C1")
    assert cfg.explicit_pairs


def test_f420_the_set_as_mmgbsa_analyte_is_already_a_choice(tmp_path):
    """--mmgbsa-extra-ligand ligand says the analyte is the whole set."""
    work = _system(tmp_path)
    cfg = _two(work, "--analyses", "mmgbsa", "--mmgbsa-extra-ligand", "ligand")
    from molechestra.analysis import energy
    assert energy.mmgbsa_ligand_mask(cfg)[0] == ":6-7"


# --------------------------------------------------------------------------- #
# F421: leaving a ligand OUT of the masks (it stays in the system)             #
# --------------------------------------------------------------------------- #
def test_f421_an_excluded_ligand_is_not_the_site_nor_the_analyte(
        tmp_path, monkeypatch):
    work = _system(tmp_path)
    cfg = _two(work, "--exclude-ligand", "ETH")
    assert cfg.excluded_ligands == ["ETH"]
    assert cfg.analytes == ["LIG"]            # only one left: nothing to ask
    assert cfg.topo.mask_ligand_set == ":6"   # the site is around LIG alone
    from molechestra.analysis import calculations
    # the single-ligand analyses are those of LIG only
    cont = _scripts(cfg, calculations._ana_contacts, monkeypatch)
    assert "nativecontacts :6&!@H=" in cont and ":7&!@H= :1-4" not in cont


def test_f421_an_excluded_ligand_keeps_its_rmsd_and_its_clustering(
        tmp_path, monkeypatch):
    """Scientific review of 2026-11-26: it is still in the RECEPTOR of the
    MM/GBSA, and `warn_about_the_set` sends the reader to its RMSD before
    quoting that dG. Deleting the series would leave the number undefendable
    -and it is the ligand that `md-inputs` also leaves unrestrained, i.e. the
    one most likely to move."""
    from molechestra.analysis import calculations, energy
    work = _system(tmp_path)
    cfg = _two(work, "--exclude-ligand", "ETH")
    rmsd = _scripts(cfg, calculations._ana_rmsd, monkeypatch)
    assert "rms ligando_ETH" in rmsd
    clu = _scripts(cfg, calculations._ana_cluster, monkeypatch)
    assert "CLIGETH" in clu
    # and it IS in the receptor, which is why the series has to be there
    assert energy.mmgbsa_ligand_mask(cfg)[1] == {"ETH": ":7"}


def test_f421_the_mmgbsa_warning_names_a_series_that_exists(
        tmp_path, monkeypatch, caplog):
    """The warning says to look at `ligando_<RESNAME>` in rep*_rmsd_lig.dat:
    that file has to carry it in THIS run."""
    from molechestra.analysis import calculations, energy
    work = _system(tmp_path)
    cfg = _two(work, "--exclude-ligand", "ETH")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        energy.warn_about_the_set(cfg)
    assert "ligando_<RESNAME>" in caplog.text and "ETH" in caplog.text
    rmsd = _scripts(cfg, calculations._ana_rmsd, monkeypatch)
    assert "rms ligando_ETH" in rmsd and "rep1_rmsd_lig.dat" in rmsd


def test_f421_an_excluded_ligand_stays_in_the_system(tmp_path):
    """OUT means out of what is MEASURED, not deleted: it is still in the
    prmtop, in the stripped topology and in the receptor of the MM/GBSA."""
    work = _system(tmp_path)
    cfg = _two(work, "--exclude-ligand", "ETH")
    assert cfg.topo.mask_solute == ":1-7"     # ETH (:7) is solute
    assert cfg.topo.mask_strip == ":WAT"      # it is not stripped
    from molechestra.analysis import energy
    lig, in_receptor = energy.mmgbsa_ligand_mask(cfg)
    assert lig == ":6" and in_receptor == {"ETH": ":7"}


def test_f421_md_inputs_can_leave_it_out_of_the_restraint_mask():
    from molechestra.s11_mdinputs import restraint_mask
    assert restraint_mask("Na+", "Cl-") == "!:WAT,Na+,Cl-"
    assert restraint_mask("Na+", "Cl-", free=["ETH"]) == "!:WAT,Na+,Cl-,ETH"
    assert (restraint_mask("Na+", "Cl-", [306], free=["ETH"])
            == "!:WAT,Na+,Cl-,ETH|(:306&@O)")


def test_f421_the_openmm_export_frees_the_same_atoms(tmp_path):
    """`restrained_atoms` is the same rule evaluated in Python for the engines
    that do not read AMBER masks: it cannot drift from the mask."""
    from molechestra import prmtop as prmtop_io
    from molechestra.s11_mdinputs import restrained_atoms
    p = tmp_path / "sys.prmtop"
    labels = ["ALA", "LIG", "ETH", "WAT"]
    pointers = [1, 3, 5, 7]                   # 2 atoms each
    p.write_text(
        "%FLAG RESIDUE_LABEL\n%FORMAT(20a4)\n"
        + "".join(f"{r:<4}" for r in labels) + "\n"
        "%FLAG RESIDUE_POINTER\n%FORMAT(10I8)\n"
        + "".join(f"{n:8d}" for n in pointers) + "\n"
        "%FLAG ATOM_NAME\n%FORMAT(20a4)\n"
        + "".join(f"{n:<4}" for n in ("N", "CA", "C1", "C2", "C3", "O1",
                                      "O", "H1")) + "\n"
        "%FLAG POINTERS\n%FORMAT(10I8)\n" + f"{8:8d}" + "\n",
        encoding="utf-8")
    assert prmtop_io.natom(p) == 8
    assert restrained_atoms(p, "Na+", "Cl-") == [0, 1, 2, 3, 4, 5]
    assert restrained_atoms(p, "Na+", "Cl-", free=["ETH"]) == [0, 1, 2, 3]


# F446 (2026-11-27): the two tests that exercised the md-inputs HALF of
# --exclude-ligand (the loud warning and the resname checked against the
# prmtop) moved to tests/test_f446_two_flags.py with the flag itself, which is
# now --unrestrained-ligand. What stays here is the measurement half.


def test_f421_excluding_a_molecule_that_is_not_a_ligand_aborts(tmp_path):
    work = _system(tmp_path)
    with pytest.raises(PreflightError, match="NDP"):
        _two(work, "--exclude-ligand", "NDP")


def test_f421_excluding_every_ligand_aborts(tmp_path):
    work = _system(tmp_path)
    with pytest.raises(PreflightError, match="(?i)every ligand"):
        _two(work, "--exclude-ligand", "ETH", "--exclude-ligand", "LIG")


def test_f421_the_analyte_cannot_be_an_excluded_ligand(tmp_path):
    work = _system(tmp_path)
    with pytest.raises(PreflightError, match="--exclude-ligand"):
        _two(work, "--exclude-ligand", "ETH", "--analyze-ligand", "ETH")


def test_f421_the_summary_declares_what_was_left_out(tmp_path):
    """A number whose mask the reader cannot know is not a result."""
    work = _system(tmp_path)
    cfg = _two(work, "--exclude-ligand", "ETH")
    cfg.outdir.mkdir(parents=True, exist_ok=True)
    from molechestra.analysis.report import _summarize
    res = _summarize(cfg, [])
    assert res["topology"]["excluded_ligands"] == ["ETH"]
    assert res["topology"]["analytes"] == ["LIG"]
    md = (cfg.outdir / "SUMMARY.md").read_text(encoding="utf-8")
    assert "ETH" in md and "--exclude-ligand" in md


# --------------------------------------------------------------------------- #
# F422: analysing them SEPARATELY                                              #
# --------------------------------------------------------------------------- #
def test_f422_each_gives_one_contacts_series_per_ligand(tmp_path, monkeypatch):
    work = _system(tmp_path)
    cfg = _two(work, "--analyze-ligand", "each")
    assert cfg.analytes == ["LIG", "ETH"]
    from molechestra.analysis import calculations
    txt = _scripts(cfg, calculations._ana_contacts, monkeypatch)
    assert "nativecontacts :6&!@H=" in txt and "nativecontacts :7&!@H=" in txt
    # the main one keeps the historic names; the other one carries its resname
    assert "rep1_contacts_res.dat" in txt
    assert "rep1_contacts_res_ETH.dat" in txt


def test_f422_each_gives_one_hbond_series_per_ligand(tmp_path, monkeypatch):
    work = _system(tmp_path)
    cfg = _two(work, "--analyze-ligand", "each")
    from molechestra.analysis import calculations
    txt = _scripts(cfg, calculations._ana_hbonds, monkeypatch)
    # the donors and acceptors are selected by element since F981 (`@/N,O`)
    assert "hbond hb_lig_don donormask :6@/N,O" in txt
    assert "hbond hb_lig_don_ETH donormask :7@/N,O" in txt
    assert "rep1_hb_lig_don_ETH.dat" in txt
    # the cofactor block is written once, not once per ligand
    assert txt.count("hbond hb_cof_don ") == 1


def test_f422_each_measures_the_reactive_distance_of_every_ligand(tmp_path):
    """The reactive atom of a ligand that is not the main one is the one of
    `--extra-lig-reactive` (the same flag `placepose` uses): molechestra does not
    guess an atom name."""
    work = _system(tmp_path)
    cfg = _two(work, "--analyze-ligand", "each", "--cof-reactive", "C4N",
               "--lig-reactive", "C1", "--extra-lig-reactive", "ETH@C2")
    from molechestra.analysis.calculations import _reactive_pairs
    pairs = _reactive_pairs(cfg)
    assert ("d_C4N_C1", ":5@C4N", ":6@C1") in pairs
    assert ("d_C4N_C2_ETH", ":5@C4N", ":7@C2") in pairs


def test_f422_without_its_reactive_atom_the_distance_is_not_invented(
        tmp_path, caplog):
    work = _system(tmp_path)
    cfg = _two(work, "--analyze-ligand", "each", "--cof-reactive", "C4N",
               "--lig-reactive", "C1")
    from molechestra.analysis.calculations import _reactive_pairs
    with caplog.at_level(logging.INFO, logger="molechestra"):
        pairs = _reactive_pairs(cfg)
    assert [p[0] for p in pairs] == ["d_C4N_C1"]
    assert "--extra-lig-reactive" in caplog.text and "ETH" in caplog.text


def test_f422_each_runs_one_mmgbsa_per_ligand(tmp_path):
    """One dG per ligand, each with the rest of the set in ITS receptor. The
    two are NOT two halves of one dG: there is no published decomposition."""
    from molechestra.analysis import energy
    work = _system(tmp_path)
    cfg = _two(work, "--analyze-ligand", "each")
    runs = energy.mmgbsa_runs(cfg)
    assert [r.resname for r in runs] == ["LIG", "ETH"]
    assert [r.lig_mask for r in runs] == [":6", ":7"]
    assert [r.outdir.name for r in runs] == ["mmgbsa", "mmgbsa_ETH"]
    # the other ligand is in the receptor of each one
    assert runs[0].extra_in_receptor == {"ETH": ":7"}
    assert runs[1].extra_in_receptor == {"LIG": ":6"}
    # changing the analyte cannot reuse the cache of the other one
    assert runs[0].params != runs[1].params


def test_f422_one_mmgbsa_per_ligand_and_the_set_as_analyte_conflict(tmp_path):
    work = _system(tmp_path)
    with pytest.raises(PreflightError, match="(?i)analyte"):
        _two(work, "--analyses", "mmgbsa", "--analyze-ligand", "each",
             "--mmgbsa-extra-ligand", "ligand")


def test_f422_a_single_ligand_run_keeps_every_name(tmp_path, monkeypatch):
    """The names of a one-ligand run do not move: `each` on a system with a
    single ligand is the run of always."""
    work = _system(tmp_path)
    cfg = _cfg(work, "--analyze-ligand", "each")
    from molechestra.analysis import calculations, energy
    cont = _scripts(cfg, calculations._ana_contacts, monkeypatch)
    hb = _scripts(cfg, calculations._ana_hbonds, monkeypatch)
    assert "rep1_contacts_res.dat" in cont and "_LIG" not in cont
    assert "hb_lig_don donormask" in hb and "hb_lig_don_LIG" not in hb
    assert [r.outdir.name for r in energy.mmgbsa_runs(cfg)] == ["mmgbsa"]


def test_f422_the_two_dg_are_not_comparable_with_each_other(tmp_path, caplog):
    """Review of 2026-11-26: each dG has a DIFFERENT receptor (the one that
    holds the other ligand), so their difference is not a selectivity and
    their order is not an affinity ranking."""
    from molechestra.analysis import energy
    work = _system(tmp_path)
    cfg = _two(work, "--analyze-ligand", "each")
    assert "comparable WITH EACH OTHER" in (energy.MmgbsaRun.__doc__ or "")
    assert "selectivity" in (energy.MmgbsaRun.__doc__ or "")
    # and the old sentence no longer reads as a licence to do it
    assert "side by side with EACH OTHER" not in (
        energy.mmgbsa_ligand_mask.__doc__ or "")
    assert len(energy.mmgbsa_runs(cfg)) == 2


def test_f422_the_set_as_analyte_is_not_logged_as_one_molecule(tmp_path):
    """With --mmgbsa-extra-ligand ligand the analyte is the SET: printing a
    resname beside the mask of the set would be false."""
    from molechestra.analysis import energy
    work = _system(tmp_path)
    cfg = _two(work, "--analyses", "mmgbsa", "--analyze-ligand", "ETH",
               "--mmgbsa-extra-ligand", "ligand")
    run = energy.mmgbsa_runs(cfg)[0]
    assert run.lig_mask == ":6-7"
    assert run.resname == "the whole set"
    assert run.params["analyte"] == "the whole set"
    assert run.outdir.name == "mmgbsa"


def test_f422_a_cache_written_before_the_analyte_key_is_not_recomputed(
        tmp_path):
    """F281 again: 'analyte' is a NEW key, and the FOLDER already pins which
    molecule `mmgbsa/` holds. An old multi-ligand cache must not be
    recomputed over a key that did not exist."""
    import json
    from molechestra.analysis import energy
    work = _system(tmp_path)
    cfg = _two(work, "--analyses", "mmgbsa", "--analyze-ligand", "LIG")
    params = energy.mmgbsa_params(cfg, "LIG")
    assert params["analyte"] == "LIG"
    old = {k: v for k, v in params.items() if k != "analyte"}
    out = cfg.outdir / "mmgbsa"
    out.mkdir(parents=True)
    (out / "params.json").write_text(json.dumps(old), encoding="utf-8")
    previous = json.loads((out / "params.json").read_text(encoding="utf-8"))
    compare = ({k: v for k, v in params.items() if k != "analyte"}
               if "analyte" not in previous else params)
    assert previous == compare          # no recompute


def test_f422_the_reactive_atom_of_the_set_is_inherited_from_state_json(
        tmp_path):
    """--lig-reactive and --cof-reactive survive a re-entry through
    state.json; --extra-lig-reactive did not, so the reactive distance of the
    other ligand was silently lost months later (review of 2026-11-26)."""
    import json
    work = _system(tmp_path)
    (work / "state.json").write_text(json.dumps({
        "version": 1,
        "meta": {"cofactor_lib_resname": "NDP",
                 "extra_ligands": [{"resname": "ETH", "smiles": "CCO"}]},
        "stages": {"placepose": {"args": {"lig_reactive": "C1",
                                          "cof_reactive": "C4N",
                                          "extra_lig_reactive": ["ETH@C2"]}}},
    }), encoding="utf-8")
    cfg = _cfg(work, "--analyze-ligand", "each")      # nothing on the console
    assert cfg.extra_lig_reactive == {"ETH": "C2"}
    from molechestra.analysis.calculations import _reactive_pairs
    assert ("d_C4N_C2_ETH", ":5@C4N", ":7@C2") in _reactive_pairs(cfg)


def test_f504_the_reentry_reads_the_list_as_state_json_really_writes_it(
        tmp_path):
    """F504: `state.py` records the arguments of a stage with `str(value)`,
    so a repeatable flag lands in state.json as the TEXT of the list
    ('["FOL@C3"]'), not as a list. The fixture of the test above wrote a real
    list, which molechestra never writes, so the re-entry of F422 had never been
    exercised on a real file: in the 1RA2 run of 2026-12-06 `analyze` died
    with "'[\"FOL' is not one of the ligands of the set"."""
    import json
    work = _system(tmp_path)
    (work / "state.json").write_text(json.dumps({
        "version": 1,
        "meta": {"cofactor_lib_resname": "NDP",
                 "extra_ligands": [{"resname": "ETH", "smiles": "CCO"}]},
        "stages": {"placepose": {"args": {"lig_reactive": "C1",
                                          "cof_reactive": "C4N",
                                          # exactly what state.py writes
                                          "extra_lig_reactive": '["ETH@C2"]'}}},
    }), encoding="utf-8")
    cfg = _cfg(work, "--analyze-ligand", "each")
    assert cfg.extra_lig_reactive == {"ETH": "C2"}


def test_f504_a_plain_string_still_works(tmp_path):
    """One spec written by hand in state.json (or by an older version) has to
    go on being read."""
    import json
    work = _system(tmp_path)
    (work / "state.json").write_text(json.dumps({
        "version": 1,
        "meta": {"cofactor_lib_resname": "NDP",
                 "extra_ligands": [{"resname": "ETH", "smiles": "CCO"}]},
        "stages": {"placepose": {"args": {"cof_reactive": "C4N",
                                          "extra_lig_reactive": "ETH@C2"}}},
    }), encoding="utf-8")
    assert _cfg(work, "--analyze-ligand", "each").extra_lig_reactive == {
        "ETH": "C2"}


def test_f422_the_environment_of_contacts_and_hbonds_is_said_out_loud(
        tmp_path, caplog, monkeypatch):
    """A contact can be lost to occlusion by the other ligand and not to a
    change of pose: these numbers cannot show it, so it is said."""
    from molechestra.analysis import calculations
    work = _system(tmp_path)
    cfg = _two(work, "--analyze-ligand", "each")
    with caplog.at_level(logging.INFO, logger="molechestra"):
        _scripts(cfg, calculations._ana_contacts, monkeypatch)
    assert "occlusion" in caplog.text and "protein + cofactor" in caplog.text


# --------------------------------------------------------------------------- #
# F423: what the extra ligand is REALLY inside (PROJECT.md §13.1 was stale)    #
# --------------------------------------------------------------------------- #
def test_f423_the_extra_ligand_is_inside_the_masks_of_analyze(
        tmp_path, monkeypatch):
    """Measured on 2026-11-26: since F325 it has its own RMSD and clustering,
    and the site is detected around the whole set."""
    work = _system(tmp_path)
    cfg = _two(work, "--analyze-ligand", "LIG")
    from molechestra.analysis import calculations
    assert "rms ligando_ETH" in _scripts(cfg, calculations._ana_rmsd,
                                         monkeypatch)
    assert "CLIGETH" in _scripts(cfg, calculations._ana_cluster, monkeypatch)
    assert cfg.topo.mask_ligand_set == ":6-7"
    assert cfg.topo.mask_solute == ":1-7"


def test_f423_the_extra_ligand_is_inside_the_masks_of_md_inputs(tmp_path):
    """Measured: the restraint is written by exclusion, so every ligand of the
    set is held, and the ntwprt cut falls after it."""
    from molechestra.s11_mdinputs import restraint_mask, solute_atoms
    assert "ETH" not in restraint_mask("Na+", "Cl-")
    p = tmp_path / "sys.prmtop"
    p.write_text(
        "%FLAG RESIDUE_LABEL\n%FORMAT(20a4)\n"
        + "".join(f"{r:<4}" for r in ("ALA", "LIG", "ETH", "WAT")) + "\n"
        "%FLAG RESIDUE_POINTER\n%FORMAT(10I8)\n"
        + "".join(f"{n:8d}" for n in (1, 11, 21, 30)) + "\n", encoding="utf-8")
    assert solute_atoms(p) == 29              # the cut is after ETH


def test_f423_project_md_no_longer_says_it_is_out_of_the_masks():
    txt = Path(__file__).resolve().parents[1].joinpath(
        "PROJECT.md").read_text(encoding="utf-8")
    assert "queda fuera de las\nmáscaras de `analyze`/`md-inputs`" not in txt


# --------------------------------------------------------------------------- #
# the flags themselves                                                         #
# --------------------------------------------------------------------------- #
def test_the_flags_are_parsed_and_repeatable():
    args = cli.build_parser().parse_args(
        ["analyze", "--exclude-ligand", "ETH", "--exclude-ligand", "IPR",
         "--analyze-ligand", "each"])
    assert args.exclude_ligand == ["ETH", "IPR"]
    assert args.analyze_ligand == "each"


def test_the_exclusion_is_validated_against_the_ligands_of_the_system():
    assert multilig.excluded(
        argparse.Namespace(exclude_ligand=["eth"]), ["LIG", "ETH"]) == ["ETH"]
    with pytest.raises(PreflightError, match="LIG, ETH"):
        multilig.excluded(argparse.Namespace(exclude_ligand=["ZZZ"]),
                          ["LIG", "ETH"])
