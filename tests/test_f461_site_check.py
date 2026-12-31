"""F461: did the ligand stay in the site during the equilibration?

A ligand with no positional restraints (`--unrestrained-ligand`, F446-F449) can
leave the pocket BEFORE production starts, and `run_replicas.sh` goes from the
equilibration straight into the 50 ns without pausing. Until now molechestra only
told the user to go and look at the last `rep*/eq*.rst` by hand.

The check MARKS, it does not stop (project decision, 2026-11-28: stopping
would break chained queues). The criterion is contacts, not a distance in
angstroms: a ligand is declared to have left when it keeps <= 10 % of the
contacts it had with the residues in the starting geometry. The 10 % is the
project decision of 2026-11-28; it has no bibliographic source and none is
claimed for it.
"""
import json

import pytest


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _natives(path, pairs):
    """Writes a cpptraj `writecontacts` file.

    `pairs` = [(ligand residue, environment residue, Frac), ...]. One line per
    NATIVE contact (atom pair of the reference), including those with Frac 0,
    which is what makes the count the N of the reference.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["#  Contact                   Nframes     Frac.      Avg     Stdev"]
    for i, (r1, r2, frac) in enumerate(pairs, 1):
        lines.append(f"  {i} :{r1}@C{i}_:{r2}@CA   {1 if frac else 0} "
                     f"  {frac:.4f}   3.5000   0.0000")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _topo(resnames=("ALA",) * 10 + ("FAD", "LIG")):
    from molechestra.analysis.topology import TopoMap
    from molechestra.analysis.topology import map_topology  # noqa: F401  (doc)
    n = len(resnames)
    return TopoMap(resnames=list(resnames),
                   protein=[i for i, r in enumerate(resnames, 1) if r == "ALA"],
                   ligand=[n], cofactor=[n - 1],
                   lig_resname="LIG", cof_resname="FAD")


def _system(tmp_path, n_reps=3, eq="eq5"):
    """A system folder as the orchestrator leaves it after the equilibration."""
    (tmp_path / "SYS.prmtop").write_text("x", encoding="utf-8")
    (tmp_path / "SYS.inpcrd").write_text("x", encoding="utf-8")
    for i in range(1, n_reps + 1):
        d = tmp_path / f"rep{i}"
        d.mkdir(exist_ok=True)
        (d / f"{eq}.rst").write_text("x", encoding="utf-8")
    return tmp_path


def _fake_cpptraj(monkeypatch, per_replica):
    """Replaces the cpptraj call: writes the writecontacts each script asks for.

    `per_replica` = {"rep1": [(lig, res, frac), ...], ...}. The scripts are
    kept so the tests can read what was really asked of cpptraj.
    """
    from molechestra import sitecheck
    seen = {}

    def fake(work, cpptraj, name, script):
        seen[name] = script
        for line in script.splitlines():
            if "writecontacts" not in line:
                continue
            target = line.split("writecontacts", 1)[1].split()[0]
            rep = name.replace("site_check_", "")
            _natives(work / target, per_replica.get(rep, []))

    monkeypatch.setattr(sitecheck, "_run_cpptraj", fake)
    return seen


# --------------------------------------------------------------------------- #
# the threshold                                                                #
# --------------------------------------------------------------------------- #
def test_f461_the_threshold_is_in_the_registry_with_its_source():
    """A new number goes to molechestra/defaults.py with its source (F370/F454)."""
    from molechestra import sitecheck
    from molechestra.defaults import DEFAULTS, value

    assert value("site_contacts_retained_min") == 0.10
    assert sitecheck.RETAINED_MIN == value("site_contacts_retained_min")
    d = DEFAULTS["site_contacts_retained_min"]
    assert d.flag is False
    assert "2026-11-28" in d.source and "project decision" in d.source


def test_f461_no_second_definition_of_contact_is_invented():
    """The contact is the one the `contacts` analysis already uses: cpptraj's
    nativecontacts between heavy atoms with the same cut-off. A second number
    would be a second definition."""
    from molechestra import sitecheck
    from molechestra.analysis.constants import LIG_CONTACT_DISTANCE

    assert sitecheck.CONTACT_DISTANCE == LIG_CONTACT_DISTANCE


# --------------------------------------------------------------------------- #
# the criterion                                                                #
# --------------------------------------------------------------------------- #
def test_f461_keeping_its_contacts_is_staying_in_the_site():
    from molechestra.sitecheck import retention
    r = retention([(12, i, 1.0) for i in range(1, 11)])
    assert r["residues_start"] == 10 and r["residues_end"] == 10
    assert r["retained"] == pytest.approx(1.0)
    assert r["verdict"] == "in_site"


def test_f461_keeping_ten_percent_is_already_leaving():
    """Project decision, 2026-11-28: 'once it breaks 90 % of the contacts with
    the residues we consider that it came off'. 10 % left = separated, so the
    comparison is <=, not <."""
    from molechestra.sitecheck import retention
    pairs = [(12, i, 1.0 if i == 1 else 0.0) for i in range(1, 11)]
    r = retention(pairs)
    assert r["retained"] == pytest.approx(0.10)
    assert r["verdict"] == "left"


def test_f461_keeping_more_than_ten_percent_is_not_leaving():
    from molechestra.sitecheck import retention
    pairs = [(12, i, 1.0 if i <= 3 else 0.0) for i in range(1, 21)]
    r = retention(pairs)
    assert r["retained"] == pytest.approx(0.15)
    assert r["verdict"] == "in_site"


def test_f461_a_residue_counts_once_however_many_atom_pairs_it_has():
    """The criterion is the contacts with the RESIDUES: a residue that keeps
    one of its five atom pairs is still in contact."""
    from molechestra.sitecheck import retention
    pairs = ([(12, 1, 1.0)] + [(12, 1, 0.0)] * 4          # residue 1: kept
             + [(12, r, 0.0) for r in range(2, 11)])       # 9 residues lost
    r = retention(pairs)
    assert r["residues_start"] == 10 and r["residues_end"] == 1
    assert r["contacts_start"] == 14 and r["contacts_end"] == 1
    assert r["verdict"] == "left"


def test_f461_the_residues_come_with_their_name(tmp_path, monkeypatch):
    """F32 of this project: a list of residue NUMBERS says nothing to
    anybody, and they are the prmtop's numbers, not the crystal's."""
    from molechestra import sitecheck
    work = _system(tmp_path, n_reps=1)
    _fake_cpptraj(monkeypatch, {"rep1": [(12, 1, 1.0), (12, 11, 0.0)]})
    res = sitecheck.check(work, prmtop=work / "SYS.prmtop",
                          inpcrd=work / "SYS.inpcrd", topo=_topo(),
                          cpptraj="cpptraj", n_eq_stages=5)
    lig = res["replicas"]["rep1"]["ligands"]["LIG"]
    assert lig["residues_kept"] == ["ALA1"]
    assert lig["residues_lost"] == ["FAD11"]


def test_f461_without_contacts_in_the_reference_it_does_not_divide_by_zero():
    from molechestra.sitecheck import retention
    r = retention([])
    assert r["verdict"] == "no_contacts"
    assert r["retained"] is None


# --------------------------------------------------------------------------- #
# the measurement                                                              #
# --------------------------------------------------------------------------- #
def test_f461_what_is_compared_is_the_inpcrd_against_the_last_eq_rst(
        tmp_path, monkeypatch):
    from molechestra import sitecheck
    work = _system(tmp_path)
    seen = _fake_cpptraj(monkeypatch, {f"rep{i}": [(12, 1, 1.0)]
                                       for i in (1, 2, 3)})
    sitecheck.check(work, prmtop=work / "SYS.prmtop",
                    inpcrd=work / "SYS.inpcrd", topo=_topo(),
                    cpptraj="cpptraj", n_eq_stages=5)
    s = seen["site_check_rep1"]
    assert "reference SYS.inpcrd [ini]" in s
    assert "trajin rep1/eq5.rst" in s
    # the contact definition of the `contacts` analysis: heavy atoms, the same
    # cut-off, byresidue, and the native set taken from the reference
    assert "nativecontacts name sc_LIG :12&!@/H :1-10,11&!@/H" in s
    assert "byresidue distance 4.5" in s
    assert "ref [ini]" in s


def test_f461_the_verdict_file_is_written_next_to_the_run(tmp_path,
                                                          monkeypatch):
    from molechestra import sitecheck
    work = _system(tmp_path)
    _fake_cpptraj(monkeypatch,
                  {"rep1": [(12, r, 0.0) for r in range(1, 11)],
                   "rep2": [(12, r, 0.0) for r in range(1, 11)],
                   "rep3": [(12, r, 1.0) for r in range(1, 11)]})
    res = sitecheck.check(work, prmtop=work / "SYS.prmtop",
                          inpcrd=work / "SYS.inpcrd", topo=_topo(),
                          cpptraj="cpptraj", n_eq_stages=5)
    sitecheck.write(work, res)
    saved = json.loads((work / "site_check.json").read_text(encoding="utf-8"))
    assert saved["verdict"] == "left"
    assert saved["replicas"]["rep1"]["ligands"]["LIG"]["verdict"] == "left"
    assert saved["replicas"]["rep3"]["ligands"]["LIG"]["verdict"] == "in_site"
    # the criterion travels with the result: a verdict nobody can reproduce is
    # not a result
    assert saved["criterion"]["retained_min"] == 0.10
    assert "2026-11-28" in saved["criterion"]["source"]
    assert sitecheck.load(work)["verdict"] == "left"


def test_f461_every_ligand_is_checked_not_only_the_unrestrained_one(
        tmp_path, monkeypatch):
    """Project decision, 2026-11-28: it is valid for EVERY ligand."""
    from molechestra import sitecheck
    from molechestra.analysis.topology import TopoMap
    work = _system(tmp_path, n_reps=1)
    resnames = ("ALA",) * 10 + ("LIG", "ETH")
    topo = TopoMap(resnames=list(resnames), protein=list(range(1, 11)),
                   ligand=[11], extra_ligands={"ETH": [12]},
                   lig_resname="LIG")
    seen = _fake_cpptraj(monkeypatch, {"rep1": [(11, 1, 1.0)]})
    res = sitecheck.check(work, prmtop=work / "SYS.prmtop",
                          inpcrd=work / "SYS.inpcrd", topo=topo,
                          cpptraj="cpptraj", n_eq_stages=5)
    assert set(res["replicas"]["rep1"]["ligands"]) == {"LIG", "ETH"}
    assert "nativecontacts name sc_LIG :11&!@/H" in seen["site_check_rep1"]
    assert "nativecontacts name sc_ETH :12&!@/H" in seen["site_check_rep1"]


# --------------------------------------------------------------------------- #
# when it cannot be done, it says so                                           #
# --------------------------------------------------------------------------- #
def test_f461_without_the_last_eq_rst_it_says_so_instead_of_keeping_quiet(
        tmp_path, monkeypatch):
    from molechestra import sitecheck
    work = _system(tmp_path, n_reps=2, eq="eq5")
    # rep2 was cut in the middle of the equilibration: only eq2 is there
    (work / "rep2" / "eq5.rst").unlink()
    (work / "rep2" / "eq2.rst").write_text("x", encoding="utf-8")
    _fake_cpptraj(monkeypatch, {"rep1": [(12, 1, 1.0)], "rep2": []})
    res = sitecheck.check(work, prmtop=work / "SYS.prmtop",
                          inpcrd=work / "SYS.inpcrd", topo=_topo(),
                          cpptraj="cpptraj", n_eq_stages=5)
    rep2 = res["replicas"]["rep2"]
    assert rep2["status"] == "not_checked"
    assert "eq5.rst" in rep2["reason"]


def test_f461_without_a_ligand_it_is_not_an_alarm(tmp_path):
    """A system built with --no-ligand (F167) is not a check that failed:
    'it could NOT be checked' at the top of every report of a bare protein is
    an alarm about something that does not apply."""
    from molechestra import sitecheck
    from molechestra.analysis.topology import TopoMap
    from molechestra.s12_analyze import _markdown
    work = _system(tmp_path, n_reps=1)
    topo = TopoMap(resnames=["ALA"] * 10, protein=list(range(1, 11)))
    res = sitecheck.check(work, prmtop=work / "SYS.prmtop",
                          inpcrd=work / "SYS.inpcrd", topo=topo,
                          cpptraj="cpptraj", n_eq_stages=5)
    assert res["status"] == "not_applicable"
    assert "ligand" in res["reason"]
    assert res["verdict"] == "unknown"
    md = _markdown(_cfg(tmp_path), _res(res))
    assert "could not be checked" not in md
    assert "does not apply" in md


def test_f461_several_copies_get_one_verdict_each(tmp_path, monkeypatch):
    """--n-lig-copies puts the same resname in several sites, and
    --unrestrained-ligand frees ALL of them. Pooling their residues hides the
    copy that left behind the three that stayed."""
    from molechestra import sitecheck
    from molechestra.analysis.topology import TopoMap
    work = _system(tmp_path, n_reps=1)
    resnames = ["ALA"] * 10 + ["LIG"] * 4
    topo = TopoMap(resnames=resnames, protein=list(range(1, 11)),
                   ligand=[11, 12, 13, 14], lig_resname="LIG")
    # copy 11 lost everything; 12, 13 and 14 kept their five residues
    nat = [(11, r, 0.0) for r in range(1, 6)]
    for lig in (12, 13, 14):
        nat += [(lig, r, 1.0) for r in range(1, 6)]
    _fake_cpptraj(monkeypatch, {"rep1": nat})
    res = sitecheck.check(work, prmtop=work / "SYS.prmtop",
                          inpcrd=work / "SYS.inpcrd", topo=topo,
                          cpptraj="cpptraj", n_eq_stages=5)
    lig = res["replicas"]["rep1"]["ligands"]["LIG"]
    assert lig["verdict"] == "left"
    assert [c["verdict"] for c in lig["copies"]] == [
        "left", "in_site", "in_site", "in_site"]
    assert res["verdict"] == "left"
    assert "stayed" not in res["message"]


def test_f461_a_copy_with_no_contact_in_the_reference_is_counted(
        tmp_path, monkeypatch):
    """A copy with no native contact at all never shows up in writecontacts,
    so unless it is told how many copies there are it would vanish from the
    report instead of being declared unjudged."""
    from molechestra import sitecheck
    from molechestra.analysis.topology import TopoMap
    work = _system(tmp_path, n_reps=1)
    topo = TopoMap(resnames=["ALA"] * 10 + ["LIG"] * 3,
                   protein=list(range(1, 11)), ligand=[11, 12, 13],
                   lig_resname="LIG")
    # only copies 11 and 12 had contacts in the reference
    nat = [(lig, r, 1.0) for lig in (11, 12) for r in range(1, 6)]
    _fake_cpptraj(monkeypatch, {"rep1": nat})
    res = sitecheck.check(work, prmtop=work / "SYS.prmtop",
                          inpcrd=work / "SYS.inpcrd", topo=topo,
                          cpptraj="cpptraj", n_eq_stages=5)
    lig = res["replicas"]["rep1"]["ligands"]["LIG"]
    assert lig["copies_expected"] == 3
    assert lig["copies_without_contacts"] == 1
    assert any("1 of 3" in line for line in sitecheck.report_lines(res))


def test_f461_a_stale_production_file_does_not_say_the_equilibration_ended(
        tmp_path, monkeypatch):
    """run_replicas.sh only deletes rep*/ with CLEAN=1, and nothing stops
    heat/eq from being re-run. With --no-clean the md.out of the PREVIOUS run
    sits next to an equilibration that is running again."""
    import os

    from molechestra import sitecheck
    work = _system(tmp_path, n_reps=1)
    old = work / "rep1" / "md.out"
    old.write_text("x", encoding="utf-8")
    os.utime(old, (1_000_000, 1_000_000))        # older than the eq .rst
    _fake_cpptraj(monkeypatch, {"rep1": [(12, 1, 1.0)]})
    res = sitecheck.check(work, prmtop=work / "SYS.prmtop",
                          inpcrd=work / "SYS.inpcrd", topo=_topo(),
                          cpptraj="cpptraj", n_eq_stages=5)
    assert res["replicas"]["rep1"]["equilibration_finished"] is False


def test_f461_the_stayed_message_talks_about_residues(tmp_path, monkeypatch):
    """What was counted is RESIDUES: that is the distinction this finding
    took the trouble to fix."""
    from molechestra import sitecheck
    work = _system(tmp_path, n_reps=1)
    _fake_cpptraj(monkeypatch,
                  {"rep1": [(12, r, 1.0) for r in range(1, 11)]})
    res = sitecheck.check(work, prmtop=work / "SYS.prmtop",
                          inpcrd=work / "SYS.inpcrd", topo=_topo(),
                          cpptraj="cpptraj", n_eq_stages=5)
    assert "residues" in res["message"]


def test_f461_an_equilibration_that_may_still_be_running_is_declared(
        tmp_path, monkeypatch):
    """eq.in.tmpl carries ntwr=500, so pmemd REWRITES eqN.rst every 500 steps
    while the stage runs: the file being there does not mean the stage ended.
    Measuring an intermediate snapshot is fine; calling it 'what production
    starts from' without saying so is not."""
    from molechestra import sitecheck
    work = _system(tmp_path, n_reps=2)
    (work / "rep2" / "md.out").write_text("x", encoding="utf-8")
    _fake_cpptraj(monkeypatch, {f"rep{i}": [(12, 1, 1.0)] for i in (1, 2)})
    res = sitecheck.check(work, prmtop=work / "SYS.prmtop",
                          inpcrd=work / "SYS.inpcrd", topo=_topo(),
                          cpptraj="cpptraj", n_eq_stages=5)
    assert res["replicas"]["rep1"]["equilibration_finished"] is False
    assert "ntwr" in res["replicas"]["rep1"]["caveat"]
    assert res["replicas"]["rep2"]["equilibration_finished"] is True
    assert "caveat" not in res["replicas"]["rep2"]
    assert any("still running" in line
               for line in sitecheck.report_lines(res))


def test_f461_without_the_inpcrd_it_says_so(tmp_path):
    from molechestra import sitecheck
    work = _system(tmp_path, n_reps=1)
    (work / "SYS.inpcrd").unlink()
    res = sitecheck.check(work, prmtop=work / "SYS.prmtop", inpcrd=None,
                          topo=_topo(), cpptraj="cpptraj", n_eq_stages=5)
    assert res["status"] == "not_checked"
    assert "inpcrd" in res["reason"]


def test_f461_a_cpptraj_that_fails_does_not_bring_the_analysis_down(
        tmp_path, monkeypatch):
    from molechestra import sitecheck
    from molechestra.errors import StageError
    work = _system(tmp_path, n_reps=1)

    def boom(work, cpptraj, name, script):
        raise StageError("cpptraj exploded")

    monkeypatch.setattr(sitecheck, "_run_cpptraj", boom)
    res = sitecheck.check(work, prmtop=work / "SYS.prmtop",
                          inpcrd=work / "SYS.inpcrd", topo=_topo(),
                          cpptraj="cpptraj", n_eq_stages=5)
    assert res["replicas"]["rep1"]["status"] == "not_checked"
    assert "cpptraj exploded" in res["replicas"]["rep1"]["reason"]
    assert res["verdict"] == "unknown"


# --------------------------------------------------------------------------- #
# the mark in the report                                                       #
# --------------------------------------------------------------------------- #
def _res(site_check):
    return {"system": "X", "prmtop": "x.prmtop", "n_replicas": 1,
            "trajectories": [], "stride": 1, "reference": "first frame",
            "analyses": ["rmsd"],
            "topology": {"protein_mask": ":1-4", "n_protein_res": 4,
                         "n_chains": 1, "ligand_mask": ":6",
                         "ligand_resname": "LIG", "cofactor_mask": "",
                         "cofactor_resname": None},
            "replicas": {}, "site_check": site_check}


def _cfg(tmp_path):
    from molechestra.analysis.topology import TopoMap
    from molechestra.s12_analyze import AnaCfg
    return AnaCfg(work=tmp_path, outdir=tmp_path, prmtop=tmp_path / "p",
                  trajs=[], ref=None, analyses=["rmsd"], stride=1, start=1,
                  stop="last", topo=TopoMap(resnames=["ALA", "LIG"]),
                  cof_reactive=None, lig_reactive=None, nac_cutoff=4.0,
                  clusters=5, pca_modes=3, cluster_bb=False, sieve=10,
                  cpptraj="cpptraj", force=False)


def test_f461_the_report_puts_the_check_above_everything(tmp_path,
                                                         monkeypatch):
    from molechestra import sitecheck
    from molechestra.s12_analyze import _markdown
    work = _system(tmp_path, n_reps=1)
    _fake_cpptraj(monkeypatch,
                  {"rep1": [(12, r, 0.0) for r in range(1, 11)]})
    sc = sitecheck.check(work, prmtop=work / "SYS.prmtop",
                         inpcrd=work / "SYS.inpcrd", topo=_topo(),
                         cpptraj="cpptraj", n_eq_stages=5)
    md = _markdown(_cfg(tmp_path), _res(sc))
    assert "LEFT THE SITE" in md
    # above everything: no other section comes before it
    first = md.index("## ")
    assert md[first:first + 80].startswith("## Ligand in the site")
    assert md.index("## Ligand in the site") < md.index("## RMSD")


def test_f461_the_report_speaks_when_the_ligand_stayed_too(tmp_path,
                                                           monkeypatch):
    """A check that only speaks when there is a problem trains the reader to
    wonder whether it ran at all."""
    from molechestra import sitecheck
    from molechestra.s12_analyze import _markdown
    work = _system(tmp_path, n_reps=1)
    _fake_cpptraj(monkeypatch,
                  {"rep1": [(12, r, 1.0) for r in range(1, 11)]})
    sc = sitecheck.check(work, prmtop=work / "SYS.prmtop",
                         inpcrd=work / "SYS.inpcrd", topo=_topo(),
                         cpptraj="cpptraj", n_eq_stages=5)
    md = _markdown(_cfg(tmp_path), _res(sc))
    assert "## Ligand in the site" in md
    assert "stayed" in md.lower()
    assert "LEFT THE SITE" not in md


def test_f461_the_summary_carries_the_check(tmp_path):
    """summary.json and SUMMARY.md: the verdict has to be readable by a
    machine as well, not only in the prose."""
    from molechestra.s12_analyze import _summarize
    cfg = _cfg(tmp_path)
    cfg.analyses = []
    cfg.no_html = True
    cfg.site_check = {"status": "ok", "verdict": "left",
                      "message": "LEFT THE SITE before production started",
                      "criterion": {"rule": "r", "source": "s", "contact": "c",
                                    "start": "SYS.inpcrd", "end": "e"},
                      "ligands": ["LIG"],
                      "replicas": {"rep1": {"status": "ok", "ligands": {
                          "LIG": {"residues_start": 10, "residues_end": 0,
                                  "retained": 0.0, "verdict": "left"}}}}}
    res = _summarize(cfg, [])
    assert res["site_check"]["verdict"] == "left"
    md = (tmp_path / "SUMMARY.md").read_text(encoding="utf-8")
    assert "## Ligand in the site" in md


def test_f461_analyze_runs_the_check_on_its_own(tmp_path, monkeypatch):
    """It must not depend on anybody remembering: `analyze` runs it, for
    every system, with or without --unrestrained-ligand."""
    import argparse

    from molechestra import s12_analyze, sitecheck
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    cfg = _cfg(tmp_path)
    cfg.analyses = []
    called = {}

    monkeypatch.setattr(s12_analyze, "_build_cfg", lambda ctx: cfg)
    for name in ("_prep_stripped", "_strip_trajs", "_resolve_site"):
        monkeypatch.setattr(s12_analyze, name, lambda cfg: None)
    monkeypatch.setattr(s12_analyze, "_summarize", lambda cfg, done: {})

    def fake(ctx, *, cfg=None):
        called["cfg"] = cfg
        return {"status": "ok", "verdict": "in_site"}

    monkeypatch.setattr(sitecheck, "check_system", fake)
    ctx = Ctx(args=argparse.Namespace(output=str(tmp_path)),
              paths=Paths(tmp_path), state=State(tmp_path), work=tmp_path)
    s12_analyze.analyze(ctx)
    assert called["cfg"] is cfg
    assert cfg.site_check["verdict"] == "in_site"


def test_f461_the_verdict_travels_in_the_public_bundle():
    """The .rst files of the equilibration do not go into the deposit, so
    without this nobody downloading it could check that point at all."""
    from molechestra.bundle import CONTENTS
    assert any(pat == "site_check.json" for pat, _d, _why in CONTENTS)


def test_f461_it_can_be_run_on_its_own_right_after_the_equilibration():
    """`molechestra site-check -o <system>`: the production does not have to have
    finished for the verdict to exist."""
    from molechestra.cli import build_parser
    sub = build_parser()._subparsers._group_actions[0].choices
    assert "site-check" in sub


def test_f461_check_system_works_without_a_single_production_frame(
        tmp_path, monkeypatch):
    """The whole point: the verdict exists before the 50 ns finish. It reads
    the topology, finds the .inpcrd and takes the number of equilibration
    stages from what md-inputs recorded."""
    import argparse

    from molechestra import sitecheck
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State
    from test_queue import _prmtop_with_pointers

    work = _system(tmp_path, n_reps=1, eq="eq5")
    _prmtop_with_pointers(work / "SYS.prmtop",
                          ["ALA"] * 3 + ["LIG", "WAT"], [5, 5, 5, 8, 3])
    # three stages on disk, five recorded: the one that counts is the fifth
    for n in (3, 5):
        (work / "rep1" / f"eq{n}.rst").write_text("x", encoding="utf-8")
    state = State(work)
    state.data.setdefault("stages", {})["md-inputs"] = {
        "extra": {"eq_stages": [5.0, 2.0, 1.0, 0.5, 0.0]}}
    seen = _fake_cpptraj(monkeypatch, {"rep1": [(4, r, 1.0) for r in (1, 2)]})
    ctx = Ctx(args=argparse.Namespace(output=str(work), cpptraj="cpptraj"),
              paths=Paths(work), state=state, work=work)
    res = sitecheck.check_system(ctx)
    assert "trajin rep1/eq5.rst" in seen["site_check_rep1"]
    assert res["verdict"] == "in_site"
    assert (work / "site_check.json").exists()


def test_f461_the_md_inputs_warning_points_at_the_check(tmp_path, caplog,
                                                        monkeypatch):
    """Until F461 it said 'check the last rep*/eq*.rst by hand'. A warning
    that asks the reader to remember is what this finding is about."""
    import argparse

    from molechestra import s11_mdinputs
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    monkeypatch.setattr(s11_mdinputs, "_unrestrained_ligands",
                        lambda ctx: (["ETH"], {"ETH": 1}))
    args = argparse.Namespace(
        output=str(tmp_path), prod_ns=1.0, replicas=1, ntpr=None, ntwr=None,
        ntwx=None, ntwe=None, ntwprt=None, engine="sander", seeds=None,
        no_clean=False, dt=None, thermostat=None, gamma_ln=None,
        barostat=None, temp=None, heat_ps=None, eq_ps=None, eq_stages=None,
        salt_cation=None, salt_anion=None, chunk_ns=None, slurm=False,
        slurm_partition=None, slurm_time=None, slurm_gres=None,
        slurm_cpus=None, slurm_account=None, slurm_chain=None, systems=None,
        system_name=None)
    with caplog.at_level("WARNING"):
        s11_mdinputs.md_inputs(Ctx(args=args, paths=Paths(tmp_path),
                                   state=State(tmp_path), work=tmp_path))
    txt = caplog.text
    assert "site-check" in txt or "site check" in txt
    assert "site_check.json" in txt


def test_f461_the_report_says_when_it_could_not_be_checked(tmp_path):
    from molechestra.s12_analyze import _markdown
    md = _markdown(_cfg(tmp_path),
                   _res({"status": "not_checked", "verdict": "unknown",
                         "reason": "there is no *.inpcrd in the system "
                                   "folder", "replicas": {}}))
    assert "## Ligand in the site" in md
    assert "could not be checked" in md
    assert "no *.inpcrd" in md
