"""MM/GBSA tests (C#17): molechestra/mmgbsa.py and its wiring into analyze.

What is protected:
  * that the **Born radii match the igb**. It is the classic silent error of
    the method: nothing fails, it simply gives another energy;
  * that `mmgbsa` is NOT part of `--analyses all` (it is expensive and easy to
    cite wrongly);
  * that the parser reads the DIFFERENCES section and not the absolute
    energies of the complex, which are tens of thousands of kcal/mol;
  * that the per-frame series is read correctly, because it yields the ONLY
    defensible error bar (MMPBSA.py's assumes independent frames).

MMPBSA.py is not run: that is verified against the real tools.
"""

from __future__ import annotations

import pytest

from molechestra.errors import StageError
from molechestra.mmgbsa import (
    CAVEATS,
    IGB_RADII,
    mmgbsa_input,
    parse_final,
    parse_per_frame,
    radii_for,
)


# --------------------------------------------------------------------------- #
# Born radii                                                                   #
# --------------------------------------------------------------------------- #
def test_each_igb_has_its_radii():
    assert radii_for(1) == "mbondi"
    assert radii_for(2) == "mbondi2"
    assert radii_for(5) == "mbondi2"
    assert radii_for(8) == "mbondi3"
    # every supported igb has radii, none is left dangling
    assert all(radii_for(k) for k in IGB_RADII)


def test_unknown_igb_does_not_invent_radii():
    with pytest.raises(ValueError) as e:
        radii_for(3)
    assert "igb=3" in str(e.value)


# --------------------------------------------------------------------------- #
# input file                                                                   #
# --------------------------------------------------------------------------- #
def test_input_carries_the_requested_igb_and_salt():
    s = mmgbsa_input(igb=5, saltcon=0.1, interval=10)
    assert "igb=5" in s and "saltcon=0.100" in s
    assert "interval=10" in s
    assert "&general" in s and "&gb" in s
    # without --mmgbsa-decomp there is no decomposition section
    assert "&decomp" not in s


def test_per_residue_decomposition_is_opt_in():
    s = mmgbsa_input(decomp=True)
    assert "&decomp" in s and "idecomp=2" in s
    assert "print_res='within 5'" in s
    s2 = mmgbsa_input(decomp=True, decomp_mask="within 4")
    assert "print_res='within 4'" in s2


def test_default_input_uses_obc_one():
    s = mmgbsa_input()
    assert "igb=2" in s and "saltcon=0.150" in s


# --------------------------------------------------------------------------- #
# reading FINAL_RESULTS_MMPBSA.dat                                             #
# --------------------------------------------------------------------------- #
OUTPUT = """\
| Run on Fri Sep 19 2026

GENERALIZED BORN:

Complex:
Energy Component            Average              Std. Dev.   Std. Err. of Mean
-------------------------------------------------------------------------------
BOND                        12345.6789            50.1234           0.7089
VDWAALS                     -4321.0000            30.0000           0.4243
TOTAL                      -20000.0000            80.0000           1.1314


Receptor:
Energy Component            Average              Std. Dev.   Std. Err. of Mean
-------------------------------------------------------------------------------
TOTAL                      -19950.0000            79.0000           1.1173


Differences (Complex - Receptor - Ligand):
Energy Component            Average              Std. Dev.   Std. Err. of Mean
-------------------------------------------------------------------------------
VDWAALS                       -45.1234             3.2000           0.0453
EEL                           -12.5000             5.1000           0.0721
EGB                            22.4000             4.0000           0.0566
ESURF                          -6.1000             0.3000           0.0042

DELTA G gas                   -57.6234             6.0000           0.0849
DELTA G solv                   16.3000             4.0100           0.0567
DELTA TOTAL                   -41.3234             4.5000           0.0636
"""
# test_legacy_output_names.py imports this text under its old Spanish name:
# keep the alias until that file is translated.
SALIDA = OUTPUT


def test_reads_the_differences_section_not_the_absolutes():
    """The TOTAL of the complex is -20000 kcal/mol and means nothing on its own;
    only the difference is reported."""
    r = parse_final(OUTPUT)
    assert r["DELTA TOTAL"]["mean"] == pytest.approx(-41.323)
    assert r["VDWAALS"]["mean"] == pytest.approx(-45.123)
    # the complex block did NOT leak in
    assert not any(abs(v["mean"]) > 1000 for v in r.values())


def test_names_with_spaces_are_read_whole():
    r = parse_final(OUTPUT)
    assert "DELTA G gas" in r and "DELTA G solv" in r
    assert r["DELTA G gas"]["mean"] == pytest.approx(-57.623)


def test_mmpbsa_sem_is_kept_for_comparison():
    r = parse_final(OUTPUT)
    assert r["DELTA TOTAL"]["sem_mmpbsa"] == pytest.approx(0.064)
    assert r["DELTA TOTAL"]["sd"] == pytest.approx(4.5)


def test_header_row_is_not_taken_as_data():
    r = parse_final(OUTPUT)
    assert not any("Energy Component" in k for k in r)


def test_output_without_differences_returns_empty():
    assert parse_final("there is nothing here") == {}
    assert parse_final("") == {}


# --------------------------------------------------------------------------- #
# reading the per-frame CSV                                                    #
# --------------------------------------------------------------------------- #
CSV = """\
Complex Energy Terms
Frame #,BOND,VDWAALS,TOTAL
0,12340.0,-4320.0,-20001.0
1,12350.0,-4322.0,-20003.0

Receptor Energy Terms
Frame #,BOND,VDWAALS,TOTAL
0,12300.0,-4300.0,-19950.0
1,12310.0,-4301.0,-19952.0

DELTA Energy Terms
Frame #,VDWAALS,EEL,EGB,ESURF,DELTA G gas,DELTA G solv,TOTAL
0,-45.0,-12.0,22.0,-6.0,-57.0,16.0,-41.0
1,-46.0,-13.0,23.0,-6.1,-59.0,16.9,-42.1
2,-44.5,-11.5,21.5,-5.9,-56.0,15.6,-40.4
"""


def test_per_frame_series_is_the_DIFFERENCES_one():
    """The CSV has several tables stuck together; the one that matters is the
    last. Taking the first would return the absolute energies of the complex
    (-20000)."""
    s = parse_per_frame(CSV)
    assert s == [-41.0, -42.1, -40.4]


def test_per_frame_series_feeds_block_averaging():
    from molechestra.convergence import block_analysis
    s = parse_per_frame(CSV)
    # 3 points are not enough for blocks, but it does not blow up and it warns
    r = block_analysis(s)
    assert r["n"] == 3 and "uncorrected" in r["warning"].lower()


def test_empty_or_odd_csv_does_not_break():
    assert parse_per_frame("") == []
    assert parse_per_frame("none,of,this,works\n1,2,3,4\n") == []


# F500: the CSV AmberTools 26 really writes. Two differences with the fixture
# above, both read off the lab server, in
# f500/a_mmgbsa_set/run/analysis_rec/mmgbsa/rep1/
# energies_per_frame.csv (2026-12-06): there is a LIGAND table between the
# receptor and the differences, and the column of the differences is called
# 'DELTA TOTAL', not 'TOTAL'.
CSV_AMBER26 = """\
GENERALIZED BORN:

Complex Energy Terms
Frame #,BOND,ANGLE,VDWAALS,EEL,EGB,ESURF,G gas,G solv,TOTAL
0,12340.0,900.0,-4320.0,-40000.0,-6000.0,200.0,-31080.0,-5800.0,-36880.0
1,12350.0,901.0,-4322.0,-40010.0,-6001.0,201.0,-31081.0,-5800.0,-36881.0
2,12345.0,902.0,-4321.0,-40005.0,-6002.0,202.0,-31079.0,-5800.0,-36879.0

Receptor Energy Terms
Frame #,BOND,ANGLE,VDWAALS,EEL,EGB,ESURF,G gas,G solv,TOTAL
0,12300.0,890.0,-4300.0,-39950.0,-5990.0,198.0,-31060.0,-5792.0,-36852.0
1,12310.0,891.0,-4301.0,-39952.0,-5991.0,199.0,-31062.0,-5792.0,-36854.0
2,12305.0,892.0,-4302.0,-39951.0,-5992.0,200.0,-31061.0,-5792.0,-36853.0

Ligand Energy Terms
Frame #,BOND,ANGLE,VDWAALS,EEL,EGB,ESURF,G gas,G solv,TOTAL
0,40.0,10.0,-20.0,-50.0,-10.0,2.0,-20.0,-8.0,-65.1
1,41.0,11.0,-21.0,-51.0,-11.0,2.1,-21.0,-8.9,-65.2
2,40.5,10.5,-20.5,-50.5,-10.5,2.05,-20.5,-8.45,-65.3

DELTA Energy Terms
Frame #,VDWAALS,EEL,EGB,ESURF,DELTA G gas,DELTA G solv,DELTA TOTAL
0,-45.0,-12.0,22.0,-6.0,-57.0,16.0,-41.0
1,-46.0,-13.0,23.0,-6.1,-59.0,16.9,-42.1
2,-44.5,-11.5,21.5,-5.9,-56.0,15.6,-40.4
"""


def test_f500_the_delta_table_of_amber26_is_the_one_that_is_read():
    """In AmberTools 26 the column of the differences is 'DELTA TOTAL'.

    Until F500 only an exact 'TOTAL' counted as a header, so the last table
    that was read was the LIGAND one: the block-averaged error `analyze`
    reports as 'the error that has to be looked at' was the error of the
    ligand's own total energy and not of the dG. Measured on the real run of
    2026-12-06: that series had mean -65.24 kcal/mol while the dG was -22.23.
    """
    assert parse_per_frame(CSV_AMBER26) == [-41.0, -42.1, -40.4]


# --------------------------------------------------------------------------- #
# wiring into analyze                                                          #
# --------------------------------------------------------------------------- #
def test_mmgbsa_is_NOT_in_all():
    """It is expensive and the easiest method to cite wrongly: it is requested on purpose."""
    from molechestra.s12_analyze import ANALYSES, EXTRA

    assert "mmgbsa" in EXTRA
    assert "mmgbsa" not in ANALYSES


def test_caveats_exist_and_say_what_they_must():
    text = " ".join(CAVEATS).lower()
    assert "is not a binding free energy" in text
    assert "absolute" in text
    assert "comparing" in text
    assert "dissociated" in text


def test_summary_carries_the_caveats_attached(tmp_path):
    """The number must not leave the program without its caveats."""
    from molechestra.s12_analyze import _mmgbsa_table

    res = {"mmgbsa": {
        "igb": 2, "saltcon": 0.15, "radii": "mbondi2", "interval": 1,
        "caveats": list(CAVEATS),
        "replicas": {"rep1": {
            "components": parse_final(OUTPUT),
            "delta_total": -41.323,
            "per_frame": {"n": 5000, "mean": -41.3, "sem": 0.9, "g": 200.0,
                          "n_effective": 25.0, "naive_sem": 0.064}}},
        "across_replicas": {"n_replicas": 3, "mean": -40.0, "sem": 1.2,
                           "ci95_t": [-45.2, -34.8], "range": [-43.0, -37.0],
                           "spread": 6.0},
    }}
    md = "\n".join(_mmgbsa_table(res))
    assert "is not a binding free energy" in md.lower()
    assert "DELTA TOTAL" in md
    assert "sem of MMPBSA.py" in md and "corrected sem" in md
    assert "igb=2" in md and "mbondi2" in md
    # no results, no block
    assert _mmgbsa_table({}) == []


def test_warns_that_the_mmpbsa_error_underestimates(caplog):
    from molechestra.s12_analyze import _log_mmgbsa

    res = {"mmgbsa": {"replicas": {"rep1": {
        "components": parse_final(OUTPUT), "delta_total": -41.3,
        "per_frame": {"sem": 0.9, "g": 200.0, "n_effective": 25.0}}}}}
    with caplog.at_level("WARNING"):
        _log_mmgbsa(res)
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "underestimates" in msg and "independent frames" in msg
    assert "is not a binding free energy" in msg.lower()


def test_cache_is_not_reused_if_the_parameters_changed(tmp_path,
                                                          monkeypatch, caplog):
    """Reusing igb=2 results and reporting them as igb=8 would mean writing a
    false methods section, which is worse than not having the number."""
    import json

    from molechestra import s12_analyze

    cfg = _cfg_mmgbsa(tmp_path)
    out = cfg.outdir / "mmgbsa"
    out.mkdir(parents=True)
    (out / "params.json").write_text(json.dumps(
        {"igb": 2, "saltcon": 0.15, "interval": 50, "decomp": False,
         "ligando": ":10", "radii": "mbondi2"}), encoding="utf-8")
    for n in ("complejo.prmtop", "receptor.prmtop", "ligando.prmtop"):
        (out / n).write_text("x")
    (out / "rep1").mkdir()
    (out / "rep1" / "FINAL_RESULTS_MMPBSA.dat").write_text(OUTPUT)

    runs = []
    monkeypatch.setattr("molechestra.analysis.energy.which", lambda b: f"/usr/bin/{b}")
    monkeypatch.setattr("molechestra.analysis.energy.run_script",
                        lambda sh, **kw: runs.append(kw.get("name", "")))
    # same igb but ANOTHER interval: it has to recompute
    cfg.mmgbsa_interval = 1
    with caplog.at_level("WARNING"), pytest.raises(StageError):
        s12_analyze._ana_mmgbsa(cfg)          # there is no real MMPBSA
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "other parameters" in msg and "interval: 50 -> 1" in msg


def test_with_the_same_parameters_the_cache_is_reused(tmp_path, monkeypatch):
    import json

    from molechestra import s12_analyze

    cfg = _cfg_mmgbsa(tmp_path)
    out = cfg.outdir / "mmgbsa"
    out.mkdir(parents=True)
    (out / "params.json").write_text(json.dumps(
        {"igb": 2, "saltcon": 0.15, "interval": 1, "decomp": False,
         # params.json of a run before F281: Spanish keys
         "ligando": ":10", "radii": "mbondi2", "receptor_otros": {}}),
        encoding="utf-8")
    for n in ("complejo.prmtop", "receptor.prmtop", "ligando.prmtop"):
        (out / n).write_text("x")
    # F294: the cache carries the fingerprint of its source (here, with the
    # topology names of before 2026-11-22, which are still reused)
    from molechestra.analysis import energy
    from molechestra.analysis.fingerprint import write_fingerprint
    write_fingerprint(out / "complex.prmtop", energy.topologies_source(cfg))
    params = {"igb": 2, "saltcon": 0.15, "interval": 1, "decomp": False,
              "ligand": ":10", "radii": "mbondi2", "receptor_others": {}}
    for i in (1, 2, 3):
        (out / f"rep{i}").mkdir()
        final = out / f"rep{i}" / "FINAL_RESULTS_MMPBSA.dat"
        final.write_text(OUTPUT)
        write_fingerprint(final, energy.replica_source(
            cfg, i, params, out / "complejo.prmtop", out / "receptor.prmtop",
            out / "ligando.prmtop"))

    monkeypatch.setattr("molechestra.analysis.energy.which", lambda b: f"/usr/bin/{b}")
    monkeypatch.setattr("molechestra.analysis.energy.run_script", lambda sh, **kw: pytest.fail(
        "should not recompute anything with the same parameters"))
    s12_analyze._ana_mmgbsa(cfg)


def test_report_describes_what_ran_not_what_was_requested(tmp_path):
    """params.json wins over cfg: if the cache is from interval=50, the report
    says 50 even if the current flag says otherwise."""
    import json

    from molechestra.s12_analyze import _summarise_mmgbsa

    cfg = _cfg_mmgbsa(tmp_path)
    out = cfg.outdir / "mmgbsa"
    (out / "rep1").mkdir(parents=True)
    (out / "params.json").write_text(json.dumps(
        {"igb": 5, "saltcon": 0.1, "interval": 50, "radii": "mbondi2"}),
        encoding="utf-8")
    (out / "rep1" / "FINAL_RESULTS_MMPBSA.dat").write_text(OUTPUT)

    r = _summarise_mmgbsa(cfg)          # cfg asks for igb=2, interval=1
    assert (r["igb"], r["interval"], r["saltcon"]) == (5, 50, 0.1)


def _cfg_mmgbsa(tmp_path):
    from molechestra.s12_analyze import AnaCfg, TopoMap

    out = tmp_path / "analysis"
    (out / "data").mkdir(parents=True)
    return AnaCfg(
        work=tmp_path, outdir=out, prmtop=tmp_path / "p.prmtop",
        trajs=[tmp_path / f"r{i}.nc" for i in (1, 2, 3)], ref=None,
        analyses=["mmgbsa"], stride=1, start=1, stop="last",
        topo=TopoMap(resnames=["ALA"] * 8 + ["FAD", "LIG"],
                     protein=list(range(1, 9)), ligand=[10], cofactor=[9],
                     lig_resname="LIG", cof_resname="FAD"),
        cof_reactive=None, lig_reactive=None, nac_cutoff=4.0, clusters=5,
        pca_modes=3, cluster_bb=False, sieve=10, cpptraj="cpptraj",
        force=False)


def test_crystal_metal_in_the_receptor_is_declared_and_rebuilds_the_cache(
        tmp_path, monkeypatch, caplog):
    """F120: with the Zn of 1CA2 in the solute, the MM/GBSA receptor includes
    it. That changes the physics: it goes to the log, to params.json (a cache
    without the metal is not reused) and to the report."""
    import json

    from molechestra import s12_analyze
    from molechestra.analysis.report import _mmgbsa_table

    cfg = _cfg_mmgbsa(tmp_path)
    cfg.topo.others = {"ZN": [11]}
    out = cfg.outdir / "mmgbsa"
    out.mkdir(parents=True)
    (out / "params.json").write_text(json.dumps(
        {"igb": 2, "saltcon": 0.15, "interval": 1, "decomp": False,
         # params.json of a run before F281: Spanish keys
         "ligando": ":10", "radii": "mbondi2", "receptor_otros": {}}),
        encoding="utf-8")
    for n in ("complejo.prmtop", "receptor.prmtop", "ligando.prmtop"):
        (out / n).write_text("x")
    monkeypatch.setattr("molechestra.analysis.energy.which", lambda b: f"/usr/bin/{b}")
    monkeypatch.setattr("molechestra.analysis.energy.run_script",
                        lambda sh, **kw: None)
    with caplog.at_level("INFO"), pytest.raises(StageError):
        s12_analyze._ana_mmgbsa(cfg)          # there is no real MMPBSA
    assert "receptor_others" in caplog.text and "ZN :11" in caplog.text
    assert "the receptor of the MM/GBSA includes ZN" in caplog.text
    stored = json.loads((out / "params.json").read_text(encoding="utf-8"))
    assert stored["receptor_others"] == {"ZN": ":11"}
    text = "\n".join(_mmgbsa_table({"mmgbsa": {
        "replicas": {"rep1": {}}, "igb": 2, "radii": "mbondi2",
        "saltcon": 0.15, "receptor_others": {"ZN": ":11"}}}))
    assert "ZN `:11`" in text
