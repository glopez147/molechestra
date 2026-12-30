"""F730: which side of the bilayer the N-terminus is put on (`--membrane-nter`).

Until now molechestra never passed packmol-memgen's `--n_ter`, so every membrane
system was built with its default, `in` (N-terminus "down", -z), both with
MEMEMBED and with the PPM3 deck molechestra writes itself (F652). OPM's own file
sometimes declares the side of the entry (1AFO: `REMARK OPM out ...`), and
with the default `in` the 1AFO system came out the other way up than OPM
(F650/F652, measured on the GPU station, RTX 5080, n = 1).

`in` stays the default (what was being built until now, and packmol-memgen's);
the flag only exposes it, and when OPM declares the other side and the user
chose nothing, molechestra WARNS and changes nothing.

No test touches the network nor runs PPM3: both are injected.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from molechestra import membrane, membrane_orient as mo  # noqa: E402
from molechestra.errors import PreflightError  # noqa: E402

LIPIDS = frozenset({"PC", "PA", "OL"})


# --------------------------------------------------------------------------- #
# the flag: value, precedence and inheritance                                  #
# --------------------------------------------------------------------------- #
def test_f730_cli_exposes_the_side_and_it_shapes_the_bilayer():
    from molechestra.config import parser_actions
    from molechestra.state import MEMBRANE_OPTIONS, STAGE_ARGS
    act = parser_actions()["membrane_nter"]
    assert set(act.choices) == {"in", "out"}
    # default None: the chain flags > state.json > --config > defaults is
    # resolved by `nter_side`, not by argparse (PROJECT.md §2)
    assert act.default is None
    assert "membrane_nter" in MEMBRANE_OPTIONS
    assert "membrane_nter" in STAGE_ARGS["tleap"]


def test_f730_default_is_the_one_packmol_memgen_was_using():
    from molechestra.defaults import DEFAULTS
    assert mo.nter_side(SimpleNamespace(membrane_nter=None)) == "in"
    assert mo.NTER_DEFAULT == "in"
    assert DEFAULTS["membrane_nter"].value == "in"
    assert "n_ter" in DEFAULTS["membrane_nter"].source


@pytest.mark.parametrize("given,want", [
    (None, "in"), ("", "in"), ("in", "in"), ("out", "out"), ("OUT", "out"),
])
def test_f730_the_console_value_wins(given, want):
    assert mo.nter_side(SimpleNamespace(membrane_nter=given)) == want


def test_f730_an_unknown_side_aborts():
    with pytest.raises(PreflightError, match="--membrane-nter"):
        mo.nter_side(SimpleNamespace(membrane_nter="up"))


@pytest.mark.parametrize("raw", ["out", "in"])
def test_f730_nter_survives_the_state_json_round_trip(raw):
    """F671: a flag inherited from state.json comes back as text and has to
    be accepted again (there a `nargs=3` flag did not survive)."""
    from molechestra.config import coerce, parser_actions
    act = parser_actions()["membrane_nter"]
    assert coerce(act, raw, origin="state.json") == raw
    assert mo.nter_side(SimpleNamespace(membrane_nter=raw)) == raw


def test_f730_explicit_is_only_what_the_user_asked_for():
    assert mo.nter_explicit(SimpleNamespace(membrane_nter="in")) is True
    assert mo.nter_explicit(SimpleNamespace(membrane_nter=None)) is False
    assert mo.nter_explicit(SimpleNamespace()) is False


# --------------------------------------------------------------------------- #
# it reaches the two programs that orient                                      #
# --------------------------------------------------------------------------- #
def test_f730_packmol_memgen_gets_n_ter_when_it_orients(tmp_path):
    """`--n_ter` is packmol-memgen's flag (AmberTools 26 main.py, embedopt):
    'in' or 'out', one per --pdb, and it is what reaches MEMEMBED (-n)."""
    comp = membrane.composition_from_args(
        SimpleNamespace(membrane="POPC", membrane_ratio=None,
                        membrane_count=None))
    cmd = membrane.command(comp, pdb=Path("c.pdb"), output_pdb=Path("b.pdb"),
                           nter="out")
    assert "--n_ter" in cmd and cmd[cmd.index("--n_ter") + 1] == "out"
    # nothing orients with --preoriented: the flag would mean nothing there
    plain = membrane.command(comp, pdb=Path("c.pdb"),
                             output_pdb=Path("b.pdb"))
    assert "--n_ter" not in plain


def test_f730_ppm3_deck_carries_the_side(tmp_path):
    _complex(tmp_path / "c.pdb")
    assert mo.ppm3_deck(tmp_path / "c.pdb", input_name="ppm3in.pdb",
                        n_ter="out") == (
        "2\nno\nppm3in.pdb\n1\n    \nplanar\nout\nA,B\n")


def test_f730_orient_with_ppm3_writes_the_side_and_records_it(tmp_path):
    _complex(tmp_path / "complex_tleap.pdb")
    decks = []

    def runner(workdir: Path, inp: Path):
        decks.append((workdir / "ppm.inp").read_text())
        _fake_ppm3_output(workdir, inp)

    _, info = mo.orient_with_ppm3(tmp_path / "complex_tleap.pdb", tmp_path,
                                  n_ter="out", runner=runner)
    assert "\nplanar\nout\n" in decks[0]
    assert info["n_ter"] == "out"


@pytest.mark.parametrize("method,orienter", [
    ("ppm3", "orient_with_ppm3"), ("memembed", "orient_with_memembed")])
def test_f730_tleap_passes_the_side_to_whichever_method_orients(
        tmp_path, monkeypatch, method, orienter):
    """F925: by running the stage (faked), not by reading its source."""
    from tleap_stage_harness import called, run_membrane

    run = run_membrane(tmp_path, monkeypatch, membrane_orient=method,
                       membrane_nter="out")
    (_a, kw), = called(run, orienter)
    assert kw["n_ter"] == "out"                  # the program that orients
    assert run.command["nter"] == "out"          # packmol-memgen
    assert run.extra["n_ter"] == "out"           # state.json
    assert not any("was ignored" in m for m in run.log)


def test_f730_tleap_says_a_side_nobody_orients_was_ignored(tmp_path,
                                                          monkeypatch):
    """Nothing silent: a side asked for where nobody orients is said."""
    from tleap_stage_harness import run_membrane

    run = run_membrane(tmp_path, monkeypatch, membrane_orient="preoriented",
                       membrane_nter="out")
    assert run.command["nter"] is None and run.extra["n_ter"] is None
    assert any("--membrane-nter out was ignored" in m for m in run.log)


# --------------------------------------------------------------------------- #
# F650's report: OPM declares the side for some entries                        #
# --------------------------------------------------------------------------- #
def test_f730_opm_remark_gives_the_side(tmp_path):
    """Measured on OPM's public files (2026-12-16): 1AFO and 2KS1 carry
    `REMARK OPM out 2 15.0`, and OPM's API gives `topology_show_in: false`
    for both; the other 33 entries sampled carry no such line."""
    p = tmp_path / "opm_1afo.pdb"
    p.write_text("REMARK      1/2 of bilayer thickness:   16.0\n"
                 "REMARK OPM out 2 15.0\n"
                 "ATOM      1  N   HIS A  66       7.5  15.3  11.2\n")
    assert mo.opm_nter_side(p) == "out"
    q = tmp_path / "opm_1bl8.pdb"
    q.write_text("REMARK      1/2 of bilayer thickness:   16.2\n"
                 "ATOM      1  N   HIS A  66       7.5  15.3  11.2\n")
    assert mo.opm_nter_side(q) is None
    r = tmp_path / "opm_x.pdb"
    r.write_text("REMARK OPM in 8 15.0\nATOM      1  N   ALA A   1\n")
    assert mo.opm_nter_side(r) == "in"


def test_f730_opm_side_against_the_default_warns_in_an_asymmetric_bilayer(
        tmp_path, caplog):
    d = _system(tmp_path, opm_nter="out")
    caplog.set_level(logging.INFO, logger="molechestra")
    rep = _report(d, nter="in", nter_explicit=False, asymmetric=True)
    assert rep["opm"]["n_ter"] == "in"
    assert rep["opm"]["opm_n_ter"] == "out"
    assert rep["opm"]["n_ter_matches_opm"] is False
    msg = caplog.text
    assert "--membrane-nter out" in msg
    assert [r for r in caplog.records if r.levelno == logging.WARNING
            and "N-terminus" in r.message]


def test_f730_in_a_symmetric_bilayer_the_other_side_is_only_info(tmp_path,
                                                                 caplog):
    """Scientific review of F730: with both leaflets the same, turning the
    protein over is a 180 deg rotation of the whole box, so the WARNING would
    ask for a repack with no physical difference. It is the closed decision
    of F650 for 'the other way up' (review (8)), applied here too."""
    d = _system(tmp_path, opm_nter="out")
    caplog.set_level(logging.INFO, logger="molechestra")
    rep = _report(d, nter="in", nter_explicit=False, asymmetric=False)
    assert rep["opm"]["n_ter_matches_opm"] is False
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    said = [r.message for r in caplog.records if "N-terminus" in r.message]
    assert said and "180 deg rotation" in said[0]


def test_f730_no_warning_when_the_user_chose_the_side(tmp_path, caplog):
    """The console wins (PROJECT.md §2): an explicit choice is not nagged at,
    only recorded. Not even in an asymmetric bilayer."""
    d = _system(tmp_path, opm_nter="out")
    caplog.set_level(logging.INFO, logger="molechestra")
    rep = _report(d, nter="in", nter_explicit=True, asymmetric=True)
    assert rep["opm"]["n_ter_matches_opm"] is False
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING
                and "N-terminus" in r.message]
    assert "N-terminus" in caplog.text          # it is still said, as INFO


def test_f730_the_agreement_line_is_about_what_was_asked_for(tmp_path,
                                                             caplog):
    """Scientific review of F730: the line compares the REQUEST with OPM's
    topology, not the geometry that came out (which F650's own check judges,
    and which can say 'the other way up' at the same time)."""
    d = _system(tmp_path, opm_nter="in")
    caplog.set_level(logging.INFO, logger="molechestra")
    _report(d, nter="in", nter_explicit=True, asymmetric=False)
    said = [r.message for r in caplog.records if "N-terminus" in r.message]
    assert said and "asked for" in said[0]
    assert "the comparison with OPM, separately" in said[0]


def test_f730_no_warning_when_they_agree_or_opm_does_not_say(tmp_path,
                                                             caplog):
    d = _system(tmp_path, opm_nter="in")
    caplog.set_level(logging.INFO, logger="molechestra")
    rep = _report(d, nter="in", nter_explicit=False)
    assert rep["opm"]["n_ter_matches_opm"] is True
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    d2 = _system(tmp_path / "b", opm_nter=None)
    rep2 = _report(d2, nter="in", nter_explicit=False)
    assert rep2["opm"]["opm_n_ter"] is None
    assert rep2["opm"]["n_ter_matches_opm"] is None


def test_f730_a_preoriented_structure_gets_no_nter_advice(tmp_path, caplog):
    """Nobody chose a side: the structure came in the membrane frame
    (`--membrane-orient preoriented`), and F650's 'the other way up' check is
    what speaks there."""
    d = _system(tmp_path, opm_nter="out")
    caplog.set_level(logging.INFO, logger="molechestra")
    rep = _report(d, nter=None, nter_explicit=False)
    assert rep["opm"]["n_ter"] is None
    assert rep["opm"]["n_ter_matches_opm"] is None
    assert "--membrane-nter" not in caplog.text


def test_f730_methods_declares_the_side_that_was_used(tmp_path):
    from molechestra.methods import Data, _text
    for method, name in (("ppm3", "PPM 3.0"), ("memembed", "MEMEMBED")):
        st = {"version": 1, "stages": {"tleap": {
            "status": "done", "args": {}, "extra": {
                "membrane": True, "lipids": "POPC", "lipid_ff": "lipid21",
                "phosphorus_per_leaflet": [115, 115],
                "leaflet_separation": 38.4,
                "prmtop_box": [88.78, 88.78, 90.86], "preoriented": False,
                "orientation_method": method, "n_ter": "out",
                "water": "tip3p", "protein_ff": "ff14SB"}}}}
        text, _ = _text(Data(tmp_path, st, "en"), "en")
        joined = " ".join(text)
        assert name in joined
        assert "N-terminus option 'out'" in joined
        if method == "memembed":
            # scientific review of F730: AmberTools 26 orients with
            # pymemembed, not with the C++ binary (--classic_memembed)
            assert "pymemembed" in joined


# --------------------------------------------------------------------------- #
# helpers (the same synthetic system as F650/F652, trimmed)                    #
# --------------------------------------------------------------------------- #
def _line(serial, name, resname, chain, resseq, xyz, element, record="ATOM"):
    x, y, z = xyz
    return (f"{record:<6}{serial:5d} {name:<4} {resname:<3} {chain:1}"
            f"{resseq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
            f"          {element:>2}\n")


def _complex(path: Path):
    """Two short chains with hydrogens and a ligand, for the PPM3 deck."""
    rows = []
    s = 0
    for ch, off in (("A", 0.0), ("B", 9.0)):
        for i in range(8):
            for j, nm in enumerate(("N", "CA", "C", "H")):
                ang = np.radians(100 * i + 35 * j)
                p = (2.3 * np.cos(ang) + off, 2.3 * np.sin(ang),
                     1.5 * i + 0.4 * j)
                s += 1
                rows.append(_line(s, nm, "ALA", ch, i + 1, p, nm[0]))
    s += 1
    rows.append(_line(s, "C1", "LIG", "A", 99, (1, 1, 1), "C",
                      record="HETATM"))
    path.write_text("".join(rows) + "END\n", encoding="utf-8")
    return path


def _fake_ppm3_output(workdir: Path, inp: Path):
    """What PPM3 writes: its heavy ATOM records, unmoved (the rigid fit is
    then the identity), plus a DUM membrane atom."""
    rows = [ln + "\n" for ln in inp.read_text().splitlines()
            if ln.startswith("ATOM") and not ln[12:16].strip().startswith("H")]
    rows.append(_line(9000, "O", "DUM", " ", 900, (0, 0, 15.0), "O",
                      record="HETATM"))
    (workdir / "ppm3inout.pdb").write_text("".join(rows))
    (workdir / "ppm3.log").write_text(
        "ppm3in.pdb emin=   -36.0 thickn= 25.8+- 1.0 tilt=     8.+-    6.\n")


def _system(tmp_path, *, opm_nter: str | None):
    """full.pdb -> complex_tleap.pdb -> bilayer.pdb and an OPM file in the
    same orientation (so only the N-terminus side is under test)."""
    d = Path(tmp_path)
    d.mkdir(parents=True, exist_ok=True)
    full, cplx, packed, opm = [], [], [], []
    s = 0
    for i in range(20):
        for j, nm in enumerate(("N", "CA", "C")):
            ang = np.radians(100 * i + 30 * j)
            x = (2.3 * np.cos(ang), 2.3 * np.sin(ang), 1.5 * i + 0.5 * j - 15)
            s += 1
            full.append(_line(s, nm, "ALA", "A", 101 + i, x, nm[0]))
            cplx.append(_line(s, nm, "ALA", "A", 1 + i, x, nm[0]))
            packed.append(_line(s, nm, "ALA", "A", 1 + i, x, nm[0]))
            opm.append(_line(s, nm, "ALA", "A", 101 + i, x, nm[0]))
    r = 0
    for z in (-19.0, 19.0):
        for k in range(9):
            r += 1
            packed.append(_line(1000 + r, "P", "PC", " ", 200 + r,
                                (30 + 8 * (k % 3), 30 + 8 * (k // 3), z), "P"))
    head = ("HEADER    MEMBRANE PROTEIN                        "
            "01-JAN-00   1ABC              \n")
    (d / "full.pdb").write_text(head + "".join(full) + "END\n")
    (d / "complex_tleap.pdb").write_text("".join(cplx) + "END\n")
    (d / "bilayer.pdb").write_text("".join(packed) + "END\n")
    remark = "REMARK      1/2 of bilayer thickness:   15.0\n"
    if opm_nter:
        remark += f"REMARK OPM {opm_nter} 2 15.0\n"
    (d / "opm_1abc.pdb").write_text(
        remark + "".join(opm)
        + _line(9999, "N", "DUM", " ", 999, (0, 0, -15.0), "N",
                record="HETATM") + "END\n")
    return d


def _report(d: Path, *, nter, nter_explicit, asymmetric=False):
    return mo.orientation_report(
        work=d, complex_pdb=d / "complex_tleap.pdb",
        packed_pdb=d / "bilayer.pdb", deposited_pdb=d / "full.pdb",
        input_copy=None, spec=None, asymmetric=asymmetric,
        lipid_resnames=LIPIDS, nter=nter, nter_explicit=nter_explicit)
