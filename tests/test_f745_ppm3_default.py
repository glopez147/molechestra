"""F745-F749: PPM3 becomes the default orientation of `--membrane`.

F745  benchmark (tools/bench_orient/): PPM3 within 5 deg of OPM in 30/33
      transmembrane entries, pymemembed (the old default) in 11/33. Default
      changed to `ppm3`; `memembed` stays as an option. A system already
      built with MEMEMBED keeps it when a stage is re-run (state.json says
      what was USED, the F99 pattern), instead of silently changing method.
F746  with MEMEMBED (no --barrel) beta barrels came out 39-82 deg from OPM:
      if MEMEMBED is chosen and OPM classifies the entry as a beta barrel,
      molechestra warns.
F747  packmol-memgen does not seed pymemembed's GA: said when MEMEMBED is
      used (log and methods); since the fix molechestra seeds it itself
      (tests/test_f747_memembed_seed.py).
F748  PPM3's placement depends on the starting orientation in a minority of
      entries: declared in methods.
F749  the side of the N-terminus: OPM's API (`topology_show_in`) when the
      entry is in OPM; in an asymmetric bilayer, a WARNING whenever the side
      could not be verified. The default `--membrane-nter in` is never
      changed by what OPM says.
F760  the preflight of `tleap` never checked PPM3 (`immers`) for
      `--membrane-orient ppm3`; with it as the default it has to.

No test touches the network: OPM's API is injected (and blocked by default
in conftest.py).
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from molechestra import cli, pipeline
from molechestra.state import State

np = pytest.importorskip("numpy")

from molechestra import membrane_orient as mo  # noqa: E402
from molechestra.errors import PreflightError  # noqa: E402

LIPIDS = frozenset({"PC", "PA", "OL"})


# --------------------------------------------------------------------------- #
# F745: the default                                                            #
# --------------------------------------------------------------------------- #
def test_f745_default_orientation_is_ppm3():
    from molechestra.defaults import DEFAULTS
    assert DEFAULTS["membrane_orient"].value == "ppm3"
    assert "F745" in DEFAULTS["membrane_orient"].source
    a = SimpleNamespace(membrane_orient=None, membrane_preoriented=False)
    assert mo.orientation_method(a) == "ppm3"
    # --membrane-preoriented keeps meaning `preoriented`
    a = SimpleNamespace(membrane_orient=None, membrane_preoriented=True)
    assert mo.orientation_method(a) == "preoriented"
    # memembed is still an option
    a = SimpleNamespace(membrane_orient="memembed", membrane_preoriented=False)
    assert mo.orientation_method(a) == "memembed"


def test_f745_cli_help_names_the_registry_default():
    from molechestra.config import parser_actions
    act = parser_actions()["membrane_orient"]
    assert act.default is None           # resolved by the chain, not argparse
    assert set(act.choices) == {"memembed", "ppm3", "preoriented"}
    assert "default ppm3" in act.help
    assert "'memembed' (default" not in act.help


def _old_membrane_state(work: Path, extra: dict, args: dict | None = None):
    work.mkdir(parents=True, exist_ok=True)
    st = State(work)
    st.data["stages"]["tleap"] = {
        "status": "done", "seq": 1, "outputs": {},
        "args": {"membrane": "POPC", "membrane_orient": None,
                 **(args or {})},
        "extra": {"membrane": True, **extra}}
    return st


@pytest.mark.parametrize("extra,want", [
    # built after F652 with the old default: orientation_method recorded
    ({"orientation_method": "memembed", "preoriented": False}, "memembed"),
    # built before F652 (2026-12-10): only `preoriented` was recorded, and
    # the only other method then was MEMEMBED
    ({"preoriented": False}, "memembed"),
    ({"preoriented": True}, "preoriented"),
    # a system built with the new default inherits it too
    ({"orientation_method": "ppm3", "preoriented": False}, "ppm3"),
])
def test_f745_a_built_system_keeps_the_method_it_was_oriented_with(
        tmp_path, extra, want, caplog):
    st = _old_membrane_state(tmp_path / "sys", extra)
    args = cli.build_parser().parse_args(["tleap", "-o", str(tmp_path / "sys")])
    ctx = SimpleNamespace(state=st, args=args, work=tmp_path / "sys")
    caplog.set_level(logging.INFO, logger="molechestra")
    pipeline.inherit_args(ctx, ["tleap"], who="tleap")
    assert args.membrane == "POPC"
    assert args.membrane_orient == want
    if want == "memembed":
        warned = [r.message for r in caplog.records
                  if r.levelno == logging.WARNING
                  and "memembed" in r.message.lower()]
        assert warned and "--membrane-orient ppm3" in warned[0]


def test_f745_the_console_still_wins_over_the_recorded_method(tmp_path):
    st = _old_membrane_state(tmp_path / "sys",
                             {"orientation_method": "memembed"})
    args = cli.build_parser().parse_args(
        ["tleap", "-o", str(tmp_path / "sys"), "--membrane-orient", "ppm3"])
    ctx = SimpleNamespace(state=st, args=args, work=tmp_path / "sys")
    pipeline.inherit_args(ctx, ["tleap"], who="tleap")
    assert args.membrane_orient == "ppm3"


def test_f745_preoriented_asked_today_is_not_overridden(tmp_path):
    """`--membrane-preoriented` on the console means `preoriented`: the
    recorded MEMEMBED must not turn it into 'explicit method wins'."""
    st = _old_membrane_state(tmp_path / "sys",
                             {"orientation_method": "memembed"})
    args = cli.build_parser().parse_args(
        ["tleap", "-o", str(tmp_path / "sys"), "--membrane-preoriented"])
    ctx = SimpleNamespace(state=st, args=args, work=tmp_path / "sys")
    pipeline.inherit_args(ctx, ["tleap"], who="tleap")
    assert mo.orientation_method(args) == "preoriented"


def test_f745_a_water_box_inherits_no_method(tmp_path):
    work = tmp_path / "sys"
    work.mkdir()
    st = State(work)
    st.data["stages"]["tleap"] = {"status": "done", "seq": 1, "outputs": {},
                                  "args": {"membrane": None},
                                  "extra": {"water": "tip3p"}}
    args = cli.build_parser().parse_args(["tleap", "-o", str(work)])
    pipeline.inherit_args(SimpleNamespace(state=st, args=args, work=work),
                          ["tleap"], who="tleap")
    assert args.membrane_orient is None


def test_f745_the_inherited_method_is_not_a_change_under_skip_existing(
        tmp_path):
    """Stored raw (None) with the old default; what was USED is in the
    stage's extra. Inheriting `memembed` must not repack the bilayer, and
    asking for ppm3 must."""
    st = _old_membrane_state(tmp_path / "sys",
                             {"orientation_method": "memembed"})
    same = SimpleNamespace(membrane="POPC", membrane_orient="memembed")
    ok, why = st.args_unchanged("tleap", same)
    assert ok, why
    other = SimpleNamespace(membrane="POPC", membrane_orient="ppm3")
    ok, why = st.args_unchanged("tleap", other)
    assert not ok and "membrane_orient" in why


@pytest.mark.parametrize("extra,used", [
    ({"preoriented": False}, "memembed"),
    ({"preoriented": True}, "preoriented"),
])
def test_f745_a_pre_f652_state_without_the_key_is_not_a_change(
        tmp_path, extra, used):
    """Scientific review (B1): a state.json from before F652 has no
    `membrane_orient` key at all in `stages.tleap.args`; the inherited
    method must still compare as unchanged (else --skip-existing repacks,
    and with the unseeded MEMEMBED, F747, into another system)."""
    work = tmp_path / "sys"
    work.mkdir()
    st = State(work)
    st.data["stages"]["tleap"] = {
        "status": "done", "seq": 1, "outputs": {},
        "args": {"membrane": "POPC"},
        "extra": {"membrane": True, **extra}}
    args = cli.build_parser().parse_args(["tleap", "-o", str(work)])
    pipeline.inherit_args(SimpleNamespace(state=st, args=args, work=work),
                          ["tleap"], who="tleap")
    assert args.membrane_orient == used
    ok, why = st.args_unchanged("tleap", args)
    assert ok, why
    args.membrane_orient = "ppm3" if used != "ppm3" else "memembed"
    ok, why = st.args_unchanged("tleap", args)
    assert not ok and "membrane_orient" in why


# --------------------------------------------------------------------------- #
# F760: PPM3 is checked before packing                                         #
# --------------------------------------------------------------------------- #
def test_f760_ppm3_missing_stops_the_preflight(monkeypatch):
    monkeypatch.setattr(mo, "ppm3_binary", lambda: None)
    a = SimpleNamespace(membrane="POPC", membrane_orient=None,
                        membrane_preoriented=False)
    with pytest.raises(PreflightError, match="immers"):
        mo.check_ppm3_available(a)
    # nothing to check when PPM3 is not the method
    for orient in ("memembed", "preoriented"):
        mo.check_ppm3_available(SimpleNamespace(
            membrane="POPC", membrane_orient=orient,
            membrane_preoriented=False))
    mo.check_ppm3_available(SimpleNamespace(membrane=None))


class _PPM3Checked(Exception):
    """Raised by the stand-in for check_ppm3_available: proof it was called."""


def _preflight_reaching_ppm3(monkeypatch):
    """`preflight.for_stage` with the environment, the binaries and the
    membrane option checks made no-ops, and `check_ppm3_available` replaced
    by one that raises `_PPM3Checked`."""
    from molechestra import membrane, preflight
    monkeypatch.setattr(preflight, "check_env", lambda **k: None)
    monkeypatch.setattr(preflight, "check_binaries", lambda b: None)
    monkeypatch.setattr(preflight, "check_modules", lambda m: None)
    monkeypatch.setattr(preflight, "check_amber", lambda: None)
    monkeypatch.setattr(membrane, "check_options", lambda a: None)

    def ppm3_checked(a):
        raise _PPM3Checked(a.membrane_orient)
    monkeypatch.setattr(mo, "check_ppm3_available", ppm3_checked)
    return preflight


def test_f760_the_tleap_preflight_calls_it(monkeypatch):
    """F912: by behaviour, not by reading the source. The old version asserted
    `"check_ppm3_available(" in inspect.getsource(preflight.for_stage)`, which
    re-reads the file from disk (linecache) and so fails when `preflight.py` is
    edited while the suite runs."""
    preflight = _preflight_reaching_ppm3(monkeypatch)
    a = SimpleNamespace(membrane="POPC", membrane_orient="ppm3",
                        membrane_preoriented=False, hmr=False)
    with pytest.raises(_PPM3Checked, match="ppm3"):
        preflight.for_stage("tleap", args=a)


def test_f760_the_tleap_preflight_without_membrane_does_not_call_it(
        monkeypatch):
    preflight = _preflight_reaching_ppm3(monkeypatch)
    preflight.for_stage("tleap", args=SimpleNamespace(membrane=None,
                                                      hmr=False))


# --------------------------------------------------------------------------- #
# F747: MEMEMBED is a stochastic search, said out loud. Since the fix molechestra  #
# seeds it (tests/test_f747_memembed_seed.py, which also replaces the old     #
# test_f747_memembed_says_it_is_not_reproducible).                            #
# --------------------------------------------------------------------------- #


def test_f747_tleap_logs_the_notice(tmp_path, monkeypatch):
    """F925: by running the stage (faked), not by reading its source."""
    from tleap_stage_harness import run_membrane

    from molechestra import membrane_orient as mo
    notice = mo.method_notice("memembed")
    run = run_membrane(tmp_path / "m", monkeypatch, membrane_orient="memembed")
    assert any(notice in m for m in run.log)
    run = run_membrane(tmp_path / "p", monkeypatch, membrane_orient="ppm3")
    assert not any("stochastic search" in m for m in run.log)


# --------------------------------------------------------------------------- #
# F748 / F747 in methods                                                       #
# --------------------------------------------------------------------------- #
def _methods(tmp_path, method, **more):
    from molechestra.methods import Data, _text
    st = {"version": 1, "stages": {"tleap": {
        "status": "done", "args": {}, "extra": {
            "membrane": True, "lipids": "POPC", "lipid_ff": "lipid21",
            "phosphorus_per_leaflet": [115, 115], "leaflet_separation": 38.4,
            "prmtop_box": [88.78, 88.78, 90.86], "preoriented": False,
            "orientation_method": method, "n_ter": "in", "water": "tip3p",
            "protein_ff": "ff14SB", **more}}}}
    out = {}
    for lang in ("en", "es"):
        text, _ = _text(Data(tmp_path, st, lang), lang)
        out[lang] = " ".join(text)
    return out


def test_f748_methods_declares_the_start_dependence_of_ppm3(tmp_path):
    t = _methods(tmp_path, "ppm3")
    assert "starting orientation" in t["en"]
    assert "orientacion de partida" in t["es"]
    # the guard is the comparison with OPM (F650), named
    assert "OPM" in t["en"] and "OPM" in t["es"]


def test_f747_methods_declares_memembed_unseeded(tmp_path):
    t = _methods(tmp_path, "memembed")
    assert "not seeded" in t["en"]
    assert "no siembra" in t["es"]
    assert "starting orientation" not in t["en"]


# --------------------------------------------------------------------------- #
# F749: OPM's API gives the side                                               #
# --------------------------------------------------------------------------- #
def _api_json(pdbid="1abc", show_in=False, subunit="A", classtype=1):
    return json.dumps({"objects": [
        {"pdbid": "1abcd", "topology_show_in": not show_in,
         "topology_subunit": "Z", "classtype_id": 1},
        {"pdbid": pdbid, "topology_show_in": show_in,
         "topology_subunit": subunit, "classtype_id": classtype,
         "membrane_name_cache": "Eykaryo. plasma"}]}).encode()


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _opener(payload: bytes, calls: list | None = None):
    def urlopen(url, timeout=None):
        if calls is not None:
            calls.append(url)
        if "primary_structures" not in url:
            raise AssertionError(f"unexpected download {url}")
        return _Resp(payload)
    return urlopen


@pytest.mark.parametrize("show_in,want", [(True, "in"), (False, "out")])
def test_f749_opm_api_topology_gives_the_side(tmp_path, show_in, want):
    calls = []
    topo = mo.opm_api_topology("1ABC", tmp_path,
                               urlopen=_opener(_api_json(show_in=show_in),
                                               calls))
    assert topo["side"] == want
    assert topo["subunit"] == "A"
    assert topo["classtype_id"] == 1
    assert "search=1abc" in calls[0]
    # cached in the work dir: a second call does not go out again
    again = mo.opm_api_topology("1ABC", tmp_path, urlopen=_opener(b"", calls))
    assert again["side"] == want and len(calls) == 1


def test_f749_opm_api_without_the_entry_or_unreachable_is_none(tmp_path):
    empty = json.dumps({"objects": []}).encode()
    assert mo.opm_api_topology("1ABC", tmp_path / "a",
                               urlopen=_opener(empty)) is None

    def down(url, timeout=None):
        import urllib.error
        raise urllib.error.URLError("no route")
    assert mo.opm_api_topology("1ABC", tmp_path / "b", urlopen=down) is None


def test_f749_api_side_is_compared_when_the_file_has_no_remark(tmp_path,
                                                               caplog):
    d = _system(tmp_path)
    caplog.set_level(logging.INFO, logger="molechestra")
    rep = _report(d, nter="in", asymmetric=True,
                  urlopen=_opener(_api_json(show_in=False)))
    o = rep["opm"]
    assert o["opm_n_ter"] == "out"
    assert o["opm_n_ter_source"] == "OPM API topology_show_in"
    assert o["opm_topology_subunit"] == "A"
    assert o["n_ter_matches_opm"] is False
    assert [r for r in caplog.records if r.levelno == logging.WARNING
            and "--membrane-nter out" in r.message]


def test_f749_the_default_side_is_not_changed_by_opm(tmp_path):
    """Decision (F749): OPM's side is advice. The report never changes
    what was built, and `nter_side` with no flag is still `in`."""
    d = _system(tmp_path)
    rep = _report(d, nter="in", asymmetric=True,
                  urlopen=_opener(_api_json(show_in=False)))
    assert rep["opm"]["n_ter"] == "in"
    assert mo.nter_side(SimpleNamespace(membrane_nter=None)) == "in"


def test_f749_topology_of_another_chain_does_not_judge_the_flag(tmp_path,
                                                                caplog):
    """`--n_ter` acts on the first residue of the structure; OPM's topology
    is that of `topology_subunit`. In the benchmark (F745) 7QBA, 7XZ5 and 6WUH
    have another chain first and its N-terminus on the OTHER side, so the
    flag is not compared against a different chain."""
    d = _system(tmp_path)
    caplog.set_level(logging.INFO, logger="molechestra")
    rep = _report(d, nter="in", asymmetric=True,
                  urlopen=_opener(_api_json(show_in=False, subunit="D")))
    o = rep["opm"]
    assert o["opm_n_ter"] == "out" and o["opm_topology_subunit"] == "D"
    assert o["n_ter_matches_opm"] is None
    assert "chain D" in caplog.text or "subunit D" in caplog.text
    assert not [r for r in caplog.records if r.levelno == logging.WARNING
                and "--membrane-nter out" in r.message]


@pytest.mark.parametrize("spec", ["off", None])
def test_f749_asymmetric_bilayer_warns_when_the_side_is_unverified(
        tmp_path, caplog, spec):
    """Not compared with OPM (--membrane-opm off, or an input without a PDB
    ID): in an asymmetric bilayer which face looks at which leaflet was not
    verified, and molechestra says so."""
    d = _system(tmp_path, header=spec is not None)
    caplog.set_level(logging.INFO, logger="molechestra")
    rep = _report(d, nter="in", asymmetric=True, spec=spec)
    assert rep["opm"]["side_verified"] is False
    warned = [r.message for r in caplog.records
              if r.levelno == logging.WARNING and "NOT verified" in r.message]
    assert warned and "--membrane-nter" in warned[0]


def test_f749_symmetric_bilayer_does_not_warn_about_the_side(tmp_path,
                                                             caplog):
    d = _system(tmp_path)
    caplog.set_level(logging.INFO, logger="molechestra")
    rep = _report(d, nter="in", asymmetric=False, spec="off")
    assert rep["opm"]["side_verified"] is False
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING
                and "NOT verified" in r.message]


def test_f749_compared_with_opm_counts_as_verified(tmp_path, caplog):
    """The geometric comparison (F650: 'the other way up') verifies the
    side against OPM's frame, where `in` is at -z (33/33 benchmark entries:
    the N-terminus of OPM's topology subunit lies on the side the API
    declares)."""
    d = _system(tmp_path)
    caplog.set_level(logging.INFO, logger="molechestra")
    rep = _report(d, nter="in", asymmetric=True,
                  urlopen=_opener(_api_json(show_in=True)))
    assert rep["opm"]["status"] == "compared"
    assert rep["opm"]["side_verified"] is True
    assert "NOT verified" not in caplog.text


# --------------------------------------------------------------------------- #
# F746: MEMEMBED chosen for a beta barrel                                      #
# --------------------------------------------------------------------------- #
def test_f746_beta_barrel_is_not_left_with_memembed_alpha_potential(
        tmp_path, caplog):
    d = _system(tmp_path)
    caplog.set_level(logging.INFO, logger="molechestra")
    rep = _report(d, nter="in", method="memembed",
                  urlopen=_opener(_api_json(classtype=2)))
    assert rep["opm"]["opm_classtype_id"] == 2
    warned = [r.message for r in caplog.records
              if r.levelno == logging.WARNING and "barrel" in r.message]
    assert warned and "F746" in warned[0] and "ppm3" in warned[0]


def test_f746_no_barrel_warning_with_ppm3_or_alpha(tmp_path, caplog):
    d = _system(tmp_path)
    caplog.set_level(logging.INFO, logger="molechestra")
    _report(d, nter="in", method="ppm3",
            urlopen=_opener(_api_json(classtype=2)))
    _report(_system(tmp_path / "b"), nter="in", method="memembed",
            urlopen=_opener(_api_json(classtype=1)))
    assert "barrel" not in caplog.text


# --------------------------------------------------------------------------- #
# helpers (the synthetic system of test_f730, without the REMARK)             #
# --------------------------------------------------------------------------- #
def _line(serial, name, resname, chain, resseq, xyz, element, record="ATOM"):
    x, y, z = xyz
    return (f"{record:<6}{serial:5d} {name:<4} {resname:<3} {chain:1}"
            f"{resseq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
            f"          {element:>2}\n")


def _system(tmp_path, *, header: bool = True):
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
            "01-JAN-00   1ABC              \n") if header else ""
    (d / "full.pdb").write_text(head + "".join(full) + "END\n")
    (d / "complex_tleap.pdb").write_text("".join(cplx) + "END\n")
    (d / "bilayer.pdb").write_text("".join(packed) + "END\n")
    (d / "opm_1abc.pdb").write_text(
        "REMARK      1/2 of bilayer thickness:   15.0\n" + "".join(opm)
        + _line(9999, "N", "DUM", " ", 999, (0, 0, -15.0), "N",
                record="HETATM") + "END\n")
    return d


def _report(d: Path, *, nter, asymmetric=False, spec=None, urlopen=None,
            method="ppm3"):
    return mo.orientation_report(
        work=d, complex_pdb=d / "complex_tleap.pdb",
        packed_pdb=d / "bilayer.pdb", deposited_pdb=d / "full.pdb",
        input_copy=None, spec=spec, asymmetric=asymmetric,
        lipid_resnames=LIPIDS, nter=nter, nter_explicit=False,
        method=method, urlopen=urlopen)


def test_f749_methods_says_an_unverified_side_in_an_asymmetric_bilayer(
        tmp_path):
    unverified = {"asymmetric": True, "lipids": "POPC//POPE",
                  "orientation_check": {"opm": {"status": "off",
                                                "side_verified": False}}}
    t = _methods(tmp_path, "ppm3", **unverified)
    assert "not verified against OPM's topology" in t["en"]
    assert "no se verifico contra la topologia de OPM" in t["es"]
    verified = dict(unverified, orientation_check={
        "opm": {"status": "compared", "side_verified": True}})
    t = _methods(tmp_path, "ppm3", **verified)
    assert "not verified" not in t["en"]
    # a symmetric bilayer: the side makes no difference, nothing said
    t = _methods(tmp_path, "ppm3", orientation_check={
        "opm": {"status": "off", "side_verified": False}})
    assert "not verified" not in t["en"]


def test_f749_a_near_perpendicular_placement_does_not_verify_the_side(
        tmp_path, caplog, monkeypatch):
    """Scientific review (R1): with the normals 80-100 deg apart 'which way
    up' is hardly defined (F650), so the geometric comparison does not
    verify the side; only the topology comparison can."""
    d = _system(tmp_path)
    real = mo.compare_with_opm

    def tilted(*a, **k):
        res = real(*a, **k)
        res["normal_angle_deg"] = res["tilt_deg"] = 85.0
        return res
    monkeypatch.setattr(mo, "compare_with_opm", tilted)
    caplog.set_level(logging.INFO, logger="molechestra")
    rep = _report(d, nter="in", asymmetric=True, spec=None)
    assert rep["opm"]["status"] == "compared"
    assert rep["opm"]["side_verified"] is False
    assert [r for r in caplog.records if r.levelno == logging.WARNING
            and "NOT verified" in r.message]
