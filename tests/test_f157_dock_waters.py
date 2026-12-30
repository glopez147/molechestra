"""F157: the --keep-waters waters and the docking receptor (--dock-waters).

Project decision (2026-11-18): by default the kept waters are NOT included
in the docking receptor (the ligand may displace them, F58), but it must be
possible to ask for them: all of them (`all`) or only those that coordinate
a non-bonded metal ion (`metal`).

The `*_f188` tests belong to finding F188: `_waters_with_h` (then
`_aguas_con_h`) counted the atoms returned by `obabel -h` but did not look
at WHERE they ended up.
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from molechestra import pipeline
from molechestra import pdbio
from molechestra.errors import PreflightError, StageError

#: minimal protein with one polar H (recprep requires H; F110)
_PROT = (
    "ATOM      1  N   GLY A   1      20.000   0.000   0.000  1.00  0.00           N\n"
    "ATOM      2  H   GLY A   1      20.500   0.800   0.000  1.00  0.00           H\n"
    "ATOM      3  CA  GLY A   1      21.450   0.000   0.000  1.00  0.00           C\n"
    "END\n")

#: the Zn water of 1CA2 was at 2.087 A (PROJECT §12.16, control A); the
#: other one, far from any metal
_ZN = (0.0, 0.0, 0.0)
_ZN_WATER = (2.087, 0.0, 0.0)
_FAR_WATER = (8.0, 0.0, 0.0)


def _water(i, xyz):
    return pdbio.format_atom(pdbio.Atom("ATOM", i, "O", "WAT", "W", 8000 + i,
                                        *xyz, "O"), serial=i)


def _ctx(tmp_path, *, keep_waters="site", dock_waters=None, ions=True,
         metal_water="h2o", ph=None):
    """F191: `metal_water` starts at "h2o" and NOT at the CLI default
    ("auto") because almost all of these tests are about the GEOMETRY of the H
    (F188), not the protonation state; with "auto" a terminal first-shell
    water aborts, which is exactly what the `*_f191` tests check."""
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State
    work = tmp_path / "w"
    work.mkdir(parents=True)
    args = SimpleNamespace(protein_h=None, no_cofactor=True,
                           cofactor_resname=None, ph=ph,
                           keep_waters=keep_waters, dock_waters=dock_waters,
                           metal_water=metal_water)
    ctx = Ctx(args=args, paths=Paths(work), state=State(work), work=work)
    p = ctx.paths
    p.protein_amber_H.write_text(_PROT, encoding="utf-8")
    p.cof_chains_json().write_text("[]", encoding="utf-8")
    p.waters_pdb.write_text(
        _water(1, _ZN_WATER) + "\nTER\n" + _water(2, _FAR_WATER) + "\nTER\nEND\n",
        encoding="utf-8")
    if ions:
        p.ions_pdb.write_text(pdbio.format_atom(pdbio.Atom(
            "HETATM", 1, "ZN", "ZN", "A", 262, *_ZN, "ZN"), serial=1)
            + "\nEND\n", encoding="utf-8")
    return ctx


def _fake_obabel(calls):
    """Mimics obabel: `-xr` types as AutoDock (O -> OA, H bonded to O/N -> HD,
    the rest by element).

    Since F188 the receptor waters do NOT go through `obabel -h` (molechestra
    builds their 2 H with `water.hydrogens`), so any other call blows up the
    test on purpose."""
    def run(cmd, **kw):
        calls.append(list(cmd))
        src, dst = Path(cmd[1]), Path(cmd[3])
        ats = list(pdbio.iter_atoms(src))
        if "-xr" in cmd:
            ad_type = {"O": "OA", "N": "N", "C": "C", "H": "HD", "ZN": "Zn"}
            out = [pdbio.format_atom(a, serial=i)[:66]
                   + f"    +0.000 {ad_type.get(a.element.upper(), a.element)}"
                   for i, a in enumerate(ats, start=1)]
            dst.write_text("\n".join(out) + "\n", encoding="utf-8")
        else:
            raise AssertionError(f"unexpected obabel call: {cmd}")
    return run


def _waters_in(path):
    return [a for a in pdbio.iter_atoms(path) if a.resname == "WAT"]


def _run_recprep(tmp_path, monkeypatch, **kw):
    from molechestra import s04_recprep
    ctx = _ctx(tmp_path, **kw)
    calls = []
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel(calls))
    s04_recprep.recprep(ctx)
    return ctx, calls


def test_f157_default_has_no_waters_in_the_receptor(tmp_path, monkeypatch):
    ctx, calls = _run_recprep(tmp_path, monkeypatch)
    assert _waters_in(ctx.paths.receptor_combined) == []
    assert not ctx.paths.dock_waters_h.exists()
    extra = ctx.state.data["stages"]["recprep"]["extra"]
    assert extra["dock_waters"] == "none" and extra["n_dock_waters"] == 0


def test_f157_all_includes_the_waters_with_h_in_the_receptor(tmp_path, monkeypatch):
    ctx, calls = _run_recprep(tmp_path, monkeypatch, dock_waters="all")
    wat = _waters_in(ctx.paths.receptor_combined)
    assert sorted(a.element for a in wat) == ["H"] * 4 + ["O"] * 2
    assert all(a.record == "HETATM" for a in wat)
    # the PDBQT: water O as acceptor (OA) with its polar H (HD) -> Vina sees
    # it as donor/acceptor
    ad_types = [l.split()[-1] for l in
             ctx.paths.receptor_pdbqt.read_text().splitlines()
             if " WAT " in l]
    assert sorted(ad_types) == ["HD"] * 4 + ["OA"] * 2
    extra = ctx.state.data["stages"]["recprep"]["extra"]
    assert extra["dock_waters"] == "all" and extra["n_dock_waters"] == 2
    inputs = ctx.state.data["stages"]["recprep"]["inputs"]
    assert ctx.paths.waters_pdb.name in inputs


def test_f157_metal_only_the_ion_water(tmp_path, monkeypatch):
    ctx, _ = _run_recprep(tmp_path, monkeypatch, dock_waters="metal")
    o = [a for a in _waters_in(ctx.paths.receptor_combined) if a.element == "O"]
    assert len(o) == 1 and abs(o[0].x - _ZN_WATER[0]) < 1e-3
    assert ctx.state.data["stages"]["recprep"]["extra"]["n_dock_waters"] == 1


def test_f157_metal_uses_the_first_shell_cutoff_of_f114():
    """The "metal water" criterion is the same one that decides who
    coordinates a non-bonded ion in protonate (F114): there is no new
    threshold. Since the Harding 2006 citation the cutoff is per metal
    (`generic_cutoff`)."""
    from molechestra import metalsites as ms
    from molechestra.s04_recprep import _ion_waters
    zn = pdbio.Atom("HETATM", 1, "ZN", "ZN", "A", 1, 0, 0, 0, "ZN")
    cl = pdbio.Atom("HETATM", 2, "CL", "CL", "A", 2, 50, 0, 0, "CL")
    cutoff = ms.generic_cutoff("ZN")["O"]
    inside = pdbio.Atom("ATOM", 1, "O", "WAT", "W", 1, cutoff - 0.01, 0, 0, "O")
    outside = pdbio.Atom("ATOM", 2, "O", "WAT", "W", 2, cutoff + 0.01, 0, 0, "O")
    next_to_cl = pdbio.Atom("ATOM", 3, "O", "WAT", "W", 3, 51.0, 0, 0, "O")
    chosen = _ion_waters([inside, outside, next_to_cl], [zn, cl])
    assert chosen == [inside]          # an anion does not "coordinate" a water


def test_f157_metal_without_unbonded_ions_adds_none(tmp_path,
                                                          monkeypatch, caplog):
    ctx, calls = _run_recprep(tmp_path, monkeypatch, dock_waters="metal",
                            ions=False)
    assert _waters_in(ctx.paths.receptor_combined) == []
    assert "none of the" in caplog.text
    assert not ctx.paths.dock_waters_h.exists()


def test_f157_site_and_metal_combined(tmp_path, monkeypatch, caplog):
    """--keep-waters site (separate) + --dock-waters metal (recprep): only
    the water that is inside the site AND coordinates an ion is included. The
    site water far from the Zn is not, and the one coordinating another Zn
    outside the site never reached waters_xtal.pdb. The included ones are
    renumbered (chain W, 1..n) and the mapping goes to the log."""
    import logging

    from molechestra import metalsites as ms
    from molechestra import s04_recprep
    from molechestra.s01_separate import keep_crystal_waters
    cutoff = ms.generic_cutoff("ZN")["O"]
    radius = 5.0
    far_zn = (18.0, 0.0, 0.0)
    in_site_near_zn = _ZN_WATER                       # 2.087 A from the Zn
    in_site_no_metal = (4.5, 0.0, 0.0)
    near_zn_outside_site = (far_zn[0] + 2.087, 0.0, 0.0)
    assert cutoff < in_site_no_metal[0] <= radius      # test premises
    assert near_zn_outside_site[0] > radius

    ctx = _ctx(tmp_path, dock_waters="metal")
    ctx.args.water_radius = radius
    full = [pdbio.Atom("ATOM", 1, "CA", "GLY", "A", 1, 21.45, 0, 0, "C")]
    for i, xyz in enumerate((in_site_near_zn, in_site_no_metal,
                             near_zn_outside_site), start=2):
        full.append(pdbio.Atom("HETATM", i, "O", "HOH", "A", 300 + i, *xyz,
                               "O"))
    pdbio.write_pdb(ctx.paths.full_pdb, full)
    assert keep_crystal_waters(ctx, center=list(_ZN)) == 2
    ctx.paths.ions_pdb.write_text("\n".join(
        pdbio.format_atom(pdbio.Atom("HETATM", i, "ZN", "ZN", "A", 261 + i,
                                     *xyz, "ZN"), serial=i)
        for i, xyz in enumerate((_ZN, far_zn), start=1)) + "\nEND\n",
        encoding="utf-8")

    calls = []
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel(calls))
    with caplog.at_level(logging.INFO, logger="molechestra"):
        s04_recprep.recprep(ctx)
    wat = _waters_in(ctx.paths.receptor_combined)
    o = [a for a in wat if a.element == "O"]
    assert len(o) == 1 and abs(o[0].x - in_site_near_zn[0]) < 1e-3
    assert {(a.chain, a.resseq) for a in wat} == {("W", 1)}
    assert ctx.state.data["stages"]["recprep"]["extra"]["n_dock_waters"] == 1
    # separate numbers them 8001.. (the site + Zn water is 8001)
    assert "W:WAT8001->W:WAT1" in caplog.text
    assert "hard obstacle for Vina" in caplog.text


def test_f157_without_keep_waters_aborts(tmp_path, monkeypatch):
    from molechestra import s04_recprep
    for i, kw in enumerate(("none", None)):
        ctx = _ctx(tmp_path / f"k{i}", keep_waters=kw, dock_waters="all")
        calls = []
        monkeypatch.setattr(s04_recprep, "run", _fake_obabel(calls))
        with pytest.raises(PreflightError, match="--keep-waters"):
            s04_recprep.recprep(ctx)
        assert calls == []                       # before running obabel


def test_f157_early_check_without_keep_waters():
    from molechestra.s04_recprep import check_dock_waters
    ctx = SimpleNamespace(args=SimpleNamespace(keep_waters=None,
                                               dock_waters="metal"))
    with pytest.raises(PreflightError, match="--keep-waters site"):
        check_dock_waters(ctx)
    for kw, dw in (("site", "metal"), ("all", "all"), (None, None),
                   (None, "none")):
        check_dock_waters(SimpleNamespace(args=SimpleNamespace(
            keep_waters=kw, dock_waters=dw)))


def test_f157_all_without_keep_waters_aborts_before_separate(tmp_path,
                                                           monkeypatch):
    """`all` must not spend separate and protonate only to abort in recprep."""
    from molechestra import cli
    ran = []
    monkeypatch.setattr(pipeline, "run_stage",
                        lambda stage, ctx: ran.append(stage))
    rc = cli.main(["all", "-o", str(tmp_path / "w"), "--structure", "x.pdb",
                   "--smiles", "CCO", "--dock-waters", "all"])
    assert rc != 0 and ran == []


def test_f157_changing_dock_waters_invalidates_the_skip(tmp_path):
    from molechestra.state import State
    st = State(tmp_path)
    for stage_name in ("recprep", "dock"):
        st.record(stage_name, args=SimpleNamespace(dock_waters=None))
        unchanged, reason = st.args_unchanged(
            stage_name, SimpleNamespace(dock_waters="all"))
        assert not unchanged and "dock_waters" in reason
        # a pre-F157 state.json (without the key) with the default: unchanged
        st.data["stages"][stage_name]["args"].pop("dock_waters")
        assert st.args_unchanged(stage_name, SimpleNamespace(dock_waters=None))[0]


def test_f157_the_flag_is_inherited_from_state_json():
    from molechestra.state import STAGE_ARGS
    assert "dock_waters" in STAGE_ARGS["recprep"]


def test_f157_assemble_still_removes_the_displaced_water(tmp_path):
    """F58 does not change: the threshold is still 2.2 A and does not depend
    on --dock-waters."""
    from molechestra import s08_assemble
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State
    assert s08_assemble.DISPLACED_WATER == 2.2
    work = tmp_path / "w"
    work.mkdir()
    args = SimpleNamespace(no_cofactor=True, cofactor_resname=None,
                           cofactor_map=None, resname="LIG", n_lig_copies=1,
                           allow_clashes=True, dock_waters="all",
                           keep_waters="all")
    ctx = Ctx(args=args, paths=Paths(work), state=State(work), work=work)
    pdbio.write_pdb(ctx.paths.protein_amber, [pdbio.Atom(
        "ATOM", 1, "CA", "ALA", "A", 1, 20.0, 0, 0, "C")])
    pdbio.write_pdb(ctx.paths.lig_pose, [
        pdbio.Atom("HETATM", 1, "C1", "LIG", "L", 1, 0, 0, 0, "C"),
        pdbio.Atom("HETATM", 2, "O1", "LIG", "L", 1, 1.4, 0, 0, "O")])
    ctx.paths.waters_pdb.write_text(
        _water(1, (1.4, 0.6, 0)) + "\nTER\n" + _water(2, (4.2, 0, 0))
        + "\nTER\nEND\n", encoding="utf-8")
    s08_assemble.assemble(ctx)
    wat = _waters_in(ctx.paths.complex_pdb)
    assert len(wat) == 1 and abs(wat[0].x - 4.2) < 1e-3


@pytest.mark.parametrize("lang", ["es", "en"])
def test_f157_methods_says_whether_the_waters_were_included(tmp_path, lang):
    from molechestra import methods
    from molechestra.state import State

    def text(dock_waters, n):
        st = State(tmp_path / f"{lang}{dock_waters}")
        st.record("separate", extra={"crystal_waters": 2},
                  args=SimpleNamespace(keep_waters="site"))
        st.record("recprep", extra={"dock_waters": dock_waters,
                                    "n_dock_waters": n},
                  args=SimpleNamespace(dock_waters=dock_waters))
        st.record("dock", extra={"n_poses": 20},
                  args=SimpleNamespace(exhaustiveness=32))
        paragraphs, _ = methods._text(methods.Data(st.work, st.data, lang),
                                     lang)
        return " ".join(paragraphs)

    with_waters, without_waters = text("all", 2), text("none", 0)
    if lang == "es":
        assert "2 aguas cristalograficas conservadas" in with_waters
        assert "entraron al receptor" in with_waters
        assert "no entraron al receptor" in without_waters
    else:
        assert "2 conserved crystallographic waters" in with_waters
        assert "were included in the rigid receptor" in with_waters
        assert "were not included in the docking receptor" in without_waters
    # even if they entered the receptor, 'assemble' still removes the ones
    # left on top of the ligand, and the methods section says with what
    # cutoff (F58)
    from molechestra.s08_assemble import DISPLACED_WATER
    for t in (with_waters, without_waters):
        assert f"{DISPLACED_WATER:.1f} A" in t


def test_f157_parser_and_gui():
    from molechestra import gui
    from molechestra.cli import build_parser
    a = build_parser().parse_args(["recprep", "--dock-waters", "metal"])
    assert a.dock_waters == "metal"
    assert build_parser().parse_args(["recprep"]).dock_waters is None
    with pytest.raises(SystemExit):
        build_parser().parse_args(["recprep", "--dock-waters", "algunas"])
    # in the GUI it is only enabled with --keep-waters site or all
    rules = gui.RULES["dock_waters"]

    def enabled(v):
        return all(cond(v, "all") for cond, _ in rules)
    assert not enabled({"keep_waters": None})
    assert not enabled({"keep_waters": "none"})
    assert enabled({"keep_waters": "site"}) and enabled({"keep_waters": "all"})


@pytest.mark.skipif(shutil.which("obabel") is None,
                    reason="needs Open Babel")
def test_f157_real_obabel_types_the_water_oa_with_two_hd(tmp_path):
    """With the real obabel: a lone O gets 2 H and the PDBQT ends up with
    OA + 2 HD (Vina: donor/acceptor)."""
    from molechestra.s04_recprep import _waters_with_h
    ctx = _ctx(tmp_path, dock_waters="all")
    lines = _waters_with_h(ctx, list(pdbio.iter_atoms(ctx.paths.waters_pdb)))
    pdb = tmp_path / "w.pdb"
    pdb.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
    from molechestra.shell import run
    q = tmp_path / "w.pdbqt"
    run(["obabel", str(pdb), "-O", str(q), "-xr"], stage="test", tag="obabel")
    ad_types = [l.split()[-1] for l in q.read_text().splitlines()
             if l.startswith(("ATOM", "HETATM"))]
    assert sorted(ad_types) == ["HD"] * 4 + ["OA"] * 2


def test_f188_the_h_built_by_molechestra_are_tip3p(tmp_path):
    """The 2 H of each water sit at r(O-H) = 0.9572 A from THEIR O with
    H-O-H = 104.52 degrees (TIP3P; Jorgensen et al. 1983). Before F188 they
    were placed by `obabel -h` at 0.97 A and 109.5 degrees, and this test was
    skipped without obabel: now no external tool is needed.

    (Formerly `test_f157_obabel_real_pone_los_h_a_distancia_de_enlace`.)"""
    from molechestra.s04_recprep import _waters_with_h
    ctx = _ctx(tmp_path, dock_waters="all")
    lines = _waters_with_h(ctx, list(pdbio.iter_atoms(ctx.paths.waters_pdb)))
    pdb = tmp_path / "w.pdb"
    pdb.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
    ats = list(pdbio.iter_atoms(pdb))
    oxs = [a for a in ats if a.element.upper() == "O"]
    hs = [a for a in ats if a.element.upper() == "H"]
    assert len(oxs) == 2 and len(hs) == 4
    for o in oxs:
        own_hs = [h for h in hs if h.resseq == o.resseq]
        assert len(own_hs) == 2, f"water {o.resseq}: {len(own_hs)} H"
        xyz = [(h.x, h.y, h.z) for h in own_hs]
        for q in xyz:
            assert math.dist(q, (o.x, o.y, o.z)) == pytest.approx(0.9572,
                                                                  abs=1e-3)
        v = [[q[k] - (o.x, o.y, o.z)[k] for k in range(3)] for q in xyz]
        cos = (sum(a * b for a, b in zip(*v))
               / (math.dist(xyz[0], (o.x, o.y, o.z))
                  * math.dist(xyz[1], (o.x, o.y, o.z))))
        assert math.degrees(math.acos(cos)) == pytest.approx(104.52, abs=0.1)


# --------------------------------------------------------------------------- #
# F188: the H of the receptor waters are built by molechestra, not by obabel     #
# --------------------------------------------------------------------------- #
def _fake_hs(h):
    """Stand-in for `water.hydrogens` that returns the H at offsets `h`
    from the O: used to test the checks in `_waters_with_h` without depending
    on any tool."""
    return lambda o, metal=None, species="h2o": [
        tuple(a + b for a, b in zip(o, d)) for d in h]


def _water_atoms(o, h):
    """O + its 2 H (offsets `h`) as Atom, to test the geometry checks
    without running the stage."""
    return [pdbio.Atom("HETATM", 1, "O", "WAT", "W", 1, *o, "O")] + [
        pdbio.Atom("HETATM", 2 + i, f"H{i + 1}", "WAT", "W", 1,
                   *[a + b for a, b in zip(o, d)], "H")
        for i, d in enumerate(h)]


@pytest.mark.parametrize("case,h,pattern", [
    # what Open Babel 2.3.1 returned with the O at (0,0,0): both H at (0,0,0)
    ("overlapping", ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), "from its O"),
    # an H left bonded to no O
    ("loose", ((0.9572, 0.0, 0.0), (3.0, 0.0, 0.0)), "from its O"),
    # F188 review: both H at bonding distance from the O but at the SAME
    # point. The O-H band alone accepted it; the H-H cutoff catches it.
    ("h_at_the_same_point", ((0.9572, 0.0, 0.0), (0.9572, 0.0, 0.0)),
     "the 2 H ended up 0.000 A from each other"),
])
def test_f188_a_bad_water_geometry_aborts(tmp_path, monkeypatch,
                                                   case, h, pattern):
    """The F157 check counted 1 O and 2 H per water, so an impossible
    geometry passed anyway. Today molechestra builds the H and the check is a
    postcondition, but if it ever failed, `recprep` aborts with instructions
    instead of carrying on with an impossible water."""
    from molechestra import water, s04_recprep
    ctx = _ctx(tmp_path, dock_waters="all")
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    monkeypatch.setattr(water, "hydrogens", _fake_hs(h))
    with pytest.raises(StageError, match="O-H bond distance") as exc:
        s04_recprep.recprep(ctx)
    assert pattern in str(exc.value)
    assert "--dock-waters none" in str(exc.value)


@pytest.mark.parametrize("case,h", [
    # H-O-H = 180 degrees, each H at the TIP3P r(O-H)
    ("linear_water", ((0.9572, 0.0, 0.0), (-0.9572, 0.0, 0.0))),
    # one O-H of 2.4 A (+151 % of 0.9572) and another of 0.75 A (-22 %)
    ("long_oh", ((2.4, 0.0, 0.0), (-0.2397, 0.9267, 0.0))),
    ("short_oh", ((0.75, 0.0, 0.0), (-0.2397, 0.9267, 0.0))),
])
def test_f188_what_the_check_does_not_catch(case, h):
    """DOCUMENTED limits of the distance check, so that nobody reads it as
    'the geometry is that of a water': the O-H band is wide on purpose (0.7
    and 2.5 A are the cutoffs the project uses to decide 'overlapping' and
    'too far apart to be bonded', not a tolerance on r(O-H) = 0.9572 A) and
    the H-O-H angle is not checked (that would need a new tolerance with a
    source). These three absurd geometries pass; the one that really matters
    (an H on the metal side) is caught by the `_h_on_metal_side` guard, which
    introduces no new number."""
    from molechestra.s04_recprep import _water_geometry
    assert _water_geometry(_water_atoms((10.0, 10.0, 10.0), h)) == []


def test_f188_the_good_geometry_passes(tmp_path, monkeypatch):
    """Control for the test above: with the H where they belong, no abort."""
    ctx, _ = _run_recprep(tmp_path, monkeypatch, dock_waters="all")
    assert ctx.state.data["stages"]["recprep"]["extra"]["n_dock_waters"] == 2


def _source_literal(module: str, name: str) -> float:
    """Value of a constant read from the .py with `ast`, WITHOUT importing
    the module.

    `geometry` imports numpy and `s10_validate` imports `geometry`, but the
    numpy-less environment is exactly the one that motivated duplicating the
    cutoffs in `s04_recprep`: with an `importorskip('numpy')` the test tying
    them together was skipped there and tied nothing (F188 review)."""
    import ast
    src = Path(__file__).resolve().parents[1] / "molechestra" / f"{module}.py"
    for node in ast.parse(src.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name
                for t in node.targets):
            return float(ast.literal_eval(node.value))
    raise AssertionError(f"molechestra/{module}.py does not define {name}")


def test_f188_the_band_uses_the_project_cutoffs():
    """The three limits are not new numbers: they are the cutoffs the
    project already uses to decide whether two atoms overlap
    (`OVERLAP_CUTOFF`, both for the minimum O-H and for the separation of the
    2 H, which are a NON-bonded pair) or are too far apart to be bonded
    (`MAX_BOND`)."""
    from molechestra.s04_recprep import D_HH_MIN, D_OH_MAX, D_OH_MIN
    overlap_cutoff = _source_literal("geometry", "OVERLAP_CUTOFF")
    assert (D_OH_MIN, D_OH_MAX, D_HH_MIN) == (
        overlap_cutoff, _source_literal("s10_validate", "MAX_BOND"),
        overlap_cutoff)


def test_f188_the_parsed_literals_are_the_ones_python_imports():
    """Control for `_source_literal`: where numpy IS available, what is
    parsed from the source is the same as what Python imports."""
    pytest.importorskip("numpy")
    from molechestra.geometry import OVERLAP_CUTOFF
    from molechestra.s10_validate import MAX_BOND
    assert _source_literal("geometry", "OVERLAP_CUTOFF") == OVERLAP_CUTOFF
    assert _source_literal("s10_validate", "MAX_BOND") == MAX_BOND


def test_f188_the_water_at_the_origin_no_longer_depends_on_obabel(tmp_path,
                                                           monkeypatch):
    """Real case that used to abort: Open Babel 2.3.1 puts both H ON TOP of
    the O if the O is at (0,0,0) (d = 0.0000 A; with the O elsewhere it puts
    them at 0.97 A), so a structure translated to the origin died in
    `recprep`. Since the H no longer come from obabel, the water at the
    origin passes and its H sit at the TIP3P r(O-H)."""
    from molechestra import s04_recprep
    ctx = _ctx(tmp_path, dock_waters="all", ions=False)
    ctx.paths.waters_pdb.write_text(_water(1, (0.0, 0.0, 0.0)) + "\nTER\nEND\n",
                                    encoding="utf-8")
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    s04_recprep.recprep(ctx)
    ats = list(pdbio.iter_atoms(ctx.paths.dock_waters_h))
    hs = [a for a in ats if a.element.upper() == "H"]
    assert len(ats) == 3 and len(hs) == 2
    for h in hs:
        assert math.dist((h.x, h.y, h.z), (0.0, 0.0, 0.0)) == pytest.approx(
            0.9572, abs=1e-3)


#: runs of the determinism test. It is the same cap with which symptom (a)
#: was measured on the PC on 2026-11-18: with Open Babel 2.3.1 and the 2
#: waters of `_ctx`, 24 runs of the same input gave 2 distinct outputs
#: (15 and 9).
_F188_RUNS = 24


def test_f188_molechestra_always_builds_the_same_h(tmp_path, monkeypatch):
    """Symptom (a) of F188, TURNED AROUND. This test used to pin down that
    `obabel -h` is not deterministic (the second H rotates randomly about the
    O-H1 axis: 24 runs of the same input gave 2 distinct outputs with Open
    Babel 2.3.1 on the PC, and 4 out of 4 with 3.2.1 on the GPU station), and that
    the distance check did not catch it. Now molechestra builds the H, so what must
    be required is that the same input with the same molechestra version always
    gives the SAME file: byte for byte, over `_F188_RUNS` runs.

    The 2 waters of `_ctx` cover both cases: one coordinates the Zn (O->M
    axis) and the other does not (fixed convention)."""
    waters_h, receptor_lines = set(), set()
    for i in range(_F188_RUNS):
        ctx, _ = _run_recprep(tmp_path / f"c{i}", monkeypatch, dock_waters="all")
        waters_h.add(ctx.paths.dock_waters_h.read_bytes())
        receptor_lines.add("\n".join(
            l for l in ctx.paths.receptor_combined.read_text().splitlines()
            if " WAT " in l))
    assert len(waters_h) == 1, f"{len(waters_h)} distinct dock_waters_H.pdb files"
    assert len(receptor_lines) == 1


@pytest.mark.skipif(shutil.which("obabel") is None,
                    reason="needs Open Babel")
def test_f188_obabel_is_still_nondeterministic_but_no_longer_places_the_h(tmp_path):
    """F188 context (the measured symptom (a)): `obabel -h` is given the
    SAME input up to `_F188_RUNS` times and, if the obabel in the environment
    reproduces the case, it returns the H in a different position. The O does
    not move and all H stay at ~0.97 A from their O: it is a rotation about
    the O-H1 axis. If this obabel does not reproduce it, the test is skipped
    (before that it has already been checked that what molechestra builds on that
    same input does not change)."""
    from molechestra.s04_recprep import _waters_with_h
    from molechestra.shell import run
    ctx = _ctx(tmp_path, dock_waters="all")
    waters = list(pdbio.iter_atoms(ctx.paths.waters_pdb))
    assert len({"\n".join(_waters_with_h(ctx, waters))
                for _ in range(_F188_RUNS)}) == 1

    def _obabel_hs(i):
        d = tmp_path / f"ob{i}"
        d.mkdir()
        pdbio.write_pdb(d / "o.pdb", [
            pdbio.Atom("HETATM", j, "O", "WAT", "W", j, w.x, w.y, w.z, "O")
            for j, w in enumerate(waters, start=1)])
        run(["obabel", str(d / "o.pdb"), "-O", str(d / "o_h.pdb"), "-h"],
            stage="test", tag="obabel")
        ats = list(pdbio.iter_atoms(d / "o_h.pdb"))
        return tuple(sorted((a.element.upper(), round(a.x, 3), round(a.y, 3),
                             round(a.z, 3)) for a in ats))

    outputs = []
    for i in range(_F188_RUNS):
        outputs.append(_obabel_hs(i))
        if len(set(outputs)) > 1:
            break                       # already reproduced: no need for more
    if len(set(outputs)) == 1:
        pytest.skip(f"this Open Babel returned the same output in "
                    f"{_F188_RUNS} runs: it does not reproduce the case")
    oxs = [{(x, y, z) for el, x, y, z in s if el == "O"} for s in outputs]
    assert len({frozenset(o) for o in oxs}) == 1, "the O did not stay put either"
    for s, o in zip(outputs, oxs):
        assert sorted(round(min(math.dist((x, y, z), q) for q in o), 2)
                      for el, x, y, z in s if el == "H") == [0.97] * 4


# --------------------------------------------------------------------------- #
# F188: the d(H,M) > d(O,M) guard and the orientation of the H              #
# --------------------------------------------------------------------------- #
#: REAL geometry of the 1CA2 Zn site, measured in the GPU station run of
#: 2026-11-18 (1CA2 + phenol, --dock-waters metal, Open Babel 3.2.1;
#: numbers in ANALISIS F188): the Zn, the O of the water coordinating it and
#: the 2 H that `obabel -h` gave it. H2 ended up 1.457 A from the Zn, i.e.
#: CLOSER than the O (2.087 A), and both H pass the distance check.
_1CA2_ZN = (-6.788, -1.621, 15.381)
_1CA2_O = (-5.366, -0.357, 16.238)
_1CA2_H = ((-4.396, -0.357, 16.238), (-5.689, -1.271, 16.271))


def test_f188_an_h_on_the_metal_side_aborts(tmp_path, monkeypatch):
    """The F188 guard with the real 1CA2 geometry. It introduces no new
    threshold: in a first-shell water the O faces the ion and the H point
    away, so each H must be farther from the ion than the O
    (d(H,M) > d(O,M)). The H2 that obabel placed on the GPU station violates it."""
    from molechestra import water, s04_recprep
    from molechestra.s04_recprep import _water_geometry
    # measured premises (and what the distance check does NOT catch)
    assert math.dist(_1CA2_H[1], _1CA2_ZN) < math.dist(_1CA2_O, _1CA2_ZN)
    assert math.dist(_1CA2_H[0], _1CA2_ZN) > math.dist(_1CA2_O, _1CA2_ZN)
    assert _water_geometry(_water_atoms(
        _1CA2_O, [[a - b for a, b in zip(h, _1CA2_O)]
                  for h in _1CA2_H])) == []

    ctx = _ctx(tmp_path, dock_waters="metal")
    ctx.paths.waters_pdb.write_text(_water(1, _1CA2_O) + "\nTER\nEND\n",
                                    encoding="utf-8")
    ctx.paths.ions_pdb.write_text(pdbio.format_atom(pdbio.Atom(
        "HETATM", 1, "ZN", "ZN", "A", 262, *_1CA2_ZN, "ZN"), serial=1)
        + "\nEND\n", encoding="utf-8")
    monkeypatch.setattr(water, "hydrogens",
                        lambda o, metal=None, species="h2o": _1CA2_H)
    with pytest.raises(StageError, match="on the side of the ion") as exc:
        s04_recprep._waters_with_h(
            ctx, list(pdbio.iter_atoms(ctx.paths.waters_pdb)))
    assert "1.457" in str(exc.value) and "2.087" in str(exc.value)
    assert "H2" in str(exc.value) and "--dock-waters none" in str(exc.value)


def test_f188_the_guard_does_not_complain_about_an_acceptable_geometry():
    """The guard is deliberately looser than "M-O-H >= 90 degrees": by the
    law of cosines, if it fails the angle is certainly < 90 degrees (the 1CA2
    case is 38 degrees). Sweep from 90 to 180 degrees with the TIP3P r(O-H)
    and the 1CA2 d(O-Zn): it complains about none of them. And the H that
    molechestra builds land at 127.74 degrees (180 - 104.52/2)."""
    from molechestra import water
    from molechestra.s04_recprep import _h_on_metal_side
    zn = pdbio.Atom("HETATM", 1, "ZN", "ZN", "A", 1, 0.0, 0.0, 0.0, "ZN")
    d_om = math.dist(_1CA2_O, _1CA2_ZN)
    o = pdbio.Atom("HETATM", 2, "O", "WAT", "W", 1, d_om, 0.0, 0.0, "O")
    for degrees in range(0, 181, 5):
        th = math.radians(degrees)
        h = pdbio.Atom("HETATM", 3, "H1", "WAT", "W", 1,
                       o.x - water.R_OH * math.cos(th),
                       water.R_OH * math.sin(th), 0.0, "H")
        expected = math.dist((h.x, h.y, h.z), (0, 0, 0)) <= d_om
        assert bool(_h_on_metal_side(o, [h], zn)) is expected
        if degrees >= 90:
            assert _h_on_metal_side(o, [h], zn) == []
    hs = [pdbio.Atom("HETATM", 3, f"H{i}", "WAT", "W", 1, *q, "H")
          for i, q in enumerate(water.hydrogens((o.x, o.y, o.z),
                                                (zn.x, zn.y, zn.z)), start=1)]
    assert _h_on_metal_side(o, hs, zn) == []
    cos = ((hs[0].x - o.x) * (zn.x - o.x) + (hs[0].y - o.y) * (zn.y - o.y)
           + (hs[0].z - o.z) * (zn.z - o.z)) / (water.R_OH * d_om)
    assert math.degrees(math.acos(cos)) == pytest.approx(
        180 - water.ANG_HOH / 2, abs=0.01)


def test_f188_without_metal_the_orientation_is_a_fixed_convention():
    """A water that coordinates no ion (`all` mode) has no physical axis.
    molechestra uses a FIXED and ARBITRARY one (`water.NO_METAL_AXIS`): all that is
    required is that it is always the same, that it does not depend on where
    the water is, and that the water is still the TIP3P one. It is not
    justified by physics."""
    from molechestra import water
    assert water.NO_METAL_AXIS == (1.0, 0.0, 0.0)
    base = None
    for o in ((0.0, 0.0, 0.0), (10.0, -3.5, 7.25), (-40.0, 12.0, 0.5)):
        hs = water.hydrogens(o)
        rel = tuple(tuple(round(q - c, 9) for q, c in zip(h, o)) for h in hs)
        assert base is None or rel == base
        base = rel
        for h in hs:
            assert math.dist(h, o) == pytest.approx(water.R_OH, abs=1e-9)
    # the H-O-H bisector along +x and both H in the xz plane (the convention)
    assert base[0][1] == base[1][1] == 0.0
    assert base[0][2] == -base[1][2] != 0.0
    assert base[0][0] == base[1][0] == pytest.approx(
        water.R_OH * math.cos(math.radians(water.ANG_HOH / 2)), abs=1e-9)


#: F188 (review): GOLDEN coordinates of the first-shell water of the MCPB QM
#: model, one per branch of the reference unit vector of
#: `water._perpendicular_to` (`|u_x| >= 0.9` -> ref = y; `|u_x| < 0.9` ->
#: ref = x). They are not experimental data: they are the output of the
#: implementation on the day the function was shared with the docking
#: receptor (bit-for-bit identical to what `metal_mcpb._water_with_h` had
#: before F188, checked on 200 000 (O, M) pairs). They are frozen so that
#: touching `ref`, the 0.9 threshold or `NO_METAL_AXIS` does not SILENTLY
#: change the MCPB QM model: (O, metal) -> (H1, H2).
_MCPB_GOLDEN = [
    # d(O-Zn) = 2.087 A (that of the 1CA2 Zn water) with the axis along +x:
    # |u_x| = 1, branch ref = y
    (((2.087, 0.0, 0.0), (0.0, 0.0, 0.0)),
     ((2.672882276618295, 0.0, 0.7569503272636612),
      (2.672882276618295, 0.0, -0.7569503272636612))),
    # oblique axis, |u_x| = 0.582: branch ref = x
    (((10.0, -3.5, 7.25), (11.2, -5.0, 8.0)),
     ((9.659066681785855, -3.41235182970277, 6.359879721175256),
      (9.659066681785855, -2.7353148747618667, 7.713953631057063))),
    # the REAL 1CA2 site (Zn and O measured, ANALISIS F188), |u_x| = 0.681:
    # branch ref = x
    (((-5.366, -0.357, 16.238), (-6.788, -1.621, 15.381)),
     ((-4.96674135927156, 0.42268279800674813, 15.852099608323536),
      (-4.96674135927156, -0.426889658933967, 17.10514463232945))),
]


def test_f188_mcpb_and_the_receptor_use_the_same_function():
    """The water of the MCPB QM model and that of the docking receptor come
    from the SAME function (`water.hydrogens`): there are not two water
    geometries in the repo. The MCPB coordinates did not change when it was
    shared."""
    from molechestra import water, metal_mcpb
    o, m = {"x": 2.087, "y": 0.0, "z": 0.0}, {"x": 0.0, "y": 0.0, "z": 0.0}
    hs = metal_mcpb._water_with_h(o, m)
    assert [h["name"] for h in hs] == ["H1", "H2"]
    assert [tuple(h[k] for k in "xyz") for h in hs] == water.hydrogens(
        (2.087, 0.0, 0.0), (0.0, 0.0, 0.0))


@pytest.mark.parametrize("coords,expected", _MCPB_GOLDEN)
def test_f188_the_mcpb_water_coordinates_are_frozen(coords,
                                                                expected):
    """F188 (review): the test above compares a single pair (which also
    falls in the `|u_x| >= 0.9` branch) and only requires MCPB to delegate to
    `water.hydrogens`. With that alone, touching the reference unit vector,
    the 0.9 threshold or `NO_METAL_AXIS` changed the MCPB QM model coordinates
    silently. Here they are frozen, one per `ref` branch."""
    from molechestra import water, metal_mcpb
    o, m = coords
    hs = metal_mcpb._water_with_h(dict(zip("xyz", o)), dict(zip("xyz", m)))
    assert tuple(tuple(h[k] for k in "xyz") for h in hs) == expected
    assert tuple(water.hydrogens(o, m)) == expected
    # and they are still the TIP3P H2O around that O
    for h in expected:
        assert math.dist(h, o) == pytest.approx(water.R_OH, abs=1e-9)
    assert math.dist(*expected) == pytest.approx(
        2 * water.R_OH * math.sin(math.radians(water.ANG_HOH / 2)), abs=1e-9)


# --------------------------------------------------------------------------- #
# F188 (review): BRIDGING water of a dinuclear site                          #
# --------------------------------------------------------------------------- #
#: idealised dinuclear site (metallo-beta-lactamase, arginase, urease,
#: purple acid phosphatase): the bridging water O at 2.00 A from BOTH ions
#: (inside the generic O cutoff of 2.5 A, so `_ion_waters` sees it
#: coordinating both) and M-O-M = 110 degrees, i.e. d(Zn-Zn) = 3.277 A.
#: It is not a crystal: it is geometry to measure against.
_BRIDGE_D_OM = 2.0
_BRIDGE_ANG = 110.0


def _bridge_site(angle=_BRIDGE_ANG, d=_BRIDGE_D_OM, azimuth=0.0):
    """(O, M1, M2) with the O at the origin, M1 along +x and M2 at `angle`
    from M1, rotated `azimuth` degrees about the O-M1 axis."""
    th, al = math.radians(angle), math.radians(azimuth)
    return ((0.0, 0.0, 0.0), (d, 0.0, 0.0),
            (d * math.cos(th), d * math.sin(th) * math.cos(al),
             d * math.sin(th) * math.sin(al)))


def _ion(xyz, resseq=301):
    return pdbio.Atom("HETATM", 1, "ZN", "ZN", "A", resseq, *xyz, "ZN")


def _o_and_hs(o, xyz):
    """The O and the 2 H as `pdbio.Atom`, which is what the guard takes."""
    return (pdbio.Atom("HETATM", 0, "O", "WAT", "W", 1, *o, "O"),
            [pdbio.Atom("HETATM", 0, n, "WAT", "W", 1, *q, "H")
             for n, q in zip(("H1", "H2"), xyz)])


def _ang(a, b, c):
    v1 = [a[i] - b[i] for i in range(3)]
    v2 = [c[i] - b[i] for i in range(3)]
    n1, n2 = math.dist(v1, (0, 0, 0)), math.dist(v2, (0, 0, 0))
    cos = sum(x * y for x, y in zip(v1, v2)) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def test_f188_orienting_against_one_ion_puts_an_h_on_top_of_the_other():
    """[REPRO] The bug that F188 reintroduced for DINUCLEAR sites: pointing
    the H away from the nearest ion fixes the M1-O-H angle but leaves the
    azimuth free, so the H-O-H plane can fall onto the SECOND ion. With
    d(O-M) = 2.00 A and M-O-M = 110 degrees the worst azimuth leaves an H
    1.127 A from the second Zn (M2-O-H = 17.7 degrees): worse than the 1.457 A
    that started F188. The guard against the nearest one says nothing; against
    the other one, it does."""
    from molechestra import water
    from molechestra.s04_recprep import _h_on_metal_side
    o, m1, _ = _bridge_site()
    hs = water.hydrogens(o, m1)                 # only against the nearest one
    d, az = min((min(math.dist(h, _bridge_site(azimuth=a)[2]) for h in hs), a)
                for a in range(360))
    assert d == pytest.approx(1.127, abs=0.001)
    m2 = _bridge_site(azimuth=az)[2]
    assert math.dist(m1, m2) == pytest.approx(3.277, abs=0.001)
    assert min(_ang(m2, o, h) for h in hs) == pytest.approx(17.7, abs=0.1)
    o_at, hs_at = _o_and_hs(o, hs)
    assert _h_on_metal_side(o_at, hs_at, _ion(m1, 301)) == []
    assert _h_on_metal_side(o_at, hs_at, _ion(m2, 302))


@pytest.mark.parametrize("amom", [70, 90, 100, 110, 120, 130, 150, 179, 180])
def test_f188_the_bridging_water_points_away_from_both_ions(amom):
    """The fix: with 2 or more ions the H-O-H bisector points along
    -(u1+u2) and the H-O-H plane is perpendicular to the M-O-M plane. It
    introduces no new number (it is still the TIP3P H2O plus algebra) and
    leaves both H at the SAME distance from both ions, with
    M-O-H = acos(-cos(104.52/2)*cos(M-O-M/2)), which is >= 90 degrees for any
    M-O-M: the guard passes against both by construction. Measured
    (d(O-M) = 2.00 A): min d(H,M) = 2.615 A at 70 degrees and 2.217 A at
    180."""
    from molechestra import water
    from molechestra.s04_recprep import _h_on_metal_side
    o, m1, m2 = _bridge_site(angle=amom)
    hs = water.hydrogens(o, [m1, m2])
    o_at, hs_at = _o_and_hs(o, hs)
    expected = math.degrees(math.acos(
        -math.cos(math.radians(water.ANG_HOH / 2))
        * math.cos(math.radians(amom / 2))))
    for m, n in ((m1, 301), (m2, 302)):
        assert _h_on_metal_side(o_at, hs_at, _ion(m, n)) == []
        for h in hs:
            assert math.dist(h, m) > math.dist(o, m)
            assert _ang(m, o, h) == pytest.approx(expected, abs=0.05)
            assert _ang(m, o, h) >= 90.0
            assert math.dist(h, o) == pytest.approx(water.R_OH, abs=1e-9)
    # both H at the same distance from both ions (by symmetry)
    assert math.dist(hs[0], m1) == pytest.approx(math.dist(hs[1], m2), abs=1e-9)


def test_f188_the_110_degree_bridging_water_is_frozen():
    """Golden of the case that reproduced the bug (M-O-M = 110 degrees,
    d(O-M) = 2.00): the H at 2.502 A from BOTH ions, M-O-H = 110.6 degrees."""
    from molechestra import water
    o, m1, m2 = _bridge_site()
    hs = water.hydrogens(o, [m1, m2])
    assert tuple(hs) == ((-0.3360482683439594, -0.47992666460456485,
                   0.7569503272636612),
                  (-0.3360482683439594, -0.47992666460456485,
                   -0.7569503272636612))
    for m in (m1, m2):
        for h in hs:
            assert math.dist(h, m) == pytest.approx(2.502, abs=0.001)
            assert _ang(m, o, h) == pytest.approx(110.6, abs=0.05)


def test_f188_metals_of_each_water_returns_all_the_ions(caplog):
    """`_metals_of_each_water` (originally `_metal_de_cada_agua`) returns
    ALL the ions each water coordinates, nearest first, and warns that it is a
    bridging water (with the mu-hydroxide chemical caveat). It used to return
    only the nearest one, which is why the guard did not look at the second
    ion."""
    import logging

    from molechestra.s04_recprep import _metals_of_each_water
    caplog.set_level(logging.WARNING)
    near, far = _ion((2.0, 0.0, 0.0), 301), _ion((0.0, 2.2, 0.0), 302)
    lone = _ion((50.0, 0.0, 0.0), 303)
    bridging = pdbio.Atom("ATOM", 1, "O", "WAT", "W", 1, 0.0, 0.0, 0.0, "O")
    single = pdbio.Atom("ATOM", 2, "O", "WAT", "W", 2, 51.8, 0.0, 0.0, "O")
    isolated = pdbio.Atom("ATOM", 3, "O", "WAT", "W", 3, 20.0, 20.0, 20.0, "O")
    out = _metals_of_each_water([bridging, single, isolated],
                                [far, near, lone])
    assert out[0] == [near, far]      # both, the nearest first
    assert out[1] == [lone] and out[2] == []
    assert caplog.text.count("it is a BRIDGING water") == 1
    assert "ZN301, ZN302" in caplog.text
    assert "mu-hydroxide" in caplog.text        # the option 7 caveat


def test_f188_dock_waters_metal_leaves_the_h_opposite_the_ion(
        tmp_path, monkeypatch):
    """End-to-end POSITIVE assert (it was missing): with --dock-waters metal,
    the H that end up in dock_waters_H.pdb lie on the side opposite the ion.
    With the fixture's Zn water (d(O-Zn) = 2.087 A) they give
    M-O-H = 127.74 degrees and d(H,Zn) = 2.778 A, i.e. well farther than the
    O (the PDB coordinates are rounded to 3 decimals)."""
    from molechestra import water
    ctx, _ = _run_recprep(tmp_path, monkeypatch, dock_waters="metal")
    ats = list(pdbio.iter_atoms(ctx.paths.dock_waters_h))
    o = [(a.x, a.y, a.z) for a in ats if a.element == "O"]
    hs = [(a.x, a.y, a.z) for a in ats if a.element == "H"]
    assert len(o) == 1 and len(hs) == 2
    d_om = math.dist(o[0], _ZN)
    assert d_om == pytest.approx(2.087, abs=1e-3)
    for h in hs:
        assert math.dist(h, _ZN) > d_om
        assert math.dist(h, _ZN) == pytest.approx(2.778, abs=0.001)
        assert _ang(_ZN, o[0], h) == pytest.approx(
            180 - water.ANG_HOH / 2, abs=0.01)


def test_f188_dock_waters_metal_with_a_bridging_water(tmp_path, monkeypatch,
                                                   caplog):
    """End to end with a DINUCLEAR site: the bridging water enters the
    receptor with both H away from both ions, and recprep says so."""
    import logging

    from molechestra import s04_recprep
    caplog.set_level(logging.WARNING)
    o, m1, m2 = _bridge_site()
    ctx = _ctx(tmp_path, dock_waters="metal")
    ctx.paths.waters_pdb.write_text(_water(1, o) + "\nTER\nEND\n",
                                    encoding="utf-8")
    ctx.paths.ions_pdb.write_text(
        "\n".join(pdbio.format_atom(_ion(m, 300 + i), serial=i)
                  for i, m in enumerate((m1, m2), start=1)) + "\nEND\n",
        encoding="utf-8")
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    s04_recprep.recprep(ctx)
    ats = list(pdbio.iter_atoms(ctx.paths.dock_waters_h))
    oxy = [(a.x, a.y, a.z) for a in ats if a.element == "O"]
    hs = [(a.x, a.y, a.z) for a in ats if a.element == "H"]
    assert len(oxy) == 1 and len(hs) == 2
    for m in (m1, m2):
        for h in hs:
            assert math.dist(h, m) > math.dist(oxy[0], m)
            assert _ang(m, oxy[0], h) >= 90.0
    assert "it is a BRIDGING water" in caplog.text
    # and the water entered the receptor with its 2 H
    assert sorted(a.element for a in _waters_in(ctx.paths.receptor_combined)) \
        == ["H", "H", "O"]


def test_f188_the_azimuth_is_not_invariant_to_the_coordinate_frame():
    """KNOWN LIMITATION, written as a test: with 0 or 1 ion the azimuth is
    fixed by `water._perpendicular_to`, which picks the reference unit vector
    by `|u_x| < 0.9`. That is deterministic but NOT invariant: rotating the
    input and then building does not give the same as building and then
    rotating (up to 1.514 A RMSD over {H1,H2}, which is the TIP3P d(H-H)
    itself, i.e. the largest possible: the two H swap), and a 1e-7 A
    perturbation that crosses the threshold flips the plane. Re-refining or
    re-aligning the structure changes the H. With 2 ions (bridging water) the
    frame comes entirely from the ions and IS equivariant."""
    from molechestra import water

    def rot_z90(p):                      # 90-degree rotation about z
        return (-p[1], p[0], p[2])

    def rmsd(a, b):
        return math.sqrt(sum(math.dist(p, q) ** 2
                             for p, q in zip(a, b)) / len(a))

    d_hh = 2 * water.R_OH * math.sin(math.radians(water.ANG_HOH / 2))
    o, m = (0.0, 0.0, 0.0), (-2.0, 0.0, 0.0)
    rotate_then_build = water.hydrogens(rot_z90(o), rot_z90(m))
    build_then_rotate = [rot_z90(h) for h in water.hydrogens(o, m)]
    assert rmsd(rotate_then_build, build_then_rotate) == pytest.approx(
        d_hh, abs=1e-9)
    # the |u_x| = 0.9 threshold, crossed by 1e-7 A
    root = math.sqrt(1 - 0.9 ** 2)
    exact = water.hydrogens(o, (-0.9, -root, 0.0))
    just_above = water.hydrogens(
        o, (-(0.9 + 1e-7), -math.sqrt(1 - (0.9 + 1e-7) ** 2), 0.0))
    just_below = water.hydrogens(
        o, (-(0.9 - 1e-7), -math.sqrt(1 - (0.9 - 1e-7) ** 2), 0.0))
    assert rmsd(exact, just_above) == pytest.approx(0.0, abs=1e-6)
    assert rmsd(exact, just_below) == pytest.approx(d_hh, abs=1e-5)
    # the bridging water, on the other hand, is equivariant
    o2, m1, m2 = _bridge_site()
    assert rmsd(water.hydrogens(rot_z90(o2), [rot_z90(m1), rot_z90(m2)]),
                [rot_z90(h) for h in water.hydrogens(o2, [m1, m2])]) \
        == pytest.approx(0.0, abs=1e-12)


# --------------------------------------------------------------------------- #
# F188: what the waters do to the TYPING of the rest of the receptor        #
# --------------------------------------------------------------------------- #
def _retyping_obabel(calls):
    """Fake obabel that mimics the mechanism behind F188: if there is a water
    in the input, the GLY N comes out typed NA (in 1CA2 it was NE2 of HID 96,
    which coordinates the Zn)."""
    base = _fake_obabel(calls)

    def run(cmd, **kw):
        base(cmd, **kw)
        src, dst = Path(cmd[1]), Path(cmd[3])
        if "-xr" not in cmd or not any(a.resname == "WAT"
                                       for a in pdbio.iter_atoms(src)):
            return
        out = []
        for line in dst.read_text(encoding="utf-8").splitlines():
            at = pdbio.parse_atom(line)
            if at is not None and at.resname == "GLY" and at.name == "N":
                line = line[:line.rindex(" ") + 1] + "NA"
            out.append(line)
        dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    return run


def test_f188_warns_if_the_waters_retype_a_protein_atom(
        tmp_path, monkeypatch, caplog):
    """The `d(H,M) > d(O,M)` guard only covers IONS: for any other heavy
    atom the F188 mechanism (a built H retypes a neighbour with `obabel -xr`)
    is still open. Cheap control with no new numbers: type the SAME receptor
    without the waters and warn if any non-water atom changed its AutoDock
    type."""
    import logging

    from molechestra import s04_recprep
    caplog.set_level(logging.WARNING)
    ctx = _ctx(tmp_path, dock_waters="all")
    monkeypatch.setattr(s04_recprep, "run", _retyping_obabel([]))
    s04_recprep.recprep(ctx)
    assert "CHANGED the AutoDock type" in caplog.text
    assert "GLY1/A:N N -> NA" in caplog.text
    assert "--dock-waters none" in caplog.text
    assert ctx.paths.receptor_no_waters_pdbqt.exists()


def test_f188_the_type_check_does_not_warn_if_the_waters_change_nothing(
        tmp_path, monkeypatch, caplog):
    """The normal case: the waters change nobody's type and the control
    says so (INFO), with no WARNING."""
    import logging

    caplog.set_level(logging.INFO)
    ctx, calls = _run_recprep(tmp_path, monkeypatch, dock_waters="all")
    assert "did not change the AutoDock type" in caplog.text
    assert "CHANGED the AutoDock type" not in caplog.text
    # the control costs ONE more obabel call, and only if there are waters
    assert sum("-xr" in c for c in calls) == 2
    assert ctx.paths.receptor_no_waters.exists()


def test_f188_without_waters_there_is_no_type_check(tmp_path, monkeypatch):
    """Without --dock-waters there is nothing to compare: no extra file and
    no extra obabel call."""
    ctx, calls = _run_recprep(tmp_path, monkeypatch)
    assert sum("-xr" in c for c in calls) == 1
    assert not ctx.paths.receptor_no_waters.exists()
    assert not ctx.paths.receptor_no_waters_pdbqt.exists()


def _renaming_obabel(calls):
    """Fake obabel that, with a water in the input, re-perceives the residue
    and changes the atom's resname AND name (GLY:N -> HIS:ND1) as well as its
    type (N -> NA): so the atom's KEY disappears and the type check used to
    drop it silently."""
    base = _fake_obabel(calls)

    def run(cmd, **kw):
        base(cmd, **kw)
        src, dst = Path(cmd[1]), Path(cmd[3])
        if "-xr" not in cmd or not any(a.resname == "WAT"
                                       for a in pdbio.iter_atoms(src)):
            return
        out = []
        for i, line in enumerate(dst.read_text(encoding="utf-8").splitlines(),
                                  start=1):
            at = pdbio.parse_atom(line)
            if at is not None and at.resname == "GLY" and at.name == "N":
                at.resname, at.name = "HIS", "ND1"
                line = pdbio.format_atom(at, serial=i)[:66] + "    +0.000 NA"
            out.append(line)
        dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    return run


def test_f188_the_type_check_warns_about_the_ones_it_could_not_compare(
        tmp_path, monkeypatch, caplog):
    """[REPRO, review 2] `comparados = [k for k in sin if k in con]` silently
    left out the atoms whose key disappears, and the control reported success
    anyway. The reviewer reproduced it with real obabel: it said the waters
    had changed the type of none of the 4113 compared atoms when, in that same
    PDBQT, the ND1 of a HIS had gone from N to NA (the exact F188 mechanism)
    and the imidazole had come out as a separate fragment. Now the
    uncompared atoms are counted and reported in a WARNING; the "none
    changed" INFO is still there, but no longer on its own."""
    import logging

    from molechestra import s04_recprep
    caplog.set_level(logging.INFO)
    ctx = _ctx(tmp_path, dock_waters="all")
    monkeypatch.setattr(s04_recprep, "run", _renaming_obabel([]))
    s04_recprep.recprep(ctx)
    without_waters = list(pdbio.iter_atoms(ctx.paths.receptor_no_waters_pdbqt))
    assert "OUT of the comparison" in caplog.text
    assert f"1 of {len(without_waters)} atom(s)" in caplog.text
    # the N -> NA change is still not seen (which is exactly what the WARNING
    # is about)
    assert "CHANGED the AutoDock type" not in caplog.text
    assert "did not change the AutoDock type" in caplog.text


# --------------------------------------------------------------------------- #
# F188 (review 2): 3 or more ions and the TWO degeneracies of the bridging   #
# water                                                                       #
# --------------------------------------------------------------------------- #
def _mu3_site(d=2.184, tilt=55.0):
    """(O, [M1, M2, M3]) of a PYRAMIDAL mu3 water: the O at the origin and 3
    ions at `d` on a cone of half-angle `tilt` about +z, 120 degrees of
    azimuth apart. It is not a crystal, it is geometry to measure against; d
    is inside the generic O cutoff of 2.5 A, so `_ion_waters` sees all
    three."""
    th = math.radians(tilt)
    return (0.0, 0.0, 0.0), [
        (d * math.sin(th) * math.cos(2 * math.pi * k / 3),
         d * math.sin(th) * math.sin(2 * math.pi * k / 3),
         d * math.cos(th)) for k in range(3)]


def test_f188_the_degenerate_branch_separates_the_two_cases():
    """[REPRO, review 2] `if nb <= _ALMOST_ZERO or nw <= _ALMOST_ZERO` mixed
    up two opposite cases. `nb ~ 0` is M-O-M = 180 (there is no bisector
    pointing away from both, and the plane perpendicular to the axis leaves
    the H at 90 degrees: correctly handled). But `nw ~ 0` with `nb ~ 2` means
    both ions in the SAME direction: there the bisector is perfectly defined
    (-u1) and it was discarded, putting the H at 90 degrees. Measured:
    M-O-M = 1e-9 degrees gave 127.74 and exactly M-O-M = 0 gave 90.00, i.e. a
    jump. Now the two branches are separate and there is no discontinuity."""
    from molechestra import water
    from molechestra.s04_recprep import _h_on_metal_side
    theoretical = 180 - water.ANG_HOH / 2                 # 127,74
    # (2) there is a bisector but no plane: both ions in the same direction
    o, m1, m2 = _bridge_site(angle=0.0)
    hs = water.hydrogens(o, [m1, m2])
    oc, c1, c2 = _bridge_site(angle=1e-9)
    almost = water.hydrogens(oc, [c1, c2])
    for h in hs:
        for m in (m1, m2):
            assert _ang(m, o, h) == pytest.approx(theoretical, abs=1e-6)
            assert math.dist(h, m) > math.dist(o, m)
    # no jump against the limit (H1 and H2 may swap: the azimuth about the
    # bisector is still a convention)
    assert max(min(math.dist(a, b) for b in almost) for a in hs) < 1e-6
    assert _h_on_metal_side(*_o_and_hs(o, hs), _ion(m1, 301)) == []
    # (1) no bisector: M-O-M = 180 still gives 90 degrees, as before
    o2, k1, k2 = _bridge_site(angle=180.0)
    hs2 = water.hydrogens(o2, [k1, k2])
    for h in hs2:
        for m in (k1, k2):
            assert _ang(m, o2, h) == pytest.approx(90.0, abs=1e-9)
            assert math.dist(h, m) > math.dist(o2, m)


def test_f188_with_three_collinear_ions_the_frame_does_not_ignore_the_third():
    """[REPRO, review 2] With M1-O-M2 = 180 degrees and M3 perpendicular,
    u1 x u2 is zero: it used to fall into the degenerate branch and the frame
    was built from `us[0]` ALONE, ignoring M3, so an H ended up on top of M3
    and recprep aborted... while a valid construction was at hand (b = -u3
    and a plane perpendicular to the M1-M2 axis). Now `_plane_normal` walks
    the pairs until it finds one that defines a plane: 127.74 degrees against
    M3, 90 against M1/M2, and the guard passes against all three."""
    from molechestra import water
    from molechestra.s04_recprep import _h_on_metal_side
    o = (0.0, 0.0, 0.0)
    m1, m2, m3 = (2.0, 0.0, 0.0), (-2.0, 0.0, 0.0), (0.0, 2.0, 0.0)
    hs = water.hydrogens(o, [m1, m2, m3])
    o_at, hs_at = _o_and_hs(o, hs)
    for n, m in enumerate((m1, m2, m3), start=301):
        assert _h_on_metal_side(o_at, hs_at, _ion(m, n)) == []
    for h in hs:
        assert _ang(m3, o, h) == pytest.approx(180 - water.ANG_HOH / 2, abs=1e-6)
        assert math.dist(h, m3) == pytest.approx(2.694, abs=0.001)
        for m in (m1, m2):
            assert _ang(m, o, h) == pytest.approx(90.0, abs=1e-6)
            assert math.dist(h, m) == pytest.approx(2.217, abs=0.001)
    # the old frame is the one built from M1 and M2 alone (ignoring M3 was
    # exactly that): there an H falls on the M3 side and the guard fires
    old_frame = water.hydrogens(o, [m1, m2])
    assert min(math.dist(h, m3) for h in old_frame) == pytest.approx(1.374,
                                                                 abs=0.001)
    assert _h_on_metal_side(*_o_and_hs(o, old_frame), _ion(m3, 303))


def test_f188_the_bridging_water_warning_promises_no_guarantee_with_3_ions(
        caplog):
    """[REVISAR, review 2] The WARNING was issued with `len(dentro) > 1`,
    i.e. also with 3 or more, and literally promised that the H end up at
    M-O-H >= 90 degrees "against each ion". With 3 ions that guarantee does
    NOT exist (the docstring of `_bridge_frame` itself says so) and the abort
    may come two lines later: the log said one thing and the abort the
    opposite. Now there are two different messages."""
    import logging

    from molechestra.s04_recprep import _metals_of_each_water
    caplog.set_level(logging.WARNING)
    o, ms = _mu3_site()
    w = pdbio.Atom("ATOM", 1, "O", "WAT", "W", 1, *o, "O")
    ions = [_ion(m, 300 + k) for k, m in enumerate(ms, start=1)]
    assert _metals_of_each_water([w], ions)[0] == ions
    assert "BRIDGING water of 3 or more" in caplog.text
    assert "NO geometric guarantee" in caplog.text
    assert ">= 90 degrees against each one" not in caplog.text
    caplog.clear()
    o2, m1, m2 = _bridge_site()
    w2 = pdbio.Atom("ATOM", 1, "O", "WAT", "W", 1, *o2, "O")
    _metals_of_each_water([w2], [_ion(m1, 301), _ion(m2, 302)])
    assert "coordinates 2 ions" in caplog.text
    assert ">= 90 degrees against each one" in caplog.text
    assert "NO geometric guarantee" not in caplog.text


def test_f188_the_abort_with_3_ions_does_not_send_you_looking_for_an_overlap(
        tmp_path, monkeypatch):
    """[REVISAR, review 2] With a mu3 water the guard fires (it is the
    branch documented as having NO guarantee, the abort is expected) but the
    message said "molechestra builds them that way, so this should not happen:
    check whether the O and the ion overlap", which does not apply to a mu3,
    and the only workaround it offered (--dock-waters none) drops ALL the
    waters. Now the 3-or-more case has its own text, with what to do."""
    from molechestra import s04_recprep
    o, ms = _mu3_site()
    ctx = _ctx(tmp_path, dock_waters="metal")
    ctx.paths.waters_pdb.write_text(_water(1, o) + "\nTER\nEND\n",
                                    encoding="utf-8")
    ctx.paths.ions_pdb.write_text(
        "\n".join(pdbio.format_atom(_ion(m, 300 + k), serial=k)
                  for k, m in enumerate(ms, start=1)) + "\nEND\n",
        encoding="utf-8")
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    with pytest.raises(StageError) as e:
        s04_recprep.recprep(ctx)
    msg = str(e.value)
    assert "WAT1 (coordinates 3 ions)" in msg
    assert "EXPECTED" in msg and "NOTHING overlapping" in msg
    assert "are overlapping in" not in msg          # the wrong diagnosis
    assert "--metal-sites" in msg and "F191" in msg
    assert "--dock-waters none" in msg              # the workaround, but not only that one


# --------------------------------------------------------------------------- #
# F192: a crystal alkali ion is not a site for --dock-waters metal           #
# --------------------------------------------------------------------------- #
#: Na+ at the origin and its water at 2.4 A: INSIDE the 2.8 A Na-O cutoff
#: (Harding 2006, Table 3; `metalsites.CUTOFF_O_HARDING`), so before F192
#: `--dock-waters metal` took it into the rigid receptor.
_NA_WATER = (2.4, 0.0, 0.0)


def _write_ions(ctx, *ats):
    ctx.paths.ions_pdb.write_text(
        "\n".join(pdbio.format_atom(a, serial=i)
                  for i, a in enumerate(ats, start=1)) + "\nEND\n",
        encoding="utf-8")


def _cation(resname, xyz, resseq=7001):
    return pdbio.Atom("HETATM", 1, resname, resname, "I", resseq, *xyz,
                      resname)


def _only_water(ctx, xyz):
    ctx.paths.waters_pdb.write_text(_water(1, xyz) + "\nTER\nEND\n",
                                    encoding="utf-8")


def test_f192_a_sodium_water_is_not_included_with_dock_waters_metal(
        tmp_path, monkeypatch, caplog):
    """[REPRO] Project decision (2026-11-18): a crystal Na+/K+ is almost
    always buffer or cryoprotectant, not a catalytic site, so its water has
    no reason to block the docking site. Before F192 `_ion_waters` treated the
    24 metals of `MCPB_METALS` alike and this water entered the RIGID
    receptor."""
    import logging

    from molechestra import metalsites as ms
    from molechestra import s04_recprep
    # premise: the water is in the Na first shell by the published cutoff
    assert ms.generic_cutoff("NA")["O"] == 2.8
    assert math.dist(_NA_WATER, _ZN) < ms.generic_cutoff("NA")["O"]
    ctx = _ctx(tmp_path, dock_waters="metal")
    _only_water(ctx, _NA_WATER)
    _write_ions(ctx, _cation("NA", _ZN))
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    with caplog.at_level(logging.INFO, logger="molechestra"):
        s04_recprep.recprep(ctx)
    assert _waters_in(ctx.paths.receptor_combined) == []
    assert not ctx.paths.dock_waters_h.exists()
    assert ctx.state.data["stages"]["recprep"]["extra"]["n_dock_waters"] == 0
    # nothing silent: it says WHICH water was lost, through which ion, why,
    # and the workaround
    notice = [r.getMessage() for r in caplog.records
             if "alkali ion" in r.getMessage()]
    assert len(notice) == 1
    assert "WAT8001" in notice[0] and "NA7001" in notice[0]
    assert "buffer" in notice[0] and "--dock-waters all" in notice[0]
    # and that neither the ion nor the water is lost from the system (both
    # still go to the MD)
    assert "both go to the MD all the same" in notice[0]


def test_f192_with_dock_waters_all_the_sodium_water_is_still_included(tmp_path,
                                                                monkeypatch):
    """The workaround for a truly structural Na+: `all`. F192 only changes
    the `metal` criterion, it does not remove the water from the system."""
    from molechestra import s04_recprep
    ctx = _ctx(tmp_path, dock_waters="all")
    _only_water(ctx, _NA_WATER)
    _write_ions(ctx, _cation("NA", _ZN))
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    s04_recprep.recprep(ctx)
    assert sorted(a.element for a in _waters_in(ctx.paths.receptor_combined)) \
        == ["H", "H", "O"]
    assert ctx.state.data["stages"]["recprep"]["extra"]["n_dock_waters"] == 1


def test_f192_the_zinc_water_is_included_even_with_a_sodium_nearby(tmp_path,
                                                                monkeypatch):
    """The exclusion is per ion, not per run: the Zn water (catalytic site)
    is still included and the water of the neighbouring Na is not."""
    from molechestra import s04_recprep
    # far from the Zn and WITHOUT overlapping the fixture's GLY N, which is at
    # (20, 0, 0) (F192 review, point 7: an impossible geometry in a fixture
    # is a trap for the next overlap guard)
    na = (20.0, 6.0, 0.0)
    ctx = _ctx(tmp_path, dock_waters="metal")
    ctx.paths.waters_pdb.write_text(
        _water(1, _ZN_WATER) + "\nTER\n"
        + _water(2, (na[0], na[1] + _NA_WATER[0], 0.0)) + "\nTER\nEND\n",
        encoding="utf-8")
    _write_ions(ctx, _cation("ZN", _ZN, 262), _cation("NA", na))
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    s04_recprep.recprep(ctx)
    o = [a for a in _waters_in(ctx.paths.receptor_combined) if a.element == "O"]
    assert len(o) == 1 and abs(o[0].x - _ZN_WATER[0]) < 1e-3


def test_f192_a_potassium_water_is_not_included_either(tmp_path, monkeypatch):
    """K+ is the case that changed the MOST with F189/F190: its O cutoff went
    from 2.5 A (the old global one) to 3.2 A (Harding 2006, Table 3), i.e.
    x2.1 in volume. An O 3.1 A from a K+ is a water that ONLY exists for the
    criterion since F189, and it is exactly the one F192 keeps out."""
    from molechestra import metalsites as ms
    from molechestra import s04_recprep
    o = (3.1, 0.0, 0.0)
    assert ms.generic_cutoff("K")["O"] == 3.2        # premise (F189)
    assert 2.5 < o[0] < 3.2
    ctx = _ctx(tmp_path, dock_waters="metal")
    _only_water(ctx, o)
    _write_ions(ctx, _cation("K", _ZN))
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    s04_recprep.recprep(ctx)
    assert _waters_in(ctx.paths.receptor_combined) == []
    # and it is still first shell for the criterion: what changes is the ion
    k = _cation("K", _ZN)
    w = list(pdbio.iter_atoms(ctx.paths.waters_pdb))
    assert s04_recprep._ion_waters(w, [k]) == w
    assert s04_recprep._site_ions([k]) == ([], [k])


def test_f192_a_water_shared_by_zn_and_na_is_included_via_the_zn(tmp_path, monkeypatch,
                                                       caplog):
    """Where F192 (who picks the water) meets F188 (who orients the H): a
    water that coordinates a Zn AND a Na is still included (through the Zn)
    and its H are built pointing away from BOTH, because a Na+ is a cation
    too. The alkali warning is NOT issued: no water was lost because of
    them."""
    import logging

    from molechestra import s04_recprep
    o, na = _ZN_WATER, (_ZN_WATER[0] + 2.4, 0.0, 0.0)
    ctx = _ctx(tmp_path, dock_waters="metal")
    _only_water(ctx, o)
    _write_ions(ctx, _cation("ZN", _ZN, 262), _cation("NA", na))
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    with caplog.at_level(logging.INFO, logger="molechestra"):
        s04_recprep.recprep(ctx)
    ats = list(pdbio.iter_atoms(ctx.paths.dock_waters_h))
    assert len([a for a in ats if a.element == "O"]) == 1
    for a in ats:
        if a.element == "H":
            assert math.dist((a.x, a.y, a.z), _ZN) > math.dist(o, _ZN)
            assert math.dist((a.x, a.y, a.z), na) > math.dist(o, na)
    assert "OUT of the receptor" not in caplog.text
    assert "no kept water entered through them alone" in caplog.text
    # declared LIMITATION: for `_metals_of_each_water` (F188) the Na still
    # counts, so the water shows up as BRIDGING even though the Na is not a
    # site
    assert "it is a BRIDGING water" in caplog.text


def test_f192_an_alkali_with_no_water_nearby_raises_no_warning(tmp_path,
                                                            monkeypatch,
                                                            caplog):
    """F192 review (point 4): the warning is about what was LOST, not about
    the ions present. A surface Na+ far from every kept water changes
    nothing, so it goes to INFO: with 6-10 surface Na/K, one WARNING each
    would be noise."""
    import logging

    from molechestra import s04_recprep
    ctx = _ctx(tmp_path, dock_waters="metal")       # Zn + Zn water + far water
    _write_ions(ctx, _cation("ZN", _ZN, 262), _cation("NA", (30.0, 30.0, 30.0)))
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    with caplog.at_level(logging.INFO, logger="molechestra"):
        s04_recprep.recprep(ctx)
    assert ctx.state.data["stages"]["recprep"]["extra"]["n_dock_waters"] == 1
    assert "OUT of the receptor" not in caplog.text
    assert not [r for r in caplog.records
                if r.levelno >= logging.WARNING and "alkali" in r.message]
    assert "no kept water entered through them alone" in caplog.text


def test_f192_the_alkali_list_is_the_one_from_protonate():
    """A single source of truth: `recprep` does NOT define its own list, it
    uses the one from `protonate` (from the F114 review, which for the same
    alkalis does not force the state of a donor)."""
    from molechestra import s02_protonate, s04_recprep
    assert s04_recprep.ALKALI is s02_protonate.ALKALI
    assert set(s04_recprep.ALKALI) == {"LI", "NA", "K"}


def test_f192_only_na_and_k_reach_dock_waters():
    """SCOPE (what actually goes through this path): the ions of
    `--dock-waters metal` come from `ions_xtal.pdb`, which
    `keep_structural_ions` writes with the resnames of `SUPPORTED_IONS`. Of
    the three alkalis, Na and K are there; Li is not, so it never gets here
    (it only enters through `--metal-sites mcpb`, which is a BONDED site and
    does not go through `--dock-waters`). The filter covers all three
    anyway."""
    from molechestra.s01_separate import SUPPORTED_IONS
    from molechestra.s04_recprep import ALKALI
    assert {r for r in SUPPORTED_IONS if r in ALKALI} == {"NA", "K"}
    assert "LI" not in SUPPORTED_IONS


def test_f192_the_h_of_a_sodium_water_still_point_away_from_it(tmp_path,
                                                                  monkeypatch):
    """SCOPE: F192 changes which waters the `metal` criterion PICKS, not how
    their H are built. A Na+ is still a cation, so with `all` the water
    coordinating it enters with its H pointing away from it (F188,
    untouched)."""
    from molechestra import s04_recprep
    ctx = _ctx(tmp_path, dock_waters="all")
    _only_water(ctx, _NA_WATER)
    _write_ions(ctx, _cation("NA", _ZN))
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    s04_recprep.recprep(ctx)
    ats = list(pdbio.iter_atoms(ctx.paths.dock_waters_h))
    o = [(a.x, a.y, a.z) for a in ats if a.element == "O"][0]
    d_om = math.dist(o, _ZN)
    for a in ats:
        if a.element == "H":
            assert math.dist((a.x, a.y, a.z), _ZN) > d_om
# F191: which SPECIES the first-shell water enters as (H2O or OH-)           #
# --------------------------------------------------------------------------- #
def _bridge_ctx(tmp_path, elem="ZN", *, metal_water=None, ph=None,
               angle=_BRIDGE_ANG, n=2):
    """Ctx with ONE water bridging `n` ions of `elem` (dinuclear site)."""
    if n == 2:
        o, *ms = _bridge_site(angle=angle)
    else:
        o, ms = _mu3_site()
    ctx = _ctx(tmp_path, dock_waters="metal", metal_water=metal_water, ph=ph)
    ctx.paths.waters_pdb.write_text(_water(1, o) + "\nTER\nEND\n",
                                    encoding="utf-8")
    ctx.paths.ions_pdb.write_text(
        "\n".join(pdbio.format_atom(pdbio.Atom(
            "HETATM", i, elem, elem, "A", 300 + i, *m, elem), serial=i)
            for i, m in enumerate(ms, start=1)) + "\nEND\n",
        encoding="utf-8")
    return ctx, o, ms


def _n_h(ctx):
    return sum(1 for a in pdbio.iter_atoms(ctx.paths.dock_waters_h)
               if a.element == "H")


def test_f191_the_dinuclear_bridge_is_included_as_mu_hydroxide(tmp_path,
                                                          monkeypatch, caplog):
    """The finding, turned around: with --metal-water auto (the default) the
    water BRIDGING two Zn ions enters with ONE H, not two.

    The geometry is the one already written in `_bridge_frame` since F188:
    the single H on the external bisector `b`, INSIDE the M-O-M plane. It
    introduces no new number: r(O-H) is still the TIP3P one."""
    import logging

    from molechestra import water, s04_recprep
    caplog.set_level(logging.WARNING)
    ctx, o, (m1, m2) = _bridge_ctx(tmp_path)
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    s04_recprep.recprep(ctx)
    ats = list(pdbio.iter_atoms(ctx.paths.dock_waters_h))
    oxy = [(a.x, a.y, a.z) for a in ats if a.element == "O"]
    hs = [(a.x, a.y, a.z) for a in ats if a.element == "H"]
    assert len(oxy) == 1 and len(hs) == 1            # ONE H: mu-hydroxide
    # the H on the external bisector: equidistant from both ions and in the
    # M-O-M plane (volume of the parallelepiped (OM1, OM2, OH) = 0). The
    # tolerances are those of the PDB they are re-read from, which keeps 3
    # decimals.
    assert math.dist(hs[0], m1) == pytest.approx(math.dist(hs[0], m2), abs=1e-3)
    v1 = [m1[i] - o[i] for i in range(3)]
    v2 = [m2[i] - o[i] for i in range(3)]
    vh = [hs[0][i] - o[i] for i in range(3)]
    cross = [v1[1] * v2[2] - v1[2] * v2[1], v1[2] * v2[0] - v1[0] * v2[2],
            v1[0] * v2[1] - v1[1] * v2[0]]
    assert sum(a * b for a, b in zip(cross, vh)) == pytest.approx(0.0, abs=1e-2)
    # M-O-H = 180 - (M-O-M)/2 >= 90 degrees against both, so the F188 guard
    # passes by construction
    for m in (m1, m2):
        assert _ang(m, o, hs[0]) == pytest.approx(180 - _BRIDGE_ANG / 2,
                                                  abs=0.1)
        assert math.dist(hs[0], m) > math.dist(o, m)
    assert math.dist(hs[0], o) == pytest.approx(water.R_OH, abs=1e-3)
    # and it reaches the receptor like that, with the uncertainty budget
    # stated
    assert sorted(a.element for a in _waters_in(ctx.paths.receptor_combined)) \
        == ["H", "O"]
    assert "mu-hydroxide" in caplog.text
    assert "Uncertainty budget" in caplog.text


def test_f191_the_mu_hydroxide_h_lies_in_the_plane_as_a_declared_idealisation():
    """[VERIF] The geometry of the single mu-hydroxide H, decided on
    2026-11-19 with the literature at hand (F191, second round).

    molechestra puts it on the external bisector, INSIDE the M-O-M plane, which
    leaves the O trigonal PLANAR: the three angles around the O add up to 360
    degrees by construction. A real mu-hydroxide is pyramidal (3 bonds + 1
    lone pair) and its H leaves the plane, so this is a **declared
    idealisation**, not the observed geometry. The three reasons, all
    measured or cited:

      1. How far it leaves the plane is not constant: in the best documented
         case it is caused by the hydrogen bond that this H accepts, not by
         the metal pair (Doyle et al., Dalton Trans 2006, doi 10.1039/b515889c:
         the H displacement "brought about through hydrogen bonding");
         theoretical scans span 0 to 60-70 degrees. There is no transferable
         value to copy.
      2. There is no direct observation of the dinuclear case IN THE PDB (the
         CSD was not consulted): of the 262 neutron structures, none has a
         solvent O bridging two real metals with its H/D modelled
         (`tools/validation/f191_neutron_census_mu_oh.py`). What IS
         observed (7 bridging alcohols, and the occupancy-0.1 candidate in
         6L46) is PYRAMIDAL, 43-72 degrees out of the plane.
      3. Picking ONE of the two water H introduces a sign (which side of the
         plane the H falls on) that the input does not determine. That is
         measured below: the pyramidal solution DEPENDS on the order of the
         two ions and the planar one does not, which is the reproducibility
         invariant that F188 closed. And the planar bisector is also the
         AVERAGE of the two mirror-image pyramidal ones, i.e. the symmetric
         representative of what is undetermined. That settles the SIDE, not
         the MAGNITUDE: the plane is the end of the range and the bias goes
         in a single direction (less pyramidal than the evidence suggests).
         It is stated, not hidden.

    The test pins down both geometries, the one used and the one discarded,
    so that the difference is measured rather than taken on faith."""
    from molechestra import water
    for amom in (90, 110, 130, 150):
        o, m1, m2 = _bridge_site(angle=amom)
        planar = water.hydrogens(o, [m1, m2], species="oh")[0]
        angle_sum = amom + _ang(m1, o, planar) + _ang(m2, o, planar)
        assert angle_sum == pytest.approx(360.0, abs=1e-6)       # trigonal planar
        # the pyramidal alternative, measured rather than taken on faith
        pyr = water.hydrogens(o, [m1, m2])[0]
        s2 = amom + _ang(m1, o, pyr) + _ang(m2, o, pyr)
        assert s2 < 360.0 - 1.0
        assert math.dist(pyr, m1) == pytest.approx(math.dist(pyr, m2),
                                                   abs=1e-12)
        assert _ang(m1, o, pyr) > 90.0 and _ang(m2, o, pyr) > 90.0
        # (3) the deciding reason: swapping the order of the two ions leaves
        # the planar bisector where it was and MIRRORS the pyramidal one.
        planar2 = water.hydrogens(o, [m2, m1], species="oh")[0]
        assert math.dist(planar, planar2) == pytest.approx(0.0, abs=1e-12)
        pyr2 = water.hydrogens(o, [m2, m1])[0]
        assert math.dist(pyr, pyr2) > 0.5       # the H jumps to the other side
        # and the average of the two mirror-image pyramidal ones IS the planar
        mid = [(a + b) / 2 for a, b in zip(pyr, pyr2)]
        length = math.dist(mid, o)
        unit = [o[k] + (mid[k] - o[k]) * water.R_OH / length for k in range(3)]
        assert math.dist(unit, planar) == pytest.approx(0.0, abs=1e-9)


def test_f191_a_terminal_metal_water_warns_and_stays_h2o(
        tmp_path, monkeypatch, caplog):
    """The case WITHOUT a source: a terminal water (a single ion). The pKa
    is set by the site, not by the metal (~7 in carbonic anhydrase II and 9.2
    in alcohol dehydrogenase, both Zn(II)), so molechestra does not decide it: it
    keeps the usual H2O and WARNS, with the ways out.

    It does not abort (F191 scientific review): aborting is for when a
    parameter that changes a number is missing, and for Vina 1 H and 2 H give
    the same score (measured in `tools/validation/f157_vina_water_h.py`)."""
    import logging

    from molechestra import s04_recprep
    caplog.set_level(logging.WARNING)
    ctx = _ctx(tmp_path, dock_waters="metal", metal_water=None)
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    s04_recprep.recprep(ctx)
    assert _n_h(ctx) == 2                       # still H2O
    txt = caplog.text
    assert "coordinates ONE ion" in txt and "9.2" in txt
    assert "--metal-water h2o" in txt and "--metal-water oh" in txt
    assert "--dock-waters none" in txt and "--zn-water" in txt


@pytest.mark.parametrize("elem", ["CD", "NI", "MN"])
def test_f191_a_bridge_of_a_metal_without_a_published_pka_warns(
        tmp_path, monkeypatch, caplog, elem):
    """The same bridge, with metals that are NOT in the automatic criterion:

      * Cd: measured and AMBIGUOUS (the same phosphotriesterase with Cd gives
        pKa 6.4-8.0, straddling pH 7.4; Aubert et al. 2004, Table 2);
      * Ni and Mn: the bridge is assigned as hydroxide in the crystal
        (urease, arginase) but there is NO pKa, and using the Zn one would
        transfer a number from one metal to another (which the source itself
        measures to shift by up to 1.8 units, three times the 0.6 margin
        there is at pH 7.4)."""
    import logging

    from molechestra import s04_recprep
    from molechestra.s04_recprep import MU_HYDROXIDE_METALS
    caplog.set_level(logging.WARNING)
    assert elem not in MU_HYDROXIDE_METALS
    ctx = _bridge_ctx(tmp_path, elem)[0]
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    s04_recprep.recprep(ctx)
    assert _n_h(ctx) == 2
    assert "no published pKa of the bridge" in caplog.text
    assert elem in caplog.text


def test_f191_auto_does_not_decide_three_ions(caplog):
    """[REPRO, scientific review] The criterion was `len(dentro) >= 2`, so a
    Zn mu3 water silently came out with ONE H, while MANUAL, PROJECT and the
    messages said the automatic mode does not cover 3 ions. And it is the case
    where extrapolating is least justified: the only cited pKa (6.8) is for a
    bridge between TWO, and an O touching 3 metals is considerably more
    acidic (oxo or hydroxide, 0 or 1 H). Now it goes to the WARNING, with the
    usual 2 H."""
    import logging

    from molechestra.s04_recprep import _species_of_each_water
    caplog.set_level(logging.WARNING)
    o, ms = _mu3_site()
    w = pdbio.Atom("ATOM", 1, "O", "WAT", "W", 1, *o, "O")
    ions = [_ion(m, 300 + k) for k, m in enumerate(ms, start=1)]
    # directly on the criterion: with 3 ions `recprep` ALSO aborts on the F188
    # geometric guard, which is another finding with its own test
    assert _species_of_each_water([w], [ions], "auto", 7.4) == ["h2o"]
    assert "bridges 3 ions" in caplog.text
    assert "oxo or hydroxide" in caplog.text
    # and with TWO of those same ions it does decide: what changes is the
    # number
    assert _species_of_each_water([w], [ions[:2]], "auto", 7.4) == ["oh"]


def test_f191_the_criterion_is_henderson_hasselbalch_with_the_cited_pka(
        tmp_path, monkeypatch, caplog):
    """The threshold is NOT new: OH- is the majority species if and only if
    pH > pKa, and the pKa is the HIGHEST of those cited for a Zn(II) bridge
    (6.8 in the biomimetic analogue; in the enzyme it is 5.7-6.2). At exactly
    pH 6.8 it is no longer enough and the user decides again.

    **Known limitation** (scientific review): just above the pKa the mixture
    is almost 50:50 and a single species is declared anyway. That is why the
    WARNING prints the Henderson-Hasselbalch percentage at the run's pH: the
    test requires it."""
    import logging

    from molechestra import s04_recprep
    from molechestra.s04_recprep import PKA_MU_HYDROXIDE
    assert PKA_MU_HYDROXIDE == 6.8
    for ph, hydroxide in ((PKA_MU_HYDROXIDE + 0.1, True),
                          (PKA_MU_HYDROXIDE, False)):
        caplog.clear()
        caplog.set_level(logging.WARNING)
        ctx = _bridge_ctx(tmp_path / f"ph{ph}", ph=ph)[0]
        monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
        s04_recprep.recprep(ctx)
        assert _n_h(ctx) == (1 if hydroxide else 2)
        if hydroxide:
            assert "56 %" in caplog.text        # the almost 50:50 mixture
        else:
            assert "is no longer the majority species" in caplog.text


def test_f191_h2o_is_the_previous_behaviour(tmp_path, monkeypatch):
    """--metal-water h2o is the explicit escape hatch: the same bridge with 2
    H, which is what molechestra did until F191 (and what F188 pins down for the
    geometry)."""
    from molechestra import s04_recprep
    ctx, o, (m1, m2) = _bridge_ctx(tmp_path, metal_water="h2o")
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    s04_recprep.recprep(ctx)
    hs = [(a.x, a.y, a.z) for a in pdbio.iter_atoms(ctx.paths.dock_waters_h)
          if a.element == "H"]
    assert len(hs) == 2
    for m in (m1, m2):
        for h in hs:
            assert math.dist(h, m) > math.dist(o, m)


def test_f191_oh_forces_the_hydroxide_but_leaves_bulk_water_alone(
        tmp_path, monkeypatch, caplog):
    """--metal-water oh: the first-shell water (terminal, a single Zn) enters
    with 1 H at M-O-H = 127.74 degrees (the same C2v idealisation of water,
    not the O-M axis) and the water that coordinates no ion keeps 2 H,
    because bulk water is not deprotonated at any working pH."""
    import logging

    from molechestra import water, s04_recprep
    caplog.set_level(logging.WARNING)
    ctx = _ctx(tmp_path, dock_waters="all", metal_water="oh")
    monkeypatch.setattr(s04_recprep, "run", _fake_obabel([]))
    s04_recprep.recprep(ctx)
    by_water = {}
    for a in pdbio.iter_atoms(ctx.paths.dock_waters_h):
        by_water.setdefault(a.resseq, []).append(a)
    assert sorted(len(v) for v in by_water.values()) == [2, 3]
    o, h = [v for v in by_water.values() if len(v) == 2][0]
    assert _ang(_ZN, (o.x, o.y, o.z), (h.x, h.y, h.z)) == pytest.approx(
        180 - water.ANG_HOH / 2, abs=0.01)
    assert "you asked for it" in caplog.text


def test_f191_bulk_water_is_never_built_as_hydroxide():
    """Guard in `water.hydrogens`: with no ion there is no hydroxide to
    build. Asking for one is a caller error, not a chemical option."""
    from molechestra import water
    with pytest.raises(ValueError, match="bulk water"):
        water.hydrogens((0.0, 0.0, 0.0), None, species="oh")
    with pytest.raises(ValueError, match="unknown solvent species"):
        water.hydrogens((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), species="oxo")


def test_f191_the_mu_hydroxide_introduces_no_new_number():
    """The single mu-hydroxide H is the bisector `b` that `_bridge_frame`
    already computed for the water, at the TIP3P r(O-H): i.e. the 2 water H
    'collapsed' onto their own bisector. It is checked against the frame,
    without re-deriving anything."""
    from molechestra import water
    for ang in (70, 90, 110, 150, 179):
        o, m1, m2 = _bridge_site(angle=ang)
        b, _ = water._bridge_frame(o, [m1, m2])
        expected = tuple(ok + water.R_OH * bk for ok, bk in zip(o, b))
        assert water.hydrogens(o, [m1, m2], species="oh") == [expected]
        # and it is the average of the 2 water H, normalised to r(O-H)
        h2o = water.hydrogens(o, [m1, m2])
        mean = [sum(h[i] - o[i] for h in h2o) / 2 for i in range(3)]
        n = math.dist(mean, (0, 0, 0))
        assert [o[i] + water.R_OH * mean[i] / n for i in range(3)] == \
            pytest.approx(list(expected), abs=1e-9)


def test_f191_the_flag_is_inherited_and_is_in_the_parser_and_the_gui():
    from molechestra import gui
    from molechestra.cli import build_parser
    from molechestra.state import STAGE_ARGS
    a = build_parser().parse_args(["recprep", "--metal-water", "oh"])
    assert a.metal_water == "oh"
    assert build_parser().parse_args(["recprep"]).metal_water is None
    with pytest.raises(SystemExit):
        build_parser().parse_args(["recprep", "--metal-water", "oxo"])
    assert "metal_water" in STAGE_ARGS["recprep"]
    assert "metal_water" in STAGE_ARGS["dock"]
    rules = gui.RULES["metal_water"]
    assert not all(c({"dock_waters": None}, "oh") for c, _ in rules)
    assert all(c({"dock_waters": "metal"}, "oh") for c, _ in rules)


def test_f191_a_misspelt_value_aborts_in_preflight():
    from molechestra.s04_recprep import check_dock_waters
    ctx = SimpleNamespace(args=SimpleNamespace(
        dock_waters="metal", keep_waters="site", metal_water="hidroxido"))
    with pytest.raises(PreflightError, match="does not exist"):
        check_dock_waters(ctx)


@pytest.mark.skipif(shutil.which("obabel") is None,
                    reason="needs Open Babel")
def test_f191_real_obabel_types_the_hydroxide_oa_with_a_single_hd(tmp_path):
    """With the real obabel: the water with 2 H comes out OA + 2 HD and the
    hydroxide with 1 H comes out OA + 1 HD.

    **Mind what this does NOT prove** (scientific review): both are
    `XS_TYPE_O_DA` for Vina (the donor is a boolean, `bonded_to_HD`) and,
    measured with AutoDock Vina 1.1.2, they give the SAME score (-0.23245 for
    both; +0.27276 with no H at all). So the extra H was not a non-existent
    donor: what F191 changes is the declared species, not the affinity."""
    from molechestra.s04_recprep import _waters_with_h
    from molechestra.shell import run
    for mode, expected in (("h2o", ["HD", "HD", "OA"]), ("oh", ["HD", "OA"])):
        ctx = _ctx(tmp_path / mode, dock_waters="metal", metal_water=mode)
        lines = _waters_with_h(ctx, [w for w in pdbio.iter_atoms(
            ctx.paths.waters_pdb) if (w.x, w.y, w.z) == _ZN_WATER])
        pdb = tmp_path / f"{mode}.pdb"
        pdb.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
        q = tmp_path / f"{mode}.pdbqt"
        run(["obabel", str(pdb), "-O", str(q), "-xr"], stage="test",
            tag="obabel")
        assert sorted(l.split()[-1] for l in q.read_text().splitlines()
                      if l.startswith(("ATOM", "HETATM"))) == expected


@pytest.mark.parametrize("lang", ["es", "en"])
def test_f191_methods_says_which_species_each_water_entered_as(tmp_path, lang):
    """The methods section always said "with both hydrogens": if any water
    entered as mu-hydroxide it must say so (and a pre-F191 state.json,
    without the key, still says both hydrogens)."""
    from molechestra import methods
    from molechestra.state import State

    def text(n, n_oh, has_key=True):
        st = State(tmp_path / f"{lang}{n}{n_oh}{has_key}")
        st.record("separate", extra={"crystal_waters": 2},
                  args=SimpleNamespace(keep_waters="site"))
        extra = {"dock_waters": "metal", "n_dock_waters": n}
        if has_key:
            extra["n_dock_waters_oh"] = n_oh
        st.record("recprep", extra=extra,
                  args=SimpleNamespace(dock_waters="metal"))
        st.record("dock", extra={"n_poses": 20},
                  args=SimpleNamespace(exhaustiveness=32))
        paragraphs, _ = methods._text(methods.Data(st.work, st.data, lang),
                                     lang)
        return " ".join(paragraphs)

    two_h = "dos hidrogenos" if lang == "es" else "both hydrogens"
    mu = "mu-hidroxido" if lang == "es" else "mu-hydroxide"
    assert two_h in text(2, 0) and mu not in text(2, 0)
    assert mu in text(2, 2) and two_h not in text(2, 2)
    mixed = text(2, 1)
    assert mu in mixed and ("el resto como H2O" in mixed
                             or "the rest as H2O" in mixed)
    assert two_h in text(2, 2, has_key=False)     # pre-F191 state.json


def test_f207_the_metal_water_help_says_what_auto_really_does():
    """F207: the --metal-water help promised two things the code does not do.

    It said that `auto` builds the mu-hydroxide in a "Zn/Ni/Mn dinuclear
    site" and that it "ABORTS where there is none". What was measured on
    the GPU station on 2026-11-19 on real structures (1F9Z, Ni(II) of glyoxalase I,
    4 first-shell waters; 3BOB, the native Cd(II) of CDCA1, 2 waters) is
    that it does NOT abort: it keeps the H2O and warns. And the F191
    scientific review had left `MU_HYDROXIDE_METALS = ("ZN",)`: neither Ni
    nor Mn enter the automatic mode.
    """
    from molechestra.cli import build_parser
    from molechestra.s04_recprep import MU_HYDROXIDE_METALS

    parser = build_parser()
    subs = next(a for a in parser._actions
                if isinstance(getattr(a, "choices", None), dict))
    rec = subs.choices["recprep"]
    action = next(a for a in rec._actions
                  if "--metal-water" in getattr(a, "option_strings", []))
    txt = action.help
    assert "ABORTA" not in txt, (
        "the help promises to abort and _species_of_each_water warns (F191/F207)")
    assert "AVISANDO" in txt or "WARNING" in txt
    # the automatic metals are the ones the code says, no more
    for metal in ("NI", "MN"):
        if metal not in MU_HYDROXIDE_METALS:
            assert metal.capitalize() not in txt.replace("Zn/Ni/Mn", ""), (
                f"the help names {metal} and auto does not cover it")
    assert "Zn" in txt
