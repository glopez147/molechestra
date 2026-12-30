"""Unit tests for molechestra's pure logic (no external binaries required).

They cover the deterministic pieces of the pipeline: column-based PDB parsing, Kabsch,
AMBER renaming rules, parsing of the cofactor map, water counting and the
N=round(waters/370) rule, parsing of RESIDUE_LABEL/POINTERS from the prmtop, nstlim, etc.

Run with: pytest tests/test_units.py
"""

import math
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from molechestra import pdbio
from molechestra.s02_protonate import SS_CUTOFF, _amber_name, _parse_res_state
from molechestra.s08_assemble import _parse_map
from molechestra.s09_tleap import _count_waters
from molechestra.s10_validate import _charge_from_prmtop, _natom_prmtop, _residue_labels
from molechestra.s11_mdinputs import _parse_seeds


# --------------------------------------------------------------------------- #
# pdbio: column-based parsing (fixed width)                                   #
# --------------------------------------------------------------------------- #
def test_pdb_fixed_columns():
    line = ("ATOM     12  CA  ALA A   3      11.104  13.207  10.567  "
            "1.00  0.00           C")
    a = pdbio.parse_atom(line)
    assert a.record == "ATOM"
    assert a.serial == 12
    assert a.name == "CA"
    assert a.resname == "ALA"
    assert a.chain == "A"
    assert a.resseq == 3
    assert math.isclose(a.x, 11.104, abs_tol=1e-3)
    assert math.isclose(a.z, 10.567, abs_tol=1e-3)
    assert a.element == "C"


def test_pdb_roundtrip(tmp_path):
    atoms = [
        pdbio.Atom("ATOM", 1, "N", "MET", "A", 1, 1.0, 2.0, 3.0, "N"),
        pdbio.Atom("ATOM", 2, "CA", "MET", "A", 1, 4.0, 5.0, 6.0, "C"),
        pdbio.Atom("ATOM", 3, "N", "GLY", "B", 2, 7.0, 8.0, 9.0, "N"),
    ]
    out = tmp_path / "x.pdb"
    pdbio.write_pdb(out, atoms)
    back = list(pdbio.iter_atoms(out))
    assert [b.name for b in back] == ["N", "CA", "N"]
    assert [b.resname for b in back] == ["MET", "MET", "GLY"]
    assert math.isclose(back[2].z, 9.0, abs_tol=1e-3)
    text = out.read_text()
    assert "TER" in text and text.rstrip().endswith("END")


def test_hetatm_names_wide():
    # 4-char name (e.g. C'N1 does not fit; use OA22) must be preserved
    a = pdbio.Atom("HETATM", 900, "OA22", "NPH", "A", 901, 0.0, 0.0, 0.0, "O")
    line = pdbio.format_atom(a)
    parsed = pdbio.parse_atom(line)
    assert parsed.name == "OA22"
    assert parsed.resname == "NPH"


# --------------------------------------------------------------------------- #
# AMBER renaming rules (stage 2)                                              #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("std,names,expected", [
    ("HIS", {"HD1"}, "HID"),
    ("HIS", {"HE2"}, "HIE"),
    ("HIS", {"HD1", "HE2"}, "HIP"),
    ("ASP", {"HD2"}, "ASH"),
    ("ASP", set(), "ASP"),
    ("GLU", {"HE2"}, "GLH"),
    ("GLU", set(), "GLU"),
    ("LYS", {"HZ1", "HZ2"}, "LYN"),          # < 3 HZ
    ("LYS", {"HZ1", "HZ2", "HZ3"}, "LYS"),   # 3 HZ
])
def test_amber_rename(std, names, expected):
    assert _amber_name(std, names, ("A", 1), set(), {}) == expected


def test_cys_disulfide_vs_thiolate():
    key = ("A", 10)
    # bridged -> CYX
    assert _amber_name("CYS", {"SG"}, key, {key}, {}) == "CYX"
    # no HG and not bridged -> CYM
    assert _amber_name("CYS", {"SG"}, key, set(), {}) == "CYM"
    # with HG and not bridged -> CYS
    assert _amber_name("CYS", {"SG", "HG"}, key, set(), {}) == "CYS"


def test_his_override_applies():
    key = ("A", 45)
    ov = _parse_res_state("A:45=HIP,A:75=HID")
    assert ov[("A", 45)] == "HIP"
    assert _amber_name("HIS", {"HD1"}, key, set(), ov) == "HIP"  # override wins


def test_ss_cutoff_value():
    assert SS_CUTOFF == 2.5


# --------------------------------------------------------------------------- #
# Cofactor map (stage 8)                                                      #
# --------------------------------------------------------------------------- #
def test_parse_cofactor_map(tmp_path):
    m = tmp_path / "c.map"
    m.write_text("# comentario\nC6N C6N   C5N C5N\nPN PN  OPN1 O1N\n")
    pairs = _parse_map(m)
    assert pairs[0] == ("C6N", "C6N")
    assert ("OPN1", "O1N") in pairs
    assert len(pairs) == 4


def test_reference_nadph_map_has_48_atoms():
    mp = Path(__file__).resolve().parents[1] / "molechestra" / "cofactors" / "nadph.map"
    pairs = _parse_map(mp)
    assert len(pairs) == 48, f"NADPH map should have 48 heavy atoms, it has {len(pairs)}"
    prep_names = [p[0] for p in pairs]
    assert "C4N" in prep_names            # centre atom
    assert prep_names[:3] == ["C6N", "C5N", "C4N"]


def test_parse_map_odd_tokens_raises(tmp_path):
    from molechestra.errors import StageError
    m = tmp_path / "bad.map"
    m.write_text("C6N C6N C5N\n")
    with pytest.raises(StageError):
        _parse_map(m)


# --------------------------------------------------------------------------- #
# Water count + N pairs rule (stage 9)                                        #
# --------------------------------------------------------------------------- #
def test_count_waters(tmp_path):
    lines = []
    for i in range(5):
        lines.append(pdbio.format_atom(
            pdbio.Atom("ATOM", i, "O", "WAT", "W", 1000 + i, 0.0, 0.0, 0.0, "O")))
        lines.append(pdbio.format_atom(
            pdbio.Atom("ATOM", i, "H1", "WAT", "W", 1000 + i, 0.0, 0.0, 0.0, "H")))
    f = tmp_path / "solv.pdb"
    f.write_text("\n".join(lines) + "\nEND\n")
    assert _count_waters(f) == 5


def test_nacl_pairs_rule():
    # N = round(salt_mM * waters / 55500) == round(waters/370) at 150 mM
    for nwat, expected in [(27380, 74), (27010, 73), (24790, 67), (9250, 25)]:
        N = round(150.0 * nwat / 55500.0)
        assert N == expected, f"waters={nwat}: {N} != {expected}"
        # equivalence with waters/370
        assert N == round(nwat / 370.0)


# --------------------------------------------------------------------------- #
# prmtop parsing (stage 10)                                                   #
# --------------------------------------------------------------------------- #
FAKE_PRMTOP = """%VERSION  VERSION_STAMP = V0001.000  DATE = 01/01/26
%FLAG POINTERS
%FORMAT(10I8)
       6       2       0       0       0       0       0       0       0       0
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
LIG NPH WAT WAT Na+ Cl-
%FLAG CHARGE
%FORMAT(5E16.8)
  1.82223000E+01 -1.82223000E+01  0.00000000E+00  0.00000000E+00  0.00000000E+00
  0.00000000E+00
"""


def test_residue_labels(tmp_path):
    f = tmp_path / "SYS.prmtop"
    f.write_text(FAKE_PRMTOP)
    labels = _residue_labels(f)
    assert labels.count("LIG") == 1
    assert labels.count("NPH") == 1
    assert labels.count("WAT") == 2
    assert labels.count("Na+") == 1
    assert labels.count("Cl-") == 1


def test_natom_prmtop(tmp_path):
    f = tmp_path / "SYS.prmtop"
    f.write_text(FAKE_PRMTOP)
    assert _natom_prmtop(f) == 6


def test_charge_from_prmtop(tmp_path):
    f = tmp_path / "SYS.prmtop"
    f.write_text(FAKE_PRMTOP)
    # +18.2223 and -18.2223 -> 0 after dividing by 18.2223
    assert abs(_charge_from_prmtop(f)) < 1e-6


# --------------------------------------------------------------------------- #
# md-inputs                                                                    #
# --------------------------------------------------------------------------- #
def test_parse_seeds():
    assert _parse_seeds("11111,22222,33333", 3) == [11111, 22222, 33333]
    assert _parse_seeds(None, 3) == [11111, 22222, 33333]
    # pads if there are too few
    assert len(_parse_seeds("100", 3)) == 3
    # trims if there are too many
    assert _parse_seeds("1,2,3,4", 2) == [1, 2]


def test_nstlim_30ns():
    # 30 ns / 0.002 ps = 15 000 000 steps (spec §9)
    prod_ns = 30.0
    nstlim = round(prod_ns * 1000.0 / 0.002)
    assert nstlim == 15_000_000


# --------------------------------------------------------------------------- #
# Kabsch (stage 7) - requires numpy                                           #
# --------------------------------------------------------------------------- #
def test_kabsch_recovers_known_transform():
    np = pytest.importorskip("numpy")
    from molechestra.s07_placepose import kabsch
    rng = np.random.default_rng(42)
    A = rng.random((8, 3))
    # known rotation (90 deg about z) + translation
    theta = np.pi / 2
    Rz = np.array([[np.cos(theta), -np.sin(theta), 0],
                   [np.sin(theta), np.cos(theta), 0],
                   [0, 0, 1]])
    t = np.array([5.0, -2.0, 1.0])
    B = A @ Rz.T + t
    R, cA, cB, rmsd = kabsch(A, B)
    A2 = (A - cA) @ R.T + cB
    assert rmsd < 1e-8
    assert np.allclose(A2, B, atol=1e-6)


# --------------------------------------------------------------------------- #
# fpocket: parsing info.txt, cavity geometry and box size                     #
# --------------------------------------------------------------------------- #
FPOCKET_INFO = """Pocket 1 :
\tScore : \t0.412
\tDruggability Score : \t0.011
\tNumber of Alpha Spheres : \t61
\tTotal SASA : \t120.5
\tVolume : \t1004.5

Pocket 2 :
\tScore : \t0.198
\tDruggability Score : \t0.003
\tNumber of Alpha Spheres : \t35
\tVolume : \t512.0
"""


def test_fpocket_info_parse(tmp_path):
    from molechestra.pockets import _parse_info
    f = tmp_path / "prot_info.txt"
    f.write_text(FPOCKET_INFO, encoding="utf-8")
    props = _parse_info(f)
    assert set(props) == {1, 2}
    assert props[1]["score"] == pytest.approx(0.412)
    assert props[1]["druggability"] == pytest.approx(0.011)
    assert props[1]["n_alpha"] == 61
    assert props[1]["volume"] == pytest.approx(1004.5)
    assert props[2]["score"] == pytest.approx(0.198)


def test_fpocket_info_missing_file_is_not_fatal(tmp_path):
    from molechestra.pockets import _parse_info
    assert _parse_info(tmp_path / "no_existe_info.txt") == {}


def test_fpocket_vert_pqr_coords(tmp_path):
    # PQR: the last 5 fields are x y z charge radius (variable widths)
    from molechestra.pockets import _pqr_coords
    pqr = tmp_path / "pocket0_vert.pqr"
    pqr.write_text(
        "ATOM      1  APOL STP   1       9.984  -5.309  20.271  0.000  3.297\n"
        "ATOM      2  POL  STP   1      11.984  -3.309  22.271  0.000  3.100\n"
        "REMARK ignorar esta linea\n", encoding="utf-8")
    coords = _pqr_coords(pqr)
    assert len(coords) == 2
    assert coords[0] == pytest.approx((9.984, -5.309, 20.271))


def test_pocket_box_is_clamped():
    from molechestra.pockets import MAX_BOX, MIN_BOX, _suggest_box
    # small cavity -> never below the protocol default (20 A)
    assert _suggest_box([3.0, 4.0, 5.0], 4.0) == [MIN_BOX] * 3
    # huge cavity -> capped from above
    assert _suggest_box([40.0, 40.0, 40.0], 4.0) == [MAX_BOX] * 3
    # intermediate case: extent + 2*pad
    assert _suggest_box([14.0, 15.0, 16.0], 4.0) == [22.0, 23.0, 24.0]


def test_pocket_file_index_parse():
    from molechestra.pockets import _num
    # fpocket numbers from 0 or from 1 depending on the version: both sort correctly
    assert _num("pocket0_vert.pqr") == 0
    assert _num("pocket12_atm.pdb") == 12
    assert sorted(["pocket10_vert.pqr", "pocket2_vert.pqr"], key=_num) == \
        ["pocket2_vert.pqr", "pocket10_vert.pqr"]


# --------------------------------------------------------------------------- #
# dock: candidate boxes (multi-cavity) and backward compatibility             #
# --------------------------------------------------------------------------- #
def test_dock_candidates_legacy_center_json():
    from molechestra.s05_dock import _candidates
    cands = _candidates({"center": [1.0, 2.0, 3.0], "source": "cofactor"})
    assert len(cands) == 1
    assert cands[0]["center"] == [1.0, 2.0, 3.0]
    assert cands[0]["rank"] == 1


def test_dock_candidates_multi():
    from molechestra.s05_dock import _candidates
    data = {"center": [0, 0, 0],
            "candidates": [{"rank": 1, "center": [0, 0, 0], "box": [20, 20, 20]},
                           {"rank": 2, "center": [5, 5, 5], "box": [22, 22, 22]}]}
    cands = _candidates(data)
    assert [c["rank"] for c in cands] == [1, 2]


def test_dock_multi_pocket_picks_best_affinity(tmp_path, monkeypatch):
    """With two candidate cavities, the one with the best affinity wins and its poses
    become the canonical ones (dock_out.pdbqt) for the rest of the pipeline."""
    import json as _json

    from molechestra import s05_dock
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    work = tmp_path / "work"
    work.mkdir()
    (work / "receptor.pdbqt").write_text("x", encoding="utf-8")
    (work / "lig.pdbqt").write_text("x", encoding="utf-8")
    (work / "center.json").write_text(_json.dumps({
        "center": [0, 0, 0],
        "candidates": [
            {"rank": 1, "center": [0, 0, 0], "box": [20, 20, 20],
             "source": "fpocket #1"},
            {"rank": 2, "center": [5, 5, 5], "box": [22, 22, 22],
             "source": "fpocket #2"}]}), encoding="utf-8")

    def fake_dock_one(receptor, ligand, center, box, dp, seed, out):
        out.write_text("POSES\n", encoding="utf-8")
        return [-6.1, -5.9] if center == [0, 0, 0] else [-8.4, -8.0]

    monkeypatch.setattr(s05_dock, "_dock_one", fake_dock_one)
    # 'legacy' = a single run per box, which is what this test exercises
    args = _Args(box=None, exhaustiveness=None, poses=None, seed=None, sf=None,
                 dock_preset="legacy")
    ctx = Ctx(args=args, paths=Paths(work), state=State(work), work=work)
    s05_dock.dock(ctx)

    compare = _json.loads((work / "dock_candidates.json").read_text())
    energies = _json.loads((work / "dock_energies.json").read_text())
    assert compare["chosen_rank"] == 2
    assert energies["box"] == [22, 22, 22]
    assert min(energies["affinities"]) == pytest.approx(-8.4)
    assert (work / "dock_out.pdbqt").exists()
    assert (work / "dock_out_pocket2.pdbqt").exists()


def test_dock_survives_a_failing_candidate(tmp_path, monkeypatch):
    """If one box fails (e.g. it falls outside the maps) the others carry on."""
    import json as _json

    from molechestra import s05_dock
    from molechestra.context import Ctx
    from molechestra.errors import StageError
    from molechestra.paths import Paths
    from molechestra.state import State

    work = tmp_path / "work"
    work.mkdir()
    (work / "receptor.pdbqt").write_text("x", encoding="utf-8")
    (work / "lig.pdbqt").write_text("x", encoding="utf-8")
    (work / "center.json").write_text(_json.dumps({
        "center": [0, 0, 0],
        "candidates": [{"rank": 1, "center": [0, 0, 0], "box": [20, 20, 20]},
                       {"rank": 2, "center": [5, 5, 5], "box": [20, 20, 20]}]}),
        encoding="utf-8")

    def flaky(receptor, ligand, center, box, dp, seed, out):
        if center == [0, 0, 0]:
            raise StageError("[dock] Vina failed: box outside the maps")
        out.write_text("POSES\n", encoding="utf-8")
        return [-7.0]

    monkeypatch.setattr(s05_dock, "_dock_one", flaky)
    args = _Args(box=None, exhaustiveness=None, poses=None, seed=None, sf=None,
                 dock_preset="legacy")
    ctx = Ctx(args=args, paths=Paths(work), state=State(work), work=work)
    s05_dock.dock(ctx)
    assert _json.loads((work / "dock_candidates.json").read_text())["chosen_rank"] == 2


# --------------------------------------------------------------------------- #
# Apo mode (protein without cofactor)                                         #
# --------------------------------------------------------------------------- #
class _Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_is_apo():
    from molechestra.context import is_apo
    assert is_apo(_Args(no_cofactor=True, cofactor_resname="NDP"))
    assert is_apo(_Args(no_cofactor=False, cofactor_resname=None))
    assert not is_apo(_Args(no_cofactor=False, cofactor_resname="NDP"))


def _ctx_for(work, **kw):
    """Minimal ctx to test predicates that look at the work dir."""
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State
    defaults = {"no_cofactor": False, "cofactor_resname": None,
                    "cof_reactive": None, "center_atom": None}
    defaults.update(kw)
    return Ctx(args=_Args(**defaults), paths=Paths(work), state=State(work),
               work=work)


# --- F2: the state of the work dir takes precedence over the flags (regression) #
def test_has_cofactor_prefers_disk_over_flags(tmp_path):
    from molechestra.context import has_cofactor
    work = tmp_path / "w"
    work.mkdir()
    cof = work / "cof_chains.json"

    # holo on disk, but the user did NOT repeat --cofactor-resname
    cof.write_text('[{"chain": "A", "file": "cof_A.pdb", "atoms": 48}]',
                   encoding="utf-8")
    assert has_cofactor(_ctx_for(work)) is True

    # apo on disk (empty list)
    cof.write_text("[]", encoding="utf-8")
    assert has_cofactor(_ctx_for(work)) is False

    # explicit --no-cofactor always wins
    cof.write_text('[{"chain": "A", "file": "cof_A.pdb", "atoms": 48}]',
                   encoding="utf-8")
    assert has_cofactor(_ctx_for(work, no_cofactor=True)) is False

    # no file (entered through an intermediate stage) -> the flags decide
    cof.unlink()
    assert has_cofactor(_ctx_for(work)) is False
    assert has_cofactor(_ctx_for(work, cofactor_resname="NDP")) is True

    # corrupt file -> does not crash, decides by flags
    cof.write_text("{no es json", encoding="utf-8")
    assert has_cofactor(_ctx_for(work, cofactor_resname="NDP")) is True


def test_placepose_keeps_distance_criterion_when_reentering_holo(tmp_path):
    """Regression: re-entering placepose without repeating --cofactor-resname must NOT
    lose the cofactor's reactive atom (and with it, the pose criterion)."""
    from molechestra.s07_placepose import _cof_reactive_xyz
    work = tmp_path / "w"
    work.mkdir()
    (work / "cof_chains.json").write_text(
        '[{"chain": "A", "file": "cof_A.pdb", "atoms": 1}]', encoding="utf-8")
    (work / "cof_A.pdb").write_text(
        "HETATM 3001  C4N NDP A 901       1.000   2.000   3.000"
        "  1.00  0.00           C\nTER\nEND\n", encoding="utf-8")

    assert _cof_reactive_xyz(_ctx_for(work)) == [1.0, 2.0, 3.0]
    # and in a genuinely apo work dir it still returns None
    (work / "cof_chains.json").write_text("[]", encoding="utf-8")
    assert _cof_reactive_xyz(_ctx_for(work)) is None


def test_tleap_cofactor_detection_uses_disk(tmp_path):
    from molechestra.s09_tleap import _has_cofactor
    work = tmp_path / "w"
    work.mkdir()
    (work / "cof_chains.json").write_text(
        '[{"chain": "A", "file": "cof_A.pdb", "atoms": 48}]', encoding="utf-8")
    assert _has_cofactor(_ctx_for(work)) is True          # even if flags are missing
    (work / "cof_chains.json").write_text("[]", encoding="utf-8")
    assert _has_cofactor(_ctx_for(work)) is False


# --- F3: environment.yml must not install '.' relative to the CWD ---------- #
def test_environment_yml_has_no_relative_editable_install():
    yml = (Path(__file__).resolve().parents[1] / "environment.yml").read_text(
        encoding="utf-8")
    activas = [l.strip() for l in yml.splitlines()
               if l.strip() and not l.strip().startswith("#")]
    assert not any(l.startswith("- -e .") or l == "-e ." for l in activas), (
        "pip resolves '.' against the CWD, not against the YAML: the package is "
        "installed by 'molechestra install' (or 'pip install -e .' from the repo)")


# --- F4: never two replicas with the same seed ------------------------------ #
@pytest.mark.parametrize("spec,replicas", [
    ("22222", 2), ("11111", 3), (None, 5), ("11111,22222", 4), (None, 3),
])
def test_seeds_are_never_duplicated(spec, replicas):
    from molechestra.s11_mdinputs import _parse_seeds
    seeds = _parse_seeds(spec, replicas)
    assert len(seeds) == replicas
    assert len(set(seeds)) == replicas, f"repeated seeds: {seeds}"


def test_seeds_respect_user_values():
    from molechestra.s11_mdinputs import _parse_seeds
    assert _parse_seeds("7,9,13", 3) == [7, 9, 13]
    assert _parse_seeds(None, 3) == [11111, 22222, 33333]   # default from §9
    assert _parse_seeds("7,7", 2) == [7, 7]   # explicit duplicate: warned about and respected


# --- F5: important HETATMs are not silently discarded ----------------------- #
def test_metal_het_aborts_with_actionable_message(tmp_path):
    from molechestra.errors import StageError
    from molechestra.s01_separate import _report_ignored_het
    ctx = _ctx_for(tmp_path, ignore_het=False)
    with pytest.raises(StageError) as e:
        _report_ignored_het(ctx, {"ZN": 2, "HOH": 120})
    msg = str(e.value)
    assert "ZN x2" in msg
    # F5: Zn is monatomic -> the way out is --keep-ions, not parameterising it
    assert "--ignore-het" in msg and "--keep-ions" in msg
    assert "is not supported" not in msg          # old message, no longer true


def test_cluster_message_points_to_published_params(tmp_path):
    from molechestra.errors import StageError
    from molechestra.s01_separate import _report_ignored_het
    with pytest.raises(StageError) as e:
        _report_ignored_het(_ctx_for(tmp_path, ignore_het=False), {"SF4": 8})
    msg = str(e.value)
    assert "--cofactor-resname SF4" in msg and "MCPB.py" in msg
    assert "--keep-ions" not in msg.split("SF4:")[1].split("*")[0]


@pytest.mark.parametrize("resname", ["F3S", "HEB", "CLF", "HG", "CU1"])
def test_metal_groups_missing_from_old_list_abort(tmp_path, resname):
    """F5 (2026-09-30): these were discarded with a mere warning."""
    from molechestra.errors import StageError
    from molechestra.s01_separate import _report_ignored_het
    with pytest.raises(StageError):
        _report_ignored_het(_ctx_for(tmp_path, ignore_het=False), {resname: 7})


def test_metal_detected_by_element_whatever_the_resname(tmp_path):
    """An unknown resname carrying an Fe must stop all the same."""
    from molechestra.errors import StageError
    from molechestra.s01_separate import _report_ignored_het
    ctx = _ctx_for(tmp_path, ignore_het=False)
    _report_ignored_het(ctx, {"XYZ": 5})                     # no metal: passes
    with pytest.raises(StageError) as e:
        _report_ignored_het(ctx, {"XYZ": 5}, {"XYZ"})
    assert "XYZ x5" in str(e.value)


def test_keep_ions_still_aborts_on_unsupported_metal(tmp_path):
    from molechestra.errors import StageError
    from molechestra.s01_separate import _report_ignored_het
    ctx = _ctx_for(tmp_path, ignore_het=False, keep_ions=True)
    _report_ignored_het(ctx, {"ZN": 1})                  # kept separately
    with pytest.raises(StageError):
        _report_ignored_het(ctx, {"ZN": 1, "FES": 4})


def test_is_metal_excludes_alkali_metals():
    from molechestra import pdbio
    from molechestra.s01_separate import is_metal
    def at(el):
        return pdbio.Atom("HETATM", 1, el, el, "A", 1, 0, 0, 0, el)
    assert is_metal(at("FE")) and is_metal(at("ZN")) and is_metal(at("Mo"))
    assert not is_metal(at("NA")) and not is_metal(at("K"))
    assert not is_metal(at("C")) and not is_metal(at(""))


def test_param_cofactor_with_metal_aborts_before_gaff(tmp_path):
    """F5: a haem requested as cofactor is not auto-parameterised (GAFF has no
    types for Fe and the metal's charge does not follow from the bonds)."""
    from molechestra.errors import StageError
    from molechestra.s06_param import _abort_if_cofactor_with_metal
    work = tmp_path / "w"
    work.mkdir()
    ctx = _ctx_for(work, cofactor_resname="HEM")
    ctx.paths.cof_raw("A").write_text(
        "HETATM    1 FE   HEM A 500       0.000   0.000   0.000  1.00  0.00          FE\n"
        "HETATM    2 NA   HEM A 500       2.000   0.000   0.000  1.00  0.00           N\n",
        encoding="utf-8")
    with pytest.raises(StageError) as e:
        _abort_if_cofactor_with_metal(ctx, "HEM")
    assert "FE" in str(e.value) and "--cofactor-lib" in str(e.value)
    # without a metal it says nothing
    ctx.paths.cof_raw("A").write_text(
        "HETATM    1 C1   NDP A 500       0.000   0.000   0.000  1.00  0.00           C\n",
        encoding="utf-8")
    _abort_if_cofactor_with_metal(ctx, "NDP")


def test_ignore_het_lets_it_through(tmp_path):
    from molechestra.s01_separate import _report_ignored_het
    _report_ignored_het(_ctx_for(tmp_path, ignore_het=True), {"ZN": 2})


def test_waters_and_plain_het_do_not_abort(tmp_path):
    from molechestra.s01_separate import _report_ignored_het
    ctx = _ctx_for(tmp_path, ignore_het=False)
    _report_ignored_het(ctx, {})                        # nothing to report
    _report_ignored_het(ctx, {"HOH": 340})              # waters: INFO only
    _report_ignored_het(ctx, {"GOL": 12, "SO4": 5})     # cryoprotectants: warning


def test_hem_is_treated_as_a_metal_group(tmp_path):
    from molechestra.errors import StageError
    from molechestra.s01_separate import _report_ignored_het
    with pytest.raises(StageError):
        _report_ignored_het(_ctx_for(tmp_path, ignore_het=False), {"HEM": 43})


def test_preflight_needs_fpocket_only_when_pocket_mode():
    from molechestra.preflight import needs_fpocket
    # apo without --center-on -> the centre comes from fpocket
    assert needs_fpocket(_Args(center_on=None, no_cofactor=True,
                               cofactor_resname=None))
    # apo but with a hand-set box -> fpocket is NOT needed
    assert not needs_fpocket(_Args(center_on="xyz", no_cofactor=True,
                                   cofactor_resname=None))
    # with cofactor -> not needed either
    assert not needs_fpocket(_Args(center_on=None, no_cofactor=False,
                                   cofactor_resname="NDP"))
    # explicitly requested even with a cofactor
    assert needs_fpocket(_Args(center_on="pocket", no_cofactor=False,
                               cofactor_resname="NDP"))


# --------------------------------------------------------------------------- #
# Parameter library (parameterise only once)                                  #
# --------------------------------------------------------------------------- #
def _fake_param_files(d: Path, resname="LIG"):
    # ethanol (CCO), which is the SMILES these entries are stored with in
    # the tests: since F238 the library requires the SMILES under which the
    # entry is indexed to describe the atoms it stores
    mol2 = d / f"{resname}.mol2"
    mol2.write_text("@<TRIPOS>ATOM\n"
                    "      1 C1  0.0 0.0 0.0 c3 1 LIG 0.0\n"
                    "      2 C2  1.5 0.0 0.0 c3 1 LIG 0.1\n"
                    "      3 O1  2.0 1.3 0.0 oh 1 LIG -0.6\n"
                    "      4 H1  0.0 1.0 0.0 hc 1 LIG 0.1\n"
                    "      5 H2  0.0 0.0 1.0 hc 1 LIG 0.1\n"
                    "      6 H3 -1.0 0.0 0.0 hc 1 LIG 0.1\n"
                    "      7 H4  1.5 0.0 1.0 h1 1 LIG 0.1\n"
                    "      8 H5  1.5 0.0 -1.0 h1 1 LIG 0.1\n"
                    "      9 H6  2.9 1.3 0.0 ho 1 LIG 0.4\n"
                    "@<TRIPOS>BOND\n", encoding="utf-8")
    frcmod = d / f"{resname}.frcmod"
    frcmod.write_text("remark goes here\n", encoding="utf-8")
    lib = d / f"{resname}.lib"
    lib.write_text("!!index array str\n", encoding="utf-8")
    return mol2, frcmod, lib


def test_ligand_key_is_stable_and_encodes_charge(tmp_path):
    from molechestra.paramcache import ParamLibrary
    ref = tmp_path / "lig_ref.pdb"
    ref.write_text("HETATM    1  C1  LIG A 901       0.000   0.000   0.000\n",
                   encoding="utf-8")
    k1, meta1 = ParamLibrary.ligand_key(resname="LIG", charge=1, ff="gaff",
                                        smiles=None, ref_pdb=ref)
    k2, _ = ParamLibrary.ligand_key(resname="LIG", charge=1, ff="gaff",
                                    smiles=None, ref_pdb=ref)
    k3, _ = ParamLibrary.ligand_key(resname="LIG", charge=-1, ff="gaff",
                                    smiles=None, ref_pdb=ref)
    k4, _ = ParamLibrary.ligand_key(resname="LIG", charge=1, ff="gaff2",
                                    smiles=None, ref_pdb=ref)
    assert k1 == k2                      # deterministic
    assert k1.endswith("-qp1-gaff")      # charge +1 encoded in the name
    assert k3.endswith("-qm1-gaff")      # charge -1 != charge +1
    assert k1 != k3 != k4 and k1 != k4   # ff and charge are part of the key
    assert meta1["ident_kind"] == "sha256(ref_pdb)"


def test_ligand_key_uses_inchikey_when_rdkit_available(tmp_path):
    pytest.importorskip("rdkit")
    from molechestra.paramcache import ParamLibrary
    # the same ligand written in two equivalent ways -> same key
    k1, meta = ParamLibrary.ligand_key(resname="LIG", charge=0, ff="gaff",
                                       smiles="c1ccccc1O")
    k2, _ = ParamLibrary.ligand_key(resname="LIG", charge=0, ff="gaff",
                                    smiles="Oc1ccccc1")
    assert k1 == k2
    assert meta["ident_kind"] == "inchikey"


def test_library_store_and_restore_roundtrip(tmp_path):
    from molechestra.paramcache import ParamLibrary
    src = tmp_path / "work"
    src.mkdir()
    mol2, frcmod, lib_f = _fake_param_files(src)
    library = ParamLibrary(tmp_path / "lib")

    assert library.find_ligand("KEY-1") is None          # cold cache
    library.store_ligand("KEY-1", {"resname": "LIG", "charge": 1, "ff": "gaff"},
                         mol2=mol2, frcmod=frcmod, lib=lib_f)

    entry = library.find_ligand("KEY-1")
    assert entry is not None and entry.complete
    assert entry.meta["atom_names"][:3] == ["C1", "C2", "O1"]  # those from the .lib
    assert entry.meta["n_atoms"] == 9

    dest = tmp_path / "work2"
    dest.mkdir()
    out = _fake_param_files(dest, resname="OTRO")[0].parent
    library.restore_ligand(entry, mol2=out / "LIG.mol2",
                           frcmod=out / "LIG.frcmod", lib=out / "LIG.lib")
    assert (out / "LIG.mol2").read_text() == mol2.read_text()
    assert (out / "LIG.lib").exists()


def test_library_incomplete_entry_forces_reparametrization(tmp_path):
    from molechestra.paramcache import ParamLibrary
    src = tmp_path / "work"
    src.mkdir()
    mol2, frcmod, lib_f = _fake_param_files(src)
    library = ParamLibrary(tmp_path / "lib")
    library.store_ligand("KEY-1", {"resname": "LIG", "charge": 0, "ff": "gaff"},
                         mol2=mol2, frcmod=frcmod, lib=lib_f)
    (library.ligands_dir / "KEY-1" / "LIG.frcmod").unlink()
    assert library.find_ligand("KEY-1") is None   # broken entry -> not reused


def test_cofactor_package_roundtrip_and_resolution(tmp_path):
    from molechestra.paramcache import ParamLibrary, resolve_cofactor_args
    prep = tmp_path / "x.prep"
    prep.write_text("prep real\n", encoding="utf-8")
    frcmod = tmp_path / "x.frcmod"
    frcmod.write_text("frcmod real\n", encoding="utf-8")
    cmap = tmp_path / "x.map"
    cmap.write_text("C4N C4N\n", encoding="utf-8")

    library = ParamLibrary(tmp_path / "lib")
    library.store_cofactor("mycof", prep=prep, frcmod=frcmod, cof_map=cmap,
                           lib_resname="NPH", charge=-4, reactive="C4N")
    # the listing includes what was registered + what ships with the package (nadph)
    assert "mycof" in [c["name"] for c in library.list_cofactors()]

    args = _Args(cofactor="mycof", params_dir=str(tmp_path / "lib"),
                 cofactor_prep=None, cofactor_lib=None, cofactor_frcmod=None,
                 cofactor_map=None, cofactor_lib_resname=None, cof_reactive=None)
    resolve_cofactor_args(args)
    assert args.cofactor_lib_resname == "NPH"
    assert args.cof_reactive == "C4N"
    assert Path(args.cofactor_prep).name == "mycof.prep"
    assert Path(args.cofactor_frcmod).exists()


def test_resolve_cofactor_does_not_override_console_flags(tmp_path):
    from molechestra.paramcache import ParamLibrary, resolve_cofactor_args
    prep = tmp_path / "x.prep"
    prep.write_text("prep\n", encoding="utf-8")
    ParamLibrary(tmp_path / "lib").store_cofactor(
        "mycof", prep=prep, lib_resname="NPH")
    args = _Args(cofactor="mycof", params_dir=str(tmp_path / "lib"),
                 cofactor_prep=None, cofactor_lib=None, cofactor_frcmod=None,
                 cofactor_map=None, cofactor_lib_resname="XXX",
                 cof_reactive=None)
    resolve_cofactor_args(args)
    assert args.cofactor_lib_resname == "XXX"     # the console always wins


def test_param_stage_reuses_library_instead_of_running_antechamber(tmp_path,
                                                                   monkeypatch):
    """The 2nd time the same ligand appears, 'param' must NOT run
    antechamber/sqm: it copies what is stored in the library."""
    pytest.importorskip("rdkit")
    from molechestra import s06_param
    from molechestra.context import Ctx
    from molechestra.paramcache import ParamLibrary
    from molechestra.paths import Paths
    from molechestra.state import State

    work = tmp_path / "work"
    work.mkdir()
    (work / "lig_ref.pdb").write_text(
        "HETATM    1  C1  LIG A 901       0.000   0.000   0.000\n",
        encoding="utf-8")

    smiles, charge, resname, ff = "CCO", 0, "LIG", "gaff"
    lib_root = tmp_path / "lib"
    key, meta = ParamLibrary.ligand_key(resname=resname, charge=charge, ff=ff,
                                        smiles=smiles)
    src = tmp_path / "prev"
    src.mkdir()
    mol2, frcmod, lib_f = _fake_param_files(src, resname=resname)
    ParamLibrary(lib_root).store_ligand(key, meta, mol2=mol2, frcmod=frcmod,
                                        lib=lib_f)

    def _boom(*args, **kwargs):        # antechamber/parmchk2/tleap must not run
        raise AssertionError("should not re-parameterise: there is a cached entry")

    monkeypatch.setattr(s06_param, "run_script", _boom)

    # ff='gaff' + AM1-BCC charges: it is the combination the entry was
    # stored with, and the one the library's historical entries use.
    args = _Args(resname=resname, ref_pdb=None, charge=None, gaff2=False,
                 ff_ligand="gaff", charge_model="bcc",
                 smiles=smiles, params_dir=str(lib_root), no_param_cache=False,
                 refresh_params=False, system_name="SYS")
    ctx = Ctx(args=args, paths=Paths(work, resname_lib=resname),
              state=State(work), work=work)
    ctx.state.set_meta(ligand_formal_charge=charge, ligand_smiles=smiles)

    s06_param.param(ctx)

    assert (work / "LIG.mol2").exists()
    assert (work / "LIG.frcmod").exists()
    assert (work / "LIG.lib").exists()
    entry = ctx.state.data["stages"]["param"]
    assert entry["extra"]["reused_from"]
    assert ctx.state.data["meta"]["param_reused"] is True


def test_param_also_reuses_with_the_default_gaff2_abcg2(tmp_path,
                                                            monkeypatch):
    """The same but with the default force field and charges: the key
    carries the charge-model suffix and must resolve all the same."""
    pytest.importorskip("rdkit")
    from molechestra import s06_param
    from molechestra.context import Ctx
    from molechestra.paramcache import ParamLibrary
    from molechestra.paths import Paths
    from molechestra.s06_param import ff_token, resolve_ligand_ff
    from molechestra.state import State

    work = tmp_path / "work"
    work.mkdir()
    (work / "lig_ref.pdb").write_text(
        "HETATM    1  C1  LIG A 901       0.000   0.000   0.000\n",
        encoding="utf-8")

    smiles, charge, resname = "CCO", 0, "LIG"
    args = _Args(resname=resname, ref_pdb=None, charge=None,
                 smiles=smiles, no_param_cache=False,
                 refresh_params=False, system_name="SYS")
    ff, cm = resolve_ligand_ff(args)
    assert (ff, cm) == ("gaff2", "abcg2")

    lib_root = tmp_path / "lib"
    args.params_dir = str(lib_root)
    key, meta = ParamLibrary.ligand_key(resname=resname, charge=charge,
                                        ff=ff_token(ff, cm), smiles=smiles)
    assert key.endswith("-gaff2-abcg2")
    src = tmp_path / "prev"
    src.mkdir()
    mol2, frcmod, lib_f = _fake_param_files(src, resname=resname)
    ParamLibrary(lib_root).store_ligand(key, meta, mol2=mol2, frcmod=frcmod,
                                        lib=lib_f)

    def _boom(*a, **k):
        raise AssertionError("should not re-parameterise: there is a cached entry")

    monkeypatch.setattr(s06_param, "run_script", _boom)
    ctx = Ctx(args=args, paths=Paths(work, resname_lib=resname),
              state=State(work), work=work)
    ctx.state.set_meta(ligand_formal_charge=charge, ligand_smiles=smiles)
    s06_param.param(ctx)
    assert ctx.state.data["meta"]["param_reused"] is True


def test_param_stage_without_cache_would_run_antechamber(tmp_path, monkeypatch):
    """With --no-param-cache the library is ignored (it re-parameterises)."""
    pytest.importorskip("rdkit")
    from molechestra import s06_param
    from molechestra.context import Ctx
    from molechestra.paramcache import ParamLibrary
    from molechestra.paths import Paths
    from molechestra.state import State

    work = tmp_path / "work"
    work.mkdir()
    (work / "lig_ref.pdb").write_text("HETATM    1  C1  LIG A 901\n",
                                      encoding="utf-8")
    lib_root = tmp_path / "lib"
    key, meta = ParamLibrary.ligand_key(resname="LIG", charge=0, ff="gaff",
                                        smiles="CCO")
    src = tmp_path / "prev"
    src.mkdir()
    m, f, l = _fake_param_files(src)
    ParamLibrary(lib_root).store_ligand(key, meta, mol2=m, frcmod=f, lib=l)

    calls = []
    monkeypatch.setattr(s06_param, "run_script",
                        lambda *a, **k: calls.append(k.get("name")))
    args = _Args(resname="LIG", ref_pdb=None, charge=None, gaff2=False,
                 smiles="CCO", params_dir=str(lib_root), no_param_cache=True,
                 refresh_params=False, system_name="SYS")
    ctx = Ctx(args=args, paths=Paths(work), state=State(work), work=work)
    ctx.state.set_meta(ligand_formal_charge=0, ligand_smiles="CCO")

    from molechestra.errors import StageError
    with pytest.raises(StageError):   # antechamber "ran" but left no mol2
        s06_param.param(ctx)
    assert calls == ["antechamber_LIG"]


def test_resolve_unknown_cofactor_raises(tmp_path):
    from molechestra.errors import PreflightError
    from molechestra.paramcache import resolve_cofactor_args
    args = _Args(cofactor="no-existe", params_dir=str(tmp_path))
    with pytest.raises(PreflightError):
        resolve_cofactor_args(args)


# --------------------------------------------------------------------------- #
# Error control: parameter placeholders never reach tleap                     #
# --------------------------------------------------------------------------- #
def test_placeholder_params_are_rejected(tmp_path):
    from molechestra.errors import PreflightError
    from molechestra.s09_tleap import _reject_placeholder
    fake = tmp_path / "nadph.prep"
    fake.write_text("# PLACEHOLDER - no son parametros reales\n", encoding="utf-8")
    with pytest.raises(PreflightError):
        _reject_placeholder(fake)
    real = tmp_path / "real.prep"
    real.write_text("  0    0    2\nNPH parametros de verdad\n", encoding="utf-8")
    _reject_placeholder(real)      # does not raise


def test_shipped_nadph_prep_is_still_a_placeholder():
    # if someone puts in the real parameters, this test warns that the
    # documentation must be updated (the example ones are deliberately NOT usable)
    shipped = Path(__file__).resolve().parents[1] / "molechestra" / "cofactors" / "nadph.prep"
    assert shipped.exists()
    assert "PLACEHOLDER" in shipped.read_text(encoding="utf-8",
                                              errors="replace").upper()


# --------------------------------------------------------------------------- #
# Tool inventory (install/doctor)                                             #
# --------------------------------------------------------------------------- #
def test_toolchain_includes_fpocket_from_conda_forge():
    """bioconda stopped publishing fpocket (only 'fpocketr' remains): it lives in
    conda-forge (checked against the real channels on 2026-09-09)."""
    from molechestra import toolchain
    fp = toolchain.by_key("fpocket")
    assert fp is not None
    assert fp.conda == "fpocket" and fp.channel == "conda-forge"
    assert fp.binary == "fpocket"
    assert "fpocket" in toolchain.env_yaml_text()


def test_toolchain_manual_tools_say_where_to_install():
    from molechestra import toolchain
    for tool in toolchain.MANUAL:
        assert tool.url and tool.where and tool.reason
        assert tool.manual is True
    # licensed Amber is the central case: GPU MD
    assert toolchain.by_key("amber").binary == "pmemd.cuda"


def test_toolchain_hint_points_to_the_installer():
    from molechestra import toolchain
    assert "conda-forge fpocket" in toolchain.hint("fpocket")
    assert "molechestra install" in toolchain.hint("fpocket")
    assert "MANUAL" in toolchain.hint("pmemd.cuda")


def test_cli_exposes_new_subcommands():
    from molechestra.cli import build_parser
    parser = build_parser()
    actions = [a for a in parser._actions if a.dest == "command"]
    names = set(actions[0].choices)
    assert {"install", "doctor", "pockets", "params"} <= names


def test_cli_parses_pocket_and_cache_flags():
    from molechestra.cli import build_parser
    args = build_parser().parse_args(
        ["all", "--no-cofactor", "--center-on", "pocket", "--pockets", "2",
         "--refresh-params", "--params-dir", "/tmp/lib"])
    assert args.no_cofactor and args.center_on == "pocket"
    assert args.pockets == 2 and args.refresh_params
    assert args.params_dir == "/tmp/lib"


# --------------------------------------------------------------------------- #
# Regressions from the first real run on the GPU station (2026-09-09)                #
# --------------------------------------------------------------------------- #
@pytest.mark.bash
def test_run_script_works_with_a_relative_work_dir(tmp_path, monkeypatch):
    """F17: run_script runs the .sh with cwd=work; if it was given the
    RELATIVE path, bash resolved it again against work ('systems/X/systems/X/...')
    and every stage with a relative -o died with exit 127."""
    import shutil as _shutil
    if _shutil.which("bash") is None:
        pytest.skip("no bash on PATH")
    from molechestra import shell

    work = tmp_path / "systems" / "S1"
    work.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    res = shell.run_script("echo hola > salida.txt",
                           stage="test", work=Path("systems/S1"), name="probe")
    assert res.returncode == 0
    assert (work / "salida.txt").read_text().strip() == "hola"
    assert (work / "scripts" / "probe.sh").exists()


@pytest.mark.bash
def test_run_script_on_a_disk_without_chmod(tmp_path, monkeypatch):
    """F77: on the lab server's NTFS (mounted without POSIX permissions) chmod gives EPERM and
    'analyze' died before running anything. The .sh is run with 'bash path',
    so the execute bit is not needed: it must not abort the stage."""
    from molechestra import shell

    def _no_permission(self, *a, **k):
        raise PermissionError(1, "Operation not permitted", str(self))
    monkeypatch.setattr(Path, "chmod", _no_permission)
    res = shell.run_script("echo hola > salida.txt", stage="test",
                           work=tmp_path, name="probe")
    assert res.returncode == 0
    assert (tmp_path / "salida.txt").read_text().strip() == "hola"


def test_make_executable_tolerates_eperm(tmp_path, monkeypatch, caplog):
    """F77: the scripts the user runs (run_replicas.sh, correr_modos.sh,
    run_gromacs.sh) do not abort either; a warning says to run them with bash."""
    from molechestra import shell
    f = tmp_path / "run_replicas.sh"
    f.write_text("echo\n")

    def _no_permission(self, *a, **k):
        raise PermissionError(1, "Operation not permitted", str(self))
    monkeypatch.setattr(Path, "chmod", _no_permission)
    with caplog.at_level("WARNING", logger="molechestra"):
        shell.make_executable(f)
    assert "bash run_replicas.sh" in caplog.text


def _copymode_no_permission(monkeypatch):
    """Simulates the lab server's NTFS (fuseblk, default_permissions): the data is
    copied but setting mode/times gives EPERM."""
    def _eperm(*a, **k):
        raise PermissionError(1, "Operation not permitted")
    monkeypatch.setattr(shutil, "copymode", _eperm)
    monkeypatch.setattr(shutil, "copystat", _eperm)


def test_restore_structure_on_disk_without_posix_permissions(tmp_path, monkeypatch):
    """F113: on the lab server's NTFS shutil.copy copied the data and then died in
    copymode: ligprep aborted when restoring the geometry from the library."""
    from molechestra.paramcache import ParamLibrary, STRUCT_FILES
    lib = ParamLibrary(tmp_path / "lib")
    srcs = []
    for n in STRUCT_FILES:
        f = tmp_path / f"src_{n}"
        f.write_text(f"contenido {n}\n")
        srcs.append(f)
    entry = lib.store_structure("k1", {}, sdf=srcs[0], ref_pdb=srcs[1],
                                pdbqt=srcs[2])
    _copymode_no_permission(monkeypatch)
    dsts = [tmp_path / "w" / n for n in STRUCT_FILES]
    dsts[0].parent.mkdir()
    lib.restore_structure(entry, sdf=dsts[0], ref_pdb=dsts[1], pdbqt=dsts[2])
    assert [d.read_text() for d in dsts] == [s.read_text() for s in srcs]


def _free_cu_site(tmp_path, d_nd1=2.05, d_sg=2.20, d_cl=2.4):
    """Protein with His117 (ND1 towards the Cu), Cys112 (SG towards the Cu) and a distant
    His with a Cl- 2.4 A from its NE2; the Cu and the Cl go in ions_xtal.pdb,
    as separate leaves them with --keep-ions (4AZU)."""
    from molechestra.pdbio import Atom, write_pdb
    A = lambda rec, n, rn, rs, x, el: Atom(rec, 0, n, rn, "A", rs, x, 0.0, 0.0, el)  # noqa: E731
    prot = [A("ATOM", "CB", "HIS", 117, -3.0, "C"), A("ATOM", "CG", "HIS", 117, -2.5, "C"),
            A("ATOM", "ND1", "HIS", 117, -d_nd1, "N"), A("ATOM", "NE2", "HIS", 117, -4.0, "N"),
            A("ATOM", "CB", "CYS", 112, 4.0, "C"), A("ATOM", "SG", "CYS", 112, d_sg, "S"),
            A("ATOM", "ND1", "HIS", 50, 30.0, "N"), A("ATOM", "NE2", "HIS", 50, 20.0 - d_cl, "N")]
    ions = [A("HETATM", "CU", "CU", 901, 0.0, "CU"), A("HETATM", "CL", "CL", 902, 20.0, "CL")]
    write_pdb(tmp_path / "protein_raw.pdb", prot)
    write_pdb(tmp_path / "ions_xtal.pdb", ions)
    return tmp_path / "protein_raw.pdb", tmp_path / "ions_xtal.pdb"


def test_his_and_cys_coordinating_a_nonbonded_metal_are_deprotonated(tmp_path):
    """F114: with --keep-ions (nonbonded model) protonate did not look at the metal:
    in 4AZU His117, which coordinates the Cu through ND1, ended up HID (HD1 1.17 A from
    the Cu) and Cys112 ended up CYS with HG. The coordinating N/S carries no H."""
    from molechestra.s02_protonate import _free_ions_coordinated
    prot, ions = _free_cu_site(tmp_path)
    free = _free_ions_coordinated(ions, prot)
    assert {k: v["estado"] for k, v in free.items()} == {
        ("A", 117): "HIE", ("A", 112): "CYM"}
    assert free[("A", 117)]["atom"] == "ND1"


def test_distant_free_ions_or_anion_do_not_change_protonation(tmp_path):
    """F114: beyond the first-shell cutoff (`generic_cutoff`, F189) or with
    an anion (Cl-) nothing is forced; without ions_xtal.pdb, neither."""
    from molechestra.s02_protonate import _free_ions_coordinated
    prot, ions = _free_cu_site(tmp_path, d_nd1=3.2, d_sg=3.5, d_cl=2.4)
    assert _free_ions_coordinated(ions, prot) == {}
    assert _free_ions_coordinated(tmp_path / "no_existe.pdb", prot) == {}


def test_res_state_against_an_n_coordinating_a_free_metal_is_ignored(tmp_path, caplog):
    """F114: as with bonded sites, a --res-state that puts an H on the
    coordinating atom is impossible: it warns and the site's state wins."""
    from molechestra.s02_protonate import _free_ions_coordinated, _force_free_ions
    prot, ions = _free_cu_site(tmp_path)
    override = {("A", 117): "HID"}
    with caplog.at_level("WARNING", logger="molechestra"):
        _force_free_ions(_free_ions_coordinated(ions, prot), override,
                             residues={("A", 117): [], ("A", 112): []}, bonded={})
    assert override == {("A", 117): "HIE", ("A", 112): "CYM"}
    assert "A117" in caplog.text and "HID" in caplog.text


def test_alkali_metal_near_a_cys_does_not_deprotonate_it(tmp_path, caplog):
    """F114 (review): Na+/K+/Li+ prefer O; an SG <= 2.8 A from a crystal 'Na+'
    is more probably a misassignment: it warns, nothing is forced."""
    from molechestra.pdbio import Atom, write_pdb
    from molechestra.s02_protonate import _free_ions_coordinated
    write_pdb(tmp_path / "p.pdb", [Atom("ATOM", 0, "SG", "CYS", "A", 5, 2.3, 0, 0, "S")])
    write_pdb(tmp_path / "i.pdb", [Atom("HETATM", 0, "NA", "NA", "A", 900, 0, 0, 0, "NA")])
    with caplog.at_level("WARNING", logger="molechestra"):
        assert _free_ions_coordinated(tmp_path / "i.pdb", tmp_path / "p.pdb") == {}
    assert "A5" in caplog.text and "--res-state" in caplog.text


def test_res_state_of_an_asp_coordinating_a_free_ion_is_respected():
    """F114 (review): a protonated carboxylate can coordinate through the
    carbonyl O; with Asp/Glu the console wins (without --res-state, ASP)."""
    from molechestra.s02_protonate import _force_free_ions
    lib = {("A", 30): {"clase": "D", "estado": "ASP", "atom": "OD1",
                       "metal": "CA", "dist": 2.4}}
    override = {("A", 30): "ASH"}
    _force_free_ions(lib, override, residues={("A", 30): []}, bonded={})
    assert override == {("A", 30): "ASH"}
    override = {}
    _force_free_ions(lib, override, residues={("A", 30): []}, bonded={})
    assert override == {("A", 30): "ASP"}


def test_receptor_without_h_on_coordinating_atom_and_crystal_ring(tmp_path):
    """F114 (review): the PDB with H (docking receptor) kept HD1 1.17 A from
    the Cu and, if pdb2pqr flipped the ring, the flipped geometry. The crystal
    is restored, the H follow the flip and the H of the coordinating atom is removed."""
    from molechestra.pdbio import Atom, write_pdb
    from molechestra.s02_protonate import (_restore_crystal_geometry,
                                      _no_h_on_coordinating)
    A = lambda n, x, y, el: Atom("ATOM", 0, n, "HIS", "A", 117, x, y, 0.0, el)  # noqa: E731
    crystal = [A("ND1", 1.0, 0.0, "N"), A("CD2", -1.0, 0.0, "C"),
               A("CE1", 1.0, 1.0, "C"), A("NE2", -1.0, 1.0, "N")]
    write_pdb(tmp_path / "raw.pdb", crystal)
    # pdb2pqr flipped the ring (ND1<->CD2, CE1<->NE2) and put H on "its" ND1 and NE2
    rotated = [A("ND1", -1.0, 0.0, "N"), A("CD2", 1.0, 0.0, "C"),
              A("CE1", -1.0, 1.0, "C"), A("NE2", 1.0, 1.0, "N"),
              A("HD1", -2.0, 0.0, "H"), A("HD2", 2.0, 0.0, "H"),
              A("HE2", 2.0, 1.0, "H"), A("HE1", -2.0, 1.0, "H")]
    residues = {("A", 117): rotated}
    coord = {("A", 117): {"atom": "ND1", "clase": "HE", "estado": "HIE"}}
    _restore_crystal_geometry(coord, residues, tmp_path / "raw.pdb")
    _no_h_on_coordinating(coord, residues)
    at = {a.name: (a.x, a.y) for a in residues[("A", 117)]}
    assert at["ND1"] == (1.0, 0.0) and "HD1" not in at
    # each H ended up next to the heavy atom with the same name
    assert at["HD2"] == (-2.0, 0.0) and at["HE2"] == (-2.0, 1.0)


def test_copy_tolerates_disk_without_posix_permissions(tmp_path, monkeypatch):
    """F113: shell.copy_file copies the content (to a file or a directory) even
    when permissions and times cannot be set."""
    from molechestra import shell
    src = tmp_path / "a.lib"
    src.write_text("x\n")
    (tmp_path / "d").mkdir()
    _copymode_no_permission(monkeypatch)
    assert shell.copy_file(src, tmp_path / "d") == tmp_path / "d" / "a.lib"
    assert shell.copy_file(src, tmp_path / "b.lib", metadata=True).read_text() == "x\n"
    assert (tmp_path / "d" / "a.lib").read_text() == "x\n"


def test_no_module_uses_shutil_copy_directly():
    """F113: every file copy goes through shell.copy_file (single source of
    truth); a stray shutil.copy/copy2 breaks again on the NTFS."""
    import re
    root = Path(__file__).resolve().parents[1] / "molechestra"
    bad_ones = [f"{p.name}:{i}" for p in root.rglob("*.py") if p.name != "shell.py"
             for i, l in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
             if re.search(r"shutil\.(copy2?|copytree)\(", l)]
    assert bad_ones == []


def test_copy_tree_ignores_and_tolerates_disk_without_permissions(tmp_path, monkeypatch):
    """F113: the pool's copytree does not die on the NTFS either, and honours 'logs'."""
    from molechestra import shell
    src = tmp_path / "base"
    (src / "logs").mkdir(parents=True)
    (src / "logs" / "x.log").write_text("l\n")
    (src / "sub").mkdir()
    (src / "sub" / "a.pdb").write_text("a\n")
    (src / "state.json").write_text("{}\n")
    _copymode_no_permission(monkeypatch)
    shell.copy_tree(src, tmp_path / "dest", ignore=("logs",))
    assert (tmp_path / "dest" / "sub" / "a.pdb").read_text() == "a\n"
    assert (tmp_path / "dest" / "state.json").exists()
    assert not (tmp_path / "dest" / "logs").exists()


def test_ligprep_pdb_does_not_duplicate_conect(tmp_path):
    """F18: with flavor=0 RDKit encodes the bond order by REPEATING the CONECT;
    antechamber reads each repetition as an extra single bond, does not perceive the
    double bonds and types everything sp3 (an indole comes out 'c3' instead of 'ca')."""
    Chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import AllChem

    m = Chem.AddHs(Chem.MolFromSmiles("C1=[NH+]CCc2c1[nH]c1ccccc21"))
    assert AllChem.EmbedMolecule(m, randomSeed=42) == 0
    out = tmp_path / "lig_ref.pdb"
    Chem.MolToPDBFile(m, str(out), flavor=8)

    pairs = []
    for line in out.read_text().splitlines():
        if line.startswith("CONECT"):
            f = line.split()
            for other in f[2:]:
                pairs.append(tuple(sorted((f[1], other))))
    assert pairs, "the reference PDB must carry CONECT"
    assert len(pairs) == len(set(pairs)), "duplicated CONECT -> antechamber types sp3"


def test_gaff_atom_types_are_translated_to_elements():
    """F19: antechamber writes GAFF types in the Sybyl column of the .mol2 and
    RDKit's parser aborts ('Element 'c3' not found')."""
    from molechestra.s07_placepose import _gaff_types_to_elements

    mol2 = ("@<TRIPOS>MOLECULE\nLIG\n 3 2 1 0 0\nSMALL\nbcc\n\n"
            "@<TRIPOS>ATOM\n"
            "      1 C1   0.0 0.0 0.0 ca  1 LIG -0.1\n"
            "      2 N1   1.4 0.0 0.0 nh  1 LIG -0.2\n"
            "      3 CL1  2.8 0.0 0.0 cl  1 LIG  0.3\n"
            "@<TRIPOS>BOND\n     1     1     2 1\n")
    types = [l.split()[5] for l in _gaff_types_to_elements(mol2).splitlines()
             if not l.startswith("@") and len(l.split()) >= 6
             and l.split()[0].isdigit()]
    assert types == ["C", "N", "Cl"]


def test_sybyl_types_are_left_alone():
    from molechestra.s07_placepose import _gaff_types_to_elements

    mol2 = ("@<TRIPOS>ATOM\n"
            "      1 C1   0.0 0.0 0.0 C.ar 1 LIG -0.1\n"
            "@<TRIPOS>BOND\n")
    assert "C.ar" in _gaff_types_to_elements(mol2)


# --------------------------------------------------------------------------- #
# F1: placepose must write the CONFORMATION of the docked pose                #
# --------------------------------------------------------------------------- #
def _dihedral(a, b, c, d):
    import numpy as np
    b0, b1, b2 = np.array(a) - np.array(b), np.array(c) - np.array(b), \
        np.array(d) - np.array(c)
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.degrees(np.arctan2(y, x)))


def _pdb_coords(path):
    xyz = []
    for line in Path(path).read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            xyz.append((float(line[30:38]), float(line[38:46]),
                        float(line[46:54])))
    return xyz


def test_placepose_writes_the_docked_conformation_not_the_reference(tmp_path):
    """The reference ligand (antechamber's conformer) and the pose are the
    same molecule with a different torsion: what is written must be the
    torsion of the POSE."""
    Chem = pytest.importorskip("rdkit.Chem")
    from types import SimpleNamespace

    import numpy as np
    from rdkit.Chem import AllChem, rdMolTransforms

    from molechestra.s07_placepose import _place_from_pose

    m = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    assert AllChem.EmbedMolecule(m, randomSeed=42) == 0
    AllChem.MMFFOptimizeMolecule(m)

    ref = Chem.Mol(m)
    rdMolTransforms.SetDihedralDeg(ref.GetConformer(), 0, 1, 2, 3, 60.0)
    pose = Chem.Mol(m)
    rdMolTransforms.SetDihedralDeg(pose.GetConformer(), 0, 1, 2, 3, 180.0)
    # and on top of that the pose is somewhere else in space (as it comes out of Vina)
    conf = pose.GetConformer()
    for i in range(pose.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(pos.x + 12.0,
                                                        pos.y - 5.0, pos.z + 3.0))

    ctx = SimpleNamespace(
        paths=SimpleNamespace(lig_pose=tmp_path / "LIG_pose.pdb"),
        args=SimpleNamespace(resname="LIG"))
    names = [f"{a.GetSymbol()}{i+1}" for i, a in enumerate(ref.GetAtoms())]

    placed = _place_from_pose(ctx, ref, pose, names, None,
                              np.eye(3), np.zeros(3), np.zeros(3))
    assert placed is not None

    xyz = _pdb_coords(ctx.paths.lig_pose)
    assert len(xyz) == ref.GetNumAtoms()
    tor = _dihedral(xyz[0], xyz[1], xyz[2], xyz[3])
    assert abs(abs(tor) - 180.0) < 5.0, (
        f"torsion {tor:.1f} deg was written; the pose's is 180 and that of the "
        f"parameterisation conformer 60")

    # and the coordinates are literally those of the pose (not a rotated copy)
    pc = pose.GetConformer()
    for i in range(pose.GetNumAtoms()):
        q = pc.GetAtomPosition(i)
        assert abs(xyz[i][0] - q.x) < 1e-3
        assert abs(xyz[i][1] - q.y) < 1e-3
        assert abs(xyz[i][2] - q.z) < 1e-3


def test_placepose_hard_check_rejects_a_pose_that_does_not_match(tmp_path):
    """F1's hard guard: if what is written does not reproduce the pose, it must abort
    instead of letting the MD start from another conformation."""
    Chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import AllChem

    from molechestra.errors import ValidationError
    from molechestra.s07_placepose import _check_placed_vs_pose

    m = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    assert AllChem.EmbedMolecule(m, randomSeed=42) == 0
    heavy = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1]
    conf = m.GetConformer()
    good = [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
               conf.GetAtomPosition(i).z] for i in range(m.GetNumAtoms())]

    mapping = tuple(range(len(heavy)))
    _check_placed_vs_pose(good, m, mapping)          # matches -> does not raise

    bad = [[c[0] + 3.0, c[1], c[2]] for c in good]
    with pytest.raises(ValidationError):
        _check_placed_vs_pose(bad, m, mapping)


# --------------------------------------------------------------------------- #
# Cofactor: parameterise with antechamber if missing, reuse if present        #
# --------------------------------------------------------------------------- #
def _cof_work(tmp_path, resname="NDP", with_h=True):
    """work dir with a separated cofactor (and its protonated version)."""
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "cof_chains.json").write_text(
        f'[{{"chain": "A", "file": "cof_A.pdb", "atoms": 3, '
        f'"resname": "{resname}"}}]', encoding="utf-8")
    (work / "cof_A.pdb").write_text(
        f"HETATM    1  C1  {resname} A 901       0.000   0.000   0.000"
        f"  1.00  0.00           C\n"
        f"HETATM    2  O1  {resname} A 901       1.400   0.000   0.000"
        f"  1.00  0.00           O\n", encoding="utf-8")
    if with_h:
        (work / "cofA_H.pdb").write_text(
            f"HETATM    1  C1  {resname} A 901       0.000   0.000   0.000"
            f"  1.00  0.00           C\n"
            f"HETATM    2  O1  {resname} A 901       1.400   0.000   0.000"
            f"  1.00  0.00           O\n"
            f"HETATM    3  H1  {resname} A 901       2.000   0.000   0.000"
            f"  1.00  0.00           H\n", encoding="utf-8")
    return work


def _cof_ctx(work, resname="NDP", **kw):
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    base = {"resname": "LIG", "cofactor_resname": resname,
                "cofactor_lib_resname": None, "cofactor_prep": None,
                "cofactor_lib": None, "cofactor_frcmod": None, "cofactor_map": None,
                "cofactor_charge": None, "cof_reactive": None, "center_atom": None,
                "no_cofactor": False, "no_cofactor_param": False, "gaff2": False,
                "no_param_cache": False, "refresh_params": False, "params_dir": None,
                "ph": None, "system_name": "SYS"}
    base.update(kw)
    args = _Args(**base)
    return Ctx(args=args, paths=Paths(work, resname_lib="LIG"),
               state=State(work), work=work)


def test_cofactor_key_identifies_the_species():
    from molechestra.paramcache import ParamLibrary

    k1 = ParamLibrary.cofactor_key(resname="NDP", charge=-4, ff="gaff",
                                   n_atoms=74)
    assert k1 == ParamLibrary.cofactor_key(resname="ndp", charge=-4, ff="gaff",
                                           n_atoms=74)
    # different charge, force field or number of atoms -> different key
    assert k1 != ParamLibrary.cofactor_key(resname="NDP", charge=-3, ff="gaff",
                                           n_atoms=74)
    assert k1 != ParamLibrary.cofactor_key(resname="NDP", charge=-4, ff="gaff2",
                                           n_atoms=74)
    assert k1 != ParamLibrary.cofactor_key(resname="NDP", charge=-4, ff="gaff",
                                           n_atoms=73)
    assert "m4" in k1                      # the negative charge stays readable


def test_cofactor_is_parametrized_when_the_library_does_not_have_it(tmp_path,
                                                                    monkeypatch):
    from molechestra import s06_param
    from molechestra.paramcache import ParamLibrary

    work = _cof_work(tmp_path)
    lib_root = tmp_path / "lib"
    ctx = _cof_ctx(work, params_dir=str(lib_root), cofactor_charge=-4)

    calls = []

    def _fake_antechamber(ctx_, *, ref, out_mol2, out_frcmod, out_lib, resname,
                          charge, gaff, tag, fmt="pdb", charge_model="abcg2",
                          resp=False):
        calls.append({"resname": resname, "charge": charge, "gaff": gaff,
                         "charge_model": charge_model, "resp": resp,
                         "ref": Path(ref).name, "fmt": fmt})
        _fake_param_files(out_mol2.parent, resname=resname)
        return charge_model, None

    monkeypatch.setattr(s06_param, "_run_antechamber", _fake_antechamber)
    s06_param.param_cofactor(ctx)

    assert len(calls) == 1, "it had to parameterise: the library is empty"
    assert calls[0]["charge"] == -4 and calls[0]["resname"] == "NDP"
    assert (work / "NDP.lib").exists() and (work / "NDP.frcmod").exists()

    # and it was STORED in the library, with its key
    key = ctx.state.data["meta"]["cofactor_param_key"]
    stored = ParamLibrary(lib_root).find_cofactor(key)
    assert stored is not None
    assert Path(stored["resolved"]["lib"]).exists()
    assert stored["charge"] == -4


def test_cofactor_is_reused_from_the_library_the_second_time(tmp_path,
                                                             monkeypatch):
    """This is what the user asked for: the cofactor folder is searched first;
    if it is there, those parameters are used and antechamber is not run again."""
    from molechestra import s06_param

    work = _cof_work(tmp_path)
    lib_root = tmp_path / "lib"

    # 1st time: parameterises and stores
    ctx1 = _cof_ctx(work, params_dir=str(lib_root), cofactor_charge=-4)
    monkeypatch.setattr(
        s06_param, "_run_antechamber",
        lambda ctx_, **kw: (_fake_param_files(kw["out_mol2"].parent,
                                              resname=kw["resname"]),
                            (kw["charge_model"], None))[1])
    s06_param.param_cofactor(ctx1)
    key = ctx1.state.data["meta"]["cofactor_param_key"]

    # 2nd time, in ANOTHER work dir: antechamber must not run
    work2 = _cof_work(tmp_path / "otro")
    ctx2 = _cof_ctx(work2, params_dir=str(lib_root), cofactor_charge=-4)

    def _boom(*a, **k):
        raise AssertionError("should not re-parameterise: it is in the library")

    monkeypatch.setattr(s06_param, "_run_antechamber", _boom)
    s06_param.param_cofactor(ctx2)

    assert (work2 / "NDP.lib").exists()
    assert ctx2.state.data["meta"]["cofactor_param_reused"] is True
    assert ctx2.state.data["meta"]["cofactor_param_key"] == key


def test_console_cofactor_params_win_over_parametrizing(tmp_path, monkeypatch):
    """The console always wins: with --cofactor-lib nothing is parameterised."""
    from molechestra import s06_param

    work = _cof_work(tmp_path)
    existing = tmp_path / "NPH.lib"
    existing.write_text("!!index array str\n", encoding="utf-8")
    ctx = _cof_ctx(work, cofactor_lib=str(existing),
                   params_dir=str(tmp_path / "lib"))

    monkeypatch.setattr(s06_param, "_run_antechamber",
                        lambda *a, **k: pytest.fail("should not have parameterised"))
    s06_param.param_cofactor(ctx)
    assert not (work / "NDP.lib").exists()


def test_apo_system_does_not_parametrize_any_cofactor(tmp_path, monkeypatch):
    from molechestra import s06_param

    work = tmp_path / "work"
    work.mkdir()
    (work / "cof_chains.json").write_text("[]", encoding="utf-8")
    ctx = _cof_ctx(work, cofactor_resname=None, no_cofactor=True)

    monkeypatch.setattr(s06_param, "_run_antechamber",
                        lambda *a, **k: pytest.fail("apo mode: nothing to do"))
    s06_param.param_cofactor(ctx)
    assert not list(work.glob("*.lib"))


def test_tleap_picks_up_the_cofactor_params_left_by_param(tmp_path):
    """tleap must find on its own the .lib/.frcmod left by 'param'."""
    from molechestra.s09_tleap import _auto_cofactor_files

    work = _cof_work(tmp_path)
    (work / "NDP.lib").write_text("!!index array str\n", encoding="utf-8")
    (work / "NDP.frcmod").write_text("remark\n", encoding="utf-8")
    ctx = _cof_ctx(work)
    ctx.state.set_meta(cofactor_lib_resname="NDP")

    lib, frc = _auto_cofactor_files(ctx)
    assert lib is not None and lib.name == "NDP.lib"
    assert frc is not None and frc.name == "NDP.frcmod"


def test_tleap_reports_nothing_when_there_are_no_cofactor_params(tmp_path):
    from molechestra.s09_tleap import _auto_cofactor_files

    work = _cof_work(tmp_path)
    ctx = _cof_ctx(work)
    assert _auto_cofactor_files(ctx) == (None, None)


# --------------------------------------------------------------------------- #
# mmCIF chemical dictionary: cofactor bond orders                             #
# --------------------------------------------------------------------------- #
CIF_5G6R = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "5G6R.cif"


def _skip_without_cif():
    if not CIF_5G6R.exists():
        pytest.skip("tests/fixtures/5G6R.cif is missing (reference structure)")


def test_ccd_reads_the_bond_orders_of_the_cofactor():
    _skip_without_cif()
    from molechestra import ccd

    bonds = ccd.component_bonds(CIF_5G6R, "NDP")
    assert len(bonds) > 50, "the RCSB CIF carries _chem_comp_bond for NDP"

    order = {(b["a1"], b["a2"]): b["order"] for b in bonds}
    order.update({(b["a2"], b["a1"]): b["order"] for b in bonds})
    # REDUCED nicotinamide (NADPH): C2N=C3N, C3N-C4N single, C5N=C6N
    assert order[("C2N", "C3N")] == 2
    assert order[("C3N", "C4N")] == 1
    assert order[("C4N", "C5N")] == 1
    assert order[("C5N", "C6N")] == 2


def test_nadph_protonation_and_charge_come_out_of_the_dictionary():
    """C4N sp3 with 2 H (it is the one that transfers the hydride) and total charge -4.
    Open Babel, perceiving from geometry, gives C4N sp2 with 1 H: the OXIDISED
    form. Hence the dictionary is read rather than guessed."""
    _skip_without_cif()
    from molechestra import ccd

    bonds = ccd.component_bonds(CIF_5G6R, "NDP")
    heavy = sorted({b["a1"] for b in bonds} | {b["a2"] for b in bonds})
    heavy = [n for n in heavy if not n.startswith("H")]
    atoms = [{"name": n, "element": n[0], "x": 0.0, "y": 0.0, "z": 0.0}
             for n in heavy]
    heavy_bonds = [b for b in bonds
                   if not b["a1"].startswith("H") and not b["a2"].startswith("H")]

    info, charge = ccd.protonation_from_bonds(atoms, heavy_bonds)
    assert info["C4N"]["nH"] == 2, "C4N is sp3 in NADPH"
    assert info["C2N"]["nH"] == 1 and info["C6N"]["nH"] == 1
    assert info["N7N"]["nH"] == 2, "primary amide"
    assert info["N1N"]["charge"] == 0 and info["N1N"]["nH"] == 0
    assert info["O3B"]["nH"] == 1, "ribose hydroxyl"
    # the phosphate has one double O (neutral) and one single terminal O (anionic)
    assert info["O1A"]["charge"] == 0, "O1A is the P=O"
    assert info["O2A"]["charge"] == -1, "phosphate deprotonated at physiological pH"
    assert info["O5B"]["charge"] == 0 and info["O5B"]["nH"] == 0, "ester"
    assert charge == -4, f"NADPH at pH 7.4 is -4, got {charge}"


def test_mol2_from_component_writes_orders_and_pdb_names():
    from molechestra import ccd

    atoms = [{"name": "C1", "element": "C", "x": 0.0, "y": 0.0, "z": 0.0},
             {"name": "O1", "element": "O", "x": 1.2, "y": 0.0, "z": 0.0}]
    bonds = [{"a1": "C1", "a2": "O1", "order": 2}]
    hs = [{"name": "H1", "element": "H", "x": -1.0, "y": 0.0, "z": 0.0}]
    hb = [{"a1": "C1", "a2": "H1", "order": 1}]

    txt = ccd.mol2_from_component(atoms, bonds, resname="XXX", hydrogens=hs,
                                  h_bonds=hb)
    assert "@<TRIPOS>ATOM" in txt and "@<TRIPOS>BOND" in txt
    lines = txt.splitlines()
    at = [l.split() for l in lines
          if l[:1].isspace() and len(l.split()) >= 6 and l.split()[0].isdigit()]
    assert [x[1] for x in at[:3]] == ["C1", "O1", "H1"]   # PDB names
    block = txt.split("@<TRIPOS>BOND")[1].strip().splitlines()
    assert block[0].split()[-1] == "2"                   # the double bond
    assert block[1].split()[-1] == "1"


def test_carboxylate_oxygens_are_deprotonated():
    from molechestra import ccd

    atoms = [{"name": n, "element": n[0], "x": 0.0, "y": 0.0, "z": 0.0}
             for n in ("C1", "O1", "O2", "C2")]
    bonds = [{"a1": "C1", "a2": "O1", "order": 2},
             {"a1": "C1", "a2": "O2", "order": 1},
             {"a1": "C1", "a2": "C2", "order": 1}]
    info, charge = ccd.protonation_from_bonds(atoms, bonds)
    assert info["O2"]["charge"] == -1 and info["O2"]["nH"] == 0
    assert info["O1"]["charge"] == 0
    assert info["C2"]["nH"] == 3          # methyl
    assert charge == -1


# --------------------------------------------------------------------------- #
# F9: the ligand must fit in the docking box                                  #
# --------------------------------------------------------------------------- #
def _linear_pdbqt(path, length):
    """Ligand of 2 atoms `length` A apart."""
    path.write_text(
        f"ATOM      1  C   LIG A   1    {0.0:8.3f}{0.0:8.3f}{0.0:8.3f}\n"
        f"ATOM      2  C   LIG A   1    {length:8.3f}{0.0:8.3f}{0.0:8.3f}\n",
        encoding="utf-8")
    return path


def test_ligand_extent_is_the_longest_distance(tmp_path):
    from molechestra.s05_dock import _ligand_extent
    lig = _linear_pdbqt(tmp_path / "lig.pdbqt", 12.0)
    assert abs(_ligand_extent(lig) - 12.0) < 1e-6


def test_dock_aborts_if_the_ligand_does_not_fit_in_the_box(tmp_path):
    from molechestra.errors import PreflightError
    from molechestra.s05_dock import _check_ligand_fits

    lig = _linear_pdbqt(tmp_path / "lig.pdbqt", 25.0)
    with pytest.raises(PreflightError) as e:
        _check_ligand_fits(lig, [20.0, 20.0, 20.0], 1)
    assert "does not fit" in str(e.value) and "--box" in str(e.value)


def test_dock_warns_when_the_box_is_tight(tmp_path, caplog):
    from molechestra.s05_dock import _check_ligand_fits

    lig = _linear_pdbqt(tmp_path / "lig.pdbqt", 18.0)
    with caplog.at_level("WARNING", logger="molechestra"):
        _check_ligand_fits(lig, [20.0, 20.0, 20.0], 1)   # 18 + 4 > 20 -> warning
    assert any("tight" in r.getMessage() for r in caplog.records)


def test_dock_is_quiet_when_the_box_is_roomy(tmp_path, caplog):
    from molechestra.s05_dock import _check_ligand_fits

    lig = _linear_pdbqt(tmp_path / "lig.pdbqt", 8.0)
    with caplog.at_level("WARNING", logger="molechestra"):
        _check_ligand_fits(lig, [20.0, 20.0, 20.0], 1)
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


# --------------------------------------------------------------------------- #
# F8: altLoc and insertion codes                                              #
# --------------------------------------------------------------------------- #
def test_altloc_and_icode_are_parsed():
    line = ("ATOM     12  CA BSER A  52A     11.104  13.207  10.567  "
            "0.40 20.00           C  ")
    a = pdbio.parse_atom(line)
    assert a.altloc == "B" and a.icode == "A"
    assert a.resseq == 52 and a.name == "CA"


def test_iter_atoms_keeps_one_conformation_per_atom(tmp_path):
    """Without this, a disordered residue enters the complex TWICE."""
    pdb = tmp_path / "alt.pdb"
    pdb.write_text(
        "ATOM      1  N   SER A  52      11.104  13.207  10.567  1.00  0.00           N\n"
        "ATOM      2  CA ASER A  52      12.104  13.207  10.567  0.60  0.00           C\n"
        "ATOM      3  CA BSER A  52      12.504  13.607  10.967  0.40  0.00           C\n"
        "ATOM      4  C   SER A  52      13.104  13.207  10.567  1.00  0.00           C\n",
        encoding="utf-8")
    names = [a.name for a in pdbio.iter_atoms(pdb)]
    assert names == ["N", "CA", "C"], "conformation B is the same CA"
    assert len(list(pdbio.iter_atoms(pdb, keep_altloc=True))) == 4


def test_residue_key_separates_insertion_codes():
    a = pdbio.parse_atom(
        "ATOM      1  CA  SER A  52      0.000   0.000   0.000  1.00  0.00           C")
    b = pdbio.parse_atom(
        "ATOM      2  CA  GLY A  52A     1.000   0.000   0.000  1.00  0.00           C")
    assert pdbio.residue_key(a) != pdbio.residue_key(b)


# --------------------------------------------------------------------------- #
# F6: chain gaps                                                              #
# --------------------------------------------------------------------------- #
def _chain_pdb(path, gap=False):
    """Two consecutive residues; with gap=True C(i)-N(i+1) is 8 A apart."""
    dx = 8.0 if gap else 1.33
    path.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  C   ALA A   1       2.000   0.000   0.000  1.00  0.00           C\n"
        f"ATOM      4  N   GLY A   {'9' if gap else '2'}    "
        f"{2.000 + dx:8.3f}   0.000   0.000  1.00  0.00           N\n"
        f"ATOM      5  CA  GLY A   {'9' if gap else '2'}    "
        f"{3.400 + dx:8.3f}   0.000   0.000  1.00  0.00           C\n",
        encoding="utf-8")
    return path


def test_chain_gap_is_detected(tmp_path):
    from molechestra.s09_tleap import find_chain_gaps

    assert find_chain_gaps(_chain_pdb(tmp_path / "ok.pdb")) == []
    gaps = find_chain_gaps(_chain_pdb(tmp_path / "gap.pdb", gap=True))
    assert len(gaps) == 1
    assert gaps[0]["chain"] == "A"
    assert gaps[0]["dist"] > 2.0
    assert gaps[0]["salto"] == 7          # from residue 1 to 9: 7 are missing


def test_chain_gap_can_abort(tmp_path):
    from molechestra.errors import ValidationError
    from molechestra.s09_tleap import _check_chain_gaps

    work = tmp_path / "w"
    work.mkdir()
    _chain_pdb(work / "complex.pdb", gap=True)
    ctx = _ctx_for(work, on_gaps="abort")
    with pytest.raises(ValidationError) as e:
        _check_chain_gaps(ctx)
    assert "chain gap" in str(e.value)


def test_chain_gap_only_warns_by_default(tmp_path, caplog):
    from molechestra.s09_tleap import _check_chain_gaps

    work = tmp_path / "w2"
    work.mkdir()
    _chain_pdb(work / "complex.pdb", gap=True)
    ctx = _ctx_for(work, on_gaps=None)
    with caplog.at_level("WARNING", logger="molechestra"):
        _check_chain_gaps(ctx)
    assert any("chain gap" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------- #
# F10: --n-lig-copies must not write overlapping copies                       #
# --------------------------------------------------------------------------- #
def _fake_lig_atoms():
    return [pdbio.Atom("HETATM", 1, "C1", "LIG", "L", 801, 0.0, 0.0, 0.0, "C"),
            pdbio.Atom("HETATM", 2, "C2", "LIG", "L", 801, 1.5, 0.0, 0.0, "C"),
            pdbio.Atom("HETATM", 3, "C3", "LIG", "L", 801, 0.0, 1.5, 0.0, "C")]


def test_one_copy_is_the_pose_itself(tmp_path):
    from molechestra.s08_assemble import _ligand_copies

    work = tmp_path / "w"
    work.mkdir()
    ctx = _ctx_for(work)
    copies = _ligand_copies(ctx, _fake_lig_atoms(), 1, ["A"])
    assert len(copies) == 1
    assert copies[0][1] == (1.5, 0.0, 0.0)


def test_more_copies_than_sites_is_an_error(tmp_path):
    from molechestra.errors import PreflightError
    from molechestra.s08_assemble import _ligand_copies

    work = tmp_path / "w2"
    work.mkdir()
    ctx = _ctx_for(work)
    with pytest.raises(PreflightError) as e:
        _ligand_copies(ctx, _fake_lig_atoms(), 2, ["A"])
    assert "superimposed" in str(e.value)


def test_second_copy_lands_on_the_second_site(tmp_path):
    """With two cofactor copies, the 2nd ligand copy goes to the 2nd site."""
    pytest.importorskip("numpy")
    from molechestra.s08_assemble import _ligand_copies

    work = tmp_path / "w3"
    work.mkdir()
    # cofactor A at the origin; cofactor B translated 30 A along x
    for chain, dx in (("A", 0.0), ("B", 30.0)):
        (work / f"cof_{chain}.pdb").write_text(
            f"HETATM    1  P1  NDP {chain} 901    {dx:8.3f}   0.000   0.000"
            f"  1.00  0.00           P\n"
            f"HETATM    2  P2  NDP {chain} 901    {dx + 5:8.3f}   0.000   0.000"
            f"  1.00  0.00           P\n"
            f"HETATM    3  P3  NDP {chain} 901    {dx:8.3f}   5.000   0.000"
            f"  1.00  0.00           P\n"
            f"HETATM    4  P4  NDP {chain} 901    {dx:8.3f}   0.000   5.000"
            f"  1.00  0.00           P\n", encoding="utf-8")
    ctx = _ctx_for(work)
    copies = _ligand_copies(ctx, _fake_lig_atoms(), 2, ["A", "B"])
    assert len(copies) == 2
    # the 2nd copy is ~30 A away, not on top of the 1st
    assert abs(copies[1][0][0] - 30.0) < 0.01
    assert abs(copies[1][0][1]) < 0.01


# --------------------------------------------------------------------------- #
# Integer total charge: antechamber's rounding residue                        #
# --------------------------------------------------------------------------- #
def _mol2_with_charges(path, charges):
    lines = ["@<TRIPOS>MOLECULE", "LIG", f" {len(charges)} 0 1 0 0", "SMALL",
              "bcc", "", "@<TRIPOS>ATOM"]
    for i, q in enumerate(charges, 1):
        lines.append(f"{i:>7} C{i:<7}{0.0:>10.4f}{0.0:>10.4f}{0.0:>10.4f} "
                      f"{'c3':<6}{1:>4} {'LIG':<8}{q:>10.6f}")
    lines.append("@<TRIPOS>BOND")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _mol2_sum(path):
    total, inside = 0.0, False
    for l in Path(path).read_text().splitlines():
        if l.startswith("@<TRIPOS>ATOM"):
            inside = True
            continue
        if l.startswith("@<TRIPOS>"):
            inside = False
            continue
        if inside and len(l.split()) >= 9:
            total += float(l.split()[8])
    return total


def test_rounding_residue_is_spread_over_the_atoms(tmp_path):
    """antechamber leaves -4.003001 instead of -4: with two cofactor copies the
    system is not neutral and 'validate' rejects it."""
    from molechestra.s06_param import fix_mol2_charges

    mol2 = _mol2_with_charges(tmp_path / "NDP.mol2", [-1.001, -1.001, -1.001, -1.0])
    previous = fix_mol2_charges(mol2, -4, tag="test")
    assert abs(previous - (-4.003)) < 1e-6
    assert abs(_mol2_sum(mol2) - (-4.0)) < 1e-9


def test_exact_charges_are_left_alone(tmp_path):
    from molechestra.s06_param import fix_mol2_charges

    mol2 = _mol2_with_charges(tmp_path / "LIG.mol2", [0.5, 0.5])
    before = mol2.read_text()
    fix_mol2_charges(mol2, 1, tag="test")
    assert mol2.read_text() == before


def test_a_big_charge_deviation_is_an_error_not_a_rounding(tmp_path):
    """If the sum is off by half an electron, -nc is wrong: it is not papered over."""
    from molechestra.errors import ValidationError
    from molechestra.s06_param import fix_mol2_charges

    mol2 = _mol2_with_charges(tmp_path / "X.mol2", [0.0, 0.0])
    with pytest.raises(ValidationError) as e:
        fix_mol2_charges(mol2, -1, tag="test")
    assert "not rounding" in str(e.value)


# --------------------------------------------------------------------------- #
# F16: details that silently corrupted runs                                   #
# --------------------------------------------------------------------------- #
def test_staging_does_not_overwrite_a_different_file_with_the_same_name(tmp_path):
    from molechestra.s09_tleap import _stage_into_work

    work = tmp_path / "w"
    work.mkdir()
    a = tmp_path / "uno" / "cof.frcmod"
    b = tmp_path / "dos" / "cof.frcmod"
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_text("parametros A\n", encoding="utf-8")
    b.write_text("parametros B\n", encoding="utf-8")

    n1 = _stage_into_work(a, work)
    n2 = _stage_into_work(b, work)
    assert n1 != n2, "the second must not overwrite the first"
    assert (work / n1).read_text() == "parametros A\n"
    assert (work / n2).read_text() == "parametros B\n"


def test_staging_the_same_content_twice_reuses_the_name(tmp_path):
    from molechestra.s09_tleap import _stage_into_work

    work = tmp_path / "w2"
    work.mkdir()
    a = tmp_path / "x" / "cof.frcmod"
    a.parent.mkdir()
    a.write_text("iguales\n", encoding="utf-8")
    assert _stage_into_work(a, work) == _stage_into_work(a, work) == "cof.frcmod"


def test_cli_has_regen_inputs_flag():
    """The flag run_md consulted but that did not exist in the parser."""
    from molechestra.cli import build_parser

    args = build_parser().parse_args(["run", "--regen-inputs"])
    assert args.regen_inputs is True
    assert build_parser().parse_args(["run"]).regen_inputs is False


def test_heat_input_temperature_matches_the_ramp(tmp_path):
    """F14: temp0 must be the temperature at which the ramp ends.

    It is checked on the RENDERED heat.in, not on the template: since the
    temperature became configurable (--temp) the template carries a placeholder.
    """
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    md_inputs(_md_inputs_ctx(work))
    text = (work / "heat.in").read_text(encoding="utf-8")
    assert "temp0=300.0" in text
    assert "value2=300.0" in text
    assert "310" not in text

    # and the ramp follows the requested --temp
    other = tmp_path / "sys310"
    other.mkdir()
    md_inputs(_md_inputs_ctx(other, temp=310.0))
    hot = (other / "heat.in").read_text(encoding="utf-8")
    assert "temp0=310.0" in hot and "value2=310.0" in hot


# --------------------------------------------------------------------------- #
# F11: the library versions the environment each entry was generated with     #
# --------------------------------------------------------------------------- #
def test_fingerprint_records_versions_and_seed():
    from molechestra.paramcache import environment_fingerprint

    h = environment_fingerprint()
    assert h["embed_seed"] == 42          # the same seed ligprep uses
    assert h["mdprep"]
    assert set(h) >= {"mdprep", "rdkit", "antechamber", "embed_seed"}


def test_fingerprint_comparison_flags_only_real_changes():
    from molechestra.paramcache import compare_fingerprints

    base = {"mdprep": "0.1.0", "rdkit": "2024.03.1", "antechamber": "22",
            "embed_seed": 42}
    assert compare_fingerprints(base, dict(base)) == []
    assert compare_fingerprints(None, base) == []          # old entry
    different = dict(base, rdkit="2025.09.5")
    assert compare_fingerprints(base, different) == ["rdkit"]
    # a field that could not be determined (None) does not count as a change
    assert compare_fingerprints(dict(base, antechamber=None), base) == []


def test_stored_ligand_carries_the_fingerprint(tmp_path):
    from molechestra.paramcache import ParamLibrary

    src = tmp_path / "src"
    src.mkdir()
    mol2, frcmod, lib = _fake_param_files(src)
    key, meta = ParamLibrary.ligand_key(resname="LIG", charge=0, ff="gaff",
                                        smiles="CCO")
    entry = ParamLibrary(tmp_path / "lib").store_ligand(
        key, meta, mol2=mol2, frcmod=frcmod, lib=lib)
    assert entry.meta["env"]["embed_seed"] == 42
    assert entry.meta["env"]["mdprep"]


def test_removing_a_loose_cofactor_actually_removes_it(tmp_path):
    """F16: 'params --remove' left the loose <name>.prep/.frcmod alive,
    so --cofactor <name> kept finding them after 'removing' them."""
    from molechestra.paramcache import ParamLibrary

    root = tmp_path / "lib"
    root.mkdir()
    for ext in (".prep", ".frcmod", ".map"):
        (root / f"micof{ext}").write_text("datos\n", encoding="utf-8")
    lib = ParamLibrary(root)
    assert lib.find_cofactor("micof") is not None
    assert lib.remove("micof") is True
    assert lib.find_cofactor("micof") is None
    assert not list(root.glob("micof.*"))


def test_removing_something_that_is_not_there_says_so(tmp_path):
    from molechestra.paramcache import ParamLibrary
    assert ParamLibrary(tmp_path / "lib").remove("no-existe") is False


def test_library_lock_is_exclusive_and_recovers_from_a_dead_owner(tmp_path):
    from molechestra.paramcache import _entry_lock, _lock_abandoned

    d = tmp_path / "entrada"
    d.mkdir()
    lock = Path(str(d) + ".lock")

    with _entry_lock(d):
        assert lock.exists(), "the lock must exist while writing"
    assert not lock.exists(), "and be released on exit"

    # lock of a process that is gone -> considered abandoned
    lock.mkdir()
    (lock / "pid").write_text("999999", encoding="utf-8")
    assert _lock_abandoned(lock) is True
    with _entry_lock(d, timeout=5):
        pass
    assert not lock.exists()


# --------------------------------------------------------------------------- #
# 3D geometry library: SMILES -> 3D is converted ONCE                         #
# --------------------------------------------------------------------------- #
def _fake_struct_files(d: Path):
    sdf = d / "lig.sdf"
    sdf.write_text("mol\n\n\n  0  0  0  0  0  0            999 V2000\nM  END\n$$$$\n",
                   encoding="utf-8")
    ref = d / "lig_ref.pdb"
    ref.write_text("HETATM    1  C1  LIG     1       0.000   0.000   0.000\nEND\n",
                   encoding="utf-8")
    pdbqt = d / "lig.pdbqt"
    pdbqt.write_text("ROOT\nATOM      1  C1  LIG     1       0.000   0.000   0.000\n",
                     encoding="utf-8")
    return sdf, ref, pdbqt


def test_structure_key_identifies_the_molecule_not_the_string():
    """The key is the InChIKey: the same ethanol written in two ways lands in the
    same entry, and changing the embedding seed changes it."""
    pytest.importorskip("rdkit")
    from molechestra.paramcache import ParamLibrary

    k1, meta = ParamLibrary.structure_key(smiles="CCO", seed=42)
    k2, _ = ParamLibrary.structure_key(smiles="OCC", seed=42)
    k3, _ = ParamLibrary.structure_key(smiles="CCO", seed=7)
    assert k1 and k1 == k2          # same molecule written differently
    assert k1 != k3                 # another seed -> another conformer
    assert k1.endswith("-s42")
    assert meta["formal_charge"] == 0
    assert meta["inchikey"] and meta["smiles"] == "CCO"


def test_structure_key_reads_the_formal_charge():
    pytest.importorskip("rdkit")
    from molechestra.paramcache import ParamLibrary
    _k, meta = ParamLibrary.structure_key(smiles="C[NH+]=C", seed=42)
    assert meta["formal_charge"] == 1


def test_structure_key_rejects_bad_smiles():
    pytest.importorskip("rdkit")
    from molechestra.errors import PreflightError
    from molechestra.paramcache import ParamLibrary
    with pytest.raises(PreflightError):
        ParamLibrary.structure_key(smiles="no-es-un-smiles((", seed=42)


def test_structure_cache_roundtrip(tmp_path):
    from molechestra.paramcache import ParamLibrary

    src = tmp_path / "gen"
    src.mkdir()
    sdf, ref, pdbqt = _fake_struct_files(src)
    library = ParamLibrary(tmp_path / "lib")

    assert library.find_structure("KEY-s42") is None        # cold cache
    library.store_structure("KEY-s42", {"smiles": "CCO", "seed": 42,
                                        "formal_charge": 0, "n_atoms": 9},
                            sdf=sdf, ref_pdb=ref, pdbqt=pdbqt)

    entry = library.find_structure("KEY-s42")
    assert entry is not None and entry.complete
    assert entry.meta["n_atoms"] == 9
    assert entry.meta["stored_at"]

    dst = tmp_path / "work"
    dst.mkdir()
    library.restore_structure(entry, sdf=dst / "lig.sdf",
                              ref_pdb=dst / "lig_ref.pdb",
                              pdbqt=dst / "lig.pdbqt")
    assert (dst / "lig.sdf").read_text(encoding="utf-8") == sdf.read_text(encoding="utf-8")
    assert (dst / "lig_ref.pdb").exists() and (dst / "lig.pdbqt").exists()
    assert [e.key for e in library.list_structures()] == ["KEY-s42"]


def test_structure_cache_ignores_incomplete_entry(tmp_path):
    """If one of the three files is missing, the entry is not reused."""
    from molechestra.paramcache import ParamLibrary

    src = tmp_path / "gen"
    src.mkdir()
    sdf, ref, pdbqt = _fake_struct_files(src)
    library = ParamLibrary(tmp_path / "lib")
    entry = library.store_structure("KEY-s42", {"smiles": "CCO"},
                                    sdf=sdf, ref_pdb=ref, pdbqt=pdbqt)
    entry.file("lig.pdbqt").unlink()
    assert library.find_structure("KEY-s42") is None


def test_remove_deletes_a_stored_structure(tmp_path):
    from molechestra.paramcache import ParamLibrary

    src = tmp_path / "gen"
    src.mkdir()
    sdf, ref, pdbqt = _fake_struct_files(src)
    library = ParamLibrary(tmp_path / "lib")
    library.store_structure("KEY-s42", {"smiles": "CCO"},
                            sdf=sdf, ref_pdb=ref, pdbqt=pdbqt)
    assert library.remove("KEY-s42") is True
    assert library.find_structure("KEY-s42") is None


def _ligprep_ctx(work, lib_root, **kw):
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State
    args = _Args(smiles="CCO", seed=None, charge=None, resname="LIG",
                 params_dir=str(lib_root), no_param_cache=False,
                 no_struct_cache=False, refresh_struct=False)
    args.__dict__.update(kw)
    return Ctx(args=args, paths=Paths(work), state=State(work), work=work)


def test_ligprep_reuses_stored_geometry(tmp_path, monkeypatch):
    """The 2nd time the same SMILES appears, 'ligprep' must NOT run RDKit
    or meeko again: it copies the stored geometry."""
    pytest.importorskip("rdkit")
    from molechestra import s03_ligprep
    from molechestra.paramcache import ParamLibrary

    lib_root = tmp_path / "lib"
    key, meta = ParamLibrary.structure_key(smiles="CCO", seed=42)
    src = tmp_path / "gen"
    src.mkdir()
    sdf, ref, pdbqt = _fake_struct_files(src)
    meta = dict(meta, n_atoms=9, atom_names=["C1", "C2", "O1"])
    ParamLibrary(lib_root).store_structure(key, meta, sdf=sdf, ref_pdb=ref,
                                           pdbqt=pdbqt)

    def _boom(*a, **k):
        raise AssertionError("should not reconvert: there is a cached geometry")

    monkeypatch.setattr(s03_ligprep, "build_3d", _boom)

    work = tmp_path / "work"
    work.mkdir()
    ctx = _ligprep_ctx(work, lib_root)
    s03_ligprep.ligprep(ctx)

    assert (work / "lig.sdf").exists()
    assert (work / "lig_ref.pdb").exists()
    assert (work / "lig.pdbqt").exists()
    extra = ctx.state.data["stages"]["ligprep"]["extra"]
    assert extra["reused_from"]
    assert extra["n_atoms"] == 9
    assert extra["formal_charge"] == 0
    assert ctx.state.data["meta"]["struct_reused"] is True


def test_ligprep_no_struct_cache_regenerates(tmp_path, monkeypatch):
    """--no-struct-cache ignores the stored geometry and converts again."""
    pytest.importorskip("rdkit")
    from molechestra import s03_ligprep
    from molechestra.paramcache import ParamLibrary

    lib_root = tmp_path / "lib"
    key, meta = ParamLibrary.structure_key(smiles="CCO", seed=42)
    src = tmp_path / "gen"
    src.mkdir()
    sdf, ref, pdbqt = _fake_struct_files(src)
    ParamLibrary(lib_root).store_structure(key, dict(meta, n_atoms=9),
                                           sdf=sdf, ref_pdb=ref, pdbqt=pdbqt)

    calls = []

    def _fake_build(smiles, seed, *, sdf, ref_pdb, pdbqt):
        calls.append((smiles, seed))
        for f in (sdf, ref_pdb, pdbqt):
            Path(f).write_text("generado\n", encoding="utf-8")
        return {"formal_charge": 0, "n_atoms": 9, "atom_names": ["C1"]}

    monkeypatch.setattr(s03_ligprep, "build_3d", _fake_build)

    work = tmp_path / "work"
    work.mkdir()
    ctx = _ligprep_ctx(work, lib_root, no_struct_cache=True)
    s03_ligprep.ligprep(ctx)

    assert calls == [("CCO", 42)]
    assert ctx.state.data["stages"]["ligprep"]["extra"]["reused_from"] is None


def test_ligprep_stores_geometry_on_first_run(tmp_path, monkeypatch):
    """The first run leaves the geometry stored for the following ones."""
    pytest.importorskip("rdkit")
    from molechestra import s03_ligprep
    from molechestra.paramcache import ParamLibrary

    def _fake_build(smiles, seed, *, sdf, ref_pdb, pdbqt):
        for f in (sdf, ref_pdb, pdbqt):
            Path(f).write_text("generado\n", encoding="utf-8")
        return {"formal_charge": 0, "n_atoms": 9, "atom_names": ["C1"]}

    monkeypatch.setattr(s03_ligprep, "build_3d", _fake_build)

    lib_root = tmp_path / "lib"
    work = tmp_path / "work"
    work.mkdir()
    ctx = _ligprep_ctx(work, lib_root)
    s03_ligprep.ligprep(ctx)

    key, _ = ParamLibrary.structure_key(smiles="CCO", seed=42)
    entry = ParamLibrary(lib_root).find_structure(key)
    assert entry is not None and entry.complete
    assert entry.meta["n_atoms"] == 9
    assert ctx.state.data["stages"]["ligprep"]["extra"]["stored_in"]


def test_ligprep_charge_is_checked_even_if_geometry_comes_from_library(
        tmp_path, monkeypatch):
    """--charge is checked even when the geometry comes from the library: one that
    does not match the SMILES aborts (F109) and one that matches is recorded."""
    pytest.importorskip("rdkit")
    from molechestra import s03_ligprep
    from molechestra.errors import PreflightError
    from molechestra.paramcache import ParamLibrary

    lib_root = tmp_path / "lib"
    key, meta = ParamLibrary.structure_key(smiles="CCO", seed=42)
    src = tmp_path / "gen"
    src.mkdir()
    sdf, ref, pdbqt = _fake_struct_files(src)
    ParamLibrary(lib_root).store_structure(key, dict(meta, n_atoms=9),
                                           sdf=sdf, ref_pdb=ref, pdbqt=pdbqt)
    monkeypatch.setattr(s03_ligprep, "build_3d",
                        lambda *a, **k: pytest.fail("should not reconvert"))

    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(PreflightError, match="SMILES"):
        s03_ligprep.ligprep(_ligprep_ctx(work, lib_root, charge="1"))
    ctx = _ligprep_ctx(work, lib_root, charge="0")
    s03_ligprep.ligprep(ctx)
    assert ctx.state.data["meta"]["ligand_formal_charge"] == 0


def test_stage_args_ligprep_includes_seed_and_charge():
    """F7: changing the seed or the charge must invalidate 'ligprep'."""
    from molechestra.state import STAGE_ARGS
    # a superset: --extra-ligand was added later and also changes the stage
    assert {"smiles", "resname", "charge", "seed"} <= set(STAGE_ARGS["ligprep"])


# --------------------------------------------------------------------------- #
# md-inputs: 3 x 50 ns is the standard, but replicas and ns are configurable  #
# --------------------------------------------------------------------------- #
def _md_inputs_ctx(work, **kw):
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State
    args = _Args(output=str(work), prod_ns=None, replicas=None, ntpr=None,
                 ntwr=None, ntwx=None, ntwe=None, engine=None, seeds=None,
                 no_clean=False)
    args.__dict__.update(kw)
    return Ctx(args=args, paths=Paths(work), state=State(work), work=work)


def _cntrl(text: str) -> dict:
    """The key=value pairs of the &cntrl block of an Amber .in."""
    out = {}
    for chunk in text.replace("\n", " ").split(","):
        if "=" in chunk:
            k, _, v = chunk.partition("=")
            out[k.strip()] = v.strip()
    return out


def test_md_inputs_defaults_are_3x50ns_and_frequencies_1000(tmp_path):
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    ctx = _md_inputs_ctx(work)
    md_inputs(ctx)

    c = _cntrl((work / "md.in").read_text(encoding="utf-8"))
    assert c["nstlim"] == "25000000"          # 50 ns / 0.002 ps
    assert c["ntpr"] == c["ntwr"] == c["ntwx"] == c["ntwe"] == "1000"
    assert c["dt"] == "0.002"

    extra = ctx.state.data["stages"]["md-inputs"]["extra"]
    assert extra["replicas"] == 3
    assert extra["prod_ns"] == 50.0
    assert extra["frames_per_replica"] == 25000

    orch = (work / "run_replicas.sh").read_text(encoding="utf-8")
    assert "11111 22222 33333" in orch


@pytest.mark.parametrize("ns,expected", [
    (50.0, 25_000_000),
    (100.0, 50_000_000),
    (2.0, 1_000_000),
    (0.5, 250_000),
])
def test_nstlim_scales_with_prod_ns(tmp_path, ns, expected):
    """Changing the ns only multiplies the steps of md.in."""
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / f"sys{ns}"
    work.mkdir()
    ctx = _md_inputs_ctx(work, prod_ns=ns)
    md_inputs(ctx)
    assert _cntrl((work / "md.in").read_text(encoding="utf-8"))["nstlim"] == str(expected)


def test_replicas_propagate_to_the_orchestrator(tmp_path):
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    ctx = _md_inputs_ctx(work, replicas=5)
    md_inputs(ctx)

    extra = ctx.state.data["stages"]["md-inputs"]["extra"]
    assert extra["replicas"] == 5
    assert len(extra["seeds"]) == 5
    assert len(set(extra["seeds"])) == 5          # no duplicates (F4)
    orch = (work / "run_replicas.sh").read_text(encoding="utf-8")
    for s in extra["seeds"]:
        assert str(s) in orch


def test_md_in_frequencies_are_overridable(tmp_path):
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    ctx = _md_inputs_ctx(work, ntpr=250, ntwr=5000, ntwx=500, ntwe=2000)
    md_inputs(ctx)

    c = _cntrl((work / "md.in").read_text(encoding="utf-8"))
    assert (c["ntpr"], c["ntwr"], c["ntwx"], c["ntwe"]) == ("250", "5000", "500", "2000")
    # ntwx governs the number of frames
    assert ctx.state.data["stages"]["md-inputs"]["extra"]["frames_per_replica"] == 50000


def test_heat_and_eq_are_not_parameterised(tmp_path):
    """They are short fixed-length stages: they keep the 500 of spec §9
    even if the production frequencies are changed."""
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    md_inputs(_md_inputs_ctx(work, ntpr=250, ntwx=500, prod_ns=100))

    for name, c in _ins(work).items():
        if name == "md":
            continue
        assert c["ntpr"] == c["ntwr"] == c["ntwx"] == c["ntwe"] == "500", name
    assert _cntrl((work / "heat.in").read_text(encoding="utf-8"))["nstlim"] == "50000"
    # 500 ps of equilibration in total split into 5 segments of 100 ps
    eqs = [c for n, c in _ins(work).items() if n.startswith("eq")]
    assert len(eqs) == 5
    assert all(c["nstlim"] == "50000" for c in eqs)
    assert sum(int(c["nstlim"]) for c in eqs) == 250000


def test_stage_args_md_inputs_includes_the_four_frequencies():
    """F7: changing any of them must invalidate the stage."""
    from molechestra.state import STAGE_ARGS
    assert {"ntpr", "ntwr", "ntwx", "ntwe", "prod_ns", "replicas"} <= set(
        STAGE_ARGS["md-inputs"])


# --------------------------------------------------------------------------- #
# F25: the pose was chosen by measuring the wrong atom                        #
# --------------------------------------------------------------------------- #
def _mol_3d(smiles, seed=42):
    """Molecule with H and a 3D conformation, like the one placepose handles."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    assert AllChem.EmbedMolecule(m, ps) == 0
    return m


# the flexible substrate of 3ZDN: two CH2-SH arms -> meeko reorders
SMILES_FLEX = "[nH]1c2ccccc2[N@]3[C@@H]1CS[C@@H]3CS"


def test_map_ref_index_to_pose_translates_the_reordering():
    """If the pose comes with the atoms in another order (what meeko does when
    building the torsion tree), the .lib index has to be translated."""
    pytest.importorskip("rdkit")
    from rdkit import Chem

    from molechestra.s07_placepose import _map_ref_index_to_pose

    ref = _mol_3d(SMILES_FLEX)
    n = ref.GetNumAtoms()

    # a permutation that moves the heavy atoms around, like the pdbqt
    order = list(range(n))
    heavy = [a.GetIdx() for a in ref.GetAtoms() if a.GetAtomicNum() > 1]
    rot = heavy[3:] + heavy[:3]
    for target, origin in zip(heavy, rot):
        order[target] = origin
    pose = Chem.RenumberAtoms(ref, order)

    for ref_idx in heavy:
        pose_idx = _map_ref_index_to_pose(ref, pose, ref_idx)
        # the translated atom must be PHYSICALLY the same point
        a = ref.GetConformer().GetAtomPosition(ref_idx)
        b = pose.GetConformer().GetAtomPosition(pose_idx)
        assert abs(a.x - b.x) < 1e-6 and abs(a.y - b.y) < 1e-6 \
            and abs(a.z - b.z) < 1e-6, (
                f"index {ref_idx} of the .lib was translated to the wrong atom")


def test_map_ref_index_to_pose_is_identity_without_reordering():
    """With a rigid ligand both orders coincide: that is why the bug went
    unnoticed in 5G6R."""
    pytest.importorskip("rdkit")
    from molechestra.s07_placepose import _map_ref_index_to_pose

    ref = _mol_3d(SMILES_FLEX)
    heavy = [a.GetIdx() for a in ref.GetAtoms() if a.GetAtomicNum() > 1]
    for ref_idx in heavy:
        assert _map_ref_index_to_pose(ref, ref, ref_idx) == ref_idx


def test_map_ref_index_to_pose_rejects_a_hydrogen():
    pytest.importorskip("rdkit")
    from molechestra.errors import StageError
    from molechestra.s07_placepose import _map_ref_index_to_pose

    ref = _mol_3d(SMILES_FLEX)
    h = next(a.GetIdx() for a in ref.GetAtoms() if a.GetAtomicNum() == 1)
    with pytest.raises(StageError, match="hydrogen"):
        _map_ref_index_to_pose(ref, ref, h)


def test_reactive_index_resolves_name_and_integer():
    pytest.importorskip("rdkit")
    from molechestra.errors import StageError
    from molechestra.s07_placepose import _reactive_index

    ref = _mol_3d(SMILES_FLEX)
    names = ["N1", "C1", "C2", "C3", "C4", "C5", "C6", "N2", "C7", "C8",
               "S1", "C9", "C10", "S2"]
    assert _reactive_index(ref, "C7", names) == 8
    assert _reactive_index(ref, "0", names) == 0
    with pytest.raises(StageError):
        _reactive_index(ref, "NOEXISTE", names)


# --------------------------------------------------------------------------- #
# batch: several substrates from a .smi file                                  #
# --------------------------------------------------------------------------- #
def test_reads_smi_with_names(tmp_path):
    from molechestra.batch import read_smiles_file
    f = tmp_path / "sustratos.smi"
    f.write_text(
        "# los dos enantiomeros\n"
        "\n"
        "[nH]1c2ccccc2[N@]3[C@@H]1CS[C@@H]3CS   RR\n"
        "[nH]1c2ccccc2[N@]3[C@H]1CS[C@H]3CS     SS   # comentario al final\n",
        encoding="utf-8")
    rows = read_smiles_file(f)
    assert [n for n, _ in rows] == ["RR", "SS"]
    assert rows[0][1].endswith("CS")
    assert "#" not in rows[1][1]


def test_reads_smi_without_names_and_numbers_them(tmp_path):
    from molechestra.batch import read_smiles_file
    f = tmp_path / "s.smi"
    f.write_text("CCO\nCCC\nCCN\n", encoding="utf-8")
    assert [n for n, _ in read_smiles_file(f)] == ["s01", "s02", "s03"]


def test_smi_with_repeated_names_aborts(tmp_path):
    """Two substrates with the same name would overwrite the same folder."""
    from molechestra.batch import read_smiles_file
    from molechestra.errors import PreflightError
    f = tmp_path / "s.smi"
    f.write_text("CCO  lig\nCCC  lig\n", encoding="utf-8")
    with pytest.raises(PreflightError, match="already used"):
        read_smiles_file(f)


def test_empty_smi_aborts(tmp_path):
    from molechestra.batch import read_smiles_file
    from molechestra.errors import PreflightError
    f = tmp_path / "s.smi"
    f.write_text("# solo comentarios\n\n", encoding="utf-8")
    with pytest.raises(PreflightError, match="no substrate"):
        read_smiles_file(f)


def test_missing_smi_aborts(tmp_path):
    from molechestra.batch import read_smiles_file
    from molechestra.errors import PreflightError
    with pytest.raises(PreflightError, match="does not exist"):
        read_smiles_file(tmp_path / "no-esta.smi")


def test_names_with_slashes_are_sanitised(tmp_path):
    """The name is a folder: it cannot contain separators."""
    from molechestra.batch import read_smiles_file
    f = tmp_path / "s.smi"
    f.write_text("CCO  a/b\nCCC  ../fuga\n", encoding="utf-8")
    names = [n for n, _ in read_smiles_file(f)]
    assert all("/" not in n and ".." not in n for n in names), names


def test_validates_all_smiles_before_starting():
    """A typo is caught before spending hours of sqm, and the message says
    which ones are wrong."""
    pytest.importorskip("rdkit")
    from molechestra.batch import validate_smiles
    from molechestra.errors import PreflightError
    with pytest.raises(PreflightError) as exc:
        validate_smiles([("bueno", "CCO"), ("malo", "esto((no"),
                        ("otro_malo", "C1CC")])
    msg = str(exc.value)
    assert "malo" in msg and "otro_malo" in msg
    assert "bueno" not in msg.split("Nothing was prepared")[0].replace("malo", "")


def test_validate_smiles_warns_about_duplicates(caplog):
    """The same substrate twice under different names = paying for the MD for nothing."""
    pytest.importorskip("rdkit")
    import logging

    from molechestra.batch import validate_smiles
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        validate_smiles([("uno", "CCO"), ("dos", "OCC")])
    assert any("SAME molecule" in r.getMessage() for r in caplog.records)


def test_batch_prepares_one_system_per_substrate(tmp_path, monkeypatch):
    """The batch calls the stage chain once per substrate, each one in its
    folder and with its SMILES."""
    pytest.importorskip("rdkit")
    from molechestra import batch as batch_mod

    f = tmp_path / "s.smi"
    f.write_text("CCO  etanol\nCCC  propano\n", encoding="utf-8")

    seen = []

    def _fake_run_all(ctx):
        seen.append((ctx.args.smiles, Path(ctx.args.output).name))
        Path(ctx.args.output).mkdir(parents=True, exist_ok=True)

    from molechestra import pipeline
    # F409: the chain lives in pipeline.py; batch calls it from there
    monkeypatch.setattr(pipeline, "run_all", _fake_run_all)

    base = tmp_path / "systems"
    args = _Args(output=str(base), smiles_file=str(f), from_stage=None,
                 to_stage=None, run=False, continue_on_error=False,
                 system_name=None, resname=None, smiles=None, strict_env=False)
    ctx = _Args(args=args)
    batch_mod.batch_cmd(ctx)

    assert seen == [("CCO", "etanol"), ("CCC", "propano")]
    assert (base / "etanol").is_dir() and (base / "propano").is_dir()


def test_batch_stops_at_the_first_failure(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    from molechestra import batch as batch_mod
    from molechestra.errors import StageError

    f = tmp_path / "s.smi"
    f.write_text("CCO  a\nCCC  b\nCCN  c\n", encoding="utf-8")

    called = []

    def _boom(ctx):
        called.append(Path(ctx.args.output).name)
        if len(called) == 2:
            raise StageError("[test] the second one fails")

    from molechestra import pipeline
    monkeypatch.setattr(pipeline, "run_all", _boom)

    args = _Args(output=str(tmp_path / "sys"), smiles_file=str(f),
                 from_stage=None, to_stage=None, run=False,
                 continue_on_error=False, system_name=None, resname=None,
                 smiles=None, strict_env=False)
    # F375: the cause's class (and exit code 3) survives the context
    with pytest.raises(StageError, match="stopped at 'b'"):
        batch_mod.batch_cmd(_Args(args=args))
    assert called == ["a", "b"]          # it did not reach 'c'


def test_batch_continue_on_error_keeps_going(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    from molechestra import batch as batch_mod
    from molechestra.errors import StageError

    f = tmp_path / "s.smi"
    f.write_text("CCO  a\nCCC  b\nCCN  c\n", encoding="utf-8")

    called = []

    def _boom(ctx):
        called.append(Path(ctx.args.output).name)
        if len(called) == 2:
            raise StageError("[test] the second one fails")

    from molechestra import pipeline
    monkeypatch.setattr(pipeline, "run_all", _boom)

    args = _Args(output=str(tmp_path / "sys"), smiles_file=str(f),
                 from_stage=None, to_stage=None, run=False,
                 continue_on_error=True, system_name=None, resname=None,
                 smiles=None, strict_env=False)
    batch_mod.batch_cmd(_Args(args=args))
    assert called == ["a", "b", "c"]     # the failure of 'b' does not bring down the batch


def test_batch_does_not_run_md_if_the_batch_does_not_reach_the_end(tmp_path, monkeypatch,
                                                        caplog):
    """--to dock + --run: it makes no sense to run MD on something without a topology."""
    pytest.importorskip("rdkit")
    import logging

    from molechestra import batch as batch_mod

    f = tmp_path / "s.smi"
    f.write_text("CCO  a\n", encoding="utf-8")
    from molechestra import pipeline
    monkeypatch.setattr(pipeline, "run_all", lambda ctx: None)
    monkeypatch.setattr(batch_mod, "_run_md",
                        lambda *a, **k: pytest.fail("should not run MD"))

    args = _Args(output=str(tmp_path / "sys"), smiles_file=str(f),
                 from_stage=None, to_stage="dock", run=True,
                 continue_on_error=False, system_name=None, resname=None,
                 smiles=None, strict_env=False)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        batch_mod.batch_cmd(_Args(args=args))
    assert any("--run is ignored" in str(r.getMessage()) for r in caplog.records)


def test_batch_runs_the_mds_in_series(tmp_path, monkeypatch):
    """With --run, one MD after another and in the order of the file."""
    pytest.importorskip("rdkit")
    from molechestra import batch as batch_mod

    f = tmp_path / "s.smi"
    f.write_text("CCO  a\nCCC  b\n", encoding="utf-8")
    from molechestra import pipeline
    monkeypatch.setattr(pipeline, "run_all", lambda ctx: None)

    order = []
    monkeypatch.setattr(batch_mod, "_run_md",
                        lambda a, target: order.append(Path(target).name))

    args = _Args(output=str(tmp_path / "sys"), smiles_file=str(f),
                 from_stage=None, to_stage=None, run=True,
                 continue_on_error=False, system_name=None, resname=None,
                 smiles=None, strict_env=False)
    batch_mod.batch_cmd(_Args(args=args))
    assert order == ["a", "b"]


def test_stage_args_placepose_includes_use_pose():
    from molechestra.state import STAGE_ARGS
    assert "use_pose" in STAGE_ARGS["placepose"]


def test_cli_accepts_batch_and_use_pose():
    from molechestra.cli import build_parser
    p = build_parser()
    a = p.parse_args(["batch", "--smiles-file", "x.smi", "--to", "dock",
                      "--run", "--continue-on-error", "-o", "sys"])
    assert a.command == "batch" and a.to_stage == "dock" and a.run is True
    b = p.parse_args(["all", "--from", "placepose", "--use-pose", "7", "-o", "w"])
    assert b.use_pose == 7


# --------------------------------------------------------------------------- #
# --chains: keep a subset of the protein chains                               #
# --------------------------------------------------------------------------- #
class _FakeAtom:
    def __init__(self, chain):
        self.chain = chain


def _prot(*chains):
    """A couple of atoms per chain."""
    return [_FakeAtom(c) for c in chains for _ in (0, 1)]


def _ctx_chains(**kw):
    from types import SimpleNamespace
    args = _Args(chains=None, cofactor_chains=None)
    args.__dict__.update(kw)
    return SimpleNamespace(args=args)


def test_chains_without_flag_changes_nothing():
    from molechestra.s01_separate import _filter_chains
    prot = _prot("A", "B", "C")
    cof = {"A": [1], "B": [2]}
    q, c = _filter_chains(_ctx_chains(), prot, cof)
    assert q is prot and c is cof


def test_chains_filters_the_protein():
    from molechestra.s01_separate import _filter_chains
    prot = _prot("A", "B", "C", "D")
    q, _c = _filter_chains(_ctx_chains(chains="A"), prot, {})
    assert {x.chain for x in q} == {"A"}
    assert len(q) == 2


def test_chains_accepts_several_and_tolerates_spaces():
    from molechestra.s01_separate import _filter_chains
    prot = _prot("A", "B", "C")
    q, _c = _filter_chains(_ctx_chains(chains="A, B"), prot, {})
    assert {x.chain for x in q} == {"A", "B"}


def test_missing_chain_aborts_and_lists_the_available_ones():
    from molechestra.errors import PreflightError
    from molechestra.s01_separate import _filter_chains
    with pytest.raises(PreflightError) as exc:
        _filter_chains(_ctx_chains(chains="Z"), _prot("A", "B"), {})
    msg = str(exc.value)
    assert "Z" in msg and "'A'" in msg and "'B'" in msg


def test_chains_drops_the_cofactor_of_the_removed_chains():
    """A cofactor without its protein around it is left floating in water."""
    from molechestra.s01_separate import _filter_chains
    prot = _prot("A", "B")
    cof = {"A": [1], "B": [2]}
    _q, c = _filter_chains(_ctx_chains(chains="A"), prot, cof)
    assert set(c) == {"A"}


def test_chains_respects_explicit_cofactor_chains(caplog):
    """If the user asked for the cofactor by hand, the user rules (but a warning is given)."""
    import logging

    from molechestra.s01_separate import _filter_chains
    prot = _prot("A", "B")
    cof = {"A": [1], "B": [2]}
    ctx = _ctx_chains(chains="A", cofactor_chains="B")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _q, c = _filter_chains(ctx, prot, cof)
    assert set(c) == {"A", "B"}          # what the user asked for is not touched
    assert any("without its protein" in r.getMessage() for r in caplog.records)


def test_chains_warns_if_the_cofactor_is_left_out(caplog):
    import logging

    from molechestra.s01_separate import _filter_chains
    prot = _prot("A", "B")
    cof = {"X": [1]}                     # the cofactor has another chain ID
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _q, c = _filter_chains(_ctx_chains(chains="A"), prot, cof)
    assert c == {}
    assert any("chain identifier" in r.getMessage()
               for r in caplog.records)


def test_stage_args_separate_includes_chains():
    """F7: changing the chains must invalidate 'separate'."""
    from molechestra.state import STAGE_ARGS
    assert "chains" in STAGE_ARGS["separate"]


def test_cli_accepts_chains():
    from molechestra.cli import build_parser
    a = build_parser().parse_args(["all", "--structure", "x.cif",
                                   "--chains", "A,B", "-o", "w"])
    assert a.chains == "A,B"


# --------------------------------------------------------------------------- #
# Thermostat and barostat: the default is no longer Berendsen                 #
# --------------------------------------------------------------------------- #
def _ins(work):
    """All the dynamic .in files (heat, each eq segment and md), parsed."""
    names = (["heat"]
               + sorted((f.stem for f in work.glob("eq*.in")),
                        key=lambda s: int(s[2:]))
               + ["md"])
    return {n: _cntrl((work / f"{n}.in").read_text(encoding="utf-8"))
            for n in names}


def _npt(ins):
    """The NPT stages: all the equilibration and production segments."""
    return {k: v for k, v in ins.items() if k != "heat"}


def test_default_is_langevin_with_monte_carlo_barostat(tmp_path):
    """Berendsen (ntt=1) does not sample the canonical ensemble: it cannot be the
    default in any of the three dynamic stages."""
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    md_inputs(_md_inputs_ctx(work))

    ins = _ins(work)
    for stage, c in ins.items():
        assert c["ntt"] == "3", f"{stage} does not use Langevin"
        assert c["gamma_ln"] == "2.0", stage
        assert "tautp" not in c, f"{stage} keeps the Berendsen tautp"
    # heat is NVT; the eq* and md are NPT with a Monte Carlo barostat
    assert ins["heat"]["ntp"] == "0"
    for stage, c in _npt(ins).items():
        assert c["ntp"] == "1", stage
        assert c["barostat"] == "2", stage
        assert c["mcbarint"] == "100", stage
        assert "taup" not in c, stage


def test_berendsen_mode_reproduces_the_historical_values(tmp_path):
    """--thermostat/--barostat berendsen exists to repeat old runs:
    it must give exactly the tau of spec §9."""
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    md_inputs(_md_inputs_ctx(work, thermostat="berendsen", barostat="berendsen"))

    ins = _ins(work)
    for stage, c in ins.items():
        assert c["ntt"] == "1", stage
        assert "gamma_ln" not in c, stage
    assert ins["heat"]["tautp"] == "0.2"
    assert ins["eq1"]["tautp"] == "0.2" and ins["eq1"]["taup"] == "0.2"
    assert ins["md"]["tautp"] == "5.0" and ins["md"]["taup"] == "5.0"
    for stage, c in _npt(ins).items():
        assert c["barostat"] == "1", stage
        assert "mcbarint" not in c, stage


def test_gamma_ln_and_temp_propagate(tmp_path):
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    ctx = _md_inputs_ctx(work, gamma_ln=1.0, temp=310.0)
    md_inputs(ctx)

    for stage, c in _ins(work).items():
        assert c["gamma_ln"] == "1.0", stage
        assert c["temp0"] == "310.0", stage
    extra = ctx.state.data["stages"]["md-inputs"]["extra"]
    assert extra["thermostat"] == "langevin" and extra["barostat"] == "mc"
    assert extra["gamma_ln"] == 1.0 and extra["temp"] == 310.0


@pytest.mark.parametrize("kw", [
    {"thermostat": "nose-hoover"},
    {"barostat": "parrinello"},
    {"gamma_ln": 0.0},
    {"temp": -5.0},
])
def test_invalid_ensemble_stops_before_writing(tmp_path, kw):
    """A wrong ntt in a .in is worse than an error: it stops in preflight."""
    from molechestra.errors import PreflightError
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    with pytest.raises(PreflightError):
        md_inputs(_md_inputs_ctx(work, **kw))
    assert not (work / "md.in").exists()


def test_ig_goes_in_the_three_stages_and_the_orchestrator_substitutes_it(tmp_path):
    """With Langevin the stochastic force uses ig at every step: if eq and md
    shared a seed, the replicas would not be independent."""
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    md_inputs(_md_inputs_ctx(work))

    for f in list(work.glob("eq*.in")) + [work / "heat.in", work / "md.in"]:
        assert "ig=IG_PLACEHOLDER" in f.read_text(encoding="utf-8"), f.name
    orch = (work / "run_replicas.sh").read_text(encoding="utf-8")
    # F486: heat and every eq stage get their own ig, from EQ_SEEDS
    assert "EQ_SEEDS=(" in orch
    assert 'sed "s/IG_PLACEHOLDER/$ig/" "$IN_DIR/$e.in"' in orch
    assert 'sed "s/IG_PLACEHOLDER/$ig/" "$IN_DIR/heat.in"' in orch
    assert 'EQ_STAGES="eq1 eq2 eq3 eq4 eq5"' in orch
    # F485: production gets its ig per chunk, from CHUNK_SEEDS
    assert 'sed "s/IG_PLACEHOLDER/$ig_md/" "$IN_DIR/md.in"' in orch
    # the shared .in files of IN_DIR are no longer run, but the replica's copy
    assert 'run_amber "$rep/md.in"' in orch
    assert 'run_amber "$rep/$e.in"' in orch
    assert 'run_amber "$IN_DIR/md.in"' not in orch


def test_stage_args_md_inputs_includes_the_ensemble():
    """F7: changing the thermostat must invalidate the stage."""
    from molechestra.state import STAGE_ARGS
    assert {"thermostat", "gamma_ln", "barostat", "temp"} <= set(
        STAGE_ARGS["md-inputs"])


# --------------------------------------------------------------------------- #
# HMR: repartitioned masses in the prmtop and dt = 4 fs                       #
# --------------------------------------------------------------------------- #
#: two repartitioned H (3.024), a lightened C, and two intact water H (1.008):
#: it is the signature left by cpptraj 'hmassrepartition', which skips the solvent.
PRMTOP_HMR = """%VERSION  VERSION_STAMP = V0001.000  DATE = 01/01/26
%FLAG POINTERS
%FORMAT(10I8)
       5       1       0       0       0       0       0       0       0       0
%FLAG MASS
%FORMAT(5E16.8)
  9.98800000E+00  3.02400000E+00  3.02400000E+00  1.00800000E+00  1.00800000E+00
"""

PRMTOP_NO_HMR = PRMTOP_HMR.replace("3.02400000E+00", "1.00800000E+00")


def test_prmtop_masses(tmp_path):
    from molechestra.s10_validate import _masses

    f = tmp_path / "SYS.prmtop"
    f.write_text(PRMTOP_HMR)
    masses = _masses(f)
    assert len(masses) == 5
    assert abs(sum(masses) - (9.988 + 3.024 * 2 + 1.008 * 2)) < 1e-6


def test_check_hmr_recognises_a_repartitioned_topology(tmp_path):
    from molechestra.s10_validate import check_hmr

    f = tmp_path / "SYS.prmtop"
    f.write_text(PRMTOP_HMR)
    present, n, mass = check_hmr(f, expected=True)
    assert present is True and n == 2
    assert abs(mass - 18.052) < 1e-3


def test_check_hmr_aborts_if_declared_but_absent(tmp_path):
    """dt=0.004 on a topology without repartitioning blows up the MD: it must
    stop in 'validate', not 3 ns into production."""
    from molechestra.errors import ValidationError
    from molechestra.s10_validate import check_hmr

    f = tmp_path / "SYS.prmtop"
    f.write_text(PRMTOP_NO_HMR)
    with pytest.raises(ValidationError):
        check_hmr(f, expected=True)


def test_check_hmr_warns_if_present_but_not_declared(tmp_path, caplog):
    from molechestra.s10_validate import check_hmr

    f = tmp_path / "SYS.prmtop"
    f.write_text(PRMTOP_HMR)
    with caplog.at_level("WARNING"):
        present, n, _ = check_hmr(f, expected=False)
    assert present is True and n == 2
    assert any("repartitioned" in r.getMessage() for r in caplog.records)


def test_prmtop_without_flag_mass_does_not_break(tmp_path):
    """A prmtop without %FLAG MASS (e.g. the synthetic one of other tests) must not
    make validation fail."""
    from molechestra.s10_validate import check_hmr

    f = tmp_path / "SYS.prmtop"
    f.write_text(FAKE_PRMTOP)
    assert check_hmr(f, expected=False) == (None, 0, None)


def _state_with_tleap(work, hmr):
    import json
    (work / "state.json").write_text(json.dumps(
        {"version": 1, "stages": {"tleap": {"status": "done",
                                            "extra": {"hmr": hmr}}},
         "meta": {}}), encoding="utf-8")


def test_dt_default_is_2fs_and_4fs_with_hmr(tmp_path):
    from molechestra.s11_mdinputs import md_inputs

    normal = tmp_path / "normal"
    normal.mkdir()
    md_inputs(_md_inputs_ctx(normal))
    assert _cntrl((normal / "md.in").read_text(encoding="utf-8"))["dt"] == "0.002"
    assert _cntrl((normal / "md.in").read_text(encoding="utf-8"))["nstlim"] == "25000000"

    with_hmr = tmp_path / "hmr"
    with_hmr.mkdir()
    md_inputs(_md_inputs_ctx(with_hmr, hmr=True))
    c = _cntrl((with_hmr / "md.in").read_text(encoding="utf-8"))
    assert c["dt"] == "0.004"
    # same 50 ns with half the steps
    assert c["nstlim"] == "12500000"
    # heat and equilibration still last 100 and 500 ps in total
    assert _cntrl((with_hmr / "heat.in").read_text(encoding="utf-8"))["nstlim"] == "25000"
    eqs = [c for n, c in _ins(with_hmr).items() if n.startswith("eq")]
    assert sum(int(c["nstlim"]) for c in eqs) == 125000


def test_md_inputs_reads_the_hmr_recorded_by_tleap(tmp_path):
    """Run on its own, md-inputs does not see the tleap flags: the source of truth is
    state.json."""
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    _state_with_tleap(work, hmr=True)
    ctx = _md_inputs_ctx(work)
    md_inputs(ctx)
    assert _cntrl((work / "md.in").read_text(encoding="utf-8"))["dt"] == "0.004"
    assert ctx.state.data["stages"]["md-inputs"]["extra"]["hmr"] is True


def test_explicit_dt_wins_and_warns_without_hmr(tmp_path, caplog):
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    with caplog.at_level("WARNING"):
        md_inputs(_md_inputs_ctx(work, dt=0.004))
    assert _cntrl((work / "md.in").read_text(encoding="utf-8"))["dt"] == "0.004"
    assert any("repartitioned masses" in str(r.getMessage()) for r in caplog.records)


def test_invalid_dt_stops(tmp_path):
    from molechestra.errors import PreflightError
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    with pytest.raises(PreflightError):
        md_inputs(_md_inputs_ctx(work, dt=0.0))


def test_tleap_preflight_requires_cpptraj_only_with_hmr():
    """cpptraj is what repartitions: if it is missing, it must fail BEFORE tleap."""
    from molechestra import preflight

    calls = []
    orig_bin, orig_amber = preflight.check_binaries, preflight.check_amber
    preflight.check_binaries = lambda b: calls.append(list(b))
    preflight.check_amber = lambda: None      # there is no AMBERHOME in CI
    try:
        preflight.for_stage("tleap", args=_Args(hmr=False))
        preflight.for_stage("tleap", args=_Args(hmr=True))
    finally:
        preflight.check_binaries, preflight.check_amber = orig_bin, orig_amber
    assert "cpptraj" not in calls[0]
    assert "cpptraj" in calls[1]


def test_stage_args_include_hmr_and_dt():
    from molechestra.state import STAGE_ARGS
    assert "hmr" in STAGE_ARGS["tleap"]
    assert {"hmr", "dt"} <= set(STAGE_ARGS["md-inputs"])


# --------------------------------------------------------------------------- #
# Stepwise equilibration: the restraints are released gradually               #
# --------------------------------------------------------------------------- #
def test_stepwise_equilibration_by_default(tmp_path):
    """5 -> 2 -> 1 -> 0.5 -> 0 kcal/mol, and the last segment WITHOUT restraints."""
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    ctx = _md_inputs_ctx(work)
    md_inputs(ctx)

    eqs = [work / f"eq{i}.in" for i in range(1, 6)]
    assert all(f.exists() for f in eqs)
    assert not (work / "eq6.in").exists()
    weights = [_cntrl(f.read_text(encoding="utf-8")).get("restraint_wt")
             for f in eqs]
    assert weights == ["5.0", "2.0", "1.0", "0.5", None]
    # the last one goes with ntr=0 and no mask
    last = eqs[-1].read_text(encoding="utf-8")
    assert "ntr=0," in last and "restraintmask" not in last
    for f in eqs[:-1]:
        assert "ntr=1," in f.read_text(encoding="utf-8"), f.name

    extra = ctx.state.data["stages"]["md-inputs"]["extra"]
    assert extra["eq_stages"] == [5.0, 2.0, 1.0, 0.5, 0.0]
    assert extra["eq_ps"] == 500.0


def test_eq_stages_configurable(tmp_path):
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    md_inputs(_md_inputs_ctx(work, eq_stages="2,0", eq_ps=200.0))

    assert (work / "eq1.in").exists() and (work / "eq2.in").exists()
    assert not (work / "eq3.in").exists()
    c1 = _cntrl((work / "eq1.in").read_text(encoding="utf-8"))
    c2 = _cntrl((work / "eq2.in").read_text(encoding="utf-8"))
    assert c1["restraint_wt"] == "2.0"
    assert c1["nstlim"] == c2["nstlim"] == "50000"      # 100 ps each
    orch = (work / "run_replicas.sh").read_text(encoding="utf-8")
    assert 'EQ_STAGES="eq1 eq2"' in orch


def test_a_single_segment_reproduces_the_old_equilibration(tmp_path):
    """--eq-stages 1 goes back to the single 500 ps segment at 1 kcal/mol."""
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    md_inputs(_md_inputs_ctx(work, eq_stages="1"))
    c = _cntrl((work / "eq1.in").read_text(encoding="utf-8"))
    assert c["restraint_wt"] == "1.0" and c["nstlim"] == "250000"
    assert not (work / "eq2.in").exists()


def test_eq_stages_not_ending_at_zero_warns(tmp_path, caplog):
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    with caplog.at_level("WARNING"):
        md_inputs(_md_inputs_ctx(work, eq_stages="5,1"))
    assert any("shove" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("kw", [
    {"eq_stages": "5,hola,0"},
    {"eq_stages": "5,-1,0"},
    {"eq_ps": 0.0},
])
def test_invalid_eq_stops(tmp_path, kw):
    from molechestra.errors import PreflightError
    from molechestra.s11_mdinputs import md_inputs

    work = tmp_path / "sys"
    work.mkdir()
    with pytest.raises(PreflightError):
        md_inputs(_md_inputs_ctx(work, **kw))


# --------------------------------------------------------------------------- #
# --water: the box and the ions must follow the water model                   #
# --------------------------------------------------------------------------- #
def test_each_water_model_brings_its_box_and_ions():
    from molechestra.s09_tleap import WATER_MODELS, _water_model

    expected = {
        "tip3p":   ("TIP3PBOX",   "frcmod.ionsjc_tip3p"),
        "spce":    ("SPCBOX",     "frcmod.ionsjc_spce"),
        "tip4pew": ("TIP4PEWBOX", "frcmod.ionsjc_tip4pew"),
        "opc":     ("OPCBOX",     "frcmod.ionslm_126_opc"),
        "opc3":    ("OPC3BOX",    "frcmod.ionslm_126_opc3"),
    }
    assert set(WATER_MODELS) == set(expected)
    for name, (box, ions) in expected.items():
        m = _water_model(name, "ff14SB")
        assert m["box"] == box and m["ions"] == ions, name


def test_unknown_water_model_aborts_instead_of_falling_back_to_tip3p():
    """The old bug: `--water opc` solvated with TIP3PBOX and TIP3P ions without
    saying anything. A model that is not in the table now stops."""
    from molechestra.errors import PreflightError
    from molechestra.s09_tleap import _water_model

    with pytest.raises(PreflightError) as e:
        _water_model("tip5p", "ff14SB")
    assert "is not supported" in str(e.value)


@pytest.mark.parametrize("water,box", [("tip3p", "TIP3PBOX"),
                                       ("opc", "OPCBOX")])
def test_box_is_no_longer_hardcoded_in_the_tleap_script(tmp_path, monkeypatch,
                                                        water, box):
    """F925: on the scripts the stage hands to tleap, not on its source."""
    from tleap_stage_harness import run_water

    run = run_water(tmp_path, monkeypatch, water=water, protein_ff="ff19SB",
                    buffer=12.0)
    assert len(run.scripts) == 2
    for script in run.scripts:
        assert f"solvateoct mol {box} 12.0\n" in script
    assert run.extra["water_box"] == box


def test_ff19sb_with_tip3p_warns(caplog):
    """ff19SB was trained with OPC: the mix runs, but it has to be declared."""
    from molechestra.s09_tleap import _water_model

    with caplog.at_level("WARNING"):
        _water_model("tip3p", "ff19SB")
    assert any("ff19SB" in r.getMessage() and "OPC" in r.getMessage()
               for r in caplog.records)

    caplog.clear()
    with caplog.at_level("WARNING"):
        _water_model("opc", "ff19SB")
    assert not any("was trained and validated" in r.getMessage()
                   for r in caplog.records)


def test_ff14sb_with_tip3p_warns_nothing(caplog):
    """The historical default must not start emitting warnings."""
    from molechestra.s09_tleap import _water_model

    with caplog.at_level("WARNING"):
        _water_model("tip3p", "ff14SB")
    assert [r.getMessage() for r in caplog.records] == []


def test_unknown_force_field_warns(caplog):
    from molechestra.s09_tleap import _water_model

    with caplog.at_level("WARNING"):
        _water_model("tip3p", "ff14SBB")
    assert any("is not in the known list" in r.getMessage()
               for r in caplog.records)


@pytest.mark.parametrize("water", ["opc", "opc3"])
def test_f108_opc_uses_li_merz_salt_with_or_without_metals(water):
    """F108: with OPC/OPC3 the salt was JC from TIP4P-Ew/TIP3P without metals and Li/Merz
    with metals. Now it is always Li/Merz for that water: without metals the 12-6
    (Sengupta et al. 2021, JCIM 61, 869, what the leaprc loads); with metals,
    the set of the chosen --ion-model, which covers metals and salt (a single scheme)."""
    from molechestra.s09_tleap import WATER_MODELS, ion_frcmods

    mono = WATER_MODELS[water]["ions"]
    assert mono == f"frcmod.ionslm_126_{water}"
    assert WATER_MODELS[water]["ions_note"] is None
    assert ion_frcmods(water, "126", mono, False) == [mono]
    assert ion_frcmods(water, "126", mono, True) == [mono]
    assert ion_frcmods(water, "hfe", mono, True) == [f"frcmod.ionslm_hfe_{water}"]


def test_f108_methods_with_opc_without_metals_cites_li_merz_not_jc(tmp_path):
    from molechestra.methods import Data, _text
    state = {"stages": {"tleap": {"extra": {"water": "opc", "buffer": 10.0,
                                            "ion_model": None},
                                  "args": {"water": "opc"}}}}
    _, refs = _text(Data(tmp_path, state, "en"), "en")
    assert "iones" not in refs
    # without metals only Sengupta 2021: Li 2020/2021 are for 2+/3+/4+ ions
    assert "iones_lm_opc_mono" in refs and "iones_lm_opc" not in refs


# --------------------------------------------------------------------------- #
# Ligand force field and charge model                                         #
# --------------------------------------------------------------------------- #
def test_default_is_gaff2_with_abcg2_charges():
    from molechestra.s06_param import resolve_ligand_ff

    assert resolve_ligand_ff(_Args()) == ("gaff2", "abcg2")


@pytest.mark.parametrize("kw,expected", [
    ({}, ("gaff2", "abcg2")),
    ({"gaff": True}, ("gaff", "abcg2")),
    ({"gaff2": True}, ("gaff2", "abcg2")),
    ({"ff_ligand": "gaff"}, ("gaff", "abcg2")),
    ({"charge_model": "bcc"}, ("gaff2", "bcc")),
    ({"ff_ligand": "gaff", "charge_model": "bcc"}, ("gaff", "bcc")),
    # --ff-ligand wins over the historical flags
    ({"ff_ligand": "gaff2", "gaff": True}, ("gaff2", "abcg2")),
])
def test_force_field_resolution(kw, expected):
    from molechestra.s06_param import resolve_ligand_ff

    assert resolve_ligand_ff(_Args(**kw)) == expected


@pytest.mark.parametrize("kw", [
    {"ff_ligand": "openff"},
    {"charge_model": "resp"},
])
def test_invalid_force_field_stops(kw):
    from molechestra.errors import PreflightError
    from molechestra.s06_param import resolve_ligand_ff

    with pytest.raises(PreflightError):
        resolve_ligand_ff(_Args(**kw))


def test_abcg2_with_gaff_warns(caplog):
    """ABCG2 was fitted FOR GAFF2: the mix runs but you have to know it."""
    from molechestra.s06_param import resolve_ligand_ff

    with caplog.at_level("WARNING"):
        resolve_ligand_ff(_Args(gaff=True))
    assert any("FOR GAFF2" in r.getMessage() for r in caplog.records)


def test_charge_model_is_part_of_the_library_key():
    """Two parameterisations with different charges are not the same entry: if
    the token did not change, an AM1-BCC entry would be reused as if it were
    ABCG2."""
    from molechestra.s06_param import ff_token

    assert ff_token("gaff2", "abcg2") == "gaff2-abcg2"
    assert ff_token("gaff", "abcg2") == "gaff-abcg2"
    # AM1-BCC carries no suffix: the entries already stored keep working
    assert ff_token("gaff", "bcc") == "gaff"
    assert ff_token("gaff2", "bcc") == "gaff2"


def test_different_keys_for_different_charges():
    from molechestra.paramcache import ParamLibrary
    from molechestra.s06_param import ff_token

    k_bcc = ParamLibrary.cofactor_key(resname="NDP", charge=-4,
                                      ff=ff_token("gaff", "bcc"), n_atoms=74)
    k_abcg2 = ParamLibrary.cofactor_key(resname="NDP", charge=-4,
                                        ff=ff_token("gaff2", "abcg2"),
                                        n_atoms=74)
    assert k_bcc == "ndp-qm4-gaff-n74"        # the historical key, intact
    assert k_abcg2 == "ndp-qm4-gaff2-abcg2-n74"
    assert k_bcc != k_abcg2


def test_tleap_uses_the_same_force_field_as_param(tmp_path, monkeypatch):
    """If tleap sourced a leaprc.gaffX other than the one antechamber used,
    parameters would be missing. F925: by running the stage (faked tleap),
    not by reading its source: whatever `s06_param.resolve_ligand_ff` answers
    for these args is what the header loads and what is recorded."""
    from tleap_stage_harness import run_water

    run = run_water(tmp_path, monkeypatch, resolve_ff=("gaff-STAND-IN", "x"))
    asked = [c for c in run.calls if c[0] == "resolve_ligand_ff"]
    assert len(asked) == 1
    assert ("_build_header", "gaff-STAND-IN") in run.calls
    assert run.extra["gaff"] == "gaff-STAND-IN"
    assert all(s.startswith("tleap -f - <<'EOF'\nsource leaprc.gaff-STAND-IN")
               for s in run.scripts)


# --------------------------------------------------------------------------- #
# Force field mixing: it has to be declared, so the program states it         #
# --------------------------------------------------------------------------- #
def test_all_published_packages_declare_their_ff_family():
    from molechestra.paramcache import published_packages

    pkgs = published_packages()
    assert pkgs, "published/index.json was not read"
    no_origin = [p["name"] for p in pkgs if not p.get("ff_origin")]
    assert no_origin == [], no_origin


def test_resolving_a_published_cofactor_carries_provenance_and_citation():
    from molechestra.paramcache import resolve_cofactor_args

    a = _Args(cofactor="nadph-ryde", params_dir=None, cofactor_prep=None,
              cofactor_lib=None, cofactor_frcmod=None, cofactor_map=None,
              cofactor_lib_resname=None, cof_reactive=None)
    resolve_cofactor_args(a)
    assert a.cofactor_ff_origin == "ff94"
    assert "Ryde" in a.cofactor_citation


def test_tleap_warns_about_mixing_ff94_with_ff14sb(tmp_path, caplog):
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.s09_tleap import _warn_ff_mixing
    from molechestra.state import State

    ctx = Ctx(args=_Args(cofactor_ff_origin="ff94"), paths=Paths(tmp_path),
              state=State(tmp_path), work=tmp_path)
    with caplog.at_level("WARNING"):
        origin = _warn_ff_mixing(ctx, "ff14SB")
    assert origin == "ff94"
    assert any("MIXING OF FORCE FIELDS" in r.getMessage()
               for r in caplog.records)


def test_no_published_parameters_no_warning(tmp_path, caplog):
    """The parameters molechestra generates are GAFF/GAFF2, which are MADE to be
    combined with ffXXSB: there is nothing to declare there."""
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.s09_tleap import _warn_ff_mixing
    from molechestra.state import State

    ctx = Ctx(args=_Args(), paths=Paths(tmp_path), state=State(tmp_path),
              work=tmp_path)
    with caplog.at_level("WARNING"):
        assert _warn_ff_mixing(ctx, "ff14SB") is None
    assert [r.getMessage() for r in caplog.records] == []


# --------------------------------------------------------------------------- #
# --center-on residues: the box centred on the known catalytic site           #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("spec,expected", [
    ("A:187", [("A", 187)]),
    ("A:187,A:241", [("A", 187), ("A", 241)]),
    ("A:120-122", [("A", 120), ("A", 121), ("A", 122)]),
    ("45", [(None, 45)]),
    (" A:10 , A:10 ", [("A", 10)]),                    # no duplicates
    ("A:1,B:1", [("A", 1), ("B", 1)]),                 # same id, another chain
])
def test_parse_residue_spec(spec, expected):
    from molechestra.s01_separate import parse_residue_spec
    assert parse_residue_spec(spec) == expected


@pytest.mark.parametrize("spec", ["A:hola", "A:5-1", "", "   "])
def test_parse_residue_spec_invalid(spec):
    from molechestra.errors import PreflightError
    from molechestra.s01_separate import parse_residue_spec
    with pytest.raises(PreflightError):
        parse_residue_spec(spec)


def _pdb_min(path, rows):
    """Fixed-width PDB with (chain, resseq, name, element, x, y, z)."""
    lines = []
    for i, (ch, res, name, el, x, y, z) in enumerate(rows, start=1):
        lines.append(
            f"ATOM  {i:5d} {name:<4s} ALA {ch}{res:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}")
    path.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")


def _ctx_residues(work, **kw):
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State
    args = _Args(center_residues=None, pocket_pad=None, box=None)
    args.__dict__.update(kw)
    return Ctx(args=args, paths=Paths(work), state=State(work), work=work)


def test_center_on_residues_is_the_heavy_atom_centroid(tmp_path):
    from molechestra.s01_separate import _residues_center

    work = tmp_path / "sys"
    work.mkdir()
    _pdb_min(work / "full.pdb", [
        ("A", 187, "CA", "C", 0.0, 0.0, 0.0),
        ("A", 187, "CB", "C", 2.0, 0.0, 0.0),
        ("A", 187, "HB1", "H", 99.0, 99.0, 99.0),   # H: does not count
        ("A", 241, "CA", "C", 0.0, 4.0, 0.0),
        ("B", 187, "CA", "C", -50.0, 0.0, 0.0),     # another chain: not requested
    ])
    cand = _residues_center(_ctx_residues(work, center_residues="A:187,A:241"),
                            box=None)
    assert cand["center"] == [pytest.approx(0.667, abs=1e-3),
                              pytest.approx(1.333, abs=1e-3), 0.0]
    assert cand["n_atoms"] == 3
    # box: extent + 2*pad, floored at the 20 A minimum
    assert cand["box"] == [20.0, 20.0, 20.0]
    assert "A:187, A:241" in cand["source"]


def test_missing_residue_stops(tmp_path):
    """A misspelt catalytic residue would move the box silently."""
    from molechestra.errors import PreflightError
    from molechestra.s01_separate import _residues_center

    work = tmp_path / "sys"
    work.mkdir()
    _pdb_min(work / "full.pdb", [("A", 187, "CA", "C", 0.0, 0.0, 0.0)])
    with pytest.raises(PreflightError) as e:
        _residues_center(_ctx_residues(work, center_residues="A:187,A:999"),
                         box=None)
    assert "A:999" in str(e.value)


def test_center_on_residues_requires_the_list(tmp_path):
    from molechestra.errors import PreflightError
    from molechestra.s01_separate import _residues_center

    work = tmp_path / "sys"
    work.mkdir()
    _pdb_min(work / "full.pdb", [("A", 1, "CA", "C", 0.0, 0.0, 0.0)])
    with pytest.raises(PreflightError):
        _residues_center(_ctx_residues(work), box=None)


def test_explicit_box_wins_over_the_computed_one(tmp_path):
    from molechestra.s01_separate import _residues_center

    work = tmp_path / "sys"
    work.mkdir()
    _pdb_min(work / "full.pdb", [("A", 1, "CA", "C", 0.0, 0.0, 0.0)])
    cand = _residues_center(_ctx_residues(work, center_residues="A:1"),
                            box=[24.0, 24.0, 24.0])
    assert cand["box"] == [24.0, 24.0, 24.0]


def test_residues_is_among_the_cli_options():
    from molechestra.cli import build_parser
    args = build_parser().parse_args(
        ["separate", "--center-on", "residues", "--center-residues", "A:187"])
    assert args.center_on == "residues" and args.center_residues == "A:187"


# --------------------------------------------------------------------------- #
# Steric clashes: an overlapping pose goes through tleap without complaint    #
# --------------------------------------------------------------------------- #
def _mixed_pdb(path, rows):
    """PDB with (resname, chain, resseq, name, element, x, y, z)."""
    lines = []
    for i, (rn, ch, res, name, el, x, y, z) in enumerate(rows, start=1):
        lines.append(
            f"ATOM  {i:5d} {name:<4s} {rn:<3s} {ch}{res:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}")
    path.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")


def test_no_clashes_reports_nothing(tmp_path):
    from molechestra.s08_assemble import find_clashes

    f = tmp_path / "complex.pdb"
    _mixed_pdb(f, [
        ("ALA", "A", 1, "CA", "C", 0.0, 0.0, 0.0),
        ("LIG", "A", 2, "C1", "C", 10.0, 0.0, 0.0),
    ])
    res = find_clashes(f, {"LIG"})
    assert res["hard"] == [] and res["soft"] == []
    assert res["min_dist"] == 10.0


def test_detects_the_overlapping_ligand(tmp_path):
    from molechestra.s08_assemble import find_clashes

    f = tmp_path / "complex.pdb"
    _mixed_pdb(f, [
        ("ALA", "A", 1, "CA", "C", 0.0, 0.0, 0.0),
        ("PHE", "A", 5, "CZ", "C", 0.0, 2.0, 0.0),     # short contact (soft)
        ("LIG", "A", 9, "C1", "C", 1.2, 0.0, 0.0),     # overlapping (hard)
    ])
    res = find_clashes(f, {"LIG"})
    assert len(res["hard"]) == 1
    assert res["hard"][0][0] == "LIG9@C1" and res["hard"][0][1] == "ALA1@CA"
    assert res["hard"][0][2] == 1.2
    # LIG@C1 ... PHE@CZ = 2.33 A: short, but not overlapping
    assert [d for _, _, d in res["soft"]] == [pytest.approx(2.33, abs=0.01)]
    assert res["min_dist"] == 1.2


def test_hydrogens_do_not_count_as_clashes(tmp_path):
    """An H 1.5 A from a heavy atom is normal; the criterion is on heavy atoms."""
    from molechestra.s08_assemble import find_clashes

    f = tmp_path / "complex.pdb"
    _mixed_pdb(f, [
        ("ALA", "A", 1, "HA", "H", 0.0, 0.0, 0.0),
        ("LIG", "A", 9, "C1", "C", 1.0, 0.0, 0.0),
    ])
    assert find_clashes(f, {"LIG"})["min_dist"] is None


def test_report_clashes_aborts_on_a_hard_clash(tmp_path):
    from molechestra.context import Ctx
    from molechestra.errors import ValidationError
    from molechestra.paths import Paths
    from molechestra.s08_assemble import report_clashes
    from molechestra.state import State

    work = tmp_path / "sys"
    work.mkdir()
    f = work / "complex.pdb"
    _mixed_pdb(f, [
        ("ALA", "A", 1, "CA", "C", 0.0, 0.0, 0.0),
        ("LIG", "A", 9, "C1", "C", 1.0, 0.0, 0.0),
    ])
    ctx = Ctx(args=_Args(), paths=Paths(work), state=State(work), work=work)
    with pytest.raises(ValidationError) as e:
        report_clashes(ctx, f, {"LIG"})
    assert "overlapping" in str(e.value)
    assert "--allow-clashes" in str(e.value)


def test_report_clashes_cofactor_only_clashes_f129(tmp_path):
    """F129: if NO hard pair touches the ligand, the clash comes from the
    input structure (crystal/grafted cofactor) and not from the pose:
    the message must not blame the pose nor send the user to --use-pose."""
    from molechestra.context import Ctx
    from molechestra.errors import ValidationError
    from molechestra.paths import Paths
    from molechestra.s08_assemble import report_clashes
    from molechestra.state import State

    work = tmp_path / "sys"
    work.mkdir()
    f = work / "complex.pdb"
    _mixed_pdb(f, [
        ("PHE", "A", 79, "CZ", "C", 0.0, 0.0, 0.0),
        ("NPH", "A", 901, "N6A", "N", 0.65, 0.0, 0.0),   # overlapping cofactor
        ("LIG", "A", 902, "C1", "C", 20.0, 0.0, 0.0),    # healthy ligand
    ])
    ctx = Ctx(args=_Args(), paths=Paths(work), state=State(work), work=work)
    with pytest.raises(ValidationError) as e:
        report_clashes(ctx, f, {"LIG", "NPH"}, lig_resname="LIG")
    msg = str(e.value)
    assert "NPH" in msg
    assert "--use-pose" not in msg, "it tells the user to change the pose and the pose is fine"
    assert "--allow-clashes" in msg


def test_allow_clashes_is_in_the_cli():
    from molechestra.cli import build_parser
    assert build_parser().parse_args(
        ["assemble", "--allow-clashes"]).allow_clashes is True
    assert build_parser().parse_args(["assemble"]).allow_clashes is False


# --------------------------------------------------------------------------- #
# Periodic image: the protein must not see itself                             #
# --------------------------------------------------------------------------- #
def test_reads_the_box_from_the_inpcrd(tmp_path):
    from molechestra.s10_validate import _box_from_inpcrd

    f = tmp_path / "SYS.inpcrd"
    box_in = [80.12345] * 3 + [109.4712206] * 3
    line = "".join(f"{v:12.7f}" for v in box_in)        # real inpcrd format
    # F690: NATOM has to match the coordinates (2 atoms = 6 numbers); the
    # box is the 6 numbers beyond them
    f.write_text("titulo\n     2\n"
                 + "".join(f"{v:12.7f}" for v in [0.0] * 6) + "\n"
                 + line + "\n", encoding="utf-8")
    box = _box_from_inpcrd(f)
    assert box == pytest.approx([80.12345] * 3 + [109.4712206] * 3)


def test_roomy_box_does_not_warn(tmp_path):
    """Small solute in a large box: more than enough separation."""
    from molechestra.s10_validate import min_image_gap

    f = tmp_path / "complex.pdb"
    _mixed_pdb(f, [("ALA", "A", i, "CA", "C", float(i), 0.0, 0.0)
                   for i in range(10)])
    res = min_image_gap(f, [80.0, 80.0, 80.0, 109.4712206, 109.4712206,
                            109.4712206])
    assert res["box_shape"] == "oct"
    assert res["ok"] is True
    assert res["min_image_gap"] > 50.0


def test_small_box_warns(tmp_path):
    from molechestra.s10_validate import min_image_gap

    f = tmp_path / "complex.pdb"
    _mixed_pdb(f, [("ALA", "A", i, "CA", "C", float(i) * 2, 0.0, 0.0)
                   for i in range(20)])
    res = min_image_gap(f, [40.0, 40.0, 40.0, 109.4712206, 109.4712206,
                            109.4712206])
    assert res["ok"] is False
    assert res["min_image_gap"] < res["cutoff"]


def test_in_a_cubic_box_the_separation_is_side_minus_width(tmp_path):
    """Case with an analytical answer: a solute 10 A long along X in a
    90x70x60 orthorhombic box gets closest to its image along the short side."""
    from molechestra.s10_validate import min_image_gap

    f = tmp_path / "complex.pdb"
    _mixed_pdb(f, [("ALA", "A", 1, "CA", "C", 0.0, 0.0, 0.0),
                   ("ALA", "A", 2, "CB", "C", 10.0, 0.0, 0.0)])
    res = min_image_gap(f, [90.0, 70.0, 60.0, 90.0, 90.0, 90.0])
    assert res["box_shape"] == "box"
    # along Z the solute has no width: 60 - 0 = 60; along X, 90 - 10 = 80
    assert res["min_image_gap"] == pytest.approx(60.0, abs=0.01)
    assert res["closest_image"] in ([0, 0, 1], [0, 0, -1])


def test_separation_does_not_depend_on_solute_position(tmp_path):
    """It is a property of the solute's shape and the lattice, not of its position:
    the old spherical bound (2 x radius to the centroid) did depend on it."""
    from molechestra.s10_validate import min_image_gap

    box = [90.0, 70.0, 60.0, 90.0, 90.0, 90.0]
    a = tmp_path / "a.pdb"
    b = tmp_path / "b.pdb"
    _mixed_pdb(a, [("ALA", "A", 1, "CA", "C", 0.0, 0.0, 0.0),
                   ("ALA", "A", 2, "CB", "C", 10.0, 0.0, 0.0)])
    _mixed_pdb(b, [("ALA", "A", 1, "CA", "C", 500.0, 300.0, 100.0),
                   ("ALA", "A", 2, "CB", "C", 510.0, 300.0, 100.0)])
    assert (min_image_gap(a, box)["min_image_gap"]
            == min_image_gap(b, box)["min_image_gap"])


# --------------------------------------------------------------------------- #
# Crystallographic waters of the active site (--keep-waters)                  #
# --------------------------------------------------------------------------- #
def _pdb_with_waters(path):
    """Protein at the origin + 4 waters 2, 4, 6 and 20 A from the site centre."""
    rows = [("ALA", "A", 1, "CA", "C", 0.0, 0.0, 0.0)]
    for i, d in enumerate([2.0, 4.0, 6.0, 20.0], start=1):
        rows.append(("HOH", "W", 100 + i, "O", "O", d, 0.0, 0.0))
    _mixed_pdb(path, rows)


def _ctx_waters(work, **kw):
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State
    args = _Args(keep_waters=None, water_radius=None)
    args.__dict__.update(kw)
    return Ctx(args=args, paths=Paths(work), state=State(work), work=work)


def test_no_water_is_kept_by_default(tmp_path):
    """The historical behaviour does not change unless asked."""
    from molechestra.s01_separate import keep_crystal_waters

    work = tmp_path / "sys"
    work.mkdir()
    _pdb_with_waters(work / "full.pdb")
    ctx = _ctx_waters(work)
    assert keep_crystal_waters(ctx, center=[0.0, 0.0, 0.0]) == 0
    assert not ctx.paths.waters_pdb.exists()


def test_keep_waters_site_filters_by_radius(tmp_path):
    from molechestra.s01_separate import keep_crystal_waters

    work = tmp_path / "sys"
    work.mkdir()
    _pdb_with_waters(work / "full.pdb")
    ctx = _ctx_waters(work, keep_waters="site", water_radius=5.0)
    # at 2 and 4 A they are in; at 6 and 20 they are not
    assert keep_crystal_waters(ctx, center=[0.0, 0.0, 0.0]) == 2

    text = ctx.paths.waters_pdb.read_text(encoding="utf-8")
    assert text.count("WAT") == 2
    # normalised to resname WAT and atom O, which is what tleap expects
    assert " O   WAT " in text
    assert "HOH" not in text


def test_keep_waters_all_takes_them_all(tmp_path):
    from molechestra.s01_separate import keep_crystal_waters

    work = tmp_path / "sys"
    work.mkdir()
    _pdb_with_waters(work / "full.pdb")
    ctx = _ctx_waters(work, keep_waters="all")
    assert keep_crystal_waters(ctx, center=None) == 4


def test_keep_waters_site_without_centre_stops(tmp_path):
    from molechestra.errors import PreflightError
    from molechestra.s01_separate import keep_crystal_waters

    work = tmp_path / "sys"
    work.mkdir()
    _pdb_with_waters(work / "full.pdb")
    with pytest.raises(PreflightError):
        keep_crystal_waters(_ctx_waters(work, keep_waters="site"), center=None)


def test_invalid_keep_waters_stops(tmp_path):
    from molechestra.errors import PreflightError
    from molechestra.s01_separate import keep_crystal_waters

    work = tmp_path / "sys"
    work.mkdir()
    _pdb_with_waters(work / "full.pdb")
    with pytest.raises(PreflightError):
        keep_crystal_waters(_ctx_waters(work, keep_waters="todas"), center=None)


def test_no_waters_in_the_structure_does_not_break(tmp_path):
    from molechestra.s01_separate import keep_crystal_waters

    work = tmp_path / "sys"
    work.mkdir()
    _mixed_pdb(work / "full.pdb", [("ALA", "A", 1, "CA", "C", 0.0, 0.0, 0.0)])
    assert keep_crystal_waters(_ctx_waters(work, keep_waters="all"),
                               center=None) == 0


def test_configurable_radius(tmp_path):
    from molechestra.s01_separate import keep_crystal_waters

    work = tmp_path / "sys"
    work.mkdir()
    _pdb_with_waters(work / "full.pdb")
    ctx = _ctx_waters(work, keep_waters="site", water_radius=10.0)
    assert keep_crystal_waters(ctx, center=[0.0, 0.0, 0.0]) == 3


def test_waters_do_not_count_as_steric_clashes(tmp_path):
    """A bridging water 2.6 A from the ligand is an H-bond, not a clash."""
    from molechestra.s08_assemble import find_clashes

    f = tmp_path / "complex.pdb"
    _mixed_pdb(f, [
        ("ALA", "A", 1, "CA", "C", 10.0, 0.0, 0.0),
        ("WAT", "W", 8001, "O", "O", 1.5, 0.0, 0.0),   # touching the ligand
        ("LIG", "A", 9, "C1", "C", 0.0, 0.0, 0.0),
    ])
    res = find_clashes(f, {"LIG"})
    assert res["hard"] == [] and res["soft"] == []
    assert res["min_dist"] == 10.0          # only measured against the protein


def test_keep_waters_is_in_the_cli():
    from molechestra.cli import build_parser
    args = build_parser().parse_args(
        ["separate", "--keep-waters", "site", "--water-radius", "6"])
    assert args.keep_waters == "site" and args.water_radius == 6.0
    assert build_parser().parse_args(["separate"]).keep_waters is None


# --------------------------------------------------------------------------- #
# Structural ions (--keep-ions): the 12-6-4 nonbonded model                   #
# --------------------------------------------------------------------------- #
def _pdb_with_zinc(path):
    lines = [
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C",
        "HETATM    2 ZN    ZN A 301       2.100   0.000   0.000  1.00  0.00          ZN",
        "HETATM    3 MG    MG A 302      -2.100   0.000   0.000  1.00  0.00          MG",
        "HETATM    4  FE1 SF4 A 303       9.000   0.000   0.000  1.00  0.00          FE",
        "END",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _ctx_ions(work, **kw):
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State
    args = _Args(keep_ions=False)
    args.__dict__.update(kw)
    return Ctx(args=args, paths=Paths(work), state=State(work), work=work)


def test_without_keep_ions_nothing_is_kept(tmp_path):
    from molechestra.s01_separate import keep_structural_ions

    work = tmp_path / "sys"
    work.mkdir()
    _pdb_with_zinc(work / "full.pdb")
    ctx = _ctx_ions(work)
    assert keep_structural_ions(ctx) == {}
    assert not ctx.paths.ions_pdb.exists()


def test_keep_ions_keeps_the_monatomic_ones(tmp_path):
    from molechestra.s01_separate import keep_structural_ions

    work = tmp_path / "sys"
    work.mkdir()
    _pdb_with_zinc(work / "full.pdb")
    ctx = _ctx_ions(work, keep_ions=True)
    # SF4 is a cluster: it does not go in
    assert keep_structural_ions(ctx) == {"ZN": 1, "MG": 1}

    text = ctx.paths.ions_pdb.read_text(encoding="utf-8")
    assert "ZN" in text and "MG" in text and "SF4" not in text


def test_keep_ions_with_chains_drops_those_of_other_chains(tmp_path):
    """4AZU with --chains A carried the 4 Cu2+ (three loose in the water). Those of
    the requested chain stay, as do those that touch the remaining protein."""
    from molechestra import pdbio
    from molechestra.s01_separate import keep_structural_ions

    work = tmp_path / "sys"
    work.mkdir()
    lines = [
        "ATOM      1  SG  CYS A 112       0.000   0.000   0.000  1.00  0.00           S",
        "ATOM      2  SG  CYS B 112      40.000   0.000   0.000  1.00  0.00           S",
        "HETATM    3 CU    CU A 201       2.200   0.000   0.000  1.00  0.00          CU",
        "HETATM    4 CU    CU B 201      42.200   0.000   0.000  1.00  0.00          CU",
        "HETATM    5 CA    CA B 202      -2.400   0.000   0.000  1.00  0.00          CA",
        "END",
    ]
    (work / "full.pdb").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ctx = _ctx_ions(work, keep_ions=True, chains="A")
    prot = [x for x in pdbio.iter_atoms(work / "full.pdb")
            if x.record == "ATOM" and x.chain == "A"]
    # B's Cu goes; B's Ca stays because it touches A's Cys (interface)
    assert keep_structural_ions(ctx, protein=prot) == {"CU": 1, "CA": 1}
    # without --chains nothing changes
    ctx = _ctx_ions(work, keep_ions=True)
    assert keep_structural_ions(ctx) == {"CU": 2, "CA": 1}


def test_formal_charges_are_checked_against_amber():
    """If some charge were wrong, the system would not sum to 0 and 'validate'
    would only catch it at the very end."""
    from molechestra.s01_separate import SUPPORTED_IONS

    assert SUPPORTED_IONS["ZN"]["charge"] == 2
    assert SUPPORTED_IONS["FE"]["charge"] == 3      # FE is Fe3+ in atomic_ions
    assert SUPPORTED_IONS["FE2"]["charge"] == 2     # FE2 is Fe2+
    assert SUPPORTED_IONS["CU1"]["charge"] == 1
    # Amber trap: the CU1 unit defines an atom called CU
    assert SUPPORTED_IONS["CU1"]["atom"] == "CU"
    assert SUPPORTED_IONS["K"]["charge"] == 1


def test_ion_model_picks_the_right_frcmod():
    from molechestra.s09_tleap import ion_frcmods

    # without metals, nothing changes compared with before
    assert ion_frcmods("tip3p", "1264", "frcmod.ionsjc_tip3p", False) == \
        ["frcmod.ionsjc_tip3p"]
    # with metals: monovalent + multivalent
    assert ion_frcmods("tip3p", "1264", "frcmod.ionsjc_tip3p", True) == \
        ["frcmod.ionsjc_tip3p", "frcmod.ions234lm_1264_tip3p"]
    assert ion_frcmods("tip3p", "126", "frcmod.ionsjc_tip3p", True)[1] == \
        "frcmod.ions234lm_126_tip3p"
    # OPC: a single set that covers everything (families are not mixed)
    assert ion_frcmods("opc", "1264", "frcmod.ionslm_126_opc", True) == \
        ["frcmod.ionslm_1264_opc"]


@pytest.mark.parametrize("water,model", [("tip3p", "xx"), ("tip5p", "1264")])
def test_invalid_ions_stop(water, model):
    from molechestra.errors import PreflightError
    from molechestra.s09_tleap import ion_frcmods

    with pytest.raises(PreflightError):
        ion_frcmods(water, model, "frcmod.ionsjc_tip3p", True)


def test_a_coordinated_metal_is_not_a_clash(tmp_path):
    """A Zn is 2.0-2.2 A from its ligands by definition: counting it as a
    clash would flag the correct chemistry."""
    from molechestra.s08_assemble import find_clashes

    f = tmp_path / "complex.pdb"
    _mixed_pdb(f, [
        ("HIS", "A", 94, "NE2", "N", 0.0, 0.0, 0.0),
        ("ZN", "I", 7001, "ZN", "ZN", 2.05, 0.0, 0.0),
        ("LIG", "A", 9, "C1", "C", 12.0, 0.0, 0.0),
    ])
    res = find_clashes(f, {"LIG"})
    assert res["hard"] == []


def test_ion_flags_in_the_cli():
    from molechestra.cli import build_parser

    args = build_parser().parse_args(
        ["all", "--keep-ions", "--ion-model", "126"])
    assert args.keep_ions is True and args.ion_model == "126"
    base = build_parser().parse_args(["all"])
    assert base.keep_ions is False and base.ion_model is None


# --------------------------------------------------------------------------- #
# Loop reconstruction (--on-gaps model)                                       #
# --------------------------------------------------------------------------- #
def test_only_short_internal_gaps_are_modelled():
    """Terminal segments are usually purification tags or disordered
    regions, and a model of 30 made-up residues is worse than the gap."""
    from molechestra.loops import select_gaps_to_model

    # chain 0 with 100 resolved residues
    missing = {
        (0, 0): ["MET", "GLY"],                 # N terminus
        (0, 32): ["ALA"] * 8,                   # short internal gap -> yes
        (0, 60): ["ALA"] * 25,                  # long internal gap -> no
        (0, 100): ["LYS"] * 3,                  # C terminus
    }
    to_model, discarded = select_gaps_to_model(missing, {0: 100}, max_len=10)

    assert list(to_model) == [(0, 32)]
    reasons = sorted(m for m, _, _ in discarded)
    assert reasons == ["C terminus", "N terminus", "more than 10 residues"]


def test_length_limit_is_configurable():
    from molechestra.loops import select_gaps_to_model

    missing = {(0, 40): ["ALA"] * 15}
    assert select_gaps_to_model(missing, {0: 100}, max_len=10)[0] == {}
    assert list(select_gaps_to_model(missing, {0: 100}, max_len=20)[0]) == [(0, 40)]


def test_max_gap_zero_models_nothing():
    from molechestra.loops import select_gaps_to_model

    missing = {(0, 40): ["ALA"]}
    to_model, desc = select_gaps_to_model(missing, {0: 100}, max_len=0)
    assert to_model == {} and len(desc) == 1


def test_negative_max_gap_stops():
    from molechestra.errors import PreflightError
    from molechestra.loops import select_gaps_to_model

    with pytest.raises(PreflightError):
        select_gaps_to_model({}, {}, max_len=-1)


def test_several_chains_are_evaluated_separately():
    from molechestra.loops import select_gaps_to_model

    missing = {
        (0, 50): ["ALA"] * 3,      # internal in chain A -> yes
        (1, 50): ["ALA"] * 3,      # in chain B, which has 50: it is terminal
    }
    to_model, _ = select_gaps_to_model(missing, {0: 100, 1: 50}, max_len=10)
    assert list(to_model) == [(0, 50)]


def test_without_pdbfixer_the_error_says_what_to_do(tmp_path, monkeypatch):
    """PDBFixer is optional: if it is missing, say so with the alternative."""
    import builtins

    from molechestra.errors import PreflightError
    from molechestra.loops import model_missing_loops

    real_import = builtins.__import__

    def _no_pdbfixer(name, *a, **k):
        if name == "pdbfixer":
            raise ImportError("no module named pdbfixer")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _no_pdbfixer)
    with pytest.raises(PreflightError) as e:
        model_missing_loops(tmp_path / "x.pdb", tmp_path / "y.pdb")
    assert "conda install" in str(e.value)
    assert "--on-gaps ter" in str(e.value)


def test_pdbfixer_is_in_the_inventory_as_optional():
    from molechestra import toolchain

    t = next(x for x in toolchain.AUTO if x.key == "pdbfixer")
    assert t.optional is True and t.module == "pdbfixer"
    assert t.conda == "pdbfixer"


def test_on_gaps_model_is_in_the_cli():
    from molechestra.cli import build_parser

    args = build_parser().parse_args(
        ["separate", "--on-gaps", "model", "--max-gap", "6"])
    assert args.on_gaps == "model" and args.max_gap == 6


# --------------------------------------------------------------------------- #
# Ligand SMILES checks                                                        #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("smiles,expected", [
    # flagged: the SMILES is in a state that barely exists at pH 7.4
    ("CC(=O)O", True),                      # carboxylic acid
    ("CCCN", True),                         # primary aliphatic amine
    ("CNC", True),                          # secondary amine
    ("CN(C)C", True),                       # tertiary amine
    ("CS(=O)(=O)O", True),                  # sulfonic acid
    ("NC(=N)N", True),                      # guanidine
    # NOT flagged: already fine, or not basic/acidic at that pH
    ("CC(=O)[O-]", False),
    ("CCC[NH3+]", False),
    ("CC(=O)NC", False),                    # amide: not basic
    ("Nc1ccccc1", False),                   # aniline: pKa ~4.6
    ("NS(=O)(=O)c1ccccc1", False),          # sulfonamide: pKa ~10
    ("C1=[NH+]CCc2c1[nH]c1ccccc21", False),  # the project's iminium
])
def test_check_protonation_discriminates(smiles, expected):
    pytest.importorskip("rdkit")
    from molechestra.s03_ligprep import check_protonation

    assert bool(check_protonation(smiles)) is expected, smiles


def test_protonation_warning_says_how_to_fix_it(caplog):
    pytest.importorskip("rdkit")
    from molechestra.s03_ligprep import report_protonation

    with caplog.at_level("WARNING"):
        report_protonation("CC(=O)O", 7.4, 0)
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "carboxylate" in msg
    assert "--no-check-protonation" in msg


def test_nothing_to_say_no_warning(caplog):
    pytest.importorskip("rdkit")
    from molechestra.s03_ligprep import report_protonation

    with caplog.at_level("WARNING"):
        report_protonation("C1=[NH+]CCc2c1[nH]c1ccccc21", 7.4, 1)
    assert [r.getMessage() for r in caplog.records] == []


def _embed(smiles, seed=42):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    p = AllChem.ETKDGv3()
    p.randomSeed = seed
    AllChem.EmbedMolecule(m, p)
    AllChem.MMFFOptimizeMolecule(m)
    return m


def test_unspecified_stereocentre_is_warned():
    """The case of the two 3ZDN enantiomers: if the SMILES does not say which one it is,
    ETKDG chooses, and you find out 150 ns later."""
    pytest.importorskip("rdkit")
    from molechestra.s03_ligprep import check_stereo

    smiles = "CC(N)C(=O)O"
    res = check_stereo(smiles, _embed(smiles))
    assert len(res["sin_especificar"]) == 1
    assert res["discrepancias"] == []


@pytest.mark.parametrize("smiles", ["C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"])
def test_explicit_stereochemistry_is_respected(smiles):
    """Both enantiomers must pass without a mismatch: if ETKDG always gave
    the same one, half of the runs would be of another molecule."""
    pytest.importorskip("rdkit")
    from molechestra.s03_ligprep import check_stereo

    res = check_stereo(smiles, _embed(smiles))
    assert res["discrepancias"] == []
    assert res["sin_especificar"] == []


def test_the_two_enantiomers_give_different_geometries():
    """Control that the previous test does not pass by chance."""
    pytest.importorskip("rdkit")
    from rdkit import Chem

    r = Chem.MolToSmiles(Chem.MolFromSmiles("C[C@H](N)C(=O)O"))
    s = Chem.MolToSmiles(Chem.MolFromSmiles("C[C@@H](N)C(=O)O"))
    assert r != s


def test_a_stereo_mismatch_is_an_error():
    """It is not something you can warn about and carry on: it would be simulating another molecule."""
    pytest.importorskip("rdkit")
    from molechestra.errors import StageError
    from molechestra.s03_ligprep import report_stereo

    # ONE enantiomer is embedded and compared against the SMILES of the OTHER
    mol = _embed("C[C@H](N)C(=O)O")
    with pytest.raises(StageError) as e:
        report_stereo("C[C@@H](N)C(=O)O", mol)
    assert "stereochemistry" in str(e.value)


def test_molecule_without_centres_says_nothing(caplog):
    pytest.importorskip("rdkit")
    from molechestra.s03_ligprep import report_stereo

    with caplog.at_level("WARNING"):
        res = report_stereo("CCO", _embed("CCO"))
    assert res == {"sin_especificar": [], "discrepancias": []}
    assert [r.getMessage() for r in caplog.records] == []


def test_no_check_protonation_in_the_cli():
    from molechestra.cli import build_parser

    assert build_parser().parse_args(
        ["ligprep", "--no-check-protonation"]).no_check_protonation is True
    assert build_parser().parse_args(["ligprep"]).no_check_protonation is False



# --- F60: a PDB with several models was read whole (overlaid NMR) --------- #
def test_iter_atoms_reads_only_the_first_model(tmp_path, caplog):
    import logging

    from molechestra import pdbio
    def at(x):
        return pdbio.format_atom(pdbio.Atom("ATOM", 1, "CA", "ALA", "A", 1,
                                            x, 0.0, 0.0, "C"), serial=1)
    f = tmp_path / "nmr.pdb"
    f.write_text("\n".join(["MODEL        1", at(1.0), "ENDMDL",
                            "MODEL        2", at(2.0), "ENDMDL",
                            "MODEL        3", at(3.0), "ENDMDL", "END"]) + "\n")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        ats = list(pdbio.iter_atoms(f))
    assert [a.x for a in ats] == [1.0]
    assert "3 models" in caplog.text
    g = tmp_path / "xtal.pdb"
    g.write_text(at(1.0) + "\n" + at(5.0) + "\nEND\n")      # without MODEL: the same
    assert len(list(pdbio.iter_atoms(g))) == 2


def test_multi_character_chains_stop(tmp_path):
    """'AA' and 'BA' both came out as chain 'A' of the PDB format."""
    gemmi = pytest.importorskip("gemmi")
    from molechestra.errors import PreflightError
    from molechestra.s01_separate import _one_char_chains
    st = gemmi.Structure()
    m = gemmi.Model("1")
    for name in ("AA", "BA"):
        ch = gemmi.Chain(name)
        r = gemmi.Residue()
        r.name, r.seqid = "ALA", gemmi.SeqId(1, " ")
        a = gemmi.Atom()
        a.name, a.element = "CA", gemmi.Element("C")
        r.add_atom(a)
        ch.add_residue(r)
        m.add_chain(ch)
    st.add_model(m)
    f = tmp_path / "x.cif"
    st.make_mmcif_document().write_file(str(f))
    with pytest.raises(PreflightError) as e:
        _one_char_chains(f)
    assert "AA" in str(e.value) and "--shorten" in str(e.value)


def test_altloc_is_chosen_per_residue_and_by_occupancy(tmp_path):
    """A 0.40 / B 0.60: B wins (A used to win for appearing first), and across
    the WHOLE residue; an atom that only exists in A is kept."""
    from molechestra import pdbio

    def l(serial, name, alt, occ, x):
        return (f"ATOM  {serial:5d} {name:<4}{alt}SER A  10    "
                f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}{occ:6.2f}{0.0:6.2f}          "
                f"{name[0]:>2}")
    f = tmp_path / "alt.pdb"
    f.write_text("\n".join([
        l(1, "N", " ", 1.0, 0.0), l(2, "CA", " ", 1.0, 1.0),
        l(3, "CB", "A", 0.4, 2.0), l(4, "CB", "B", 0.6, 2.5),
        l(5, "OG", "A", 0.4, 3.0), l(6, "OG", "B", 0.6, 3.5),
        l(7, "HG", "A", 0.4, 4.0),                  # only in A
        "END"]) + "\n")
    ats = {a.name: a for a in pdbio.iter_atoms(f)}
    assert ats["CB"].x == 2.5 and ats["OG"].x == 3.5      # B, whole
    assert ats["HG"].x == 4.0                             # not lost
    assert len(list(pdbio.iter_atoms(f, keep_altloc=True))) == 7


# --------------------------------------------------------------------------- #
# PDBQT receptor with Open Babel only (no ADFR path)                          #
# --------------------------------------------------------------------------- #
def test_recprep_uses_obabel_even_if_prepare_receptor_is_on_path(
        monkeypatch, tmp_path):
    """The ADFR path was removed: measured on 5G6R_holo and 3ZDN_SS (35 poses), the
    Vina and Vinardo scores are identical with obabel's PDBQT and with
    prepare_receptor4's. Having 'prepare_receptor' installed changes nothing."""
    import argparse

    from molechestra import s04_recprep, shell

    monkeypatch.setattr(shell, "which", lambda b: "/opt/adfr/bin/" + b)
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd[0])
        (tmp_path / "receptor.pdbqt").write_text("ATOM\n")

    monkeypatch.setattr(s04_recprep, "run", fake_run)
    ctx = argparse.Namespace(args=argparse.Namespace())
    tool = s04_recprep._receptor_to_pdbqt(
        ctx, tmp_path / "recN.pdb", tmp_path / "receptor.pdbqt")
    assert calls == ["obabel"]
    assert tool == "Open Babel"


def test_cli_without_receptor_tool_nor_adfr_in_toolchain():
    from molechestra import toolchain
    from molechestra.cli import build_parser
    with pytest.raises(SystemExit):
        build_parser().parse_args(["recprep", "--receptor-tool", "adfr"])
    assert toolchain.by_key("adfr") is None


# --------------------------------------------------------------------------- #
# F103: an EMPTY output from a tool does not count as generated               #
# --------------------------------------------------------------------------- #
def test_tleap_empty_prmtop_is_not_taken_as_generated(tmp_path):
    """Reproduced on the GPU station (5G6R_holo with the ligand frcmod broken):
    tleap exits with 0, leaves the prmtop at 0 bytes ('Parameter file was not
    saved') and writes the inpcrd. The stage said 'generated' and OK."""
    from molechestra import s09_tleap
    from molechestra.errors import StageError

    work = tmp_path / "w"
    work.mkdir()
    ctx = _ctx_for(work)
    ctx.paths.prmtop.write_text("")
    ctx.paths.inpcrd.write_text("SYS\n 3\n")
    (work / "leap.log").write_text(
        "sesion vieja\n"
        "/env/bin/teLeap: Error!\n"
        " ** No torsion terms for atom types: cc-ce-nh-hn\n"
        "/env/bin/teLeap: Error!\n"
        " ** No torsion terms for atom types: cc-ce-nh-hn\n"
        "Could not find bond parameter for: ca - xx\n"
        "Parameter file was not saved.\n", encoding="utf-8")
    with pytest.raises(StageError) as e:
        s09_tleap._require_topology(ctx, since=len("sesion vieja\n"))
    msg = str(e.value)
    assert ctx.paths.prmtop.name in msg and "empty" in msg
    assert "Could not find bond parameter for: ca - xx" in msg
    assert "sesion vieja" not in msg
    assert msg.count("No torsion terms for atom types: cc-ce-nh-hn") == 1
    assert "teLeap: Error!" not in msg


def test_tleap_complete_topology_passes(tmp_path):
    from molechestra import s09_tleap
    work = tmp_path / "w"
    work.mkdir()
    ctx = _ctx_for(work)
    ctx.paths.prmtop.write_text("%VERSION\n")
    ctx.paths.inpcrd.write_text("SYS\n 3\n")
    s09_tleap._require_topology(ctx, since=0)


def test_recprep_empty_receptor_pdbqt_aborts(monkeypatch, tmp_path):
    """obabel can exit with 0 without converting anything ('0 molecules converted')."""
    from molechestra import s04_recprep
    from molechestra.errors import StageError

    work = tmp_path / "w"
    work.mkdir()
    ctx = _ctx_for(work)
    ctx.paths.receptor_combined.write_text("ATOM\nEND\n")
    monkeypatch.setattr(s04_recprep, "run",
                        lambda cmd, **kw: ctx.paths.receptor_pdbqt.write_text(""))
    with pytest.raises(StageError, match="receptor.pdbqt"):
        s04_recprep._receptor_pdbqt(ctx)


# --------------------------------------------------------------------------- #
# F104: the stretched-bond check must not be skipped silently                 #
# --------------------------------------------------------------------------- #
def test_validate_unchecked_bonds_are_not_reported_as_none(
        monkeypatch, tmp_path, caplog):
    """If parmed cannot read the topology, 'stretched_bonds' stayed at []
    ("there are none") with a LOG.debug that does not reach the console. It is the
    barrier that avoided wasting 26 GPU hours on 3ZDN: not checking it has to show."""
    import logging
    import sys
    import types

    from molechestra import s10_validate

    fake = types.ModuleType("parmed")

    def load_file(*a, **k):
        raise ValueError("format parmed does not understand")

    fake.load_file = load_file
    monkeypatch.setitem(sys.modules, "parmed", fake)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        out = s10_validate._stretched_bonds(tmp_path / "x.prmtop",
                                              tmp_path / "x.inpcrd")
    assert out is None
    assert any("were NOT checked" in r.getMessage() for r in caplog.records
               if r.levelno >= logging.WARNING)


def test_validate_without_parmed_warns_bonds_were_not_checked(monkeypatch, tmp_path,
                                                         caplog):
    import builtins
    import logging

    from molechestra import s10_validate

    real = builtins.__import__

    def no_parmed(name, *a, **k):
        if name == "parmed":
            raise ImportError("no parmed")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_parmed)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        out = s10_validate._stretched_bonds(tmp_path / "x.prmtop",
                                              tmp_path / "x.inpcrd")
    assert out is None
    assert any("were NOT checked" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------- #
# F105: 12-6-4 without the C4 term                                            #
# --------------------------------------------------------------------------- #
_IONS_2AHJ = (
    "HETATM    1 FE   FE  I7001       1.000   1.000   1.000  1.00  0.00          FE\nTER\n"
    "HETATM    2 ZN   ZN  I7002       2.000   2.000   2.000  1.00  0.00          ZN\nTER\n"
    "HETATM    3 NA   NA  I7003       3.000   3.000   3.000  1.00  0.00          NA\nTER\n"
    "HETATM    4 CU   CU1 I7004       4.000   4.000   4.000  1.00  0.00          CU\nTER\nEND\n")


def test_1264_mask_only_multivalent_metals(tmp_path):
    """C4 goes on the nonbonded 2+/3+ cations; Na+/K+/Cu+ stay with
    Joung-Cheatham 12-6 and add12_6_4 without a mask only touches :ZN."""
    from molechestra import s09_tleap
    ions = tmp_path / "ions_xtal.pdb"
    ions.write_text(_IONS_2AHJ)
    assert s09_tleap.mask_1264(ions) == ":FE,ZN"
    assert s09_tleap.mask_1264(tmp_path / "no_existe.pdb") is None


def _ctx_c4(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    ctx = _ctx_for(work)
    ctx.paths.ions_pdb.write_text(_IONS_2AHJ)
    ctx.paths.prmtop.write_text("%FLAG POINTERS\n")
    return ctx


def test_tleap_1264_adds_c4_with_mask_and_system_water(monkeypatch, tmp_path):
    """2AHJ_A (the GPU station) was built with frcmod.ions234lm_1264_tip3p and its prmtop
    had no LENNARD_JONES_CCOEF: the LJ of the 12-6-4 set without its C4."""
    from molechestra import s09_tleap
    ctx = _ctx_c4(tmp_path)
    seen = []

    def fake_run_script(text, **kw):
        seen.append(text)
        tmp = ctx.paths.prmtop.with_suffix(".c4.parm7")
        tmp.write_text("%FLAG POINTERS\n%FLAG LENNARD_JONES_CCOEF\n")

    monkeypatch.setattr(s09_tleap, "run_script", fake_run_script)
    mask = s09_tleap._add_c4(ctx, ctx.paths.prmtop, "spce")
    assert mask == ":FE,ZN"
    assert "add12_6_4 :FE,ZN watermodel SPCE" in seen[0]
    assert s09_tleap.has_c4(ctx.paths.prmtop)


def test_tleap_1264_aborts_if_parmed_does_not_add_c4(monkeypatch, tmp_path):
    from molechestra import s09_tleap
    from molechestra.errors import StageError
    ctx = _ctx_c4(tmp_path)
    monkeypatch.setattr(
        s09_tleap, "run_script",
        lambda text, **kw: ctx.paths.prmtop.with_suffix(".c4.parm7")
        .write_text("%FLAG POINTERS\n"))
    with pytest.raises(StageError, match="C4"):
        s09_tleap._add_c4(ctx, ctx.paths.prmtop, "tip3p")
    assert not s09_tleap.has_c4(ctx.paths.prmtop)


def test_validate_1264_without_c4_is_an_error(tmp_path):
    from molechestra import s10_validate
    pt = tmp_path / "x.prmtop"
    pt.write_text("%FLAG POINTERS\n")
    assert s10_validate.missing_c4(pt, {"ion_model": "1264", "c4_mask": ":ZN"})
    assert not s10_validate.missing_c4(pt, {"ion_model": "126", "c4_mask": None})
    assert not s10_validate.missing_c4(pt, {"ion_model": None})
    pt.write_text("%FLAG POINTERS\n%FLAG LENNARD_JONES_CCOEF\n")
    assert not s10_validate.missing_c4(pt, {"ion_model": "1264", "c4_mask": ":ZN"})


# --------------------------------------------------------------------------- #
# F106: contract of the scientific defaults and a single source for each      #
# --------------------------------------------------------------------------- #
def test_scientific_defaults_contract():
    """The protocol defaults (CLAUDE.md, 'Defaults cientificos'). Changing
    one is a scientific decision: it must break this test on purpose."""
    from molechestra import dockparams, s02_protonate, s05_dock, s09_tleap, s11_mdinputs
    from molechestra.analysis import constants
    assert s02_protonate.DEFAULT_PH == 7.4
    p = dockparams.PRESETS[dockparams.DEFAULT_PRESET]
    assert (p["exhaustiveness"], p["n_poses"]) == (32, 20)
    assert s05_dock.DEFAULT_BOX == [20.0, 20.0, 20.0]
    assert s09_tleap.DEFAULT_SALT_MM == 150.0
    assert s09_tleap.DEFAULT_BUFFER == 10.0
    # nonbonded metals: Li/Merz 12-6 (decision 2026-10-17, F105)
    assert s09_tleap.DEFAULT_ION_MODEL == "126"
    assert s11_mdinputs.DEFAULT_GAMMA_LN == 2.0
    assert (s11_mdinputs.DEFAULT_THERMOSTAT, s11_mdinputs.DEFAULT_BAROSTAT) == (
        "langevin", "mc")
    assert s11_mdinputs.DEFAULT_EQ_STAGES == (5.0, 2.0, 1.0, 0.5, 0.0)
    assert (s11_mdinputs.DEFAULT_PROD_NS, s11_mdinputs.DEFAULT_REPLICAS) == (50.0, 3)
    assert (s11_mdinputs.DEFAULT_DT_PS, s11_mdinputs.HMR_DT_PS) == (0.002, 0.004)
    assert constants.NAC_CUTOFF == 4.0


def test_defaults_are_not_repeated_by_hand_in_other_stages():
    """pH 7.4 was written in 6 places in 5 modules, and 50 ns / 3 replicas
    in s11 and in export: changing one left the protein, the cofactor and the
    ligand protonated at different pH."""
    import pathlib
    import re
    src = pathlib.Path(__file__).resolve().parents[1] / "molechestra"
    bad_ones = []
    for f in src.rglob("*.py"):
        for i, l in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            code = l.split("#", 1)[0]
            if re.search(r"(else|or)\s+7\.4\b|ph: float = 7\.4", code):
                bad_ones.append(f"{f.name}:{i}")
            if f.name != "s11_mdinputs.py" and re.search(
                    r"or 50\.0\)|\"replicas\".*or 3\)", code):
                bad_ones.append(f"{f.name}:{i}")
    assert bad_ones == []


def test_explicit_ph_zero_is_not_replaced_by_the_default():
    from molechestra import s02_protonate
    assert s02_protonate.ph_of(type("A", (), {"ph": 0.0})()) == 0.0
    assert s02_protonate.ph_of(type("A", (), {"ph": None})()) == 7.4
    assert s02_protonate.ph_of(object()) == 7.4


def test_every_water_that_accepts_metals_has_c4_in_parmed():
    """F105: a --water that accepts metals with 12-6-4 must be able to receive
    the C4; otherwise the system would be built with the 12-6-4 LJ without its term."""
    from molechestra import s09_tleap
    assert set(s09_tleap.ION_FRCMOD_MULTI) == set(s09_tleap.PARMED_C4_WATER)


def test_1264_mask_with_opc_includes_monovalents_and_salt(tmp_path):
    """With OPC/OPC3, ionslm_1264_* also replaces the monovalent ions: Na+,
    the box Cl-, K+ and Cu+ get 12-6-4 LJ and their C4 is not zero
    (Cl- -69 with OPC, measured with parmed)."""
    from molechestra import s09_tleap
    ions = tmp_path / "ions_xtal.pdb"
    ions.write_text(_IONS_2AHJ)
    assert s09_tleap.mask_1264(ions, "opc", ("Na+", "Cl-")) == \
        ":CU1,Cl-,FE,NA,Na+,ZN"
    assert s09_tleap.mask_1264(ions, "tip3p", ("Na+", "Cl-")) == ":FE,ZN"


def test_1264_without_polarisability_aborts_and_says_what_to_do(monkeypatch, tmp_path):
    """lj_1264_pol.dat does not carry GAFF2's n7/n8/ns/nt/c5/c6/op/oq: add12_6_4
    aborts. The message must say which type is missing and the way out."""
    from molechestra import s09_tleap
    from molechestra.errors import PreflightError, StageError
    ctx = _ctx_c4(tmp_path)

    def failing(text, **kw):
        raise StageError("[tleap] el comando externo fallo con exit code 1.\n"
                         "    LJ12_6_4Error: Could not find parameters for "
                         "ATOM_TYPE n7")

    monkeypatch.setattr(s09_tleap, "run_script", failing)
    with pytest.raises(PreflightError) as e:
        s09_tleap._add_c4(ctx, ctx.paths.prmtop, "tip3p")
    assert "n7" in str(e.value) and "--ion-model 126" in str(e.value)


_PRMTOP_C4 = ("%VERSION x\n%FLAG POINTERS\n%FORMAT(10I8)\n       1\n"
              "%FLAG LENNARD_JONES_CCOEF\n%FORMAT(5E16.8)\n  2.31600000E+02\n"
              "%FLAG RADII\n%FORMAT(5E16.8)\n  1.50000000E+00\n")


def test_analysis_gives_cpptraj_a_prmtop_without_c4(tmp_path):
    """cpptraj 7.6.2 segfaults (rc=139) when stripping a prmtop with
    LENNARD_JONES_CCOEF (2AHJ_A on the GPU station); the geometric analysis does not use LJ."""
    import types

    from molechestra.analysis import cpptraj as cp
    pt = tmp_path / "SYS.prmtop"
    pt.write_text(_PRMTOP_C4)
    cfg = types.SimpleNamespace(prmtop=pt, outdir=tmp_path / "analysis")
    stripped = cp._parm_for_cpptraj(cfg)
    txt = stripped.read_text()
    assert stripped != pt and "LENNARD_JONES_CCOEF" not in txt
    assert "%FLAG POINTERS" in txt and "%FLAG RADII" in txt and "1.50000000E+00" in txt
    pt.write_text(_PRMTOP_C4.replace("LENNARD_JONES_CCOEF", "OTRA"))
    assert cp._parm_for_cpptraj(cfg) == pt


def test_export_gromacs_with_c4_aborts(tmp_path):
    """GROMACS does not represent the C4 and parmed loses it without warning."""
    from molechestra import export
    from molechestra.errors import PreflightError
    pt = tmp_path / "SYS.prmtop"
    pt.write_text(_PRMTOP_C4)
    with pytest.raises(PreflightError, match="12-6-4"):
        export._no_c4_for_gromacs(pt)
    pt.write_text("%FLAG POINTERS\n")
    export._no_c4_for_gromacs(pt)


@pytest.mark.parametrize("model,water,expected", [
    ("126", "tip3p", "2733"), ("1264", "tip3p", "8533"), ("126", "opc", "4429")])
def test_methods_declares_the_metal_ion_model(tmp_path, model, water,
                                                      expected):
    from molechestra.methods import CITATIONS, Data, _text
    extra = {"ion_model": model, "water": water, "buffer": 10.0,
             "c4_mask": ":ZN" if model == "1264" else None}
    state = {"stages": {"tleap": {"extra": extra, "args": {"water": water}}}}
    paragraphs, refs = _text(Data(tmp_path, state, "en"), "en")
    text = " ".join(paragraphs) + " ".join(CITATIONS.get(k, k) for k in refs)
    if water == "opc":
        assert "iones" not in refs        # the monovalent ions are not JC
    assert "metal" in " ".join(paragraphs).lower()
    assert expected in text
    if model == "1264":
        assert "add12_6_4" in text


# --------------------------------------------------------------------------- #
# F107: validation.json was written before the report was complete            #
# --------------------------------------------------------------------------- #
def test_validation_json_is_written_with_the_full_report(tmp_path,
                                                         monkeypatch):
    """stretched_bonds, geometry, declared_bonds_missing, ligand_heavy_atoms and
    c4_mask were added AFTER writing validation.json: they only reached
    state.json (seen on the GPU station with 2AHJ_A, 2026-10-17).

    F407: the keys are no longer written in `validate` but in each check, so
    what is checked now is that the complete write comes AFTER going through
    every check and BEFORE aborting. That all the keys really are there is
    measured on the system itself in test_f407_validate_checklist.py.
    F925: by behaviour, not by reading the source of `validate`: a key that
    the LAST check writes reaches validation.json, and it is on disk when the
    validation aborts."""
    import json

    from test_f407_validate_checklist import _probe_validate

    from molechestra import s10_validate
    from molechestra.errors import ValidationError

    def fails(s):
        return ["stand-in failure"]

    def last(s):
        s.report["written_by_the_last_check"] = True
        return []

    ctx, _seen = _probe_validate(tmp_path, monkeypatch, [fails, last])
    with pytest.raises(ValidationError, match="stand-in failure"):
        s10_validate.validate(ctx)
    report = json.loads((tmp_path / "validation.json").read_text())
    assert report["written_by_the_last_check"] is True


# --------------------------------------------------------------------------- #
# F109: --charge different from the SMILES passed silently                    #
# --------------------------------------------------------------------------- #
def test_charge_different_from_smiles_aborts_in_ligprep():
    """With ethanol (CCO, charge 0) and --charge 2 a 9-atom dication was
    parameterised without error: ligprep stored the forced charge as if it were the
    SMILES one and param's guard compared +2 with +2 (the GPU station, 2026-10-17)."""
    from argparse import Namespace

    from molechestra.errors import PreflightError
    from molechestra.s03_ligprep import _apply_charge_override
    with pytest.raises(PreflightError, match="SMILES"):
        _apply_charge_override(0, Namespace(charge="2"))


@pytest.mark.parametrize("requested", [None, "auto", "0"])
def test_charge_equal_or_auto_uses_the_smiles_one(requested):
    from argparse import Namespace

    from molechestra.s03_ligprep import _apply_charge_override
    assert _apply_charge_override(0, Namespace(charge=requested)) == 0


# --------------------------------------------------------------------------- #
# F110: --protein-h without hydrogens gave a docking without polar H          #
# --------------------------------------------------------------------------- #
_PDB_NO_H = (
    "ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00  0.00           N\n"
    "ATOM      2  CA  GLY A   1       1.450   0.000   0.000  1.00  0.00           C\n")
_PDB_WITH_H = _PDB_NO_H + (
    "ATOM      3  H   GLY A   1      -0.500   0.800   0.000  1.00  0.00           H\n")


def test_protein_h_without_hydrogens_aborts_in_recprep(tmp_path):
    """With a protein without H the receptor.pdbqt came out with 0 HD atoms and Vina
    ran anyway (1CRN on the GPU station: 0 HD against 69, 2026-10-17)."""
    from argparse import Namespace
    from types import SimpleNamespace

    from molechestra.errors import PreflightError
    from molechestra.s04_recprep import recprep
    pdb = tmp_path / "sinH.pdb"
    pdb.write_text(_PDB_NO_H)
    ctx = SimpleNamespace(args=Namespace(protein_h=str(pdb)), paths=SimpleNamespace())
    with pytest.raises(PreflightError, match="no hydrogen"):
        recprep(ctx)


def test_counts_hydrogens_by_element_or_by_name(tmp_path):
    from molechestra.s04_recprep import _n_hydrogens
    pdb = tmp_path / "p.pdb"
    pdb.write_text(_PDB_WITH_H)
    assert _n_hydrogens(pdb) == 1
    # no element column: the atom name is used (HB2, 1HB...)
    pdb.write_text("".join(l[:76] + "\n" for l in _PDB_WITH_H.splitlines()))
    assert _n_hydrogens(pdb) == 1
    # mercury without element ('HG' from column 13) is not an H; deuterium is
    hg = "HETATM    4 HG    HG A   2       5.000   0.000   0.000  1.00  0.00\n"
    d = "ATOM      5  D   GLY A   1      -0.500   0.800   0.000  1.00  0.00           D\n"
    pdb.write_text(_PDB_NO_H + hg)
    assert _n_hydrogens(pdb) == 0
    pdb.write_text(_PDB_NO_H + d)
    assert _n_hydrogens(pdb) == 1


def test_receptor_pdbqt_without_polar_h_aborts(tmp_path, monkeypatch):
    """The real consequence of F110: a pdbqt without HD (with a single water or a
    protonated HETATM the H count of the input is no longer 0)."""
    from types import SimpleNamespace

    from molechestra import s04_recprep
    from molechestra.errors import StageError
    q = tmp_path / "receptor.pdbqt"
    line = ("ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00  0.00"
             "     0.000 {}\n")
    paths = SimpleNamespace(receptor_combined=tmp_path / "recN.pdb",
                            receptor_pdbqt=q)
    ctx = SimpleNamespace(paths=paths)
    monkeypatch.setattr(s04_recprep, "_receptor_to_pdbqt",
                        lambda c, s, d: "Open Babel")
    q.write_text(line.format("N "))
    with pytest.raises(StageError, match="HD"):
        s04_recprep._receptor_pdbqt(ctx)
    q.write_text(line.format("N ") + line.format("HD"))
    s04_recprep._receptor_pdbqt(ctx)


def test_param_recomputes_smiles_charge_in_an_old_state():
    """F109, old directories: a state.json built earlier with --charge 2
    stores ligand_formal_charge=2 for 'CCO'; param must compare against
    the SMILES charge, not against that number."""
    pytest.importorskip("rdkit")
    from argparse import Namespace
    from types import SimpleNamespace

    from molechestra.errors import ValidationError
    from molechestra.s06_param import _resolve_charge
    meta = {"ligand_formal_charge": 2, "ligand_smiles": "CCO"}
    ctx = SimpleNamespace(args=Namespace(charge="2"),
                          state=SimpleNamespace(data={"meta": meta}))
    with pytest.raises(ValidationError, match="SMILES"):
        _resolve_charge(ctx)
    ctx.args.charge = None
    with pytest.raises(ValidationError, match="SMILES"):
        _resolve_charge(ctx)


# --------------------------------------------------------------------------- #
# F111: the background salt depended on the clock (addionsrand: srand(time(NULL))) #
# --------------------------------------------------------------------------- #
def _solv_p1(tmp_path, n_wat=30):
    """A solute of two residues and n_wat waters, as savepdb writes them (TER
    after each water, consecutive residue numbering)."""
    lin = []
    fmt = "ATOM  {:5d} {:<4s} {:<3s}  {:>4s}    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00\n"
    s = 1
    for r, name in ((1, "ALA"), (2, "LIG")):
        lin.append(fmt.format(s, " CA", name, str(r), r, 0.0, 0.0))
        s += 1
    lin.append("TER\n")
    for k in range(n_wat):
        r = 3 + k
        for at, dx in ((" O", 0.0), (" H1", 0.9), (" H2", -0.3)):
            lin.append(fmt.format(s, at, "WAT", str(r), 10.0 + k + dx, 1.0, 2.0))
            s += 1
        lin.append("TER\n")
    f = tmp_path / "solv_p1.pdb"
    f.write_text("".join(lin))
    return f


def test_f111_salt_water_choice_is_reproducible(tmp_path):
    from molechestra.s09_tleap import SALT_SEED, choose_salt_waters
    f = _solv_p1(tmp_path)
    a = choose_salt_waters(f, 4, SALT_SEED)
    assert a == choose_salt_waters(f, 4, SALT_SEED)        # same seed, same system
    assert a != choose_salt_waters(f, 4, SALT_SEED + 1)
    assert [x["ion"] for x in a] == ["cation", "anion"] * 4  # alternates, like addIonsRand
    idx = [x["residuo"] for x in a]
    assert len(set(idx)) == 8 and all(3 <= i <= 32 for i in idx)  # waters only, no repeats
    # the ion goes where the water's O was (the first atom, like addIonsRand)
    assert all(x["xyz"] == (10.0 + x["residuo"] - 3, 1.0, 2.0) for x in a)


def test_f111_too_few_waters_aborts(tmp_path):
    from molechestra.errors import StageError
    from molechestra.s09_tleap import choose_salt_waters
    with pytest.raises(StageError, match="waters"):
        choose_salt_waters(_solv_p1(tmp_path, n_wat=3), 2, 42)


def test_f111_salt_commands_replace_without_addionsrand():
    from molechestra.s09_tleap import salt_commands
    choice = [{"residuo": 5, "etiqueta": 5, "ion": "cation",
                 "xyz": (1.0, 2.0, 3.0)},
                {"residuo": 9, "etiqueta": 9, "ion": "anion",
                 "xyz": (4.0, 5.5, 6.0)}]
    txt = salt_commands(choice, "K+", "Cl-")
    assert "addionsrand" not in txt.lower()
    assert "s1 = copy K+\nset s1.1.1 position { 1.000 2.000 3.000 }\nmol = combine { mol s1 }" in txt
    assert "s2 = copy Cl-" in txt
    # removed from back to front: removing 5 first would shift 9
    assert txt.index("remove mol mol.9") < txt.index("remove mol mol.5")


def test_f111_tleap_no_longer_uses_addionsrand(tmp_path, monkeypatch):
    """F925: on the scripts the stage really hands to tleap, with background
    salt (400 box waters at 150 mM: one pair), not on its source."""
    from tleap_stage_harness import run_water

    run = run_water(tmp_path, monkeypatch, salt_mM=150.0, box_waters=400)
    assert run.extra["nacl_pairs"] == 1
    assert len(run.scripts) == 2
    assert "copy Na+" in run.scripts[1] and "copy Cl-" in run.scripts[1]
    for script in run.scripts:
        assert "addionsrand" not in script.lower()


# F412: `test_f111_pass_1_saves_in_unit_order` lives in
# tests/test_f412_tleap_scripts.py. It used to read the SOURCE of `tleap()`
# because the script was an f-string inside it; now it is a pure function and
# the test looks at the script it really generates.


def _solv_p1_with_crystal(tmp_path, order=("crystal", "counterions", "box")):
    """Solute (2 residues), 3 crystal waters, 2 Na+ from addions and 20 box
    waters, in the unit order saved by pass 1 (reorder off)."""
    fmt = "ATOM  {:5d} {:<4s} {:<3s}  {:>4s}    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00\n"
    blocks = {"crystal": [("WAT", 3)], "counterions": [("Na+", 2)],
               "box": [("WAT", 20)]}
    lin, s, r = [], 1, 0
    for name in ("ALA", "LIG"):
        r += 1
        lin.append(fmt.format(s, " CA", name, str(r), r, 0.0, 0.0))
        s += 1
    lin.append("TER\n")
    for b in order:
        for resname, n in blocks[b]:
            for _ in range(n):
                r += 1
                lin.append(fmt.format(s, " O" if resname == "WAT" else resname,
                                      resname, str(r), 100.0 + r, 0.0, 0.0))
                s += 1
                lin.append("TER\n")
    f = tmp_path / "solv_p1.pdb"
    f.write_text("".join(lin))
    return f


def test_f111_salt_uses_only_box_waters(tmp_path):
    """Project decision (2026-10-17): the salt does not replace crystal waters
    nor those of metal sites (they come in complex_tleap.pdb); only the box ones."""
    from molechestra.s09_tleap import choose_salt_waters
    f = _solv_p1_with_crystal(tmp_path)
    choice = choose_salt_waters(f, 8, 42, prior_waters=3)
    # residues: 1-2 solute, 3-5 crystal, 6-7 Na+, 8-27 box
    assert all(e["residuo"] >= 8 for e in choice)
    assert len({e["residuo"] for e in choice}) == 16


def test_f111_unexpected_order_aborts(tmp_path):
    """If another residue appeared after the box waters, the index
    is no longer reliable: it stops instead of deleting something else."""
    from molechestra.errors import StageError
    from molechestra.s09_tleap import choose_salt_waters
    f = _solv_p1_with_crystal(tmp_path, order=("crystal", "box", "counterions"))
    with pytest.raises(StageError, match="order"):
        choose_salt_waters(f, 2, 42, prior_waters=3)


def test_cofactor_with_crystal_h_does_not_duplicate_hydrogens(tmp_path):
    """F116: with a cofactor that carries deposited H (1VYR, 0.9 A), the crystal
    H came in as atoms and RDKit added its own: FMN came out with 68
    atoms (37 H) instead of 50 (19 H), H overlapping at < 0.1 A. The H come from the
    dictionary's protonation; those of the crystal are ignored."""
    pytest.importorskip("rdkit")
    import types

    from molechestra import mol2io
    from molechestra.pdbio import Atom, write_pdb
    from molechestra.s06_param import _mol2_from_ccd
    A = lambda n, x, y, el: Atom("HETATM", 0, n, "EOH", "A", 1, x, y, 0.0, el)  # noqa: E731
    raw = tmp_path / "cof_A.pdb"
    write_pdb(raw, [A("C1", 0.0, 0.0, "C"), A("C2", 1.52, 0.0, "C"),
                      A("O1", 2.0, 1.35, "O"), A("HO1", 2.9, 1.4, "H"),
                      A("H11", -0.4, 1.0, "H")])
    bonds = [{"a1": "C1", "a2": "C2", "order": 1}, {"a1": "C2", "a2": "O1", "order": 1},
             {"a1": "O1", "a2": "HO1", "order": 1}, {"a1": "C1", "a2": "H11", "order": 1}]
    ctx = types.SimpleNamespace(paths=types.SimpleNamespace(
        cof_param_ref=lambda r: tmp_path / f"{r}_ref.pdb"))
    target, charge, n = _mol2_from_ccd(ctx, "EOH", raw, bonds)
    at, _ = mol2io.read(target)
    names = [a["name"] for a in at]
    assert (n, charge) == (9, 0)                       # ethanol: 3 heavy + 6 H
    assert len(names) == len(set(names)) == 9


def _chain_with_caps(tmp_path, n_term="ACE", c_term="NME"):
    """ACE-ALA-ALA-NME (or NH2 at the end), as separate leaves it: all ATOM."""
    from molechestra.pdbio import Atom, write_pdb
    at = []
    def r(rn, rs, names):
        for k, (n, el) in enumerate(names):
            at.append(Atom("ATOM", 0, n, rn, "A", rs, rs * 3.8 + k * 0.3, 0.0, 0.0, el))
    r(n_term, 0, [("C", "C"), ("O", "O"), ("CH3", "C")])
    for rs in (1, 2):
        r("ALA", rs, [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("CB", "C")])
    r(c_term, 3, [("N", "N"), ("C", "C")] if c_term == "NME" else [("N", "N")])
    write_pdb(tmp_path / "protein_raw.pdb", at)
    return tmp_path / "protein_raw.pdb"


def test_caps_do_not_reach_pdb2pqr_and_return_in_place(tmp_path):
    """F117: pdb2pqr does not know ACE/NME ('non-integer charge') and protonate
    aborted with 2ZTA, 1HRC and 1PRW. The caps are removed before pdb2pqr and
    put back afterwards, in their place in the chain and with the ff14SB name."""
    from collections import OrderedDict

    from molechestra import pdbio
    from molechestra.s02_protonate import _restore_caps, _resid_key, _split_caps
    raw = _chain_with_caps(tmp_path, c_term="NH2")
    caps, entry = _split_caps(raw, tmp_path / "sin_tapas.pdb")
    assert {at.resname for at in pdbio.iter_atoms(entry)} == {"ALA"}
    assert set(caps) == {("A", 0), ("A", 3)}
    # what pdb2pqr would return: the two ALA (with H)
    residues = OrderedDict()
    for at in pdbio.iter_atoms(entry):
        residues.setdefault(_resid_key(at), []).append(at)
    new = _restore_caps(residues, caps, raw)
    assert list(new) == [("A", 0), ("A", 1), ("A", 2), ("A", 3)]
    assert new[("A", 0)][0].resname == "ACE"
    assert {a.resname for a in new[("A", 3)]} == {"NHE"}       # NH2 -> NHE


def test_without_caps_the_pdb2pqr_input_does_not_change(tmp_path):
    from molechestra.pdbio import Atom, write_pdb
    from molechestra.s02_protonate import _split_caps
    raw = tmp_path / "p.pdb"
    write_pdb(raw, [Atom("ATOM", 0, "N", "ALA", "A", 1, 0, 0, 0, "N")])
    caps, entry = _split_caps(raw, tmp_path / "x.pdb")
    assert caps == {} and entry == raw


def test_crystal_ace_is_not_a_modified_residue():
    """F117: ACE/NME/NH2 are caps that ff14SB already has: modres does not send them
    to be parameterised with the valence rules."""
    from molechestra import modres
    from molechestra.pdbio import Atom
    ats = [Atom("HETATM", 0, n, "ACE", "A", 0, x, 0, 0, el)
           for n, x, el in (("C", 0.0, "C"), ("O", 0.5, "O"), ("CH3", 1.0, "C"))]
    ats += [Atom("ATOM", 0, n, "ALA", "A", 1, 1.3 + x, 0, 0, el)
            for n, x, el in (("N", 0.0, "N"), ("CA", 1.4, "C"), ("C", 2.4, "C"))]
    hs = modres.detect(ats)
    assert [(h.code, h.reason) for h in hs] == [("ACE", "tapa")]
    assert modres.AMBER_CAPS["NH2"] == "NHE"


def test_caps_remove_the_oxt_and_terminal_h_added_by_pdb2pqr(tmp_path):
    """F117 (review): pdb2pqr runs without the caps and puts an OXT on the residue
    before an NME/NH2 (tleap aborted with an internal OXT) and H2/H3 on the one
    after an ACE (in the receptor, H 1.4 A from the ACE C). They are removed."""
    from collections import OrderedDict

    from molechestra import pdbio
    from molechestra.pdbio import Atom
    from molechestra.s02_protonate import _restore_caps, _resid_key, _split_caps
    raw = _chain_with_caps(tmp_path, c_term="NME")
    caps, entry = _split_caps(raw, tmp_path / "sin_tapas.pdb")
    residues = OrderedDict()
    for at in pdbio.iter_atoms(entry):
        residues.setdefault(_resid_key(at), []).append(at)
    # what pdb2pqr adds to the termini it sees
    residues[("A", 1)] += [Atom("ATOM", 0, n, "ALA", "A", 1, 0, 0, 0, "H")
                           for n in ("H", "H2", "H3")]
    residues[("A", 2)].append(Atom("ATOM", 0, "OXT", "ALA", "A", 2, 0, 0, 0, "O"))
    new = _restore_caps(residues, caps, raw)
    assert "OXT" not in {a.name for a in new[("A", 2)]}
    assert {a.name for a in new[("A", 1)] if a.element == "H"} == {"H"}


def test_a_loose_nme_is_not_a_cap():
    """F117 (review): in the CCD, NME is methylamine; if it is not bonded to the
    chain it is a ligand, not a cap."""
    from molechestra import modres
    from molechestra.pdbio import Atom
    ats = [Atom("ATOM", 0, n, "ALA", "A", 1, x, 0, 0, el)
           for n, x, el in (("N", 0.0, "N"), ("CA", 1.4, "C"), ("C", 2.4, "C"))]
    ats += [Atom("HETATM", 0, n, "NME", "A", 50, 20 + x, 0, 0, el)
            for n, x, el in (("N", 0.0, "N"), ("C", 1.4, "C"))]
    assert [h.reason for h in modres.detect(ats)] != ["tapa"]


def test_center_xyz_without_center_on_centres_there_not_on_fpocket(caplog):
    """F118: --center-xyz without --center-on xyz was ignored SILENTLY and in apo
    mode the box went to fpocket (p38a: 7.6 A from what was asked). The console wins:
    giving the coordinate means asking to centre there; if it clashes with another --center-on, it warns."""
    import types

    from molechestra.s01_separate import _center_mode
    a = types.SimpleNamespace(center_on=None, center_xyz="21.7,10.4,31.3")
    assert _center_mode(a, apo=True) == "xyz"
    assert _center_mode(a, apo=False) == "xyz"
    assert _center_mode(types.SimpleNamespace(center_on=None, center_xyz=None), apo=True) == "pocket"
    with caplog.at_level("WARNING", logger="molechestra"):
        b = types.SimpleNamespace(center_on="pocket", center_xyz="1,2,3")
        assert _center_mode(b, apo=True) == "pocket"
    assert "--center-xyz" in caplog.text


def test_chains_does_not_stop_on_metals_of_dropped_chains_f156():
    """F156: 4AZU with --chains A and --metal-sites mcpb (without --keep-ions) aborted
    in the metal guard because of the Cu of B, C and D, which --chains drops together
    with their protein. With --keep-ions they were already dropped (keep_structural_ions,
    same rule: unless they touch the remaining protein)."""
    from molechestra.pdbio import Atom
    from molechestra.s01_separate import metals_of_dropped_chains
    all_atoms = [
        Atom("ATOM", 1, "SG", "CYS", "A", 112, 0.0, 0.0, 0.0, "S"),
        Atom("HETATM", 2, "CU", "CU", "A", 400, 2.2, 0.0, 0.0, "CU"),
        Atom("ATOM", 3, "SG", "CYS", "B", 112, 50.0, 0.0, 0.0, "S"),
        Atom("HETATM", 4, "CU", "CU", "B", 401, 52.2, 0.0, 0.0, "CU"),
        # ion of another chain at the interface: it touches A's protein, it stays
        Atom("HETATM", 5, "ZN", "ZN", "C", 500, 0.0, 3.0, 0.0, "ZN"),
        Atom("HETATM", 6, "O", "NO3", "B", 402, 52.0, 3.0, 0.0, "O"),  # no metal
    ]
    assert metals_of_dropped_chains(all_atoms, {"A"}) == {("B", 401, "", "CU")}
    assert metals_of_dropped_chains(all_atoms, None) == set()


def test_f156_does_not_hide_an_interface_cluster_or_the_cofactor():
    """F156 review: only the monatomic IONS of other chains go away.
    An SF4 of chain B bound by a Cys of A (one Fe close, another far) must
    keep stopping the guard, and the requested cofactor is not touched."""
    from molechestra.pdbio import Atom
    from molechestra.s01_separate import metals_of_dropped_chains
    all_atoms = [
        Atom("ATOM", 1, "SG", "CYS", "A", 10, 0.0, 0.0, 0.0, "S"),
        Atom("HETATM", 2, "FE1", "SF4", "B", 300, 2.3, 0.0, 0.0, "FE"),
        Atom("HETATM", 3, "FE2", "SF4", "B", 300, 5.0, 3.0, 0.0, "FE"),
        Atom("HETATM", 4, "S1", "SF4", "B", 300, 4.0, 1.0, 0.0, "S"),
        Atom("HETATM", 5, "FE", "HEM", "H", 1, 40.0, 0.0, 0.0, "FE"),
        Atom("HETATM", 6, "NA", "HEM", "H", 1, 41.0, 0.0, 0.0, "N"),
    ]
    assert metals_of_dropped_chains(all_atoms, {"A"}) == set()
    assert metals_of_dropped_chains(all_atoms, {"A"}, cofactor="HEM") == set()


# --------------------------------------------------------------------------- #
# F206: addions deletes crystal waters and tleap does NOT renumber -> mol.N != position #
# --------------------------------------------------------------------------- #
def test_f206_remove_uses_the_tleap_label_not_the_pdb_position(tmp_path):
    """Measured on the GPU station with 3BOB and --keep-waters all (2026-11-19): with
    crystallographic waters, `addions` counts them as solvent and deletes the one that
    overlaps the counterion ('Solvent present: replacing closest with ion' /
    '(Replacing solvent molecule)' in the tleap output). tleap does NOT renumber:
    `desc mol` gives ... R<WAT 264> R<WAT 266> ... (gap at 265), but savepdb
    writes the residues consecutively. So mol.N = position + gaps, and
    `remove mol mol.<position>` deleted the residue BEFORE the chosen one."""
    from molechestra.s09_tleap import salt_commands, choose_salt_waters
    f = _solv_p1_with_crystal(tmp_path)   # 2 solute, 3 crystal, 2 Na+, 20 box
    e = choose_salt_waters(f, 4, 42, prior_waters=3, offset=1)
    assert all(x["etiqueta"] == x["residuo"] + 1 for x in e)
    txt = salt_commands(e, "Na+", "Cl-")
    removed = sorted(int(l.rsplit(".", 1)[1]) for l in txt.splitlines()
                      if l.startswith("remove mol"))
    assert removed == sorted(x["residuo"] + 1 for x in e)
    # the ion still goes to the position of the chosen water's O, not the neighbour's
    assert all(x["xyz"] == (100.0 + x["residuo"], 0.0, 0.0) for x in e)
    # with no deleted crystal waters (the default case) the index does not change
    e0 = choose_salt_waters(f, 4, 42, prior_waters=3)
    assert all(x["etiqueta"] == x["residuo"] for x in e0)
    assert [x["residuo"] for x in e0] == [x["residuo"] for x in e]


def test_f206_the_stage_measures_the_waters_addions_replaces(tmp_path,
                                                           monkeypatch):
    """The offset is not guessed: it is measured by saving the system RIGHT
    after addions (before solvating) and subtracting its waters from those of
    the complex.

    F412: that the SCRIPT saves that copy in the right place is checked on the
    generated script (tests/test_f412_tleap_scripts.py); here what is checked
    is that the stage MEASURES with it. F925: by running the stage (faked
    tleap), not by reading its source."""
    import json

    from tleap_stage_harness import run_water

    from molechestra.errors import StageError

    run = run_water(tmp_path / "a", monkeypatch, crystal_waters=3,
                    after_addions=2)
    salt = json.loads(run.salt_json.read_text(encoding="utf-8"))
    assert salt["aguas_complejo_pdb"] == 3
    assert salt["aguas_tras_addions"] == 2
    assert salt["desfase_mol_n"] == 1
    # without the copy after addions there is nothing to measure with
    sink: dict = {}
    with pytest.raises(StageError, match="ions_p1.pdb"):
        run_water(tmp_path / "b", monkeypatch, crystal_waters=3,
                  after_addions=2, write_ions_p1=False, sink=sink)
    assert len(sink["scripts"]) == 1


def test_f206_salt_overlapping_a_water_aborts(tmp_path):
    """Physical guard: a salt ion that did NOT replace its water sits 0.00 A
    from an oxygen. The same heavy-atom cutoff as `validate` is used
    (geometry.OVERLAP_CUTOFF_HEAVY)."""
    from molechestra.errors import StageError
    from molechestra.s09_tleap import verify_placed_salt
    fmt = "ATOM  {:5d} {:<4s} {:<3s}  {:>4s}    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00\n"
    lin = []
    for k in range(3):
        for at, dx in ((" O", 0.0), (" H1", 0.9), (" H2", -0.3)):
            lin.append(fmt.format(k * 3 + 1, at, "WAT", str(k + 1),
                                  10.0 * k + dx, 0.0, 0.0))
    f = tmp_path / "solv.pdb"
    f.write_text("".join(lin))
    # an ion far from every water: passes
    verify_placed_salt(f, [{"residuo": 9, "etiqueta": 9, "ion": "cation",
                                "xyz": (5.0, 0.0, 0.0)}])
    # an ion right on top of the second water's O: aborts (the F206 failure)
    with pytest.raises(StageError, match="overlapping"):
        verify_placed_salt(f, [{"residuo": 2, "etiqueta": 2, "ion": "anion",
                                    "xyz": (10.0, 0.0, 0.0)}])


def test_f206_offset_is_cross_checked_with_tleap_output(tmp_path,
                                                       monkeypatch):
    """Scientific review of F206: subtracting waters is an INFERENCE (it equally
    measures a water that `loadpdb` never created, which opens no gap). tleap writes
    one line per solvent molecule it replaces; measured on the GPU station,
    1 / 3 / 1 in 3BOB / 1F9Z / 1HZY, same as the offset."""
    from molechestra.s09_tleap import (
        REPLACED_WATER_MARK,
        replaced_waters_in_log,
    )
    segment = ("Grid extends from solute vdw + 1.37  to  7.37\n"
             "Solvent present: replacing closest with ion\n"
             f"{REPLACED_WATER_MARK}\n"
             "Placed Na+ in mol at (10.54, 13.51, 0.26).\n"
             "(No solvent overlap)\n"
             "Placed Na+ in mol at (11.97, -29.74, 9.79).\n"
             f"{REPLACED_WATER_MARK}\n")
    assert replaced_waters_in_log(segment) == 2
    assert replaced_waters_in_log("") == 0

    # and the stage aborts if that count does not match the water
    # subtraction (F925: by running the stage, not by reading its source)
    from tleap_stage_harness import run_water

    from molechestra.errors import StageError
    sink: dict = {}
    with pytest.raises(StageError, match="does not add up"):
        run_water(tmp_path, monkeypatch, crystal_waters=3, after_addions=2,
                  log_says=0, sink=sink)
    assert len(sink["scripts"]) == 1                     # no pass 2
