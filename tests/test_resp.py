"""Tests for the RESP path (HF/6-31G(d) charges) and the accuracy levels.

None of them needs Psi4: they test the grid, the .esp format, the fit
restraints and the level logic. What DOES need Psi4 was verified by hand
against the published ff14SB charges and recorded in PROJECT.md §5.18.
"""

import math

import pytest

from molechestra import resp
from molechestra.errors import StageError
from molechestra.resp_worker import (
    BOHR,
    LAYERS,
    MK_RADII,
    _sphere,
    _subsample,
    write_esp,
    mk_grid,
)


# --------------------------------------------------------------------------- #
# Merz-Singh-Kollman grid                                                      #
# --------------------------------------------------------------------------- #
def test_the_fibonacci_sphere_is_on_the_unit_sphere():
    p = _sphere(200)
    assert len(p) == 200
    for x, y, z in p:
        assert abs(math.sqrt(x * x + y * y + z * z) - 1.0) < 1e-9


def test_the_sphere_does_not_crowd_points_at_the_poles():
    """A lat/lon mesh crowds them and the fit weighs all points equally: two
    arbitrary caps per atom would have more say than the rest."""
    zs = sorted(z for _, _, z in _sphere(1000))
    # for a uniform distribution on the sphere, z is uniform in [-1, 1]
    for cut in (-0.5, 0.0, 0.5):
        frac = sum(1 for z in zs if z < cut) / len(zs)
        assert abs(frac - (cut + 1) / 2) < 0.02


def test_no_grid_point_falls_inside_the_molecule():
    """The inner layer is 1.4 x vdW: a point closer than that to ANY atom is
    'inside' and the ESP there describes nothing useful."""
    symbols = ["C", "O", "H", "H"]
    xyz = [(0, 0, 0), (1.22, 0, 0), (-0.55, 0.94, 0), (-0.55, -0.94, 0)]
    points = mk_grid(symbols, xyz, density=2.0)
    assert points
    for p in points:
        for s, c in zip(symbols, xyz):
            d = math.dist(p, c)
            assert d >= LAYERS[0] * MK_RADII[s] - 1e-6


def test_every_point_is_on_some_layer():
    symbols = ["N", "H"]
    xyz = [(0, 0, 0), (1.0, 0, 0)]
    points = mk_grid(symbols, xyz, density=3.0)
    radii = [LAYERS[-1] * MK_RADII[s] for s in symbols]
    for p in points:
        assert any(math.dist(p, c) <= r + 1e-6
                   for c, r in zip(xyz, radii))


def test_the_density_sets_how_many_points_come_out():
    symbols, xyz = ["C"], [(0, 0, 0)]
    few = mk_grid(symbols, xyz, density=1.0)
    many = mk_grid(symbols, xyz, density=8.0)
    assert len(many) > 5 * len(few)


def test_a_rare_element_uses_the_default_radius_and_does_not_crash():
    assert mk_grid(["ZR"], [(0, 0, 0)], density=1.0)


def test_subsampling_keeps_the_proportion_between_layers():
    """Truncating at the end would keep only the first layers."""
    points = [(i, 0, 0) for i in range(1000)]
    out, step = _subsample(points, 100)
    assert len(out) <= 100 and step == 10
    assert out[0] == (0, 0, 0) and out[-1][0] > 900


def test_subsampling_leaves_a_small_grid_alone():
    points = [(i, 0, 0) for i in range(10)]
    out, step = _subsample(points, 100)
    assert out == points and step == 1


# --------------------------------------------------------------------------- #
# The .esp format                                                              #
# --------------------------------------------------------------------------- #
def test_the_esp_is_in_bohr_and_in_the_format_resp_reads(tmp_path):
    """The AmberTools `resp` program reads a fixed-column format: if the widths
    change, it reads garbage without complaining."""
    p = tmp_path / "x.esp"
    write_esp(p, [(1.0, 0.0, 0.0)], [(2.0, 0.0, 0.0)], [0.05])
    lines = p.read_text().splitlines()
    assert lines[0] == f"{1:5d}{1:5d}{0:5d}"
    assert len(lines[1]) == 32 + 16 + 16
    assert len(lines[2]) == 16 * 4
    # 1 A = 1/0.529177 bohr
    assert abs(float(lines[1][:32]) - 1.0 / BOHR) < 1e-6
    assert abs(float(lines[2][:16]) - 0.05) < 1e-9
    assert abs(float(lines[2][16:32]) - 2.0 / BOHR) < 1e-6


# --------------------------------------------------------------------------- #
# Fit restraints                                                               #
# --------------------------------------------------------------------------- #
def _atoms(names):
    return [{"name": n, "x": 0.0, "y": 0.0, "z": 0.0} for n in names]


CAP = {"CAY", "HY1", "HY2", "HY3", "CY", "OY",
        "NT", "HNT", "CAT", "HT1", "HT2", "HT3"}
NAMES = ["CAY", "HY1", "HY2", "HY3", "CY", "OY",
           "N", "H", "CA", "HA", "CB", "C", "O",
           "NT", "HNT", "CAT", "HT1", "HT2", "HT3"]


def test_only_the_four_peptide_bond_atoms_are_fixed():
    """Also fixing CA/HA sends 0.7 e of compensation to CB: measured on CSD,
    CB went from -0.485 to -1.182."""
    fixed = {"N": -0.4157, "H": 0.2719, "CA": 0.0213, "HA": 0.1124,
             "C": 0.5973, "O": -0.5679}
    txt, info = resp.constraints_file(_atoms(NAMES), CAP, fixed)
    assert sorted(info["fijas"]) == ["C", "H", "N", "O"]
    assert resp.FIXED_BACKBONE == ("N", "H", "C", "O")
    # neither CA (index 9) nor HA (10) may appear frozen
    frozen = {int(l.split()[-1]) for l in txt.splitlines()
                  if l.startswith("CHARGE")}
    assert NAMES.index("CA") + 1 not in frozen
    assert NAMES.index("HA") + 1 not in frozen
    assert frozen == {NAMES.index(n) + 1 for n in ("N", "H", "C", "O")}


def test_the_two_caps_are_forced_to_sum_to_zero_separately():
    """Each cap neutral on its own is what leaves the residue with an integer
    charge; a single joint restraint would allow +0.3 on one and -0.3 on the
    other."""
    txt, info = resp.constraints_file(_atoms(NAMES), CAP, {})
    groups = [l for l in txt.splitlines() if l.startswith("GROUP")]
    assert len(groups) == 2 and info["grupos"] == [6, 6]
    for g in groups:
        assert abs(float(g.split()[2])) < 1e-9


def test_restraint_indices_are_1_based():
    txt, _ = resp.constraints_file(_atoms(NAMES), CAP,
                                        {"N": -0.4157})
    row = next(l for l in txt.splitlines() if l.startswith("CHARGE"))
    assert int(row.split()[-1]) == NAMES.index("N") + 1
    group_atoms = [int(l.split()[1]) for l in txt.splitlines()
                    if l.startswith("ATOM")]
    assert min(group_atoms) == 1


def test_aborts_if_a_cap_atom_is_not_declared_as_cap():
    """If 'CAY' were a residue atom, forcing it to sum to zero with the rest of
    the cap would take charge away from the residue without anything failing."""
    with pytest.raises(StageError, match="are not cap atoms"):
        resp.constraints_file(_atoms(NAMES), CAP - {"CAY"}, {})


def test_a_molecule_without_caps_generates_no_groups():
    txt, info = resp.constraints_file(_atoms(["N", "CA", "C", "O"]),
                                           set(), {})
    assert info["grupos"] == [] and "GROUP" not in txt


# --------------------------------------------------------------------------- #
# Reading the charges                                                          #
# --------------------------------------------------------------------------- #
def test_read_qout_takes_the_first_n_charges(tmp_path):
    p = tmp_path / "q"
    p.write_text("  0.100000 -0.200000  0.300000\n -0.400000\n")
    assert resp.read_qout(p, 3) == [0.1, -0.2, 0.3]


def test_read_qout_aborts_if_charges_are_missing(tmp_path):
    p = tmp_path / "q"
    p.write_text("  0.100000\n")
    with pytest.raises(StageError, match="are needed"):
        resp.read_qout(p, 5)


# --------------------------------------------------------------------------- #
# Element from the name                                                        #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name,expected", [
    ("CA", "C"), ("N", "N"), ("HB1", "H"), ("OD2", "O"), ("SG", "S"),
    ("P", "P"), ("CL1", "Cl"), ("1HH3", "H"),
])
def test_the_element_comes_from_the_name_not_the_gaff_type(name, expected):
    """The typed mol2 carries GAFF types ('ca', 'n3', 'hn'), which are NOT
    elements: passing them to Psi4 would give another molecule."""
    assert resp._element({"name": name}) == expected


def test_a_name_without_letters_aborts():
    with pytest.raises(StageError):
        resp._element({"name": "123"})


# --------------------------------------------------------------------------- #
# Availability                                                                 #
# --------------------------------------------------------------------------- #
def test_without_qm_env_says_how_to_create_it(monkeypatch, tmp_path):
    monkeypatch.setattr(resp, "interpreter", lambda a: None)
    ok, why = resp.available(object())
    assert not ok
    assert "conda create" in why and resp.ENV_QM in why


def test_the_explicit_interpreter_wins(tmp_path):
    from types import SimpleNamespace
    py = tmp_path / "python"
    py.write_text("")
    args = SimpleNamespace(resp_python=str(py))
    assert resp.interpreter(args) == py


# --------------------------------------------------------------------------- #
# Citations                                                                    #
# --------------------------------------------------------------------------- #
def test_every_resp_citation_has_a_doi():
    assert resp.CITATIONS
    for key, text in resp.CITATIONS.items():
        assert "doi:" in text.lower(), key


# --------------------------------------------------------------------------- #
# The methods paragraph                                                        #
# --------------------------------------------------------------------------- #
INFO_RESP = [{"charge_model": "resp", "ff": "gaff2", "protein_ff": "ff14SB",
              "resp_fijas": ["C", "H", "N", "O"],
              "resp_qm": {"metodo": "hf", "base": "6-31G*",
                          "geometria": "none", "n_puntos": 15600}}]


@pytest.mark.parametrize("es", [True, False])
def test_the_methods_paragraph_states_what_must_be_stated(es):
    """A methods section that does not state the level of theory, what was
    restrained and on which geometry, is no good for publishing."""
    from molechestra.methods import _resp_paragraph

    txt = _resp_paragraph("CSD A118", INFO_RESP, "gaff2", "ff14SB",
                        lambda c: None, es)
    assert "HF/6-31G*" in txt
    assert "RESP" in txt
    assert "0,0005" in txt or "0.0005" in txt
    assert "Merz-Singh-Kollman" in txt and "15600" in txt
    assert "ff14SB" in txt
    assert "C, H, N, O" in txt
    # the declared limitations
    assert ("unica conformacion" in txt) or ("single conformation" in txt)


def test_the_methods_paragraph_records_the_resp_citations():
    from molechestra.methods import _resp_paragraph

    seen = []
    _resp_paragraph("X", INFO_RESP, "gaff2", "ff14SB", seen.append, True)
    assert len(seen) == len(resp.CITATIONS)
    # KEYS are recorded, and each has to resolve in the final list
    # (before, the text was recorded and `molechestra methods` died with KeyError)
    from molechestra.methods import CITATIONS
    texts = [CITATIONS[c] for c in seen]
    assert any("Bayly" in c for c in texts)
    assert any("Psi4" in c for c in texts)


def test_the_fallback_does_not_say_resp():
    """If the residue went through the AM1-BCC path, the paragraph must NOT talk
    about RESP: it would declare a level of theory that was not used."""
    from molechestra.methods import _bcc_paragraph

    txt = _bcc_paragraph("CSD A118", "gaff2", "abcg2", "ff14SB", True)
    assert "ABCG2" in txt and "6-31G" not in txt
