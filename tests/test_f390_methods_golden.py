"""F390: golden text of `methods`, to split _text (cc 352, 1073 lines) without
changing a comma of what it writes.

It is a characterisation test: the fixture was generated with the code BEFORE
the split (`python3 -m pytest tests/test_f390_methods_golden.py --golden`) and
every later refactor has to reproduce it byte for byte. If a change to the
methods text is DELIBERATE, the fixture is regenerated in the same commit and
the diff is reviewed.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from molechestra.methods import Data, _text

GOLDEN = Path(__file__).parent / "fixtures" / "methods_golden.json"


def _state(**stages) -> dict:
    out = {"version": 1, "stages": {}}
    for name, body in stages.items():
        name = name.replace("_", "-")
        body.setdefault("status", "done")
        body.setdefault("args", {})
        body.setdefault("extra", {})
        out["stages"][name] = body
    return out


#: one case per section of _text, plus the combinations that change wording
CASES: dict[str, dict] = {
    # --- structure, gaps, chains
    "structure_only": _state(separate={
        "extra": {"pdb_id": "1CRN", "resolution": 1.5, "chains": ["A"],
                  "n_residues": 46, "method": "X-RAY DIFFRACTION"},
        "args": {"structure": "1CRN.cif", "chains": "A"}}),
    "gaps_modelled": _state(separate={
        "extra": {"pdb_id": "3ZDN", "resolution": 1.8, "chains": ["A"],
                  "gaps": [{"chain": "A", "after": 32, "before": 39,
                            "n_missing": 6}],
                  # F558: the real record of 'separate' (s01_separate.py)
                  "modeled_loops": {
                      "n_residuos": 6, "seed": 42,
                      "qc": {"intentos": [{"intento": i + 1, "ok": True}
                                          for i in range(8)], "elegido": 2},
                      "provenance": {"model_sha256": "0" * 64,
                                     "versions": {"pdbfixer": "1.11",
                                                  "openmm": "8.2"},
                                     "cpu_threads": 1}}},
        "args": {"on_gaps": "model", "max_gap": "8"}}),
    # --- protonation
    "protonation": _state(protonate={
        "extra": {"ph": 7.4, "propka": True, "his": {"A:64": "HIE"},
                  "n_his": 1},
        "args": {"ph": "7.4"}}),
    # --- ligand + docking + pose
    "ligand_and_docking": _state(
        ligprep={"extra": {"smiles": "CCO", "resname": "ETH", "charge": 0},
                 "args": {"smiles": "CCO"}},
        dock={"extra": {"best_affinity": -6.78, "n_poses": 20,
                        "chosen_rank": 1, "preset": "screen", "runs": 1,
                        "converged": True, "engine": "vina-cpu", "seed": 42,
                        "exhaustiveness": 32, "box": [20.0, 20.0, 20.0]},
              "args": {"dock_preset": "screen"}},
        placepose={"extra": {"chosen_pose": 1, "select_by": "distance",
                             "affinity": -6.78, "dist_reactive": 3.9},
                   "args": {"select_by": "distance", "lig_reactive": "C1",
                            "cof_reactive": "C4N"}}),
    # --- parameterisation (RESP and AM1-BCC)
    "param_resp": _state(param={
        "extra": {"charge": -1, "resname": "LIG", "ff": "gaff2",
                  "charge_model": "resp",
                  "resp_qm": {"metodo": "hf", "base": "6-31G*",
                              "qwt": [0.0005, 0.001], "geometria": "none",
                              "n_puntos": 16744, "psi4": "1.11"}}}),
    "param_am1bcc": _state(param={
        "extra": {"charge": 0, "resname": "LIG", "ff": "gaff2",
                  "charge_model": "abcg2"},
        "args": {"am1bcc": "True"}}),
    # --- system (tleap), with and without membrane
    "system_water_box": _state(tleap={
        "extra": {"n_waters": 17044, "nacl_pairs": 46, "salt_mM": 150.0,
                  "buffer": 10.0, "salt_cation": "Na+", "salt_anion": "Cl-",
                  "box_shape": "oct", "gaff": "gaff2", "water": "tip3p",
                  "ions_frcmod": ["frcmod.ionsjc_tip3p"],
                  "protein_ff": "ff14SB", "hmr": True}}),
    # F392: the modular residues are what s09_tleap records (a POPC is
    # PC + PA + OL), NOT {lipid: how many}. 220 POPC + 22 POPE would be
    # {"OL": 242, "PA": 220, "PE": 22, "PC": 220} and 121 + 121 phosphorus.
    "system_membrane": _state(tleap={
        "extra": {"n_waters": 9000, "salt_mM": 150.0, "salt_cation": "K+",
                  "salt_anion": "Cl-", "water": "tip3p",
                  "protein_ff": "ff14SB", "membrane": True,
                  "lipids": "POPC:POPE", "lipid_ratio": "9:1",
                  "lipid_ff": "lipid21",
                  "lipid_residues": {"OL": 242, "PA": 220, "PC": 220,
                                         "PE": 22},
                  "phosphorus_per_leaflet": [121, 121],
                  "leaflet_separation": 38.4,
                  "packmol_box": [80.0, 80.0, 100.0],
                  "prmtop_box": [78.9, 78.9, 98.2],
                  "preoriented": False}}),
    # F745: the default orientation (PPM3, with F748 declared) in an
    # asymmetric bilayer whose side was not checked against OPM (F749)
    "system_membrane_ppm3_asymmetric": _state(tleap={
        "extra": {"n_waters": 9000, "salt_mM": 150.0, "salt_cation": "K+",
                  "salt_anion": "Cl-", "water": "tip3p",
                  "protein_ff": "ff14SB", "membrane": True,
                  "lipids": "POPC//POPE", "asymmetric": True,
                  "lipid_ff": "lipid21",
                  "lipid_residues": {"OL": 242, "PA": 242, "PC": 121,
                                     "PE": 121},
                  "phosphorus_per_leaflet": [121, 121],
                  "leaflet_separation": 38.4,
                  "packmol_box": [80.0, 80.0, 100.0],
                  "prmtop_box": [78.9, 78.9, 98.2],
                  "preoriented": False, "orientation_method": "ppm3",
                  "n_ter": "in",
                  "orientation_check": {"opm": {
                      "status": "not in OPM", "side_verified": False}}}}),
    # --- MD (the eq stages of F386 included)
    "md_default": _state(**{"md-inputs": {
        "extra": {"temp": 300.0, "dt_ps": 0.002, "thermostat": "langevin",
                  "barostat": "mc", "gamma_ln": 2.0, "hmr": False,
                  "replicas": 3, "prod_ns": 50.0, "seeds": [1, 2, 3],
                  "eq_stages": [5.0, 2.0, 1.0, 0.5, 0.0], "heat_ps": 100.0,
                  "eq_ps": 500.0, "ntwx": 5000}}}),
    "md_restrained_last_stage": _state(**{"md-inputs": {
        "extra": {"temp": 310.0, "dt_ps": 0.004, "thermostat": "langevin",
                  "barostat": "mc", "gamma_ln": 2.0, "hmr": True,
                  "replicas": 1, "prod_ns": 10.0, "seeds": [7],
                  "eq_stages": [5.0, 2.0, 1.0], "heat_ps": 50.0,
                  "eq_ps": 300.0, "ntwx": 2500,
                  "crystal_water_residues": [307]}}}),
    # --- analysis
    "analysis": {"version": 1, "stages": {}, "analysis": {
        "stride": 5, "rmsd": {"mean": 1.8}, "mmgbsa": {"igb": 2,
        "dg": -10.2, "frames": 500, "radii": "mbondi2"}}},
    # --- nothing done yet: the text has to say so, not come out empty
    "empty": {"version": 1, "stages": {}},
}


def _render(tmp_path) -> dict:
    out = {}
    from molechestra.errors import PreflightError
    for name, state in CASES.items():
        for lang in ("es", "en"):
            d = Data(tmp_path, state, lang)
            try:
                paragraphs, cited = _text(d, lang)
            except PreflightError as e:
                # 'empty': with nothing recorded it aborts on purpose, and that
                # is part of the behaviour the golden pins
                out[f"{name}.{lang}"] = {"paragraphs": [], "cited": [],
                                         "aborts": str(e)}
                continue
            out[f"{name}.{lang}"] = {"paragraphs": paragraphs,
                                     "cited": sorted(cited)}
    return out


def test_f390_the_methods_text_is_the_same_as_the_golden_one(tmp_path,
                                                             request):
    got = _render(tmp_path)
    if request.config.getoption("--golden", default=False):
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(got, indent=1, ensure_ascii=False),
                          encoding="utf-8")
        pytest.skip(f"golden regenerated: {GOLDEN}")
    if not GOLDEN.exists():
        # M1 of the review: a skip here made the characterisation test pass
        # green without comparing anything if the .json was not committed
        pytest.fail(f"the golden fixture is missing ({GOLDEN}). Regenerate it "
                    f"with: pytest {Path(__file__).name} --golden")
    want = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert set(got) == set(want), "cases added or removed without regenerating"
    for key in sorted(want):
        assert got[key]["paragraphs"] == want[key]["paragraphs"], \
            f"the text of '{key}' changed"
        assert got[key]["cited"] == want[key]["cited"], \
            f"the citations of '{key}' changed"


def test_f390_the_golden_covers_every_section(tmp_path):
    """Guard: the fixture is worth as much as its coverage. Every section of
    _text has to appear in at least one case."""
    got = _render(tmp_path)
    text = " ".join(" ".join(v["paragraphs"]) for v in got.values()).lower()
    for mark in ("was built from", "ph ", "vina", "resp", "abcg2", "tip3p",
                 "lipid21", "langevin", "shake", "restraints"):
        assert mark in text, f"no case exercises '{mark}'"
