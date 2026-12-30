"""F202-F204: what the methods text CLAIMS versus what the files say.

All three were found running `molechestra methods` on a real system with the MD
already done (3ZDN_RR_loopv2_m1, MAO-N with FAD and a chiral substrate,
3 x 50 ns). The fixture values are those of that `state.json`/`validation.json`,
not invented:

  * F202: `dock.extra.best_affinity` = -6.784 (the BEST pose of the 26) and
    `placepose.extra.affinity` = -5.526 (pose 8, the one that was built).
    The system's `dock_energies.json` lists the 26 affinities and the eighth
    is -5.526. The text said the CHOSEN pose had -6.78.
  * F203: `param.extra.resp_qm.n_puntos` = 16744 is the LIGAND grid
    (26 atoms). The cofactor was parameterised separately
    (`meta.cofactor_param_key` = 'fad-qm2-gaff2-resp-n84', reused from the
    library) and its grid is not recorded in this state.json. The paragraph
    presented it as common to both.
  * F204: `tleap.extra.n_waters` = 17044 are the waters of the FIRST tleap
    pass; the second pass swapped 92 for the 46 NaCl pairs and the prmtop
    ended up with `validation.counts.WAT` = 16952 (17044 - 2*46). The assembly
    table already used 16952 and the paragraph said 17044, in the same file.

Pure Python: AmberTools is not needed.
"""
from __future__ import annotations

import json

from molechestra.methods import Data, _text

# --- the real state, trimmed to what is needed ------------------------------ #
STATE_3ZDN = {
    "version": 1,
    "stages": {
        "dock": {
            "status": "done",
            "extra": {"best_affinity": -6.784, "n_poses": 26,
                      "chosen_rank": 1, "preset": "exhaustive", "runs": 5,
                      "converged": True},
            "args": {"dock_preset": "exhaustive", "exhaustiveness": "None",
                     "poses": "None", "seed": "None"},
        },
        "placepose": {
            "status": "done",
            "extra": {"chosen_pose": 8, "select_by": "use-pose(8)",
                      "affinity": -5.526, "dist_reactive": 4.750962161411929},
            "args": {"select_by": "distance", "use_pose": "8",
                     "lig_reactive": "C7", "cof_reactive": "N5"},
        },
        "param": {
            "status": "done",
            "extra": {"charge": 0, "resname": "LIG", "ff": "gaff2",
                      "charge_model": "resp",
                      "resp_qm": {"metodo": "hf", "base": "6-31G*",
                                  "qwt": [0.0005, 0.001], "geometria": "none",
                                  "n_puntos": 16744, "psi4": "1.11"}},
            "args": {},
        },
        "tleap": {
            "status": "done",
            "extra": {"n_waters": 17044, "nacl_pairs": 46, "salt_mM": 150.0,
                      "buffer": 10.0, "salt_cation": "Na+",
                      "salt_anion": "Cl-", "box_shape": "oct",
                      "gaff": "gaff2", "water": "tip3p",
                      "ions_frcmod": ["frcmod.ionsjc_tip3p"],
                      "ion_model": None, "protein_ff": "ff14SB", "hmr": True},
            "args": {},
        },
    },
    "meta": {
        "dock_center": [-2.551, -29.733, 24.068],
        "dock_box": [20.0, 20.0, 20.0],
        "dock_preset": "exhaustive",
        "ligand_resname": "LIG", "ligand_charge": 0,
        "ligand_charge_model": "resp",
        "cofactor_lib_resname": "FAD", "cofactor_charge": -2,
        "cofactor_ff": "gaff2", "cofactor_charge_model": "resp",
        "cofactor_param_key": "fad-qm2-gaff2-resp-n84",
        "nacl_pairs": 46, "n_waters": 17044,
    },
}

VALIDATION_3ZDN = {
    "net_charge": 0.0, "natom_prmtop": 58544, "natom_inpcrd": 58544,
    "counts": {"LIG": 1, "FAD": 1, "Na+": 54, "Cl-": 46, "WAT": 16952},
    "salt_conc_mM": 150.6, "salt_requested_mM": 150.0,
    "salt_cation": "Na+", "salt_anion": "Cl-",
    "periodic_image": {"box_shape": "oct", "min_image_gap": 25.34,
                       "cutoff": 9.0, "ok": True},
}


def _data(tmp_path, lang="en"):
    (tmp_path / "validation.json").write_text(
        json.dumps(VALIDATION_3ZDN), encoding="utf-8")
    return Data(tmp_path, STATE_3ZDN, lang)


def _joined_text(tmp_path, lang="en"):
    paragraphs, _ = _text(_data(tmp_path, lang), lang)
    return " ".join(paragraphs)


# --------------------------------------------------------------------------- #
# F202                                                                         #
# --------------------------------------------------------------------------- #
def test_f202_the_reported_affinity_is_that_of_the_CHOSEN_pose(tmp_path):
    """-5.53 (pose 8, the one built), not -6.78 (the best of the 26)."""
    for lang in ("en", "es"):
        t = _joined_text(tmp_path, lang)
        assert "-5.53" in t, (lang, "the chosen pose's affinity is missing")
        assert "-6.78" not in t.split("References")[0], (
            lang, "reports the best affinity as if it were the pose's")


def test_f202_the_text_says_HOW_the_pose_was_chosen(tmp_path):
    """Pose 8 was chosen by hand (--use-pose 8): that goes in the methods."""
    t = _joined_text(tmp_path, "en")
    assert "8" in t and ("chosen by hand" in t or "selected by hand" in t), t


def test_f202_the_docking_declares_preset_and_runs(tmp_path):
    """Without the preset and the number of runs the docking cannot be repeated."""
    for lang, phrase in (("en", "5 independent runs"),
                      ("es", "5 corridas independientes")):
        t = _joined_text(tmp_path, lang)
        assert "'exhaustive'" in t, (lang, "the preset is missing")
        assert phrase in t, (lang, "the independent runs are missing")


# --------------------------------------------------------------------------- #
# F203                                                                         #
# --------------------------------------------------------------------------- #
def test_f203_the_ligand_MK_grid_is_not_attributed_to_the_cofactor(tmp_path):
    """16744 points is the ligand grid (26 atoms), not the FAD one."""
    for lang in ("en", "es"):
        t = _joined_text(tmp_path, lang)
        assert "16744" in t, (lang, "the ligand grid was lost")
        # the SENTENCE carrying the number cannot be the one about both
        sentence = next(f for f in t.split(". ") if "16744" in f)
        assert "cofactor" not in sentence.lower(), (
            lang, "the ligand grid is declared as if it were common",
            sentence)
        assert "ligand" in sentence.lower() or "ligando" in sentence.lower(), (
            lang, "the grid was left without an owner", sentence)


# --------------------------------------------------------------------------- #
# F204                                                                         #
# --------------------------------------------------------------------------- #
def test_f204_the_waters_in_the_text_are_those_of_the_prmtop(tmp_path):
    """16952 (validation.counts.WAT), not 17044 (the first tleap pass)."""
    for lang in ("en", "es"):
        t = _joined_text(tmp_path, lang)
        assert "16952" in t, (lang, "does not use the prmtop waters")
        assert "17044" not in t, (
            lang, "declares the waters from before adding the salt")
