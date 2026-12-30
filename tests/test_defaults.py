"""F370/F371: one registry for the scientific defaults (molechestra/defaults.py).

The values are the ones each stage used BEFORE the registry existed (pinned
here by hand on purpose: changing one is a scientific decision and has to
break this file, CLAUDE.md "Defaults cientificos")."""
import argparse
import pathlib
import re

import pytest

#: what each stage resolved with no flag, no state.json and no --config on
#: 2026-11-24 (main 7eb0220), read from the code before the change
VALUES_BEFORE = {
    "protein_ff": "ff14SB",     # s09_tleap: `a.protein_ff or "ff14SB"`
    "water": "tip3p",           # s09_tleap: `(a.water or "tip3p").lower()`
    "box_shape": "oct",         # s09_tleap: `(a.box_shape or "oct")`
    "buffer": 10.0,             # s09_tleap.DEFAULT_BUFFER
    "salt_mM": 150.0,           # s09_tleap.DEFAULT_SALT_MM
    "salt_cation": "Na+",       # s09_tleap.DEFAULT_CATION
    "salt_anion": "Cl-",        # s09_tleap.DEFAULT_ANION
    "ion_model": "126",         # s09_tleap.DEFAULT_ION_MODEL (F105)
    "ph": 7.4,                  # s02_protonate.DEFAULT_PH (F106)
    "ff_ligand": "gaff2",       # s06_param.DEFAULT_LIGAND_FF
    "charge_model": "abcg2",    # s06_param.DEFAULT_CHARGE_MODEL
    "dt": 0.002,                # s11_mdinputs.DEFAULT_DT_PS
    "prod_ns": 50.0,            # s11_mdinputs.DEFAULT_PROD_NS
    "replicas": 3,              # s11_mdinputs.DEFAULT_REPLICAS
    "temp": 300.0,              # s11_mdinputs.DEFAULT_TEMP
    "gamma_ln": 2.0,            # s11_mdinputs.DEFAULT_GAMMA_LN
    "thermostat": "langevin",   # s11_mdinputs.DEFAULT_THERMOSTAT
    "barostat": "mc",           # s11_mdinputs.DEFAULT_BAROSTAT
}


#: F454: the parmchk2 penalty threshold. It is NOT a scientific default of the
#: protocol: it is the project's own threshold for "this analogy is weak enough
#: to be worth a look", in use since F125 for modified residues and extended to
#: the ligand from SMILES in F454. It lives in the registry so that the two
#: paths read ONE number instead of two that can drift apart.
F454_VALUES = {
    "parmchk2_penalty": 100.0,  # modres_param.HIGH_PENALTY, since F125
}


#: F461: how much of the contacts it started with a ligand has to keep at the
#: end of the equilibration NOT to be marked as having left the site. It is
#: not a value from the literature and nothing claims it is: it is the
#: project decision of 2026-11-28 ("once it breaks 90 % of the contacts with
#: the residues we consider that it came off"). What a CONTACT is does
#: not come in here: that is the cut-off the `contacts` analysis already uses
#: (analysis/constants.LIG_CONTACT_DISTANCE), so that there is one definition
#: of contact and not two.
F461_VALUES = {
    "site_contacts_retained_min": 0.10,   # sitecheck.RETAINED_MIN
}


#: F566: the unrestrained NPT stage of a bilayer (ns). Amber tutorial 38,
#: 08_npt_pbceq.in: "completing 5 ns of simulation in NPT" (equi_input.php).
F566_VALUES = {
    "membrane_eq_ns": 5.0,      # s11_mdinputs.MEMBRANE_EQ_NS
}


#: F650 (decision 2026-12-16): the angle between the membrane normal used and
#: OPM's above which a transmembrane protein is warned about. Lomize et al.,
#: NAR 2012 (doi 10.1093/nar/gkr703): the uncertainty of OPM's tilt between
#: structures of the same TM protein is "approximately 5" degrees.
F650_VALUES = {
    "opm_tilt_alarm_deg": 5.0,  # membrane_orient.OPM_TILT_ALARM_DEG
}


#: F730: the side of the bilayer the N-terminus goes to (--membrane-nter).
#: `in` is packmol-memgen's own default (AmberTools 26 main.py) and what every
#: membrane system of molechestra was built with before the flag existed.
F730_VALUES = {
    "membrane_nter": "in",      # membrane_orient.NTER_DEFAULT
}


#: F745 (project decision of 2026-12-17): PPM 3.0 orients the protein in the
#: membrane by default (benchmark tools/bench_orient/: 30/33 within 5 deg of
#: OPM against 11/33 with pymemembed; 8/8 barrels against 0/8).
F745_VALUES = {
    "membrane_orient": "ppm3",  # membrane_orient.ORIENT_DEFAULT
}


#: F747: the seed molechestra gives pymemembed's genetic algorithm with
#: --membrane-orient memembed (packmol-memgen cannot seed it). The project's
#: seed, the same as ETKDG, Vina and the salt (PROJECT.md section 2).
F747_VALUES = {
    "memembed_seed": 42,        # membrane_orient.MEMEMBED_SEED
}


def test_f370_registry_keeps_the_values_the_stages_used():
    """F413: the registry is VALUES_BEFORE (migration of F370) plus
    F413_VALUES (what was left), and nothing else: a value that appears
    without being pinned here is a scientific decision nobody wrote down."""
    from molechestra.defaults import DEFAULTS
    expected = {**VALUES_BEFORE, **F413_VALUES, **F454_VALUES, **F461_VALUES,
                **F566_VALUES, **F650_VALUES, **F730_VALUES,
                **F745_VALUES, **F747_VALUES}
    assert {k: d.value for k, d in DEFAULTS.items()} == expected
    for k, d in DEFAULTS.items():
        assert type(d.value) is type(expected[k]), k
        assert d.source.strip(), f"{k} has no declared source"


def test_f370_stage_constants_are_the_registry():
    from molechestra import s02_protonate, s06_param, s09_tleap, s11_mdinputs
    from molechestra.defaults import value
    pairs = [
        (s09_tleap.DEFAULT_BUFFER, "buffer"),
        (s09_tleap.DEFAULT_SALT_MM, "salt_mM"),
        (s09_tleap.DEFAULT_CATION, "salt_cation"),
        (s09_tleap.DEFAULT_ANION, "salt_anion"),
        (s09_tleap.DEFAULT_ION_MODEL, "ion_model"),
        (s02_protonate.DEFAULT_PH, "ph"),
        (s06_param.DEFAULT_LIGAND_FF, "ff_ligand"),
        (s06_param.DEFAULT_CHARGE_MODEL, "charge_model"),
        (s11_mdinputs.DEFAULT_DT_PS, "dt"),
        (s11_mdinputs.DEFAULT_PROD_NS, "prod_ns"),
        (s11_mdinputs.DEFAULT_REPLICAS, "replicas"),
        (s11_mdinputs.DEFAULT_TEMP, "temp"),
        (s11_mdinputs.DEFAULT_GAMMA_LN, "gamma_ln"),
        (s11_mdinputs.DEFAULT_THERMOSTAT, "thermostat"),
        (s11_mdinputs.DEFAULT_BAROSTAT, "barostat"),
    ]
    for const, name in pairs:
        assert const == value(name), name


def test_f370_default_helper_keeps_the_old_semantics():
    """`x or "tip3p"` for text (empty = not given) and `x if x is not None`
    for numbers (an explicit 0 is a value: --salt-mM 0 = only neutralise)."""
    from molechestra.defaults import default
    ns = argparse.Namespace
    assert default(ns(water=None), "water") == "tip3p"
    assert default(ns(water=""), "water") == "tip3p"
    assert default(ns(water="opc"), "water") == "opc"
    assert default(ns(), "protein_ff") == "ff14SB"
    assert default(ns(salt_mM=0.0), "salt_mM") == 0.0
    assert default(ns(salt_mM=None), "salt_mM") == 150.0
    with pytest.raises(KeyError):
        default(ns(), "not_a_default")


def test_f370_no_module_writes_the_defaults_by_hand():
    """`or "ff14SB"` was in 7 modules, `or "tip3p"` in 5, `"oct"` and the
    150 mM of the GUI by hand: changing the default left half the pipeline
    on the old value. (A mapping such as `"ff19SB" if ... else "ff14SB"`,
    which picks a library by force field, is not a default.)"""
    src = pathlib.Path(__file__).resolve().parents[1] / "molechestra"
    pat = re.compile(
        r"""\bor\s+["'](ff14sb|tip3p|oct)["']"""
        r"""|["']box_shape["']\s*,\s*["']oct["']"""
        r"""|\bor\s+150(\.0)?\b|,\s*150(\.0)?\)""", re.IGNORECASE)
    bad = []
    for f in src.rglob("*.py"):
        if f.name == "defaults.py":
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if pat.search(line.split("#", 1)[0]):
                bad.append(f"{f.relative_to(src)}:{i}")
    assert bad == []


def test_f370_cli_help_is_built_from_the_registry():
    from molechestra import cli
    from molechestra.defaults import DEFAULTS, shown
    sub = {a.dest: a for a in cli.build_parser()._subparsers._group_actions[0]
           .choices["all"]._actions}
    for name, d in DEFAULTS.items():
        if not d.flag:              # F413: it has no flag of its own
            continue
        assert name in sub, name
        assert shown(name) in (sub[name].help or ""), name


def test_f371_gui_shows_the_registry_default():
    """The GUI got the defaults by regex from the help: '--water' ('tip3p
    (default), spce, ...') opened EMPTY."""
    from molechestra import cli, gui
    from molechestra.defaults import DEFAULTS, shown
    cs = {c.dest: c for c in gui.fields(cli.build_parser(), "all")}
    assert cs["water"].initial == "tip3p"
    for name, d in DEFAULTS.items():
        if not d.flag:              # F413: it has no flag of its own
            continue
        assert cs[name].initial == shown(name), name


# --------------------------------------------------------------------------- #
# F413: what was left of the migration of F370                                #
# --------------------------------------------------------------------------- #
#: the values each module used before the migration, written by hand on
#: purpose: if one of these changes, it is a scientific decision and the test
#: has to be the one that says so.
F413_VALUES = {
    "box": (20.0, 20.0, 20.0),
    "exhaustiveness": 32,
    "poses": 20,
    "nac_cutoff": 4.0,
    "igb": 2,
    "saltcon": 0.150,
    "max_gap": 10,
    "eq_stages": (5.0, 2.0, 1.0, 0.5, 0.0),
    "dt_hmr": 0.004,
    "salt_seed": 42,
    "loops_seed": 42,
    "membrane_lipids": "POPC",
}


def test_f413_the_rest_of_the_defaults_are_in_the_registry():
    from molechestra.defaults import DEFAULTS, value

    for name, expected in F413_VALUES.items():
        assert name in DEFAULTS, f"{name} is not registered"
        assert value(name) == expected, name
        assert DEFAULTS[name].source, f"{name} without a source"


def test_f413_the_module_constants_are_the_registry():
    """Each stage keeps its name (`DEFAULT_BOX`, `NAC_CUTOFF`...) but reads it
    from the registry: that is what stops them drifting apart."""
    from molechestra import loops, membrane, mmgbsa, s05_dock, s09_tleap, s11_mdinputs
    from molechestra.analysis import constants
    from molechestra.defaults import value

    assert s05_dock.DEFAULT_BOX == list(value("box"))
    assert constants.NAC_CUTOFF == value("nac_cutoff")
    assert mmgbsa.DEFAULT_IGB == value("igb")
    assert mmgbsa.DEFAULT_SALTCON == value("saltcon")
    assert loops.DEFAULT_MAX_GAP == value("max_gap")
    assert s11_mdinputs.DEFAULT_EQ_STAGES == value("eq_stages")
    assert s11_mdinputs.HMR_DT_PS == value("dt_hmr")
    assert s09_tleap.SALT_SEED == value("salt_seed")
    assert membrane.DEFAULT_LIPIDS == value("membrane_lipids")


def test_f413_a_mutable_default_is_not_shared():
    """`box` is a list in `s05_dock`: handing out the registry's object would
    let anyone mutate the default for the whole process."""
    from molechestra import s05_dock
    from molechestra.defaults import value

    box = s05_dock.DEFAULT_BOX
    assert box is not value("box")
    box_again = list(value("box"))
    box_again[0] = 999.0
    assert list(value("box"))[0] == 20.0


def test_f413_the_values_without_a_flag_are_marked_as_such():
    """The key of the registry is the argparse `dest`... except for the ones
    that have no flag (the seed of the salt, the dt of the HMR). They are
    marked so that the help test does not demand a flag that does not exist."""
    from molechestra.defaults import DEFAULTS

    assert DEFAULTS["salt_seed"].flag is False
    assert DEFAULTS["dt_hmr"].flag is False
    assert DEFAULTS["membrane_lipids"].flag is False
    assert DEFAULTS["protein_ff"].flag is True
