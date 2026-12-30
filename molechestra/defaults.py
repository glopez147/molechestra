"""The scientific defaults of molechestra: ONE place for each value (F370).

Before this module the same default was written by hand in many places
(`or "ff14SB"` in 7 modules, `or "tip3p"` in 5, `"oct"`, the 150 mM of the
salt in s09, in the help of the CLI and as a literal in the GUI): changing it
in one place left the rest of the pipeline on the old value.

The key is the argparse `dest` of the flag that overrides it. The value is
what a stage uses when the flag, state.json, --config and the library did not
give one (precedence of PROJECT.md §2, resolved in `cli.inherit_args`): it is
the LAST step of that chain, so the `all` flags keep `default=None` and each
stage asks this registry with `default(args, name)`.

Changing a value is a scientific decision (CLAUDE.md, "Defaults
cientificos"): `tests/test_defaults.py` pins every one of them on purpose.

This module imports nothing from molechestra, so any module can import it.
"""

from __future__ import annotations

from dataclasses import dataclass

#: the summary of the protocol defaults the sources below point to
_PROTOCOL = 'CLAUDE.md "Defaults cientificos"; PROJECT.md §2 and §5.7'


@dataclass(frozen=True)
class Default:
    value: object
    source: str
    #: F413: is there a flag with this `dest` that overrides it? A few
    #: values of the protocol have none (the seed of the salt, the dt of
    #: the HMR, the default composition of the bilayer): they are in the
    #: registry all the same, because the point is that there is ONE
    #: place, not that there is a flag.
    flag: bool = True


DEFAULTS: dict[str, Default] = {
    # ------------------------------------------------------------ tleap ------
    "protein_ff": Default("ff14SB", f"{_PROTOCOL} (ff14SB + TIP3P)"),
    "water": Default("tip3p", f"{_PROTOCOL} (ff14SB + TIP3P); the box and "
                              "the ion set come from s09_tleap.WATER_MODELS"),
    "box_shape": Default("oct", f"{_PROTOCOL} (truncated octahedron)"),
    "buffer": Default(10.0, f"{_PROTOCOL}: distance (A) from the solute to "
                            "the edge of the water box"),
    "salt_mM": Default(150.0, f"{_PROTOCOL}: physiological background salt, "
                              "N = round(salt_mM * waters / 55500)"),
    "salt_cation": Default("Na+", f"{_PROTOCOL}: NaCl background salt "
                                  "(Joung-Cheatham ions)"),
    "salt_anion": Default("Cl-", f"{_PROTOCOL}: NaCl background salt "
                                 "(Joung-Cheatham ions)"),
    "ion_model": Default("126", "Li/Merz 12-6 'normal usage' of AmberTools; "
                                "project decision of 2026-10-17 (F105, see "
                                "s09_tleap.ION_MODELS)"),
    # ------------------------------------------------------ protonation ------
    "ph": Default(7.4, f"{_PROTOCOL}: pH of the protocol, a single source "
                       "for protonate/ligprep/recprep/param/methods (F106)"),
    # ---------------------------------------------------------- ligand -------
    "ff_ligand": Default("gaff2", f"{_PROTOCOL} (GAFF2); see the comment of "
                                  "s06_param.LIGAND_FFS"),
    "charge_model": Default("abcg2", f"{_PROTOCOL} (ABCG2 with --am1bcc and "
                                     "as the RESP fallback); see "
                                     "s06_param.CHARGE_MODELS"),
    # ------------------------------------------------------ md-inputs --------
    "dt": Default(0.002, f"{_PROTOCOL}: 2 fs with SHAKE on the H "
                         "(4 fs with --hmr: s11_mdinputs.HMR_DT_PS)"),
    "prod_ns": Default(50.0, f"{_PROTOCOL}: production per replica (ns)"),
    "replicas": Default(3, f"{_PROTOCOL}: independent replicas"),
    "temp": Default(300.0, "production temperature (K): the value "
                           "s11_mdinputs.DEFAULT_TEMP already used, the end "
                           "of the heat.in 100->300 K ramp (PROJECT.md)"),
    "gamma_ln": Default(2.0, f"{_PROTOCOL}: Langevin collision frequency "
                             "(ps^-1)"),
    "thermostat": Default("langevin", f"{_PROTOCOL}: Langevin, ntt=3"),
    "barostat": Default("mc", f"{_PROTOCOL}: Monte Carlo, barostat=2"),
    # ---------------------------------------------------------- docking ------
    "box": Default((20.0, 20.0, 20.0), f"{_PROTOCOL}: docking box of 20 A a "
                                       "side (s05_dock.DEFAULT_BOX)"),
    "exhaustiveness": Default(32, f"{_PROTOCOL}: the 'publication' preset of "
                                  "dockparams.PRESETS (Vina's default, 8, is "
                                  "the minimum for screening)"),
    "poses": Default(20, f"{_PROTOCOL}: poses kept, the 'publication' preset "
                         "of dockparams.PRESETS (Vina's default is 9)"),
    # --------------------------------------------------------- analysis ------
    "nac_cutoff": Default(4.0, "threshold (A) below which the reactive "
                               "distance is taken as productive: the 'near "
                               "attack conformation' criterion used in 5G6R "
                               f"({_PROTOCOL})", flag=False),
    "igb": Default(2, "igb=2 (Onufriev-Bashford-Case, OBC I) is the de facto "
                      "default for protein-ligand complexes and the one most "
                      "of the comparable literature uses; it needs mbondi2 "
                      f"radii ({_PROTOCOL})", flag=False),
    "saltcon": Default(0.150, "salt concentration of the MM/GBSA screening "
                              "term (M), the same as the box's", flag=False),
    # ------------------------------------------------------------- prep ------
    "max_gap": Default(10, "how many residues in a row are rebuilt at most "
                           "(--on-gaps model; loops.DEFAULT_MAX_GAP)"),
    "eq_stages": Default((5.0, 2.0, 1.0, 0.5, 0.0),
                         f"{_PROTOCOL}: stepwise release of the restraints "
                         "during the equilibration (kcal/mol A^2). Going from "
                         "1 to 0 in one jump shoves the solute right as "
                         "production starts"),
    "membrane_eq_ns": Default(
        5.0,
        "F566: NPT stage WITHOUT positional restraints that a --membrane "
        "system runs after the restrained eq ramp and before production (ns). "
        "Amber tutorial 38 (packmol-memgen + Lipid21, equi_input.php) ends its "
        "thermalisation with 08_npt_pbceq.in, NPT without restraints 'to "
        "equilibrate PBC dimensions', 'completing 5 ns of simulation in NPT' "
        "(that file is 2,440,000 steps x 2 fs = 4.88 ns; molechestra takes the "
        "5 ns the tutorial states). It is a floor, not a guarantee: the "
        "tutorial itself warns 'you might require longer', LiveCoMS (Smith, "
        "Klauda & Sodt 2019, doi 10.33011/livecoms.1.1.5966) gives 5-10 ns "
        "for one-component bilayers and 100+ ns for mixtures, and Lipid21 "
        "(doi 10.1021/acs.jctc.1c01217) equilibrated 100 ns; 'analyze' "
        "checks the plateau of the xy area (F567)"),
    # --- without a flag of their own ---
    "dt_hmr": Default(0.004, f"{_PROTOCOL}: time step with hydrogen mass "
                             "repartitioning (tleap --hmr). It is only stable "
                             "on a repartitioned prmtop", flag=False),
    "salt_seed": Default(42, "seed of the choice of waters the salt replaces "
                             "(F111). The same one as ETKDG and Vina "
                             "(PROJECT.md §2: fixed seeds)", flag=False),
    "loops_seed": Default(42, "seed of the Langevin integrator PDBFixer's "
                              "addMissingAtoms runs to relieve clashes and "
                              "of the H placement of the refinement "
                              "(F556); attempt i of the loop model uses "
                              "loops_seed + i. The same one as ETKDG and Vina "
                              "(PROJECT.md §2: fixed seeds)", flag=False),
    "memembed_seed": Default(42, "F747: seed molechestra gives pymemembed's "
                                 "genetic algorithm (numpy's global RNG and "
                                 "numba's, one thread) when it orients with "
                                 "--membrane-orient memembed; packmol-memgen "
                                 "has no option to seed it. The same one as "
                                 "ETKDG and Vina (PROJECT.md §2: fixed "
                                 "seeds)", flag=False),
    "membrane_lipids": Default("POPC", "default composition: the most widely "
                                       "used model bilayer and one of the "
                                       "ones the Lipid21 paper validates "
                                       "against experiment (Table 3: area per "
                                       "lipid 63.92 +- 0.09 A^2 at 303 K "
                                       "against 64.3 and 68.3 experimental)",
                               flag=False),
    "membrane_orient": Default(
        "ppm3",
        "F745 (project decision of 2026-12-17): how the protein is oriented "
        "in the membrane (--membrane-orient). Benchmark of molechestra "
        "(tools/bench_orient/, 36 OPM transmembrane entries, 33 that span "
        "OPM's slab, each from a random rotation): PPM 3.0 (Lomize, Todd & "
        "Pogozheva, Protein Sci. 2022, 31, 209, doi 10.1002/pro.4219) within "
        "5 deg of OPM in 30/33, pymemembed (packmol-memgen's MEMEMBED, the "
        "previous default) in 11/33, and in 0/8 beta barrels (F746); "
        "pymemembed is not seeded by packmol-memgen, PPM3 gave identical "
        "output on repetition (F745/F747, n = 4). OPM is itself computed with PPM, so the agreement means "
        "molechestra delivers the reference the community uses, not that PPM3 is "
        "physically more correct for alpha-helical proteins. 'memembed' "
        "stays an option; a system already built keeps the method it was "
        "oriented with (state.json)"),
    "membrane_nter": Default(
        "in",
        "F730: which side of the bilayer the N-terminus of the protein is "
        "put on when molechestra orients it (--membrane-nter, packmol-memgen's "
        "--n_ter). It is packmol-memgen's own default and what every molechestra "
        "membrane system was built with until now: AmberTools 26 main.py, "
        "'By default proteins are oriented with the n_ter oriented in (or "
        "down)' and `self.n_ter = [\"in\"]*len(lipids)` when the flag is not "
        "given; the same word goes into the orienting program (pymemembed by "
        "default in AmberTools 26, or the C++ MEMEMBED with "
        "--classic_memembed) and into the PPM3 deck. "
        "It is NOT a measured optimum: the side is biology (the topology of "
        "the protein), and molechestra cannot know it. When OPM's file declares "
        "it (REMARK OPM, e.g. 1AFO 'out') molechestra warns if this default "
        "disagrees and changes nothing"),
    "parmchk2_penalty": Default(
        100.0,
        "parmchk2 penalty above which a parameter is a WEAK analogy and is "
        "worth a look. It has no external source: it is the project's own "
        "threshold, in use since F125 for modified residues and extended to "
        "the ligand in F454. The scale is parmchk2's: 0 means an exact "
        "analogue, and a real run has shown 462.5 (the guanidinium torsions "
        "of 7B7G's B11, PROJECT.md §12.25)", flag=False),
    "site_contacts_retained_min": Default(
        0.10,
        "fraction of the contacts it started with that a ligand has to still "
        "have at the end of the equilibration for molechestra NOT to mark it as "
        "having left the site (F461). It has no bibliographic source and none "
        "is claimed: it is the project decision of 2026-11-28, 'when it "
        "breaks 90 % of the contacts with the residues we take it to have "
        "separated'. What a contact IS comes from the `contacts` analysis, "
        "which already defines it (analysis/constants.LIG_CONTACT_DISTANCE)",
        flag=False),
    "opm_tilt_alarm_deg": Default(
        5.0,
        "F650: angle (deg) between the membrane normal molechestra used and OPM's "
        "above which molechestra warns, when the paired atoms reach both of OPM's "
        "boundary planes. It is the bound the source gives for the SCALAR "
        "tilt (no n stated), applied to the angle between the normals, which "
        "is >= |delta tilt| because it adds the azimuthal rotation: it warns "
        "earlier, never later. Not a verdict on the system: Lomize et al., Nucleic Acids Res. 2012, 40, D370-D376 "
        "(doi 10.1093/nar/gkr703), 'The uncertainties in spatial positions "
        "can also be estimated from the comparison of different structures "
        "of the same protein. They are relatively small for TM proteins (1 A "
        "for the hydrophobic thickness and approximately 5 [deg] for the "
        "tilt angle), but larger for peripheral proteins [...] where the "
        "uncertainty in tilt angle may reach 50 [deg]'. No alarm on the "
        "depth (no published bound for the centre of the protein) nor for "
        "peripheral proteins", flag=False),
}


def value(name: str):
    """The registered default of `name` (KeyError if it is not registered)."""
    return DEFAULTS[name].value


def default(args, name: str):
    """What the user asked for, or the registered default.

    Text: empty or None = not given (the old `x or "tip3p"`). Numbers: only
    None is "not given" (the old `x if x is not None else ...`): an explicit
    0 is a value (--salt-mM 0 = only neutralise)."""
    d = value(name)
    v = getattr(args, name, None)
    return d if v is None or v == "" else v


def shown(name: str) -> str:
    """The default as the help and the GUI show it ('150', '0.002', 'tip3p').

    F413: a sequence is shown the way the help writes it, comma-separated and
    with no trailing zeros ('20,20,20', '5,2,1,0.5,0'), which is also what the
    flag takes."""
    v = value(name)
    if isinstance(v, (tuple, list)):
        return ",".join(f"{x:g}" if isinstance(x, float) else str(x)
                        for x in v)
    return f"{v:g}" if isinstance(v, float) else str(v)
