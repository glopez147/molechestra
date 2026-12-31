"""cli.py - molechestra command-line interface (argparse).

Subcommands = stages (spec §7) + 'all' (chains them) + 'run' (runs the MD) +
utilities:
  * 'install'  installs EVERYTHING that needs no registration and explains,
               in the terminal, what has to be downloaded by hand and where
               to put it;
  * 'doctor'   diagnosis of the toolchain;
  * 'pockets'  pockets with fpocket (proteins without a cofactor);
  * 'params'   parameter library (already parameterised ligands +
               registered cofactor packages);
  * 'analyze'  post-MD analysis (receptor/ligand/complex RMSD, RMSF, PCA,
               ligand clustering, reactive distance, hydrogen bonds,
               contacts). Outside 'all': it is run once the MD has finished.

Built-in requirements:
  * Preflight per subcommand and for 'all' (aborts before touching anything).
  * Typed errors -> actionable message + exit code != 0. 'all' stops at the
    first failure saying in which stage and how to resume.
  * Per-run logs in <work>/logs/ + console (--verbose/--quiet).
  * Resumable: 'all --from/--to', --skip-existing, --force, state.json.
  * Box centred on cofactor|pocket|ligand|xyz (--center-on).
  * Live output (streaming) via shell.run().
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from pathlib import Path

from . import (STAGES, __version__, dockengines, dockparams, gpuscreen,
               s12_analyze)
from .analysis import clustering, imaging, masks
from .analysis import config as analysis_config
from . import export as export_mod
from . import methods as methods_mod
from .config import load_config, merge_config_into_args
from .defaults import shown as _dflt
from . import lig_in_str
from .context import check_no_ligand, no_ligand
from .errors import MolechestraError
from . import pipeline
from .preflight import for_stage
from .run_md import run_md
from .s04_recprep import check_dock_waters
from .shell import setup_console_logging, setup_logging

LOG = logging.getLogger("molechestra")


#: utilities that do NOT touch a working directory (no work/ and no logs)
UTIL_COMMANDS = {"install", "doctor", "params"}


# --------------------------------------------------------------------------- #
def _positive_int(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        n = 0
    if n < 1:
        raise argparse.ArgumentTypeError(f"a positive integer was expected, "
                                         f"not {text!r}")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="molechestra",
        description="Generalisable preparation + MD pipeline for "
                    "protein-cofactor-ligand complexes (a CLI that orchestrates "
                    "gemmi, pdb2pqr, RDKit, Vina, Meeko, OpenBabel, fpocket and "
                    "AmberTools).",
        epilog="First step on a new machine:  molechestra install")
    parser.add_argument("--version", action="version",
                        version=f"molechestra {__version__}")

    # ---- parent with ALL the options (default=None -> the config can fill
    #      them in; the command line always wins) ----
    common = argparse.ArgumentParser(add_help=False)

    g = common.add_argument_group("global / working directory")
    g.add_argument("-o", "--output", default=None,
                   help="working directory (default: work)")
    g.add_argument("--system-name", default=None,
                   help="system name -> SYS.prmtop/inpcrd (default: SYS)")
    g.add_argument("--config", default=None,
                   help="YAML/TOML file with cofactor/system defaults (the "
                        "command line always takes precedence)")
    g.add_argument("--verbose", action="store_true", help="DEBUG output on the console")
    g.add_argument("--quiet", action="store_true", help="warnings/errors only")
    g.add_argument("--skip-existing", action="store_true",
                   help="skip stages whose outputs already exist and are valid")
    g.add_argument("--force", action="store_true",
                   help="recompute even if previous outputs/state exist")
    g.add_argument("--strict-env", action="store_true",
                   help="require an active conda env (error otherwise)")

    e = common.add_argument_group("input / structure")
    e.add_argument("--structure", default=None, help=".cif/.pdb structure "
                   "(protein + cofactor)")
    e.add_argument("--smiles", default=None, help="SMILES of the ligand (the "
                   "reactive species, with its formal charge)")
    e.add_argument("--lig-in-str", dest="lig_in_str", default=None,
                   metavar="RESNAME",
                   help="the ligand is ALREADY in the input structure (a "
                        "crystal, or a docking done with another program) "
                        "as residue RESNAME: its pose is used as it is, "
                        "'recprep' and 'dock' are skipped (recorded in "
                        "state.json) and the ligand is parameterised as "
                        "always. Only the heavy-atom coordinates come from "
                        "the file; the chemistry comes from --smiles if "
                        "given (it always wins), else from the wwPDB CCD "
                        "definition of RESNAME (with a warning: the CCD "
                        "protonation is the ideal one, not necessarily the "
                        "species at the run's pH), else it is asked for. "
                        "The heavy atoms must match that chemistry or it "
                        "aborts. Several copies: choose one with "
                        "--ligand-ref-copy CHAIN[:RESID]")
    e.add_argument("--extra-ligand", dest="extra_ligand", default=None,
                   action="append", metavar="SMILES:RESNAME",
                   help="OPT-IN, repeatable: ANOTHER different ligand docked "
                        "AT THE SAME TIME as --smiles in the same box "
                        "(Vina 1.2.7 takes a list of ligands). Each one needs "
                        "its own resname ('CCO:ETH'), because each ends up as "
                        "a different residue of the complex with its own "
                        "parameters. It is NOT --n-lig-copies (copies of the "
                        "same ligand, one per site) nor 'pool'/'crossdock' "
                        "(separate runs). CAREFUL: Vina scores the SET, not "
                        "each ligand, and the pose that is chosen is the pose "
                        "of the set. Only with --dock-engine vina-cpu")
    e.add_argument("--exclude-ligand", dest="exclude_ligand", default=None,
                   action="append", metavar="RESNAME|none",
                   help="repeatable: this ligand of the set is not what the "
                        "run is about. It is NOT deleted: it stays in the "
                        "prmtop, in the box and in the MD. In 'analyze' it "
                        "stops defining the binding site and cannot be the "
                        "analyte (no contacts, hydrogen bonds, reactive "
                        "distance or MM/GBSA of its own), but it KEEPS its "
                        "RMSD and its clustering, which is what says whether "
                        "it stayed where it was put - it is still part of the "
                        "receptor of the MM/GBSA, because it is physically "
                        "there. It is a choice of MEASUREMENT only: it does "
                        "NOT change the MD (since 2026-11-27, F446). To leave "
                        "it out of the positional restraints use "
                        "--unrestrained-ligand. The choice is recorded in "
                        "state.json, so 'analyze' keeps measuring the same "
                        "thing without the flag being repeated; pass it again "
                        "to change it, or 'none' to put every ligand back "
                        "into the measurement")
    e.add_argument("--unrestrained-ligand", dest="unrestrained_ligand",
                   default=None, action="append", metavar="RESNAME",
                   help="repeatable, CHANGES THE PHYSICS: 'md-inputs' leaves "
                        "this ligand of the set OUT of the positional "
                        "restraint mask, so during minimisation, heating and "
                        "equilibration it MOVES FREELY while the rest of the "
                        "solute is held in place. The receptor does NOT move "
                        "with it: there is no induced fit here, only the "
                        "ligand relaxing -or drifting- inside a fixed pocket. "
                        "It CAN MOVE A LONG WAY: in the 1CA2 control of F383 "
                        "an unrestrained water moved away from the Zn during "
                        "the second equilibration stage in all three "
                        "replicas. So run_replicas.sh GATES each production "
                        "on it (F595): after the last eq stage it measures "
                        "the free ligand with the 'site-check' criterion "
                        "(F461) and does NOT run the production of a replica "
                        "where it left, or where it could not be measured; "
                        "the other replicas carry on and the script exits 17 "
                        "(--no-site-gate turns that off). Production can "
                        "still lose it later: look at the RMSD series "
                        "ligando_<RESNAME> that 'analyze' writes from the "
                        "production with the DEFAULT --ref ('--ref first' "
                        "hides that drift). It frees EVERY copy of the "
                        "resname and does not affect "
                        "--restraint/--restraints-file. It is opt-in; "
                        "without it every solute is restrained, as always. "
                        "The resname is checked against the prmtop and aborts "
                        "if there is no such residue. It does NOT change what "
                        "'analyze' measures: that is --exclude-ligand")
    e.add_argument("--no-ligand", dest="no_ligand", action="store_true",
                   help="PROTEIN ALONE (+ cofactor if there is one): no "
                        "--smiles. ligprep, recprep, dock and placepose are "
                        "skipped (recorded in state.json), 'param' "
                        "parameterises only cofactor/residues/metals, "
                        "'validate' expects 0 ligand copies and 'analyze' "
                        "leaves out what measures the ligand. It is explicit "
                        "on purpose: forgetting --smiles must not give an MD "
                        "without a ligand")
    e.add_argument("--chains", default=None, metavar="A[,B]",
                   help="keep only these protein chains (default: all). "
                        "Useful to simulate a single copy when the asymmetric "
                        "unit has several. The cofactor is filtered the same "
                        "way, unless you pass --cofactor-chains")
    e.add_argument("--trim-plddt", dest="trim_plddt", type=float,
                   default=None, metavar="PLDDT",
                   help="predicted structure (AlphaFold/ESMFold): trim the "
                        "TAILS with pLDDT below this value (e.g. 50 = what "
                        "the AlphaFold paper calls 'likely disordered'). "
                        "Without this it is only reported. Low-confidence "
                        "stretches in the MIDDLE are never touched: removing "
                        "them would split the protein")
    e.add_argument("--protein", default=None, help="raw protein PDB "
                   "(alternative input to 'protonate')")
    e.add_argument("--protein-h", default=None, help="renamed protein PDB "
                   "with H (alternative input to 'recprep')")
    e.add_argument("--ref-pdb", default=None, help="3D ligand with H for "
                   "'param' (alternative to lig_ref.pdb)")
    e.add_argument("--prmtop", default=None, help="prmtop (input to 'validate')")
    e.add_argument("--inpcrd", default=None, help="inpcrd (input to 'validate')")

    c = common.add_argument_group("cofactor")
    c.add_argument("--cofactor", default=None,
                   help="name of a cofactor package ALREADY registered in the "
                        "library (fills in prep/frcmod/map/resname; see "
                        "'molechestra params --list')")
    c.add_argument("--no-cofactor", action="store_true",
                   help="the system has NO cofactor (apo mode): the active "
                        "site is found with fpocket or given with --center-xyz")
    c.add_argument("--cofactor-resname", default=None,
                   help="resname of the cofactor IN THE STRUCTURE (e.g. NDP)")
    c.add_argument("--cofactor-chains", default=None,
                   help="cofactor chains (auto-detected if omitted)")
    c.add_argument("--cofactor-lib-resname", "--resname-lib", dest="cofactor_lib_resname",
                   default=None, help="resname of the cofactor in the .prep/.lib "
                   "(e.g. NPH for Ryde's NADPH)")
    c.add_argument("--cofactor-prep", default=None, help="cofactor parameters "
                   ".prep (loadamberprep)")
    c.add_argument("--cofactor-lib", default=None, help="cofactor parameters "
                   ".lib/.off (loadoff), alternative to --cofactor-prep")
    c.add_argument("--cofactor-frcmod", default=None, help="cofactor .frcmod")
    c.add_argument("--cofactor-map", default=None, help="prep<->PDB atom map "
                   "of the cofactor (identity if omitted)")
    c.add_argument("--no-cofactor-param", action="store_true",
                   help="do not parameterise the cofactor automatically in "
                        "'param' (by default, if there is no .prep/.lib, "
                        "antechamber is run and the result is stored in the "
                        "library)")
    c.add_argument("--cofactor-charge", type=float, default=None,
                   help="net charge of the cofactor (informative/library only)")
    e.add_argument("--keep-ions", dest="keep_ions", action="store_true",
                   help="keep the crystal's monatomic ions (Zn, Mg, Mn, Fe, "
                        "Cu, Ni, Co, Ca, Cd, Hg, K, Na) with the NON-BONDED "
                        "model. It does not cover the Fe-S clusters or the "
                        "prosthetic groups: those go through --metal-sites, "
                        "which reads the package that ships where there is "
                        "one (--fes-state for [Fe2S2] and [Fe3S4], "
                        "--heme-state fe3-hs for the P450 haem; no QM) and, "
                        "with --metal-sites mcpb, runs MCPB.py where there "
                        "is none (a haem b with another axis, a haem c). "
                        "Haem a/o/d and siroheme have no automatic route: "
                        "'molechestra mcpb' with a hand-written input. With a Zn "
                        "that ZAFF covers, it chooses the non-bonded model "
                        "instead of ZAFF")
    e.add_argument("--metal-sites", dest="metal_sites", default=None,
                   choices=["auto", "mcpb", "off"],
                   help="BONDED metal sites built with the seven parameter "
                        "packages that ship: three of them taken from "
                        "outside (Fe4S4(Cys)4 from Carvalho/Swart; "
                        "tetracoordinate Zn from ZAFF; P450 haem with "
                        "--heme-state fe3-hs) and four derived here with "
                        "MCPB.py + Psi4 ([Fe2S2] and [Fe3S4], ox and red, "
                        "with --fes-state). "
                        "'auto' (default) builds them if the site matches "
                        "the package; 'mcpb' also builds with MCPB.py + "
                        "Psi4 what has no package: the monatomic metals and "
                        "the haems b/c (hours of QM, stored in the "
                        "library); 'off' goes back to "
                        "the old behaviour (--keep-ions or abort)")
    e.add_argument("--mcpb-reuse-similar", dest="mcpb_reuse_similar",
                   action="store_true",
                   help="with --metal-sites mcpb: if the library has a site "
                        "already computed with the SAME chemistry (metal, "
                        "charge, multiplicity, ligands with their atoms, "
                        "waters, force field) in ANOTHER protein, reuse it "
                        "without QM instead of computing from scratch. It is "
                        "a parameter transfer, like ZAFF: it is declared in "
                        "the methods")
    e.add_argument("--mcpb-no-opt", dest="mcpb_no_opt", action="store_true",
                   help="with --metal-sites mcpb: do not optimise the small "
                        "model; Hessian at the crystal geometry. For sites "
                        "that the gas-phase opt deforms (5CPA: it released an "
                        "O of the bidentate Glu)")
    e.add_argument("--mcpb-fc", dest="mcpb_fc", default=None,
                   choices=["seminario", "empirical"],
                   help="with --metal-sites mcpb: metal force constants from "
                        "Seminario on the QM Hessian (default) or MCPB's "
                        "empirical ones (-s 2e). If the QM is already done in "
                        "the folder, it is not repeated")
    e.add_argument("--mcpb-no-scf-aids", dest="mcpb_no_scf_aids",
                   action="store_true",
                   help="with --metal-sites mcpb: an SCF of the QM that does "
                        "not converge aborts at once, without the ladder of "
                        "Psi4 convergence aids (SOSCF, damping, level shift) "
                        "that molechestra tries by default. The aids change how "
                        "the SCF gets there, not where; the rescued state is "
                        "checked like any other (F307)")
    e.add_argument("--mcpb-stability-maxiter", dest="mcpb_stability_maxiter",
                   type=_positive_int, default=None, metavar="N",
                   help="with --metal-sites mcpb and an open-shell metal: "
                        "iteration limit of the Davidson of the Psi4 "
                        "stability analysis (SOLVER_MAXITER; Psi4 1.11 does "
                        "not pass it and stops at 60, molechestra does). Default: "
                        "the Psi4 value of SOLVER_MAXITER (100 in Psi4 1.11). "
                        "It does not change a converged result, only how "
                        "long the analysis may try")
    e.add_argument("--mcpb-water-angle", dest="mcpb_water_angle", default=None,
                   choices=["seminario", "gaff2"],
                   help="with --metal-sites mcpb and a water on the metal: "
                        "that water's H-O-H angle from Seminario on the QM "
                        "Hessian or gaff2.dat's hw-ow-hw. The default follows "
                        "the mode: 'gaff2' with --mcpb-fc empirical AND "
                        "--mcpb-no-opt (there the Hessian would be at a "
                        "non-stationary point and EZAFF does not ask for it: "
                        "it is not computed either, only the ESP), "
                        "'seminario' otherwise")
    e.add_argument("--mcpb-metals", dest="mcpb_metals", default=None,
                   metavar="EL[,EL]",
                   help="with --metal-sites mcpb: ONLY these elements go to "
                        "MCPB (e.g. 'ZN'); the rest follow --keep-ions or "
                        "abort. This is how to have the catalytic Zn bonded "
                        "and the structural Ca non-bonded")
    e.add_argument("--metal-charge", dest="metal_charge", default=None,
                   metavar="EL=Q[,...]",
                   help="metal charge for MCPB ('FE=2,CU=2'). Zn/Mg/Ca/Cd/Hg "
                        "default to +2; Fe, Cu, Mn, Co, Ni have to be given")
    e.add_argument("--metal-spin", dest="metal_spin", default=None,
                   metavar="EL=MULT[,...]",
                   help="metal multiplicity for MCPB ('FE=5' = high-spin "
                        "Fe2+, 'CU=2' = Cu2+). Default 1 for closed-shell "
                        "ones")
    e.add_argument("--heme-state", dest="heme_state", default=None,
                   choices=["fe3-hs", "fe3-ls", "fe2-hs", "fe2-ls"],
                   help="state of the Fe of haem b groups (HEM) for the "
                        "BONDED model: charge and spin (fe3-hs = high-spin "
                        "Fe(III), sextet; fe3-ls doublet; fe2-hs quintet; "
                        "fe2-ls singlet). The crystal does not show it: "
                        "without this flag a HEM aborts. Axial Cys + fe3-hs "
                        "(pentacoordinate P450) uses the package taken from "
                        "outside (the 4ZF6 model of the MCPB.py tutorial); "
                        "anything else, --metal-sites mcpb")
    e.add_argument("--metal-site-params", dest="metal_site_params",
                   default=None, metavar="DIR",
                   help="a metal site with parameters YOU provide (.mol2/"
                        ".frcmod + a site.json manifest, see MANUAL): for "
                        "published sets molechestra cannot redistribute. They are "
                        "checked against the crystal and cited in 'methods' "
                        "with their sha256")
    e.add_argument("--heme-reference", dest="heme_reference", default=None,
                   metavar="CHAIN:NUM",
                   help="multiheme with --metal-sites mcpb: the heme c that "
                        "gets the QM; the other (equivalent) ones receive its "
                        "parameters. Default: the first one in the order of "
                        "the structure")
    e.add_argument("--fes-state", dest="fes_state", default=None,
                   choices=["ox", "red"],
                   help="redox state of the [Fe2S2] (FES) and [Fe3S4] (F3S) "
                        "clusters for the BONDED model: ox = [Fe2S2]2+ / "
                        "[Fe3S4]+, red = [Fe2S2]+ / [Fe3S4]0 (spin states of "
                        "Carvalho & Swart 2014, parameters derived with "
                        "MCPB.py + Psi4). The crystal does not show it: "
                        "without this flag an FES or F3S aborts")
    e.add_argument("--fes-cys", dest="fes_cys", default=None, action="append",
                   metavar="CHAIN:NUM,...",
                   help="FES/F3S whose Cys are not bound as in the "
                        "derivation of the package (or come from two "
                        "chains): the Cys of that cluster in the order of the "
                        "derivation Cys, which fixes the Fe and Cys units of "
                        "the asymmetric model (F300). One per cluster. "
                        "Default: the Cys in sequence order")
    e.add_argument("--zn-water", dest="zn_water", default=None,
                   choices=["h2o", "oh"],
                   help="Zn with 3 His + 1 water (carbonic anhydrase): the "
                        "water is H2O (ZAFF centre 6) or OH- (centre 7). The "
                        "crystal does not tell them apart: you have to say it")
    e.add_argument("--keep-waters", dest="keep_waters", default=None,
                   choices=["none", "site", "all"],
                   help="keep crystallographic waters: 'none' (default, "
                        "tleap solvates from scratch), 'site' (those within "
                        "--water-radius of the site centre) or 'all'. "
                        "Bridging waters in the active site often have a "
                        "structural role. By default docking does NOT see "
                        "them: for that, --dock-waters")
    e.add_argument("--water-radius", dest="water_radius", type=float,
                   default=None, metavar="A",
                   help="radius around the site centre for --keep-waters "
                        "site (default 5.0)")
    q = common.add_argument_group(
        "reaction (the reactive atoms follow from the chemistry)")
    q.add_argument("--reaction", default=None, metavar="NAME",
                   help="which reaction the enzyme catalyses. From it follow "
                        "automatically the cofactor's reactive atom, the "
                        "ligand's (by SMARTS pattern, without having to know "
                        "what it will be called), the catalytic residue, and "
                        "the NAC criterion (distance and angle) with its "
                        "citation. Whatever you pass by hand always wins. "
                        "Catalogue: 'molechestra params --reactions'")
    q.add_argument("--catalytic-residue", dest="catalytic_residue",
                   default=None, metavar="'TYR=A:152'",
                   help="catalytic residue of the reaction, when there are "
                        "several candidates near the site and molechestra does "
                        "not choose by itself")

    m = common.add_argument_group(
        "modified amino acids in the chain (LLP, SEP, KCX, MIO...)")
    m.add_argument("--mse", default=None, choices=["met", "keep"],
                   help="selenomethionine: 'met' (default) converts it to MET "
                        "(the Se is there for phasing); 'keep' keeps it with "
                        "leaprc.protein.ff14SB_modAA")
    m.add_argument("--modres-revert", dest="modres_revert", default=None,
                   metavar="'CME,A:112|all'",
                   help="turn these modified residues back into their parent "
                        "amino acid (by code, by residue or 'all'). It changes "
                        "the chemistry: use it for artefacts (oxidation, "
                        "reductive methylation, buffer adducts)")
    m.add_argument("--modres-keep", dest="modres_keep", default=None,
                   metavar="'CME,A:112'",
                   help="keep (and parameterise) residues that are reverted "
                        "by default because they are typical artefacts (CME, "
                        "CSX)")
    m.add_argument("--modres-variant", dest="modres_variant", default=None,
                   metavar="'LLP=tipo-II'",
                   help="protonation state of a modified residue, by code. "
                        "The variants and their literature: 'molechestra params "
                        "--modres'. Those from the AMBER library "
                        "(SEP/TPO/PTR/phospho-His) change with --res-state "
                        "(A:338=S1P)")
    m.add_argument("--modres-sqm-maxcyc", dest="modres_sqm_maxcyc", type=int,
                   default=None, metavar="N",
                   help="sqm optimisation cycles when computing the charges "
                        "of a modified residue. 0 = single point at the "
                        "CRYSTAL GEOMETRY. By default small molecules are "
                        "optimised and a single point is used from 90 atoms "
                        "upwards (a large cofactor would fold its phosphates "
                        "in the gas phase and the charges would come from "
                        "that artificial conformation)")
    m.add_argument("--modres-charges", dest="modres_charges", default=None,
                   choices=("auto", "resp", "abcg2", "bcc"),
                   help="precision level of the charges of a modified "
                        "residue. 'auto' (default) uses the MOST PRECISE one "
                        "already stored and, if there is none, computes RESP "
                        "HF/6-31G(d) with Psi4 -the level ff14SB was fitted "
                        "at- (with --am1bcc, or without Psi4, it computes the "
                        "AM1-BCC fallback). 'resp' forces RESP; if it fails, "
                        "it continues with the fallback and warns")
    m.add_argument("--resp-geometry", dest="resp_geometry", default=None,
                   choices=("h-only", "none", "full"),
                   help="geometry for the RESP ESP (ligand, cofactor and "
                        "modified residues). 'none' (default) uses the input "
                        "one: the crystal's for cofactor and residues, "
                        "RDKit/MMFF's for the ligand. 'h-only' relaxes only "
                        "the H (Psi4 1.11 does not allow it with more than 9 "
                        "heavy atoms and falls back to 'none'); 'full' "
                        "optimises everything in vacuum at HF/6-31G(d): 9x "
                        "slower and, in charged or flexible molecules, it "
                        "folds the geometry into hydrogen bonds that do not "
                        "exist in the protein (F44)")
    m.add_argument("--resp-python", dest="resp_python", default=None,
                   metavar="PATH",
                   help="interpreter with Psi4 for RESP. By default the "
                        "'molechestra-qm' environment is looked for; the "
                        "MOLECHESTRA_RESP_PYTHON variable also works")
    m.add_argument("--resp-cores", dest="resp_cores", type=int, default=None,
                   metavar="N", help="threads for Psi4 (default: the "
                                     "machine's cores minus two)")
    m.add_argument("--resp-memory", dest="resp_memory", default=None,
                   metavar="'8 GB'", help="memory for Psi4 (default 8 GB)")
    m.add_argument("--resp-density", dest="resp_density", type=float,
                   default=None, metavar="N",
                   help="density of the Merz-Singh-Kollman grid, in points "
                        "per A^2 (default 6)")
    m.add_argument("--covalent-link", dest="covalent_link", default=None,
                   metavar="CHAIN:NUM",
                   help="(obsolete) chose ONE of the two bonds of a "
                        "BIcovalent cofactor and left the other at bonding "
                        "distance with no bond (F78). molechestra models both: "
                        "with a bicovalent cofactor, this flag aborts and "
                        "explains why")
    m.add_argument("--covalent-fuse", dest="covalent_fuse", default=None,
                   metavar="CHAIN:NUM",
                   help="BIcovalent cofactor: the residue that is fused with "
                        "the cofactor into one unit; the other stays as a "
                        "separate unit joined with 'bond'. Default: the Cys "
                        "stays separate (or the supported residue, see "
                        "MANUAL). A doubly linked bilin has a rule of its own: "
                        "the Cys of ring D is the one left separate")
    m.add_argument("--bilin-state", dest="bilin_state", default=None,
                   choices=["protonated", "neutral"],
                   help="protonation state of a bilin bound to the chain (PEB, "
                        "PUB, DBV): 'protonated' (DEFAULT) is the fully "
                        "protonated cationic chromophore, four N-H and adduct "
                        "-1, which is the majority species the literature "
                        "supports (pKa > 8 when the chromophore pairs with a "
                        "Glu/Asp, > 7 otherwise; Corbella et al. 2018, "
                        "doi:10.1039/c8cp02541j); 'neutral' is the free base "
                        "the CCD describes, adduct -2. Unlike --heme-state it "
                        "does NOT abort when it is missing: here there is a "
                        "default with a source, and 'methods' writes it down")
    m.add_argument("--no-covalent", dest="no_covalent", action="store_true",
                   help="do NOT fuse the cofactor with its residue even if "
                        "the mmCIF declares a covalent bond: it is treated as "
                        "a free cofactor. It changes the chemistry (the "
                        "residue keeps an H it does not have and the cofactor "
                        "can dissociate in the MD)")
    m.add_argument("--modres-frcmod", dest="modres_frcmod", default=None,
                   metavar="'LLP=corr.frcmod'",
                   help="own frcmod for a residue parameterised by molechestra, "
                        "loaded AFTER its own one (it wins). It is the way to "
                        "correct the torsions that parmchk2 estimated by weak "
                        "analogy (e.g. with a QM scan)")
    e.add_argument("--allow-stretched", dest="allow_stretched",
                   action="store_true",
                   help="carry on even if the topology has impossible "
                        "covalent bonds (>2.5 A). By default 'validate' "
                        "ABORTS: it is almost always a chain gap that tleap "
                        "joined, and that deforms the whole protein")
    e.add_argument("--allow-strained", dest="allow_strained",
                   action="store_true",
                   help="carry on even if the topology has bonds strained by "
                        "10 kcal/mol or more (E = k (r-r0)^2 with the r0 and "
                        "k of the prmtop itself: 0.14 A on a peptide bond). "
                        "By default 'validate' ABORTS: a length like that is "
                        "not a geometry to minimise, it is where two pieces "
                        "were stitched together. A bond to a hydrogen, and "
                        "one BETWEEN two residues that is not the peptide "
                        "bond (a disulfide, a metal-ligand bond, a declared "
                        "adduct: each has a limit of its own), only warn and "
                        "are not affected by this flag (F881)")
    e.add_argument("--allow-bad-geometry", dest="allow_bad_geometry",
                   action="store_true",
                   help="carry on even if the protein has D amino acids or "
                        "overlapping atoms (< 0.7 A; < 1.5 A between heavy "
                        "atoms). By default 'validate' "
                        "ABORTS: minimisation does not fix it and the MD dies "
                        "at the first step. Use it only if the D residues "
                        "are real (e.g. a peptide with D-amino acids)")
    c.add_argument("--ignore-het", action="store_true",
                   help="continue even if important HETATM are discarded "
                        "(metal ions, haem): by default 'separate' aborts so "
                        "as not to silently produce a wrong system")
    c.add_argument("--cof-reactive", default=None,
                   help="reactive atom of the cofactor (default C4N)")

    b = common.add_argument_group("docking box / pockets")
    b.add_argument("--center-on", default=None,
                   choices=["cofactor", "pocket", "residues", "ligand", "xyz"],
                   help="centre the box on the cofactor (default with a "
                        "cofactor), on an fpocket pocket (default in apo "
                        "mode), on the centroid of some residues "
                        "(--center-residues), on a previous ligand position, "
                        "or on explicit xyz")
    b.add_argument("--center-atom", default=None,
                   help="atom that centres the box (default C4N)")
    b.add_argument("--center-xyz", default=None, help="explicit centre 'X,Y,Z'")
    b.add_argument("--center-residues", dest="center_residues", default=None,
                   metavar="[CHAIN:]RESID,...",
                   help="with --center-on residues: residues whose centroid "
                        "(heavy atoms) defines the box centre. Accepts "
                        "ranges: 'A:187,A:120-122,45'. It is the way out when "
                        "the catalytic site is known and the fpocket ranking "
                        "does not find it")
    b.add_argument("--ligand-ref-resname", default=None,
                   help="resname of the co-crystallised ligand / reference "
                        "pose (for --center-on ligand)")
    b.add_argument("--ligand-ref-copy", default=None, metavar="CHAIN[:RESID]",
                   help="with --center-on ligand (or --lig-in-str) and "
                        "SEVERAL copies of the ligand: which one centres "
                        "the box (and, with --lig-in-str, is the pose) "
                        "('B' or 'B:401'). "
                        "Without this, with more than one copy separate "
                        "aborts and lists them (the centroid of all of them "
                        "is no site at all)")
    b.add_argument("--box", default=None, help="box size 'X,Y,Z' (default "
                   "20,20,20; with fpocket, default = pocket size)")
    b.add_argument("--pockets", type=int, default=None,
                   help="how many fpocket pockets to use: 1 = the most likely "
                        "(default), 2 = the two most likely (it docks in both "
                        "and the one with the best affinity wins)")
    b.add_argument("--pocket-pad", type=float, default=None,
                   help="padding (A) on each side of the pocket to size the "
                        "box (default 4)")
    b.add_argument("--pocket-min-score", type=float, default=None,
                   help="discard pockets with an fpocket score below this")
    b.add_argument("--review-pocket", action="store_true",
                   help="show the pocket table and choose by hand")
    d = common.add_argument_group(
        "docking parameters (see 'molechestra dock --help' and dockparams.py)")
    d.add_argument("--dock-preset", default=None,
                   choices=sorted(dockparams.PRESETS),
                   help="docking parameter set (default 'publication' = "
                        "exhaustiveness 32, 20 poses, 3 independent runs with "
                        "a convergence measurement). 'screen' = Vina "
                        "defaults (fast, for screening); 'exhaustive' = exh "
                        "64 and 5 runs; 'legacy' = what molechestra ran before "
                        "the presets (1 run). Any flag below takes precedence "
                        "over the preset")
    d.add_argument("--dock-engine", default=None,
                   choices=list(dockengines.ENGINES),
                   help="which engine docks (default 'vina-cpu': AutoDock "
                        "Vina 1.2.x through its python API, the one the "
                        "project's validation was done with). 'vina-gpu' "
                        "uses the AutoDock-Vina-GPU 2.1 binary (~15-25x "
                        "faster; it has to be compiled, it is not in conda) "
                        "and in that case --gpu-thread and --gpu-search-depth "
                        "rule: --exhaustiveness does NOT exist in that engine")
    d.add_argument("--vina-gpu-bin", default=None, metavar="PATH",
                   help=f"path of the {dockengines.GPU_BIN} binary (otherwise "
                        f"it is looked for in ${dockengines.GPU_ENV} and in "
                        "the PATH)")
    d.add_argument("--gpu-thread", type=int, default=None, metavar="N",
                   help="only --dock-engine vina-gpu: parallel docking lanes "
                        f"(default {dockengines.GPU_DEFAULT_THREAD}, the "
                        f"upstream one; minimum {dockengines.GPU_THREAD_MIN}, "
                        "which is a hard floor of the binary; recommended < "
                        f"{dockengines.GPU_THREAD_MAX})")
    d.add_argument("--gpu-search-depth", type=int, default=None, metavar="N",
                   help="only --dock-engine vina-gpu: Monte Carlo iterations "
                        "per lane (default 0 = the binary's own heuristic, "
                        "which depends on the ligand)")
    d.add_argument("--gpu-box-limit", type=float, default=None, metavar="A",
                   help="only --dock-engine vina-gpu: maximum box edge that "
                        "YOUR binary supports. Only "
                        f"{dockengines.GPU_BOX_MAX_SMALL:.0f} (default, as the "
                        "upstream Makefile compiles with -DSMALL_BOX) or "
                        f"{dockengines.GPU_BOX_MAX_LARGE:.0f} (-DLARGE_BOX): "
                        "it DECLARES how you compiled it, it enlarges nothing")
    d.add_argument("--gpu-screen", action="store_true",
                   help="only 'batch' with --dock-engine vina-gpu: dock the "
                        "ligands of the library in GROUPS, with ONE "
                        "invocation of the binary per batch "
                        "(--ligand_directory) instead of one process per "
                        "ligand. The receptor grids are built once per batch "
                        "and not once per ligand. It does not apply to "
                        "--proteins-file/--proteins-dir (every protein is "
                        "another receptor). CAREFUL (F929): inside one "
                        "invocation the random stream is shared, so a pose "
                        "is not bit-identical to the one of the same ligand "
                        "docked alone with the same seed, and not even the "
                        "same batch can be promised bit for bit")
    d.add_argument("--gpu-batch-size", type=int, default=None, metavar="N",
                   help="only --gpu-screen: ligands per invocation (default "
                        f"{gpuscreen.BATCH_SIZE_DEFAULT}). The binary writes "
                        "the poses only at the END of the invocation, so a "
                        "batch that falls is a batch that is lost")
    d.add_argument("--gpu-mem-limit", type=int, default=None, metavar="MiB",
                   help="only --gpu-screen: host memory budget for the "
                        "binary (default: the MemAvailable of the machine). "
                        "The peak of each invocation is measured with GNU "
                        "`/usr/bin/time -v` (that invocation and no other "
                        "process) and the following batches are shrunk so "
                        "that they fit; where GNU time is missing there is no "
                        "measurement and the batch is used as given")
    d.add_argument("--exhaustiveness", type=int, default=None,
                   help="Vina search effort (default from the preset: 32). "
                        "Above ~32 the improvement is marginal. Does NOT "
                        "apply with --dock-engine vina-gpu")
    d.add_argument("--poses", type=int, default=None,
                   help="maximum number of poses to return (default from the "
                        "preset: 20)")
    d.add_argument("--energy-range", type=float, default=None,
                   help="energy window in kcal/mol: Vina discards the poses "
                        "worse than (best + this). CAREFUL: its real default "
                        "is 3.0 and it SILENTLY CUTS the requested poses; "
                        "molechestra uses 4.0 in the 'publication' preset")
    d.add_argument("--min-rmsd", type=float, default=None,
                   help="minimum separation (A) between returned poses "
                        "(default 1.0); raise it for a more diverse set")
    d.add_argument("--dock-runs", type=int, default=None, metavar="N",
                   help="how many INDEPENDENT docking runs (different seeds) "
                        "to do in each box, to measure whether the search "
                        "converges (default from the preset: 3). With N=1 "
                        "convergence cannot be measured")
    d.add_argument("--dock-cpu", dest="dock_cpu", type=int, default=None,
                   metavar="N",
                   help="CPU threads Vina may use (default 0 = every core of "
                        "the machine, which is what the Vina API does on its "
                        "own). It does NOT change the result (F237 measured "
                        "the same 20 poses with 0, 8, 16 and 24 threads): it "
                        "is there so a shared machine is not taken whole, "
                        "like --resp-cores for Psi4. Only with "
                        "--dock-engine vina-cpu")
    d.add_argument("--spacing", type=float, default=None,
                   help="Vina grid spacing in A (default 0.375, the AutoDock "
                        "standard)")
    d.add_argument("--max-evals", type=int, default=None,
                   help="cap on energy evaluations per run (default 0 = no "
                        "cap, exhaustiveness sets it)")
    d.add_argument("--seed", type=int, default=None,
                   help="seed of the first run (default 42); the others are "
                        "derived deterministically")
    d.add_argument("--sf", default=None, choices=list(dockparams.SCORING),
                   help="Vina scoring function (default vina; not ad4: Vina "
                        "does not accept it with a rigid receptor)")
    d.add_argument("--flex-residues", dest="flex_residues", default=None,
                   metavar="A:45,B:23",
                   help="OPT-IN: dock with those side chains FLEXIBLE "
                        "(default: completely rigid receptor). The pose that "
                        "is chosen carries its side-chain conformation to the "
                        "complex that goes to MD. CAREFUL: the flexible route "
                        "prepares the receptor with meeko "
                        "(mk_prepare_receptor.py) instead of obabel, so a run "
                        "with this flag differs from the default one in TWO "
                        "things (the side chains move AND the receptor was "
                        "prepared by another tool): it is NOT the receptor "
                        "all the validation of the project (Astex) is "
                        "measured with. Only with --dock-engine vina-cpu")
    d.add_argument("--flex-templates", dest="flex_templates", default=None,
                   metavar="FILE",
                   help="only with --flex-residues: passed straight to "
                        "'mk_prepare_receptor.py --add_templates' (a .json, "
                        "or 'RESNAME:file.sdf'). It is the way out when meeko "
                        "has no template for something molechestra puts in the "
                        "receptor (cofactor, metals, waters)")
    d.add_argument("--dock-waters", dest="dock_waters", default=None,
                   choices=["none", "metal", "all"],
                   help="which --keep-waters waters go into the rigid docking "
                        "receptor: 'none' (default; the ligand may dock where "
                        "a water was and 'assemble' removes it), 'metal' "
                        "(only those coordinating a non-bonded --keep-ions "
                        "ion, NOT counting the alkali ones -Li+/Na+/K+, F192: "
                        "for those use 'all'-, with protonate's first-shell "
                        "cutoff) or 'all'. They go in with H (donor and "
                        "acceptor for Vina; how many, --metal-water decides). "
                        "Needs --keep-waters. The water "
                        "of a bonded site (ZAFF, MCPB) always goes in. "
                        "CAREFUL: with 'metal' or 'all' the metal's water is "
                        "a hard obstacle for Vina; a ligand that coordinates "
                        "the metal displacing that water (e.g. sulfonamides "
                        "or hydroxamates in carbonic anhydrase) cannot occupy "
                        "that site: in that case do not use it (same "
                        "mechanism as F58). The H are built by molechestra with "
                        "the TIP3P geometry (F188): pointing away from the "
                        "ion if the water coordinates it and, otherwise, with "
                        "a fixed and arbitrary convention (deterministic, not "
                        "the crystal's)")
    d.add_argument("--metal-water", dest="metal_water", default=None,
                   choices=["auto", "h2o", "oh"],
                   help="with which species a FIRST-SHELL water from "
                        "--dock-waters goes into the docking receptor: 'h2o' "
                        "(2 H: donor and acceptor for Vina) or 'oh' "
                        "(hydroxide, a single H, without the extra donor). "
                        "Default 'auto': builds mu-hydroxide where there is a "
                        "source -the water that bridges exactly two Zn "
                        "ions- and where there is none keeps the usual H2O, "
                        "WARNING about it (it does not abort: the species "
                        "does not move the Vina score, F191/F207). "
                        "The pKa of a coordinated water is set by the site "
                        "and not by the metal (~7 in carbonic anhydrase II "
                        "and 9.2 in alcohol dehydrogenase, both Zn(II)), so "
                        "molechestra does not guess it: it is the same question "
                        "that --zn-water answers for the bonded ZAFF site "
                        "(F191). Waters that coordinate no ion are always H2O")

    l = common.add_argument_group("ligand / parameterisation")
    l.add_argument("--charge", default=None, help="formal charge of the "
                   "ligand ('auto' = read it from the SMILES). It is a "
                   "confirmation: if it does not match the SMILES one, it "
                   "aborts (for another species, fix the SMILES)")
    l.add_argument("--resname", default=None, help="ligand resname (default LIG)")
    l.add_argument("--ff-ligand", dest="ff_ligand", default=None,
                   choices=["gaff2", "gaff"],
                   help="force field of the ligand and of the cofactor "
                        f"(default {_dflt('ff_ligand')}). 'gaff' remains to reproduce old runs")
    l.add_argument("--am1bcc", action="store_true",
                   help="AM1-BCC charges (see --charge-model) for the ligand, "
                        "the cofactor and the modified residues, instead of "
                        "the RESP HF/6-31G(d) used by default. Seconds "
                        "instead of minutes, and no Psi4 needed")
    l.add_argument("--charge-model", dest="charge_model", default=None,
                   choices=["abcg2", "bcc"],
                   help="antechamber's semi-empirical variant: the one used "
                        "with --am1bcc and as the FALLBACK if RESP cannot be "
                        f"computed (default {_dflt('charge_model')}, the BCC "
                        "reparameterised for "
                        "GAFF2; needs AmberTools >= 25). 'bcc' is classic "
                        "AM1-BCC")
    l.add_argument("--gaff2", action="store_true",
                   help="(historical) equivalent to --ff-ligand gaff2, which "
                        "is already the default")
    l.add_argument("--gaff", action="store_true",
                   help="equivalent to --ff-ligand gaff")
    l.add_argument("--no-check-protonation", dest="no_check_protonation",
                   action="store_true",
                   help="do not warn if the SMILES has groups that are "
                        "usually ionised at physiological pH (the check only "
                        "warns: it never changes the SMILES)")
    l.add_argument("--n-lig-copies", type=int, default=None,
                   help="number of ligand copies (default 1)")
    l.add_argument("--params-dir", default=None,
                   help="parameter library (default: the package's cofactor "
                        "folder, or $MOLECHESTRA_PARAMS_DIR)")
    l.add_argument("--no-param-cache", action="store_true",
                   help="neither read nor write the parameter library")
    l.add_argument("--refresh-params", action="store_true",
                   help="re-parameterise even if there is a stored entry "
                        "(and overwrite it)")
    l.add_argument("--no-struct-cache", action="store_true",
                   help="neither reuse nor store the ligand's 3D geometry: "
                        "always redo the SMILES -> 3D conversion "
                        "(--no-param-cache switches off the whole library)")
    l.add_argument("--refresh-struct", action="store_true",
                   help="regenerate the ligand's 3D geometry even if one is "
                        "stored (and overwrite it)")

    pp = common.add_argument_group("pose selection")
    pp.add_argument("--select-by", default=None, choices=["distance", "affinity"],
                    help="pose criterion (default distance = productive geom.; "
                         "in apo mode the default is affinity)")
    pp.add_argument("--lig-reactive", default=None,
                    help="reactive atom of the ligand (RDKit index or .lib name)")
    pp.add_argument("--extra-lig-reactive", dest="extra_lig_reactive",
                    default=None, action="append", metavar="RESNAME@ATOM",
                    help="--extra-ligand, repeatable: reactive atom of one of "
                         "the OTHER ligands of the set ('ETH@C1'; .lib name "
                         "or RDKit index). Its productive distance to the "
                         "cofactor is measured and recorded for every pose. "
                         "If the main ligand declares no --lig-reactive and "
                         "exactly one extra ligand declares one, THAT one is "
                         "the criterion of --select-by distance; with more "
                         "than one candidate it aborts instead of combining "
                         "distances")
    pp.add_argument("--allow-clashes", dest="allow_clashes",
                    action="store_true",
                    help="carry on even if the ligand/cofactor overlaps the "
                         "rest of the system (by default 'assemble' aborts "
                         "if heavy atoms are closer than 2.0 A)")
    pp.add_argument("--review-pose", action="store_true",
                    help="choose the pose interactively (needs a terminal)")
    pp.add_argument("--use-pose", type=int, default=None, metavar="N",
                    help="use docking pose N, without asking or applying the "
                         "automatic criterion. It is the way to carry on "
                         "after having looked at the poses yourself "
                         "(molechestra all --to dock ... and then --from placepose "
                         "--use-pose N)")

    pr = common.add_argument_group("protonation")
    pr.add_argument("--ph", type=float, default=None,
                    help="pH at which PROPKA titrates "
                         f"(default {_dflt('ph')})")
    pr.add_argument("--titration", default=None, choices=["propka", "none"],
                    help="how the protonation states are decided: 'propka' "
                         "(default, computes pKa residue by residue) or 'none' "
                         "(no pKa calculation: pdb2pqr leaves the standard "
                         "state of each residue and --ph is ignored)")
    pr.add_argument("--res-state", default=None, metavar="CHAIN:RESID=STATE",
                    help="force the state of specific residues, over "
                         "PROPKA: 'A:45=HIP,A:200=ASH,B:12=LYN,A:88=CYM'. "
                         "States: HID/HIE/HIP (His), ASP/ASH, GLU/GLH, "
                         "LYS/LYN, CYS/CYM/CYX. Warns if an override is not "
                         "applied (residue that does not exist or state that "
                         "does not fit)")
    pr.add_argument("--his-default", default=None, choices=["HID", "HIE", "HIP"],
                    help="which state a His falls back to when pdb2pqr does "
                         "not leave a clear ring H (default HIE)")
    pr.add_argument("--ss-cutoff", type=float, default=None,
                    help="SG-SG distance in A that counts as a disulfide "
                         "bridge -> CYX (default 2.5)")
    pr.add_argument("--pdb2pqr-extra", default=None, metavar="'FLAGS'",
                    help="additional raw flags for pdb2pqr30 (escape hatch; "
                         "parsed as in the shell)")
    pr.add_argument("--review-his", action="store_true",
                    help="review/force His states interactively")
    pr.add_argument("--his-override", default=None,
                    help="[old name, His only] force His: "
                         "'A:45=HIP,A:75=HID'. Equivalent to --res-state, "
                         "which is the general one and wins if both touch the "
                         "same residue")

    t = common.add_argument_group("tleap / solvation")
    t.add_argument("--protein-ff", default=None, help=f"force field (default {_dflt('protein_ff')})")
    t.add_argument("--water", default=None,
                   help=f"water model: {_dflt('water')} (default), spce, tip4pew, "
                        "opc, opc3. Each one brings its own solvation box and its "
                        "own ion set; a model outside the list aborts")
    t.add_argument("--buffer", type=float, default=None, help=f"box buffer in A (default {_dflt('buffer')})")
    t.add_argument("--box-shape", default=None, choices=["oct", "box"],
                   help=f"box shape (default {_dflt('box_shape')} = truncated "
                        "octahedron)")
    t.add_argument("--ion-model", dest="ion_model", default=None,
                   choices=["1264", "126", "hfe", "iod"],
                   help="Li/Merz parameters for the metals (default "
                        f"{_dflt('ion_model')}, the "
                        "12-6 for normal use; 1264 adds the C4 polarisation "
                        "term; only applies if there are metals kept with "
                        "--keep-ions)")
    t.add_argument("--hmr", action="store_true",
                   help="hydrogen mass repartitioning: moves mass from the "
                        "heavy atoms to their H (3.024 amu) so as to "
                        "integrate at 4 fs instead of 2 (twice the sampling "
                        "per GPU hour). The un-repartitioned prmtop is kept "
                        "as <SYS>.prmtop.pre-hmr and 'md-inputs' sets "
                        "dt=0.004 by itself")
    t.add_argument("--max-gap", dest="max_gap", type=int, default=None,
                   metavar="N",
                   help="with --on-gaps model: up to how many consecutive "
                        "residues are rebuilt (default 10). Longer gaps and "
                        "terminal ones are not modelled")
    t.add_argument("--remodel-loops", dest="remodel_loops",
                   action="store_true",
                   help="with --on-gaps model: throw away the loop model "
                        "this system already has (loops_model.pdb) and build "
                        "a new one. Without it the loop is modelled once per "
                        "system and every later run reuses it, unless the "
                        "input structure or --max-gap changed")
    t.add_argument("--on-gaps", default=None,
                   choices=["warn", "abort", "ter", "model", "off"],
                   help="what to do if the protein has chain gaps (default "
                        "warn): abort = stop, ter = separate them with TER, "
                        "model = rebuild the short internal ones with "
                        "PDBFixer (see --max-gap), off = do not even look")
    t.add_argument("--salt-mM", type=float, default=None,
                   help="background salt concentration in mM, IN ADDITION to "
                        f"neutralising the charge (default {_dflt('salt_mM')} = "
                        "physiological; 0 = only neutralise, no background "
                        "salt)")
    t.add_argument("--salt-cation", default=None, metavar="ION",
                   help=f"background salt cation (default {_dflt('salt_cation')}; e.g. K+ for "
                        "cytoplasm). It has to exist in the ion frcmod of "
                        "the chosen water model (Joung-Cheatham; Li/Merz "
                        "with OPC and OPC3)")
    t.add_argument("--salt-anion", default=None, metavar="ION",
                   help=f"background salt anion (default {_dflt('salt_anion')})")

    mb = common.add_argument_group("membrane (lipid bilayer)")
    mb.add_argument("--membrane", default=None, metavar="LIP1:LIP2",
                    help="builds the system in a BILAYER instead of a water "
                         "box: embeds the complex with packmol-memgen and "
                         "parameterises the lipids with Lipid21. One or more "
                         "lipids separated by ':' (e.g. 'POPC' or "
                         "'POPC:CHL1'). The list this installation accepts "
                         "is shown by 'packmol-memgen --available_lipids'. "
                         "Requires TIP3P water (the one Lipid21 was validated "
                         "with) unless --membrane-allow-unvalidated-water, "
                         "and md-inputs switches to the semi-isotropic "
                         "barostat ntp=3")
    mb.add_argument("--membrane-ratio", dest="membrane_ratio", default=None,
                    metavar="R1:R2",
                    help="proportion of each --membrane lipid, in the same "
                         "order (e.g. '9:1'). Mandatory if there is more than "
                         "one: it is not guessed")
    mb.add_argument("--membrane-count", dest="membrane_count", default=None,
                    metavar="N1:N2//N3",
                    help="EXACT number of lipids of each --membrane lipid "
                         "instead of a proportion (packmol-memgen --lipnum), "
                         "in the same order and with the same '//' between "
                         "leaflets. It is the way to reproduce a published "
                         "composition lipid by lipid "
                         "('42:63:35//42:35:35:21'). Cannot go with "
                         "--membrane-ratio")
    mb.add_argument("--membrane-preoriented", dest="membrane_preoriented",
                    action="store_true",
                    help="the structure ALREADY comes oriented in the "
                         "membrane frame (e.g. downloaded from OPM/PPM): it "
                         "is not re-oriented (neither PPM3 nor MEMEMBED). "
                         "The same as "
                         "--membrane-orient preoriented")
    mb.add_argument("--membrane-orient", dest="membrane_orient",
                    default=None, choices=("memembed", "ppm3", "preoriented"),
                    help="how the protein is oriented in the membrane "
                         f"(F652; default {_dflt('membrane_orient')}, F745). "
                         "'ppm3': PPM 3.0, the method behind OPM, run by "
                         "molechestra with AmberTools' immers; only its rigid "
                         "move is taken and applied to the whole complex "
                         "(ligand, cofactor and hydrogens included), which "
                         "is then packed as pre-oriented; 'memembed': "
                         "packmol-memgen's pymemembed, run by molechestra with "
                         "its genetic algorithm seeded (seed 42, one "
                         "thread, F747) and packed as pre-oriented; "
                         "without --barrel, so beta barrels come out "
                         "tilted, F746; 'preoriented': the "
                         "structure already comes in the membrane frame "
                         "(same as --membrane-preoriented). A system already "
                         "built keeps the method it was oriented with when "
                         "a stage is re-run")
    mb.add_argument("--membrane-nter", dest="membrane_nter", default=None,
                    choices=("in", "out"),
                    help="which side of the bilayer the N-terminus of the "
                         f"protein goes to (F730; default "
                         f"{_dflt('membrane_nter')}, packmol-memgen's own "
                         "--n_ter): 'in' puts it down, at -z, and 'out' up. "
                         "It is passed to whichever method orients "
                         "(molechestra's seeded pymemembed, or the PPM3 deck "
                         "molechestra writes); with --membrane-orient "
                         "preoriented nobody orients and it means nothing. "
                         "molechestra cannot know the topology of your protein: "
                         "if OPM's file declares the side and this does not "
                         "match, molechestra says so (a WARNING when the bilayer "
                         "is asymmetric, where the leaflets differ) and "
                         "changes nothing")
    mb.add_argument("--membrane-opm", dest="membrane_opm", default=None,
                    metavar="auto|off|ID|FILE",
                    help="compare the orientation used with OPM's (F650): "
                         "angle between the membrane normals, depth of the "
                         "protein centre and whether it is the other way "
                         "up. It only REPORTS (log and state.json), it "
                         "never changes or stops the build. 'auto' (default) "
                         "takes the PDB ID from the input and downloads "
                         "OPM's file once into the work dir; give an ID, or "
                         "a local OPM file to check offline; 'off' skips it")
    mb.add_argument("--membrane-dist", dest="membrane_dist", type=float,
                    default=None, metavar="A",
                    help="minimum distance from the solute to the box edge, "
                         "in A (default: packmol-memgen's, 15)")
    mb.add_argument("--membrane-lip-offset", dest="membrane_lip_offset",
                    type=float, default=None, metavar="F",
                    help="factor packmol-memgen multiplies the x/y size of "
                         "the lipid segment by (default: packmol-memgen's, "
                         "1.0). CAREFUL, it DILUTES: the lipids go on F times "
                         "the x/y side of the box and the water stays in the "
                         "un-enlarged square, so the area per lipid starts "
                         "F^2 times larger (measured, F510: the same lipids "
                         "and waters with 1.2 to 1.8). --membrane-count does "
                         "not compensate it: with explicit counts the box "
                         "side is sqrt(sum N x APL), so it grows with the "
                         "counts (F701). Against "
                         "overlapping atoms, 1.2 with --membrane-nloop 200 "
                         "packed 1AFO in POPC:CHL1//POPC:POPE:POPS clean, "
                         "where --membrane-pbc and nloop 200 with 1.0 did "
                         "not (F565, n = 1 per variant)")
    mb.add_argument("--membrane-nloop", dest="membrane_nloop", type=int,
                    default=None, metavar="N",
                    help="PACKMOL loops per molecule (default: "
                         "packmol-memgen's, 20; molechestra passes 5x that as "
                         "--nloop_all, packmol-memgen's own ratio). If the "
                         "packing leaves overlapping atoms, molechestra aborts and "
                         "this is a lever that does not dilute: 200 cleaned "
                         "an asymmetric bilayer packed with lip-offset 1.5 "
                         "(F512) and did not help 1AFO + POPC without offset "
                         "(F234)")
    mb.add_argument("--membrane-pbc", dest="membrane_pbc",
                    action="store_true",
                    help="pack with periodic boundary conditions "
                         "(packmol-memgen --pbc): PACKMOL also keeps the "
                         "tolerance across the box edge. The Amber 26 manual "
                         "presents it as a 'first approach' that 'can make "
                         "better packing results'. Measured by molechestra on 1AFO "
                         "in POPC:CHL1//POPC:POPE:POPS: it did not clear the "
                         "overlaps (F565, n = 1). Cannot go with "
                         "--membrane-lip-offset")
    mb.add_argument("--membrane-dist-wat", dest="membrane_dist_wat",
                    type=float, default=None, metavar="A",
                    help="thickness of the water layer over the membrane in "
                         "z, in A (default: packmol-memgen's, 17.5)")
    mb.add_argument("--membrane-dims", dest="membrane_dims", type=float,
                    nargs=3, default=None, metavar=("X", "Y", "Z"),
                    help="fixed box size in A instead of the one "
                         "packmol-memgen derives from the solute "
                         "(packmol-memgen --dims): the lipids are counted on "
                         "X*Y. Cannot go with --membrane-dist, "
                         "--membrane-dist-wat or --membrane-count. After "
                         "tleap, molechestra aborts if the box leaves less than "
                         "the 10 A cutoff between the solute and its "
                         "periodic image on any axis")
    mb.add_argument("--membrane-time-limit", dest="membrane_time_limit",
                    type=float, default=None, metavar="HOURS",
                    help="stop packmol-memgen if it has not finished after "
                         "this many hours (coreutils `timeout`; not a "
                         "packmol-memgen option). Default: no limit")
    mb.add_argument("--membrane-allow-unvalidated-water",
                    dest="membrane_allow_unvalidated_water",
                    action="store_true",
                    help="accept a --water other than TIP3P with --membrane "
                         "(spce, tip4pew, opc, opc3, each with its own ion "
                         "set). Lipid21 was parameterised and validated with "
                         "TIP3P only: without this flag another water "
                         "aborts, with it the combination is declared "
                         "UNVALIDATED in the log, validation.json and "
                         "methods")

    m = common.add_argument_group("MD / inputs")
    m.add_argument("--prod-ns", type=float, default=None, help=f"production ns (default {_dflt('prod_ns')})")
    m.add_argument("--replicas", type=int, default=None, help=f"number of replicas (default {_dflt('replicas')})")
    m.add_argument("--ntpr", type=int, default=None,
                   help="every how many steps the energy is printed to the "
                        ".out, in md.in (default 1000 = every 2 ps)")
    m.add_argument("--ntwr", type=int, default=None,
                   help="restart write frequency in md.in (default 1000)")
    m.add_argument("--ntwx", type=int, default=None,
                   help="every how many steps a trajectory frame is saved, "
                        "in md.in (default 1000 = every 2 ps). It is what "
                        "sets the size of the .nc")
    m.add_argument("--ntwe", type=int, default=None,
                   help="energy write frequency in md.in (default 1000)")
    m.add_argument("--ntwprt", default=None, metavar="auto|off|N",
                   help="save only the first N atoms in the production "
                        "trajectory. 'auto' works out from the prmtop how "
                        "many are the solute (tleap puts it first), which "
                        "leaves a SOLUTE-ONLY trajectory: ~10x less disk. The "
                        "restarts still carry the whole system, so resuming "
                        "works the same. Default 'off' (everything). "
                        "Careful: with this the waters are not kept for "
                        "analysis")
    m.add_argument("--heat-ps", dest="heat_ps", type=float, default=None,
                   metavar="PS",
                   help="duration of the heating in ps (default 100; 5 for "
                        "a --membrane system, F521)")
    m.add_argument("--eq-stages", dest="eq_stages", default=None,
                   metavar="W1,W2,...",
                   help="restraint weights (kcal/mol A^2) of each equilibration "
                        "segment, in order (default '5,2,1,0.5,0'). The "
                        "segment with weight 0 runs without restraints; "
                        "without it, the solute gets the jolt when production "
                        "starts")
    m.add_argument("--eq-ps", dest="eq_ps", type=float, default=None,
                   metavar="PS",
                   help="TOTAL equilibration duration in ps, split between "
                        "the --eq-stages segments (default 500)")
    m.add_argument("--membrane-eq-ns", dest="membrane_eq_ns", type=float,
                   default=None, metavar="NS",
                   help="only with --membrane: ns of NPT WITHOUT positional "
                        "restraints after the eq ramp and before production "
                        f"(default {_dflt('membrane_eq_ns')}: Amber tutorial "
                        "38, 08_npt_pbceq.in; mixed bilayers can need far "
                        "longer, and 'analyze' checks the plateau of the xy "
                        "area). 0 turns it off (F566)")
    m.add_argument("--dt", type=float, default=None, metavar="PS",
                   help=f"integration step in ps (default {_dflt('dt')}, or 0.004 if "
                        "the topology comes from 'tleap --hmr')")
    m.add_argument("--thermostat", default=None,
                   choices=["langevin", "berendsen"],
                   help=f"heat/eq/md thermostat (default {_dflt('thermostat')}, ntt=3). "
                        "'berendsen' (ntt=1) does NOT sample the canonical "
                        "ensemble and remains only to reproduce old runs")
    m.add_argument("--gamma-ln", dest="gamma_ln", type=float, default=None,
                   metavar="PS-1",
                   help="Langevin collision frequency in ps^-1 "
                        f"(default {_dflt('gamma_ln')}; only with --thermostat langevin)")
    m.add_argument("--barostat", default=None, choices=["mc", "berendsen"],
                   help=f"barostat of the NPT stages (default {_dflt('barostat')} = Monte "
                        "Carlo, barostat=2)")
    m.add_argument("--temp", type=float, default=None, metavar="K",
                   help=f"production temperature in K (default {_dflt('temp')})")
    m.add_argument("--engine", default=None,
                   help="MD engine: pmemd.cuda | sander (default pmemd.cuda)")
    m.add_argument("--mini1-engine", dest="mini1_engine", default=None,
                   help="engine of the FIRST minimisation: auto (default: CPU "
                        "-pmemd or sander- if --engine is a GPU one, because "
                        "pmemd.cuda SPFP does not resolve overlapping atoms), "
                        "same (the same --engine) or a binary. With "
                        "--membrane it is the engine of the WHOLE "
                        "minimisation (mini1-3, Amber tutorial 38 minimises "
                        "a membrane on the CPU), and auto aborts if there is "
                        "no CPU engine. It can also be changed at run time: "
                        "MINI1_ENGINE=same run_replicas.sh")
    m.add_argument("--seeds", default=None, help="ig seeds per replica "
                   "(default 11111,22222,33333)")
    m.add_argument("--gamd", action="store_true",
                   help="also write gamd.in (Gaussian accelerated MD). "
                        "CAREFUL: the trajectory is NOT in the Boltzmann "
                        "ensemble and has to be REWEIGHTED before measuring "
                        "populations. In 'md-inputs' it writes gamd.in and "
                        "GAMD_README.md; in 'analyze' it analyses rep*/gamd.nc "
                        "and REWEIGHTS with gamd.log (2nd-order cumulants)")
    m.add_argument("--igamd", type=int, default=None, metavar="N",
                   help="what the boost is applied to: 1 dihedral, 2 total, "
                        "3 both (default, the most used in protein-ligand)")
    m.add_argument("--gamd-ie", dest="gamd_ie", type=int, default=None,
                   metavar="N",
                   help="boost threshold: 1 = sigma0 (default, stable), "
                        "2 = the maximum possible (accelerates more, may "
                        "destabilise)")
    m.add_argument("--gamd-sigma0", dest="gamd_sigma0", type=float,
                   default=None, metavar="KCAL",
                   help="maximum deviation of the boost (default 6.0, the "
                        "one from the original paper). Raising it accelerates "
                        "more but worsens the reweighting")
    m.add_argument("--gamd-cmd-ns", dest="gamd_cmd_ns", type=float,
                   default=None, metavar="NS",
                   help="ns of prior conventional MD to collect the energy "
                        "statistics (default 2)")
    m.add_argument("--gamd-eq-ns", dest="gamd_eq_ns", type=float, default=None,
                   metavar="NS",
                   help="ns equilibrating the boost, which are NOT measured "
                        "(default 8)")
    m.add_argument("--restraint", dest="restraint", action="append",
                   default=None, metavar="'TYPE MASK... r1= r2= r3= r4= k='",
                   help="user restraint (repeatable), written as an Amber "
                        "&rst (nmropt=1 + DISANG). TYPE dist|angle|torsion "
                        "with 2|3|4 one-atom masks (:RESNUM@ATOM in prmtop "
                        "numbering, :RESNAME@ATOM or @ATOMNUM); a position "
                        "can also be the centre of mass of a group, written "
                        "com(MASK) with no spaces inside, e.g. "
                        "com(:12-20@CA); r1<=r2<=r3<="
                        "r4 in A or degrees, flat between r2 and r3; rk2/rk3 "
                        "(or k for both) in kcal/(mol A^2) or kcal/(mol "
                        "rad^2), E = k(r-r2)^2 with NO 1/2 factor. All six "
                        "numbers are required (no default). E.g. 'dist "
                        ":12@OG :LIG@C1 r1=0 r2=3.0 r3=3.5 r4=8 k=10'")
    m.add_argument("--restraints-file", dest="restraints_file", default=None,
                   metavar="FILE",
                   help="user restraints in JSON or YAML: a list of {type, "
                        "atoms: [masks], r1, r2, r3, r4, rk2, rk3 | k, "
                        "label}. Combined with --restraint")
    m.add_argument("--restraint-stages", dest="restraint_stages",
                   default=None, metavar="min,heat,eq,prod",
                   help="where the user restraints act: comma list of min "
                        "(mini1-3), heat, eq (every eq*.in), prod (md.in), or "
                        "'all'. Required with --restraint/--restraints-file "
                        "(no default: restraining production changes the "
                        "ensemble)")
    m.add_argument("--chunk-ns", dest="chunk_ns", type=float, default=None,
                   metavar="NS",
                   help="split production into segments of NS ns, chained "
                        "through their restarts (rep*/md.001.nc, md.002.nc, "
                        "...). Each segment is skipped if already done, so "
                        "the orchestrator can be relaunched after an "
                        "interruption (queue limit, node crash) and carries "
                        "on where it was. Implies not cleaning previous runs")
    m.add_argument("--slurm", action="store_true",
                   help="also write submit.slurm (submission to SLURM). Best "
                        "combined with --chunk-ns so that the job survives "
                        "the queue's time limit")
    m.add_argument("--slurm-partition", dest="slurm_partition", default=None,
                   metavar="NAME", help="SLURM partition (default gpu)")
    m.add_argument("--slurm-time", dest="slurm_time", default=None,
                   metavar="HH:MM:SS",
                   help="job time limit (default 24:00:00)")
    m.add_argument("--slurm-gres", dest="slurm_gres", default=None,
                   metavar="SPEC", help="generic resource (default gpu:1)")
    m.add_argument("--slurm-cpus", dest="slurm_cpus", type=int, default=None,
                   metavar="N", help="cpus-per-task (default 4)")
    m.add_argument("--slurm-account", dest="slurm_account", default=None,
                   metavar="ACCOUNT",
                   help="account to charge the time to, if your queue asks "
                        "for it")
    m.add_argument("--slurm-chain", dest="slurm_chain", type=int, default=None,
                   metavar="N",
                   help="chain N jobs with --dependency=afterany, to get "
                        "past the queue's time limit without intervening. "
                        "Needs --chunk-ns: without segments, each link would "
                        "start again from scratch")
    m.add_argument("--no-clean", action="store_true",
                   help="do not clean previous runs in the orchestrator; "
                        "by default CLEAN is ON (resume with this flag)")
    m.add_argument("--no-site-gate", dest="no_site_gate", action="store_true",
                   help="ON PURPOSE: with --unrestrained-ligand, "
                        "run_replicas.sh measures the free ligand after the "
                        "last eq stage of each replica and does not run the "
                        "production of a replica where it left the site, or "
                        "where it could not be measured (F595; same "
                        "criterion and threshold as 'site-check', F461). "
                        "This flag turns that gate off: every production "
                        "runs and each replica writes 'skipped' in "
                        "rep*/site_gate.json. For one launch only, "
                        "SKIP_SITE_GATE=1 in the environment of the script "
                        "does the same. 'continue' takes it too, to extend a "
                        "replica the gate stopped")
    m.add_argument("--regen-inputs", action="store_true",
                   help="'run': regenerate the .in files and run_replicas.sh "
                        "with the current configuration even if they exist")
    m.add_argument("--systems", nargs="+", default=None,
                   help="system folders for 'run'")

    k = common.add_argument_group("continuing an MD ('continue')")
    k.add_argument("--add-ns", dest="add_ns", type=float, default=None,
                   metavar="NS",
                   help="'continue': ns to ADD to each replica, on top of "
                        "what has already run. Rounded UP to a whole number "
                        "of chunks, and what gets recorded is the real "
                        "figure. There is no default")
    k.add_argument("--rst", nargs="+", default=None, metavar="FILE",
                   help="'continue': the restart to carry on from, one per "
                        "replica (ASCII or NetCDF). With this (plus "
                        "--prmtop) the continuation does NOT need an molechestra "
                        "work dir: the segment is written into -o and the "
                        "topology and the restarts are copied into it. "
                        "Without it, the last restart of each rep*/ of the "
                        "work dir is used")

    # ---- subcommands ----
    sub = parser.add_subparsers(dest="command", required=True)
    for stage in STAGES:
        sp = sub.add_parser(stage, parents=[common], help=f"stage: {stage}")
        sp.set_defaults(command=stage)

    allp = sub.add_parser("all", parents=[common],
                          help="chain all the preparation stages")
    allp.add_argument("--from", dest="from_stage", default=None,
                      choices=STAGES, help="first stage of the range")
    allp.add_argument("--to", dest="to_stage", default=None,
                      choices=STAGES, help="last stage of the range")

    sub.add_parser("run", parents=[common], help="run the MD (orchestrator)")

    # ---- site check (F461): it is answered as soon as the equilibration
    # ends, without waiting for the production. 'analyze' runs it on its own.
    sc = sub.add_parser(
        "site-check", parents=[common],
        help="is the ligand still in the site at the end of the "
             "equilibration?",
        description="Compares the contacts each ligand has in the starting "
                    "geometry (the .inpcrd) with the ones it still has in "
                    "the last .rst of the equilibration, which is what "
                    "production starts from. It MARKS the result in "
                    "site_check.json and says it on the console; it stops "
                    "nothing. 'analyze' runs it on its own and puts the "
                    "verdict at the top of the report, so this subcommand is "
                    "for seeing it BEFORE the production finishes.")
    # --prmtop / --inpcrd already come from `common`: the topology and the
    # starting geometry of the system are the two inputs of the check.
    sc.add_argument("--cpptraj", default=None,
                    help="cpptraj binary (default: cpptraj.OMP, or cpptraj)")
    # ---- continuing an MD that has already run (outside 'all') ----
    sub.add_parser(
        "continue", parents=[common],
        help="prepare a new production segment from a restart (MD in "
             "batches: 100 ns, analyse, 100 ns more)",
        description="Writes the next production segment of an MD, from a "
                    "topology and a restart. Two ways in: 'continue -o work "
                    "--add-ns 100' extends a run of ours (the new chunks "
                    "carry on the numbering in the same rep*/, so 'analyze' "
                    "reads the two batches as one trajectory), and "
                    "'continue --prmtop X --rst last.rst --add-ns 100 -o "
                    "seg' starts from files from anywhere, even another "
                    "machine. It ABORTS if the restart does not belong to "
                    "the topology, if it is truncated or if it has no "
                    "velocities. It only WRITES the inputs: to run them, "
                    "'bash <segment>/continue.sh'.")

    # ---- analysis (outside 'all': it runs once the MDs HAVE finished) ----
    ana = sub.add_parser(
        "analyze", parents=[common],
        help="analyse trajectories that have already run (RMSD, RMSF, PCA, "
             "clustering, reactive distance...)",
        description="Post-MD analysis with cpptraj on a system that has "
                    "already been simulated. It is NOT part of 'all'. Each "
                    "analysis can be requested alone (--analyses rmsd) or "
                    "all at once (default). The expensive step (stripping the "
                    "solvent from the trajectories) is done ONCE and cached, "
                    "so requesting another analysis later is fast. It leaves "
                    "the cpptraj .in files in analysis/cpptraj/ so that they "
                    "can be reviewed and re-run by hand, the raw data in "
                    "analysis/data/ and a report in analysis/SUMMARY.md.")
    # F1017: 'analyze' has grown past seventy options of its own. They go in
    # groups, which is what `--help` prints and what the window reads to make
    # its sections (gui.tabs): one list of seventy is not a window.
    ana_what = ana.add_argument_group("analyses and output")
    ana_traj = ana.add_argument_group("trajectory: frames, water and imaging")
    ana_atoms = ana.add_argument_group("atoms measured, fit and references")
    ana_site = ana.add_argument_group("site, reaction and native contacts")
    ana_clu = ana.add_argument_group("clustering of binding modes")
    ana_nrg = ana.add_argument_group("PCA and MM/GBSA")
    ana_what.add_argument("--analyses", default=None, metavar="LIST",
                     help="what to compute, comma-separated: "
                          f"{','.join(s12_analyze.ANALYSES)} | 'all' (default). "
                          "rmsd = receptor (fit) + ligand/cofactor (in the "
                          "protein frame) + complex + radius of gyration; "
                          "rmsf = per-residue fluctuation; "
                          "pca = principal components of the CA; "
                          "cluster = ligand binding modes; "
                          "dist = reactive distance; "
                          "hbonds = hydrogen bonds; contacts = site "
                          "residues. OUTSIDE 'all', to be requested by name: "
                          f"{','.join(s12_analyze.EXTRA)} "
                          "(mmgbsa = MM/GBSA with MMPBSA.py; it is expensive "
                          "and is NOT a binding free energy; natcontacts = "
                          "native contacts Q between the residues of "
                          "--nc-groups)")
    ana_what.add_argument("--traj", nargs="+", default=None, metavar="NC",
                     help="trajectories to analyse (default: rep*/md.nc of "
                          "the system directory)")
    ana_what.add_argument("--analysis-dir", default=None, metavar="DIR",
                     help="where to put the results (default: "
                          "<output>/analysis)")
    ana_what.add_argument("--gamd-temp", dest="gamd_temp", type=float,
                     default=None, metavar="K",
                     help="reweighting temperature (default: temp0 from "
                          "gamd.in)")
    ana_traj.add_argument("--stride", type=int, default=None, metavar="N",
                     help="use 1 in every N frames (default 1 = all). With "
                          "trajectories of tens of GB, 5 or 10 is enough for "
                          "RMSD/RMSF and speeds everything up. It is baked "
                          "into the stripped trajectories: changing it "
                          "strips them again")
    ana_traj.add_argument("--start-frame", type=int, default=None, metavar="N",
                     help="first frame to analyse (default 1), counted over "
                          "the WHOLE replica: with --chunk-ns the pieces "
                          "md.001.nc, md.002.nc... are numbered one after "
                          "the other. It is baked into the stripped "
                          "trajectories: changing it strips them again")
    ana_traj.add_argument("--stop-frame", default=None, metavar="N",
                     help="last frame to analyse (default 'last'), counted "
                          "over the whole replica like --start-frame. Useful "
                          "to discard the part of the trajectory after an "
                          "event, e.g. a dissociation")
    # ---- the solvent (F990): the water is kept or thrown away ----
    ana_traj.add_argument("--keep-water", dest="keep_water", default=None,
                     metavar="N|all",
                     help="keep the water instead of stripping it: 'all' "
                          "(nothing is stripped; it costs the whole size of "
                          "the trajectory, and is what diffusion or gist "
                          "need) or a number N (the N solvent molecules "
                          "closest to the solute, cpptraj `closest`: a "
                          "solvation shell, DIFFERENT molecules in each "
                          "frame). By default every water and box ion goes, "
                          "which is what has always run")
    ana_traj.add_argument("--keep-water-mask", dest="keep_water_mask",
                     default=None, metavar="MASK",
                     help="around WHAT the N closest waters are kept "
                          "(default: the whole solute). E.g. ':LIG' or "
                          "':580,581' for the waters of the site. Only with "
                          "--keep-water N")
    # ---- imaging (F992): where the autoimage is anchored ----
    ana_traj.add_argument("--autoimage-anchor", dest="autoimage_anchor",
                     default=None, metavar="auto|none|MASK",
                     help="region the autoimage centres on. 'auto' "
                          "(default): cpptraj's own anchor (the entire first "
                          "molecule) for a soluble single-chain system, and "
                          "for a dimer or a membrane the protein residue "
                          "MEASURED to be closest to the centre of mass of "
                          "the solute, which is what the cpptraj manual "
                          "recommends for a densely packed system. 'none' = "
                          "always cpptraj's. Or a mask written out")
    ana_traj.add_argument("--autoimage-mode", dest="autoimage_mode", default=None,
                     choices=imaging.MODES,
                     help="how the molecules that stay with the anchor are "
                          "imaged: bydist (cpptraj's default, the image "
                          "closest to the anchor) or byvec (the image "
                          "closest to their orientation in the first frame; "
                          "the manual says it may work better with "
                          "membranes)")
    ana_traj.add_argument("--autoimage-moveanchor", dest="autoimage_moveanchor",
                     action="store_true",
                     help="move the anchor point to the previous fixed "
                          "molecule. cpptraj: \"only expected to work well "
                          "when 'fixed' molecules that are sequential are "
                          "also geometrically close\"; most useful in "
                          "condensed systems such as membranes")
    # ---- which atoms each analysis measures (F993) ----
    for _o in masks.OPTIONS:
        ana_atoms.add_argument(_o.flag, dest=_o.dest, default=None,
                         metavar="|".join(masks.SHORTCUTS) + "|MASK",
                         help=f"{_o.doc} (default '{_o.default}' = "
                              f"'{_o.default_mask or 'every atom'}'). Used "
                              f"in: {_o.used_in}")
    ana_atoms.add_argument("--no-fit-mass", dest="no_fit_mass", action="store_true",
                     help="do not mass-weight the superposition of the rms "
                          "that fit (receptor, site, RMSF, PCA, clustering). "
                          "By default they are weighted, which is the "
                          "criterion of the project: a fit defines the frame "
                          "and uses the mass distribution; a measurement "
                          "(rms nofit) counts every atom once. It is NOT 'the "
                          "old behaviour': before this flag existed the "
                          "receptor, the site, the PCA and the clustering "
                          "were already weighted and only the two passes of "
                          "the RMSF were not, so this turns it off in all "
                          "five. Either way it CHANGES the numbers")
    # ---- what the RMSD is measured against (F994) ----
    ana_atoms.add_argument("--rmsd-ref", dest="rmsd_ref", default=None,
                     choices=analysis_config.RMSD_REFS,
                     help="reference of the rmsd analysis: 'start' "
                          "(default, the structure of --ref), 'average' (the "
                          "average structure of each replica, cpptraj "
                          "`average crdset` + `rms ref`), 'first' (the first "
                          "frame) or 'previous' (each frame against the "
                          "previous one)")
    ana_atoms.add_argument("--extra-ref", dest="extra_ref", default=None,
                     metavar="FILE",
                     help="an EXTERNAL structure (e.g. a crystal) as one "
                          "more RMSD series ('bb_xtal'), without touching "
                          "the usual ones. It has its own numbering: give "
                          "its topology with --extra-ref-parm unless it is a "
                          "PDB/mol2, and its mask with --extra-ref-mask")
    ana_atoms.add_argument("--extra-ref-parm", dest="extra_ref_parm", default=None,
                     metavar="FILE",
                     help="topology of --extra-ref (not needed for a "
                          "PDB/mol2, which carries one)")
    ana_atoms.add_argument("--extra-ref-mask", dest="extra_ref_mask", default=None,
                     metavar="MASK",
                     help="mask of --extra-ref in ITS numbering, matched "
                          "against the one of the system (cpptraj `rms "
                          "<mask> <refmask>`). Without it the same mask is "
                          "used on both sides")
    ana_atoms.add_argument("--ref", default=None, metavar="FILE|first",
                     help="RMSD reference structure (default: the system's "
                          "mini3.rst = the starting point of the dynamics; "
                          "'first' = the first frame of each replica)")
    ana_site.add_argument("--lig-resname", default=None,
                     help="resname of the ligand in the topology (default: "
                          "the one the pipeline recorded, or LIG)")
    ana_site.add_argument("--cof-resname", default=None,
                     help="resname of the cofactor in the topology (default: "
                          "the one the pipeline recorded)")
    ana_site.add_argument("--reactive-pair", default=None, metavar="'RES@AT:RES@AT'",
                     help="explicit pair(s) of the reaction coordinate: "
                          "'FAD@N5:LIG@C7' or 'NDP@C4N:LIG@C1'. If not passed, "
                          "it is built from --cof-reactive and --lig-reactive "
                          "(or from the ones the pipeline used)")
    ana_site.add_argument("--nac-angle", dest="nac_angle", default=None,
                     metavar="MIN[:MAX]",
                     help="angle range (degrees) of the NAC criterion, in "
                          "addition to the distance. '150' = 150-180 (hydride "
                          "transfer D-H...A); '90:130' = Burgi-Dunitz "
                          "trajectory. Needs --nac-triplet")
    ana_site.add_argument("--nac-triplet", dest="nac_triplet", default=None,
                     metavar="'RES@A:RES@B:RES@C'",
                     help="the three atoms of the NAC angle; measured at B. "
                          "E.g. 'NDP@C4N:NDP@H4N:LIG@C1'")
    ana_site.add_argument("--nac-face", dest="nac_face", default=None,
                     metavar="'RES@D:RES@C:RES@S1:RES@S2'",
                     help="prochiral face attacked: donor-acceptor dihedral "
                          "and two substituents of the acceptor. The SIGN "
                          "separates the two faces; the ratio between the NAC "
                          "populations of each one is what predicts the "
                          "stereoselectivity")
    ana_site.add_argument("--nac-cutoff", type=float, default=None, metavar="A",
                     help="distance (A) below which the geometry is "
                          "considered productive; the %% of time below it is "
                          "reported (default 4.0)")
    ana_site.add_argument("--site-radius", type=float, default=None, metavar="A",
                     help="radius (A) that defines the binding site: residues "
                          "with some atom closer than this to the ligand in "
                          "the reference (default 5.0). The ligand RMSD is "
                          "ALSO reported relative to that site, which is what "
                          "measures whether it moved inside the pocket "
                          "without counting the movement of the rest of the "
                          "protein")
    ana_site.add_argument("--site-residues", default=None, metavar="'12-20,45'",
                     help="site residues by hand (prmtop numbers), instead of "
                          "detecting them by distance")
    ana_site.add_argument("--nc-groups", dest="nc_groups", default=None,
                     metavar="'1-10/60-76'",
                     help="natcontacts: residues (prmtop numbers). One group "
                          "= contacts within it; two groups separated by '/' "
                          "= contacts between them. Native = present in the "
                          "reference (--ref). Giving it adds natcontacts to "
                          "--analyses")
    ana_site.add_argument("--nc-distance", dest="nc_distance", type=float,
                     default=None, metavar="A",
                     help="natcontacts: contact cutoff between heavy atoms. "
                          "MANDATORY: there is no default that works for any "
                          "question (cpptraj's, 7.0, counts mostly trivial "
                          "contacts)")
    ana_site.add_argument("--nc-resoffset", dest="nc_resoffset", type=int,
                     default=None, metavar="N",
                     help="natcontacts: ignore contacts between residues N or "
                          "fewer positions apart in the sequence (default: "
                          "cpptraj's, which only excludes those within the "
                          "same residue)")
    ana_clu.add_argument("--clusters", type=int, default=None, metavar="N",
                     help="how many clusters to ask for (default 5). "
                          "hieragglo: stop when that many are left; kmeans: "
                          "how many are built. dbscan and dpeaks find the "
                          "number on their own and do NOT take it")
    ana_clu.add_argument("--sieve", type=int, default=None, metavar="N",
                     help="clustering: cluster with 1 in every N frames and "
                          "assign the rest afterwards (default 10). Without "
                          "this the distance matrix does not fit in memory. "
                          "0 = every frame")
    ana_clu.add_argument("--cluster-backbone", action="store_true",
                     help="besides the ligand, cluster the backbone "
                          "(conformational states of the protein)")
    # ---- which clustering, and the parameters of each one (F940-F944) ----
    # Every name and every default is the one of cpptraj; the table that
    # validates them and renders them is analysis/clustering.py.
    ana_clu.add_argument("--cluster-algorithm", dest="cluster_algorithm",
                     default=None, choices=clustering.ALGORITHMS,
                     help="clustering algorithm (default hieragglo, which is "
                          "also cpptraj's). hieragglo returns the number of "
                          "clusters you ask for; dbscan and dpeaks find how "
                          "many there are and label the rest as noise; "
                          "kmeans is the cheap one for a big set")
    ana_clu.add_argument("--cluster-linkage", dest="cluster_linkage",
                     default=None, choices=tuple(clustering.LINKAGES),
                     help="hieragglo: distance between two clusters - single "
                          "(nearest members), average (default) or complete "
                          "(farthest members)")
    ana_clu.add_argument("--cluster-epsilon", dest="cluster_epsilon", type=float,
                     default=None, metavar="X",
                     help="hieragglo: stop when the minimum distance between "
                          "clusters passes X (instead of --clusters); "
                          "dbscan: distance cutoff between points "
                          "(MANDATORY); dpeaks: radius of the local density "
                          "(MANDATORY). In A, with the chosen metric")
    ana_clu.add_argument("--cluster-epsilonplot", dest="cluster_epsilonplot",
                     action="store_true",
                     help="hieragglo: write number of clusters vs epsilon, "
                          "to choose where to cut")
    ana_clu.add_argument("--cluster-minpoints", dest="cluster_minpoints",
                     type=int, default=None, metavar="N",
                     help="dbscan: minimum number of points that form a "
                          "cluster (MANDATORY)")
    ana_clu.add_argument("--cluster-kdist", dest="cluster_kdist", type=int,
                     default=None, metavar="K",
                     help="dbscan: write the K-dist plot to choose minpoints "
                          "and epsilon. In that pass cpptraj clusters "
                          "NOTHING (Amber25 manual, p. 858)")
    ana_clu.add_argument("--cluster-randompoint", dest="cluster_randompoint",
                     action="store_true",
                     help="kmeans: randomise the initial points (cpptraj "
                          "recommends it)")
    ana_clu.add_argument("--cluster-kseed", dest="cluster_kseed", type=int,
                     default=None, metavar="N",
                     help="kmeans: seed of the random initial points")
    ana_clu.add_argument("--cluster-maxit", dest="cluster_maxit", type=int,
                     default=None, metavar="N",
                     help="kmeans: maximum number of iterations (cpptraj's "
                          "default: 100)")
    ana_clu.add_argument("--cluster-noise", dest="cluster_noise",
                     action="store_true",
                     help="dpeaks: treat every point within epsilon of "
                          "another cluster as noise")
    ana_clu.add_argument("--cluster-choosepoints", dest="cluster_choosepoints",
                     default=None, choices=clustering.CHOOSEPOINTS,
                     help="dpeaks: how the cluster centres are chosen. "
                          "Without it cpptraj only writes the decision graph "
                          "(density vs distance) and clusters nothing, which "
                          "is the recommended first pass")
    ana_clu.add_argument("--cluster-distancecut", dest="cluster_distancecut",
                     type=float, default=None, metavar="X",
                     help="dpeaks + choosepoints manual: minimum distance of "
                          "a centre, read off the decision graph")
    ana_clu.add_argument("--cluster-densitycut", dest="cluster_densitycut",
                     type=float, default=None, metavar="X",
                     help="dpeaks + choosepoints manual: minimum density of "
                          "a centre, read off the decision graph")
    ana_clu.add_argument("--cluster-gauss", dest="cluster_gauss",
                     action="store_true",
                     help="dpeaks: density with Gaussian kernels instead of "
                          "a discrete count")
    ana_clu.add_argument("--cluster-metric", dest="cluster_metric", default=None,
                     choices=clustering.METRICS,
                     help="distance between two frames: rms (default), srmsd "
                          "(symmetry-corrected: equivalent atoms of a phenyl "
                          "or a carboxylate do not count as a change), dme "
                          "(distance matrix) or qrmsd (quaternion, faster). "
                          "dme and qrmsd cannot measure WHERE the molecule "
                          "is: with them the clustering is conformational")
    ana_clu.add_argument("--cluster-mass", dest="cluster_mass",
                     action="store_true",
                     help="mass-weight the RMSD of the clustering")
    ana_clu.add_argument("--cluster-fit", dest="cluster_fit", default=None,
                     choices=clustering.FIT_MODES,
                     help="whether the frames are fitted before measuring. "
                          "auto (default) = the LIGAND without fitting "
                          "(binding modes: WHERE it sits) and the BACKBONE "
                          "with fitting (conformation). 'fit' on the ligand "
                          "clusters by its internal conformation")
    ana_clu.add_argument("--cluster-mask", dest="cluster_mask", default=None,
                     metavar="MASK",
                     help="cpptraj mask of the LIGAND clustering, instead of "
                          "its heavy atoms (':5&!@/H'). No blanks in it. "
                          "Only with one ligand in the site")
    ana_clu.add_argument("--cluster-bb-mask", dest="cluster_bb_mask",
                     default=None, metavar="ca|backbone|heavy|MASK",
                     help="atoms of the --cluster-backbone clustering: 'ca' "
                          "(default, @CA), 'backbone' (@CA,C,N), 'heavy' "
                          "(every heavy atom, side chains included) or a "
                          "cpptraj mask written out")
    ana_clu.add_argument("--cluster-include-h", dest="cluster_include_h",
                     action="store_true",
                     help="cluster the ligand WITH its hydrogens. By default "
                          "only the heavy atoms: the hydrogens mostly say "
                          "how the methyls rotate and dominate the RMSD")
    ana_clu.add_argument("--cluster-sieve-random", dest="cluster_sieve_random",
                     action="store_true",
                     help="take the sieved frames at random instead of every "
                          "Nth (a periodic sieve can beat against a periodic "
                          "motion)")
    ana_clu.add_argument("--cluster-sieve-seed", dest="cluster_sieve_seed",
                     type=int, default=None, metavar="N",
                     help=f"seed of the random sieving (default "
                          f"{clustering.SIEVE_SEED}; cpptraj's own is the "
                          "wall-clock time, which is not reproducible)")
    ana_clu.add_argument("--cluster-sieve-restore", dest="cluster_sieve_restore",
                     default=None, choices=clustering.RESTORE,
                     help="how a sieved frame is put back into a cluster: "
                          "closestcentroid (cpptraj's default for "
                          "hieragglo/kmeans), sievetocentroid (its default "
                          "for dbscan/dpeaks) or sievetoframe (slower and "
                          "more accurate)")
    ana_clu.add_argument("--cluster-repsilon", dest="cluster_repsilon",
                     type=float, default=None, metavar="X",
                     help="epsilon used to put the sieved frames back")
    ana_clu.add_argument("--cluster-bestrep", dest="cluster_bestrep",
                     default=None, choices=clustering.BESTREP,
                     help="how the representative frame of a cluster is "
                          "chosen: cumulative (cpptraj's default without "
                          "sieving), centroid (its default with sieving) or "
                          "cumulative_nosieve")
    ana_clu.add_argument("--cluster-savenreps", dest="cluster_savenreps",
                     type=int, default=None, metavar="N",
                     help="how many representatives per cluster are written "
                          "(cpptraj's default: 1)")
    ana_clu.add_argument("--cluster-pairwise-cache",
                     dest="cluster_pairwise_cache", default=None,
                     choices=clustering.PAIRWISE_CACHE,
                     help="where the pairwise distance matrix lives: mem "
                          "(cpptraj's default), disk or none. 'disk' is what "
                          "lets a run without sieving finish")
    ana_clu.add_argument("--cluster-silhouette", dest="cluster_silhouette",
                     action="store_true",
                     help="silhouette per cluster and per frame: a cluster "
                          "entirely below the average means the clustering "
                          "is poor")
    ana_clu.add_argument("--cluster-pop-vs-time", dest="cluster_pop_vs_time",
                     action="store_true",
                     help="population of each cluster versus time (whether a "
                          "state is visited once or all along)")
    ana_clu.add_argument("--cluster-avgout", dest="cluster_avgout",
                     action="store_true",
                     help="average structure of each cluster, in PDB, next "
                          "to the representatives")
    ana_nrg.add_argument("--pca-modes", type=int, default=None, metavar="N",
                     help="how many principal components to project "
                          "(default 3)")
    ana_nrg.add_argument("--igb", type=int, default=None, metavar="N",
                     help="GB model of the MM/GBSA: 1, 2 (default, OBC I), 5, "
                          "7 or 8. The Born radii are chosen automatically to "
                          "match (mbondi/mbondi2/bondi/mbondi3): mixing them "
                          "gives solvation energies of another model without "
                          "anything failing")
    ana_nrg.add_argument("--saltcon", type=float, default=None, metavar="M",
                     help="salt concentration of the MM/GBSA in molar "
                          "(default 0.150, the box's)")
    ana_nrg.add_argument("--mmgbsa-interval", type=int, default=None, metavar="N",
                     help="use 1 in every N frames in the MM/GBSA (default "
                          "1). The frames are correlated: look at the block "
                          "averaging 'g' to choose it")
    ana_nrg.add_argument("--mmgbsa-decomp", action="store_true",
                     help="decompose the energy per residue (which residues "
                          "contribute to binding). It costs quite a lot more")
    ana_site.add_argument("--analyze-ligand", dest="analyze_ligand", default=None,
                     metavar="RESNAME|each",
                     help="--extra-ligand: WHICH ligand of the set the "
                          "analyses that measure ONE molecule are about "
                          "(contacts, hydrogen bonds, reactive distance, "
                          "MM/GBSA). 'each' analyses every ligand on its own, "
                          "with one series per ligand (the first one keeps "
                          "the names of a single-ligand run and the others "
                          "carry their resname). The analyses that already "
                          "give one series per ligand (rmsd, cluster) do not "
                          "depend on this. With more than one ligand in the "
                          "site and no choice, molechestra ABORTS instead of "
                          "picking one: which molecule the number is about "
                          "cannot be guessed")
    ana_nrg.add_argument("--mmgbsa-extra-ligand", dest="mmgbsa_extra_ligand",
                     default=None, choices=["receptor", "ligand"],
                     help="--extra-ligand: on which side of the MM/GBSA dG "
                          "the OTHER ligands of the set go. 'receptor' "
                          "(default): the analyte is the molecule of "
                          "--smiles and the rest of the set is part of the "
                          "receptor, so the dG carries the ligand-ligand "
                          "interaction and is NOT the dG of a run without the "
                          "other ligand. 'ligand': the whole set is "
                          "the analyte and the dG is that of the SET binding "
                          "together. There is no published decomposition per "
                          "ligand and molechestra does not invent one: whichever "
                          "is chosen is declared in params.json and in the "
                          "report")
    ana_what.add_argument("--bootstrap", type=int, default=None, metavar="N",
                     help="bootstrap resamplings across replicas for the "
                          "confidence intervals (default 10000). The seed is "
                          "fixed, so the interval is reproducible")
    ana_what.add_argument("--no-html", action="store_true",
                     help="do not write analysis/report.html (by default it "
                          "is written: it is SUMMARY.md with the figures "
                          "embedded, a single file that opens with a "
                          "double-click and can be sent by e-mail)")
    ana_what.add_argument("--cpptraj", default=None, metavar="BIN",
                     help="cpptraj binary to use (default: cpptraj.OMP if "
                          "present, otherwise cpptraj)")

    exp = sub.add_parser(
        "export", parents=[common],
        help="export the prepared system to OpenMM or GROMACS",
        description="Takes the ALREADY prepared system (prmtop/inpcrd) to "
                    "another engine, reproducing the same protocol: "
                    "three-step minimisation, heating, stepwise "
                    "equilibration and unrestrained production, with the "
                    "thermostat, barostat, time step and seeds that "
                    "'md-inputs' used. It reproduces the PROTOCOL, not the "
                    "run: across different engines the trajectories diverge "
                    "from the first step. Each folder has a README.md that "
                    "says what is equivalent and what is an approximation.")
    exp.add_argument("--format", required=True, choices=list(export_mod.FORMATS),
                     help="openmm = script that runs the protocol (OpenMM "
                          "reads prmtop/inpcrd without conversion); gromacs = "
                          "topol.top + conf.gro via ParmEd, the .mdp files "
                          "and the restraints")
    exp.add_argument("--export-dir", dest="export_dir", default=None,
                     metavar="DIR",
                     help="where to put it (default: <output>/<format>)")

    mod = sub.add_parser(
        "modes", parents=[common],
        help="how many distinct binding modes the docking left",
        description="Vina returns 20 poses, but that does not mean 20 "
                    "binding modes: they are often the same pose moved half "
                    "an angstrom. This groups them by symmetry-aware RMSD "
                    "(without superposing, because they are already in the "
                    "receptor frame) and says how many modes there really "
                    "are, and which pose seeds each one. It is used to run "
                    "each replica from a different mode instead of all three "
                    "from the same pose: if they all start alike, the spread "
                    "measured is the thermostat's and not the binding "
                    "mode's.")
    mod.add_argument("--mode-cutoff", dest="mode_cutoff", type=float,
                     default=None, metavar="A",
                     help="RMSD below which two poses are the same mode "
                          "(default 2.0, the usual docking validation "
                          "criterion)")
    mod.add_argument("--top-modes", dest="top_modes", type=int, default=None,
                     metavar="N",
                     help="how many modes to include in run_modes.sh "
                          "(default 3, one per replica). Each one is a whole "
                          "system: hours of GPU")
    mod.add_argument("--no-script", dest="no_script", action="store_true",
                     help="do not write run_modes.sh")

    rd = sub.add_parser(
        "redock", parents=[common],
        help="validate the docking: does it reproduce a known pose?",
        description="Compares the docked poses against a known pose -the "
                    "co-crystallised ligand- with symmetry-aware RMSD and "
                    "WITHOUT superposing. Below 2 A it counts as a hit. "
                    "CAREFUL: this is self-docking, i.e. a weak test (the box "
                    "is centred on the ligand being searched for). A hit does "
                    "not prove it will hit with a new ligand; a miss does "
                    "prove it should not be trusted with one.")
    rd.add_argument("--redock-resname", dest="redock_resname", default=None,
                    metavar="RES",
                    help="resname of the co-crystallised ligand in the input "
                         "structure")
    rd.add_argument("--redock-ref", dest="redock_ref", default=None,
                    metavar="FILE",
                    help="external reference pose (.pdb or .sdf), instead of "
                         "taking it from the structure")
    rd.add_argument("--redock-cutoff", dest="redock_cutoff", type=float,
                    default=None, metavar="A",
                    help="RMSD below which it counts as a hit (default 2.0)")

    cxd = sub.add_parser(
        "crossdock", parents=[common],
        help="validate the docking with ligands from OTHER structures (strong test)",
        description="Cross-docking: superposes other structures of the same "
                    "protein (by Calpha, with sequence alignment), takes the "
                    "co-crystallised ligand from each one and docks it into "
                    "the system's receptor with the SAME protocol (box, "
                    "preset, seeds). It measures the symmetry-aware RMSD "
                    "without superposing against the crystallographic pose. "
                    "Unlike 'redock' (self-docking), the receptor was NOT "
                    "formed around that ligand: a hit does say something "
                    "about a new ligand.")
    cxd.add_argument("--cross-structure", dest="cross_structure", nargs="+",
                     default=None, metavar="FILE",
                     help="reference structures (RCSB .cif: the ligand's bond "
                          "orders come from there)")
    cxd.add_argument("--cross-resname", dest="cross_resname", default=None,
                     metavar="RES",
                     help="resname of the ligand in the reference structures "
                          "(default: the one that falls in the docking box)")
    cxd.add_argument("--cross-smiles", dest="cross_smiles", default=None,
                     help="SMILES of the ligand (with ONE structure; "
                          "otherwise the orders come from the mmCIF's "
                          "_chem_comp_bond)")
    cxd.add_argument("--cross-cutoff", dest="cross_cutoff", type=float,
                     default=None, metavar="A",
                     help="hit RMSD (default 2.0)")

    mcp = sub.add_parser(
        "mcpb", parents=[common],
        help="full MCPB.py with Psi4 (bonded model of a metal site)",
        description="Runs MCPB.py (AmberTools) on its input file, but does "
                    "the quantum chemistry with Psi4 (free) instead of "
                    "Gaussian/GAMESS: optimises the small model, computes the "
                    "Hessian of the site atoms (metal and coordinating "
                    "atoms) and the Merz-Kollman ESP of the large model, and "
                    "leaves the files in the format MCPB reads. Steps: 1, "
                    "qm, 2, 3, 4. See molechestra/mcpb.py.")
    mcp.add_argument("--mcpb-input", dest="mcpb_input", default=None,
                     metavar="FILE", help="MCPB.py input (.in)")
    mcp.add_argument("--mcpb-steps", dest="mcpb_steps", default=None,
                     help="steps to run, comma-separated (default "
                          "1,qm,2,3,4)")
    mcp.add_argument("--mcpb-procesos", dest="mcpb_procesos", type=int,
                     default=None, help="parallel Psi4 processes for the "
                     "Hessian (default: cores/6, up to 4)")
    mcp.add_argument("--mcpb-nucleos", dest="mcpb_nucleos", type=int,
                     default=None, help="total cores (default: all)")
    mcp.add_argument("--mcpb-memoria", dest="mcpb_memoria", default=None,
                     help="memory per Psi4 process (default '16 GB')")
    mcp.add_argument("--mcpb-densidad", dest="mcpb_densidad", type=float,
                     default=None, help="points/A^2 of the MK grid (default 6)")

    met = sub.add_parser(
        "methods", parents=[common],
        help="write the methods section from state.json",
        description="Drafts the methods section with what the pipeline "
                    "RECORDED while it ran: force field, water model, ions, "
                    "thermostat, seeds, everything. It only states what is "
                    "recorded; what it cannot know is left as a clearly "
                    "visible [TO BE COMPLETED: ...] ([COMPLETAR: ...] with "
                    "--lang es), and the references it lists "
                    "are the ones that match what was really used. Run "
                    "'molechestra env' first so that it includes the exact "
                    "version of each program.")
    met.add_argument("--lang", default=None, choices=list(methods_mod.LANGUAGES),
                     help="language of the text (default en: that is where it "
                          "gets pasted, a manuscript)")
    met.add_argument("--methods-out", dest="methods_out", default=None,
                     metavar="FILE",
                     help="where to write it (default <output>/METHODS.<lang>.md)")

    env = sub.add_parser(
        "env", parents=[common],
        help="environment fingerprint: versions, conda export, container",
        description="Records WHAT everything was run with: the version and "
                    "the PATH of each binary (the path matters: it shows "
                    "whether pmemd.cuda came from the conda env or from a "
                    "separate installation), the versions of the Python "
                    "modules, the hardware, the conda environment export and "
                    "an Apptainer recipe. It also computes a sha256 digest "
                    "of the molechestra code, which acts as a commit in a repo "
                    "without git.")
    env.add_argument("--env-dir", dest="env_dir", default=None, metavar="DIR",
                     help="where to put it (default <output>/environment)")
    env.add_argument("--no-conda-export", dest="no_conda_export",
                     action="store_true",
                     help="do not export the conda environment (it is what "
                          "takes time)")

    bun = sub.add_parser(
        "bundle", parents=[common],
        help="build the data package for Zenodo",
        description="Gathers what is needed to REPEAT the work: inputs, "
                    "topology, all the .in files, the state, the analysis and "
                    "the environment fingerprint, with a SHA-256 of each file "
                    "and a zenodo.json ready for the form. Trajectories are "
                    "left out by default: they are 99.9 % of the size and are "
                    "almost never what is needed.")
    bun.add_argument("--bundle-dir", dest="bundle_dir", default=None,
                     metavar="DIR",
                     help="where to build it (default <output>/bundle_<system>)")
    bun.add_argument("--include-trajectories", dest="include_trajectories",
                     action="store_true",
                     help="also include the trajectories and the restarts "
                          "(mind Zenodo's 50 GB limit)")
    bun.add_argument("--zip", action="store_true",
                     help="compress the package into a .zip")

    # ---- utilities ----
    ins = sub.add_parser(
        "install", parents=[common],
        help="install everything automatic and list what has to be downloaded by hand",
        description="Creates/updates the 'molechestra' conda env with EVERYTHING "
                    "that installs without registration (fpocket included) "
                    "and explains in the terminal which programs have to be "
                    "downloaded by hand (licence or institutional "
                    "registration), from where and WHERE to put them.")
    ins.add_argument("--yes", "-y", action="store_true",
                     help="do not ask before installing")
    ins.add_argument("--dry-run", action="store_true",
                     help="show the commands without running them")
    ins.add_argument("--env-name", default=None,
                     help="name of the conda env (default: molechestra)")
    ins.add_argument("--conda", default=None,
                     help="manager to use: mamba | conda | micromamba "
                          "(default: the first available)")
    ins.add_argument("--check", action="store_true",
                     help="install nothing, only diagnose (= doctor)")
    ins.add_argument("--no-qm", dest="no_qm", action="store_true",
                     help="do not create the 'molechestra-qm' env with Psi4 "
                          "(without it, charges are computed with AM1-BCC "
                          "instead of RESP)")

    doc = sub.add_parser(
        "doctor", parents=[common],
        help="diagnosis: which tools are present, which are missing and how to get them")
    doc.add_argument("--plain", action="store_true",
                     help="only the status table (without the manual "
                          "downloads block)")

    sub.add_parser(
        "pockets", parents=[common],
        help="list the pockets (fpocket) of a protein and their centre/box",
        description="Runs fpocket and shows the pockets sorted by "
                    "probability, with centre and suggested box, to dock in "
                    "them (--center-on pocket) or to copy the coordinates to "
                    "--center-xyz/--box.")

    bat = sub.add_parser(
        "batch", parents=[common],
        help="prepare (and optionally run) SEVERAL substrates from a file",
        description="Takes a .smi file (SMILES and name per line) and "
                    "prepares one system per substrate in <output>/<name>. "
                    "It validates all the SMILES before starting. With --run "
                    "it runs the MDs one after the other (serially: a GPU is "
                    "not shared). It accepts --from/--to like 'all', which is "
                    "what allows docking everything, looking at the poses "
                    "calmly and carrying on later.")
    bat.add_argument("--smiles-file", required=True, metavar="FILE",
                     help=".smi file: 'SMILES name' per line; the name is "
                          "optional and gives the folder name; '#' "
                          "comments")
    bat.add_argument("--from", dest="from_stage", default=None,
                     choices=STAGES, help="first stage of the range")
    bat.add_argument("--to", dest="to_stage", default=None,
                     choices=STAGES, help="last stage of the range (e.g. "
                     "'dock' to stop after docking)")
    bat.add_argument("--run", action="store_true",
                     help="once preparation is over, run the MDs SERIALLY")
    bat.add_argument("--proteins-file", dest="proteins_file", default=None,
                     metavar="TSV",
                     help="SEVERAL proteins (pool / reverse docking): TSV "
                          "with columns 'name<TAB>structure' and optionally "
                          "molechestra options per protein (cofactor_resname, "
                          "cof_reactive, center_on, chains...). Folders "
                          "<output>/<protein>/<substrate>")
    bat.add_argument("--proteins-dir", dest="proteins_dir", default=None,
                     metavar="DIR",
                     help="SEVERAL proteins: all the structures in the "
                          "folder, with the command-line options")
    bat.add_argument("--control", default=None, metavar="SUBSTRATE",
                     help="with several proteins: substrate of the file that "
                          "acts as the CONTROL ligand; the matrix gives each "
                          "one's affinity relative to it, within each protein")
    bat.add_argument("--continue-on-error", action="store_true",
                     help="if a substrate fails, carry on with the others (by "
                          "default the batch stops)")

    par = sub.add_parser(
        "params", parents=[common],
        help="parameter library: list/register/remove",
        description="Ligands parameterised once (reused automatically) and "
                    "registered cofactor packages (--cofactor NAME).")
    par.add_argument("--list", action="store_true",
                     help="list the contents of the library (default)")
    par.add_argument("--cofactor-names", action="store_true",
                     help="also print the table of known cofactors with ALL "
                          "their alternative names (NADPH = NDP = NPH = "
                          "TPNH...), their formula, their expected charge at "
                          "pH 7 and their reactive atom. molechestra recognises "
                          "any of those names and reuses the parameters by "
                          "adjusting the resname instead of re-parameterising")
    par.add_argument("--publish-residues", dest="publish_residues",
                     nargs="*", default=None, metavar="KEY",
                     help="REPO MAINTENANCE: copy residues already "
                          "parameterised in the local library to the ones "
                          "that ship with the package, and rebuild their "
                          "index.json. Without arguments it publishes all of "
                          "them. What is published is distributed with "
                          "molechestra: justify it in the README of "
                          "published/residues/")
    par.add_argument("--keep-superseded", dest="keep_superseded",
                     action="store_true",
                     help="with --publish-residues: do NOT retire the entries "
                          "superseded by one of the same residue at a more "
                          "precise charge level. By default they are removed "
                          "and noted in index.json -> 'superseded': if both "
                          "were kept, 'param' would never pick the lower one")
    par.add_argument("--covalent", action="store_true",
                     help="print the catalogue of cofactors covalently bound "
                          "to the chain (8-alpha flavins, lipoyl-Lys, "
                          "biotinyl-Lys...) and how molechestra handles them")
    par.add_argument("--reactions", action="store_true",
                     help="print the reaction catalogue: which atoms each one "
                          "uses, its productive-geometry thresholds and the "
                          "reference for each criterion")
    par.add_argument("--modres", action="store_true",
                     help="print the catalogue of modified amino acids: what "
                          "molechestra does with each one (AMBER library, "
                          "parameterise, revert), their protonation variants "
                          "with the literature, and which enzymes they appear "
                          "in")
    par.add_argument("--add", default=None, metavar="NAME",
                     help="register a cofactor package under that name (uses "
                          "--cofactor-prep/--cofactor-lib, "
                          "--cofactor-frcmod, --cofactor-map, "
                          "--cofactor-lib-resname, --cofactor-charge)")
    par.add_argument("--add-ligand", default=None, metavar="SMILES",
                     help="convert a SMILES to 3D (RDKit + meeko) and store it "
                          "in the library, without running the pipeline; runs "
                          "that use that same SMILES reuse it")
    par.add_argument("--remove", default=None, metavar="NAME",
                     help="remove an entry (ligand, geometry or cofactor)")
    par.add_argument("--note", default=None, help="free-text note for the entry")

    gp = sub.add_parser(
        "gui", help="basic window to build and run a command without typing "
                    "flags (Linux, needs a screen)",
        description="Opens a window with ALL the options of the chosen "
                    "subcommand and their defaults. On 'Run' it runs the "
                    "command in this terminal, exactly as if typed by hand "
                    "(and prints it so it can be repeated). Only what was "
                    "changed is passed. The CLI keeps working the same.")
    gp.add_argument("cual", nargs="?", default="all", metavar="SUBCOMMAND",
                    help="subcommand it opens with (default: all)")

    return parser


def _run_util(args) -> int:
    """install / doctor / params: no work dir and no file log."""
    from .install import doctor, install
    from .paramcache import params_cmd

    setup_console_logging(verbose=args.verbose, quiet=args.quiet)
    ctx = pipeline.make_ctx(args, mkdir=False)
    {"install": install, "doctor": doctor, "params": params_cmd}[args.command](ctx)
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "gui":                # builds the argv and calls main() again
        from .gui import gui_cmd
        return gui_cmd(args.cual)

    # F342: precedence flags > state.json > --config > library > defaults.
    # Each layer fills only what is still None and records what it filled
    # (PROVENANCE): state.json is read later, in `pipeline.inherit_args`, once the
    # work dir is known, and it overrides what these two layers filled.
    config_elsewhere: list = []     # F374: keys of another subcommand
    if getattr(args, "config", None):
        try:
            config = load_config(args.config)
            pipeline.apply_layer(args, pipeline.LAYER_CONFIG,
                         lambda: config_elsewhere.extend(
                             merge_config_into_args(
                                 args, config,
                                 origin=f"--config {args.config}")))
        except MolechestraError as e:
            print(f"ERROR (config): {e}", file=sys.stderr)
            return e.exit_code

    # --cofactor NAME -> fills in prep/frcmod/map/resname from the library.
    # Typed on the command line it is a flag and what it expands to ranks as
    # one (changing the cofactor on re-entry keeps working); from --config it
    # is the library layer, below state.json.
    if getattr(args, "cofactor", None) and args.command != "params":
        from_config = pipeline.provenance(args).get("cofactor") == pipeline.LAYER_CONFIG
        try:
            from .paramcache import resolve_cofactor_args
            pipeline.apply_layer(args, pipeline.LAYER_LIBRARY if from_config
                         else "flag --cofactor",
                         lambda: resolve_cofactor_args(args))
        except MolechestraError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return e.exit_code

    if args.command in UTIL_COMMANDS:
        try:
            return _run_util(args)
        except MolechestraError as e:
            print(f"\nERROR: {e}", file=sys.stderr)
            return e.exit_code
        except KeyboardInterrupt:
            print("\nInterrupted by the user.", file=sys.stderr)
            return 130

    work = Path(args.output or "work")
    work.mkdir(parents=True, exist_ok=True)
    log_path = setup_logging(work, args.command, verbose=args.verbose,
                             quiet=args.quiet)
    LOG.debug("Arguments: %s", vars(args))
    if config_elsewhere:
        LOG.info("--config: not used by '%s' (options of other "
                 "subcommands): %s", args.command,
                 ", ".join(sorted(config_elsewhere)))

    try:
        # F347: building the Ctx loads state.json, and an unreadable one is a
        # PreflightError that must reach the user as such (exit 2, no traceback)
        ctx = pipeline.make_ctx(args)
        pipeline.persist_config(ctx)
        if args.command == "all":
            pipeline.run_all(ctx)
        elif args.command == "batch":
            from .batch import batch_cmd
            lig_in_str.reject_command(ctx, "batch")     # F840
            batch_cmd(ctx)
        elif args.command == "run":
            for_stage("run", strict_env=args.strict_env, args=args)
            run_md(ctx)
        elif args.command == "continue":
            from .continue_md import continue_cmd
            continue_cmd(ctx)
        elif args.command == "analyze":
            for_stage("analyze", strict_env=args.strict_env, args=args)
            check_no_ligand(ctx)
            s12_analyze.analyze(ctx)
        elif args.command == "site-check":
            from . import sitecheck
            for_stage("analyze", strict_env=args.strict_env, args=args)
            sitecheck.check_system(ctx)
        elif args.command == "export":
            export_mod.export(ctx)
        elif args.command == "redock":
            from .redock import redock_cmd
            lig_in_str.reject_command(ctx, "redock")     # F840
            redock_cmd(ctx)
        elif args.command == "modes":
            from .modes import modes_cmd
            lig_in_str.reject_command(ctx, "modes")     # F840
            modes_cmd(ctx)
        elif args.command == "methods":
            methods_mod.methods_cmd(ctx)
        elif args.command == "crossdock":
            from .crossdock import crossdock_cmd
            lig_in_str.reject_command(ctx, "crossdock")     # F840
            crossdock_cmd(ctx)
        elif args.command == "mcpb":
            from .mcpb import mcpb_cmd
            mcpb_cmd(ctx)
        elif args.command == "env":
            from .envinfo import env_cmd
            env_cmd(ctx)
        elif args.command == "bundle":
            from .bundle import bundle_cmd
            bundle_cmd(ctx)
        elif args.command == "pockets":
            from .pockets import pockets_cmd
            for_stage("pockets", strict_env=args.strict_env, args=args)
            pockets_cmd(ctx)
        else:
            pipeline.inherit_args(ctx, [args.command], who=args.command)
            ctx.paths = pipeline.paths_for(args, ctx.work)  # F343
            pipeline.note_system_name(ctx)                  # F344
            pipeline.log_provenance(args)
            pipeline.check_membrane_options(ctx)            # F497
            check_no_ligand(ctx)
            lig_in_str.check_options(ctx)                   # F840
            if not no_ligand(ctx) and not lig_in_str.active(ctx):
                check_dock_waters(ctx)
            # F496: recorded before running, so a failure leaves it
            pipeline.check_unfinished_upstream(ctx, [args.command],
                                               args.command)
            ctx.state.request([args.command], args, command=args.command)
            if pipeline.should_skip(args.command, ctx):
                LOG.info("[skip] %s (outputs already exist; use --force to "
                         "recompute)", args.command)
                ctx.state.drop_request(args.command)
            else:
                from . import progress
                progress.header(1, 1, args.command)
                t0 = time.time()
                try:
                    pipeline.run_stage(args.command, ctx)
                except MolechestraError:
                    ctx.state.request_failed(args.command)
                    raise
                progress.footer(args.command, time.time() - t0)
        LOG.info("OK. Full log at: %s", log_path)
        return 0
    except MolechestraError as e:
        LOG.error("%s", e)
        LOG.error("(exit code %d; log: %s)", e.exit_code, log_path)
        return e.exit_code
    except KeyboardInterrupt:
        LOG.error("Interrupted by the user.")
        return 130
    except Exception as e:  # noqa: BLE001 - unexpected error: log the traceback
        LOG.error("Unexpected error: %s", e)
        LOG.debug("%s", traceback.format_exc())
        with open(log_path, "a", encoding="utf-8") as f:
            f.write("\n" + traceback.format_exc())
        LOG.error("Full traceback at: %s", log_path)
        return 1


if __name__ == "__main__":
    sys.exit(main())
