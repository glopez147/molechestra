"""preflight.py - checks made BEFORE touching anything, per subcommand.

It checks (spec §12 + requirement 1 of the PROMPT):
  * that the CLI runs inside the right conda env (or that the binaries are in
    the PATH);
  * that the external binaries the stage needs exist;
  * that, for AmberTools stages, AMBERHOME can be set (source amber.sh);
  * that the input files of that stage exist.

If something is missing it raises PreflightError with a clear message (what is
missing and how to install/generate it) BEFORE running any tool.

Target platform: native Ubuntu (or WSL2) with the 'molechestra' conda env active.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

from . import toolchain
from .errors import PreflightError

LOG = logging.getLogger("molechestra")

EXPECTED_ENV = toolchain.ENV_NAME

# External binaries per stage (python modules -RDKit, vina, gemmi- are checked
# separately with check_module).
STAGE_BINARIES: dict[str, list[str]] = {
    "pockets":   ["fpocket"],
    "separate":  ["gemmi"],
    "protonate": ["pdb2pqr30"],
    "ligprep":   ["mk_prepare_ligand.py"],
    "recprep":   ["obabel"],
    "dock":      [],                       # uses the vina python API
    "param":     ["antechamber", "parmchk2", "tleap"],
    "placepose": [],
    "assemble":  [],
    "tleap":     ["tleap"],
    "validate":  ["parmed", "cpptraj"],
    "md-inputs": [],
    "run":       [],                       # the engine is checked separately
    "analyze":   ["cpptraj"],
}

STAGE_MODULES: dict[str, list[str]] = {
    "ligprep":   ["rdkit"],
    "dock":      ["vina"],
    "param":     ["rdkit"],
    "placepose": ["rdkit", "numpy"],
}

# stages that use AmberTools -> they need AMBERHOME (source amber.sh)
AMBER_STAGES = {"param", "tleap", "validate", "run", "analyze"}

# how to install/get each binary/module: answered by the single inventory
# (toolchain.py), which is also what `molechestra install` installs.
INSTALL_HINT = toolchain.hint


# --------------------------------------------------------------------------- #
def check_env(strict: bool = False) -> None:
    """Check that a conda env is active (CONDA_PREFIX) and warn if it is not
    'molechestra'. With strict=True it is an error; by default it is a warning (the
    user may have renamed the env or have the binaries in the PATH)."""
    prefix = os.environ.get("CONDA_PREFIX")
    name = os.environ.get("CONDA_DEFAULT_ENV")
    if not prefix:
        msg = ("No conda environment is active (CONDA_PREFIX is not set).\n"
               "  Create/activate the single env with the whole stack:\n"
               "    conda env create -f environment.yml   # creates 'molechestra'\n"
               "    conda activate molechestra\n"
               "    source $CONDA_PREFIX/amber.sh          # sets AMBERHOME")
        if strict:
            raise PreflightError(msg)
        LOG.warning("Preflight: %s", msg)
        return
    if name and name != EXPECTED_ENV:
        LOG.warning(
            "Preflight: the active conda env is '%s' (expected '%s'); "
            "carrying on because the binaries may be in the PATH.",
            name, EXPECTED_ENV)


def check_amber() -> None:
    """Check that AMBERHOME is set or that amber.sh can be sourced."""
    if os.environ.get("AMBERHOME"):
        LOG.debug("Preflight: AMBERHOME=%s", os.environ["AMBERHOME"])
        return
    prefix = os.environ.get("CONDA_PREFIX")
    amber_sh = Path(prefix) / "amber.sh" if prefix else None
    if amber_sh and amber_sh.exists():
        LOG.debug("Preflight: AMBERHOME not set, but %s exists; run_script "
                  "will source it for the AmberTools stages.", amber_sh)
        return
    raise PreflightError(
        "AmberTools needs AMBERHOME, but it is not set and "
        "$CONDA_PREFIX/amber.sh was not found.\n"
        "  Activate the env and run:\n"
        "    conda activate molechestra\n"
        "    source $CONDA_PREFIX/amber.sh\n"
        "  or install AmberTools 26:\n"
        "    conda install -c dacase ambertools-dac=26")


def check_binaries(binaries: list[str]) -> None:
    missing = [b for b in binaries if shutil.which(b) is None]
    if missing:
        lines = [f"  - {b}: {INSTALL_HINT(b)}" for b in missing]
        raise PreflightError(
            "Binaries needed by this stage are missing (not in the PATH):\n"
            + "\n".join(lines)
            + "\n  Activate the env:  conda activate molechestra"
            + "\n  Install it all:    molechestra install"
            + "\n  Diagnosis:         molechestra doctor")


def check_modules(modules: list[str]) -> None:
    import importlib.util
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if missing:
        lines = [f"  - {m}: {INSTALL_HINT(m)}" for m in missing]
        raise PreflightError(
            "Python modules needed by this stage are missing:\n"
            + "\n".join(lines)
            + "\n  Install it all:  molechestra install")


def has_content(path) -> bool:
    """Does it exist and is it non-empty? The single criterion for "the tool
    produced it": tleap exits with 0 and leaves a 0-byte prmtop when it cannot
    save it, and obabel exits with 0 even when it converts nothing (F103)."""
    p = Path(path)
    return p.exists() and p.stat().st_size > 0


def check_files(required: list[tuple[Path, str]]) -> None:
    """required: list of (path, description). Fails if any is missing/empty."""
    missing = []
    for path, desc in required:
        p = Path(path)
        if not has_content(p):
            missing.append(f"  - {p}  ({desc})")
    if missing:
        raise PreflightError(
            "Input files required by this stage are missing:\n"
            + "\n".join(missing)
            + "\n  Run the previous stage or enter at the right point "
              "(see README: minimum preconditions per stage).")


def needs_fpocket(args) -> bool:
    """'separate' needs fpocket only if the centre comes from a cavity:
    an explicit --center-on pocket, or apo mode with no other centring
    criterion."""
    if args is None:
        return False
    from .context import is_apo
    mode = getattr(args, "center_on", None)
    if mode == "pocket":
        return True
    if getattr(args, "no_ligand", False):
        return False          # no ligand, no box to centre (F165)
    if mode is None and getattr(args, "lig_in_str", None):
        return False          # F840: the site is the ligand of the structure
    return mode is None and is_apo(args)


def for_stage(stage: str, strict_env: bool = False, args=None) -> None:
    """Generic preflight of a stage: env + binaries + modules + AMBERHOME.
    The input files are checked by each stage module (it knows their paths).
    `args` allows checks that depend on the options (e.g. fpocket only if the
    box centre comes from a cavity)."""
    check_env(strict=strict_env)
    binaries = list(STAGE_BINARIES.get(stage, []))
    if stage == "ligprep" and getattr(args, "lig_in_str", None):
        # F840: meeko only writes the docking PDBQT, and there is no docking
        binaries.remove("mk_prepare_ligand.py")
    if stage == "separate" and needs_fpocket(args):
        binaries.append("fpocket")
    if stage == "tleap" and getattr(args, "hmr", False):
        binaries.append("cpptraj")     # --hmr repartitions the masses with cpptraj
    if stage == "tleap" and getattr(args, "membrane", None):
        # packmol is called by packmol-memgen; both have to be there
        binaries += ["packmol-memgen", "packmol"]
    check_binaries(binaries)
    if stage == "tleap" and getattr(args, "membrane", None):
        # a misspelt lipid name has to stop HERE, not after MEMEMBED has
        # oriented the protein and packmol has packed half a bilayer: that
        # part takes minutes
        from . import membrane
        membrane.check_options(args)
        # F760: PPM3 orients by default (F745); its binary is checked here,
        # before minutes of packing, not when the stage reaches it
        from . import membrane_orient
        membrane_orient.check_ppm3_available(args)
        # F499: the same reader as the stage (ratio OR count); with only the
        # ratio, --membrane-count of 2+ lipids aborted here as "no ratio"
        comp = membrane.composition_from_args(args)
        charges = membrane.available_charges()
        membrane.validate(comp, charges)
        warning = membrane.counterion_warning(
            comp, charges, water=getattr(args, "water", None))
        if warning:
            LOG.warning("tleap: %s", warning)
    modules = list(STAGE_MODULES.get(stage, []))
    from . import dockengines
    if stage == "dock" and not dockengines.engine(
            getattr(args, "dock_engine", None)).python_api:
        # the GPU engine does not need the vina python module: it docks with a
        # binary. THAT one is checked instead, along with its kernels
        # (dockengines.py).
        modules = [m for m in modules if m != "vina"]
        binary = dockengines.find_gpu_binary(
            getattr(args, "vina_gpu_bin", None))
        dockengines.gpu_kernel_dir(binary)
        # F231: the file existing is not enough. If the binary cannot load its
        # libraries the loader kills it with 127, and that reason has to be
        # given here, before preparing receptor and ligand, not three runs
        # later.
        dockengines.check_gpu_runnable(binary)
    check_modules(modules)
    if stage in AMBER_STAGES:
        check_amber()
    LOG.debug("Preflight OK for stage '%s'", stage)
