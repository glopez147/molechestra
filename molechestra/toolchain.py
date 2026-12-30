"""toolchain.py - the SINGLE inventory of molechestra's external tools.

One source of truth for:
  * what installs on its own (conda/mamba, no registration) -> `molechestra install`;
  * what has to be downloaded BY HAND because of a licence/institutional
    registration, where from, and WHERE to put it so that molechestra finds it ->
    the MANUAL section of the installer and of `molechestra doctor`;
  * which binary/module each stage checks -> preflight.py;
  * environment.yml (generated from here when the repo does not ship it).

Imports nothing heavy: stdlib only. `molechestra install` and `molechestra doctor` must
be able to run BEFORE the environment exists.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .paths import getenv

ENV_NAME = "molechestra"

#: SEPARATE environment for Psi4 (RESP HF/6-31G(d) charges, the default since
#: 2026-09-28). Psi4 is published for another Python version and drags its own
#: numpy: it cannot share an env with the docking stack, so it lives on its own
#: and molechestra talks to it through JSON (see resp.py). Free (LGPL-3.0), from
#: conda-forge, no registration.
QM_ENV_NAME = "molechestra-qm"
QM_SPECS = ("psi4",)


# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Tool:
    key: str                       # short identifier
    label: str                     # human-readable name
    what: str                      # what the pipeline uses it for
    conda: str | None = None       # conda spec ('vina=1.2.7'); None = not installable
    channel: str = "conda-forge"
    binary: str | None = None      # binary that must end up in the PATH
    module: str | None = None      # importable python module
    stages: tuple[str, ...] = ()   # stages that need it
    optional: bool = False         # the main pipeline works without it
    manual: bool = False           # needs a manual download/registration
    reason: str = ""               # why it is manual
    url: str = ""                  # where it is downloaded from
    where: str = ""                # WHERE to put it so that molechestra sees it
    extra_bins: tuple[str, ...] = field(default_factory=tuple)
    # F293: variable that may name the binary (or its folder) instead of the
    # PATH, read by the stage itself: doctor has to look at it too
    env_var: str | None = None

    # ---- detection ---- #
    def _from_env(self) -> str | None:
        if not (self.env_var and self.binary):
            return None
        raw = getenv(self.env_var)
        if not raw:
            return None
        p = Path(raw).expanduser()
        for c in (p, p / self.binary):
            if c.is_file():
                return str(c)
        return None

    def found(self) -> bool:
        if self.binary and self._from_env():
            return True
        if self.binary and shutil.which(self.binary) is None:
            return False
        if self.module and not _has_module(self.module):
            return False
        for b in self.extra_bins:
            if shutil.which(b) is None:
                return False
        return bool(self.binary or self.module or self.extra_bins)

    def location(self) -> str:
        if self.binary:
            return self._from_env() or shutil.which(self.binary) or "-"
        if self.module:
            return _module_path(self.module) or "-"
        return "-"


def _has_module(name: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _module_path(name: str) -> str | None:
    import importlib.util
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    return getattr(spec, "origin", None) if spec else None


# --------------------------------------------------------------------------- #
# 1) What installs ON ITS OWN (conda/mamba, no registration)                  #
# --------------------------------------------------------------------------- #
AUTO: tuple[Tool, ...] = (
    Tool("gemmi", "gemmi", "CIF->PDB and column normalisation",
         conda="gemmi", binary="gemmi", stages=("separate",)),
    Tool("pdb2pqr", "pdb2pqr + PROPKA", "protonation at a given pH and residue pKa",
         conda="pdb2pqr=3.6.1", binary="pdb2pqr30", stages=("protonate",)),
    Tool("propka", "propka", "pKa (pdb2pqr dependency)",
         conda="propka", module="propka", stages=("protonate",)),
    Tool("rdkit", "RDKit", "SMILES->3D, substructure matching, InChIKey",
         conda="rdkit", module="rdkit",
         stages=("ligprep", "param", "placepose")),
    Tool("meeko", "Meeko", "SDF->PDBQT and pose reconstruction",
         conda="meeko=0.7.1", binary="mk_prepare_ligand.py",
         stages=("ligprep", "placepose")),
    Tool("vina", "AutoDock Vina", "docking (python API)",
         conda="vina=1.2.7", module="vina", stages=("dock",)),
    Tool("openbabel", "Open Babel", "cofactor protonation and receptor PDBQT",
         conda="openbabel", binary="obabel", stages=("recprep",)),
    Tool("fpocket", "fpocket", "cavity detection (active site without a cofactor)",
         conda="fpocket", channel="conda-forge", binary="fpocket",
         stages=("separate", "pockets")),
    Tool("ambertools", "AmberTools 26",
         "antechamber/parmchk2/tleap/parmed/cpptraj/sander",
         conda="ambertools-dac=26", channel="dacase", binary="tleap",
         extra_bins=("antechamber", "parmchk2", "parmed", "cpptraj"),
         stages=("param", "tleap", "validate", "run")),
    # It ships INSIDE ambertools, but is declared separately because only
    # --membrane needs it: without the flag it is not required, and if it is
    # missing the message should name the membrane, not "AmberTools".
    Tool("packmol-memgen", "PACKMOL-Memgen",
         "packs the lipid bilayer around the complex (--membrane)",
         conda="ambertools-dac=26", channel="dacase",
         binary="packmol-memgen", extra_bins=("packmol",),
         stages=("tleap",), optional=True),
    # F652: PPM 3.0, built by AmberTools 26 next to packmol-memgen; only
    # --membrane-orient ppm3 needs it
    Tool("immers", "PPM 3.0 (immers)",
         "orients the protein in the membrane (--membrane-orient ppm3)",
         conda="ambertools-dac=26", channel="dacase",
         binary="immers", stages=("tleap",), optional=True),
    Tool("numpy", "NumPy", "Kabsch and coordinate arithmetic",
         conda="numpy", module="numpy", stages=("placepose",)),
    Tool("pdbfixer", "PDBFixer", "models missing loops (--on-gaps model)",
         conda="pdbfixer", module="pdbfixer", stages=("separate",),
         optional=True),
    Tool("matplotlib", "matplotlib",
         "figures of the 'analyze' HTML report (without it the report is "
         "still written, but with tables only)",
         conda="matplotlib", module="matplotlib", stages=("analyze",),
         optional=True),
    Tool("reduce", "reduce", "fallback H placement if pdb4amber asks for it",
         conda="reduce", binary="reduce", optional=True),
    Tool("pyyaml", "PyYAML", "--config .yaml (optional)",
         conda="pyyaml", module="yaml", optional=True),
)


# --------------------------------------------------------------------------- #
# 2) What has to be downloaded BY HAND (licence / institutional registration) #
# --------------------------------------------------------------------------- #
# 'where' is written in the imperative: it is the exact instruction printed.
MANUAL: tuple[Tool, ...] = (
    Tool(
        "amber", "Amber (pmemd / pmemd.cuda)",
        "production MD on the GPU (preparation does NOT need it)",
        binary="pmemd.cuda", stages=("run",), manual=True, optional=True,
        reason="Amber is licensed (paid academic licence): you have to "
               "register and accept the agreement before downloading. "
               "AmberTools (free, already installed) ships 'sander' but NOT "
               "'pmemd.cuda'.",
        url="https://ambermd.org/GetAmber.php  (licence form)",
        where="Install it wherever you like (e.g. $HOME/amber24) and add to\n"
              "      your ~/.bashrc:   source $HOME/amber24/amber.sh\n"
              "      molechestra detects it through 'pmemd.cuda' in the PATH. In "
              "the meantime use\n"
              "      'molechestra run --engine sander' (CPU, already installed).",
    ),
    Tool(
        "vina_gpu", "AutoDock-Vina-GPU 2.1",
        "GPU docking (--dock-engine vina-gpu; the default vina-cpu does NOT "
        "need it)",
        binary="AutoDock-Vina-GPU-2-1", stages=("dock",), manual=True,
        optional=True, env_var="MOLECHESTRA_VINA_GPU",
        reason="it is free (Apache-2.0) and needs no registration, but there "
               "is NO conda package or pip wheel: it has to be compiled against "
               "boost 1.77 and the OpenCL of the GPU driver. That is why "
               "'molechestra install' cannot install it.",
        url="https://github.com/DeltaGroupNJUPT/Vina-GPU-2.1",
        where="Build it in AutoDock-Vina-GPU-2.1/ after setting BOOST_LIB_PATH,\n"
              "      OPENCL_LIB_PATH and GPU_PLATFORM in its Makefile:\n"
              "        make clean && make source   # the 1st time: leaves the "
              "Kernel*_Opt.bin\n"
              "        make clean && make          # fast build, reuses them\n"
              "      Then:  export MOLECHESTRA_VINA_GPU=<dir>/"
              "AutoDock-Vina-GPU-2-1\n"
              "      (or pass --vina-gpu-bin, or put the binary in the PATH).\n"
              "      Without it, docking still runs on the CPU "
              "(--dock-engine vina-cpu, the default).",
    ),
    # Gaussian is no longer listed: RESP HF/6-31G(d) charges are computed by
    # Psi4 (free, env 'molechestra-qm', created by 'molechestra install').
)


# --------------------------------------------------------------------------- #
# 3) DATA that has to be downloaded by hand (not programs)                    #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DataDep:
    key: str
    label: str
    what: str
    files: tuple[str, ...]
    url: str
    where: str
    reason: str = ""


# Since 2026-09-11 there are NO data dependencies to download by hand: the
# published parameters of Ryde (and those of Walker, Suhnel and Stuchebrukhov)
# ship inside the package, in molechestra/cofactors/published/, and are used with
# '--cofactor nadph-ryde'. See cofactors/published/README.md for provenance
# and citations.
DATA: tuple[DataDep, ...] = ()


# --------------------------------------------------------------------------- #
# Queries                                                                     #
# --------------------------------------------------------------------------- #
ALL_TOOLS: tuple[Tool, ...] = AUTO + MANUAL


def by_key(key: str) -> Tool | None:
    return next((t for t in ALL_TOOLS if t.key == key), None)


def hint(name: str) -> str:
    """'How do I get this' message for a given binary or module."""
    for t in ALL_TOOLS:
        names = {t.binary, t.module, *t.extra_bins} - {None}
        if name in names:
            if t.manual:
                return (f"{t.label}: MANUAL download (needs registration/"
                        f"a licence). {t.url}  |  'molechestra install' explains it")
            return (f"conda install -n {ENV_NAME} -c {t.channel} {t.conda}"
                    f"   (or simply: molechestra install)")
    return f"install it in the '{ENV_NAME}' env (see: molechestra install)"


def missing_auto(include_optional: bool = False) -> list[Tool]:
    return [t for t in AUTO
            if (include_optional or not t.optional) and not t.found()]


def conda_specs(tools=None) -> list[tuple[str, str]]:
    """[(channel, spec)] for the given tools (default: every AUTO tool)."""
    return [(t.channel, t.conda) for t in (tools or AUTO) if t.conda]


def env_yaml_text() -> str:
    """environment.yml generated from the inventory (fallback when the repo
    does not ship it, e.g. molechestra installed with pip)."""
    lines = [
        "# environment.yml GENERATED by molechestra.toolchain (single source of truth).",
        f"name: {ENV_NAME}",
        "channels:",
        "  - conda-forge",
        "  - bioconda",
        "  - dacase",
        "dependencies:",
        "  - python>=3.10",
    ]
    for t in AUTO:
        if not t.conda:
            continue
        spec = f"{t.channel}::{t.conda}" if t.channel != "conda-forge" else t.conda
        lines.append(f"  - {spec}    # {t.what}")
    lines += ["  - pip"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Status report (used by `molechestra doctor` and at the end of `molechestra install`)  #
# --------------------------------------------------------------------------- #
_OK, _NO, _OPT = "[ok]     ", "[MISSING]", "[opt]    "


def status_lines(params_dir: Path | None = None) -> tuple[list[str], bool]:
    """Return (report lines, all_mandatory_ok)."""
    out: list[str] = []
    env = os.environ.get("CONDA_DEFAULT_ENV") or "(none)"
    out.append(f"Active conda env     : {env}"
               + ("" if env == ENV_NAME else f"   <- expected '{ENV_NAME}'"))
    out.append(f"AMBERHOME            : "
               f"{os.environ.get('AMBERHOME') or '(not set)'}"
               + ("" if os.environ.get("AMBERHOME")
                  else "   <- source $CONDA_PREFIX/amber.sh"))
    out.append("")
    out.append("Automatic (installed by 'molechestra install'):")
    ok_all = True
    for t in AUTO:
        found = t.found()
        if not found and not t.optional:
            ok_all = False
        mark = _OK if found else (_OPT if t.optional else _NO)
        detail = t.location() if found else hint(t.binary or t.module or t.key)
        out.append(f"  {mark} {t.label:<26} {detail}")
    out.append("")
    out.append("Manual (licence / institutional registration):")
    for t in MANUAL:
        mark = _OK if t.found() else _OPT
        detail = t.location() if t.found() else "not installed (optional)"
        out.append(f"  {mark} {t.label:<26} {detail}")
    if DATA:
        out.append("")
        out.append("Data/parameters to download by hand:")
        for d in DATA:
            for fname in d.files:
                found_at = _find_data_file(fname, params_dir)
                mark = _OK if (found_at
                               and "PLACEHOLDER" not in found_at) else _OPT
                out.append(f"  {mark} {fname:<26} "
                           f"{found_at or 'not found'}")

    out.append("")
    out.append("PUBLISHED cofactor parameters included "
               "(nothing to download):")
    try:
        from .paramcache import published_packages
        pks = published_packages()
    except Exception:                          # pragma: no cover - defensive  # noqa: BLE001
        pks = []
    if not pks:
        out.append("  (none; molechestra/cofactors/published/ is missing)")
    for p in pks:
        if not p.get("usable", True):
            tag = "(not usable as is)"
        elif p.get("recommended"):
            tag = "RECOMMENDED"
        else:
            tag = ""
        out.append(f"  {_OK} --cofactor {p['name']:<20} "
                   f"{p.get('description', '')} {tag}")
    if pks:
        out.append("  Provenance and citations: molechestra/cofactors/published/README.md")
    return out, ok_all


def _find_data_file(fname: str, params_dir: Path | None) -> str | None:
    """Look for a parameter file and flag it if it is still a placeholder."""
    candidates = []
    if params_dir:
        candidates += [Path(params_dir) / fname,
                       Path(params_dir) / "cofactors" / fname]
    candidates.append(Path(__file__).parent / "cofactors" / fname)
    for c in candidates:
        if c.exists() and c.stat().st_size > 0:
            try:
                head = c.read_text(encoding="utf-8", errors="replace")[:4000]
            except OSError:
                head = ""
            if "PLACEHOLDER" in head.upper():
                return f"{c}   <- PLACEHOLDER: replace it with the real file"
            return str(c)
    return None


def manual_block(params_dir: Path | None = None) -> list[str]:
    """The block printed at the end of `molechestra install`: what is still to be
    downloaded by hand, why, where from and WHERE to put it."""
    out: list[str] = []
    out.append("=" * 78)
    out.append("MANUAL DOWNLOAD: what molechestra CANNOT install for you")
    out.append("=" * 78)
    out.append("These programs require registration or a licence "
               "(institutional or commercial),")
    out.append("so they have to be downloaded by hand. None of them is needed "
               "to PREPARE")
    out.append("systems: the s01..s11 pipeline runs in full with the automatic "
               "part alone.")
    for t in MANUAL:
        out.append("")
        out.append(f"-- {t.label} " + "-" * max(4, 60 - len(t.label)))
        out.append(f"   Purpose  : {t.what}")
        out.append("   Status   : " + (f"ALREADY INSTALLED ({t.location()})"
                                       if t.found() else "NOT installed"))
        if t.found():
            continue
        out.append(f"   Why manual: {t.reason}")
        out.append(f"   Download : {t.url}")
        out.append(f"   Install  : {t.where}")
    for d in DATA:
        missing = [f for f in d.files if not _ok_data(f, params_dir)]
        out.append("")
        out.append(f"-- {d.label} " + "-" * max(4, 60 - len(d.label)))
        out.append(f"   Purpose  : {d.what}")
        out.append("   Status   : " + ("complete" if not missing
                                       else "missing/placeholder -> "
                                            + ", ".join(missing)))
        if not missing:
            continue
        if d.reason:
            out.append(f"   Why manual: {d.reason}")
        out.append(f"   Download : {d.url}")
        out.append(f"   Install  : {d.where}")
    out.append("")
    out.append("=" * 78)
    return out


def _ok_data(fname: str, params_dir: Path | None) -> bool:
    found = _find_data_file(fname, params_dir)
    return bool(found) and "PLACEHOLDER" not in found
