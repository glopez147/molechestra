"""Environment fingerprint: WHAT exactly this was run with.

A reproducible paper needs three different things, and none replaces the
others:

1. **The versions of the binaries that were really used.** Listing the conda
   environment is not enough: on the GPU station `pmemd.cuda` comes from `~/amber26`
   (licensed Amber, compiled by hand) and NOT from the env, so `conda list`
   does not show it. That is why every tool is queried and **its path is
   recorded too**.
2. **The complete environment, to recreate it.** `conda env export` (readable)
   and `conda list --explicit` (exact, with the URL of every package).
3. **The version of molechestra itself.** The repo may live without git, so there
   may be no commit to cite: the sha256 of every source file and a combined
   digest are used instead, which serve the same purpose - two runs with the
   same digest ran the same code.

Everything goes to `environment/`, and it is what `molechestra bundle` packs later.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from .shell import copy_file

LOG = logging.getLogger("molechestra")

#: how long to wait for a binary to report its version before giving up on it
TIMEOUT = 30


@dataclass(frozen=True)
class Probe:
    """How to find out the version of a binary."""
    key: str
    argv: tuple[str, ...]
    pattern: str = ""          # regex with one group; otherwise the 1st line is used
    #: some programs print the version to stderr and/or exit with a code != 0
    accepts_error: bool = True


#: The tools that leave a mark on the result. tleap, antechamber and parmchk2
#: cannot report their version, so they are reported through AmberTools'
#: (cpptraj's), which comes from the same distribution.
PROBES: tuple[Probe, ...] = (
    Probe("cpptraj", ("cpptraj", "--version"), r"Version (\S+)"),
    Probe("pmemd.cuda", ("pmemd.cuda", "--version"), r"Version (\S+)"),
    Probe("pmemd", ("pmemd", "--version"), r"Version (\S+)"),
    Probe("sander", ("sander", "--version"), r"Version (\S+)"),
    Probe("parmed", ("parmed", "--version"), r"Version (\S+)"),
    Probe("MMPBSA.py", ("MMPBSA.py", "--version"), r"MMPBSA\.py (\S+)"),
    Probe("vina", ("vina", "--version"), r"AutoDock Vina (\S+)"),
    Probe("obabel", ("obabel", "-V"), r"Open Babel (\S+)"),
    Probe("pdb2pqr30", ("pdb2pqr30", "--version"), r"pdb2pqr (\S+)"),
    Probe("gmx", ("gmx", "--version"), r"GROMACS version:\s*(\S+)"),
)

#: Python modules whose version matters for the result
MODULES = ("rdkit", "numpy", "scipy", "parmed", "openmm", "matplotlib",
           "meeko", "vina", "gemmi", "propka", "pdbfixer", "openbabel")

#: binaries that come from AmberTools but cannot report their version
FROM_AMBERTOOLS = ("tleap", "antechamber", "parmchk2", "ante-MMPBSA.py",
                 "pdb4amber")


def _run(argv, timeout=TIMEOUT) -> str:
    try:
        r = subprocess.run(list(argv), capture_output=True, text=True,
                           timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return (r.stdout or "") + "\n" + (r.stderr or "")


def _path(binary: str) -> str | None:
    import shutil
    return shutil.which(binary)


def binary_versions() -> dict:
    """{key: {version, ruta}} for every tool found.

    The PATH is part of the data, not decoration: it is what shows that
    `pmemd.cuda` came from a separate installation and not from the conda
    env. (The keys stay as they are: versions.json is read back.)"""
    out: dict = {}
    for s in PROBES:
        path = _path(s.argv[0])
        if not path:
            continue
        output = _run(s.argv)
        version = ""
        if s.pattern:
            m = re.search(s.pattern, output)
            if m:
                version = m.group(1)
        if not version:
            version = next((ln.strip() for ln in output.splitlines()
                            if ln.strip()), "")[:120]
        out[s.key] = {"version": version or "desconocida", "ruta": path}

    # the AmberTools ones that do not report their version: record the path
    # and where the number comes from, so the field is not left blank with no
    # explanation.
    # F853: the number is CPPTRAJ'S and is labelled as cpptraj's. It used to
    # read `AmberTools {at}`, which turned cpptraj V7.6.2 into an "AmberTools
    # 7.6.2" that does not exist (that AmberTools is 26). `ruta` is what lets
    # anyone check whether the two really came from the same installation,
    # which on these machines is not a given.
    at = out.get("cpptraj", {}).get("version")
    for b in FROM_AMBERTOOLS:
        path = _path(b)
        if path:
            out[b] = {"version": f"cpptraj {at}" if at else "desconocida",
                      "ruta": path,
                      "nota": "reports no version of its own; the number is "
                              "cpptraj's, from the same AmberTools "
                              "distribution (compare 'ruta')"}
    return out


def module_versions() -> dict:
    """{module: version} of the Python packages that affect the result."""
    import importlib
    out: dict = {}
    for name in MODULES:
        try:
            mod = importlib.import_module(name)
        except Exception:  # noqa: BLE001, S112
            continue
        v = getattr(mod, "__version__", None)
        if v is None:
            try:
                from importlib.metadata import version as pkgver
                v = pkgver(name)
            except Exception:  # noqa: BLE001
                v = "desconocida"
        out[name] = str(v)
    return out


def code_fingerprint(root: Path) -> dict:
    """sha256 of every molechestra source file + a combined digest.

    The repo may live without git, so there may be no commit to cite. Two runs
    with the same `digest` ran exactly the same code, which is all that is
    asked of a version identifier."""
    root = Path(root)
    files: dict[str, str] = {}
    # "*/*.py": the subpackages (analisis/). Without it, changing the code of
    # 'analyze' did not change the fingerprint.
    patterns = ("*.py", "*/*.py", "templates/*.tmpl", "cofactors/**/*.json")
    for pattern in patterns:
        for f in sorted(root.glob(pattern)):
            if "__pycache__" in f.parts:
                continue
            h = hashlib.sha256(f.read_bytes()).hexdigest()
            files[str(f.relative_to(root)).replace("\\", "/")] = h
    combined = hashlib.sha256()
    for name in sorted(files):
        combined.update(name.encode())
        combined.update(files[name].encode())
    return {"digest": combined.hexdigest(), "n_archivos": len(files),
            "archivos": files}


def _conda_exe() -> str | None:
    return os.environ.get("CONDA_EXE") or _path("conda") or _path("mamba")


def export_conda(dest: Path) -> list[Path]:
    """`conda env export` (readable) and `conda list --explicit` (exact).

    Both: the first one is read and edited, the second one recreates the
    environment bit for bit with the URL of every package."""
    conda = _conda_exe()
    if not conda:
        LOG.warning("envinfo: conda executable not found; skipping the "
                    "environment export.")
        return []
    env = os.environ.get("CONDA_DEFAULT_ENV")
    base = ["-n", env] if env else []
    written = []
    for argv, name, what in (
            ([conda, "env", "export", "--no-builds"] + base,
             "environment-export.yml", "readable environment"),
            ([conda, "list", "--explicit"] + base,
             "conda-explicit.txt", "exact environment (URLs)")):
        output = _run(argv, timeout=180)
        if not output.strip() or "usage:" in output[:200].lower():
            LOG.warning("envinfo: '%s' returned nothing useful",
                        " ".join(argv[:3]))
            continue
        # conda writes warnings to stderr that pollute the yml
        clean = "\n".join(ln for ln in output.splitlines()
                          if not ln.startswith(("WARNING", "Warning")))
        dst = dest / name
        dst.write_text(clean.strip() + "\n", encoding="utf-8", newline="\n")
        written.append(dst)
        LOG.info("envinfo: %s -> %s", what, dst.name)
    return written


def apptainer_def(dest: Path, env_yml: Path | None) -> Path:
    """Container recipe.

    Licensed Amber can NOT go inside, and the file says so: it has a paid
    licence and redistributing it in an image is a violation. The container
    ships AmberTools (free) and everything else; `pmemd.cuda` is mounted from
    outside."""
    yml = env_yml.name if env_yml else "environment.yml"
    txt = f"""Bootstrap: docker
From: condaforge/miniforge3:latest

%files
    {yml} /opt/{yml}

%post
    # AmberTools, RDKit, Vina and the rest come from conda-forge/dacase.
    mamba env create -f /opt/{yml} -n molechestra
    echo "source activate molechestra" >> $SINGULARITY_ENVIRONMENT
    echo 'source $CONDA_PREFIX/amber.sh' >> $SINGULARITY_ENVIRONMENT
    mamba clean -a -y

%environment
    export LC_ALL=C

%runscript
    exec python -m molechestra "$@"

%labels
    Name molechestra
    Generated {datetime.now(timezone.utc).date().isoformat()}

%help
    Container for the molechestra pipeline.

        apptainer build molechestra.sif Apptainer.def
        apptainer run molechestra.sif doctor

    NOTE: the image ships AmberTools (free) but NOT licensed Amber, which means
    it does NOT ship pmemd.cuda: Amber has a paid licence and putting it in an
    image that is distributed would violate that licence. To run the MD on the
    GPU, mount the Amber installation from outside:

        apptainer run --nv -B /path/to/amber26:/opt/amber26 molechestra.sif run ...

    and, inside the container, 'source /opt/amber26/amber.sh'.

    The PREPARATION pipeline (s01..s11) and the analysis work entirely inside
    the image, without licensed Amber.
"""
    dst = dest / "Apptainer.def"
    dst.write_text(txt, encoding="utf-8", newline="\n")
    return dst


def _libc() -> str:
    """Version of the system libc, or 'desconocido'.

    F237: Vina docking is not portable between machines and the system libm
    is one of the two suspects. `platform.libc_ver()` opens the python
    executable to read its symbols and may fail (on Windows, with the Store
    python, it raises OSError): it must never bring a run down.
    """
    try:
        return " ".join(platform.libc_ver()).strip() or "desconocido"
    except (OSError, ValueError):   # noqa: BLE001 - informational, not critical
        return "desconocido"


def fingerprint(package_root: Path) -> dict:
    """The complete dictionary that goes to environment/versions.json.

    The keys stay in Spanish: versions.json is read back (assembly.py,
    methods.py, bundles that already exist)."""
    from . import __version__
    return {
        "generado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mdprep": {"version": __version__,
                   "codigo": code_fingerprint(package_root)},
        "python": {"version": sys.version.split()[0],
                   "ejecutable": sys.executable,
                   "implementacion": platform.python_implementation()},
        "sistema": {"plataforma": platform.platform(),
                    "maquina": platform.machine(),
                    "nodo": platform.node(),
                    "procesador": platform.processor() or "desconocido",
                    # F237: Vina docking is not portable between machines and
                    # the system libm is one of the two suspects (the other is
                    # the CPU, already recorded in 'procesador'). Without this
                    # the bundle cannot tell them apart.
                    "libc": _libc()},
        "conda": {"env": os.environ.get("CONDA_DEFAULT_ENV"),
                  "prefix": os.environ.get("CONDA_PREFIX"),
                  "amberhome": os.environ.get("AMBERHOME")},
        "binarios": binary_versions(),
        "modulos": module_versions(),
        "gpu": _gpu(),
    }


def _gpu() -> dict:
    """GPU model and driver: the performance and even the stability of
    pmemd.cuda depend on them, and a paper declares them."""
    output = _run(["nvidia-smi",
                   "--query-gpu=name,memory.total,driver_version",
                   "--format=csv,noheader"], timeout=20)
    line = next((ln.strip() for ln in output.splitlines() if ln.strip()), "")
    if not line or "," not in line:
        return {}
    parts = [p.strip() for p in line.split(",")]
    return {"modelo": parts[0],
            "memoria": parts[1] if len(parts) > 1 else "",
            "driver": parts[2] if len(parts) > 2 else ""}


# --------------------------------------------------------------------------- #
# Subcommand                                                                  #
# --------------------------------------------------------------------------- #
def env_cmd(ctx) -> None:
    from .paths import subdir
    dest = subdir(ctx.work, getattr(ctx.args, "env_dir", None), "environment")
    dest.mkdir(parents=True, exist_ok=True)

    LOG.info("env: taking the environment fingerprint -> %s", dest)
    data = fingerprint(Path(__file__).parent)
    written = [dest / "versions.json"]
    (dest / "versions.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    for key, v in sorted(data["binarios"].items()):
        LOG.info("env: %-14s %-22s %s", key, v["version"], v["ruta"])
    LOG.info("env: %d Python module(s): %s", len(data["modulos"]),
             ", ".join(f"{k} {v}" for k, v in sorted(data["modulos"].items())))
    code = data["mdprep"]["codigo"]
    LOG.info("env: molechestra %s, %d source files, digest %s",
             data["mdprep"]["version"], code["n_archivos"],
             code["digest"][:16])
    if data["gpu"]:
        LOG.info("env: GPU %s (%s, driver %s)", data["gpu"]["modelo"],
                 data["gpu"].get("memoria"), data["gpu"].get("driver"))

    if not getattr(ctx.args, "no_conda_export", False):
        written += export_conda(dest)

    repo_root = Path(__file__).parent.parent
    env_yml = repo_root / "environment.yml"
    if env_yml.exists():
        copy_file(env_yml, dest / env_yml.name, metadata=True)
        written.append(dest / env_yml.name)
    written.append(apptainer_def(dest, env_yml if env_yml.exists() else None))

    ctx.state.record("env", outputs=written,
                     extra={"digest_codigo": code["digest"],
                            "mdprep": data["mdprep"]["version"]})
    LOG.info("env: done, %d file(s). The code digest stands in for a commit: "
             "two runs with the same digest ran the same program.",
             len(written))
