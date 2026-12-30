"""install.py - the 'install' and 'doctor' subcommands.

`molechestra install`:
  1. finds mamba/conda (or explains how to install Miniforge);
  2. creates/updates the 'molechestra' env with EVERYTHING that installs on its own
     (no registration): gemmi, pdb2pqr, RDKit, Meeko, Vina, Open Babel,
     **fpocket**, AmberTools 26, NumPy...;
  3. installs the molechestra package itself into that env;
  4. prints to the terminal, clearly separated, WHAT has to be downloaded BY
     HAND (licensed Amber, NADPH parameters), WHY, WHERE FROM and **WHERE to
     put it** so that molechestra finds it.

`molechestra doctor`: the diagnosis only (installs nothing). Exits with code 2 if
something mandatory is missing, 0 if the preparation pipeline is complete.

The whole inventory lives in toolchain.py (single source of truth).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import toolchain as tc
from .errors import PreflightError, StageError
from .shell import run

LOG = logging.getLogger("molechestra")

MINIFORGE_HELP = """\
Neither 'mamba' nor 'conda' was found in the PATH.

  Install Miniforge (conda + mamba, free, NO registration):

    wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash Miniforge3-Linux-x86_64.sh -b -p "$HOME/miniforge3"
    "$HOME/miniforge3/bin/conda" init bash
    exec bash

  and run again:  molechestra install
"""


# --------------------------------------------------------------------------- #
def _find_manager(preferred: str | None = None) -> str:
    """Return the package manager to use: mamba > conda > micromamba."""
    if preferred:
        if shutil.which(preferred) is None:
            raise PreflightError(
                f"--conda '{preferred}' is not in the PATH.")
        return preferred
    for cand in ("mamba", "conda", "micromamba"):
        if shutil.which(cand):
            return cand
    raise PreflightError(MINIFORGE_HELP)


def _env_exists(manager: str, env: str) -> bool:
    """True if the env already exists (conda is asked, not the PATH)."""
    try:
        out = subprocess.run([manager, "env", "list", "--json"],
                             capture_output=True, text=True, timeout=180, check=False)
        if out.returncode == 0:
            envs = json.loads(out.stdout or "{}").get("envs", [])
            return any(Path(e).name == env for e in envs)
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        LOG.debug("install: could not list envs (%s); assuming it does not "
                  "exist", e)
    return False


def _env_file() -> tuple[Path, bool]:
    """Path to the repo's environment.yml; if it is not there (molechestra installed
    with pip), write a temporary one from the inventory. Return
    (path, is_temporary)."""
    here = Path(__file__).resolve().parent
    for cand in (here.parent / "environment.yml", Path("environment.yml")):
        if cand.exists():
            return cand, False
    tmp = Path(tempfile.gettempdir()) / "molechestra_environment.yml"
    tmp.write_text(tc.env_yaml_text(), encoding="utf-8")
    LOG.info("install: environment.yml not found; writing one from the "
             "inventory -> %s", tmp)
    return tmp, True


def _repo_root() -> Path | None:
    """Repo root if molechestra runs from the source tree (pip install -e .)."""
    root = Path(__file__).resolve().parent.parent
    return root if (root / "pyproject.toml").exists() else None


def _confirm(plan: list[list[str]], yes: bool) -> bool:
    print("\nThese commands will be run:")
    for cmd in plan:
        print("    " + " ".join(cmd))
    if yes:
        return True
    if not sys.stdin.isatty():
        print("\n(non-interactive: use --yes to run them)")
        return False
    try:
        ans = input("\nContinue? [y/N]: ").strip().lower()
    except EOFError:
        return False
    return ans in ("s", "si", "sí", "y", "yes")


# --------------------------------------------------------------------------- #
def install(ctx) -> None:
    """Install automatically everything that needs no registration and explain
    the rest. Idempotent: it can be run as many times as needed."""
    a = ctx.args
    env = getattr(a, "env_name", None) or tc.ENV_NAME
    dry = bool(getattr(a, "dry_run", False))
    yes = bool(getattr(a, "yes", False))

    if getattr(a, "check", False):
        doctor(ctx)
        return

    manager = _find_manager(getattr(a, "conda", None))
    LOG.info("install: package manager = %s", manager)

    exists = _env_exists(manager, env)
    plan: list[list[str]] = []

    if not exists:
        env_yml, _tmp = _env_file()
        LOG.info("install: env '%s' does not exist -> creating it from %s",
                 env, env_yml)
        # no -y: old versions of 'conda env create' reject it (and it asks
        # nothing when the env does not exist, which is this case)
        plan.append([manager, "env", "create", "-n", env, "-f", str(env_yml)])
    else:
        LOG.info("install: env '%s' already exists -> adding whatever is "
                 "missing", env)
        specs = tc.conda_specs()
        channels: list[str] = []
        for ch, _spec in specs:
            if ch not in channels:
                channels.append(ch)
        cmd = [manager, "install", "-n", env, "-y"]
        for ch in channels:
            cmd += ["-c", ch]
        # specs from a non-default channel are requested as channel::package
        for ch, spec in specs:
            cmd.append(spec if ch == "conda-forge" else f"{ch}::{spec}")
        plan.append(cmd)

    # the separate env with Psi4 (RESP charges, the default). If it fails
    # nothing is lost: param falls back to AM1-BCC and warns.
    qm_cmd = None
    if not getattr(a, "no_qm", False) and not _env_exists(manager,
                                                           tc.QM_ENV_NAME):
        qm_cmd = [manager, "create", "-y", "-n", tc.QM_ENV_NAME,
                  "-c", "conda-forge", *tc.QM_SPECS]
        plan.append(qm_cmd)

    # install molechestra itself inside the env
    root = _repo_root()
    if root:
        plan.append([manager, "run", "-n", env, "pip", "install", "-e",
                     str(root)])
    else:
        LOG.warning("install: repo not found (no pyproject.toml); skipping "
                    "the editable install of molechestra into the env.")

    if dry:
        print("\n[--dry-run] commands that would be run:")
        for cmd in plan:
            print("    " + " ".join(cmd))
        _print_report(env, manager, ran=False)
        return

    if not _confirm(plan, yes):
        LOG.warning("install: cancelled by the user. Nothing was installed.")
        _print_manual(env, manager)
        return

    for cmd in plan:
        LOG.info("install: %s", " ".join(cmd))
        try:
            run(cmd, stage="install", tag=manager)
        except StageError as e:
            if cmd is qm_cmd:
                LOG.warning(
                    "install: could not create '%s' (Psi4): %s\n  molechestra still "
                    "works, with AM1-BCC charges instead of RESP. Retry it by "
                    "hand:  %s", tc.QM_ENV_NAME, e, " ".join(cmd))
                continue
            raise StageError(
                f"{e}\n"
                "  [install] Suggestions:\n"
                "    * if the conda solver gets stuck, install mamba and retry:"
                "  conda install -n base -c conda-forge mamba\n"
                "    * if 'ambertools-dac=26' fails, check the dacase channel:"
                "  conda search -c dacase ambertools-dac\n"
                f"    * you can retry only what was missing:  molechestra install "
                f"--env-name {env}") from e

    LOG.info("install: automatic installation finished.")
    _print_report(env, manager, ran=True)


# --------------------------------------------------------------------------- #
def _print_report(env: str, manager: str, ran: bool) -> None:
    """Diagnosis INSIDE the target env (when possible) + the manual block."""
    print()
    lines = _doctor_in_env(env, manager)
    if lines is None:
        lines, _ok = tc.status_lines(_params_dir_safe())
        print("(diagnosis of the CURRENT environment; to see the target env's:"
              f"  conda activate {env} && molechestra doctor)")
    print("\n".join(lines))
    print()
    if ran:
        print(f"To use it:\n    conda activate {env}\n"
              "    source $CONDA_PREFIX/amber.sh     # sets AMBERHOME\n"
              "    molechestra doctor                     # checks everything\n")
    _print_manual(env, manager)


def _print_manual(env: str, manager: str) -> None:
    print("\n".join(tc.manual_block(_params_dir_safe())))


def _doctor_in_env(env: str, manager: str) -> list[str] | None:
    """Run 'molechestra doctor --plain' inside the target env to report what really
    got installed there. None if that was not possible."""
    try:
        out = subprocess.run(
            [manager, "run", "-n", env, "python", "-m", "molechestra", "doctor",
             "--plain"],
            capture_output=True, text=True, timeout=600, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        LOG.debug("install: could not run doctor inside '%s': %s", env, e)
        return None
    if out.returncode not in (0, 2) or not out.stdout.strip():
        LOG.debug("install: doctor in '%s' returned %d", env, out.returncode)
        return None
    return out.stdout.rstrip().splitlines()


def _params_dir_safe():
    try:
        from .paramcache import ParamLibrary
        return ParamLibrary().root
    except Exception:  # noqa: BLE001 - doctor must never break because of this
        return None


# --------------------------------------------------------------------------- #
def _library_counts(params_dir) -> None:
    """What the parameter library holds, for 'doctor'. F388: if it cannot be
    read, it SAYS so (it used to print nothing, and an empty library looked
    the same as a broken one)."""
    try:
        from .paramcache import ParamLibrary
        lib = ParamLibrary(params_dir)
        print(f"  parameterised ligands  : {len(lib.list_ligands())}")
        print(f"  registered cofactors   : {len(lib.list_cofactors())}")
    except Exception as e:                  # noqa: BLE001 - doctor never dies
        print(f"  (could not be read: {e})")


def doctor(ctx) -> None:
    """Diagnosis: what is installed, what is missing and how to get it."""
    a = ctx.args
    params_dir = None
    try:
        from .paramcache import ParamLibrary
        params_dir = ParamLibrary(getattr(a, "params_dir", None)).root
    except Exception as e:  # noqa: BLE001
        LOG.debug("doctor: parameter library not available (%s)", e)

    lines, ok = tc.status_lines(params_dir)
    print("=" * 78)
    print("molechestra doctor - toolchain status")
    print("=" * 78)
    print("\n".join(lines))
    print()
    print(_psi4_line(a))
    print(_mcpb_line(a))
    gpu = _vina_gpu_line()
    if gpu:
        print(gpu)
    if params_dir:
        print()
        print(f"Parameter library        : {params_dir}")
        _library_counts(getattr(a, "params_dir", None))

    if not getattr(a, "plain", False):
        print()
        print("\n".join(tc.manual_block(params_dir)))
        if not ok:
            print("\nMANDATORY software is missing: run  molechestra install")
        else:
            print("\nEverything mandatory is present: the preparation "
                  "pipeline (s01..s11) can run.")

    sys.stdout.flush()   # the report goes to stdout and the error to stderr
    if not ok:
        raise PreflightError(
            "Mandatory tools are missing (see the list above). "
            "Install them with:  molechestra install")


def _psi4_line(a) -> str:
    """Psi4 status: it decides whether the charges are RESP or AM1-BCC."""
    try:
        from . import resp
        ok, detail = resp.available(a)
    except Exception as e:  # noqa: BLE001 - doctor never breaks because of this
        ok, detail = False, str(e)
    if ok:
        return f"RESP charges (default)  : [ok] {detail}"
    return ("RESP charges (default)  : [--] no Psi4 -> AM1-BCC will be used.\n  "
            + detail.replace("\n", "\n  ")
            + f"\n  (or 'molechestra install', which creates '{tc.QM_ENV_NAME}')")


def _vina_gpu_line() -> str | None:
    """F290: the optional GPU engine, only if there is a binary configured.
    A warning, never a failure of doctor: the engine is optional."""
    try:
        from . import dockengines
        rep = dockengines.gpu_opencl_report()
    except Exception as e:  # noqa: BLE001 - doctor never breaks because of this
        LOG.debug("doctor: Vina-GPU check failed (%s)", e)
        return None
    return None if rep is None else rep[1]


def _mcpb_line(a) -> str:
    """The MCPB.py + Psi4 bridge (--metal-sites mcpb, molechestra mcpb)."""
    from .shell import which
    mcpb = which("MCPB.py")
    try:
        from . import resp
        ok, _ = resp.available(a)
    except Exception:  # noqa: BLE001 - doctor never breaks because of this
        ok = False
    if mcpb and ok:
        return f"Metals with MCPB.py     : [ok] {mcpb} + Psi4"
    missing = [x for x, present in (("MCPB.py (AmberTools)", mcpb), ("Psi4", ok))
               if not present]
    return (f"Metals with MCPB.py     : [--] missing {' and '.join(missing)}: "
            "--metal-sites mcpb and 'molechestra mcpb' will not work")


# --------------------------------------------------------------------------- #
def env_export(ctx) -> None:
    """Write/update environment.yml from the inventory (internal utility:
    keeps the YAML in sync with toolchain.py)."""
    dest = Path(getattr(ctx.args, "output", None) or ".") / "environment.yml"
    dest.write_text(tc.env_yaml_text(), encoding="utf-8")
    LOG.info("environment.yml written to %s", dest)
