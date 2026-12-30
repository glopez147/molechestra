"""shell.py - subprocess execution with live tee-streaming + logging.

Requirements covered here (see PROMPT):
  * Robust error handling: every subprocess is checked; exit != 0 -> stderr is
    captured, the stage + exact command are reported, and StageError is raised.
  * Logs: logging module; one file per run in <work>/logs/ besides the console.
  * Live output: run() streams LINE BY LINE to the console and to the log at
    the same time (tee effect); it never captures everything and dumps it at
    the end. That way long stages (docking, tleap, MD) are seen progressing in
    the foreground.
  * AmberTools gotcha: the stages that use AmberTools need
    'source $CONDA_PREFIX/amber.sh' to set AMBERHOME before invoking
    tleap/antechamber/parmchk2/parmed/cpptraj. run_script(..., amber=True)
    guarantees it.

The target platform is native Ubuntu (or WSL2). Complex commands (tleap
heredocs, awk pipelines) are WRITTEN TO A .sh FILE and run with bash -> this
respects the PowerShell->WSL gotcha for whoever orchestrates from Windows, and
also leaves a reproducible artefact in the work dir.
"""

from __future__ import annotations

import logging
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from .errors import StageError

LOG = logging.getLogger("molechestra")


# --------------------------------------------------------------------------- #
# Logging                                                                     #
# --------------------------------------------------------------------------- #
def setup_logging(work: Path, subcommand: str, verbose: bool = False,
                  quiet: bool = False) -> Path:
    """Configure the 'molechestra' root logger: console (level from verbose/quiet)
    + a DEBUG file in <work>/logs/molechestra_<sub>_<YYYYmmdd-HHMMSS>.log.

    Return the path of the log file. The file log is ALWAYS DEBUG (it audits
    and reproduces the run); the console honours --verbose/--quiet.
    """
    logs_dir = Path(work) / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    log_path = logs_dir / f"molechestra_{subcommand}_{stamp}.log"

    LOG.setLevel(logging.DEBUG)
    # drop previous handlers (e.g. in 'all', which reconfigures per system)
    for h in list(LOG.handlers):
        LOG.removeHandler(h)

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))
    LOG.addHandler(fh)

    ch = logging.StreamHandler(sys.stderr)
    if quiet:
        ch.setLevel(logging.WARNING)
    elif verbose:
        ch.setLevel(logging.DEBUG)
    else:
        ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(message)s"))
    LOG.addHandler(ch)

    LOG.debug("Log started: %s", log_path)
    return log_path


def setup_console_logging(verbose: bool = False, quiet: bool = False) -> None:
    """Console-only logger for the utilities that have no work dir
    ('install', 'doctor', 'params'): creates no folders or log files."""
    LOG.setLevel(logging.DEBUG)
    for h in list(LOG.handlers):
        LOG.removeHandler(h)
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(logging.WARNING if quiet
                else (logging.DEBUG if verbose else logging.INFO))
    ch.setFormatter(logging.Formatter("%(message)s"))
    LOG.addHandler(ch)


# --------------------------------------------------------------------------- #
# Command execution with tee-streaming                                        #
# --------------------------------------------------------------------------- #
def _stream(proc: subprocess.Popen, tag: str) -> list[str]:
    """Read the process stdout line by line and tee it (console through the
    logger + in-memory capture for the error report). stderr is merged into
    stdout (stderr=STDOUT) to keep the real order of the output."""
    lines: list[str] = []
    assert proc.stdout is not None
    for raw in iter(proc.stdout.readline, ""):
        line = raw.rstrip("\n")
        lines.append(line)
        # DEBUG: it goes in full to the file log, and to the console only with
        # --verbose (thousands of lines used to hide the progress)
        LOG.debug("  [%s] %s", tag, line)
    proc.stdout.close()
    return lines


def run(cmd: Sequence[str], *, stage: str, cwd: Path | None = None,
        env: dict | None = None, check: bool = True,
        tag: str | None = None) -> subprocess.CompletedProcess:
    """Run an argv (list) with live streaming.

    Args:
        cmd:   argv as a list (NOT a shell string) -> no quoting problems.
        stage: stage name for the error messages.
        cwd:   working directory.
        env:   extra variables (merged with os.environ).
        check: if True and exit != 0 -> StageError.
        tag:   short label for the output lines (default = cmd[0]).

    Return a CompletedProcess (with .stdout = captured text) once finished.
    """
    argv = [str(c) for c in cmd]
    tag = tag or Path(argv[0]).name
    full_env = {**os.environ, **(env or {})}
    printable = " ".join(shlex.quote(a) for a in argv)
    LOG.debug("$ %s", printable)
    LOG.info("      > %s", tag)
    if cwd:
        LOG.debug("  (cwd=%s)", cwd)

    t0 = time.time()
    try:
        proc = subprocess.Popen(
            argv, cwd=str(cwd) if cwd else None, env=full_env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
    except FileNotFoundError as e:
        raise StageError(
            f"[{stage}] executable '{argv[0]}' not found.\n"
            f"  Command: {printable}\n"
            f"  Check that the 'molechestra' conda env is active and that the "
            f"tool is installed (see preflight / environment.yml)."
        ) from e

    from .progress import duration, heartbeat
    with heartbeat(tag):
        out_lines = _stream(proc, tag)
        rc = proc.wait()
    dt = time.time() - t0
    LOG.debug("  -> exit=%d (%.1fs)", rc, dt)
    if dt >= 20:
        LOG.info("        (%s: %s)", tag, duration(dt))

    result = subprocess.CompletedProcess(argv, rc, "\n".join(out_lines), "")
    if check and rc != 0:
        tail = "\n".join(out_lines[-30:]) or "(no output)"
        raise StageError(
            f"[{stage}] the external command failed with exit code {rc}.\n"
            f"  Command: {printable}\n"
            f"  Last output lines:\n"
            + "\n".join(f"    {l}" for l in tail.splitlines())
        )
    return result


def run_script(script_text: str, *, stage: str, work: Path,
               name: str = "step", amber: bool = False,
               check: bool = True, tag: str | None = None
               ) -> subprocess.CompletedProcess:
    """Write `script_text` to <work>/scripts/<name>.sh and run it with bash.

    Used for everything that is not a plain argv: tleap heredocs, awk/grep
    pipelines, multi-step antechamber. Advantages:
      * it respects the PowerShell->WSL gotcha (never complex inline commands).
      * it leaves a reproducible .sh artefact in the work dir.
      * if amber=True, it prepends 'source $CONDA_PREFIX/amber.sh' to set
        AMBERHOME (essential for tleap/antechamber/parmchk2/parmed/cpptraj).

    The script runs with 'set -euo pipefail' to stop at the first error.
    """
    # NOTE: the script runs with cwd=work, so its path has to be ABSOLUTE.
    # With a relative -o ('systems/X'), passing the relative path to bash
    # would resolve it against work -> 'systems/X/systems/X/scripts/...' ->
    # exit 127.
    scripts_dir = (Path(work) / "scripts").resolve()
    scripts_dir.mkdir(parents=True, exist_ok=True)
    sh_path = scripts_dir / f"{name}.sh"

    header = ["#!/usr/bin/env bash", "set -euo pipefail"]
    if amber:
        header.append(
            '# Set AMBERHOME before using AmberTools (protocol gotcha)')
        header.append(
            'if [ -n "${CONDA_PREFIX:-}" ] && [ -f "$CONDA_PREFIX/amber.sh" ]; then')
        header.append('  source "$CONDA_PREFIX/amber.sh"')
        header.append('fi')
        header.append(
            'if [ -z "${AMBERHOME:-}" ]; then '
            'echo "ERROR: AMBERHOME is not set (source amber.sh failed)" >&2; '
            'exit 90; fi')
    body = "\n".join(header) + "\n\n" + script_text.rstrip() + "\n"
    sh_path.write_text(body, encoding="utf-8", newline="\n")
    # it is run as 'bash path': the execute bit is a courtesy (F77)
    try:
        sh_path.chmod(0o755)
    except OSError:
        pass

    LOG.debug("Script written: %s", sh_path)
    LOG.debug("----- %s.sh -----\n%s----------------", name, body)

    bash = shutil.which("bash") or "bash"
    return run([bash, str(sh_path)], stage=stage, cwd=Path(work).resolve(),
               check=check, tag=tag or name)


def make_executable(path: Path) -> None:
    """chmod +x of a script meant for the user. On disks without POSIX
    permissions (the lab server's mounted NTFS) chmod gives EPERM: warn instead of
    aborting (F77)."""
    import stat
    path = Path(path)
    try:
        path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP)
    except OSError as e:
        LOG.warning("could not mark %s as executable (%s): run it with "
                    "'bash %s'.", path, e.strerror or e, path.name)


def file_sha256(path) -> str:
    """Full sha256 of a file, read block by block.

    THE whole-file hash of the package (F871): it was written three times, in
    `continue_md`, `loops` and `bundle`. Block by block and not `read_bytes()`
    because what gets hashed here is a prmtop, an inpcrd or a bundle member,
    and those run to hundreds of MB.

    It is NOT `state._sha256`, which hashes only the first 8 MB and truncates
    to 16 hex characters: that truncated value is written into every
    `state.json` on disk, and `bundle` imports BOTH on purpose."""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy_file(src, dst, *, metadata: bool = False) -> Path:
    """Copy a file (onto another file or into a directory) and return the
    destination. The only way to copy in molechestra (F113): on disks without POSIX
    permissions (the lab server's NTFS, fuseblk with default_permissions) shutil.copy
    and copy2 copy the data and then die in copymode/copystat with EPERM.
    The data is what matters; the mode (or, with ``metadata``, the
    timestamps too) is copied if the disk allows it."""
    src, dst = Path(src), Path(dst)
    if dst.is_dir():
        dst = dst / src.name
    shutil.copyfile(src, dst)
    try:
        (shutil.copystat if metadata else shutil.copymode)(src, dst)
    except OSError as e:
        LOG.debug("copy: no permissions/timestamps on %s (%s)", dst, e)
    return dst


def copy_tree(src, dst, *, ignore: Sequence[str] = ()) -> None:
    """Tolerant copytree (F113): copies the tree with :func:`copy_file` and
    does not require being able to set directory permissions or timestamps."""
    import fnmatch
    src, dst = Path(src), Path(dst)
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs
                   if not any(fnmatch.fnmatch(d, p) for p in ignore)]
        dest = dst / Path(root).relative_to(src)
        dest.mkdir(parents=True, exist_ok=True)
        for a in files:
            if not any(fnmatch.fnmatch(a, p) for p in ignore):
                copy_file(Path(root) / a, dest / a, metadata=True)


def which(binary: str) -> str | None:
    """Find a binary in the PATH (None if it is missing)."""
    return shutil.which(binary)


def python_of(binary: str) -> str:
    """The Python that runs the console script `binary`, read from its
    shebang (F170 for pdb2pqr30, F747 for packmol-memgen): a worker that has
    to import that program's package runs with it, since the package may live
    in an environment other than the one running molechestra. If it cannot be
    found out, the current interpreter."""
    path = shutil.which(binary)
    if path:
        try:
            with open(path, "rb") as fh:
                first = fh.readline()
        except OSError:
            first = b""
        if first.startswith(b"#!"):
            parts = first[2:].decode("utf-8", "replace").strip().split()
            if parts:
                # "#!/usr/bin/env python3" or "#!/path/to/python"
                cand = parts[1] if parts[0].endswith("env") and len(parts) > 1 \
                    else parts[0]
                # it has to be a Python: a shell wrapper would give
                # "sh -I worker.py", which fails with an incomprehensible
                # message
                if cand and Path(cand).name.lower().startswith("python"):
                    if Path(cand).is_file():
                        return cand
                    found = shutil.which(cand)
                    if found:
                        return found
    return sys.executable
