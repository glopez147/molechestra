"""F923: ``export_public.sh`` must tell "gitleaks could not run" from
"gitleaks found secrets".

The script ran ``gitleaks dir ... --config tools/publish/gitleaks.toml`` and
read any non-zero status as secrets found. Where the config was missing (the
toy repository of ``test_f921_the_export_leaves_no_trace_of_a_self_cut_tree``)
gitleaks aborted with "unable to load gitleaks config" and the script said
"gitleaks found secrets": a usage error reported as a leak, and a crash of the
scanner indistinguishable from a finding.

These tests put a fake ``gitleaks`` first on the PATH, so they run the same
with or without the real one installed.
"""
from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from publication_policy import ROOT

FAKE_GITLEAKS = r"""#!/usr/bin/env bash
# a stand-in for gitleaks: records its arguments, then behaves as FAKE_MODE says
printf '%s\n' "$@" > "$FAKE_LOG"
code=1
while [ $# -gt 0 ]; do
    [ "$1" = "--exit-code" ] && code="$2"
    shift
done
case "${FAKE_MODE:-clean}" in
    leaks) echo "leaks found: 1"; exit "$code" ;;
    crash) echo "FTL unable to load gitleaks config" >&2; exit 1 ;;
    *) exit 0 ;;
esac
"""


def _git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True,
                   capture_output=True)


def _toy(tmp_path, with_config=True):
    repo = tmp_path / "repo"
    rels = ["tools/publish/export_public.sh", "tools/publish/scan_export.py",
            "tools/publish/scan_allow.txt", "tests/publication_policy.py"]
    if with_config:
        rels.append("tools/publish/gitleaks.toml")
    for rel in rels:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, repo / rel)
    (repo / ".gitattributes").write_text("* text=auto eol=lf\n", encoding="utf-8")
    (repo / "keep.md").write_text("published\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=", "commit", "-q", "-m", "toy")
    return repo


def _export(tmp_path, repo, mode):
    bash = shutil.which("bash")
    if shutil.which("git") is None or bash is None:
        pytest.skip("needs git and bash")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake = fake_bin / "gitleaks"
    fake.write_bytes(FAKE_GITLEAKS.encode("utf-8"))
    fake.chmod(0o755)
    log = tmp_path / "gitleaks_args.txt"
    script = (f'export PATH="$(cd "{fake_bin.as_posix()}" && pwd):$PATH"; '
              # F924: through bash, as test_f921 does; copyfile drops the
              # exec bit, so running the copy directly is "Permission denied"
              # on Linux (Windows has no exec bit, and passed)
              f'exec bash tools/publish/export_public.sh HEAD ../public')
    env = {**os.environ, "FAKE_MODE": mode,
           "FAKE_LOG": log.as_posix()}
    proc = subprocess.run([bash, "-c", script], cwd=repo, env=env,
                          capture_output=True, text=True, check=False)
    args = log.read_text(encoding="utf-8").split("\n") if log.exists() else []
    return proc, args


def test_f923_a_clean_run_uses_the_repository_config(tmp_path):
    proc, args = _export(tmp_path, _toy(tmp_path), "clean")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    i = args.index("--config")
    assert args[i + 1].endswith("tools/publish/gitleaks.toml")


def test_f923_leaks_found_is_a_hit(tmp_path):
    proc, _ = _export(tmp_path, _toy(tmp_path), "leaks")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "found secrets" in proc.stderr


def test_f923_a_missing_config_is_a_usage_error(tmp_path):
    proc, args = _export(tmp_path, _toy(tmp_path, with_config=False), "clean")
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "gitleaks.toml" in proc.stderr
    assert "found secrets" not in proc.stderr
    assert not args, "gitleaks ran without its config"


def test_f923_gitleaks_failing_to_run_is_not_a_leak(tmp_path):
    proc, _ = _export(tmp_path, _toy(tmp_path), "crash")
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "found secrets" not in proc.stderr
    assert "could not run" in proc.stderr
