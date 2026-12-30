"""F851: the provenance of the published parameters carried antechamber's
help text instead of its version.

`paramcache.environment_fingerprint` accepted a line as the version of
antechamber when it contained "Version" OR "AMBER" (upper case). The first
line antechamber prints is its own usage,

    \x1b[31mUsage: antechamber -i    \x1b[0m input file name

and ANTECHAMBER contains AMBER, so the help text (ANSI colour codes included)
was stored as the version and shipped inside every published `meta.json`.

The point of the field (F11) is to be able to warn that an entry was made with
another antechamber. Garbage in it is worse than nothing: it looks like a
record and it is not one.
"""
from __future__ import annotations

import json
import re

import pytest

from molechestra import paramcache

#: antechamber's real usage text (AmberTools prints it in colour when
#: COLORTEXT=YES, which is where the escape codes in the shipped meta.json
#: come from)
ANTECHAMBER_USAGE = (
    "\x1b[31mUsage: antechamber -i    \x1b[0m input file name\n"
    "                   -fi      input file format\n"
    "                   -o       output file name\n")

#: what cpptraj answers to --version (same AmberTools distribution; see the
#: PROBES table of molechestra/envinfo.py)
CPPTRAJ_VERSION = "CPPTRAJ: Version V7.6.2 (AmberTools)\n"


def _fake_tools(monkeypatch, *, antechamber: str | None,
                cpptraj: str | None = None, cpptraj_dir: str = "/fake/bin"):
    """Puts a fake antechamber (and optionally cpptraj) on the PATH, with the
    text each one prints. `cpptraj_dir` makes the two come from different
    installations, which on the project's own machines is the normal case
    (`~/amber26` next to the conda env; see the docstring of envinfo.py)."""
    import shutil
    import subprocess

    outputs = {"antechamber": antechamber, "cpptraj": cpptraj}
    where = {"antechamber": "/fake/bin", "cpptraj": cpptraj_dir}

    def which(name):
        return (f"{where[name]}/{name}" if outputs.get(name) is not None
                else None)

    class _R:
        def __init__(self, text):
            self.stdout, self.stderr, self.returncode = text, "", 0

    def run(argv, *a, **kw):
        name = str(argv[0]).rsplit("/", 1)[-1]
        return _R(outputs.get(name) or "")

    monkeypatch.setattr(shutil, "which", which)
    monkeypatch.setattr(subprocess, "run", run)


def test_f851_the_usage_text_is_not_stored_as_a_version(monkeypatch):
    """The reproduction: antechamber only prints its usage, and that is not a
    version."""
    _fake_tools(monkeypatch, antechamber=ANTECHAMBER_USAGE)
    got = paramcache.environment_fingerprint()["antechamber"]
    assert "Usage" not in got
    assert "\x1b" not in got, "ANSI escape codes stored as a version"
    assert got == paramcache.UNKNOWN_VERSION


def test_f851_a_real_version_line_is_read(monkeypatch):
    _fake_tools(monkeypatch,
                antechamber="Welcome to antechamber 26.0: molecular input "
                            "file processor.\n" + ANTECHAMBER_USAGE)
    assert paramcache.environment_fingerprint()["antechamber"] == \
        "antechamber 26.0"


def test_f851_without_its_own_version_ambertools_is_asked(monkeypatch):
    """antechamber cannot report its version (molechestra/envinfo.py PROBES says
    so): the cpptraj of the same installation can."""
    _fake_tools(monkeypatch, antechamber=ANTECHAMBER_USAGE,
                cpptraj=CPPTRAJ_VERSION)
    got = paramcache.environment_fingerprint()["antechamber"]
    assert "7.6.2" in got and "cpptraj" in got
    assert "\x1b" not in got and "Usage" not in got


# --------------------------------------------------------------------------- #
# F853: what the scientific review of F851 found                               #
# --------------------------------------------------------------------------- #
def test_f853_cpptrajs_number_is_not_published_as_an_ambertools_release(
        monkeypatch):
    """V7.6.2 is cpptraj's version; that AmberTools is 26. Writing
    "AmberTools 7.6.2" would put a release that does not exist into the
    provenance of the parameters, which is the very defect F851 is about."""
    _fake_tools(monkeypatch, antechamber=ANTECHAMBER_USAGE,
                cpptraj=CPPTRAJ_VERSION)
    got = paramcache.environment_fingerprint()["antechamber"]
    assert "AmberTools 7.6.2" not in got
    assert got.lower().startswith("cpptraj"), got


def test_f853_two_installations_are_not_mixed(monkeypatch):
    """An antechamber of AmberTools 24 next to a cpptraj of 26 (both live on
    the project's machines) must not be recorded with the other one's number:
    nothing says they are the same distribution."""
    _fake_tools(monkeypatch, antechamber=ANTECHAMBER_USAGE,
                cpptraj=CPPTRAJ_VERSION, cpptraj_dir="/other/env/bin")
    assert paramcache.environment_fingerprint()["antechamber"] == \
        paramcache.UNKNOWN_VERSION


def test_f853_a_binary_that_does_not_run_gets_no_version(monkeypatch):
    """Installed but printing nothing is not the same as "it ran and says
    nothing": no number is attributed to it through cpptraj."""
    _fake_tools(monkeypatch, antechamber="", cpptraj=CPPTRAJ_VERSION)
    assert paramcache.environment_fingerprint()["antechamber"] == \
        paramcache.UNKNOWN_VERSION


def test_f853_a_licence_banner_is_not_a_version(monkeypatch):
    """The pattern is anchored to the tool: `version 3 of the GPL` is not
    antechamber 3."""
    _fake_tools(monkeypatch,
                antechamber="This is free software, version 3 of the GPL\n"
                            + ANTECHAMBER_USAGE)
    assert paramcache.environment_fingerprint()["antechamber"] == \
        paramcache.UNKNOWN_VERSION


@pytest.mark.parametrize("legacy", [
    "presente",                                   # the marker before F851
    "\x1b[31mUsage: antechamber -i    \x1b[0m input file name",
])
def test_f853_a_legacy_marker_is_not_a_change_of_environment(legacy):
    """A local cache written before F851 must not be told its parameters came
    from another environment: that invites `--refresh-params`, and redoing a
    RESP HF/6-31G(d) is hours of QM thrown away over a false positive."""
    current = {"mdprep": "0.1.0", "rdkit": "2026.03.1", "embed_seed": 42,
               "antechamber": "cpptraj 7.6.2 (same AmberTools install)"}
    stored = dict(current, antechamber=legacy)
    assert paramcache.compare_fingerprints(stored, current) == []


def test_f853_envinfo_does_not_label_cpptrajs_number_as_ambertools(
        monkeypatch):
    """The same mislabelling is in `environment/versions.json`, which goes
    into the deposit `molechestra bundle` packs."""
    from molechestra import envinfo

    here = ("cpptraj", "antechamber", "tleap")
    monkeypatch.setattr(envinfo, "_path",
                        lambda b: f"/env/bin/{b}" if b in here else None)
    monkeypatch.setattr(
        envinfo, "_run",
        lambda argv, timeout=None: (CPPTRAJ_VERSION
                                    if "cpptraj" in str(argv[0]) else ""))
    out = envinfo.binary_versions()
    assert "7.6.2" in out["cpptraj"]["version"]
    for b in ("antechamber", "tleap"):
        assert "AmberTools 7.6.2" not in out[b]["version"], b
        assert "7.6.2" in out[b]["version"], b
        assert out[b]["ruta"] == f"/env/bin/{b}"


def test_f853_the_force_field_file_is_part_of_the_fingerprint(monkeypatch,
                                                              tmp_path):
    """What fixes the numbers of a frcmod is `gaff2.dat`, not the version of
    the binary that read it: between AmberTools 24 and 26 it goes from GAFF2
    2.2.20 to 2.2.30 (110 lines of difference, measured 2026-12-22)."""
    parm = tmp_path / "dat" / "leap" / "parm"
    parm.mkdir(parents=True)
    (parm / "gaff2.dat").write_text(
        "AMBER General Force Field for organic molecules "
        "(Version 2.2.30, Oct 2025)\n", encoding="utf-8")
    monkeypatch.setenv("AMBERHOME", str(tmp_path))
    fp = paramcache.environment_fingerprint()
    assert fp["gaff2_dat"] == "2.2.30"
    assert "gaff2_dat" in paramcache.PARAM_FP_FIELDS


def test_f853_without_ambertools_the_force_field_file_is_none(monkeypatch,
                                                              tmp_path):
    monkeypatch.setenv("AMBERHOME", str(tmp_path))
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    assert paramcache.environment_fingerprint()["gaff2_dat"] is None


def test_f851_antechamber_absent_stays_none(monkeypatch):
    _fake_tools(monkeypatch, antechamber=None)
    assert paramcache.environment_fingerprint()["antechamber"] is None


def test_f851_an_unknown_version_is_never_reported_as_a_difference():
    """A version nobody recorded cannot support the claim that the environment
    changed: `compare_fingerprints` has to stay quiet."""
    cmp = paramcache.compare_fingerprints
    unknown = paramcache.UNKNOWN_VERSION
    base = {"mdprep": "0.1.0", "rdkit": "2026.03.1",
            "antechamber": "antechamber 26.0", "embed_seed": 42}
    assert cmp(dict(base, antechamber=unknown), base) == []
    assert cmp(base, dict(base, antechamber=unknown)) == []
    # a real difference is still reported
    assert cmp(base, dict(base, antechamber="antechamber 24.0")) == \
        ["antechamber"]


# --------------------------------------------------------------------------- #
# what is already shipped                                                      #
# --------------------------------------------------------------------------- #
def _shipped_metas():
    d = paramcache.PUBLISHED_LIGANDS
    if not d.is_dir():
        return []
    return sorted(p / "meta.json" for p in d.iterdir()
                  if (p / "meta.json").exists())


@pytest.mark.skipif(not _shipped_metas(), reason="no published ligands")
def test_f851_no_shipped_entry_carries_help_text_as_a_version():
    """These 48 files are distributed with the package: whatever is in them is
    published."""
    bad = {}
    for f in _shipped_metas():
        env = json.loads(f.read_text(encoding="utf-8")).get("env") or {}
        value = env.get("antechamber")
        if value is None:
            continue
        if not isinstance(value, str) or "Usage" in value \
                or re.search(r"\x1b\[", value):
            bad[f.parent.name] = value
    assert not bad, f"help text stored as a version in {len(bad)} entries"


@pytest.mark.skipif(not _shipped_metas(), reason="no published ligands")
def test_f851_no_shipped_metadata_has_control_characters():
    """A guard one level up: nothing anywhere in those files may carry an
    escape sequence."""
    bad = [f.parent.name for f in _shipped_metas()
           if "\x1b" in f.read_text(encoding="utf-8")]
    assert not bad, f"control characters in {bad}"
