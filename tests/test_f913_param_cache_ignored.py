"""F913: the parameter library generated locally lives in
`molechestra/cofactors/` (the default `ParamLibrary` root when the package is
writable) in five subdirectories, and `.gitignore` covered only three.
`structures/` (paramcache.ParamLibrary.structures_dir) and `metal_mcpb/`
(metal_mcpb.py, the MCPB.py results it saves) could be committed by a plain
`git add` and published. The published parameters (`cofactors/published/`)
are versioned and must stay so."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent

#: every subdirectory a run writes under the library root
GENERATED = ("ligands", "cofactors", "residues", "structures", "metal_mcpb")


def _ignored(paths: list[str]) -> set[str]:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git not available")
    if subprocess.run([git, "rev-parse"], cwd=ROOT,
                      capture_output=True).returncode != 0:
        pytest.skip("not a git checkout")
    out = subprocess.run([git, "check-ignore", "--no-index", *paths],
                         cwd=ROOT, capture_output=True, text=True).stdout
    return set(out.split())


def test_f913_every_generated_cache_dir_is_ignored():
    paths = [f"molechestra/cofactors/{d}/abc123/entry.json" for d in GENERATED]
    assert _ignored(paths) == set(paths)


def test_f913_published_parameters_stay_versioned():
    paths = [f"molechestra/cofactors/published/{d}/x/entry.json"
             for d in GENERATED]
    assert _ignored(paths) == set()


class _Stop(Exception):
    pass


def _mcpb_cache_dir(tmp_path, monkeypatch) -> Path:
    """Where `metal_mcpb.prepare` looks for (and saves) MCPB sites, caught at
    the first lookup; everything before it is a stand-in."""
    from types import SimpleNamespace

    from molechestra import mcpb, metal_mcpb, metalsites

    seen = {}

    def find_similar(root, key):
        seen["root"] = root
        raise _Stop

    monkeypatch.setattr(metalsites, "load",
                        lambda p: [{"paquete": "mcpb", "residuos": []}])
    monkeypatch.setattr(metal_mcpb, "split_heme_c", lambda s, ref: (s, []))
    monkeypatch.setattr(metal_mcpb, "check_method", lambda s, a: None)
    monkeypatch.setattr(metal_mcpb, "build_input",
                        lambda ctx, s, d: (d / "SITE.in", {}))
    monkeypatch.setattr(metal_mcpb, "exact_key", lambda *a: "KEY")
    monkeypatch.setattr(metal_mcpb, "chemical_key",
                        lambda *a, **k: ("CQ", "species"))
    monkeypatch.setattr(mcpb, "constants_step", lambda a: None)
    monkeypatch.setattr(mcpb, "water_angle", lambda a: None)
    monkeypatch.setattr(metal_mcpb, "find_similar", find_similar)
    work = tmp_path / "work"
    work.mkdir()
    ctx = SimpleNamespace(
        args=SimpleNamespace(params_dir=str(tmp_path / "lib")),
        paths=SimpleNamespace(metal_sites_json=work / "metal_sites.json"),
        work=work)
    with pytest.raises(_Stop):
        metal_mcpb.prepare(ctx)
    return seen["root"]


def test_f913_the_list_is_what_the_code_writes(tmp_path, monkeypatch):
    """The subdirectories named here are the ones the code builds. F925: asked
    to the code (the paths it computes), not read off its source."""
    from argparse import Namespace

    from molechestra import modres_param
    from molechestra.paramcache import ParamLibrary
    lib = ParamLibrary(tmp_path / "lib")
    names = {lib.ligands_dir.name, lib.cofactors_dir.name,
             lib.structures_dir.name}
    residues = modres_param._residues_dir(Namespace(params_dir=str(lib.root)))
    assert residues.parent == lib.root
    mcpb_root = _mcpb_cache_dir(tmp_path, monkeypatch)
    assert mcpb_root.parent == lib.root
    assert names | {mcpb_root.name, residues.name} == set(GENERATED)
