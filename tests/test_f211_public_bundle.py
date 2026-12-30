"""F211 and F214: the deposit uploaded to Zenodo is PUBLIC.

* **F211**: it cannot carry user names. The 3ZDN_RR_loopv2_m1 bundle had
  absolute paths with three different users (216 + 334 + 90 occurrences) in
  METODOS.*.md, ARMADO.* (today METHODS/ASSEMBLY), state.json,
  environment/versions.json, inputs/run_replicas.sh and the logs.
  What is useful in those paths (whether the binary came from the system or
  from one's own environment, and which) is kept: the home goes as `~`.
* **F214**: without the input structure, `lig.sdf` and the `.pdbqt` files the
  docking can be neither redone nor verified from the package.

Pure Python: AmberTools is not needed.
"""
from __future__ import annotations

import json
import re

from test_assembly import _ctx, _system

#: what must NOT stay in the deposit: a home with a user name
RE_HOME = re.compile(r"/(?:home|Users)/[^/\s\"']+")


def _bundle_text(root):
    """Every file in the deposit that can be read as text."""
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        try:
            yield f, f.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):      # binaries: not inspected
            continue


def _with_user_paths(tmp_path):
    """A system with /home/<user> paths in every kind of file the bundle
    copies: environment JSON, state.json, a .sh and a log."""
    _system(tmp_path)
    env = tmp_path / "environment"
    (env / "versions.json").write_text(json.dumps({
        "binarios": {
            "pmemd.cuda": {"version": "26",
                           "ruta": "/home/usuario1/amber26/bin/pmemd.cuda"},
            "tleap": {"version": "AmberTools 26",
                      "ruta": "/home/usuario2/anaconda3/envs/molechestra/bin/tleap"},
            "cpptraj": {"version": "6.29.0", "ruta": "/usr/bin/cpptraj"}},
        "mdprep": {"version": "0.9", "codigo": {"digest": "abc123" * 6}}}),
        encoding="utf-8")
    (env / "environment-export.yml").write_text(
        "name: molechestra\nprefix: /home/usuario2/anaconda3/envs/mdprep\n",
        encoding="utf-8")
    state_data = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    state_data["stages"]["param"]["extra"]["cache"] = \
        "/home/usuario3/Escritorio/mdprep/mdprep/cofactors/ligands/LIG-qp0"
    (tmp_path / "state.json").write_text(json.dumps(state_data), encoding="utf-8")
    (tmp_path / "run_replicas.sh").write_text(
        "#!/bin/bash\nsource /home/usuario3/amber26/amber.sh\n", encoding="utf-8")
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "molechestra_all.log").write_text(
        "INFO tleap: /home/usuario2/anaconda3/envs/molechestra/bin/tleap -f leap.in\n",
        encoding="utf-8")
    return state_data


def test_f211_the_bundle_carries_no_user_name(tmp_path):
    from molechestra.bundle import bundle_cmd

    _with_user_paths(tmp_path)
    bundle_cmd(_ctx(tmp_path, system_name="X"))
    offenders = {
        str(f.relative_to(tmp_path)): sorted(set(RE_HOME.findall(t)))
        for f, t in _bundle_text(tmp_path / "bundle_X")
        if RE_HOME.search(t)}
    assert not offenders, f"the deposit leaks user names: {offenders}"


def test_f211_sanitising_keeps_where_each_binary_came_from(tmp_path):
    """Sanitised is not deleted: it must still show that pmemd.cuda came from
    a separate Amber install and tleap from the conda env, and that cpptraj
    (a system path) did not change."""
    from molechestra.bundle import bundle_cmd

    _with_user_paths(tmp_path)
    bundle_cmd(_ctx(tmp_path, system_name="X"))
    v = json.loads((tmp_path / "bundle_X" / "environment" /
                    "versions.json").read_text(encoding="utf-8"))
    assert v["binarios"]["pmemd.cuda"]["ruta"] == "~/amber26/bin/pmemd.cuda"
    assert v["binarios"]["tleap"]["ruta"] == \
        "~/anaconda3/envs/molechestra/bin/tleap"
    assert v["binarios"]["cpptraj"]["ruta"] == "/usr/bin/cpptraj"
    assert v["binarios"]["tleap"]["version"] == "AmberTools 26"


def test_f211_the_deposit_assembly_table_does_not_carry_them_either(tmp_path):
    """ASSEMBLY.md is written INSIDE the bundle from the system's files: if
    the sanitising ran first, the table would put them back."""
    from molechestra.bundle import bundle_cmd

    _with_user_paths(tmp_path)
    bundle_cmd(_ctx(tmp_path, system_name="X"))
    md = (tmp_path / "bundle_X" / "ASSEMBLY.md").read_text(encoding="utf-8")
    assert not RE_HOME.search(md)
    assert "`~/amber26/bin/pmemd.cuda`" in md


def test_f211_the_checksums_are_those_of_the_sanitised_file(tmp_path):
    """CHECKSUMS is written AFTER the sanitising: otherwise a `sha256sum -c`
    of the deposit would fail on every sanitised file."""
    import hashlib

    from molechestra.bundle import bundle_cmd

    _with_user_paths(tmp_path)
    bundle_cmd(_ctx(tmp_path, system_name="X"))
    root = tmp_path / "bundle_X"
    expected = {}
    for line in (root / "CHECKSUMS.sha256").read_text().splitlines():
        h, rel = line.split("  ", 1)
        expected[rel] = h
    for rel, h in expected.items():
        content = (root / rel).read_bytes()
        assert hashlib.sha256(content).hexdigest() == h, rel


def test_f214_the_bundle_carries_what_is_needed_to_audit_the_docking(
        tmp_path):
    """Without lig.sdf, the .pdbqt files (receptor, ligand and poses) and the
    starting structure, the docking cannot be redone from the deposit."""
    from molechestra.bundle import bundle_cmd

    _system(tmp_path)
    (tmp_path / "lig.sdf").write_text("lig 3D desde el SMILES\n")
    (tmp_path / "lig.pdbqt").write_text("REMARK ligando\n")
    (tmp_path / "receptor.pdbqt").write_text("REMARK receptor\n")
    (tmp_path / "dock_out.pdbqt").write_text("MODEL 1\n")
    (tmp_path / "dock_out_pocket1_run3.pdbqt").write_text("MODEL 1\n")
    (tmp_path / "3ZDN_A.cif").write_text("data_3ZDN\n")
    bundle_cmd(_ctx(tmp_path, system_name="X"))
    present = {f.name for f in (tmp_path / "bundle_X").rglob("*") if f.is_file()}
    for n in ("lig.sdf", "lig.pdbqt", "receptor.pdbqt", "dock_out.pdbqt",
              "dock_out_pocket1_run3.pdbqt", "3ZDN_A.cif"):
        assert n in present, f"{n} is missing from the deposit"


def test_f214_if_the_starting_structure_is_missing_the_bundle_warns(
        tmp_path, caplog):
    """The input structure may have stayed outside the work dir (the
    `--structure` in state.json is the path used for the run, sometimes
    relative). The deposit cannot invent it, but it has to say so."""
    import logging

    from molechestra.bundle import bundle_cmd

    state_data = _system(tmp_path)
    state_data["stages"]["separate"] = {"args": {"structure": "systems/3ZDN_A.cif"},
                                    "inputs": {"3ZDN_A.cif": "2031a230"}}
    (tmp_path / "state.json").write_text(json.dumps(state_data), encoding="utf-8")
    ctx = _ctx(tmp_path, system_name="X")
    ctx.state.data.update(state_data)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        bundle_cmd(ctx)
    assert any("3ZDN_A.cif" in r.getMessage() for r in caplog.records)


def test_f211_a_read_only_file_is_sanitised_too(tmp_path):
    """The copy inherits the original's permissions. If the system has a
    read-only .sh, the sanitising cannot be skipped (nor break): the deposit's
    COPY is unlocked."""
    import stat

    from molechestra.bundle import bundle_cmd

    _with_user_paths(tmp_path)
    sh = tmp_path / "run_replicas.sh"
    sh.chmod(stat.S_IRUSR)
    try:
        bundle_cmd(_ctx(tmp_path, system_name="X"))
        copy = (tmp_path / "bundle_X" / "inputs" / "run_replicas.sh")
        assert not RE_HOME.search(copy.read_text(encoding="utf-8"))
        assert "source ~/amber26/amber.sh" in copy.read_text(encoding="utf-8")
        # the original is not touched
        assert RE_HOME.search(sh.read_text(encoding="utf-8"))
    finally:
        sh.chmod(stat.S_IRUSR | stat.S_IWUSR)


def test_f230_the_starting_structure_is_accepted_only_if_the_hash_matches(
        tmp_path, monkeypatch, caplog):
    """F230: `state.json` stores the path from the command line, which can be
    RELATIVE (`systems/3ZDN_A.cif`). Resolving it as is resolves it against the
    directory `molechestra` runs from, not against the system: if another file with
    the same name exists there, the deposit takes the WRONG input and does not
    warn. That is what the suite uncovered on a server where
    `systems/3ZDN_A.cif` from another run existed.

    state.json already carries the original file's hash in `inputs`, so the
    candidate is accepted only if it matches."""
    import logging

    from molechestra.bundle import bundle_cmd

    # an impostor with the right name and different content, in the cwd
    decoy = tmp_path / "cwd"
    (decoy / "systems").mkdir(parents=True)
    (decoy / "systems" / "3ZDN_A.cif").write_text("NO soy la entrada\n",
                                                    encoding="utf-8")
    monkeypatch.chdir(decoy)

    work = tmp_path / "w"
    work.mkdir()
    state_data = _system(work)
    state_data["stages"]["separate"] = {
        "args": {"structure": "systems/3ZDN_A.cif"},
        # hash of the REAL input, which is no longer anywhere
        "inputs": {"3ZDN_A.cif": "2031a2301badf00d"}}
    (work / "state.json").write_text(json.dumps(state_data), encoding="utf-8")
    ctx = _ctx(work, system_name="X")
    ctx.state.data.update(state_data)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        bundle_cmd(ctx)

    # the decoy does NOT go into the deposit
    copied = work / "bundle_X" / "preparation" / "3ZDN_A.cif"
    assert not copied.exists()
    assert any("3ZDN_A.cif" in r.getMessage() for r in caplog.records)
