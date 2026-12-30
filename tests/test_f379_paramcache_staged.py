"""F379-F381: writes to the parameter library are staged and swapped in whole.

F379: only `store_ligand` and `store_structure` took the per-entry lock (F16);
`store_cofactor`, the modified residues (modres_param), the MCPB site and
`remove()` wrote without it, and every writer copied IN PLACE over the old
files. With --refresh-params the old meta.json / listo.json (the "complete"
mark) stayed while the files were overwritten one by one, so a reader could
copy a mixture of old and new files that passed the `complete` check.

F380: reusing an MCPB site rewrote the frcmod of the SHARED entry (the F80
water-angle correction) from the reader's side, without lock.

F381: the readers (restore_ligand/structure, cofactor, residues, MCPB) copied
without lock, so even a writer under lock could be read half-way.

The fix: `paramcache.staged_entry(final)` writes the whole entry into a
sibling staging dir under the lock and swaps it in (old -> retired, staging
-> final, retired deleted); readers copy under the same lock.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path

import pytest

from molechestra import paramcache
from molechestra.paramcache import ParamLibrary


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _mol2(tag: str, res: str = "LIG") -> str:
    return (f"# {tag}\n@<TRIPOS>MOLECULE\n{res}\n 1 0 1 0 0\nSMALL\nUSER_CHARGES\n\n"
            "@<TRIPOS>ATOM\n"
            f"      1 C1          0.0000    0.0000    0.0000 c3         1 {res}"
            "      0.000000\n"
            "@<TRIPOS>BOND\n")


def _files(d: Path, tag: str, names: dict[str, str]) -> dict[str, Path]:
    """Writes one version (`tag`) of every file; returns {name: path}."""
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, kind in names.items():
        p = d / name
        p.write_text(_mol2(tag) if kind == "mol2" else f"{tag} {name}\n",
                     encoding="utf-8")
        out[name] = p
    return out


def _tags(final: Path) -> set[str]:
    """Which versions (v1/v2) the files of an entry carry."""
    seen = set()
    for f in final.iterdir():
        if f.is_file():
            t = f.read_text(encoding="utf-8")
            seen |= {v for v in ("v1", "v2") if v in t}
    return seen


def _guard_copies(monkeypatch, module, final: Path):
    """Every copy the writer makes checks that `final` still holds ONE
    version (or does not exist): the old one must stay whole until the swap."""
    real = module.copy_file
    checks = []

    def spy(src, dst, **kw):
        if final.exists():
            checks.append(_tags(final))
            assert _tags(final) == {"v1"}, \
                f"mixed entry visible during the write: {_tags(final)}"
        return real(src, dst, **kw)

    monkeypatch.setattr(module, "copy_file", spy)
    return checks


def _no_leftovers(parent: Path, name: str) -> None:
    left = [p.name for p in parent.iterdir()
            if p.name != name and p.name.startswith(name)]
    assert not left, f"staging/lock leftovers: {left}"


# --------------------------------------------------------------------------- #
# the primitive                                                                #
# --------------------------------------------------------------------------- #
def test_f379_staged_entry_swaps_the_whole_entry(tmp_path):
    final = tmp_path / "lib" / "ligands" / "K"
    with paramcache.staged_entry(final) as tmp:
        (tmp / "a.txt").write_text("v1 a", encoding="utf-8")
        (tmp / "old_only.txt").write_text("v1 b", encoding="utf-8")
        assert not final.exists()                 # nothing visible yet
    assert _tags(final) == {"v1"}
    with paramcache.staged_entry(final) as tmp:
        (tmp / "a.txt").write_text("v2 a", encoding="utf-8")
        assert (final / "a.txt").read_text() == "v1 a"   # old still whole
    assert (final / "a.txt").read_text() == "v2 a"
    assert not (final / "old_only.txt").exists()   # replaced, not merged
    _no_leftovers(final.parent, "K")


def test_f379_a_failed_write_leaves_the_old_entry_untouched(tmp_path):
    final = tmp_path / "e"
    with paramcache.staged_entry(final) as tmp:
        (tmp / "a.txt").write_text("v1", encoding="utf-8")
    with pytest.raises(RuntimeError):
        with paramcache.staged_entry(final) as tmp:
            (tmp / "a.txt").write_text("v2", encoding="utf-8")
            raise RuntimeError("antechamber died")
    assert (final / "a.txt").read_text() == "v1"
    _no_leftovers(tmp_path, "e")


def test_f379_leftovers_of_a_dead_writer_are_cleaned_and_not_listed(tmp_path):
    lib = ParamLibrary(tmp_path / "lib")
    src = _files(tmp_path / "w", "v1", {"LIG.mol2": "mol2", "LIG.frcmod": "",
                                          "LIG.lib": ""})
    lib.store_ligand("K", {"resname": "LIG", "tag": "v1"}, mol2=src["LIG.mol2"],
                     frcmod=src["LIG.frcmod"], lib=src["LIG.lib"])
    # a writer killed half-way leaves its staging dir (with a meta.json!)
    dead = lib.ligands_dir / "K.staging-999999"
    dead.mkdir()
    for f in (lib.ligands_dir / "K").iterdir():
        (dead / f.name).write_bytes(f.read_bytes())
    assert [e.key for e in lib.list_ligands()] == ["K"]
    lib.store_ligand("K", {"resname": "LIG", "tag": "v1"}, mol2=src["LIG.mol2"],
                     frcmod=src["LIG.frcmod"], lib=src["LIG.lib"])
    _no_leftovers(lib.ligands_dir, "K")


# --------------------------------------------------------------------------- #
# one test per writer                                                          #
# --------------------------------------------------------------------------- #
LIG = {"LIG.mol2": "mol2", "LIG.frcmod": "", "LIG.lib": ""}


def test_f379_store_ligand_is_staged(tmp_path, monkeypatch):
    lib = ParamLibrary(tmp_path / "lib")
    final = lib.ligands_dir / "K"
    for tag in ("v1", "v2"):
        if tag == "v2":
            checks = _guard_copies(monkeypatch, paramcache, final)
        s = _files(tmp_path / tag, tag, LIG)
        lib.store_ligand("K", {"resname": "LIG", "tag": tag},
                         mol2=s["LIG.mol2"], frcmod=s["LIG.frcmod"],
                         lib=s["LIG.lib"])
    assert checks and _tags(final) == {"v2"}
    _no_leftovers(final.parent, "K")


def test_f379_store_structure_is_staged(tmp_path, monkeypatch):
    lib = ParamLibrary(tmp_path / "lib")
    final = lib.structures_dir / "K"
    for tag in ("v1", "v2"):
        if tag == "v2":
            checks = _guard_copies(monkeypatch, paramcache, final)
        s = _files(tmp_path / tag, tag, dict.fromkeys(paramcache.STRUCT_FILES,
                                                       ""))
        lib.store_structure("K", {"tag": tag}, sdf=s["lig.sdf"],
                            ref_pdb=s["lig_ref.pdb"], pdbqt=s["lig.pdbqt"])
    assert checks and _tags(final) == {"v2"}
    _no_leftovers(final.parent, "K")


def test_f379_store_cofactor_is_staged(tmp_path, monkeypatch):
    lib = ParamLibrary(tmp_path / "lib")
    final = lib.cofactors_dir / "COF"
    for tag in ("v1", "v2"):
        if tag == "v2":
            checks = _guard_copies(monkeypatch, paramcache, final)
        s = _files(tmp_path / tag, tag, {"c.lib": "", "c.frcmod": "",
                                          "c.mol2": "mol2"})
        lib.store_cofactor("COF", lib=s["c.lib"], frcmod=s["c.frcmod"],
                           mol2=s["c.mol2"], note=tag)
    assert checks and _tags(final) == {"v2"}
    assert json.loads((final / "meta.json").read_text())["note"] == "v2"
    _no_leftovers(final.parent, "COF")


def test_f379_store_cofactor_from_its_own_library_files(tmp_path):
    """Re-registering a cofactor from the files already in its entry (the
    old code skipped the copy when src == dst) must keep the data."""
    lib = ParamLibrary(tmp_path / "lib")
    s = _files(tmp_path / "w", "v1", {"c.lib": "", "c.frcmod": ""})
    d = lib.store_cofactor("COF", lib=s["c.lib"], frcmod=s["c.frcmod"])
    lib.store_cofactor("COF", lib=d / "COF.lib", frcmod=d / "COF.frcmod",
                       note="again")
    assert (d / "COF.lib").read_text() == "v1 c.lib\n"
    assert json.loads((d / "meta.json").read_text())["note"] == "again"


def test_f379_store_cofactor_takes_the_lock(tmp_path, monkeypatch):
    calls = []
    real = paramcache._entry_lock

    def spy(d, *a, **k):
        calls.append(Path(d).name)
        return real(d, *a, **k)

    monkeypatch.setattr(paramcache, "_entry_lock", spy)
    s = _files(tmp_path / "w", "v1", {"c.lib": ""})
    ParamLibrary(tmp_path / "lib").store_cofactor("COF", lib=s["c.lib"])
    assert "COF" in calls


def test_f379_remove_takes_the_lock_and_leaves_nothing(tmp_path, monkeypatch):
    lib = ParamLibrary(tmp_path / "lib")
    s = _files(tmp_path / "w", "v1", LIG)
    lib.store_ligand("K", {"resname": "LIG"}, mol2=s["LIG.mol2"],
                     frcmod=s["LIG.frcmod"], lib=s["LIG.lib"])
    calls = []
    real = paramcache._entry_lock

    def spy(d, *a, **k):
        calls.append(Path(d).name)
        return real(d, *a, **k)

    monkeypatch.setattr(paramcache, "_entry_lock", spy)
    assert lib.remove("K") is True
    assert calls == ["K"]
    assert not (lib.ligands_dir / "K").exists()
    _no_leftovers(lib.ligands_dir, "K")


def test_f379_modres_residue_is_staged(tmp_path, monkeypatch):
    from molechestra import modres_param
    final = tmp_path / "lib" / "residues" / "KEY"
    for tag in ("v1", "v2"):
        if tag == "v2":
            checks = _guard_copies(monkeypatch, modres_param, final)
        s = _files(tmp_path / tag, tag, {"a.mol2": "mol2", "a.frcmod": "",
                                          "a.lib": ""})
        modres_param._save_residue(
            final, {"MSE.mol2": s["a.mol2"], "MSE.frcmod": s["a.frcmod"],
                    "MSE.lib": s["a.lib"]}, {"unidad": "MSE", "tag": tag})
    assert checks and _tags(final) == {"v2"}
    assert sorted(p.name for p in final.iterdir()) == [
        "MSE.frcmod", "MSE.lib", "MSE.mol2", "meta.json"]
    _no_leftovers(final.parent, "KEY")


def test_f379_mcpb_site_is_staged(tmp_path, monkeypatch):
    from molechestra import metal_mcpb
    final = tmp_path / "lib" / "metal_mcpb" / "KEY"
    grp = metal_mcpb.GROUP
    for tag in ("v1", "v2"):
        if tag == "v2":
            checks = _guard_copies(monkeypatch, metal_mcpb, final)
        work = tmp_path / f"mcpb_{tag}"
        _files(work, tag, {f"{grp}_mcpbpy.frcmod": "", "ZN1.mol2": "mol2",
                           "scratch.log": ""})
        metal_mcpb._save_site(final, work, {"tag": tag}, "KEY")
    assert checks and _tags(final) == {"v2"}
    assert not (final / "scratch.log").exists()       # only SAVE patterns
    assert json.loads((final / "listo.json").read_text())["tag"] == "v2"
    _no_leftovers(final.parent, "KEY")


# --------------------------------------------------------------------------- #
# F380: reusing an MCPB site does not write the shared entry in place          #
# --------------------------------------------------------------------------- #
def _mcpb_entry(tmp_path, monkeypatch):
    from molechestra import metal_mcpb
    grp = metal_mcpb.GROUP
    final = tmp_path / "lib" / "metal_mcpb" / "KEY"
    work = tmp_path / "old"
    _files(work, "v1", {f"{grp}_mcpbpy.frcmod": "", "ZN1.mol2": "mol2"})
    metal_mcpb._save_site(final, work, {"tag": "v1"}, "KEY")
    d = tmp_path / "work" / "mcpb"
    d.mkdir(parents=True)
    monkeypatch.setattr(metal_mcpb.mcpb, "check_metal_constants",
                        lambda *a, **k: None)
    monkeypatch.setattr(metal_mcpb.mcpb, "water_angle", lambda a: "x")
    return metal_mcpb, final, d, grp


def test_f380_mcpb_reuse_f80_correction_is_staged(tmp_path, monkeypatch):
    metal_mcpb, final, d, grp = _mcpb_entry(tmp_path, monkeypatch)

    def complete(work, input_file, method=None):     # the F80 correction
        (work / f"{grp}_mcpbpy.frcmod").write_text("v2 corrected\n")
        return True

    monkeypatch.setattr(metal_mcpb.mcpb, "complete_water_angles", complete)
    checks = _guard_copies(monkeypatch, metal_mcpb, final)
    summary, _ = metal_mcpb._reuse_site(final, d, d / "in", object())
    assert summary["tag"] == "v1"
    assert checks                                      # the guard did run
    assert (final / f"{grp}_mcpbpy.frcmod").read_text() == "v2 corrected\n"
    assert (final / "ZN1.mol2").exists()               # rest of the entry kept
    _no_leftovers(final.parent, "KEY")


def test_f380_f80_does_not_clobber_an_entry_rewritten_meanwhile(
        tmp_path, monkeypatch):
    metal_mcpb, final, d, grp = _mcpb_entry(tmp_path, monkeypatch)

    def complete(work, input_file, method=None):
        (work / f"{grp}_mcpbpy.frcmod").write_text("old corrected\n")
        # another run re-computed the site (--refresh-params) meanwhile
        new = tmp_path / "new"
        _files(new, "v2", {f"{grp}_mcpbpy.frcmod": "", "ZN1.mol2": "mol2"})
        metal_mcpb._save_site(final, new, {"tag": "v2"}, "KEY")
        return True

    monkeypatch.setattr(metal_mcpb.mcpb, "complete_water_angles", complete)
    metal_mcpb._reuse_site(final, d, d / "in", object())
    assert _tags(final) == {"v2"}                      # untouched new entry


def test_f380_update_entry_skips_identical_content(tmp_path, monkeypatch):
    final = tmp_path / "e"
    with paramcache.staged_entry(final) as tmp:
        (tmp / "plantilla.json").write_text("{}", encoding="utf-8")
    calls = []
    monkeypatch.setattr(paramcache, "staged_entry",
                        lambda *a, **k: calls.append(1))
    assert paramcache.update_entry(final, {"plantilla.json": "{}"}) is True
    assert not calls


# --------------------------------------------------------------------------- #
# F381: readers copy under the lock                                            #
# --------------------------------------------------------------------------- #
def test_f381_restore_ligand_takes_the_lock(tmp_path, monkeypatch):
    lib = ParamLibrary(tmp_path / "lib")
    s = _files(tmp_path / "w", "v1", LIG)
    lib.store_ligand("K", {"resname": "LIG"}, mol2=s["LIG.mol2"],
                     frcmod=s["LIG.frcmod"], lib=s["LIG.lib"])
    entry = lib.find_ligand("K")
    calls = []
    real = paramcache._entry_lock

    def spy(d, *a, **k):
        calls.append(Path(d).name)
        return real(d, *a, **k)

    monkeypatch.setattr(paramcache, "_entry_lock", spy)
    out = tmp_path / "out"
    out.mkdir()
    lib.restore_ligand(entry, mol2=out / "a.mol2", frcmod=out / "a.frcmod",
                       lib=out / "a.lib")
    assert calls == ["K"]


def test_f381_restore_refuses_an_entry_rewritten_after_find(tmp_path):
    from molechestra.errors import StageError
    lib = ParamLibrary(tmp_path / "lib")
    s1 = _files(tmp_path / "w1", "v1", LIG)
    lib.store_ligand("K", {"resname": "LIG", "tag": "v1"}, mol2=s1["LIG.mol2"],
                     frcmod=s1["LIG.frcmod"], lib=s1["LIG.lib"])
    entry = lib.find_ligand("K")
    s2 = _files(tmp_path / "w2", "v2", LIG)
    lib.store_ligand("K", {"resname": "LIG", "tag": "v2"}, mol2=s2["LIG.mol2"],
                     frcmod=s2["LIG.frcmod"], lib=s2["LIG.lib"])
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(StageError, match="rewritten"):
        lib.restore_ligand(entry, mol2=out / "a.mol2",
                           frcmod=out / "a.frcmod", lib=out / "a.lib")

def test_f381_cofactor_reading_checks_the_entry_found(tmp_path, monkeypatch):
    """The cofactor reader of s06 copies under `ParamLibrary.reading`, with
    the keys find_cofactor adds (resolved, dir) left out of the check."""
    from molechestra.errors import StageError
    lib = ParamLibrary(tmp_path / "lib")
    s = _files(tmp_path / "w", "v1", {"c.lib": ""})
    lib.store_cofactor("COF", lib=s["c.lib"], note="v1")
    entry = lib.find_cofactor("COF")
    calls = []
    real = paramcache._entry_lock

    def spy(d, *a, **k):
        calls.append(Path(d).name)
        return real(d, *a, **k)

    monkeypatch.setattr(paramcache, "_entry_lock", spy)
    with lib.reading(Path(entry["dir"]), entry, "resolved", "dir"):
        pass
    assert calls == ["COF"]
    lib.store_cofactor("COF", lib=s["c.lib"], note="v2")
    with pytest.raises(StageError, match="rewritten"):
        with lib.reading(Path(entry["dir"]), entry, "resolved", "dir"):
            pass
    # the published packages (inside molechestra) are not locked
    calls.clear()
    with lib.reading(paramcache.PUBLISHED / "x", {"a": 1}):
        pass
    assert calls == []


def test_f381_s06_restores_the_cofactor_under_reading(tmp_path, monkeypatch):
    """F925: by running `param_cofactor` twice (the second one reuses the
    library entry), not by reading its source: the copy out of the library
    happens while the lock of that entry is held."""
    import contextlib

    from test_units import _cof_ctx, _cof_work, _fake_param_files

    from molechestra import s06_param

    lib_root = tmp_path / "lib"
    monkeypatch.setattr(
        s06_param, "_run_antechamber",
        lambda ctx_, **kw: (_fake_param_files(kw["out_mol2"].parent,
                                              resname=kw["resname"]),
                            (kw["charge_model"], None))[1])
    s06_param.param_cofactor(_cof_ctx(_cof_work(tmp_path), cofactor_charge=-4,
                                      params_dir=str(lib_root)))

    held: list = []
    seen: list = []

    @contextlib.contextmanager
    def lock(d):
        held.append(Path(d))
        try:
            yield
        finally:
            held.remove(Path(d))

    real = s06_param._restore_cofactor

    def restore(entry, **kw):
        seen.append((Path(entry["dir"]), list(held)))
        return real(entry, **kw)

    monkeypatch.setattr(paramcache, "_entry_lock", lock)
    monkeypatch.setattr(s06_param, "_restore_cofactor", restore)
    ctx2 = _cof_ctx(_cof_work(tmp_path / "other"), cofactor_charge=-4,
                    params_dir=str(lib_root))
    s06_param.param_cofactor(ctx2)
    assert ctx2.state.data["meta"]["cofactor_param_reused"] is True
    (entry_dir, locked), = seen
    assert locked == [entry_dir]


def test_f382_lock_release_retries_a_pid_file_briefly_busy(tmp_path,
                                                           monkeypatch):
    """F382: on Windows, unlinking lock/pid while another process is reading
    it (the abandoned-lock check) raises PermissionError. _remove_lock
    swallowed it and the lock stayed forever with the pid of a LIVE process
    (even the one that held it waited for itself, up to LOCK_STALE_S)."""
    d = tmp_path / "e"
    real = Path.unlink
    fails = {"n": 3}

    def busy(self, *a, **k):
        if self.name == "pid" and fails["n"]:
            fails["n"] -= 1
            raise PermissionError(13, "in use by another process")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", busy)
    with paramcache._entry_lock(d):
        pass
    assert fails["n"] == 0
    assert not Path(str(d) + ".lock").exists()
    with paramcache._entry_lock(d, timeout=0.0):     # free again at once
        pass


# --------------------------------------------------------------------------- #
# real concurrency: two writers + one reader, separate processes               #
# --------------------------------------------------------------------------- #
def _writer(root: str, who: str, n: int) -> None:
    lib = ParamLibrary(root)
    work = Path(root).parent / f"w_{who}"
    for i in range(n):
        tag = f"{who}{i:03d}"
        s = {}
        work.mkdir(parents=True, exist_ok=True)
        for name in LIG:
            p = work / name
            # big enough that a copy is not instantaneous
            p.write_text((_mol2(tag) if name.endswith("mol2") else "")
                         + f"TAG {tag}\n" + "x" * 200_000, encoding="utf-8")
            s[name] = p
        lib.store_ligand("K", {"resname": "LIG", "tag": tag},
                         mol2=s["LIG.mol2"], frcmod=s["LIG.frcmod"],
                         lib=s["LIG.lib"])


def _reader(root: str, deadline: float, q) -> None:
    from molechestra.errors import StageError
    lib = ParamLibrary(root)
    out = Path(root).parent / "r"
    out.mkdir(parents=True, exist_ok=True)
    seen, mixed, refused = 0, [], 0
    while time.time() < deadline:
        try:
            e = lib.find_ligand("K")
            if e is None:
                continue
            lib.restore_ligand(e, mol2=out / "m", frcmod=out / "f",
                               lib=out / "l")
        except StageError:
            refused += 1          # rewritten between find and restore: fine
            continue
        except OSError:
            continue              # Windows: file briefly busy; a miss, fine
        tags = set()
        for f in ("m", "f", "l"):
            for line in (out / f).read_text(encoding="utf-8").splitlines():
                if line.startswith("TAG "):
                    tags.add(line[4:])
        tags.add(e.meta["tag"])
        seen += 1
        if len(tags) != 1:
            mixed.append(sorted(tags))
    q.put((seen, mixed[:5], len(mixed), refused))


def test_f381_concurrent_writers_never_show_a_mixed_entry(tmp_path):
    root = str(tmp_path / "lib")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    deadline = time.time() + 25
    writers = [ctx.Process(target=_writer, args=(root, w, 25))
               for w in ("A", "B")]
    reader = ctx.Process(target=_reader, args=(root, deadline, q))
    for p in writers:
        p.start()
    reader.start()
    for p in writers:
        p.join(120)
        assert p.exitcode == 0, f"writer died: {p.exitcode}"
    seen, mixed, n_mixed, refused = q.get(timeout=60)
    reader.join(30)
    assert seen > 0, "the reader never read the entry"
    assert n_mixed == 0, f"{n_mixed} mixed reads of {seen}, e.g. {mixed}"
    # the final entry is ONE version
    final = Path(root) / "ligands" / "K"
    tags = {line[4:] for f in final.iterdir() if f.suffix != ".json"
            for line in f.read_text(encoding="utf-8").splitlines()
            if line.startswith("TAG ")}
    assert len(tags) == 1
    _no_leftovers(final.parent, "K")
