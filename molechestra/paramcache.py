"""paramcache.py - persistent parameter library (the "cofactor folder").

Aim: **parameterise once and for all**. Every ligand that goes through the
`param` stage (antechamber AM1-BCC + parmchk2 + saveoff) is kept in the
library; if the same ligand (same molecule, same charge, same force field and
same resname) is used in another system, the `param` stage REUSES the files
instead of running sqm again (which is the expensive part).

It also keeps **cofactor packages** (.prep/.lib + .frcmod + .map + resname +
charge) under a name, so as not to repeat 4 flags on every run:
`--cofactor nadph` instead of --cofactor-prep/--cofactor-frcmod/--cofactor-map/
--cofactor-lib-resname.

Layout:

    <library>/
      ligands/<KEY>/{meta.json, <RES>.mol2, <RES>.frcmod, <RES>.lib}
      structures/<KEY>/{meta.json, lig.sdf, lig_ref.pdb, lig.pdbqt}
      cofactors/<NAME>/{meta.json, <NAME>.prep|.lib, .frcmod, .map}

Where <library> is, in order of priority:
    --params-dir DIR  >  $MOLECHESTRA_PARAMS_DIR  >  molechestra/cofactors/ (if it is
    writable, which is the case of the repo/editable installation)  >
    ~/.molechestra/cofactors

The KEY of the ligand identifies the MOLECULE, not the file: InChIKey (RDKit) +
formal charge + force field + resname. That way the same ligand embedded in
another run gives the same key even if the reference .pdb differs byte by byte.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .errors import PreflightError, StageError
from .paths import getenv
from .shell import copy_file

LOG = logging.getLogger("molechestra")

PACKAGED = Path(__file__).resolve().parent / "cofactors"
HOME_LIB = Path.home() / ".molechestra" / "cofactors"

#: PUBLISHED parameters that come with molechestra (from the literature, not
#: computed by us). They are used with '--cofactor <name>' without registering
#: anything; the provenance, the level of theory and the traps of each set are
#: in cofactors/published/README.md.
PUBLISHED = PACKAGED / "published"

#: Already parameterised ligands that are DISTRIBUTED with molechestra. They go
#: apart from `ligands/`, which is the user's local cache and is in
#: .gitignore: what a run generates is not redistributed. The `param` stage
#: finds them just the same, with no flag at all, which is the whole point of
#: bringing them: their charge calculation (RESP HF/6-31G(d)) is the expensive
#: part of parameterising a ligand.
PUBLISHED_LIGANDS = PUBLISHED / "ligands"


def published_packages(*, include_retired: bool = False) -> list[dict]:
    """Published packages that come with molechestra, read from
    published/index.json.

    It returns entries of the same shape as find_cofactor() so that the rest of
    the code does not have to tell them apart. The ones with 'withdrawn' in the
    index (parameters with an unresolved defect, F119) are not returned except
    with include_retired: they are neither offered nor used, but the files
    stay in the repo so that they can be checked.

    An index.json written before F892 carries the Spanish keys; it is
    translated on read, so an older checkout keeps resolving --cofactor."""
    idx = PUBLISHED / "index.json"
    if not idx.exists():
        return []
    try:
        data = json.loads(idx.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:      # pragma: no cover
        LOG.warning("params: could not read %s (%s)", idx, e)
        return []
    out = []
    for raw in data.get("packages", []):
        pkg = package_in_english(raw)
        if pkg.get("withdrawn") and not include_retired:
            continue
        resolved = {}
        missing = []
        for kind, rel in (pkg.get("files") or {}).items():
            f = (PUBLISHED / rel).resolve()
            if f.exists():
                resolved[kind] = str(f)
            else:
                missing.append(rel)
        if missing:
            LOG.debug("params: the published package '%s' is missing files: %s",
                      pkg.get("name"), missing)
            continue
        out.append({
            "name": pkg.get("name"),
            "kind": "cofactor",
            "published": True,
            "species": pkg.get("species"),
            "description": pkg.get("description", ""),
            "dir": str(PUBLISHED),
            "resolved": resolved,
            "lib_resname": pkg.get("lib_resname"),
            "charge": pkg.get("charge"),
            "n_atoms": pkg.get("n_atoms"),
            "reactive": pkg.get("reactive"),
            "recommended": bool(pkg.get("recommended")),
            "usable": pkg.get("usable", True),
            "withdrawn": pkg.get("withdrawn"),
            "citation": pkg.get("citation", ""),
            # force field family the set was fitted on: tleap uses it to warn
            # about mixing with ff14SB/ff19SB
            "ff_origin": pkg.get("ff_origin"),
            "note": pkg.get("note", ""),
            "placeholder": False,
            "source": "PUBLISHED parameters that come with molechestra "
                      "(cofactors/published/)",
        })
    return out


# Seed of the conformer embedding (s03_ligprep, ETKDGv3). It goes into the
# fingerprint because the starting geometry of antechamber depends on it.
EMBED_SEED = 42

#: what is recorded when a tool IS there and will not say which version it is.
#: It is not a version: `compare_fingerprints` refuses to build a difference
#: on it (F851).
UNKNOWN_VERSION = "unknown"

#: ANSI colour codes: antechamber prints its usage in colour when AmberTools
#: was built with COLORTEXT=YES, and those bytes ended up inside the published
#: meta.json (F851)
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

#: markers that mean "nobody recorded this", the ones written before F851
#: included: `"presente"` and the help text that the published meta.json
#: carried. A local cache from before must not be told its parameters came
#: from another environment (F853): that invites `--refresh-params`, and
#: redoing a RESP HF/6-31G(d) is hours of QM thrown away on a false positive.
_LEGACY_UNKNOWN = (UNKNOWN_VERSION, "presente", "present", "desconocida")

#: a version is only read where a real version NUMBER follows the name of the
#: tool. The old test was `"Version" in line or "AMBER" in line.upper()`, and
#: ANTECHAMBER contains AMBER: the first line of the help text passed it. The
#: patterns are anchored to each tool (F853): a bare `version \d` also matches
#: "version 3 of the GPL" in a licence banner.
_ANTECHAMBER_VERSION = re.compile(r"antechamber\s+v?(\d[\w.+-]*)",
                                  re.IGNORECASE)
_CPPTRAJ_VERSION = re.compile(r"CPPTRAJ:\s*Version\s+V?(\d[\w.+-]*)",
                              re.IGNORECASE)
#: first line of `gaff.dat` / `gaff2.dat`: "AMBER General Force Field for
#: organic molecules (Version 2.2.30, Oct 2025)"
_GAFF_DAT_VERSION = re.compile(r"\(Version\s+([\d.]+)", re.IGNORECASE)


def unknown_version(value) -> bool:
    """Whether a fingerprint field says nothing about what was used.

    None (the tool is not installed), the explicit marker, the markers of
    earlier versions, and any text that is clearly not a version (the ANSI
    codes and the usage line of F851).
    """
    if value is None or value in _LEGACY_UNKNOWN:
        return True
    return isinstance(value, str) and ("\x1b" in value or "Usage:" in value)


def _tool_output(argv, timeout: float = 20) -> str | None:
    """stdout + stderr of a binary, ANSI codes stripped, or None if it could
    not be run at all."""
    import subprocess

    try:
        r = subprocess.run(list(argv), capture_output=True, text=True,
                           timeout=timeout, check=False)
    except Exception:                         # pragma: no cover - defensive  # noqa: BLE001
        return None
    return _ANSI.sub("", (r.stdout or "") + "\n" + (r.stderr or ""))


def _match(text: str | None, pattern) -> str | None:
    m = pattern.search(text or "")
    return m.group(1) if m else None


def _antechamber_version(which) -> str | None:
    """What the antechamber on the PATH is, or None if it is not installed.

    antechamber prints no version of its own, not even on a real run (measured
    with AmberTools 26 on 2026-12-22; that is why `envinfo.PROBES` does not
    probe it and lists it under `FROM_AMBERTOOLS`). What CAN be recorded is
    the version of the cpptraj sitting in the same directory, and it is
    recorded as cpptraj's own: V7.6.2 is cpptraj's number and that AmberTools
    is 26, so "AmberTools 7.6.2" would publish a release that does not exist
    (F853; `envinfo.binary_versions` was corrected in the same way).

    If cpptraj comes from somewhere else, nothing is recorded: the two
    binaries need not be from the same distribution, and on this project's own
    machines they are not (a hand-compiled Amber next to the conda env, see
    the docstring of `envinfo.py`).
    """
    import os

    ac = which("antechamber")
    if not ac:
        return None
    out = _tool_output([ac, "-h"])
    if not (out or "").strip():
        return UNKNOWN_VERSION             # installed, but it did not run
    own = _match(out, _ANTECHAMBER_VERSION)
    if own:
        return f"antechamber {own}"
    cpptraj = which("cpptraj")
    if not cpptraj or os.path.dirname(cpptraj) != os.path.dirname(ac):
        LOG.debug("params: the version of antechamber could not be "
                  "established (no cpptraj of the same installation)")
        return UNKNOWN_VERSION
    ver = _match(_tool_output([cpptraj, "--version"]), _CPPTRAJ_VERSION)
    return (f"cpptraj {ver} (same AmberTools install)" if ver
            else UNKNOWN_VERSION)


def gaff_dat_version(ff: str = "gaff2") -> str | None:
    """Version of the `gaff.dat`/`gaff2.dat` of the environment, or None.

    F853: this is what fixes the numbers a `frcmod` ends up with, more than
    the version of the binary that read it. Between AmberTools 24 and 26 the
    file goes from GAFF2 2.2.20 to 2.2.30, 110 lines of difference (measured
    2026-12-22). It is read from the file, as `mcpb.hoh_gaff2` does: there is
    no number written in the code.
    """
    import os

    name = "gaff2.dat" if str(ff).lower() == "gaff2" else "gaff.dat"
    root = Path(os.environ.get("AMBERHOME")
                or os.environ.get("CONDA_PREFIX") or ".")
    f = root / "dat" / "leap" / "parm" / name
    try:
        first = f.read_text(errors="replace").splitlines()[0]
    except (OSError, IndexError):
        return None
    return _match(first, _GAFF_DAT_VERSION)


def environment_fingerprint() -> dict:
    """What a set of parameters was generated with: the version of molechestra, of
    RDKit, of AmberTools/antechamber and the embedding seed.

    F11: two entries with the SAME key can come from different versions of
    antechamber (different AM1-BCC charges) or from another revised force
    field. Keeping it makes it possible to warn when what is being reused was
    not made with the current environment, instead of mixing parameters without
    anybody finding out.

    A field whose value could not be determined is `UNKNOWN_VERSION`, and one
    whose tool is not installed is None. Neither is ever free text (F851)."""
    import shutil

    from . import __version__

    fp = {"mdprep": __version__, "embed_seed": EMBED_SEED}
    try:
        import rdkit
        fp["rdkit"] = rdkit.__version__
    except Exception:                             # pragma: no cover - optional  # noqa: BLE001
        fp["rdkit"] = None
    try:
        import meeko
        fp["meeko"] = getattr(meeko, "__version__", UNKNOWN_VERSION)
    except Exception:                             # pragma: no cover - optional  # noqa: BLE001
        fp["meeko"] = None
    fp["antechamber"] = _antechamber_version(shutil.which)
    fp["gaff2_dat"] = gaff_dat_version("gaff2")
    return fp


#: F855: keys of a ligand `meta.json` that were Spanish. These files are
#: DISTRIBUTED (`cofactors/published/ligands/`): they are what somebody who
#: downloads molechestra reads to find out where the charges come from, and the
#: public version is 100 % English. New entries are written with the English
#: keys and an older library is translated on read, the same idea as
#: `state_keys` for `state.json` (F405, F854). Only KEYS, never values.
LIGAND_META_KEYS: dict[str, str] = {
    "origen": "source",
    "origen_url": "source_url",
    "origen_cita": "source_citation",
    "origen_doi": "source_doi",
    "origen_licencia": "source_licence",
    "compuesto": "compound",
    # set in memory by `find_ligand`, not stored, but it travels in the same
    # dictionary and `reading()` compares the two
    "publicado": "published",
}


def meta_in_english(meta: dict) -> dict:
    """A ligand `meta.json` with its keys in the current vocabulary (F855).

    Idempotent, and the key order is kept so that re-saving an entry does not
    reshuffle the file. Values are never touched: one that happens to read
    like an old key stays as it is.
    """
    if not isinstance(meta, dict):
        return meta
    return {LIGAND_META_KEYS.get(k, k) if isinstance(k, str) else k: v
            for k, v in meta.items()}


#: F892: keys of an entry of `cofactors/published/index.json` that were
#: Spanish. That file is the catalogue `--cofactor NAME` resolves and it SHIPS
#: inside the package, so it is read by whoever downloads molechestra. Same
#: mechanism as `LIGAND_META_KEYS`: the file is written in English and an
#: index from before today is translated on read. Only KEYS, never values.
PUBLISHED_INDEX_KEYS: dict[str, str] = {
    "descripcion": "description",
    "recomendado": "recommended",
    "retirado": "withdrawn",
    "cita": "citation",
}


def package_in_english(pkg: dict) -> dict:
    """An entry of `published/index.json` with its keys in the current
    vocabulary (F892). Idempotent and order-preserving, like
    `meta_in_english`."""
    if not isinstance(pkg, dict):
        return pkg
    return {PUBLISHED_INDEX_KEYS.get(k, k) if isinstance(k, str) else k: v
            for k, v in pkg.items()}


#: the fields that matter depending on what is being reused. The parameters are
#: computed by antechamber over `gaff2.dat` (F853: the file is what fixes the
#: numbers); the 3D geometry, by RDKit + meeko.
PARAM_FP_FIELDS = ("rdkit", "antechamber", "gaff2_dat", "embed_seed", "mdprep")
STRUCT_FP_FIELDS = ("rdkit", "meeko", "embed_seed", "mdprep")


def compare_fingerprints(stored: dict | None, current: dict,
                         fields: tuple[str, ...] = PARAM_FP_FIELDS) -> list[str]:
    """Fields in which today's environment differs from the one that generated
    the entry.

    A field that one of the two sides could not determine (`unknown_version`:
    None, the marker, or the garbage earlier versions wrote) is NOT a
    difference: nothing is known about it, and saying "it changed" would be
    claiming more than the data says (F851, F853)."""
    if not stored:
        return []
    return [k for k in fields
            if k in stored and stored.get(k) != current.get(k)
            and not unknown_version(stored.get(k))
            and not unknown_version(current.get(k))]


@contextlib.contextmanager
def _entry_lock(d: Path, timeout: float = 300.0):
    """Per-entry lock of the library (F16).

    Two runs in parallel with the same ligand entered `store_*` at the same
    time and one copied files while the other read them: the second one could
    take away a half-written .lib. The lock is a directory (mkdir is atomic on
    POSIX and on Windows) with the pid inside; if the process that took it does
    not exist any more, it is considered abandoned and recovered."""
    import os
    import time

    lock = Path(str(d) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if _lock_abandoned(lock):
                LOG.warning("params: abandoned lock in %s; recovering it",
                            lock.name)
                _remove_lock(lock)
                continue
            if time.time() - t0 > timeout:
                raise StageError(
                    f"[params] another run has had the entry {d.name} locked "
                    f"for more than {timeout:.0f}s.\n"
                    f"  If you are sure nothing is running, delete "
                    f"{lock}.")
            time.sleep(0.2)
    try:
        (lock / "pid").write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass
    try:
        yield
    finally:
        _remove_lock(lock)


# A lock older than this is taken to be from a run that no longer exists, even
# if the pid cannot be checked (containers, another user, Windows).
LOCK_STALE_S = 3600.0


def _lock_abandoned(lock: Path) -> bool:
    """Was the lock left behind by a process that is no longer there?"""
    import os
    import time

    try:
        if time.time() - lock.stat().st_mtime > LOCK_STALE_S:
            return True
    except OSError:
        return False
    try:
        pid = int((lock / "pid").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    if pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False          # it exists, it belongs to another user
    except OSError as e:
        # Windows: os.kill on a non-existent pid gives winerror 87
        return getattr(e, "winerror", None) == 87
    return False


def _remove_lock(lock: Path, timeout: float = 10.0) -> None:
    """F382: on Windows another process reading lock/pid (the abandoned-lock
    check) makes the unlink/rmdir fail for a moment. Swallowing that left the
    lock behind with the pid of a live process: every run, the holder
    included, waited up to LOCK_STALE_S. Now it retries, and says so if it
    really cannot."""
    import time
    t0 = time.time()
    while True:
        try:
            (lock / "pid").unlink(missing_ok=True)
            lock.rmdir()
            return
        except FileNotFoundError:
            return
        except OSError as e:
            if time.time() - t0 > timeout:
                LOG.warning("params: could not release the lock %s (%s); "
                            "delete it by hand if nothing is running.",
                            lock, e)
                return
            time.sleep(0.02)


#: suffixes of the sibling dirs `staged_entry` works with; they are never
#: entries, and the listings skip them
STAGING = ".staging-"
RETIRED = ".retired-"


def is_staging_name(name: str) -> bool:
    """Is this directory name a staging/retired leftover or a lock, not an
    entry?"""
    return STAGING in name or RETIRED in name or name.endswith(".lock")


def entry_lock(d: Path):
    """The per-entry lock, for READERS: copy the files of an entry under it
    and they all come from the same version (F381)."""
    return _entry_lock(Path(d))


def _rename(src: Path, dst: Path, timeout: float = 15.0) -> None:
    """os.rename with retries: on Windows a directory with a file open by
    another process (an unlocked reader, an antivirus) cannot be renamed for a
    moment. POSIX and the lab server's NTFS only need the plain rename (no chmod/utime,
    F113)."""
    import time
    t0 = time.time()
    while True:
        try:
            os.rename(src, dst)
            return
        except PermissionError:
            if time.time() - t0 > timeout:
                raise
            time.sleep(0.05)


def _clean_leftovers(final: Path) -> None:
    """Staging/retired dirs of this entry left by a run that died half-way.
    Only called under the entry lock, so nobody else is using them."""
    parent = final.parent
    if not parent.is_dir():
        return
    for p in parent.iterdir():
        if p.name.startswith(final.name + STAGING) \
                or p.name.startswith(final.name + RETIRED):
            shutil.rmtree(p, ignore_errors=True)


class EntryChanged(Exception):
    """Raised inside `staged_entry` to drop the staged copy without error
    (the entry was rewritten by another run in the meantime)."""


@contextlib.contextmanager
def staged_entry(final: Path, *, from_current: bool = False):
    """THE way to write an entry of the library (F379).

    Under the per-entry lock, the caller writes the WHOLE entry into a sibling
    dir ``<final>.staging-<pid>`` (yielded); at the end the old entry is renamed
    to ``.retired-<pid>``, the staging dir to ``final`` and the retired one is
    deleted. A reader under the same lock sees the old entry or the new one,
    never a mixture; one without the lock at worst finds no entry for a moment
    (a cache miss), never old and new files under one meta.json. Only mkdir,
    rename and unlink: nothing that the lab server's NTFS refuses (F113).

    ``from_current`` starts the staging dir as a copy of the current entry (to
    replace a few files of it). If the body raises, the staging dir is dropped
    and the old entry stays as it was; `EntryChanged` is swallowed."""
    final = Path(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    with _entry_lock(final):
        _clean_leftovers(final)
        tmp = final.parent / f"{final.name}{STAGING}{os.getpid()}"
        tmp.mkdir()
        try:
            if from_current and final.is_dir():
                for f in final.iterdir():
                    if f.is_file():
                        copy_file(f, tmp / f.name)
            yield tmp
        except EntryChanged:
            shutil.rmtree(tmp, ignore_errors=True)
            return
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        old = final.parent / f"{final.name}{RETIRED}{os.getpid()}"
        if final.exists():
            _rename(final, old)
        try:
            _rename(tmp, final)
        except BaseException:
            if old.exists() and not final.exists():
                _rename(old, final)          # put the old one back
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        shutil.rmtree(old, ignore_errors=True)


def update_entry(final: Path, files: dict, *,
                 guard: tuple[str, str] | None = None) -> bool:
    """Replaces some files of an existing entry through `staged_entry`.

    ``files`` maps a name to the source Path or to the text to write. With
    ``guard=(name, text)`` nothing is written if that file of the current
    entry no longer has that text (another run rewrote the entry after the
    caller read it): returns False. If every file already has that content it
    does nothing and returns True."""
    final = Path(final)

    def same(name, v) -> bool:
        # text is compared as text (write_text/read_text translate newlines
        # on Windows), files byte by byte
        try:
            if isinstance(v, Path):
                return (final / name).read_bytes() == v.read_bytes()
            return (final / name).read_text(encoding="utf-8") == str(v)
        except OSError:
            return False

    with _entry_lock(final):
        if guard and not same(*guard):
            return False
        if all(same(n, v) for n, v in files.items()):
            return True
    done = False
    with staged_entry(final, from_current=True) as tmp:
        if guard and not same(*guard):     # rewritten between the two locks
            raise EntryChanged
        for name, v in files.items():
            if isinstance(v, Path):
                copy_file(v, tmp / name)
            else:
                (tmp / name).write_text(str(v), encoding="utf-8")
        done = True
    return done


def _writable(d: Path) -> bool:
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / ".molechestra_write_test"
        probe.write_text("x", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


@dataclass
class LigandEntry:
    key: str
    dir: Path
    meta: dict

    def file(self, suffix: str) -> Path:
        res = self.meta.get("resname", "LIG")
        return self.dir / f"{res}{suffix}"

    @property
    def complete(self) -> bool:
        return all(f.exists() and f.stat().st_size > 0
                   for f in (self.file(".mol2"), self.file(".frcmod"),
                             self.file(".lib")))


#: the three files 'ligprep' produces and that the library keeps as they are
STRUCT_FILES = ("lig.sdf", "lig_ref.pdb", "lig.pdbqt")


@dataclass
class StructureEntry:
    """3D geometry of a ligand generated from SMILES ('ligprep' stage)."""
    key: str
    dir: Path
    meta: dict

    def file(self, name: str) -> Path:
        return self.dir / name

    @property
    def complete(self) -> bool:
        return all(self.file(n).exists() and self.file(n).stat().st_size > 0
                   for n in STRUCT_FILES)


class ParamLibrary:
    """Access to the parameter library (reading + writing)."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root else self._default_root()
        self.explicit = bool(root)

    # ---- location ------------------------------------------------------ #
    @staticmethod
    def _default_root() -> Path:
        env = getenv("MOLECHESTRA_PARAMS_DIR")
        if env:
            return Path(env).expanduser()
        if _writable(PACKAGED):
            return PACKAGED
        return HOME_LIB

    @property
    def ligands_dir(self) -> Path:
        return self.root / "ligands"

    @property
    def cofactors_dir(self) -> Path:
        return self.root / "cofactors"

    @property
    def structures_dir(self) -> Path:
        return self.root / "structures"

    def _ensure(self, d: Path) -> Path:
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise StageError(
                f"[params] cannot write in the library {d}: {e}\n"
                "  Use --params-dir DIR or export MOLECHESTRA_PARAMS_DIR=DIR "
                "to a writable directory.") from e
        return d

    # ---- keys ---------------------------------------------------------- #
    @staticmethod
    def ligand_key(*, resname: str, charge: int, ff: str,
                   smiles: str | None = None,
                   ref_pdb: Path | None = None) -> tuple[str, dict]:
        """Canonical key of the ligand + the data that justify it.

        The InChIKey is preferred (it identifies the molecule, not the file). If
        RDKit is not available or the SMILES is missing, it falls back to the
        sha256 of the reference PDB -> it is still reproducible inside the
        pipeline (the geometry is derived from the SMILES with a fixed seed) but
        it is less general.
        """
        ident, kind = None, None
        if smiles:
            try:
                from rdkit import Chem
                m = Chem.MolFromSmiles(smiles)
                if m is not None:
                    ident = Chem.MolToInchiKey(m)
                    kind = "inchikey"
            except Exception as e:  # noqa: BLE001 - RDKit/InChI optional here
                LOG.debug("paramcache: no InChIKey (%s)", e)
        if ident is None and ref_pdb and Path(ref_pdb).exists():
            h = hashlib.sha256(Path(ref_pdb).read_bytes()).hexdigest()[:20]
            ident, kind = h, "sha256(ref_pdb)"
        if ident is None:
            raise PreflightError(
                "[params] the ligand cannot be identified for the library "
                "(neither SMILES nor a reference PDB). Use --no-param-cache to "
                "parameterise without the cache.")
        q = f"q{'m' if charge < 0 else 'p'}{abs(int(charge))}"
        key = f"{resname}-{ident}-{q}-{ff}"
        return key, {"ident": ident, "ident_kind": kind, "resname": resname,
                     "charge": int(charge), "ff": ff, "smiles": smiles}

    # ---- ligands ------------------------------------------------------- #
    def find_ligand(self, key: str) -> LigandEntry | None:
        """Entry of the ligand: the local cache first, else the published one.

        The local one wins on purpose: if somebody re-parameterised with
        --refresh-params, theirs is the version that has to be used.
        """
        d = self.ligands_dir / key
        published = False
        if not (d / "meta.json").exists():
            pub = PUBLISHED_LIGANDS / key
            if (pub / "meta.json").exists():
                d, published = pub, True
        meta_f = d / "meta.json"
        if not meta_f.exists():
            return None
        try:
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            LOG.warning("params: unreadable meta.json in %s (%s); the entry is "
                        "ignored", d, e)
            return None
        meta = meta_in_english(meta)             # F855
        if published:
            meta = dict(meta)
            meta["published"] = True
        entry = LigandEntry(key=key, dir=d, meta=meta)
        if not entry.complete:
            LOG.warning("params: the entry '%s' is incomplete (mol2/frcmod/lib "
                        "missing); it is parameterised again.", key)
            return None
        if published:
            # the "another environment" warning makes sense for what the user
            # generated, not for what comes in the package: it would always
            # fire
            LOG.info("params: PUBLISHED ligand that comes with molechestra (%s). "
                     "Charges: %s. Source: %s",
                     key, meta.get("charges_from", "see meta.json"),
                     meta.get("source_citation", meta.get("source", "-")))
            return entry
        different = compare_fingerprints(meta.get("env"),
                                         environment_fingerprint(),
                                         PARAM_FP_FIELDS)
        if different:
            old = meta.get("env", {})
            new = environment_fingerprint()
            LOG.warning(
                "params: '%s' was parameterised with ANOTHER environment (%s). "
                "It is reused anyway, but if you compare energies between "
                "systems it is better to redo it with --refresh-params.", key,
                "; ".join(f"{k}: {old.get(k)} -> {new.get(k)}"
                          for k in different))
        return entry

    def store_ligand(self, key: str, meta: dict, *, mol2: Path, frcmod: Path,
                     lib: Path) -> LigandEntry:
        d = self._ensure(self.ligands_dir) / key
        res = meta.get("resname", "LIG")
        for src in (mol2, frcmod, lib):
            src = Path(src)
            if not src.exists() or src.stat().st_size == 0:
                raise StageError(f"[params] cannot save '{key}': {src.name} is "
                                 f"missing")
        meta = dict(meta)
        meta.setdefault("resname", res)
        meta["key"] = key
        meta["stored_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        meta["atom_names"] = _mol2_atom_names(Path(mol2))
        meta["n_atoms"] = len(meta["atom_names"])
        meta["env"] = environment_fingerprint()
        with staged_entry(d) as tmp:                       # F379
            for src, suffix in ((mol2, ".mol2"), (frcmod, ".frcmod"),
                                (lib, ".lib")):
                copy_file(src, tmp / f"{res}{suffix}")
            (tmp / "meta.json").write_text(json.dumps(meta, indent=2),
                                           encoding="utf-8")
        LOG.info("params: ligand saved in the library -> %s", d)
        return LigandEntry(key=key, dir=d, meta=_json_roundtrip(meta))

    def restore_ligand(self, entry: LigandEntry, *, mol2: Path, frcmod: Path,
                       lib: Path) -> None:
        """Copies the saved files to the work dir with the canonical names,
        under the entry lock (F381)."""
        with self.reading(entry.dir, entry.meta, "published"):
            for dst, suffix in ((mol2, ".mol2"), (frcmod, ".frcmod"),
                                (lib, ".lib")):
                copy_file(entry.file(suffix), Path(dst))

    @contextlib.contextmanager
    def reading(self, d: Path, meta: dict | None, *added: str):
        """Lock of a LOCAL entry while it is copied (the published ones, inside
        the package, are not written by runs). If its meta.json is no longer
        the one `find_*` read, another run rewrote it in between: abort rather
        than mix what was decided with the old meta and the new files."""
        d = Path(d)
        if d.resolve().parent.parent != self.root.resolve():
            yield
            return
        with _entry_lock(d):
            if meta is not None:
                try:
                    now = meta_in_english(json.loads(
                        (d / "meta.json").read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    now = None
                was = {k: v for k, v in _json_roundtrip(meta).items()
                       if k not in added}
                if now != was:
                    raise StageError(
                        f"[params] the library entry {d.name} was rewritten "
                        f"by another run while this one was reading it.\n"
                        f"  Run the stage again: it will take the new one.")
            yield

    def list_ligands(self) -> list[LigandEntry]:
        out = []
        if not self.ligands_dir.exists():
            return out
        for d in sorted(self.ligands_dir.iterdir()):
            if d.is_dir() and not is_staging_name(d.name):
                e = self.find_ligand(d.name)
                if e:
                    out.append(e)
        return out

    # ---- 3D geometries of the ligand (SMILES -> 3D) -------------------- #
    @staticmethod
    def structure_key(*, smiles: str, seed: int) -> tuple[str | None, dict]:
        """Key of the GEOMETRY: InChIKey + embedding seed.

        It carries neither resname nor force field because the geometry does
        not depend on them: lig_ref.pdb always comes out with resname LIG and
        antechamber renames it afterwards with -rn. It does carry the seed,
        because ETKDGv3 gives another conformer when it changes.

        It returns key=None if RDKit cannot give an InChIKey (then it is not
        cached, but the conversion is done anyway).
        """
        from rdkit import Chem

        m = Chem.MolFromSmiles(smiles)
        if m is None:
            raise PreflightError(
                f"[ligprep] RDKit could not parse the SMILES: {smiles!r}")
        meta = {"smiles": smiles, "seed": int(seed),
                "formal_charge": Chem.GetFormalCharge(m)}
        try:
            ident = Chem.MolToInchiKey(m)
        except Exception as e:  # noqa: BLE001 - InChI support is optional
            LOG.debug("paramcache: no InChIKey (%s)", e)
            ident = None
        if not ident:
            return None, meta
        meta["inchikey"] = ident
        return f"{ident}-s{int(seed)}", meta

    def find_structure(self, key: str) -> StructureEntry | None:
        d = self.structures_dir / key
        meta_f = d / "meta.json"
        if not meta_f.exists():
            return None
        try:
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            LOG.warning("params: unreadable meta.json in %s (%s); the entry is "
                        "ignored", d, e)
            return None
        entry = StructureEntry(key=key, dir=d, meta=meta)
        if not entry.complete:
            LOG.warning("params: the geometry '%s' is incomplete "
                        "(sdf/pdb/pdbqt missing); it is regenerated from the "
                        "SMILES.", key)
            return None
        different = compare_fingerprints(meta.get("env"),
                                         environment_fingerprint(),
                                         STRUCT_FP_FIELDS)
        if different:
            old = meta.get("env", {})
            new = environment_fingerprint()
            LOG.warning(
                "params: the geometry '%s' was generated with ANOTHER "
                "environment (%s). It is reused anyway; to redo it, "
                "--refresh-struct.", key,
                "; ".join(f"{k}: {old.get(k)} -> {new.get(k)}"
                          for k in different))
        return entry

    def store_structure(self, key: str, meta: dict, *, sdf: Path,
                        ref_pdb: Path, pdbqt: Path) -> StructureEntry:
        d = self._ensure(self.structures_dir) / key
        for src in (sdf, ref_pdb, pdbqt):
            src = Path(src)
            if not src.exists() or src.stat().st_size == 0:
                raise StageError(f"[ligprep] cannot save the geometry "
                                 f"'{key}': {src.name} is missing")
        meta = dict(meta)
        meta["key"] = key
        meta["stored_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        meta["env"] = environment_fingerprint()
        with staged_entry(d) as tmp:                       # F379
            for src, name in zip((sdf, ref_pdb, pdbqt), STRUCT_FILES):
                copy_file(src, tmp / name)
            (tmp / "meta.json").write_text(json.dumps(meta, indent=2),
                                           encoding="utf-8")
        LOG.info("params: geometry saved in the library -> %s", d)
        return StructureEntry(key=key, dir=d, meta=_json_roundtrip(meta))

    def restore_structure(self, entry: StructureEntry, *, sdf: Path,
                          ref_pdb: Path, pdbqt: Path) -> None:
        """Copies the saved geometry to the work dir with the canonical
        names, under the entry lock (F381)."""
        with self.reading(entry.dir, entry.meta):
            for dst, name in zip((sdf, ref_pdb, pdbqt), STRUCT_FILES):
                copy_file(entry.file(name), Path(dst))

    def list_structures(self) -> list[StructureEntry]:
        out = []
        if not self.structures_dir.exists():
            return out
        for d in sorted(self.structures_dir.iterdir()):
            if d.is_dir() and not is_staging_name(d.name):
                e = self.find_structure(d.name)
                if e:
                    out.append(e)
        return out

    # ---- cofactors ----------------------------------------------------- #
    @staticmethod
    def cofactor_key(*, resname: str, charge: int, ff: str,
                     n_atoms: int | None = None) -> str:
        """Key a cofactor parameterised automatically is saved under.

        It identifies the SPECIES, not the file: resname + charge + force field
        (+ number of heavy atoms, which tells truncated ones from complete
        ones). Changing any of those gives a different key -> it is
        parameterised again."""
        q = f"q{'m' if charge < 0 else 'p'}{abs(int(charge))}"
        base = f"{resname.lower()}-{q}-{ff}"
        return f"{base}-n{n_atoms}" if n_atoms else base

    def find_cofactor_aliased(self, *, resname: str, charge: int, ff: str,
                              n_atoms: int | None) -> tuple[dict | None, str]:
        """Looks for an already parameterised cofactor, accepting that it may
        be stored under ANOTHER resname of the same species.

        The problem it solves: the key carries the resname, so the NADPH stored
        as 'ndp-...' was not found if this run calls it 'NAP' or 'NPH', and the
        same molecule was parameterised again (minutes of sqm).

        The identity is NOT decided by the name: the charge, the force field
        and the number of atoms are required to match, and the two names have
        to be the same species according to the CCD table (cofactor_aliases).
        With that, reusing is safe: the parameters do not depend on the name of
        the residue.

        It returns (entry, resname_it_is_stored_under)."""
        from . import cofactor_aliases as ca

        # 1) the exact key
        key = self.cofactor_key(resname=resname, charge=charge, ff=ff,
                                n_atoms=n_atoms)
        entry = self.find_cofactor(key)
        if entry:
            return entry, resname.upper()

        # 2) the other names of the same species
        for alias in ca.alias_of(resname):
            if alias.upper() == resname.upper():
                continue
            alt = self.cofactor_key(resname=alias, charge=charge, ff=ff,
                                    n_atoms=n_atoms)
            entry = self.find_cofactor(alt)
            if entry and not entry.get("placeholder"):
                LOG.info("params: the cofactor is in the library as '%s' (%s) "
                         "and this run calls it '%s'. It is the same species "
                         "(%s), so it is REUSED and its resname is adjusted; "
                         "it is not parameterised again.",
                         alt, alias, resname.upper(), ca.describe(resname))
                return entry, (entry.get("lib_resname") or alias).upper()
        return None, resname.upper()

    def find_cofactor(self, name: str) -> dict | None:
        """Looks for a cofactor package by name. First in the library; then,
        for compatibility, the loose files <name>.prep/.frcmod/.map that come
        with the package (e.g. 'nadph')."""
        d = self.cofactors_dir / name
        meta_f = d / "meta.json"
        if meta_f.exists():
            try:
                meta = json.loads(meta_f.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as e:
                raise StageError(f"[params] unreadable meta.json in {d}: {e}")
            resolved = {k: (str(d / v) if v else None)
                        for k, v in meta.get("files", {}).items()}
            meta["resolved"] = resolved
            meta["dir"] = str(d)
            return meta

        # PUBLISHED packages that come with molechestra (from the literature)
        for pkg in published_packages():
            if pkg.get("name") == name:
                if not pkg.get("usable", True):
                    LOG.warning(
                        "params: the published package '%s' is marked as NOT "
                        "USABLE as it is. %s", name, pkg.get("note", ""))
                return pkg
        for pkg in published_packages(include_retired=True):
            if pkg.get("name") == name and pkg.get("withdrawn"):
                raise StageError(
                    f"[params] the published package '{name}' is WITHDRAWN "
                    f"from the library until it is checked: {pkg['withdrawn']}\n"
                    f"  The files are still in {PUBLISHED} (README.md). "
                    f"Without --cofactor, molechestra parameterises the cofactor "
                    f"from the crystal with its own RESP.")

        # fallback: loose files <name>.* in the library or in the package
        for base in (self.root, PACKAGED):
            prep = base / f"{name}.prep"
            lib = base / f"{name}.lib"
            if prep.exists() or lib.exists():
                files = {
                    "prep": str(prep) if prep.exists() else None,
                    "lib": str(lib) if lib.exists() else None,
                    "frcmod": str(base / f"{name}.frcmod")
                    if (base / f"{name}.frcmod").exists() else None,
                    "map": str(base / f"{name}.map")
                    if (base / f"{name}.map").exists() else None,
                }
                side = _sidecar(base / f"{name}.json")
                return {"name": name, "dir": str(base), "resolved": files,
                        "lib_resname": side.get("lib_resname"),
                        "charge": side.get("charge"),
                        "reactive": side.get("reactive"),
                        "note": side.get("note", ""),
                        "placeholder": _looks_placeholder_files(files),
                        "source": "loose files <name>.prep/.frcmod/.map"}
        return None

    def store_cofactor(self, name: str, *, prep: Path | None = None,
                       lib: Path | None = None, frcmod: Path | None = None,
                       cof_map: Path | None = None, mol2: Path | None = None,
                       lib_resname: str | None = None,
                       charge: float | None = None,
                       reactive: str | None = None,
                       note: str = "") -> Path:
        if not (prep or lib):
            raise PreflightError(
                "[params] registering a cofactor needs --cofactor-prep FILE "
                "or --cofactor-lib FILE.")
        d = self._ensure(self.cofactors_dir) / name
        todo = []
        for src, kind, suffix in ((prep, "prep", ".prep"), (lib, "lib", ".lib"),
                                  (frcmod, "frcmod", ".frcmod"),
                                  (cof_map, "map", ".map"),
                                  (mol2, "mol2", ".mol2")):
            if not src:
                continue
            src = Path(src)
            if not src.exists() or src.stat().st_size == 0:
                raise PreflightError(f"[params] {kind}: does not exist or is "
                                     f"empty -> {src}")
            todo.append((src, kind, f"{name}{suffix}"))
        # F379: staged and swapped in whole, under the lock. A source inside
        # the old entry (re-registering from the library's own files) is still
        # there while the new one is staged.
        with staged_entry(d) as tmp:
            files: dict[str, str] = {}
            for src, kind, dst_name in todo:
                copy_file(src, tmp / dst_name)
                files[kind] = dst_name
            meta = {
                "name": name,
                "kind": "cofactor",
                "files": files,
                "lib_resname": lib_resname,
                "charge": charge,
                "reactive": reactive,
                "note": note,
                "stored_at": datetime.now().astimezone().isoformat(
                    timespec="seconds"),
                "env": environment_fingerprint(),
                "placeholder": _looks_placeholder(tmp),
            }
            (tmp / "meta.json").write_text(json.dumps(meta, indent=2),
                                           encoding="utf-8")
        LOG.info("params: cofactor '%s' registered in %s", name, d)
        return d

    def list_cofactors(self) -> list[dict]:
        out = list(published_packages())
        if self.cofactors_dir.exists():
            for d in sorted(self.cofactors_dir.iterdir()):
                if d.is_dir() and not is_staging_name(d.name) \
                        and (d / "meta.json").exists():
                    m = self.find_cofactor(d.name)
                    if m:
                        out.append(m)
        known = {m.get("name") for m in out}
        for base in (self.root, PACKAGED):
            if not base.exists():
                continue
            for f in sorted(base.glob("*.prep")) + sorted(base.glob("*.lib")):
                if f.stem not in known:
                    known.add(f.stem)
                    m = self.find_cofactor(f.stem)
                    if m:
                        out.append(m)
        return out

    def remove(self, name: str) -> bool:
        """Deletes an entry of the library.

        F16: it only deleted the directories; a cofactor registered as LOOSE
        files (<name>.prep/.frcmod/.map in the root) survived the --remove and
        was still resolved with --cofactor <name>, so 'I deleted it' was not
        true. Now those are deleted too, and NEVER the ones that come inside
        the installed package (those are not the user's)."""
        for d in (self.ligands_dir / name, self.cofactors_dir / name,
                  self.structures_dir / name):
            if d.exists():
                # F379: under the lock, and out of sight first (a reader never
                # copies from a half-deleted entry)
                with _entry_lock(d):
                    if d.exists():
                        gone = d.parent / f"{d.name}{RETIRED}{os.getpid()}"
                        _rename(d, gone)
                        shutil.rmtree(gone)
                LOG.info("params: %s deleted", d)
                return True

        loose = [f for f in (self.root / f"{name}{ext}"
                             for ext in (".prep", ".lib", ".frcmod", ".map",
                                         ".json", ".mol2"))
                 if f.exists()]
        if loose:
            for f in loose:
                f.unlink()
            LOG.info("params: the loose files of '%s' deleted (%s)",
                     name, ", ".join(f.name for f in loose))
            return True

        in_package = [f for f in (PACKAGED / f"{name}{ext}"
                                  for ext in (".prep", ".lib", ".frcmod",
                                              ".map"))
                      if f.exists()]
        if in_package:
            raise PreflightError(
                f"[params] '{name}' comes INSIDE the molechestra package "
                f"({PACKAGED}), not from your library: it is not deleted from "
                f"here.\n"
                f"  If you want to replace it, register yours with "
                f"'molechestra params --add {name} ...' (it takes priority).")
        return False


# --------------------------------------------------------------------------- #
def _json_roundtrip(meta: dict) -> dict:
    """The meta as it reads back from meta.json (tuples -> lists...)."""
    return json.loads(json.dumps(meta))


def _mol2_atom_names(mol2_path: Path) -> list[str]:
    from .mol2io import names
    return names(mol2_path)


def _sidecar(path: Path) -> dict:
    """Optional metadata of a cofactor stored as loose files: <name>.json with
    lib_resname / charge / reactive / note."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError) as e:
        LOG.warning("params: %s is unreadable (%s); it is ignored", path.name, e)
        return {}


def _looks_placeholder_files(files: dict) -> bool:
    for kind, path in files.items():
        if kind in ("prep", "frcmod") and path:
            try:
                if "PLACEHOLDER" in Path(path).read_text(
                        encoding="utf-8", errors="replace")[:4000].upper():
                    return True
            except OSError:
                continue
    return False


def _looks_placeholder(d: Path) -> bool:
    for f in d.glob("*"):
        if f.suffix in (".prep", ".frcmod"):
            try:
                if "PLACEHOLDER" in f.read_text(encoding="utf-8",
                                                errors="replace")[:4000].upper():
                    return True
            except OSError:
                continue
    return False


# --------------------------------------------------------------------------- #
# Resolution of --cofactor NAME -> equivalent flags                            #
# --------------------------------------------------------------------------- #
def resolve_cofactor_args(args) -> None:
    """If the user passed `--cofactor NAME`, it fills in the cofactor flags
    (prep/lib/frcmod/map/lib-resname) from the library, WITHOUT overwriting
    whatever was passed explicitly from the console."""
    name = getattr(args, "cofactor", None)
    if not name:
        return
    lib = ParamLibrary(getattr(args, "params_dir", None))
    pkg = lib.find_cofactor(name)
    if pkg is None:
        available = [c.get("name") for c in lib.list_cofactors()]
        raise PreflightError(
            f"--cofactor '{name}': it is not in the parameter library "
            f"({lib.root}).\n"
            f"  Available: {available or '(none)'}\n"
            f"  Register it once with:\n"
            f"    molechestra params --add {name} --cofactor-prep X.prep "
            f"--cofactor-frcmod X.frcmod --cofactor-map X.map "
            f"--cofactor-lib-resname RES")
    res = pkg.get("resolved", {})
    _fill(args, "cofactor_prep", res.get("prep"))
    _fill(args, "cofactor_lib", res.get("lib"))
    _fill(args, "cofactor_frcmod", res.get("frcmod"))
    _fill(args, "cofactor_map", res.get("map"))
    _fill(args, "cofactor_lib_resname", pkg.get("lib_resname"))
    _fill(args, "cof_reactive", pkg.get("reactive"))
    # provenance: 'tleap' reads it to warn about mixing force field families,
    # and it ends up in state.json (it is a sentence of the methods section).
    if pkg.get("ff_origin"):
        args.cofactor_ff_origin = pkg.get("ff_origin")
    # `citation` is what a PUBLISHED package carries (F892); an entry of the
    # local library still writes `cita`, whose vocabulary is another job.
    if pkg.get("citation") or pkg.get("cita"):
        args.cofactor_citation = pkg.get("citation") or pkg.get("cita")
    LOG.info("params: cofactor '%s' resolved from the library (%s)",
             name, pkg.get("dir"))
    if pkg.get("placeholder"):
        LOG.warning("params: CAREFUL - the package '%s' contains PLACEHOLDERS "
                    "(not real parameters). tleap will fail or give meaningless "
                    "numbers until you put the real files in.", name)


def _fill(args, attr: str, value) -> None:
    if value and getattr(args, attr, None) in (None, ""):
        setattr(args, attr, value)


# --------------------------------------------------------------------------- #
# `molechestra params` subcommand                                                   #
# --------------------------------------------------------------------------- #
def params_cmd(ctx) -> None:
    a = ctx.args
    lib = ParamLibrary(getattr(a, "params_dir", None))

    if getattr(a, "add", None):
        lib.store_cofactor(
            a.add,
            prep=getattr(a, "cofactor_prep", None),
            lib=getattr(a, "cofactor_lib", None),
            frcmod=getattr(a, "cofactor_frcmod", None),
            cof_map=getattr(a, "cofactor_map", None),
            lib_resname=getattr(a, "cofactor_lib_resname", None),
            charge=getattr(a, "cofactor_charge", None),
            reactive=getattr(a, "cof_reactive", None),
            note=getattr(a, "note", "") or "")
        print(f"Cofactor '{a.add}' registered. You can now use: "
              f"--cofactor {a.add}")
        return

    if getattr(a, "publish_residues", None) is not None:
        from .modres_param import published_dir, publish
        done = publish(a, a.publish_residues or None)
        print(f"Published {len(done)} residue(s) in {published_dir()}:")
        for k in done:
            print(f"  - {k}")
        print("Check the README of that folder: what is published is "
              "distributed with molechestra.")
        return

    if getattr(a, "add_ligand", None):
        _add_ligand(a, lib, a.add_ligand)
        return

    if getattr(a, "remove", None):
        if lib.remove(a.remove):
            print(f"'{a.remove}' deleted from {lib.root}")
        else:
            raise PreflightError(
                f"params --remove '{a.remove}': it does not exist in "
                f"{lib.root}")
        return

    # default: list
    print(f"Parameter library: {lib.root}")
    if lib.root == PACKAGED:
        print("  (= the cofactor folder of the package; override with "
              "--params-dir or MOLECHESTRA_PARAMS_DIR)")
    print()
    ligs = lib.list_ligands()
    print(f"Parameterised ligands ({len(ligs)}):")
    if not ligs:
        print("  (none yet; they are saved on their own when running "
              "'molechestra param')")
    for e in ligs:
        m = e.meta
        print(f"  - {e.key}")
        print(f"      resname={m.get('resname')} charge={m.get('charge'):+d} "
              f"ff={m.get('ff')} atoms={m.get('n_atoms')} "
              f"stored={m.get('stored_at', '?')}")
        if m.get("smiles"):
            print(f"      SMILES: {m['smiles']}")
    print()
    structs = lib.list_structures()
    print(f"3D geometries saved from SMILES ({len(structs)}):")
    if not structs:
        print("  (none; they are saved on their own when running "
              "'molechestra ligprep', or "
              'preload them with  molechestra params --add-ligand "SMILES")')
    for e in structs:
        m = e.meta
        print(f"  - {e.key}")
        print(f"      charge={m.get('formal_charge', 0):+d} "
              f"atoms={m.get('n_atoms')} seed={m.get('seed')} "
              f"stored={m.get('stored_at', '?')}")
        if m.get("smiles"):
            print(f"      SMILES: {m['smiles']}")
    print()
    cofs = lib.list_cofactors()
    published = [c for c in cofs if c.get("published")]
    own = [c for c in cofs if not c.get("published")]

    print(f"PUBLISHED cofactor parameters that molechestra brings ({len(published)}):")
    if not published:
        print("  (none)")
    for c in published:
        if not c.get("usable", True):
            mark = "  [NOT USABLE AS IT IS]"
        elif c.get("recommended"):
            mark = "  [RECOMMENDED]"
        else:
            mark = ""
        print(f"  - {c.get('name'):<22} {c.get('description', '')}{mark}")
        print(f"      unit={c.get('lib_resname')} "
              f"charge={c.get('charge'):+d} atoms={c.get('n_atoms')} "
              f"reactive={c.get('reactive')}")
        if c.get("citation"):
            print(f"      cite: {c['citation']}")
        if c.get("note"):
            print(f"      note: {c['note']}")
    print("  Detail, level of theory and comparison with our AM1-BCC: "
          f"{PUBLISHED / 'README.md'}")
    print()

    print(f"Cofactors of the local library ({len(own)}):")
    if not own:
        print("  (none; the 'param' stage saves them on its own, or register "
              "them with molechestra params --add NAME ...)")
    for c in own:
        flag = "  [PLACEHOLDER]" if c.get("placeholder") else ""
        print(f"  - {c.get('name')}  resname_lib={c.get('lib_resname')} "
              f"charge={c.get('charge')}{flag}")
        for kind, path in (c.get("resolved") or {}).items():
            if path:
                print(f"      {kind:<7} {path}")

    print()
    from .modres_param import LEVEL_DESC as _LEVEL_DESC
    from .modres_param import retired as _pub_super
    from .modres_param import published_dir
    from .modres_param import published as _pub_res
    pubres = _pub_res()
    print(f"Modified amino acids that molechestra brings ({len(pubres)}):")
    if not pubres:
        print("  (none yet)")
    for r in pubres:
        level = r.get("nivel") or r.get("charge_model") or "?"
        mark = "***" if level == "resp" else "   "
        print(f"  -{mark}{r.get('unidad')}  {r.get('descripcion', '')}")
        print(f"      level={level} ({r.get('nivel_desc') or _LEVEL_DESC.get(level, '?')})")
        qm = r.get("qm") or {}
        if qm:
            print(f"      {qm.get('nivel_teoria')} | {qm.get('ajuste')}")
            print(f"      geometry={qm.get('geometria')} | "
                  f"backbone fixed to ff14SB: "
                  f"{', '.join(qm.get('esqueleto_fijado') or [])}")
        print(f"      charge={r.get('carga'):+d} {r.get('ff')} "
              f"backbone={r.get('protein_ff')}"
              + ("" if qm else
                 f" charges={'crystal geometry' if r.get('sqm') == 'sp' else 'optimised geometry'}"))
        if r.get("mejor_publicado"):
            print(f"      CAREFUL: there is a published set of a higher level "
                  f"-> {r['mejor_publicado']}")
    withdrawn = _pub_super()
    if withdrawn:
        print(f"  Withdrawn because of a more accurate level ({len(withdrawn)}); "
              f"they come back by recomputing, see index.json:")
        for b in withdrawn:
            print(f"      {b.get('key')} (level '{b.get('nivel')}') -> "
                  f"{b.get('nivel_nuevo')}")
    print(f"  Recipe, level of theory and published alternatives: "
          f"{published_dir() / 'README.md'}")
    print()
    resid_dir = lib.root / "residues"
    stored = sorted(d for d in resid_dir.iterdir()
                    if d.is_dir() and not is_staging_name(d.name)) \
        if resid_dir.exists() else []
    print(f"Modified amino acids parameterised on this machine "
          f"({len(stored)}):")
    if not stored:
        print("  (none; the 'param' stage saves them on its own when the chain "
              "brings one that does not come with the package. Catalogue: "
              "--modres)")
    for d in stored:
        try:
            m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            m = {}
        print(f"  - {d.name}")
        if m:
            print(f"      unit={m.get('unidad')} variant={m.get('variante')} "
                  f"charge={m.get('carga'):+d} {m.get('ff')}/"
                  f"{m.get('charge_model')} backbone={m.get('protein_ff')} "
                  f"correction={m.get('correccion_carga')} e")

    if getattr(a, "cofactor_names", False):
        _print_cofactor_names()
    if getattr(a, "modres", False):
        _print_modres()
    if getattr(a, "reactions", False):
        _print_reactions()
    if getattr(a, "covalent", False):
        _print_covalent()


def _print_covalent() -> None:
    """`molechestra params --covalent`: covalently bound cofactors."""
    import textwrap

    from . import covalent

    print()
    print("Cofactors that can come COVALENTLY BOUND to the chain.")
    print("molechestra detects them from the _struct_conn of the mmCIF (never from")
    print("geometry: a short contact is not a bond) and builds ONE single")
    print("unit with the residue and the cofactor together, so that the")
    print("parameters of the junction come from the molecule itself.")
    print("With --no-covalent it is treated as a loose cofactor.")
    print()
    for u in covalent.CATALOGUE:
        print(f"  {u.name}")
        print(f"        {'/'.join(u.cofactor[:4])}@{u.cof_atom} - "
              f"{'/'.join(u.residue[:3])}@{'/'.join(u.res_atom)} "
              f"-> unit {u.resname}")
        if u.families:
            for line in textwrap.wrap("enzymes: " + "; ".join(u.families), 70):
                print(f"        {line}")
        if u.note:
            for line in textwrap.wrap(u.note, 70):
                print(f"        ! {line}")
        if u.citation:
            for line in textwrap.wrap(covalent.CITATIONS[u.citation], 70):
                print(f"        ref: {line}")
        print()


def _print_reactions() -> None:
    """`molechestra params --reactions`: the catalogue of reactions."""
    import textwrap

    from . import reactions

    print()
    print("Reactions that molechestra can translate into geometry.")
    print("With --reaction NAME the reactive atom of the cofactor, the one of "
          "the")
    print("ligand (through SMARTS), the catalytic residue and the NAC "
          "criterion come")
    print("out on their own. What you pass by hand always wins.")
    print()
    for r in reactions.CATALOGUE:
        print(f"  {r.name}")
        for line in textwrap.wrap(r.description, 70):
            print(f"        {line}")
        if r.alias:
            print(f"        alias: {', '.join(r.alias)}")
        for line in textwrap.wrap("enzymes: " + "; ".join(r.families), 70):
            print(f"        {line}")
        if r.expected_cofactor:
            print(f"        cofactor: {', '.join(r.expected_cofactor)}")
        if r.expected_modres:
            print(f"        modified residue: "
                  f"{', '.join(r.expected_modres)}")
        for c in r.criteria:
            ang = (f", angle {c.angle[0]:.0f}-{c.angle[1]:.0f} degrees"
                   if c.angle else "")
            kind = "main" if c.main else "secondary"
            print(f"        [{kind}] {c.name}: "
                  f"{reactions._txt(c.donor)} -> "
                  f"{reactions._txt(c.acceptor)} (<= {c.cutoff:.1f} A{ang})")
            if c.note:
                for line in textwrap.wrap(c.note, 66):
                    print(f"            ! {line}")
            if c.citation:
                for line in textwrap.wrap(reactions.CITATIONS[c.citation], 66):
                    print(f"            ref: {line}")
        if r.note:
            for line in textwrap.wrap(r.note, 70):
                print(f"        ! {line}")
        if r.citation:
            for line in textwrap.wrap(reactions.CITATIONS[r.citation], 70):
                print(f"        ref: {line}")
        print()


def _print_modres() -> None:
    """`molechestra params --modres`: the catalogue of modified amino acids."""
    import textwrap

    from . import modres

    print()
    print("Modified amino acids that molechestra recognises in the chain.")
    print("Policies: amber = published parameters of AmberTools; "
          "parametrizar = they")
    print("are computed by 'param' (ff14SB backbone + GAFF2/ABCG2 side "
          "chain); convertir /")
    print("revertir = they are taken back to the parent amino acid; manual = "
          "not supported")
    print("on its own.")
    print("A code that is not here but comes as 'peptide linking' in the "
          "mmCIF is")
    print("parameterised just the same, with the protonation of the valence "
          "rules (it warns).")
    print()
    for e in modres.CATALOGUE:
        extra = f" unit={e.unit}" if e.unit else ""
        print(f"  {e.code:4s} {e.name:<46s} parent={e.parent} "
              f"[{e.policy}]{extra}")
        if e.families:
            for line in textwrap.wrap("enzymes: " + "; ".join(e.families),
                                      70):
                print(f"        {line}")
        for i, v in enumerate(e.variants):
            q = f"{v.charge:+d}" if v.charge is not None else "?"
            mark = " (default)" if i == 0 else ""
            print(f"        variant {v.name}{mark}: charge {q}"
                  + (f" - {v.description}" if v.description else ""))
        if e.reactive_atoms:
            print("        reactive atoms: " + ", ".join(
                f"{a} ({r})" for a, r in e.reactive_atoms))
        if e.note:
            for line in textwrap.wrap(e.note, 70):
                print(f"        ! {line}")
        if e.citation:
            for line in textwrap.wrap(modres.CITATIONS[e.citation], 70):
                print(f"        ref: {line}")


def _print_cofactor_names() -> None:
    """`molechestra params --cofactor-names`: the table of species and their aliases.

    It is useful for two things: knowing which name to look a cofactor up
    under, and not mixing up the pairs that look alike (NAD/NAI, NAP/NDP,
    FAD/FDA)."""
    from . import cofactor_aliases as ca

    print()
    print("Known cofactors (code of the RCSB CCD = canonical name).")
    print("molechestra recognises any of the aliases and, if it already has the "
          "species")
    print("parameterised under another resname, it ADJUSTS the name instead of")
    print("parameterising it again.")
    print()
    for e in ca.SPECIES:
        q = f"{e.charge_ph7:+d}" if e.charge_ph7 is not None else "?"
        print(f"  {e.code:4s}  {e.name:<34s} {e.formula:<24s} q(pH7)={q:>3s}"
              + (f"  reactive={e.reactive}" if e.reactive else ""))
        if e.alias:
            print(f"        alias: {', '.join(e.alias)}")
        if e.note:
            import textwrap
            for line in textwrap.wrap(e.note, 74):
                print(f"        ! {line}")


def _add_ligand(args, lib: ParamLibrary, smiles: str) -> None:
    """`molechestra params --add-ligand SMILES`: converts the SMILES into 3D and
    leaves it stored, without running the pipeline. It is useful to preload the
    ligands of a project in one go."""
    import tempfile

    from .s03_ligprep import build_3d

    seed = getattr(args, "seed", None)
    seed = EMBED_SEED if seed is None else int(seed)
    key, meta = ParamLibrary.structure_key(smiles=smiles, seed=seed)
    if key is None:
        raise PreflightError(
            "[params] the InChIKey of that SMILES cannot be computed (this "
            "RDKit lacks InChI support), so there is nothing to index the "
            "geometry in the library with.")

    if not getattr(args, "refresh_struct", False):
        entry = lib.find_structure(key)
        if entry:
            print(f"That ligand was already stored in {entry.dir}")
            print(f"  key     {key}")
            print(f"  charge  {entry.meta.get('formal_charge', 0):+d}")
            print(f"  atoms   {entry.meta.get('n_atoms')} (with H)")
            print("  (to regenerate it: --refresh-struct)")
            return

    with tempfile.TemporaryDirectory(prefix="molechestra-lig-") as tmp:
        tmp = Path(tmp)
        info = build_3d(smiles, seed, sdf=tmp / "lig.sdf",
                        ref_pdb=tmp / "lig_ref.pdb", pdbqt=tmp / "lig.pdbqt")
        meta = dict(meta)
        meta.update({"n_atoms": info["n_atoms"],
                     "atom_names": info["atom_names"]})
        stored = lib.store_structure(key, meta, sdf=tmp / "lig.sdf",
                                     ref_pdb=tmp / "lig_ref.pdb",
                                     pdbqt=tmp / "lig.pdbqt")

    print(f"Ligand stored in {stored.dir}")
    print(f"  key     {key}")
    print(f"  charge  {info['formal_charge']:+d}")
    print(f"  atoms   {info['n_atoms']} (with H)")
    print()
    print("Any run with that same SMILES reuses this geometry instead of "
          "recomputing it:")
    print(f'  molechestra all --structure X.cif --smiles "{smiles}"')
