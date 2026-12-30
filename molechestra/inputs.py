"""inputs.py - the files that enter the pipeline BY PATH are kept inside.

F219. The project invariant says that *the state between stages is files on
disk*. An input passed on the command line (`--ref-pdb`, `--cofactor-map`,
`--config`) broke that idea: at best, all that was left of it was the path it
was invoked with, which may be relative to a directory that no longer exists
-and, worse, may resolve to ANOTHER file with the same name: that was F230-.
With that the system can be neither audited nor reproduced, and the
`molechestra bundle` deposit comes out incomplete.

The pattern is F224's (the input structure): it is copied to the work dir
under a **canonical name** -not the original one, which could overwrite an
output of the stage- and the **extension** is kept, because it is what picks
the reader (a .cif renamed .pdb is not read by gemmi). The name it came with
is saved next to it, so the copy can be traced back to its origin, and the
stage records it in `state.json`.
"""
from __future__ import annotations

import logging
from pathlib import Path

from .errors import StageError
from .paths import legacy
from .shell import copy_file

LOG = logging.getLogger("molechestra")

#: suffix of the small file that keeps the original name of the input next to
#: the copy. It is not decorative metadata: the copy always has the same name,
#: so without it the file it came from is lost.
SOURCE_SUFFIX = ".origin"
#: the same marker in work dirs made before 2026-11-22 (still read)
LEGACY_SOURCE_SUFFIX = ".origen"

#: canonical names of the persisted inputs. A single source of truth: used by
#: the stage that copies them and by everything that looks for them later
#: (`bundle`, `methods`).
CONFIG_STEM = "config"
COFACTOR_MAP_STEM = "cofactor_map"
REF_PARAM_STEM = "ref_param"
#: md-inputs --restraints-file (the JSON/YAML with the user restraints)
RESTRAINTS_STEM = "restraints_input"
#: F232: protonate --protein (the raw protein that goes into pdb2pqr instead
#: of protein_raw.pdb) and recprep --protein-h (the protonated protein the
#: docking receptor is built from instead of protein_amber_H.pdb)
PROTEIN_STEM = "protein_input"
PROTEIN_H_STEM = "protein_h_input"

#: STAGE_ARGS flags that name a persisted input -> its stem. For these the
#: PATH identifies nothing (it may be relative to another directory, or the
#: same name may have other content: F230): on re-entry the work-dir COPY is
#: inherited and "changed" is decided by content, not by the text of the path.
#: The comparison is made by `State.args_unchanged` against the hash the stage
#: recorded in its `inputs` (the copy is recorded under its canonical name).
BY_FLAG = {"ref_pdb": REF_PARAM_STEM, "cofactor_map": COFACTOR_MAP_STEM,
           "restraints_file": RESTRAINTS_STEM,
           "protein": PROTEIN_STEM, "protein_h": PROTEIN_H_STEM}


def _suffix(source: Path) -> str:
    """The extension to keep, counting double .gz ones."""
    if source.name.lower().endswith(".gz"):
        return "".join(source.suffixes[-2:]).lower()
    return source.suffix.lower()


def destination(work: Path, stem: str, source: Path) -> Path:
    """Where the copy of `source` will end up in `work`."""
    return Path(work) / f"{stem}{_suffix(Path(source))}"


def original_name(work: Path, stem: str) -> str | None:
    """The name input `stem` came with, or None if it is not persisted."""
    marker = legacy(Path(work) / f"{stem}{SOURCE_SUFFIX}")
    if marker.is_file():
        return marker.read_text(encoding="utf-8").strip() or None
    return None


def stored_copy(work: Path, stem: str) -> Path | None:
    """The copy of input `stem` left in `work`, or None.

    Also returns None for the systems built BEFORE F219, where the input lived
    only at the command-line path.
    """
    work = Path(work)
    for p in sorted(work.glob(f"{stem}.*")):
        if p.is_file() and p.suffix not in (SOURCE_SUFFIX,
                                            LEGACY_SOURCE_SUFFIX):
            return p
    return None


def persist(work, source, stem: str, *, stage: str, what: str) -> Path:
    """Copy `source` to the work dir as `<stem><ext>` and return the copy.

    `stage` and `what` (what the file is) only build the error message: the
    invariant is to fail with instructions, and "could not copy a file" tells
    nobody what breaks.
    """
    work, source = Path(work), Path(source)
    work.mkdir(parents=True, exist_ok=True)
    dst = destination(work, stem, source)
    marker = work / f"{stem}{SOURCE_SUFFIX}"

    if source.resolve() == dst.resolve():
        # the stage was re-run pointing at its own copy: the file is not
        # touched (copying it onto itself would truncate it) and the origin is
        # not lost (an old `.origen` marker also counts)
        if not legacy(marker).is_file():
            marker.write_text(source.name + "\n", encoding="utf-8")
        return dst

    # an earlier copy with ANOTHER extension would leave TWO inputs in the
    # work dir and nobody would know which one was used
    for old in sorted(work.glob(f"{stem}.*")):
        if old.suffix in (SOURCE_SUFFIX, LEGACY_SOURCE_SUFFIX):
            continue                # the marker, not a copy (rewritten below)
        if old.is_file() and old.resolve() != dst.resolve():
            old.unlink()
            LOG.info("%s: deleting the previous copy of %s (%s): this run "
                     "uses %s.", stage, what, old.name, source.name)

    try:
        copy_file(source, dst)
    except OSError as e:
        raise StageError(
            f"[{stage}] could not copy {what} ({source}) to {dst}: {e}.\n"
            "  Without that copy the run depends on an outside path: there is "
            "no way to audit which file it was made with, and the "
            "'molechestra bundle' deposit comes out without it.") from e
    marker.write_text(source.name + "\n", encoding="utf-8")
    LOG.info("%s: %s is kept in the work dir: %s -> %s (the run no longer "
             "depends on the path it was invoked with).", stage, what,
             source.name, dst.name)
    return dst
