"""analysis/fingerprint.py

What each cache of `analyze` was computed FROM (F294).

The expensive steps of the analysis are cached on disk (the stripped
trajectories, the MM/GBSA of each replica). A cache is only valid for the
source it came from: if the production is re-run in the same folder, the old
`rep1_strip.nc` and its MM/GBSA describe a trajectory that no longer exists.
Before F294 the only check was "the file exists and is not empty", so a
re-simulated system was reported with the numbers of the previous MD and
nothing said so.

Every cache now has a `<cache>.source.json` next to it with the fingerprint of
its source: for each input file its path (relative to the work dir), size and
mtime_ns, plus the options that change the result (mask, stride...). If the
current fingerprint differs, the cache is redone and the log says what
changed. A cache WITHOUT a fingerprint (made by a version before F294) cannot
be checked and is redone too: reusing it is exactly the silent failure F294 is
about.

Size + mtime_ns and not a hash: the trajectories weigh GB and hashing them on
every `analyze` would cost as much as stripping them. A rewrite of md.nc by
pmemd changes the mtime in any case.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

LOG = logging.getLogger("molechestra")

#: version of the format of the .source.json; a different one is "changed"
VERSION = 1


def fingerprint_path(cache: Path) -> Path:
    """Where the fingerprint of `cache` is stored: `<cache>.source.json`."""
    cache = Path(cache)
    return cache.with_name(cache.name + ".source.json")


def file_sig(path: Path, work: Path) -> dict:
    """{path, size, mtime_ns} of a file; {path, missing: True} if absent.

    The path goes relative to the work dir when it is inside it, so that
    moving the whole system folder (with its mtimes preserved) does not
    invalidate the caches."""
    p = Path(path)
    try:
        rel = str(p.resolve().relative_to(Path(work).resolve()))
    except ValueError:
        rel = str(p)
    rel = rel.replace("\\", "/")
    try:
        st = p.stat()
    except OSError:
        return {"path": rel, "missing": True}
    return {"path": rel, "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _flatten(obj, prefix: str = "") -> dict:
    """Nested dict/list -> {dotted key: leaf}, to say WHAT changed."""
    out: dict = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(_flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def _describe(old: dict, new: dict) -> str:
    """'rep1/md.nc: size 1000 -> 5500, mtime_ns ...; stride: 1 -> 10'."""
    fo, fn = _flatten(old), _flatten(new)
    changes = []
    for k in list(fn) + [k for k in fo if k not in fn]:
        if fo.get(k) != fn.get(k):
            changes.append(f"{k}: {fo.get(k, '(absent)')} -> "
                           f"{fn.get(k, '(absent)')}")
    # the files are lists of sigs: name them by their path, which is what a
    # human recognises ('trajectory[0].size' says nothing)
    for k, v in fn.items():
        if k.endswith(".path"):
            stem = k[:-len(".path")]
            changes = [c.replace(stem + ".", f"{v} ", 1)
                       if c.startswith(stem + ".") else c for c in changes]
    if len(changes) > 8:
        changes = changes[:8] + [f"... ({len(changes) - 8} more)"]
    return "; ".join(changes)


def stale_reason(cache: Path, source: dict) -> str | None:
    """None if `cache` was made from `source`; otherwise, why it was not.

    It does not look at whether the cache itself exists: the caller does."""
    fp = fingerprint_path(cache)
    if not fp.exists():
        return ("there is no record of its source (cache from a version of "
                "molechestra before F294): it cannot be checked")
    try:
        stored = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"its source record {fp.name} cannot be read"
    if not isinstance(stored, dict) or stored.get("version") != VERSION:
        return f"its source record {fp.name} has another format"
    old = stored.get("source", {})
    if old == source:
        return None
    return "its source changed (" + _describe(old, source) + ")"


def write_fingerprint(cache: Path, source: dict) -> None:
    """Stores `source` as the fingerprint of `cache` (after a successful run).

    `source` has to be taken BEFORE running the step: if the input changes
    while it runs, the next `analyze` sees the difference and redoes it."""
    fingerprint_path(cache).write_text(
        json.dumps({"version": VERSION, "source": source}, indent=2),
        encoding="utf-8", newline="\n")


def forget(cache: Path) -> None:
    """Deletes the fingerprint of a cache that is about to be rebuilt, so that
    a run that fails halfway does not leave the old record over new data."""
    fingerprint_path(cache).unlink(missing_ok=True)
