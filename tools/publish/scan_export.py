#!/usr/bin/env python3
"""Scan an exported public tree for private data (F914).

Run by ``export_public.sh`` on the directory that ``git archive`` produced,
before anything is committed or pushed. It reports, and exits 1 if it found
anything:

* text that looks private: home directories, Windows user profiles, e-mail
  addresses, IPv4 addresses, private-key blocks, plus every regular
  expression of the private patterns file (``--patterns``, one per line,
  ``#`` comments). That file is NOT in the repository on purpose: the names
  it lists (machine aliases, account names) are exactly what must not be
  published, so it lives with the maintainer;
* metadata of binary files: author and last editor of Office documents
  (``docProps/core.xml``), absolute or ``file:`` targets in their
  relationships, text chunks of PNG images, EXIF blocks of JPEG images, the
  information dictionary of PDFs, and the outputs of Jupyter notebooks;
* any file that ``tests/publication_policy.py`` (read from the exported tree
  itself) calls internal.

A hit can be a false
positive (an IPv4-looking version string, an e-mail of a cited author):
``--allow`` takes regular expressions matched against the printed hit to
silence the ones that were reviewed; the reviewed ones of this repository are
``scan_allow.txt``, next to this file, each with its reason (F918). A hit
is printed as ``path:line: kind: match :: line``.

Nothing is written into the scanned tree (F917), and any compiled Python
found in it is a hit: a ``.pyc`` embeds the absolute path it was built from.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path

GENERIC = {
    "home directory": r"/home/[A-Za-z0-9_.-]+",
    "windows profile": r"(?i)c:[\\/]+users[\\/]+[A-Za-z0-9_.-]+",
    "e-mail": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "ipv4": r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
}

OFFICE = (".docx", ".xlsx", ".pptx", ".dotx")


def _ipv4_is_real(text: str) -> bool:
    parts = [int(p) for p in text.split(".")]
    return all(p <= 255 for p in parts)


def scan_text(rel: str, data: bytes, patterns: dict[str, re.Pattern]):
    """One hit per match, as ``path:line: kind: match :: line``. The match is
    written on its own so that an allowance can name it: with only the line,
    a placeholder home silenced a real one on the same line (F916)."""
    text = data.decode("utf-8", errors="replace")
    for n, line in enumerate(text.splitlines(), 1):
        for kind, rx in patterns.items():
            for m in rx.finditer(line):
                if kind == "ipv4" and not _ipv4_is_real(m.group(0)):
                    continue
                yield f"{rel}:{n}: {kind}: {m.group(0)} :: {line.strip()[:160]}"


def scan_office(rel: str, path: Path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if "docProps/core.xml" in names:
            core = z.read("docProps/core.xml").decode("utf-8", "replace")
            for tag in ("creator", "lastModifiedBy"):
                m = re.search(rf"<[^>]*{tag}>([^<]*)<", core)
                if m and m.group(1).strip():
                    yield f"{rel}:0: office {tag}: {m.group(1).strip()}"
        if "docProps/app.xml" in names:
            app = z.read("docProps/app.xml").decode("utf-8", "replace")
            m = re.search(r"<Company>([^<]*)<", app)
            if m and m.group(1).strip():
                yield f"{rel}:0: office company: {m.group(1).strip()}"
        for name in names:
            if name.endswith(".rels"):
                rels = z.read(name).decode("utf-8", "replace")
                for t in re.findall(r'Target="([^"]+)"', rels):
                    # package parts are relative ("media/x.png") or rooted in
                    # the package ("/word/document.xml"); a file on a disk is not
                    if t.startswith(("file:", "\\\\")) or re.match(r"[A-Za-z]:[\\/]", t):
                        yield f"{rel}:0: office link target in {name}: {t}"


def scan_png(rel: str, data: bytes):
    pos = 8
    while pos + 8 <= len(data):
        length = int.from_bytes(data[pos:pos + 4], "big")
        ctype = data[pos + 4:pos + 8]
        if ctype in (b"tEXt", b"iTXt", b"zTXt", b"eXIf"):
            body = data[pos + 8:pos + 8 + min(length, 120)]
            yield f"{rel}:0: png {ctype.decode()}: {body!r}"
        pos += 12 + length


def scan_jpeg(rel: str, data: bytes):
    if b"Exif\x00\x00" in data[:65536]:
        yield f"{rel}:0: jpeg: carries an EXIF block"


def scan_pdf(rel: str, data: bytes):
    for key in (b"/Author", b"/Creator", b"/Producer", b"/Title"):
        for m in re.finditer(re.escape(key) + rb"\s*\(([^)]{0,120})\)", data):
            yield f"{rel}:0: pdf {key.decode()[1:]}: {m.group(1)!r}"


def scan_notebook(rel: str, data: bytes):
    try:
        nb = json.loads(data)
    except ValueError:
        return
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("outputs"):
            yield f"{rel}:0: notebook cell {i} has outputs"


def load_policy(root: Path):
    """``tests/publication_policy.py`` of the scanned tree itself.

    Loaded from its path under a private name, and without bytecode (F917):
    a plain ``import`` wrote ``tests/__pycache__`` into the exported tree,
    whose ``.pyc`` carries the absolute path of the source, and
    ``export_public.sh --init`` commits the tree with ``git add .``. The
    plain import could also return the copy some other caller had already
    imported instead of the scanned one."""
    path = root / "tests" / "publication_policy.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_scanned_publication_policy", path)
    mod = importlib.util.module_from_spec(spec)
    saved = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = saved
    return mod


def read_allow_file(path: Path) -> list[re.Pattern]:
    """The reviewed allowances: one regex per line, ``#`` lines are the
    reasons (F918)."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            out.append(re.compile(line))
    return out


def scan_file(rel: str, path: Path, patterns: dict[str, re.Pattern]):
    low = rel.lower()
    if low.endswith((".pyc", ".pyo")) or "__pycache__/" in rel:
        # F917: bytecode embeds the absolute path of its source
        yield f"{rel}:0: compiled python: carries the path it was built from"
        return
    data = path.read_bytes()
    if low.endswith(OFFICE):
        yield from scan_office(rel, path)
    elif low.endswith(".png"):
        yield from scan_png(rel, data)
    elif low.endswith((".jpg", ".jpeg")):
        yield from scan_jpeg(rel, data)
    elif low.endswith(".pdf"):
        yield from scan_pdf(rel, data)
    else:
        if low.endswith(".ipynb"):
            yield from scan_notebook(rel, data)
        # F916: no NUL-byte gate. A Marvin .sdf or a NetCDF restart has NUL
        # bytes and was skipped whole; decoded with replacement, its text
        # runs are still searched
        yield from scan_text(rel, data, patterns)


def compile_patterns(patterns_file: Path | None = None) -> dict[str, re.Pattern]:
    patterns = {k: re.compile(v) for k, v in GENERIC.items()}
    if patterns_file:
        for n, line in enumerate(patterns_file.read_text("utf-8").splitlines(), 1):
            line = line.strip()
            if line and not line.startswith("#"):
                patterns[f"private pattern {n}"] = re.compile(line, re.IGNORECASE)
    return patterns


def scan_files(root: Path, rels, patterns=None, allow=(), policy=None) -> list[str]:
    """Hits over ``rels`` (paths relative to ``root``), minus the allowed."""
    patterns = patterns or compile_patterns()
    hits: list[str] = []
    for rel in rels:
        if policy is not None and policy.is_internal(rel):
            hits.append(f"{rel}:0: internal per publication_policy: "
                        f"{policy.internal_reason(rel)}")
        hits += scan_file(rel, root / rel, patterns)
    return [h for h in hits if not any(a.search(h) for a in allow)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tree", type=Path)
    ap.add_argument("--patterns", type=Path,
                    help="private patterns file (one regex per line)")
    ap.add_argument("--allow", action="append", default=[],
                    help="regex of a reviewed hit to silence (repeatable)")
    ap.add_argument("--allow-file", type=Path,
                    help="file of reviewed allowances, one regex per line "
                         "(tools/publish/scan_allow.txt)")
    args = ap.parse_args(argv)

    patterns = compile_patterns(args.patterns)
    allow = [re.compile(a) for a in args.allow]
    if args.allow_file:
        allow += read_allow_file(args.allow_file)

    root = args.tree.resolve()
    rels = sorted(p.relative_to(root).as_posix()
                  for p in root.rglob("*") if p.is_file())
    rels = [r for r in rels if not r.startswith(".git/")]
    hits = scan_files(root, rels, patterns, allow, load_policy(root))
    for h in hits:
        print(h)
    print(f"scan_export: {len(hits)} hit(s) in {root}", file=sys.stderr)
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
