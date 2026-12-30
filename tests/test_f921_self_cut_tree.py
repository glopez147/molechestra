"""F921: an internal tree whose name may not be published cuts itself.

The GPU station's deployment folder is named after the machine's ssh alias,
and the folder is not renamed (project decision, 2026-12-29: the assistant's
instructions and the logbooks cite it). Until F921 the generated export-ignore
block of the root ``.gitattributes`` (F914) named it, so the alias was in the
public tree in the one file meant to keep that folder out (F919 left it open).

Now the folder carries its own ``.gitattributes`` with
``publication_policy.SELF_CUT_RULE``, the root block never names it, and
``tools/publish/export_public.sh`` prunes the bare directory entry that
``git archive`` still emits for such a tree (a nested ``.gitattributes``
cannot match the directory that holds it).

F922: the policy itself spelled the folder's name in pieces. It now knows the
folder by the digest of its name (``SELF_CUT_TREE_DIGESTS``) and finds it on
disk by its rule (``self_cut_trees``); these tests tie the two together.
"""
from __future__ import annotations

import shutil
import subprocess
import tarfile
import io

import pytest

import publication_policy as policy
from publication_policy import ROOT

GITATTRIBUTES = ROOT / ".gitattributes"


def _rules(path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]


def test_f921_self_cut_trees_are_internal_trees():
    for tree in policy.self_cut_trees():
        assert policy.is_self_cut(tree), (
            f"{tree} cuts itself but its digest is not in SELF_CUT_TREE_DIGESTS")
        assert policy.is_internal(tree + "x.md"), tree
        assert policy.is_internal(tree + "deep/er/x.txt"), tree


def test_f922_a_self_cut_tree_is_known_by_digest_only(monkeypatch):
    monkeypatch.setattr(policy, "SELF_CUT_TREE_DIGESTS",
                        frozenset({policy._sha256("station7")}))
    assert policy.is_internal("station7/notes.md")
    assert policy.is_internal("Station7/sub/x.txt")
    assert not policy.is_internal("station7.md")
    assert not policy.is_internal("tools/station7/x.md")
    assert not policy.is_internal("station/notes.md")


def test_f922_self_cut_trees_are_found_by_their_rule(tmp_path):
    (tmp_path / "cut").mkdir()
    (tmp_path / "cut" / ".gitattributes").write_text(
        f"# why\n{policy.SELF_CUT_RULE}\n", encoding="utf-8")
    (tmp_path / "kept").mkdir()
    (tmp_path / "kept" / ".gitattributes").write_text(
        "*.sh text eol=lf\n", encoding="utf-8")
    (tmp_path / "plain").mkdir()
    assert policy.self_cut_trees(tmp_path) == ["cut/"]


def test_f921_the_root_file_does_not_name_a_self_cut_tree():
    text = GITATTRIBUTES.read_text(encoding="utf-8").lower()
    block = "\n".join(policy.export_ignore_lines()).lower()
    for tree in policy.self_cut_trees():
        name = tree.rstrip("/").lower()
        assert name not in block, f"the generated block names {tree}"
        assert name not in text, f".gitattributes names {tree}"


def test_f921_every_self_cut_tree_carries_its_own_cut():
    files = policy.tracked_files()
    if files is None:
        pytest.skip("not a git checkout: no tracked-file list to audit")
    # the trees the digests name, as the checkout spells them
    present = sorted({f.split("/", 1)[0] + "/" for f in files
                      if "/" in f and policy.is_self_cut(f)})
    if not present:
        pytest.skip("the published tree: no self-cut tree in it")
    assert len(present) == len(policy.SELF_CUT_TREE_DIGESTS), (
        "a digest of SELF_CUT_TREE_DIGESTS names no folder of the checkout")
    assert present == policy.self_cut_trees(), (
        "a self-cut tree lost its own .gitattributes, or a folder cuts itself "
        "without its digest being declared")
    for tree in present:
        rel = tree + ".gitattributes"
        assert rel in files, f"{tree} has no tracked .gitattributes of its own"
        assert _rules(ROOT / rel) == [policy.SELF_CUT_RULE], rel


def _git(cwd, *args, **kw):
    return subprocess.run(["git", "-C", str(cwd), *args], check=True,
                          capture_output=True, **kw)


def test_f921_the_export_leaves_no_trace_of_a_self_cut_tree(tmp_path):
    """A repository with the real export script and scan, and a tree cut by
    its own ``.gitattributes``: ``git archive`` still lists the directory, and
    the exported tree has nothing of it."""
    bash = shutil.which("bash")
    if shutil.which("git") is None or bash is None:
        pytest.skip("needs git and bash")
    repo = tmp_path / "repo"
    for rel in ("tools/publish/export_public.sh", "tools/publish/scan_export.py",
                "tools/publish/scan_allow.txt", "tools/publish/gitleaks.toml",
                "tests/publication_policy.py"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, repo / rel)
    (repo / ".gitattributes").write_text("* text=auto eol=lf\n", encoding="utf-8")
    (repo / "keep.md").write_text("published\n", encoding="utf-8")
    station = repo / "station"
    (station / "sub").mkdir(parents=True)
    (station / ".gitattributes").write_text(
        f"# cut by itself (F921)\n{policy.SELF_CUT_RULE}\n", encoding="utf-8")
    (station / ".gitignore").write_text("results/\n", encoding="utf-8")
    (station / "notes.md").write_text("internal\n", encoding="utf-8")
    (station / "sub" / "deep.txt").write_text("internal\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=",
         "commit", "-q", "-m", "toy")

    # why the script prunes: the archive keeps the bare directory entry
    tar = _git(repo, "archive", "--format=tar", "HEAD").stdout
    names = tarfile.open(fileobj=io.BytesIO(tar)).getnames()
    assert [n for n in names if n.startswith("station")] == ["station"]

    out = tmp_path / "public"      # passed relative: GNU tar reads C: as a host
    proc = subprocess.run(
        [bash, "tools/publish/export_public.sh", "HEAD", "../public"],
        cwd=repo, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    left = sorted(p.relative_to(out).as_posix() for p in out.rglob("*"))
    assert not [p for p in left if p.startswith("station")], left
    assert "keep.md" in left
