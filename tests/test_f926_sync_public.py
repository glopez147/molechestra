"""F926/F927: ``tools/publish/sync_public.sh`` brings a commit of the
development repository to a clone of the public one.

F926: after the single initial commit (F914), the public repository was
updated by hand twice: export, wipe the clone's index, copy the export over,
commit with a hand-written provenance line. One of those lines carries a
mistyped hash (it names a commit that does not exist in the private history).
The script writes the full hash itself, and checks that the commit the
public HEAD came from is an ancestor of the one being published.

F927: the public tree lost the exec bit of every script (``git add`` of files
extracted on Windows, where ``core.filemode`` is false). The script takes the
mode of each file from the private commit.

Everything runs on toy repositories in ``tmp_path``: a "private" one with the
real publication tooling, a bare "public" one and a clone of it. A fake
``gitleaks`` goes first on the PATH, so the result is the same with or
without the real one installed (as in test_f923).
"""
from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from publication_policy import ROOT

TOOLS = ("tools/publish/export_public.sh", "tools/publish/sync_public.sh",
         "tools/publish/scan_export.py", "tools/publish/scan_allow.txt",
         "tools/publish/gitleaks.toml", "tests/publication_policy.py")
# e-mails built in pieces: the scan of this published file (F918) flags them
AT = "@"
AUTHOR = f"Pub Lisher <pub{AT}example.org>"
DEV_EMAIL = f"user.email=dev{AT}example.org"
TRAILER = "Exported from the private development repository at {}."
FAKE_GITLEAKS = "#!/usr/bin/env bash\nexit 0\n"


def _git(cwd, *args) -> str:
    proc = subprocess.run(["git", "-C", str(cwd), *args], check=True,
                          capture_output=True, text=True)
    return proc.stdout.strip()


def _commit(repo, message="toy"):
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=dev", "-c", DEV_EMAIL,
         "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def toy(tmp_path):
    """private repo (two commits), bare public repo whose first commit names
    the first private one, and a clone of it."""
    if shutil.which("git") is None or shutil.which("bash") is None:
        pytest.skip("needs git and bash")
    repo = tmp_path / "repo"
    for rel in TOOLS:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, repo / rel)
    (repo / ".gitattributes").write_text(
        "* text=auto eol=lf\ninternal.md export-ignore\n", encoding="utf-8")
    (repo / "keep.md").write_text("published\n", encoding="utf-8")
    (repo / "gone.md").write_text("deleted later\n", encoding="utf-8")
    (repo / "internal.md").write_text("never published\n", encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    first = _commit(repo, "first")
    (repo / "keep.md").write_text("published, changed\n", encoding="utf-8")
    (repo / "gone.md").unlink()
    (repo / "new.md").write_text("added\n", encoding="utf-8")
    second = _commit(repo, "second: subject naming an internal thing")

    bare = tmp_path / "public.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(bare))
    seed = tmp_path / "seed"
    _git(tmp_path, "clone", "-q", str(bare), str(seed))
    (seed / "keep.md").write_text("published\n", encoding="utf-8")
    (seed / "gone.md").write_text("deleted later\n", encoding="utf-8")
    _git(seed, "symbolic-ref", "HEAD", "refs/heads/main")
    _commit(seed, f"Initial public release\n\n{TRAILER.format(first)}")
    _git(seed, "push", "-q", "origin", "main")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(bare), str(clone))

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "gitleaks").write_bytes(FAKE_GITLEAKS.encode("utf-8"))
    (fake_bin / "gitleaks").chmod(0o755)
    return {"tmp": tmp_path, "repo": repo, "bare": bare, "seed": seed,
            "clone": clone, "first": first, "second": second}


def _sync(toy, *args, commit="HEAD", clone="../clone"):
    script = (f'export PATH="$(cd "{(toy["tmp"] / "bin").as_posix()}" && pwd):$PATH"; '
              # F924: through bash; copyfile drops the exec bit
              'exec bash tools/publish/sync_public.sh "$@"')
    argv = [shutil.which("bash"), "-c", script, "sync",
            "--author", AUTHOR, "--message", "Update the public tree",
            *args, commit, clone]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GIT_AUTHOR_", "GIT_COMMITTER_"))}
    return subprocess.run(argv, cwd=toy["repo"], env=env, capture_output=True,
                          text=True, check=False)


def _out(proc):
    return proc.stdout + proc.stderr


def _head(repo):
    return _git(repo, "rev-parse", "HEAD")


def _clean(repo):
    return _git(repo, "status", "--porcelain", "--untracked-files=all") == ""


def _files(repo, rev="HEAD"):
    return set(_git(repo, "ls-tree", "-r", "--name-only", rev).splitlines())


def _export_files(toy, rev):
    """the files of the private commit minus the export-ignore cut"""
    return _files(toy["repo"], rev) - {"internal.md"}


def test_f926_sync_commits_the_exact_tree_with_the_full_hash(toy):
    before = _head(toy["clone"])
    proc = _sync(toy)
    assert proc.returncode == 0, _out(proc)
    clone = toy["clone"]
    assert _git(clone, "rev-parse", "HEAD~1") == before
    assert _files(clone) == _export_files(toy, "HEAD")
    for rel in _files(clone):
        assert (_git(clone, "rev-parse", f"HEAD:{rel}")
                == _git(toy["repo"], "rev-parse", f"HEAD:{rel}")), rel
    fmt = _git(clone, "log", "-1", "--format=%an <%ae>|%cn <%ce>")
    assert fmt == f"{AUTHOR}|{AUTHOR}"
    body = _git(clone, "log", "-1", "--format=%B")
    assert body.splitlines()[0] == "Update the public tree"
    assert body.splitlines()[-1] == TRAILER.format(toy["second"])
    assert "internal thing" not in body, "the private subject was published"
    assert _clean(clone)
    # nothing pushed without --push, and the command to push is printed
    assert _git(toy["bare"], "rev-parse", "main") == before
    assert "push origin main" in proc.stdout


def test_f926_the_internal_file_never_arrives_and_deletions_do(toy):
    proc = _sync(toy)
    assert proc.returncode == 0, _out(proc)
    files = _files(toy["clone"])
    assert "internal.md" not in files
    assert "gone.md" not in files
    assert not (toy["clone"] / "gone.md").exists()
    assert "new.md" in files


def test_f926_a_mistyped_provenance_hash_aborts(toy):
    """the e373c85 case: the trailer names a commit that does not exist"""
    seed = toy["seed"]
    wrong = toy["second"][:7] + ("0" if toy["second"][7] != "0" else "1")
    (seed / "keep.md").write_text("by hand\n", encoding="utf-8")
    _commit(seed, f"By hand\n\n{TRAILER.format(wrong)}")
    _git(seed, "push", "-q", "origin", "main")
    _git(toy["clone"], "pull", "-q", "--ff-only")
    before = _head(toy["clone"])
    proc = _sync(toy)
    assert proc.returncode == 2, _out(proc)
    assert "not a commit of the private repository" in proc.stderr
    assert _head(toy["clone"]) == before and _clean(toy["clone"])
    # stating the real one goes through, and is still checked
    proc = _sync(toy, "--assume-provenance", toy["second"])
    assert proc.returncode == 0, _out(proc)


def test_f926_a_provenance_that_is_not_an_ancestor_aborts(toy):
    repo = toy["repo"]
    _git(repo, "checkout", "-q", "-b", "side", toy["first"])
    (repo / "side.md").write_text("side\n", encoding="utf-8")
    side = _commit(repo, "side")
    _git(repo, "checkout", "-q", "main")
    seed = toy["seed"]
    (seed / "side.md").write_text("side\n", encoding="utf-8")
    _commit(seed, f"From a side branch\n\n{TRAILER.format(side)}")
    _git(seed, "push", "-q", "origin", "main")
    _git(toy["clone"], "pull", "-q", "--ff-only")
    proc = _sync(toy)
    assert proc.returncode == 2, _out(proc)
    assert "not an ancestor" in proc.stderr


def test_f926_publishing_backwards_aborts(toy):
    assert _sync(toy).returncode == 0
    proc = _sync(toy, commit=toy["first"])
    assert proc.returncode == 2, _out(proc)
    assert "not an ancestor" in proc.stderr


def test_f926_a_head_without_trailer_needs_the_explicit_flag(toy):
    seed = toy["seed"]
    (seed / "keep.md").write_text("no trailer\n", encoding="utf-8")
    _commit(seed, "A commit with no provenance")
    _git(seed, "push", "-q", "origin", "main")
    _git(toy["clone"], "pull", "-q", "--ff-only")
    proc = _sync(toy)
    assert proc.returncode == 2, _out(proc)
    assert "--no-provenance-check" in proc.stderr
    proc = _sync(toy, "--no-provenance-check")
    assert proc.returncode == 0, _out(proc)


def test_f926_nothing_to_publish_makes_no_commit(toy):
    assert _sync(toy).returncode == 0
    head = _head(toy["clone"])
    proc = _sync(toy)  # the clone is ahead of origin: allowed
    assert proc.returncode == 0, _out(proc)
    assert "nothing to publish" in proc.stdout
    assert _head(toy["clone"]) == head and _clean(toy["clone"])


@pytest.mark.parametrize("dirt", ["untracked", "modified", "staged"])
def test_f926_a_dirty_clone_aborts(toy, dirt):
    clone = toy["clone"]
    if dirt == "untracked":
        (clone / "stray.txt").write_text("x\n", encoding="utf-8")
    else:
        (clone / "keep.md").write_text("edited\n", encoding="utf-8")
        if dirt == "staged":
            _git(clone, "add", "keep.md")
    before = _head(clone)
    proc = _sync(toy)
    assert proc.returncode == 2, _out(proc)
    assert "not clean" in proc.stderr
    assert _head(clone) == before


def test_f926_a_clone_behind_origin_aborts(toy):
    seed = toy["seed"]
    (seed / "keep.md").write_text("pushed elsewhere\n", encoding="utf-8")
    _commit(seed, f"Elsewhere\n\n{TRAILER.format(toy['first'])}")
    _git(seed, "push", "-q", "origin", "main")
    before = _head(toy["clone"])
    proc = _sync(toy)
    assert proc.returncode == 2, _out(proc)
    assert "behind" in proc.stderr
    assert _head(toy["clone"]) == before


def test_f926_a_diverged_clone_aborts(toy):
    assert _sync(toy).returncode == 0  # local commit, not pushed
    seed = toy["seed"]
    (seed / "keep.md").write_text("pushed elsewhere\n", encoding="utf-8")
    _commit(seed, f"Elsewhere\n\n{TRAILER.format(toy['first'])}")
    _git(seed, "push", "-q", "origin", "main")
    proc = _sync(toy)
    assert proc.returncode == 2, _out(proc)
    assert "diverged" in proc.stderr


def test_f926_not_on_main_or_not_a_repository_aborts(toy):
    _git(toy["clone"], "checkout", "-q", "-b", "other")
    proc = _sync(toy)
    assert proc.returncode == 2, _out(proc)
    assert "main" in proc.stderr
    (toy["tmp"] / "plain").mkdir()
    proc = _sync(toy, clone="../plain")
    assert proc.returncode == 2, _out(proc)
    assert "not a git repository" in proc.stderr


def test_f926_a_scan_hit_leaves_the_clone_untouched(toy):
    repo = toy["repo"]
    (repo / "notes.md").write_text("runs on WORKSTATIONZ9\n", encoding="utf-8")
    _commit(repo, "leak")
    patterns = toy["tmp"] / "patterns.txt"
    patterns.write_text("WORKSTATIONZ9\n", encoding="utf-8")
    before = _head(toy["clone"])
    proc = _sync(toy, "--patterns", "../patterns.txt")
    assert proc.returncode == 1, _out(proc)
    assert "WORKSTATIONZ9" in proc.stdout + proc.stderr
    assert _head(toy["clone"]) == before and _clean(toy["clone"])
    assert _files(toy["clone"]) == {"keep.md", "gone.md"}


def test_f926_push_only_with_the_flag_and_never_forced(toy):
    proc = _sync(toy, "--push")
    assert proc.returncode == 0, _out(proc)
    assert _git(toy["bare"], "rev-parse", "main") == _head(toy["clone"])
    # the only push of the script: plain, to origin main
    text = (ROOT / "tools/publish/sync_public.sh").read_text(encoding="utf-8")
    pushes = [ln for ln in text.splitlines()
              if " push " in ln and not ln.lstrip().startswith("#")]
    assert pushes
    for ln in pushes:
        assert "--force" not in ln and " -f" not in ln and "+main" not in ln, ln


def test_f926_a_tree_that_does_not_match_the_export_is_undone(toy):
    """a blob stored with CRLF comes out of ``git archive`` with CRLF, and
    ``git add`` under ``eol=lf`` stores it with LF: the committed tree is not
    the export, and the commit is undone"""
    repo = toy["repo"]
    (repo / "crlf.txt").write_bytes(b"a\r\nb\r\n")
    blob = _git(repo, "hash-object", "-w", "--no-filters", "crlf.txt")
    _git(repo, "update-index", "--add", "--cacheinfo", f"100644,{blob},crlf.txt")
    _git(repo, "-c", "user.name=dev", "-c", DEV_EMAIL,
         "commit", "-q", "-m", "crlf")
    _git(repo, "reset", "-q", "--hard")
    before = _head(toy["clone"])
    proc = _sync(toy)
    assert proc.returncode == 1, _out(proc)
    assert "does not match the export" in proc.stderr
    assert _head(toy["clone"]) == before and _clean(toy["clone"])
    assert _files(toy["clone"]) == {"keep.md", "gone.md"}


def test_f927_the_exec_bit_comes_from_the_private_commit(toy):
    repo = toy["repo"]
    _git(repo, "update-index", "--chmod=+x", "tools/publish/sync_public.sh")
    _git(repo, "-c", "user.name=dev", "-c", DEV_EMAIL,
         "commit", "-q", "-m", "exec bit")
    proc = _sync(toy)
    assert proc.returncode == 0, _out(proc)
    modes = {ln.split("\t")[1]: ln.split()[0]
             for ln in _git(toy["clone"], "ls-tree", "-r", "HEAD").splitlines()}
    assert modes["tools/publish/sync_public.sh"] == "100755"
    assert modes["keep.md"] == "100644"


def test_f927_the_initial_export_keeps_the_exec_bit(toy):
    repo = toy["repo"]
    _git(repo, "update-index", "--chmod=+x", "tools/publish/export_public.sh")
    _git(repo, "-c", "user.name=dev", "-c", DEV_EMAIL,
         "commit", "-q", "-m", "exec bit")
    script = (f'export PATH="$(cd "{(toy["tmp"] / "bin").as_posix()}" && pwd):$PATH"; '
              'exec bash tools/publish/export_public.sh --init "$1" HEAD ../init')
    proc = subprocess.run([shutil.which("bash"), "-c", script, "x", AUTHOR],
                          cwd=repo, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, _out(proc)
    modes = {ln.split("\t")[1]: ln.split()[0]
             for ln in _git(toy["tmp"] / "init", "ls-tree", "-r", "HEAD").splitlines()}
    assert modes["tools/publish/export_public.sh"] == "100755"
    assert modes["keep.md"] == "100644"
