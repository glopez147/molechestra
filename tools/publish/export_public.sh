#!/usr/bin/env bash
# Build the tree of the public repository from a commit of the development
# repository, and scan it (F914).
#
# The public repository starts from ONE commit: the development history stays
# in the private repository as an archive. What is left out is the
# export-ignore block of .gitattributes, generated from
# tests/publication_policy.py (tests/test_f914_export_ignore.py keeps them
# equal).
#
# usage: tools/publish/export_public.sh [options] <commit> <new-directory>
#   --patterns FILE   private regexes for the scan (machine aliases, account
#                     names); kept OUTSIDE the repository, see scan_export.py
#   --allow REGEX     reviewed false positive of the scan (repeatable), on
#                     top of the reviewed ones of tools/publish/scan_allow.txt
#   --init "Name <email>"
#                     after a clean scan, `git init` the directory and make the
#                     single initial commit with that author and committer.
#                     Required explicitly: the global git identity of the
#                     machine may not be the one meant for the public history.
#                     Nothing is pushed.
#
# Exit status: 0 clean, 1 scan or gitleaks hits (nothing committed), 2 usage
# error (gitleaks installed but missing its config or failing to run, too).
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 2; }

patterns=""
author=""
allow=()
while [ $# -gt 0 ]; do
    case "$1" in
        --patterns) patterns="$2"; shift 2 ;;
        --allow) allow+=(--allow "$2"); shift 2 ;;
        --init) author="$2"; shift 2 ;;
        -h|--help) usage ;;
        --*) echo "unknown option $1" >&2; usage ;;
        *) break ;;
    esac
done
[ $# -eq 2 ] || usage
commit="$1"
out="$2"

repo="$(git rev-parse --show-toplevel)"
sha="$(git -C "$repo" rev-parse --verify "${commit}^{commit}")"
if [ -e "$out" ] && [ -n "$(ls -A "$out" 2>/dev/null)" ]; then
    echo "export_public: $out exists and is not empty" >&2
    exit 2
fi
mkdir -p "$out"

# core.autocrlf=false: the tree is the Linux one (LF) whatever the machine
git -C "$repo" -c core.autocrlf=false archive --format=tar "$sha" | tar -x -C "$out"
# F921: a tree cut by its own .gitattributes (publication_policy.self_cut_trees)
# still comes out as a bare directory entry; git cannot track an empty
# directory, so every empty one here is such a leftover
find "$out" -mindepth 1 -type d -empty -delete
echo "export_public: $sha -> $out ($(find "$out" -type f | wc -l) files)"

# F917: nothing may be written into the tree between the export and the
# commit (a .pyc carries the absolute path of its source)
export PYTHONDONTWRITEBYTECODE=1
scan=(python3 "$repo/tools/publish/scan_export.py" "$out"
      --allow-file "$repo/tools/publish/scan_allow.txt")
[ -n "$patterns" ] && scan+=(--patterns "$patterns")
scan+=("${allow[@]+"${allow[@]}"}")
if ! "${scan[@]}"; then
    echo "export_public: the scan found hits; nothing was committed" >&2
    exit 1
fi
if command -v gitleaks >/dev/null 2>&1; then
    # the default rules minus the reviewed false positives of this repository
    config="$repo/tools/publish/gitleaks.toml"
    if [ ! -f "$config" ]; then
        echo "export_public: gitleaks is installed but its config $config is" \
             "missing; nothing was scanned or committed" >&2
        exit 2
    fi
    # F923: leaks get an exit code of their own, so that gitleaks failing to
    # run (a bad config, a crash) is not reported as secrets found
    leaks_rc=3
    rc=0
    gitleaks dir "$out" --no-banner --redact --exit-code "$leaks_rc" \
        --config "$config" || rc=$?
    if [ "$rc" -eq "$leaks_rc" ]; then
        echo "export_public: gitleaks found secrets; nothing was committed" >&2
        exit 1
    elif [ "$rc" -ne 0 ]; then
        echo "export_public: gitleaks could not run (exit $rc); nothing was" \
             "committed" >&2
        exit 2
    fi
else
    echo "export_public: gitleaks is not installed, secret scan skipped" >&2
fi

if [ -n "$author" ]; then
    # F917: commit exactly what git archive produced, nothing a tool left behind
    want="$(git -C "$repo" -c core.autocrlf=false archive --format=tar "$sha" \
            | tar -t | grep -v '/$' | sort)"
    have="$(cd "$out" && find . -type f | sed 's|^\./||' | sort)"
    if [ "$want" != "$have" ]; then
        echo "export_public: $out no longer holds exactly the archive:" >&2
        diff <(echo "$want") <(echo "$have") >&2 || true
        exit 1
    fi
    name="${author% <*}"
    email="${author##*<}"; email="${email%>}"
    git -C "$out" init -q -b main
    git -C "$out" add .
    # F927: the exec bit of the private commit (on Windows core.filemode is
    # false and git add records every file as 100644)
    git -C "$repo" -c core.quotepath=off ls-tree -r "$sha" \
        | awk -F'\t' '$1 ~ /^100755 / {print $2}' \
        | while IFS= read -r path; do
              if [ -f "$out/$path" ]; then
                  git -C "$out" update-index --chmod=+x -- "$path"
              fi
          done
    git -C "$out" -c user.name="$name" -c user.email="$email" \
        commit -q -m "Initial public release of Molechestra" \
        -m "Exported from the private development repository at $sha."
    git -C "$out" log --format='%h %an <%ae> | %cn <%ce> | %s' -1
fi
