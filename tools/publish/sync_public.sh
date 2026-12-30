#!/usr/bin/env bash
# Bring a commit of the development repository to a clone of the public one
# (F926): export and scan it with export_public.sh, replace the clone's tree
# with the export, and make one commit whose message ends with the full hash
# of the exported commit.
#
# usage: tools/publish/sync_public.sh [options] --author "Name <email>"
#            --message "summary" <commit> <public-clone>
#   run from the development repository (the one holding <commit>)
#   --author "Name <email>"
#                     author AND committer of the public commit (required: the
#                     global git identity of the machine may not be the one
#                     meant for the public history)
#   --message TEXT    first paragraph of the public commit (required). The
#                     messages of the private commits are never used: their
#                     subjects can name machines or internal data
#   --patterns FILE   private regexes for the scan (see export_public.sh)
#   --allow REGEX     reviewed false positive of the scan (repeatable)
#   --push            after the commit, `git push origin main` (never forced);
#                     without it the command to push is printed
#   --assume-provenance COMMIT
#                     the private commit the clone's HEAD was exported from,
#                     when the line of its message is wrong (F926); it is
#                     checked like the line would be
#   --no-provenance-check
#                     publish even if the clone's HEAD names no private
#                     commit (a public commit not made by these scripts)
#
# The clone must be a git repository on `main`, with nothing modified or
# untracked, and not behind or diverged from origin/main after a fetch. The
# private commit named by the last line of its HEAD ("Exported from the
# private development repository at <hash>.") must be an ancestor of
# <commit>: nothing is published backwards or from another branch.
#
# Exit status: 0 published (or nothing to publish), 1 scan or gitleaks hits,
# or a committed tree that is not the export (the commit is undone; the clone
# is left as it was), 2 usage error or a precondition not met.
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 2; }
die() { echo "sync_public: $*" >&2; exit 2; }

author=""
message=""
push=0
check=1
assume=""
export_args=()
while [ $# -gt 0 ]; do
    case "$1" in
        --author) author="$2"; shift 2 ;;
        --message) message="$2"; shift 2 ;;
        --patterns) export_args+=(--patterns "$2"); shift 2 ;;
        --allow) export_args+=(--allow "$2"); shift 2 ;;
        --push) push=1; shift ;;
        --assume-provenance) assume="$2"; shift 2 ;;
        --no-provenance-check) check=0; shift ;;
        -h|--help) usage ;;
        --*) echo "unknown option $1" >&2; usage ;;
        *) break ;;
    esac
done
[ $# -eq 2 ] || usage
[ -n "$message" ] || die "--message is required"
[[ "$author" =~ ^[^\<\>]+\ \<[^\<\>@]+@[^\<\>]+\>$ ]] \
    || die "--author must be \"Name <email>\", got \"$author\""
name="${author% <*}"
email="${author##*<}"; email="${email%>}"
commit="$1"
here="$(cd "$(dirname "$0")" && pwd)"

repo="$(git rev-parse --show-toplevel)"
sha="$(git -C "$repo" rev-parse --verify --quiet "${commit}^{commit}")" \
    || die "$commit is not a commit of $repo"

# --- the public clone -------------------------------------------------------
[ -d "$2" ] || die "$2 is not a directory"
clone="$(cd "$2" && pwd)"
[ "$(git -C "$clone" rev-parse --is-inside-work-tree 2>/dev/null)" = true ] \
    && [ -z "$(git -C "$clone" rev-parse --show-cdup)" ] \
    || die "$clone is not a git repository (the top of a clone of the public one)"
branch="$(git -C "$clone" symbolic-ref --quiet --short HEAD)" || branch="(detached)"
[ "$branch" = main ] || die "$clone is on $branch, not on main"
[ -z "$(git -C "$clone" status --porcelain --untracked-files=all)" ] \
    || die "$clone is not clean (modified, staged or untracked files)"
git -C "$clone" fetch -q origin || die "git fetch origin failed in $clone"
head="$(git -C "$clone" rev-parse HEAD)"
remote="$(git -C "$clone" rev-parse --verify --quiet refs/remotes/origin/main)" \
    || die "$clone has no origin/main"
if [ "$head" != "$remote" ]; then
    if git -C "$clone" merge-base --is-ancestor "$head" "$remote"; then
        die "$clone is behind origin/main: pull it first"
    elif ! git -C "$clone" merge-base --is-ancestor "$remote" "$head"; then
        die "$clone and origin/main have diverged"
    fi
    echo "sync_public: $clone is ahead of origin/main (commits not pushed yet)"
fi

# --- provenance: what the public HEAD was exported from ----------------------
if [ -n "$assume" ]; then
    prov="$assume"
else
    prov="$(git -C "$clone" log -1 --format=%B | sed -nE \
        's/^Exported from the private development repository at ([0-9a-f]{7,40})\.$/\1/p' \
        | tail -n 1)"
fi
if [ "$check" -eq 1 ]; then
    [ -n "$prov" ] || die "the HEAD of $clone does not say which private commit" \
        "it was exported from; --no-provenance-check publishes anyway"
    prov_sha="$(git -C "$repo" rev-parse --verify --quiet "${prov}^{commit}")" \
        || die "$prov, named by the HEAD of $clone, is not a commit of the" \
               "private repository (mistyped? F926); give the right one with" \
               "--assume-provenance"
    git -C "$repo" merge-base --is-ancestor "$prov_sha" "$sha" \
        || die "$prov_sha (published last) is not an ancestor of $sha:" \
               "that would publish backwards or from another branch"
    echo "sync_public: the public HEAD came from $prov_sha"
fi

# --- export and scan (nothing in the clone changes if this fails) ------------
tmp="$(mktemp -d)"
touched=0
cleanup() {
    rc=$?
    if [ "$touched" -eq 1 ] && [ "$rc" -ne 0 ]; then
        git -C "$clone" reset -q --hard "$head"
        git -C "$clone" clean -fdq
        echo "sync_public: $clone left as it was, at $head" >&2
    fi
    rm -rf "$tmp"
    exit "$rc"
}
trap cleanup EXIT
out="$tmp/export"
rc=0
(cd "$repo" && bash "$here/export_public.sh" \
    "${export_args[@]+"${export_args[@]}"}" "$sha" "$out") || rc=$?
if [ "$rc" -ne 0 ]; then
    echo "sync_public: the export failed (exit $rc); $clone was not touched" >&2
    exit "$rc"
fi

# --- replace the clone's tree with the export --------------------------------
touched=1
git -C "$clone" rm -r -q --ignore-unmatch -- .
(cd "$out" && tar -cf - .) | (cd "$clone" && tar -xf -)
git -C "$clone" -c core.autocrlf=false add -A
# F927: the mode of each file is the one of the private commit (on Windows
# core.filemode is false and every new file would be added as 100644)
modes="$(git -C "$repo" -c core.quotepath=off ls-tree -r "$sha" | awk -F'\t' '{split($1, m, " "); print $2 "\t" m[1]}')"
git -C "$clone" -c core.quotepath=off ls-files -s \
    | awk -F'\t' 'NR == FNR {mode[$1] = $2; next}
                  {split($1, m, " ")
                   if (($2 in mode) && mode[$2] != m[1]) print mode[$2] "\t" $2}' \
          <(echo "$modes") - \
    | while IFS=$'\t' read -r mode path; do
          case "$mode" in
              100755) git -C "$clone" update-index --chmod=+x -- "$path" ;;
              100644) git -C "$clone" update-index --chmod=-x -- "$path" ;;
          esac
      done
if git -C "$clone" diff --cached --quiet; then
    touched=0
    echo "sync_public: nothing to publish, $clone already holds $sha"
    exit 0
fi
echo "sync_public: changes to publish"
git -C "$clone" diff --cached --stat
git -C "$clone" diff --cached --name-status

unset GIT_AUTHOR_NAME GIT_AUTHOR_EMAIL GIT_COMMITTER_NAME GIT_COMMITTER_EMAIL
git -C "$clone" -c user.name="$name" -c user.email="$email" \
    -c core.autocrlf=false commit -q -m "$message" \
    -m "Exported from the private development repository at $sha."

# --- the committed tree must be the export, byte for byte and mode for mode ---
# (paths, blob hashes of the exported files, modes of the private commit)
files="$(cd "$out" && find . -type f | sed 's|^\./||')"
hashes="$(cd "$out" && echo "$files" | git hash-object --no-filters --stdin-paths)"
want="$(paste <(echo "$files") <(echo "$hashes") \
        | awk -F'\t' 'NR == FNR {mode[$1] = $2; next}
                      {print $1 "\t" mode[$1] " " $2}' <(echo "$modes") - \
        | LC_ALL=C sort)"
have="$(git -C "$clone" -c core.quotepath=off ls-tree -r HEAD \
        | awk -F'\t' '{split($1, m, " "); print $2 "\t" m[1] " " m[3]}' \
        | LC_ALL=C sort)"
if [ "$want" != "$have" ]; then
    echo "sync_public: the committed tree does not match the export" \
         "(< export, > commit):" >&2
    diff <(echo "$want") <(echo "$have") >&2 || true
    exit 1
fi
touched=0
git -C "$clone" log --format='%h %an <%ae> | %cn <%ce> | %s' -1

if [ "$push" -eq 1 ]; then
    git -C "$clone" push origin main
else
    echo "sync_public: not pushed; to publish: git -C \"$clone\" push origin main"
fi
