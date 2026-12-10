#!/usr/bin/env bash
# Git cannot ignore files by size, so this script lists every CSV over the limit
# in a managed block at the end of .gitignore. Smaller CSVs stay trackable.
#
# Run from anywhere inside the repo, on the machine that holds the result files,
# before `git add`:
#     bash bin/ignore_large_csv.sh          # limit 20 MB
#     bash bin/ignore_large_csv.sh 50       # another limit, in MB
set -euo pipefail

LIMIT_MB="${1:-20}"
BEGIN="# >>> large csv (bin/ignore_large_csv.sh) >>>"
END="# <<< large csv <<<"

cd "$(git rev-parse --show-toplevel)"

# Drop the previous block, then write a fresh one.
tmp="$(mktemp)"
awk -v b="$BEGIN" -v e="$END" '$0==b{skip=1} !skip{print} $0==e{skip=0}' .gitignore > "$tmp"

{
    cat "$tmp"
    echo "$BEGIN"
    echo "# CSV files over ${LIMIT_MB} MB. Generated; rerun the script instead of editing."
    find . -path ./.git -prune -o -type f -name '*.csv' -size "+${LIMIT_MB}M" -print \
        | sed 's|^\./|/|' | LC_ALL=C sort
    echo "$END"
} > .gitignore
rm -f "$tmp"

n="$(awk -v b="$BEGIN" -v e="$END" '$0==b{f=1;next} $0==e{f=0} f && !/^#/' .gitignore | wc -l | tr -d ' ')"
echo "${n} CSV file(s) over ${LIMIT_MB} MB ignored."

# A file that is already tracked is not affected by .gitignore.
tracked="$(git ls-files -ci --exclude-standard -- '*.csv' || true)"
if [[ -n "$tracked" ]]; then
    echo "Already tracked, so still in the repo (git rm --cached to remove):"
    echo "$tracked"
fi
