#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")" && pwd)"
scratch="$(mktemp -d)"
trap 'rm -r "$scratch"' EXIT
shopt -s nullglob
parts=()
pdfs=()

for number in 0 1 2 3 4 5 6; do
    candidates=("$root/Part$number: "*)
    if [[ ${#candidates[@]} != 1 || ! -d "${candidates[0]}" ]]; then
        printf 'Expected one directory for Part%s.\n' "$number" >&2
        exit 1
    fi
    part="${candidates[0]}"
    name="${part##*/}"
    (
        cd "$part"
        tectonic "$@" --outdir "$scratch" "$name.tex"
    )
    parts+=("$part")
    pdfs+=("$scratch/$name.pdf")
done

"${REPORT_PYTHON:-python3}" "$root/merge_reports.py" "$scratch/Current Version.pdf" "${pdfs[@]}"
for index in "${!pdfs[@]}"; do
    mv "${pdfs[$index]}" "${parts[$index]}/"
done
mv "$scratch/Current Version.pdf" "$root/"
