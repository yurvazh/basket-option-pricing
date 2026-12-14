#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")" && pwd)"
scratch="$(mktemp -d)"
trap 'rm -r "$scratch"' EXIT

for section in dataset_generation monte_carlo correlation_estimation moment_matching mlp hybrids; do
    (
        cd "$root/$section"
        tectonic "$@" --outdir "$scratch" description.tex
        mv "$scratch/description.pdf" ./description.pdf
    )
done
