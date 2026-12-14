#!/bin/zsh
# Rebuild every number, table snippet, figure and the scratch PDF from the raw .data files.
#   ./build.sh
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}
$PY scratch_fits.py         # Table 1, Table 2, ratio.tex, results.json
$PY scratch_allfits.py      # Table 3 (all datasets, every fit parameter)
$PY scratch_sensitivity.py  # sensitivity checks (sens_*.tex)
$PY scratch_events.py       # per-run decay / date figures
$PY scratch_poster.py       # poster numbers, uncertainty budget, poster figures
$PY scratch_poster_variants.py   # alternative primary-figure layouts
latexmk -pdf -interaction=nonstopmode -quiet muon_scratch.tex
latexmk -c
