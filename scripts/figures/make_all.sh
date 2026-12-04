#!/usr/bin/env bash
# Regenerate every figure, table and in-text number of the paper, and results/, from the runs in
# paper/runs.yaml.
# Usage: bash scripts/figures/make_all.sh   (needs the runs under outputs/; no API calls)
set -euo pipefail
cd "$(dirname "$0")/../.."
run() { python -c "import sys, yaml; print(yaml.safe_load(open('paper/runs.yaml'))[sys.argv[1]])" "$1"; }
python scripts/figures/teaser.py "$(run answer)" --out paper/fig
python scripts/figures/locate.py "$(run locate)" --out paper/fig
python scripts/figures/overview.py "$(run answer)" --out paper/fig/overview > /dev/null
python scripts/figures/terrain.py "$(run probe)" "$(run locate)" --out paper/fig > /dev/null
python scripts/figures/pipeline.py "$(run answer)" --out paper/fig
python scripts/figures/reliable_range.py "$(run range)" "$(run range_clean)" --out paper/fig
python scripts/figures/scene_example.py "$(run selection)" --out paper/fig
python scripts/figures/target_compare.py "$(run answer)" --out paper/fig
python scripts/figures/results.py "$(run answer)" "$(run selection)" --out results > /dev/null
python scripts/figures/make_tables.py --runs paper/runs.yaml --out paper > /dev/null
echo "figures, tables, paper/numbers.tex and results/ regenerated"
