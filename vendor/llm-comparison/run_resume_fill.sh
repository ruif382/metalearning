#!/bin/bash
# Resume: run the 6 remaining metalearning cells, wave of 4, one model resident at a time.
set -u
cd "$(dirname "$0")"

OUTBASE=results/meta_par
mkdir -p "$OUTBASE"

run_cell() {
  read -r model dataset dim <<< "$1"
  slug=$(echo "${model}__${dataset}__${dim}" | tr -c 'A-Za-z0-9_' '_')
  outdir="$OUTBASE/$slug"
  echo "[start] $slug"
  python3 run_experiment.py --metalearning --force \
    --models "$model" --datasets "$dataset" --dimensions "$dim" \
    --results-dir "$outdir" > "$OUTBASE/$slug.log" 2>&1
  echo "[done]  $slug (exit $?)"
}
export -f run_cell
export OUTBASE

# Phase 1: remaining gemma2 (2 cells)
GEMMA=(
  "gemma2:9b nyc_taxi temporal_quality"
  "gemma2:9b nyc_taxi thematic_accuracy"
)
echo "=== PHASE 1: gemma2:9b (wave of 4) ==="
printf '%s\n' "${GEMMA[@]}" | xargs -P 4 -I {} bash -c 'run_cell "$@"' _ {}

# Phase 2: remaining qwen2.5 ais (4 cells)
QWEN=(
  "qwen2.5:7b ais logical_consistency"
  "qwen2.5:7b ais positional_accuracy"
  "qwen2.5:7b ais temporal_quality"
  "qwen2.5:7b ais thematic_accuracy"
)
echo "=== PHASE 2: qwen2.5:7b (wave of 4) ==="
printf '%s\n' "${QWEN[@]}" | xargs -P 4 -I {} bash -c 'run_cell "$@"' _ {}

echo "ALL REMAINING CELLS COMPLETE"
