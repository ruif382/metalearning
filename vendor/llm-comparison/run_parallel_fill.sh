#!/bin/bash
# Run remaining metalearning cells 4-at-a-time (wave of 4), one model loaded at a time.
# Each cell = isolated process + isolated results-dir (no checkpoint race).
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

# Phase 1: gemma2 (10 cells), wave of 4 — only gemma2 resident
GEMMA=(
  "gemma2:9b ais completeness"
  "gemma2:9b ais logical_consistency"
  "gemma2:9b ais positional_accuracy"
  "gemma2:9b ais temporal_quality"
  "gemma2:9b ais thematic_accuracy"
  "gemma2:9b nyc_taxi completeness"
  "gemma2:9b nyc_taxi logical_consistency"
  "gemma2:9b nyc_taxi positional_accuracy"
  "gemma2:9b nyc_taxi temporal_quality"
  "gemma2:9b nyc_taxi thematic_accuracy"
)
echo "=== PHASE 1: gemma2:9b (wave of 4) ==="
printf '%s\n' "${GEMMA[@]}" | xargs -P 4 -I {} bash -c 'run_cell "$@"' _ {}

# Phase 2: qwen2.5 (4 remaining ais cells), wave of 4 — only qwen2.5 resident
QWEN=(
  "qwen2.5:7b ais logical_consistency"
  "qwen2.5:7b ais positional_accuracy"
  "qwen2.5:7b ais temporal_quality"
  "qwen2.5:7b ais thematic_accuracy"
)
echo "=== PHASE 2: qwen2.5:7b (wave of 4) ==="
printf '%s\n' "${QWEN[@]}" | xargs -P 4 -I {} bash -c 'run_cell "$@"' _ {}

echo "ALL CELLS COMPLETE"
