#!/bin/bash
# Run 3 models x given datasets x 5 dims, wave of 4, one model resident per phase.
# Synthetic datasets must be pre-materialized (no parallel materialize race).
# Usage: run_newdatasets_fill.sh <dataset1> [dataset2 ...]
set -u
cd "$(dirname "$0")"

DATASETS=("$@")
DIMS=(completeness logical_consistency positional_accuracy temporal_quality thematic_accuracy)
MODELS=("llama3.1:8b" "gemma2:9b" "qwen2.5:7b")
OUTBASE=results/meta_par
mkdir -p "$OUTBASE"

run_cell() {
  read -r model dataset dim <<< "$1"
  slug=$(echo "${model}__${dataset}__${dim}" | tr -c 'A-Za-z0-9_' '_')
  outdir="$OUTBASE/$slug"
  if [ -f "$outdir/matrix.csv" ]; then echo "[skip] $slug"; return 0; fi
  echo "[start] $slug"
  python3 run_experiment.py --metalearning --force \
    --models "$model" --datasets "$dataset" --dimensions "$dim" \
    --results-dir "$outdir" > "$OUTBASE/$slug.log" 2>&1
  echo "[done]  $slug (exit $?)"
}
export -f run_cell
export OUTBASE

for model in "${MODELS[@]}"; do
  echo "=== PHASE: $model (wave of 4) ==="
  jobs=()
  for ds in "${DATASETS[@]}"; do
    for dim in "${DIMS[@]}"; do
      jobs+=("$model $ds $dim")
    done
  done
  printf '%s\n' "${jobs[@]}" | xargs -P 4 -I {} bash -c 'run_cell "$@"' _ {}
done
echo "ALL NEW-DATASET CELLS COMPLETE"
