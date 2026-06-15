#!/bin/bash
# Orchestrate osm_portugal: wait for download + geonames/nat_earth driver, then
# load-test, pre-materialize synthetic, and run 3 models x osm_portugal x 5 dims.
set -u
cd "$(dirname "$0")"

DL_PID="$1"        # osm_portugal download PID
DRIVER_PID="$2"    # geonames/natural_earth driver PID

echo "[orch] waiting for osm_portugal download (pid $DL_PID)..."
while kill -0 "$DL_PID" 2>/dev/null; do sleep 15; done
echo "[orch] download finished."

# load-test
python3 - <<'PY'
from config import DATA_DIR, ExperimentConfig
from datasets import load_dataset
from pollution import pollute
import sys
cfg=ExperimentConfig()
try:
    b=load_dataset('osm_portugal', DATA_DIR).sample(cfg.sample_size, seed=cfg.seed)
    r=pollute('completeness', b, rate=cfg.pollution_rate, seed=cfg.seed)
    print(f"[orch] load-test OK: {len(b.gdf)} rows, n_corrupted={int(r.mask.sum())}")
except Exception as e:
    print(f"[orch] load-test FAILED: {type(e).__name__}: {e}", file=sys.stderr); sys.exit(1)
PY
[ $? -ne 0 ] && { echo "[orch] aborting osm_portugal (load failed)"; exit 1; }

# pre-materialize synthetic (serial, avoids parallel race)
python3 - <<'PY'
from config import ExperimentConfig
from run_experiment import materialize_synthetic_datasets
cfg=ExperimentConfig(); cfg.datasets=['osm_portugal']
print('[orch] materialized:', materialize_synthetic_datasets(cfg))
PY

echo "[orch] waiting for geonames/nat_earth driver (pid $DRIVER_PID) to free the GPU..."
while kill -0 "$DRIVER_PID" 2>/dev/null; do sleep 15; done
echo "[orch] GPU free; launching osm_portugal run."

bash run_newdatasets_fill.sh osm_portugal
echo "ALL OSM_PORTUGAL CELLS COMPLETE"
