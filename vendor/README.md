# Vendored dependency: `llm-comparison` (V1)

Full **source** of the base-level pipeline (`llm-comparison`, version 1), copied
from the `llm-geo` monorepo so this repository is self-contained and the
base-level experiment is reproducible by anyone who clones it.

Vendored: the **source code**, the small **result matrices**, and the
lightweight **synthetic bundles** (3 MB — the polluted datasets + ground truth).
Excluded as heavy and fully *regenerable*: the raw parent datasets (~3 GB) and
the raw LLM JSON outputs (~90 MB) — see `.gitignore`.

```
vendor/llm-comparison/
├── run_experiment.py          # orchestrator: pollute → run LLMs → score
├── aggregate_metalearning.py  # builds results/matrix-metalearning.csv
├── download_data.py           # fetches the raw parent datasets
├── config.py · requirements.txt · run_*.sh
├── datasets/                  # parent loaders + synthetic persistence (load/save)
├── pollution/                 # defect injectors per ISO 19157 dimension
│   ├── completeness.py · logical_consistency.py · positional.py
│   └── temporal.py · thematic.py · base.py
├── llm/                       # ollama_client.py (runner) + prompts.py
├── evaluation/                # metrics.py (precision/recall/F1) + aggregator.py
├── results/
│   ├── matrix-metalearning.csv   # base-level LLM × task F1 matrix (default source)
│   ├── matrix.csv                # legacy source (reference)
│   └── osm_delaware_experiment/matrix.csv
└── data/synthetic/<task>/     # 35 pre-polluted bundles (7 parents × 5 dimensions)
    ├── polluted.parquet          # GeoDataFrame with injected defects
    ├── ground_truth.csv          # __id__, is_defective, defect_subtype
    └── metadata.json             # parent, dimension, seed, pollution_rate, ...
```

## What the metalearning notebook needs (already committed)

`notebook.ipynb` runs end-to-end on a fresh clone **without** regenerating
anything, because the derived caches are committed:

- `vendor/llm-comparison/results/matrix-metalearning.csv` — base-level F1 matrix.
- `dataset/meta_features*.csv`, `dataset/meta_dataset*.csv`,
  `dataset/llm_performances.csv` — extracted meta-features and targets.

The synthetic `.parquet` bundles (under `data/synthetic/`) are only read on a
**cache miss** during meta-feature extraction. They are committed (3 MB), so even
with `FORCE_REEXTRACT=True` the meta-features can be rebuilt from scratch
*without* re-downloading raw data or re-running the LLMs.

## Regenerating the base level from scratch (optional)

Requires a local [Ollama](https://ollama.com) with `gemma2:9b`, `llama3.1:8b`
and `qwen2.5:7b` pulled. From `vendor/llm-comparison/`:

```bash
pip install -r requirements.txt
python download_data.py        # fetch raw parent datasets -> data/
python run_experiment.py       # pollute + run the 3 LLMs (slow: ~minutes/task)
python aggregate_metalearning.py   # -> results/matrix-metalearning.csv
```

Then re-run `notebook.ipynb` with `FORCE_REEXTRACT*=True` in the extraction
cells to rebuild `dataset/*.csv` from the freshly polluted bundles.

## Provenance

Source: `llm-geo/llm-comparison` (V1). Variants `-v2/-v3/-v4` exist upstream but
are **not** used here — the committed matrices and meta-features were produced by
this V1.
