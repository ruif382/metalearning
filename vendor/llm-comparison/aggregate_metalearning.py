"""Aggregate metalearning cells into results/matrix-metalearning.csv.

Sources (all share the 11-col schema written by evaluation.ResultsMatrix):
  - existing results/matrix-metalearning.csv      (legacy: ais, nyc_taxi, osm_delaware)
  - results/meta_par/*__*__*/matrix.csv           (per-cell runner: every model x dataset x
                                                   dimension cell — geonames, natural_earth,
                                                   weather_stations, osm_portugal, ais, nyc_taxi)
  - results/meta_par/matrix.csv                    (any combined top-level run, if present)

Rows are deduped on (model, dataset, dimension); newer sources win.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
OUT = RESULTS / "matrix-metalearning.csv"

COLS = [
    "model", "dataset", "dimension", "precision", "recall", "f1",
    "subtype_accuracy", "mean_latency_s", "parse_failure_rate",
    "n_positive", "n_predicted",
]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(path)
    df = df[df["model"] != "model"]  # drop any concatenated header rows
    return df.reindex(columns=COLS)


frames = []

# 1) legacy aggregate (oldest — lowest priority)
frames.append(read_csv(OUT))

# 2) every per-cell dir written by run_newdatasets_fill.sh ({model}__{dataset}__{dim}_/)
cell_files = sorted(
    p for p in (RESULTS / "meta_par").glob("*__*__*/matrix.csv")
    if p.parent.name.count("__") >= 2  # guard against unrelated nested dirs
)
for c in cell_files:
    frames.append(read_csv(c))
cell_bases = sorted({p.parent.name.split("__")[1] for p in cell_files})
print(f"per-cell files: {len(cell_files)}  (datasets: {cell_bases})")

# 3) combined top-level matrix, if a combined run ever wrote one (newest — highest priority)
combined = read_csv(RESULTS / "meta_par" / "matrix.csv")
print(f"combined top-level rows: {len(combined)} "
      f"({sorted(combined['dataset'].str.replace(r'_(completeness|logical_consistency|positional_accuracy|temporal_quality|thematic_accuracy)$', '', regex=True).unique())})")
frames.append(combined)

allrows = pd.concat(frames, ignore_index=True)
allrows = allrows.dropna(subset=["model", "dataset", "dimension"])
# later frames win on conflict
allrows = allrows.drop_duplicates(subset=["model", "dataset", "dimension"], keep="last")
allrows = allrows.sort_values(["dataset", "dimension", "f1"], ascending=[True, True, False])

allrows.to_csv(OUT, index=False)

bases = sorted(allrows["dataset"].str.replace(
    r"_(completeness|logical_consistency|positional_accuracy|temporal_quality|thematic_accuracy)$",
    "", regex=True).unique())
print(f"\nwrote {OUT.relative_to(ROOT)}: {len(allrows)} rows")
print(f"datasets: {bases}")
