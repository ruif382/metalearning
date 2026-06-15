"""Registro de fontes de matriz.

Seleciona qual `matrix.csv` de `llm-comparison/results/` alimenta o pipeline de
meta-aprendizagem, e decide quais modelos / dimensões descartar para que a tabela
(tarefa × modelo) resultante seja densa o suficiente para o LOO.

Fontes:
  - "main"          -> results/matrix.csv (5 datasets × 5 dims × 5 LLMs).
                      Descarta qwen2.5:7b (esparso) e logical_consistency (NaN).
                      Saída: 20 tarefas × 3 modelos.
  - "osm_delaware"  -> results/osm_delaware_experiment/matrix.csv. Após o último
                      preenchimento, 3 modelos × 4 dims têm cobertura completa
                      (temporal_quality só tem llama3.1, cai no pivot).
                      Saída: 4 tarefas × 3 modelos.
  - "combined"      -> main + osm_delaware. Descarta qwen2.5:7b.
                      Saída: 24 tarefas × 3 modelos.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# O repo standalone vendoriza as dependências do llm-comparison em vendor/; usa o
# layout original (monorepo, pasta irmã) como fallback ao rodar dentro de llm-geo/.
LLM_CMP = ROOT / "vendor" / "llm-comparison"
if not LLM_CMP.exists():
    LLM_CMP = ROOT.parent / "llm-comparison"


@dataclass(frozen=True)
class Source:
    name: str
    paths: tuple[Path, ...]
    drop_models: frozenset[str]
    drop_dims: frozenset[str]
    description: str


SOURCES: dict[str, Source] = {
    "main": Source(
        name="main",
        paths=(LLM_CMP / "results" / "matrix.csv",),
        drop_models=frozenset({"qwen2.5:7b"}),
        drop_dims=frozenset({"logical_consistency"}),
        description="5 datasets × 4 dims × 3 LLMs (default, 20 tasks)",
    ),
    "osm_delaware": Source(
        name="osm_delaware",
        paths=(LLM_CMP / "results" / "osm_delaware_experiment" / "matrix.csv",),
        drop_models=frozenset(),
        drop_dims=frozenset(),
        description="osm_delaware only — 4 tasks × 3 LLMs",
    ),
    "combined": Source(
        name="combined",
        paths=(
            LLM_CMP / "results" / "matrix.csv",
            LLM_CMP / "results" / "osm_delaware_experiment" / "matrix.csv",
        ),
        drop_models=frozenset({"qwen2.5:7b"}),
        drop_dims=frozenset(),
        description="main + osm_delaware — 24 tasks × 3 LLMs",
    ),
    "metalearning": Source(
        name="metalearning",
        paths=(LLM_CMP / "results" / "matrix-metalearning.csv",),
        drop_models=frozenset(),
        drop_dims=frozenset(),
        description="matrix-metalearning.csv — 5 tasks × 1 LLM (llama3.1:8b)",
    ),
}


def list_sources() -> str:
    return "\n".join(f"  {s.name:14s} — {s.description}" for s in SOURCES.values())


def load_matrix(source: str = "main") -> tuple[pd.DataFrame, Source]:
    """Concatena os CSVs de matriz e aplica os filtros da fonte."""
    if source not in SOURCES:
        raise ValueError(f"unknown source '{source}'. Available:\n{list_sources()}")
    cfg = SOURCES[source]
    parts = [pd.read_csv(p) for p in cfg.paths if p.exists()]
    if not parts:
        raise FileNotFoundError(
            f"no matrix files found for source '{source}': {[str(p) for p in cfg.paths]}"
        )
    raw = pd.concat(parts, ignore_index=True)
    raw = raw[~raw["model"].isin(cfg.drop_models)]
    raw = raw[~raw["dimension"].isin(cfg.drop_dims)]
    raw = raw.dropna(subset=["f1"])
    return raw, cfg


def pivot_complete(raw: pd.DataFrame) -> pd.DataFrame:
    """Faz o pivot para (Tarefa × modelo) no F1 e mantém só as tarefas com cobertura completa."""
    raw = raw.copy()
    raw["Task"] = raw["dataset"] + "__" + raw["dimension"]
    perf = raw.pivot(index="Task", columns="model", values="f1")
    perf.columns.name = None
    perf = perf.dropna().reset_index()
    perf[["Dataset", "Dimension"]] = perf["Task"].str.split("__", n=1, expand=True)
    model_cols = [c for c in perf.columns if c not in {"Task", "Dataset", "Dimension"}]
    return perf[["Task", "Dataset", "Dimension"] + model_cols]
