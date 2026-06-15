"""Aggregate per-cell metrics into the 5 × 5 × 5 comparison matrix.

Saves:
  - results/raw.json     — all predictions + metrics (resumable checkpoint)
  - results/matrix.csv   — one row per (model, dataset, dimension) cell
  - results/report.md    — markdown leaderboard + per-dimension ranking
"""

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


class ResultsMatrix:
    def __init__(self, results_dir: Path):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.raw_path = self.results_dir / "raw.json"
        self.matrix_path = self.results_dir / "matrix.csv"
        self.report_path = self.results_dir / "report.md"
        self.cells: Dict[str, dict] = self._load_checkpoint()

    def _key(self, model: str, dataset: str, dimension: str) -> str:
        return f"{model}|{dataset}|{dimension}"

    def _load_checkpoint(self) -> Dict[str, dict]:
        if self.raw_path.exists():
            try:
                return json.loads(self.raw_path.read_text())
            except json.JSONDecodeError:
                return {}
        return {}

    def has(self, model: str, dataset: str, dimension: str) -> bool:
        return self._key(model, dataset, dimension) in self.cells

    def put(self, model: str, dataset: str, dimension: str, payload: dict):
        self.cells[self._key(model, dataset, dimension)] = {
            "model": model, "dataset": dataset, "dimension": dimension,
            **payload,
        }
        self._save_raw()

    def _save_raw(self):
        self.raw_path.write_text(json.dumps(self.cells, indent=2, default=str))

    def write_matrix(self):
        rows: List[dict] = []
        for cell in self.cells.values():
            m = cell.get("metrics", {})
            rows.append({
                "model": cell["model"],
                "dataset": cell["dataset"],
                "dimension": cell["dimension"],
                "precision": m.get("precision"),
                "recall": m.get("recall"),
                "f1": m.get("f1"),
                "subtype_accuracy": m.get("subtype_accuracy"),
                "mean_latency_s": m.get("mean_latency_s"),
                "parse_failure_rate": m.get("parse_failure_rate"),
                "n_positive": m.get("n_positive"),
                "n_predicted": m.get("n_predicted"),
            })
        df = pd.DataFrame(rows).sort_values(["dataset", "dimension", "f1"],
                                            ascending=[True, True, False])
        df.to_csv(self.matrix_path, index=False)
        return df

    def write_report(self, df: pd.DataFrame | None = None):
        if df is None:
            df = pd.read_csv(self.matrix_path)

        lines: List[str] = ["# LLM Geospatial Quality Comparison\n"]

        lines.append("## Overall leaderboard (mean F1 across all cells)\n")
        lb = df.groupby("model").agg(
            mean_f1=("f1", "mean"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_subtype_acc=("subtype_accuracy", "mean"),
            mean_latency=("mean_latency_s", "mean"),
            mean_parse_fail=("parse_failure_rate", "mean"),
        ).sort_values("mean_f1", ascending=False).round(3)
        lines.append(lb.to_markdown())
        lines.append("\n## Per-dimension ranking\n")
        for dim in df["dimension"].unique():
            lines.append(f"\n### {dim}\n")
            sub = df[df["dimension"] == dim].groupby("model").agg(
                f1=("f1", "mean"),
                precision=("precision", "mean"),
                recall=("recall", "mean"),
                subtype_acc=("subtype_accuracy", "mean"),
            ).sort_values("f1", ascending=False).round(3)
            lines.append(sub.to_markdown())

        lines.append("\n## Per-dataset ranking\n")
        for ds in df["dataset"].unique():
            lines.append(f"\n### {ds}\n")
            sub = df[df["dataset"] == ds].groupby("model").agg(
                f1=("f1", "mean"),
                precision=("precision", "mean"),
                recall=("recall", "mean"),
            ).sort_values("f1", ascending=False).round(3)
            lines.append(sub.to_markdown())

        self.report_path.write_text("\n".join(lines))
