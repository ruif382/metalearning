"""Experiment configuration for the LLM × dataset × pollution comparison matrix."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

MODELS: List[str] = [
    "llama3.1:8b",
    "qwen2.5:7b",
    "mistral-nemo:12b",
    "gemma2:9b",
    "phi3.5:3.8b",
]

DATASETS: List[str] = [
    "osm_portugal",
    "natural_earth",
    "nyc_taxi",
    "ais",
    "geonames",
    "weather_stations",
]

DIMENSIONS: List[str] = [
    "completeness",
    "logical_consistency",
    "positional_accuracy",
    "temporal_quality",
    "thematic_accuracy",
]


@dataclass
class ExperimentConfig:
    ollama_base_url: str = "http://localhost:11434"
    sample_size: int = 100          # features per (dataset, pollution) pair
    pollution_rate: float = 0.2     # fraction of features to corrupt
    batch_size: int = 10            # features per LLM call
    seed: int = 42
    max_tokens: int = 1024
    temperature: float = 0.1
    request_timeout_s: int = 1200
    models: List[str] = field(default_factory=lambda: list(MODELS))
    datasets: List[str] = field(default_factory=lambda: list(DATASETS))
    dimensions: List[str] = field(default_factory=lambda: list(DIMENSIONS))
    metalearning: bool = False      # one synthetic dataset per (base, dimension, subtype)
