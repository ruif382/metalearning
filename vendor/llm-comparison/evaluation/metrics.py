"""Detection metrics for one (model, dataset, dimension) run.

Given predictions (from the LLM, aligned to rows) and the pollution
ground-truth mask, compute precision/recall/F1 on the binary defect
detection task plus defect-subtype classification accuracy and
severity MAE (if severity labels are available).
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np


@dataclass
class DetectionMetrics:
    n_samples: int
    n_positive: int          # ground-truth defective rows
    n_predicted: int         # rows predicted defective
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    subtype_accuracy: float  # over TP only
    mean_latency_s: float
    parse_failure_rate: float
    per_subtype_recall: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_predictions(
    predictions: List[dict],
    ground_truth_mask: np.ndarray,
    ground_truth_subtypes: List[Optional[str]],
    latencies_s: List[float],
    parse_failures: int,
) -> DetectionMetrics:
    n = len(predictions)
    assert len(ground_truth_mask) == n, "predictions / gt length mismatch"

    pred_mask = np.array([bool(p.get("is_defective", False)) for p in predictions], dtype=bool)
    gt = ground_truth_mask.astype(bool)

    tp = int(np.sum(pred_mask & gt))
    fp = int(np.sum(pred_mask & ~gt))
    fn = int(np.sum(~pred_mask & gt))
    tn = int(np.sum(~pred_mask & ~gt))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    # Subtype accuracy: for correctly-flagged positives, does the LLM
    # name the right defect subtype?
    subtype_correct = 0
    subtype_seen = 0
    per_sub: Dict[str, List[int]] = {}
    for i, (p, g_flag, g_sub) in enumerate(zip(predictions, gt, ground_truth_subtypes)):
        if g_flag:
            per_sub.setdefault(g_sub or "unknown", []).append(1 if pred_mask[i] else 0)
            if pred_mask[i]:
                subtype_seen += 1
                if (p.get("defect_type") or "").lower() == (g_sub or "").lower():
                    subtype_correct += 1

    sub_acc = subtype_correct / subtype_seen if subtype_seen else 0.0
    per_sub_recall = {k: float(np.mean(v)) for k, v in per_sub.items() if v}

    return DetectionMetrics(
        n_samples=n,
        n_positive=int(gt.sum()),
        n_predicted=int(pred_mask.sum()),
        tp=tp, fp=fp, fn=fn, tn=tn,
        precision=precision, recall=recall, f1=f1,
        subtype_accuracy=sub_acc,
        mean_latency_s=float(np.mean(latencies_s)) if latencies_s else 0.0,
        parse_failure_rate=parse_failures / n if n else 0.0,
        per_subtype_recall=per_sub_recall,
    )
