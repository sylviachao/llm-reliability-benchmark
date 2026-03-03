from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Sequence


JSONLike = Mapping[str, Any]


@dataclass
class RunRecord:
    index: int
    extracted_json: bool
    json_valid: bool
    schema_valid: bool
    parsed_json: JSONLike | None
    latency_ms: int


def _rate(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _percentile(values: Sequence[float], p: float) -> float:
    """
    Simple percentile implementation: inclusive, nearest-rank style.
    """
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    ordered = sorted(values)
    rank = p * (len(ordered) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def _field_mode_agreement(values: Iterable[Any]) -> float:
    vals = list(values)
    if not vals:
        return 0.0
    if len(vals) == 1:
        return 1.0
    counter = Counter(vals)
    mode_count = counter.most_common(1)[0][1]
    return mode_count / len(vals)


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    union = sa | sb
    if not union:
        return 0.0
    inter = sa & sb
    return len(inter) / len(union)


def compute_metrics_for_runs(run_dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute all metrics for a single provider+prompt across multiple runs.

    Expects per-run dicts with at least:
    - extracted_json (bool)
    - json_valid (bool)
    - schema_valid (bool)
    - parsed_json (object | None)
    - latency_ms (int)
    """
    total = len(run_dicts)
    extracted_json_count = sum(1 for r in run_dicts if r.get("extracted_json"))
    json_valid_count = sum(1 for r in run_dicts if r.get("json_valid"))
    schema_valid_count = sum(1 for r in run_dicts if r.get("schema_valid"))

    json_valid_rate = _rate(json_valid_count, total)
    schema_valid_rate = _rate(schema_valid_count, total)
    extracted_json_rate = _rate(extracted_json_count, total)

    valid_parsed = [
        r.get("parsed_json") for r in run_dicts if r.get("schema_valid") and r.get("parsed_json") is not None
    ]

    risk_levels = [v.get("risk_level") for v in valid_parsed if isinstance(v, Mapping)]
    confidences = [v.get("confidence") for v in valid_parsed if isinstance(v, Mapping)]
    summaries = [v.get("summary") for v in valid_parsed if isinstance(v, Mapping)]
    actions_lists = [
        tuple(v.get("actions") or []) for v in valid_parsed if isinstance(v, Mapping)
    ]

    # Treat <=1 valid run as perfectly stable (nothing to disagree with).
    if len(valid_parsed) <= 1:
        field_stability_avg = 1.0 if valid_parsed else 0.0
    else:
        per_field = [
            _field_mode_agreement(risk_levels),
            _field_mode_agreement(confidences),
            _field_mode_agreement(summaries),
            _field_mode_agreement(actions_lists),
        ]
        field_stability_avg = float(mean(per_field))

    # Actions overlap score: average pairwise Jaccard similarity across valid runs.
    if len(valid_parsed) <= 1:
        actions_overlap_score = 1.0 if valid_parsed else 0.0
    else:
        pair_scores: List[float] = []
        actions_only = [list(v.get("actions") or []) for v in valid_parsed]
        for i in range(len(actions_only)):
            for j in range(i + 1, len(actions_only)):
                pair_scores.append(_jaccard(actions_only[i], actions_only[j]))
        actions_overlap_score = float(mean(pair_scores)) if pair_scores else 0.0

    latencies = [int(r.get("latency_ms", 0)) for r in run_dicts]
    latency_p50_ms = int(round(_percentile(latencies, 0.5)))
    latency_p95_ms = int(round(_percentile(latencies, 0.95)))

    # latency_consistency_score in [0,1]
    if latency_p95_ms <= 0:
        latency_consistency_score = 1.0
    else:
        spread = latency_p95_ms - latency_p50_ms
        latency_consistency_score = max(
            0.0, min(1.0, 1.0 - spread / max(latency_p95_ms, 1))
        )

    overall_reliability_score = 100.0 * (
        0.25 * schema_valid_rate
        + 0.20 * json_valid_rate
        + 0.20 * field_stability_avg
        + 0.15 * actions_overlap_score
        + 0.20 * latency_consistency_score
    )

    return {
        "json_valid_rate": json_valid_rate,
        "schema_valid_rate": schema_valid_rate,
        "extracted_json_rate": extracted_json_rate,
        "field_stability_avg": field_stability_avg,
        "actions_overlap_score": actions_overlap_score,
        "latency_p50_ms": latency_p50_ms,
        "latency_p95_ms": latency_p95_ms,
        "latency_consistency_score": latency_consistency_score,
        "overall_reliability_score": overall_reliability_score,
    }

