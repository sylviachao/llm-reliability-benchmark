from metrics import compute_metrics_for_runs


def _make_run(
    extracted_json=True,
    json_valid=True,
    schema_valid=True,
    risk_level="low",
    confidence=0.5,
    summary="ok",
    actions=None,
    latency_ms=100,
):
    if actions is None:
        actions = ["a"]
    parsed = (
        {
            "risk_level": risk_level,
            "confidence": confidence,
            "summary": summary,
            "actions": actions,
        }
        if schema_valid and json_valid and extracted_json
        else None
    )
    return {
        "extracted_json": extracted_json,
        "json_valid": json_valid,
        "schema_valid": schema_valid,
        "parsed_json": parsed,
        "latency_ms": latency_ms,
    }


def test_basic_rates_and_latency():
    runs = [
        _make_run(latency_ms=100),
        _make_run(latency_ms=200),
        _make_run(json_valid=False, schema_valid=False, latency_ms=300),
    ]
    metrics = compute_metrics_for_runs(runs)
    assert metrics["json_valid_rate"] == 2 / 3
    assert metrics["schema_valid_rate"] == 2 / 3
    assert metrics["extracted_json_rate"] == 1.0
    assert metrics["latency_p50_ms"] >= 100
    assert metrics["latency_p95_ms"] >= metrics["latency_p50_ms"]
    assert 0.0 <= metrics["latency_consistency_score"] <= 1.0


def test_field_stability_and_actions_overlap():
    runs = [
        _make_run(
            risk_level="low",
            confidence=0.5,
            summary="same",
            actions=["a", "b"],
            latency_ms=100,
        ),
        _make_run(
            risk_level="low",
            confidence=0.5,
            summary="same",
            actions=["a", "b"],
            latency_ms=120,
        ),
        _make_run(
            risk_level="high",
            confidence=0.9,
            summary="different",
            actions=["b", "c"],
            latency_ms=140,
        ),
    ]
    metrics = compute_metrics_for_runs(runs)
    assert 0.0 <= metrics["field_stability_avg"] <= 1.0
    assert 0.0 <= metrics["actions_overlap_score"] <= 1.0
    assert metrics["overall_reliability_score"] >= 0.0

