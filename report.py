from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


def save_json_report(data: Dict[str, Any], out_path: str | Path) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json_report(in_path: str | Path) -> Dict[str, Any]:
    path = Path(in_path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def summarize_provider_error(reason: str) -> str:
    s = (reason or "").strip()
    if not s:
        return "Unknown error"

    first_line = s.splitlines()[0].strip()

    low = s.lower()
    if "missing " in low and "api_key" in low:
        return first_line

    if "insufficient_quota" in low or "exceeded your current quota" in low:
        return "Quota exceeded"

    if "429" in low or "rate limit" in low or "rate limited" in low:
        retry_after = None
        for line in s.splitlines():
            l = line.strip().lower()
            if "retry in" in l:
                retry_after = line.strip()
                break
            if "retry_delay" in l:
                retry_after = "Retry later"
                break
        return f"Rate limited (429){': ' + retry_after if retry_after else ''}"

    if "ollama" in low and "404" in low:
        return "Ollama endpoint not found (404)"

    if "404" in low and "not found" in low:
        return "Model not found (404)"

    if "cannot connect to ollama" in low:
        return "Cannot connect to Ollama"

    if len(first_line) > 160:
        return first_line[:157] + "..."

    return first_line


def generate_markdown_leaderboard(report: Dict[str, Any]) -> str:
    results = report.get("results", {})
    config = report.get("config", {}) or {}
    requested = config.get("requested_providers") or []
    active = config.get("active_providers") or config.get("providers") or []
    skipped = config.get("skipped_providers") or {}
    failed = config.get("failed_providers") or {}
    rows = []
    for provider_name, prompts in results.items():
        total_score = 0.0
        count = 0
        schema_rates = []
        json_rates = []
        latency_scores = []

        for prompt_data in prompts.values():
            metrics = prompt_data.get("metrics", {})
            if not metrics:
                continue
            total_score += metrics.get("overall_reliability_score", 0.0)
            count += 1
            schema_rates.append(metrics.get("schema_valid_rate", 0.0))
            json_rates.append(metrics.get("json_valid_rate", 0.0))
            latency_scores.append(metrics.get("latency_consistency_score", 0.0))

        if count == 0:
            continue

        avg_score = total_score / count
        avg_schema = sum(schema_rates) / len(schema_rates) if schema_rates else 0.0
        avg_json = sum(json_rates) / len(json_rates) if json_rates else 0.0
        avg_latency = sum(latency_scores) / len(latency_scores) if latency_scores else 0.0

        rows.append(
            {
                "provider": provider_name,
                "prompt_count": count,
                "avg_score": avg_score,
                "avg_schema": avg_schema,
                "avg_json": avg_json,
                "avg_latency": avg_latency,
            }
        )

    rows.sort(key=lambda r: r["avg_score"], reverse=True)

    lines = []
    lines.append(f"# Reliability Leaderboard ({datetime.utcnow().isoformat()}Z)")
    lines.append("")

    if requested and set(requested) - set(active):
        lines.append(
            "Note: Not all requested providers ran. Some were skipped or failed due to configuration or runtime errors."
        )
        lines.append("")

    lines.append(
        "| Provider | # Prompts | Avg Score | Schema Valid Rate | JSON Valid Rate | Latency Consistency |"
    )
    lines.append(
        "|---------:|----------:|----------:|-------------------:|----------------:|--------------------:|"
    )

    for r in rows:
        lines.append(
            f"| {r['provider']} | {r['prompt_count']} | {r['avg_score']:.1f} | "
            f"{r['avg_schema']:.2f} | {r['avg_json']:.2f} | {r['avg_latency']:.2f} |"
        )

    if not rows:
        lines.append("| _no providers_ | 0 | 0.0 | 0.0 | 0.0 | 0.0 |")

    combined_skipped: dict[str, Any] = {}
    if isinstance(skipped, dict):
        combined_skipped.update(skipped)
    if isinstance(failed, dict):
        for name, reason in failed.items():
            combined_skipped.setdefault(name, reason)

    if combined_skipped:
        lines.append("")
        lines.append("## Skipped Providers")
        for name in sorted(combined_skipped.keys()):
            reason = summarize_provider_error(str(combined_skipped[name]))
            lines.append(f"- **{name}**: {reason}")

    return "\n".join(lines) + "\n"