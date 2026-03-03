from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import typer
from dotenv import load_dotenv

from extract import extract_json_from_text
from metrics import compute_metrics_for_runs
from providers import (
    load_provider,
    Provider,
    ProviderConfigError,
    ProviderRuntimeError,
)
from schema import validate_structured_output
from report import save_json_report, load_json_report, generate_markdown_leaderboard


load_dotenv()  # Load environment variables from .env if present.

app = typer.Typer(help="Multi-provider LLM structured output reliability benchmark.")


def _load_prompts(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


async def _run_single_provider_prompt(
    provider: Provider,
    prompt: Dict[str, Any],
    runs: int,
    temperature: Optional[float],
) -> Dict[str, Any]:
    prompt_text = prompt["task_text"]
    run_records: List[Dict[str, Any]] = []

    for i in range(runs):
        start = time.perf_counter()
        raw = await provider.generate(
            prompt_text, temperature=temperature, run_index=i
        )
        latency_ms = int((time.perf_counter() - start) * 1000)

        extraction_result = extract_json_from_text(raw)
        parsed = extraction_result.parsed_json if extraction_result.json_valid else None

        model, schema_error = (None, None)
        schema_valid = False
        if parsed is not None:
            model, schema_error = validate_structured_output(parsed)
            schema_valid = model is not None

        run_records.append(
            {
                "index": i,
                "raw_text": raw,
                "extracted_json": extraction_result.extracted_json,
                "json_valid": extraction_result.json_valid,
                "schema_valid": schema_valid,
                "parsed_json": parsed if schema_valid else None,
                "parse_error_message": extraction_result.parse_error_message,
                "schema_error_details": schema_error,
                "latency_ms": latency_ms,
            }
        )

    metrics = compute_metrics_for_runs(run_records)
    return {
        "prompt": {"id": prompt["id"], "title": prompt["title"]},
        "metrics": metrics,
        "runs": run_records,
    }


def _build_run_metadata(
    requested_providers: List[str],
    runs: int,
    temperature: Optional[float],
    prompt_id: Optional[int],
    suite_name: Optional[str],
) -> Dict[str, Any]:
    created_at = datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
    run_suffix = "suite" if prompt_id is None else f"prompt{prompt_id}"
    run_id = f"{created_at.replace(':', '-').replace('Z', '')}_{run_suffix}"
    return {
        "run_id": run_id,
        "created_at": created_at,
        "config": {
            "requested_providers": requested_providers,
            "providers": [],
            "active_providers": [],
            "skipped_providers": {},
            "failed_providers": {},
            "runs": runs,
            "temperature": temperature,
            "prompt_id": prompt_id,
            "suite_name": suite_name,
        },
        "results": {},
    }


def _initialize_providers(
    provider_names: List[str],
) -> Tuple[Dict[str, Provider], Dict[str, str], Dict[str, str]]:
    """
    Attempt to initialize each requested provider.

    Returns (active_providers, skipped_providers_with_reason, failed_providers_with_reason).
    """
    active: Dict[str, Provider] = {}
    skipped: Dict[str, str] = {}
    failed: Dict[str, str] = {}
    for name in provider_names:
        try:
            provider = load_provider(name)
        except ProviderConfigError as exc:
            reason = str(exc)
            typer.echo(f"Skipping provider '{name}': {reason}")
            skipped[name] = reason
            continue
        except ProviderRuntimeError as exc:
            # Uncommon at init, but handle defensively.
            reason = exc.message
            typer.echo(
                f"Provider '{name}' failed during initialization: {reason}. Skipping."
            )
            failed[name] = reason
            continue
        active[name] = provider
    return active, skipped, failed


@app.command()
def run(
    prompt_id: int = typer.Option(..., "--prompt-id", help="Prompt id to run."),
    providers: str = typer.Option(
        "mock", "--providers", help="Comma-separated list of providers."
    ),
    runs: int = typer.Option(10, "--runs", help="Number of runs per provider."),
    temperature: Optional[float] = typer.Option(
        None, "--temperature", help="Sampling temperature (if supported)."
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", help="Output JSON file for run results."
    ),
) -> None:
    """Run a single prompt across multiple providers."""
    prompts = _load_prompts(Path("samples") / "prompts.json")
    prompt_map = {p["id"]: p for p in prompts}
    if prompt_id not in prompt_map:
        raise typer.BadParameter(f"Prompt id {prompt_id} not found in prompts.json")

    provider_list = [p.strip() for p in providers.split(",") if p.strip()]
    meta = _build_run_metadata(provider_list, runs, temperature, prompt_id, None)

    active_providers, skipped_providers, failed_providers = _initialize_providers(
        provider_list
    )
    config = meta["config"]
    config["providers"] = list(active_providers.keys())
    config["active_providers"] = list(active_providers.keys())
    config["skipped_providers"] = skipped_providers
    config["failed_providers"] = failed_providers

    async def _run_all() -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        tasks = []
        names = list(active_providers.keys())
        for name in names:
            provider = active_providers[name]
            tasks.append(
                _run_single_provider_prompt(
                    provider,
                    prompt_map[prompt_id],
                    runs=runs,
                    temperature=temperature,
                )
            )
        provider_results = await asyncio.gather(*tasks, return_exceptions=True)
        for name, data in zip(names, provider_results):
            if isinstance(data, ProviderConfigError):
                reason = str(data)
                typer.echo(f"Skipping provider '{name}': {reason}")
                skipped_providers[name] = reason
                continue
            if isinstance(data, ProviderRuntimeError):
                reason = data.message
                typer.echo(
                    f"Provider '{name}' failed: {reason}. Skipping remaining runs."
                )
                failed_providers[name] = reason
                skipped_providers.setdefault(name, reason)
                continue
            if isinstance(data, Exception):
                # Unexpected failure; surface to the user.
                raise data
            if data:
                results.setdefault(name, {})[str(prompt_id)] = data
        return results

    meta["results"] = asyncio.run(_run_all())
    # Recompute active providers based on who actually produced results.
    final_active = sorted(meta["results"].keys())
    config["active_providers"] = final_active
    config["providers"] = final_active
    config["skipped_providers"] = skipped_providers
    config["failed_providers"] = failed_providers

    if out is not None:
        save_json_report(meta, out)
    else:
        typer.echo(json.dumps(meta, indent=2))


@app.command()
def suite(
    providers: str = typer.Option(
        "mock", "--providers", help="Comma-separated list of providers."
    ),
    runs: int = typer.Option(10, "--runs", help="Number of runs per provider."),
    temperature: Optional[float] = typer.Option(
        None, "--temperature", help="Sampling temperature (if supported)."
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", help="Output JSON file for suite results."
    ),
    suite_name: str = typer.Option("default", "--suite-name", help="Suite name."),
) -> None:
    """Run the entire prompt suite across multiple providers."""
    prompts = _load_prompts(Path("samples") / "prompts.json")
    provider_list = [p.strip() for p in providers.split(",") if p.strip()]
    meta = _build_run_metadata(provider_list, runs, temperature, None, suite_name)

    active_providers, skipped_providers, failed_providers = _initialize_providers(
        provider_list
    )
    config = meta["config"]
    config["providers"] = list(active_providers.keys())
    config["active_providers"] = list(active_providers.keys())
    config["skipped_providers"] = skipped_providers
    config["failed_providers"] = failed_providers

    async def _run_suite() -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        disabled: Dict[str, str] = {}
        for prompt in prompts:
            tasks = []
            names = list(active_providers.keys())
            # Skip providers that have already failed in previous prompts.
            names = [n for n in names if n not in disabled]
            for name in names:
                provider = active_providers[name]
                tasks.append(
                    _run_single_provider_prompt(
                        provider,
                        prompt,
                        runs=runs,
                        temperature=temperature,
                    )
                )
            provider_results = await asyncio.gather(*tasks, return_exceptions=True)
            for name, data in zip(names, provider_results):
                if isinstance(data, ProviderConfigError):
                    reason = str(data)
                    typer.echo(f"Skipping provider '{name}': {reason}")
                    skipped_providers[name] = reason
                    disabled[name] = reason
                    continue
                if isinstance(data, ProviderRuntimeError):
                    reason = data.message
                    typer.echo(
                        f"Provider '{name}' failed: {reason}. Skipping remaining runs."
                    )
                    failed_providers[name] = reason
                    skipped_providers.setdefault(name, reason)
                    disabled[name] = reason
                    continue
                if isinstance(data, Exception):
                    # Unexpected failure; surface to the user.
                    raise data
                if data:
                    results.setdefault(name, {})[str(prompt["id"])] = data
        return results

    meta["results"] = asyncio.run(_run_suite())
    # Recompute active providers based on actual results.
    final_active = sorted(meta["results"].keys())
    config["active_providers"] = final_active
    config["providers"] = final_active
    config["skipped_providers"] = skipped_providers
    config["failed_providers"] = failed_providers

    if out is not None:
        save_json_report(meta, out)
    else:
        typer.echo(json.dumps(meta, indent=2))


@app.command()
def report(
    in_path: Path = typer.Option(..., "--in", help="Input JSON suite report."),
    out: Optional[Path] = typer.Option(
        None, "--out", help="Output Markdown summary file."
    ),
) -> None:
    """Generate a markdown summary leaderboard from a JSON suite report."""
    data = load_json_report(in_path)
    md = generate_markdown_leaderboard(data)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
    else:
        typer.echo(md)


if __name__ == "__main__":
    app()

