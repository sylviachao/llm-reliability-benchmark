import json
from pathlib import Path

from typer.testing import CliRunner

from benchmark import app
from providers.base import ProviderRuntimeError


def test_gemini_missing_key_recorded_in_skipped(tmp_path, monkeypatch):
    # Ensure GEMINI_API_KEY is not set
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    out_path = tmp_path / "suite_gemini.json"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "suite",
            "--providers",
            "mock,gemini",
            "--runs",
            "1",
            "--out",
            str(out_path),
        ],
    )

    assert result.exit_code == 0
    assert out_path.exists()

    data = json.loads(out_path.read_text(encoding="utf-8"))
    config = data["config"]
    assert "requested_providers" in config
    assert "skipped_providers" in config
    skipped = config["skipped_providers"]
    assert "gemini" in skipped
    assert skipped["gemini"] == "Missing GEMINI_API_KEY"
    # mock should still run
    assert "mock" in data["results"]


def test_ollama_unreachable_recorded_in_skipped(tmp_path, monkeypatch):
    # Point to a likely closed port to simulate unreachable Ollama
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")

    out_path = tmp_path / "suite_ollama.json"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "suite",
            "--providers",
            "mock,ollama",
            "--runs",
            "1",
            "--out",
            str(out_path),
        ],
    )

    assert result.exit_code == 0
    assert out_path.exists()

    data = json.loads(out_path.read_text(encoding="utf-8"))
    config = data["config"]
    skipped = config["skipped_providers"]
    assert "ollama" in skipped
    assert skipped["ollama"].startswith("Cannot connect to Ollama at")
    # mock should still run
    assert "mock" in data["results"]


def test_openai_missing_key_recorded_in_skipped(tmp_path, monkeypatch):
    # Ensure OPENAI_API_KEY is not set
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    out_path = tmp_path / "suite_openai_missing_key.json"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "suite",
            "--providers",
            "mock,openai",
            "--runs",
            "1",
            "--out",
            str(out_path),
        ],
    )

    assert result.exit_code == 0
    assert out_path.exists()

    data = json.loads(out_path.read_text(encoding="utf-8"))
    config = data["config"]
    skipped = config["skipped_providers"]
    assert "openai" in skipped
    assert skipped["openai"] == "Missing OPENAI_API_KEY"
    assert "mock" in data["results"]


def test_openai_runtime_quota_failure_recorded_and_suite_continues(
    tmp_path, monkeypatch
):
    # Provide a dummy key so the provider initializes.
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    # Patch generate to simulate a runtime quota failure.
    from providers.openai import OpenaiProvider

    async def failing_generate(self, prompt: str, **kwargs):
        raise ProviderRuntimeError(
            "OpenAI API error: insufficient_quota",
            retryable=False,
            status_code=429,
        )

    monkeypatch.setattr(OpenaiProvider, "generate", failing_generate, raising=False)

    out_path = tmp_path / "suite_openai_quota.json"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "suite",
            "--providers",
            "mock,openai",
            "--runs",
            "1",
            "--out",
            str(out_path),
        ],
    )

    assert result.exit_code == 0
    data = json.loads(out_path.read_text(encoding="utf-8"))
    config = data["config"]

    # OpenAI should be marked failed and skipped, mock should still run.
    assert "openai" in config["failed_providers"]
    assert (
        config["failed_providers"]["openai"]
        == "OpenAI API error: insufficient_quota"
    )
    assert "openai" in config["skipped_providers"]
    assert (
        config["skipped_providers"]["openai"]
        == "OpenAI API error: insufficient_quota"
    )
    assert "mock" in data["results"]

