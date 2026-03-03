import os
from typing import Any, Optional

import httpx

from .base import Provider, ProviderConfigError, ProviderRuntimeError


class OllamaProvider(Provider):
    name = "ollama"

    def __init__(self, base_url: Optional[str] = None, model: str = "llama3.1") -> None:
        base = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self._base_url = base.rstrip("/")
        self._model = model
        # check if the ollama server is running
        try:
            with httpx.Client(timeout=5.0) as client:
                r = client.get(f"{self._base_url}/api/tags")
                r.raise_for_status()
        except Exception as exc:
            raise ProviderConfigError(
                f"Cannot connect to Ollama at {self._base_url}"
            ) from exc

    async def generate(self, prompt: str, **kwargs: Any) -> str:  # type: ignore[override]
        temperature: Optional[float] = kwargs.get("temperature")

        payload: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
        }
        if temperature is not None:
            payload["options"] = {"temperature": float(temperature)}

        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(f"{self._base_url}/api/generate", json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.TimeoutException as exc:
            raise ProviderRuntimeError(
                "Ollama request timed out", retryable=True
            ) from exc
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            raise ProviderRuntimeError(
                f"Ollama HTTP error: {status_code}",
                retryable=False,
                status_code=status_code,
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderRuntimeError(
                f"Cannot connect to Ollama at {self._base_url}",
                retryable=False,
            ) from exc

        return str(data.get("response", ""))