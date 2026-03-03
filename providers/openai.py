import os
from typing import Any, Optional

from openai import OpenAI

from .base import Provider, ProviderConfigError, ProviderRuntimeError


class OpenaiProvider(Provider):
    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ProviderConfigError("Missing OPENAI_API_KEY")
        self._client = OpenAI(api_key=api_key)
        self._model = model

    async def generate(self, prompt: str, **kwargs: Any) -> str:  # type: ignore[override]
        temperature: Optional[float] = kwargs.get("temperature")

        params: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if temperature is not None:
            params["temperature"] = float(temperature)

        try:
            # OpenAI client is synchronous; calling directly is acceptable for this CLI.
            response = self._client.chat.completions.create(**params)
        except Exception as exc:  # pragma: no cover - network/quota specifics
            status_code = getattr(exc, "status_code", None)
            # Default: treat as non-retryable client/server error unless clearly 5xx.
            retryable = True
            if isinstance(status_code, int):
                if status_code == 429:
                    retryable = False
                elif 500 <= status_code < 600:
                    retryable = True
                else:
                    retryable = False
            message = f"OpenAI API error: {exc}"
            raise ProviderRuntimeError(message, retryable=retryable, status_code=status_code) from exc

        message = response.choices[0].message
        content = getattr(message, "content", "") or ""
        return content

