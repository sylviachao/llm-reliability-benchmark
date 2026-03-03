import os
from typing import Any, Optional

import anthropic

from .base import Provider, ProviderConfigError, ProviderRuntimeError


class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(self, model: str = "claude-3-5-sonnet-latest") -> None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ProviderConfigError("Missing ANTHROPIC_API_KEY")
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model

    async def generate(self, prompt: str, **kwargs: Any) -> str:  # type: ignore[override]
        temperature: Optional[float] = kwargs.get("temperature")

        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=512,
                temperature=float(temperature) if temperature is not None else None,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as exc:  # pragma: no cover - external SDK details
            # Anthropic errors are treated as runtime failures.
            raise ProviderRuntimeError(f"Anthropic API error: {exc}", retryable=True) from exc

        parts = []
        for block in getattr(response, "content", []) or []:
            text = getattr(block, "text", None)
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)

