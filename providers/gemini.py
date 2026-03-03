import os
from typing import Any, Optional

import google.generativeai as genai

from .base import Provider, ProviderConfigError, ProviderRuntimeError


class GeminiProvider(Provider):
    name = "gemini"

    def __init__(self, model: str = "gemini-1.5-flash") -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ProviderConfigError("Missing GEMINI_API_KEY")
        genai.configure(api_key=api_key)

        env_model = (os.getenv("GEMINI_MODEL") or "").strip()
        base_candidates = [env_model] if env_model else [
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-1.5-flash-latest",
            "gemini-1.5-pro-latest",
            model,
        ]
        self._candidates = self._expand_model_candidates(base_candidates)
        self._idx = 0
        self._model = genai.GenerativeModel(self._candidates[self._idx])

    @staticmethod
    def _expand_model_candidates(names: list[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for n in names:
            n = (n or "").strip()
            if not n:
                continue
            variants = [n] if n.startswith("models/") else [n, f"models/{n}"]
            for v in variants:
                if v not in seen:
                    out.append(v)
                    seen.add(v)
        if not out:
            out = ["gemini-2.5-flash-lite", "models/gemini-2.5-flash-lite"]
        return out

    def _is_model_not_found(self, exc: Exception) -> bool:
        s = str(exc)
        return ("404" in s) and ("not found" in s or "is not found" in s or "models/" in s)

    def _advance_model(self) -> bool:
        if self._idx + 1 >= len(self._candidates):
            return False
        self._idx += 1
        self._model = genai.GenerativeModel(self._candidates[self._idx])
        return True

    async def generate(self, prompt: str, **kwargs: Any) -> str:  # type: ignore[override]
        temperature: Optional[float] = kwargs.get("temperature")
        generation_config: dict[str, Any] = {}
        if temperature is not None:
            generation_config["temperature"] = float(temperature)

        last_exc: Optional[Exception] = None
        while True:
            try:
                if generation_config:
                    response = self._model.generate_content(
                        prompt, generation_config=generation_config
                    )
                else:
                    response = self._model.generate_content(prompt)
                text = getattr(response, "text", None)
                if isinstance(text, str):
                    return text
                return str(response)
            except Exception as exc:
                last_exc = exc
                if self._is_model_not_found(exc) and self._advance_model():
                    continue
                raise ProviderRuntimeError(f"Gemini API error: {exc}", retryable=True) from exc
