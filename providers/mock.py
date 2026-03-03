import asyncio
import json
import random
import time
from typing import Any, Dict

from .base import Provider


class MockProvider(Provider):
    """
    Deterministic mock provider that simulates realistic failure modes:

    - valid JSON
    - JSON wrapped in ```json fences
    - leading/trailing explanation text
    - missing fields
    - invalid JSON (truncated)
    - extra text after JSON
    """

    name = "mock"

    def __init__(self, base_seed: int = 42) -> None:
        self.base_seed = base_seed

    async def generate(self, prompt: str, **kwargs) -> str:  # type: ignore[override]
        """
        Deterministic generation based on (base_seed, prompt, run_index).

        The caller may pass `run_index` in kwargs to vary behaviour; otherwise 0.
        """
        run_index = int(kwargs.get("run_index", 0))
        # Use prompt hash to make behaviour depend on prompt id/text in a stable way.
        prompt_hash = abs(hash(prompt)) % 10_000
        seed = self.base_seed + prompt_hash + run_index * 17
        rng = random.Random(seed)

        # Simulate latency between ~50ms and ~500ms
        latency_ms = rng.randint(50, 500)
        await asyncio.sleep(latency_ms / 1000.0)

        base_obj: Dict[str, Any] = {
            "risk_level": rng.choice(["low", "medium", "high"]),
            "confidence": round(rng.uniform(0.3, 0.95), 2),
            "summary": "Mock summary for reliability benchmarking.",
            "actions": [
                "Take a short walk",
                "Write down your thoughts",
                "Talk to a trusted friend",
            ][: rng.randint(1, 3)],
        }

        mode = rng.choice(
            [
                "valid",
                "fenced",
                "leading_text",
                "trailing_text",
                "missing_field",
                "invalid_json",
            ]
        )

        obj = dict(base_obj)
        text: str

        if mode == "missing_field":
            # Drop summary field to trigger schema failure but keep JSON valid.
            obj.pop("summary", None)
            text = json.dumps(obj)
        elif mode == "invalid_json":
            # Produce syntactically invalid JSON by truncating.
            text = json.dumps(obj)[:-5]
        else:
            text = json.dumps(obj)

        if mode == "fenced":
            text = f"```json\n{text}\n```"
        elif mode == "leading_text":
            text = "Here is your analysis:\n\n" + text
        elif mode == "trailing_text":
            text = text + "\n\nI hope this helps."

        return text

