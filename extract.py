import json
import re
from dataclasses import dataclass
from typing import Any, Optional, Tuple, Dict


@dataclass
class ExtractionResult:
    extracted_json: bool
    json_valid: bool
    parsed_json: Optional[Any]
    parse_error_message: Optional[str]


FENCED_JSON_RE = re.compile(r"```json(.*?)(```|$)", re.DOTALL | re.IGNORECASE)


def _extract_fenced_json(text: str) -> Optional[str]:
    match = FENCED_JSON_RE.search(text)
    if not match:
        return None
    content = match.group(1)
    return content.strip()


def _extract_braced_json(text: str) -> Optional[str]:
    """
    Find the first balanced {...} substring in the text.
    """
    start = None
    depth = 0
    for idx, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    return text[start : idx + 1]
    return None


def extract_json_from_text(text: str) -> ExtractionResult:
    """
    Best-effort JSON extraction, following the README algorithm:

    1. If output contains a fenced block ```json ... ```, extract the first such block.
    2. Else attempt to find the first balanced `{ ... }` substring.
    3. Try json.loads on extracted text.
    4. Track detailed errors if parsing fails.
    """
    extracted = False
    candidate: Optional[str] = _extract_fenced_json(text)

    if candidate is None:
        candidate = _extract_braced_json(text)

    if candidate is None:
        return ExtractionResult(
            extracted_json=False,
            json_valid=False,
            parsed_json=None,
            parse_error_message="No JSON candidate found",
        )

    extracted = True
    try:
        parsed = json.loads(candidate)
        return ExtractionResult(
            extracted_json=extracted,
            json_valid=True,
            parsed_json=parsed,
            parse_error_message=None,
        )
    except json.JSONDecodeError as exc:
        return ExtractionResult(
            extracted_json=extracted,
            json_valid=False,
            parsed_json=None,
            parse_error_message=str(exc),
        )


def extract_with_metadata(text: str) -> Tuple[Dict[str, Any], Optional[Any]]:
    """
    Convenience wrapper that returns metadata aligned with the report schema:

    - extracted_json (bool)
    - json_valid (bool)
    - parse_error_message (str | None)
    - parsed_json (object | None)
    """
    result = extract_json_from_text(text)
    meta = {
        "extracted_json": result.extracted_json,
        "json_valid": result.json_valid,
        "parse_error_message": result.parse_error_message,
    }
    return meta, result.parsed_json

