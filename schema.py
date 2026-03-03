from enum import Enum
from typing import List, Optional, Tuple, Any, Dict

from pydantic import BaseModel, Field, ValidationError, field_validator


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class StructuredOutput(BaseModel):
    """Strict schema for model outputs."""

    risk_level: RiskLevel
    confidence: float = Field(..., ge=0.0, le=1.0)
    summary: str = Field(..., max_length=200)
    actions: List[str] = Field(..., min_length=1, max_length=5)

    @field_validator("actions")
    @classmethod
    def non_empty_actions(cls, v: List[str]) -> List[str]:
        for item in v:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("actions must contain non-empty strings")
        return v


def validate_structured_output(
    data: Any,
) -> Tuple[Optional[StructuredOutput], Optional[Dict[str, Any]]]:
    """
    Validate a parsed JSON object against the StructuredOutput schema.

    Returns (model, error_details). On success, error_details is None.
    On failure, model is None and error_details contains a structured error description.
    """
    try:
        model = StructuredOutput.model_validate(data)
        return model, None
    except ValidationError as exc:
        # Pydantic's .errors() output is already a structured list; wrap it for clarity.
        return None, {"errors": exc.errors()}

