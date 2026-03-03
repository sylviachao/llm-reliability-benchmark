import pytest

from schema import StructuredOutput, validate_structured_output, RiskLevel


def test_schema_valid_instance():
    data = {
        "risk_level": "medium",
        "confidence": 0.8,
        "summary": "All good.",
        "actions": ["Do something"],
    }
    model, err = validate_structured_output(data)
    assert err is None
    assert isinstance(model, StructuredOutput)
    assert model.risk_level == RiskLevel.MEDIUM


@pytest.mark.parametrize(
    "bad_field_data",
    [
        {"confidence": 0.8, "summary": "x", "actions": ["a"]},  # missing risk_level
        {
            "risk_level": "medium",
            "summary": "x",
            "actions": ["a"],
        },  # missing confidence
        {
            "risk_level": "medium",
            "confidence": 0.8,
            "actions": ["a"],
        },  # missing summary
        {
            "risk_level": "medium",
            "confidence": 0.8,
            "summary": "x",
        },  # missing actions
    ],
)
def test_schema_missing_fields(bad_field_data):
    model, err = validate_structured_output(bad_field_data)
    assert model is None
    assert err is not None
    assert "errors" in err


def test_schema_wrong_types_and_ranges():
    # Wrong type for confidence
    data = {
        "risk_level": "medium",
        "confidence": "high",
        "summary": "x",
        "actions": ["a"],
    }
    model, err = validate_structured_output(data)
    assert model is None
    assert err is not None

    # Out-of-range confidence
    data["confidence"] = 2.0
    model, err = validate_structured_output(data)
    assert model is None

    # Actions length outside 1..5
    data = {
        "risk_level": "medium",
        "confidence": 0.5,
        "summary": "x",
        "actions": [],
    }
    model, err = validate_structured_output(data)
    assert model is None

    data["actions"] = ["a"] * 6
    model, err = validate_structured_output(data)
    assert model is None

