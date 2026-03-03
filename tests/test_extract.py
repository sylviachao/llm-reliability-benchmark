import json

from extract import extract_json_from_text


def test_extract_fenced_json():
    body = """Here is your result:

```json
{"foo": 1}
```

Thanks."""
    result = extract_json_from_text(body)
    assert result.extracted_json is True
    assert result.json_valid is True
    assert result.parsed_json == {"foo": 1}


def test_extract_leading_trailing_text():
    body = "Explanation first.\n\n{\"bar\": 2}\n\nMore text."
    result = extract_json_from_text(body)
    assert result.extracted_json is True
    assert result.json_valid is True
    assert result.parsed_json == {"bar": 2}


def test_extract_multiple_json_blocks_uses_first():
    body = """{"a": 1}

{"b": 2}
"""
    result = extract_json_from_text(body)
    assert result.extracted_json is True
    assert result.json_valid is True
    assert result.parsed_json == {"a": 1}


def test_extract_invalid_json():
    body = "```json\n{\"a\": 1,,}\n```"
    result = extract_json_from_text(body)
    assert result.extracted_json is True
    assert result.json_valid is False
    assert result.parsed_json is None
    assert isinstance(result.parse_error_message, str)
    assert result.parse_error_message

