"""Code generation helpers in ``schemez.helpers`` (datamodel-code-generator)."""

import json
from typing import Any
import warnings

import pytest

from schemez import jsonschema_to_code, openapi_to_code
from schemez.helpers import json_schema_to_pydantic_code


SPEC = """\
openapi: 3.0.0
info: {title: t, version: "1"}
paths: {}
components:
  schemas:
    Pet:
      type: object
      properties:
        name: {type: string}
"""

SCHEMA: dict[str, Any] = {
    "title": "Person",
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name"],
}


@pytest.mark.parametrize(
    "generate",
    [
        lambda: json_schema_to_pydantic_code(SCHEMA, class_name="Person"),
        lambda: jsonschema_to_code(json.dumps(SCHEMA), class_name="Person"),
        lambda: openapi_to_code(SPEC),
    ],
)
def test_codegen_emits_no_deprecation_warning(generate: Any) -> None:
    """The formatter is chosen explicitly (datamodel-codegen warns about its default)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        code = generate()
    assert "class " in code
