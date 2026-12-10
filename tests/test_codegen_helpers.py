"""Code generation helpers in ``schemez.helpers`` (datamodel-code-generator)."""

import json
from typing import TYPE_CHECKING, Any
from urllib.parse import ParseResult
import warnings

import pytest

from schemez import jsonschema_to_code, openapi_to_code
from schemez.helpers import json_schema_to_pydantic_code
from schemez.schema_to_type import json_schema_to_pydantic_class


if TYPE_CHECKING:
    from pathlib import Path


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


def test_openapi_to_code_from_text() -> None:
    code = openapi_to_code(SPEC)
    assert "class Pet(BaseModel):" in code


def test_openapi_to_code_from_file_path(tmp_path: Path) -> None:
    """A file path is read, not parsed as the spec text itself (was InvalidFileFormatError)."""
    path = tmp_path / "api.yaml"
    path.write_text(SPEC)
    assert "class Pet(BaseModel):" in openapi_to_code(str(path))


def test_openapi_to_code_passes_urls_as_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    """A URL goes to the parser as a URL (it fetches it), not as spec text."""
    from datamodel_code_generator.parser import openapi

    seen: list[object] = []

    class FakeParser:
        def __init__(self, *, source: object, **kwargs: object) -> None:
            seen.append(source)

        def parse(self) -> str:
            return "code"

    monkeypatch.setattr(openapi, "OpenAPIParser", FakeParser)
    assert openapi_to_code("https://example.com/openapi.yaml") == "code"
    assert isinstance(seen[0], ParseResult)
    assert seen[0].geturl() == "https://example.com/openapi.yaml"


@pytest.mark.parametrize(
    "generate",
    [
        lambda: jsonschema_to_code(json.dumps(SCHEMA), class_name="Person"),
        lambda: openapi_to_code(SPEC),
        lambda: json_schema_to_pydantic_class(SCHEMA, class_name="Person"),
    ],
)
def test_codegen_targets_python_314(generate: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Generated code targets the oldest Python schemez supports (3.14)."""
    from datamodel_code_generator import PythonVersion, model

    targets: list[object] = []
    original = model.get_data_model_types

    def record(*args: Any, **kwargs: Any) -> Any:
        targets.append(kwargs.get("target_python_version"))
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "get_data_model_types", record)
    generate()
    assert targets == [PythonVersion.PY_314]
