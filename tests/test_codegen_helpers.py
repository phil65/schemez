"""Code generation helpers in ``schemez.helpers`` (oxmodel)."""

import io
import json
from typing import TYPE_CHECKING, Any

import pytest


pytest.importorskip("oxmodel")

from pydantic import BaseModel, ConfigDict

from schemez import helpers, jsonschema_to_code, openapi_to_code
from schemez.functionschema import FunctionSchema
from schemez.helpers import model_to_python_code, to_class_name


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


def test_jsonschema_to_code() -> None:
    code = jsonschema_to_code(SCHEMA)
    assert "class Person(BaseModel):\n    name: str\n    age: int | None = None" in code
    assert jsonschema_to_code(json.dumps(SCHEMA)) == code
    assert "class User(Schema):" in jsonschema_to_code(SCHEMA, "User", base_class="schemez.Schema")
    assert "type Names = list[str]" in jsonschema_to_code(
        {"type": "array", "items": {"type": "string"}}, "Names"
    )


def test_invalid_class_name() -> None:
    with pytest.raises(ValueError, match="invalid class name"):
        jsonschema_to_code(SCHEMA, "no-name")


def test_recursive_model_to_code() -> None:
    """The schema of a recursive model is only a `$ref`: no second class for it."""

    class Node(BaseModel):
        child: Node | None = None

    code = model_to_python_code(Node)
    assert model_to_python_code(Node, class_name="Node") == code
    assert code.count("class ") == 1
    assert "class Node(BaseModel):\n    child: Node | None = None" in code


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("get_weather", "GetWeather"),
        ("resolve-library-id", "ResolveLibraryId"),
        ("getUserInfo", "GetUserInfo"),
        ("_2fa", "Tool2fa"),
        ("天气", "Tool天气"),
        ("area_m²", "AreaM"),
        ("none", "None"),
    ],
)
def test_class_names_of_tools(name: str, expected: str) -> None:
    assert to_class_name(name) == expected
    schema = FunctionSchema(name=name, parameters=SCHEMA, returns=SCHEMA)  # ty: ignore[invalid-argument-type]
    assert f"class {expected}Params(BaseModel):" in schema.to_parameter_model_code()
    assert f"class {expected}Response(BaseModel):" in schema.to_return_model_code()


def test_model_names_win_over_titles() -> None:
    class User_Record(BaseModel):  # noqa: N801
        model_config = ConfigDict(title="API user v2")
        name: str

    class _Private(BaseModel):
        name: str

    class Empty(BaseModel):
        pass

    assert "class User_Record(BaseModel):" in model_to_python_code(User_Record)
    assert "class Private(BaseModel):" in model_to_python_code(_Private)
    assert "class Empty(BaseModel):\n    pass" in model_to_python_code(Empty)


def test_openapi_to_code_from_text() -> None:
    assert "class Pet(BaseModel):" in openapi_to_code(SPEC)


def test_openapi_to_code_from_file_path(tmp_path: Path) -> None:
    path = tmp_path / "api.yaml"
    path.write_text(SPEC)
    assert "class Pet(BaseModel):" in openapi_to_code(str(path))


def test_openapi_to_code_fetches_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    urls: list[str] = []

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        urls.append(url)
        return io.BytesIO(SPEC.encode())

    monkeypatch.setattr(helpers, "urlopen", urlopen)
    assert "class Pet(BaseModel):" in openapi_to_code("https://example.com/openapi.yaml")
    assert urls == ["https://example.com/openapi.yaml"]
