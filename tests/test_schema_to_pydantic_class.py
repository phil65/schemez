"""JSON Schema -> pydantic class via oxmodel (``schema_to_type.main_impl``)."""

from typing import Any

from pydantic import BaseModel, ValidationError
import pytest


pytest.importorskip("oxmodel")

from schemez import Schema
from schemez.schema_to_type import json_schema_to_pydantic_class


SCHEMA: dict[str, Any] = {
    "title": "Person",
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "The name."},
        "age": {"type": "integer", "minimum": 0},
        "kind": {"enum": ["a", "b"]},
    },
    "required": ["name"],
}


def test_creates_a_validating_model() -> None:
    model = json_schema_to_pydantic_class(SCHEMA, class_name="Person")
    assert model.__name__ == "Person"
    person = model.model_validate({"name": "x", "age": 3, "kind": "a"})
    assert person.model_dump() == {"name": "x", "age": 3, "kind": "a"}
    with pytest.raises(ValidationError):
        model.model_validate({"age": -1})


def test_custom_base_class_with_attribute_docstrings() -> None:
    """A `Schema` base (attribute docstrings on) works for exec'd classes too."""
    model = json_schema_to_pydantic_class(SCHEMA, class_name="Person", base_class=Schema)
    assert issubclass(model, Schema)
    with pytest.raises(ValidationError):  # extra="forbid" from Schema
        model.model_validate({"name": "x", "unknown": 1})


def test_json_string_input() -> None:
    import json

    model = json_schema_to_pydantic_class(json.dumps(SCHEMA), class_name="Person")
    assert issubclass(model, BaseModel)
    assert model(name="y").name == "y"  # ty: ignore[unresolved-attribute]


def test_nested_and_recursive_defs() -> None:
    pet = {
        "type": "object",
        "properties": {
            "kind": {"enum": ["cat", "dog"]},
            "friends": {"type": "array", "items": {"$ref": "#/$defs/Pet"}},
        },
    }
    schema = {
        "title": "Owner",
        "type": "object",
        "properties": {"name": {"type": "string"}, "pet": {"$ref": "#/$defs/Pet"}},
        "required": ["name"],
        "$defs": {"Pet": pet},
    }
    model = json_schema_to_pydantic_class(schema, class_name="Owner")
    data = {"name": "x", "pet": {"kind": "cat", "friends": [{"kind": "dog"}]}}
    assert model.model_validate(data).model_dump(exclude_none=True) == data


def test_schema_from_json_schema_with_constraints() -> None:
    """The public entry point (`Schema.from_json_schema`) with constrained fields."""
    model = Schema.from_json_schema(SCHEMA)
    assert model.model_validate({"name": "x", "age": 1}).model_dump(exclude_none=True) == {
        "name": "x",
        "age": 1,
    }


def test_local_base_class_with_aliases() -> None:
    """The base class needn't be importable; aliases are used in both directions."""

    class Base(BaseModel):
        def hello(self) -> str:
            return "hello"

    schema = {"type": "object", "properties": {"a-b": {"type": "integer"}}}
    model = json_schema_to_pydantic_class(schema, class_name="Thing", base_class=Base)
    instance = model.model_validate({"a-b": 1})
    assert instance.hello() == "hello"
    assert instance.model_dump() == {"a-b": 1}


def test_schema_of_a_recursive_model() -> None:
    class Node(BaseModel):
        name: str
        child: Node | None = None

    for class_name in (None, "Node"):
        model = json_schema_to_pydantic_class(Node.model_json_schema(), class_name)
        data = {"name": "a", "child": {"name": "b", "child": None}}
        assert model.model_validate(data).model_dump() == data


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "array", "items": {"type": "string"}},
        {"type": "string"},
        {"type": "object", "additionalProperties": {"type": "integer"}},
    ],
)
def test_schema_without_a_class(schema: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="no model class"):
        json_schema_to_pydantic_class(schema, class_name="Thing")
