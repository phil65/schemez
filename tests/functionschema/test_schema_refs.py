"""Tests for tool schemas with references, `allOf` and untyped properties."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, TypeAdapter
import pytest

from schemez import FunctionSchema


class Color(Enum):
    RED = "red"
    BLUE = "blue"


class Filter(BaseModel):
    """A filter."""

    limit: int
    color: Color = Color.RED


class Tree(BaseModel):
    name: str
    children: list[Tree] = []


FILTER = {
    "type": "object",
    "description": "A filter.",
    "properties": {
        "limit": {"type": "integer"},
        "color": {"type": "string", "enum": ["red", "blue"], "default": "red"},
    },
    "required": ["limit"],
}
TREE = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "children": {"type": "array", "items": {"$ref": "#/$defs/Tree"}},
    },
    "required": ["name"],
}


def clean(properties: dict[str, Any], **schema: Any) -> dict[str, Any]:
    """The parameters of a tool with these properties, after from_dict."""
    parameters = {"type": "object", "properties": properties, **schema}
    result = FunctionSchema.from_dict({"name": "search", "parameters": parameters})
    return dict(result.parameters)


def test_parameters_with_models() -> None:
    def search(
        flt: Filter,
        filters: list[Filter],
        by_name: dict[str, Filter],
        either: int | Filter,
        color: Color = Color.BLUE,
        maybe: Filter | None = None,
    ) -> None: ...

    schema = TypeAdapter(search).json_schema()
    cleaned = clean(**{k: v for k, v in schema.items() if k != "type"})
    assert "$defs" not in cleaned
    assert cleaned["properties"] == {
        "flt": FILTER,
        "filters": {"type": "array", "items": FILTER},
        "by_name": {"type": "object", "properties": {}, "additionalProperties": FILTER},
        "either": {"anyOf": [{"type": "integer"}, FILTER]},
        "color": {"type": "string", "enum": ["red", "blue"], "default": "blue"},
        "maybe": FILTER,
    }


def test_recursive_models_stay_references() -> None:
    def show(tree: Tree, other: Tree | None = None) -> None: ...

    schema = TypeAdapter(show).json_schema()
    parameters = {"type": "object", **schema}
    result = FunctionSchema.from_dict({"name": "show", "parameters": parameters})
    ref = {"$ref": "#/$defs/Tree"}
    assert result.parameters["properties"] == {"tree": ref, "other": ref}
    assert dict(result.parameters)["$defs"] == {"Tree": TREE}
    result.to_python_signature()


def test_different_recursive_definitions_with_the_same_name() -> None:
    def node(ref: str, key: str) -> dict[str, Any]:
        return {"type": "object", "properties": {key: {"$ref": ref}}}

    a, b = "#/$defs/a/Node", "#/$defs/b/Node"
    defs = {"a": {"Node": node(a, "x")}, "b": {"Node": node(b, "y")}}
    cleaned = clean({"a": {"$ref": a}, "b": {"$ref": b}}, **{"$defs": defs})
    keys = {
        name: list(cleaned["$defs"][prop["$ref"].removeprefix("#/$defs/")]["properties"])
        for name, prop in cleaned["properties"].items()
    }
    assert keys == {"a": ["x"], "b": ["y"]}


def test_reference_keeps_the_description_next_to_it() -> None:
    prop = {"$ref": "#/$defs/F", "description": "What to find"}
    cleaned = clean({"a": prop, "b": {"$ref": "#/$defs/F"}}, **{"$defs": {"F": FILTER}})
    assert cleaned["properties"]["a"] == {**FILTER, "description": "What to find"}
    assert cleaned["properties"]["b"] == FILTER


def test_all_of_is_merged() -> None:
    base = {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}
    more = {"properties": {"id": {"description": "The id"}, "name": {"type": "string"}}}
    cleaned = clean(
        {"item": {"allOf": [{"$ref": "#/$defs/Base"}, more], "description": "An item"}},
        **{"$defs": {"Base": base}},
    )
    assert cleaned["properties"]["item"] == {
        "type": "object",
        "description": "An item",
        "properties": {
            "id": {"type": "integer", "description": "The id"},
            "name": {"type": "string"},
        },
        "required": ["id"],
    }


@pytest.mark.parametrize(
    ("prop", "expected"),
    [
        ({"enum": [1, 2]}, {"type": "integer", "enum": [1, 2]}),
        ({"enum": [1, 2.5]}, {"type": "number", "enum": [1, 2.5]}),
        ({"enum": ["a"]}, {"type": "string", "enum": ["a"]}),
        ({"enum": ["a", 1]}, {"enum": ["a", 1]}),
        ({"enum": [True]}, {"type": "boolean", "enum": [True]}),
        ({"description": "Anything"}, {"description": "Anything"}),
        ({"$ref": "#/$defs/Missing"}, {}),
        ({"allOf": []}, {}),
        (
            {"type": "object", "additionalProperties": {"type": "integer"}},
            {"type": "object", "properties": {}, "additionalProperties": {"type": "integer"}},
        ),
    ],
)
def test_untyped_and_map_properties(prop: dict[str, Any], expected: dict[str, Any]) -> None:
    assert clean({"value": prop})["properties"]["value"] == expected


def test_property_without_type_is_any() -> None:
    parameters = {"type": "object", "properties": {"value": {}}, "required": ["value"]}
    schema = FunctionSchema.from_dict({"name": "store", "parameters": parameters})
    assert schema.to_python_signature().parameters["value"].annotation is Any
