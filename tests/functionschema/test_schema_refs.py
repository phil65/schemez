"""Tests for tool schemas with references, `allOf` and untyped properties."""

from enum import Enum
import json
from typing import Any

from pydantic import BaseModel, TypeAdapter, create_model
import pytest

from schemez import FunctionSchema, create_schema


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


def test_reused_recursive_models_are_resolved_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A completed recursive model is referenced instead of expanded on each path."""
    from schemez.functionschema import helpers

    names = [f"Model{i}" for i in range(7)]
    models = {
        name: create_model(
            name,
            **{f"to_{other}": (f"{other} | None", None) for other in names},
        )
        for name in names
    }
    for model in models.values():
        model.model_rebuild(_types_namespace=models)

    expansions: dict[type[BaseModel], int] = {}
    original = helpers._object_schema

    def count_expansions(typ: Any, ctx: Any, is_parameter: bool) -> dict[str, Any]:
        expansions[typ] = expansions.get(typ, 0) + 1
        return original(typ, ctx, is_parameter)

    monkeypatch.setattr(helpers, "_object_schema", count_expansions)

    def tool(value: Any) -> None: ...

    tool.__annotations__["value"] = models["Model0"]

    schema = create_schema(tool)

    assert set(schema.parameters["$defs"]) == set(names)
    assert max(expansions.values()) == 1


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


def test_definitions_that_use_each_other_stay_small() -> None:
    """Copies would double the size with each of the 20 levels."""
    defs: dict[str, Any] = {
        f"M{i}": {
            "type": "object",
            "properties": {side: {"$ref": f"#/$defs/M{i + 1}"} for side in ("left", "right")},
        }
        for i in range(20)
    }
    defs["M20"] = {"type": "string"}
    cleaned = clean({"a": {"$ref": "#/$defs/M0"}}, **{"$defs": defs})
    assert len(json.dumps(cleaned)) < 20_000  # noqa: PLR2004

    prop, depth = cleaned["properties"]["a"], 0
    while prop != {"type": "string"}:
        if "$ref" in prop:
            prop = cleaned["$defs"][prop["$ref"].removeprefix("#/$defs/")]
        prop, depth = prop["properties"]["right"], depth + 1
    assert depth == 20  # noqa: PLR2004


@pytest.mark.parametrize("in_definition", [False, True])
def test_true_and_false_as_schema(in_definition: bool) -> None:
    """`true` is any value (Rust's schemars writes it), `false` no value."""
    text = {"type": "string"}
    properties: dict[str, Any] = {
        "any": True,
        "forbidden": False,
        "items": {"type": "array", "items": True},
        "empty": {"type": "array", "items": False},
        "pair": {"type": "array", "prefixItems": [text, text], "items": False},
        "any_of": {"anyOf": [True, text]},
        "any_of_false": {"anyOf": [False, text]},
        "nullable": {"oneOf": [True, {"type": "null"}]},
        "all_of": {"allOf": [True, text]},
        "all_of_false": {"allOf": [False, text]},
        "map": {"type": "object", "additionalProperties": True},
        "closed": {"type": "object", "additionalProperties": False},
        "ref": {"$ref": "#/$defs/Any"},
        "ref_false": {"$ref": "#/$defs/Never"},
    }
    defs = {"Any": True, "Never": False, "Entry": {"type": "object", "properties": properties}}
    if in_definition:
        cleaned = clean({"entry": {"$ref": "#/$defs/Entry"}}, **{"$defs": defs})
        result = cleaned["properties"]["entry"]["properties"]
    else:
        result = clean(properties, **{"$defs": defs})["properties"]
    assert result == {
        "any": {},
        "items": {"type": "array", "items": {}},
        "empty": {"type": "array", "items": {"not": {}}},
        "pair": {"type": "array", "items": {}},
        "any_of": {"anyOf": [{}, text]},
        "any_of_false": text,
        "nullable": {},
        "all_of": text,
        "all_of_false": {"type": "string", "not": {}},
        "map": {"type": "object", "properties": {}, "additionalProperties": True},
        "closed": {"type": "object", "properties": {}, "additionalProperties": False},
        "ref": {},
        "ref_false": {"not": {}},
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
