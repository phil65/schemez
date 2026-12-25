"""Regression tests for function schemas, callables, simple-mode types and docstrings."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import enum
import functools
import json
from typing import Annotated, Literal, ReadOnly, TypedDict

from pydantic import BaseModel, Field, JsonValue, RootModel
import pytest

from schemez import FunctionSchema, Schema, create_schema
from schemez.bind_kwargs import BoundFunction


# -- #42: single-model parameter in openai/jsonschema modes -------------------


class _User(BaseModel):
    name: str
    age: int = 0


class _Ids(RootModel[list[int]]):
    pass


_ANON = _User(name="anon")


@pytest.mark.parametrize("mode", ["simple", "openai", "jsonschema"])
def test_single_model_parameter_not_unwrapped(mode: Literal["simple", "openai", "jsonschema"]):
    def save(user: _User) -> None: ...
    def save_default(user: _User = _ANON) -> None: ...
    def save_for(user: _User, team: str) -> None: ...
    def load(ids: _Ids) -> None: ...

    assert list(create_schema(save, mode=mode).parameters["properties"]) == ["user"]
    assert create_schema(save, mode=mode).required == ["user"]
    assert list(create_schema(save_default, mode=mode).parameters["properties"]) == ["user"]
    assert create_schema(save_default, mode=mode).required == []
    assert list(create_schema(save_for, mode=mode).parameters["properties"]) == ["user", "team"]
    assert list(create_schema(load, mode=mode).parameters["properties"]) == ["ids"]


# -- #45: functools.partial, callable objects and BoundFunction ---------------


def test_partial_callable_object_and_bound_function_schemas() -> None:
    def search(index: str, query: str, limit: int = 10) -> list[str]:
        """Search an index.

        Args:
            index (str): Index name.
            query (str): Query text.
            limit (int): Max results.
        """
        return [index, query]

    class SearchTool:
        """Search tool."""

        def __call__(self, query: str) -> list[str]:
            return [query]

    partial_fn = functools.partial(search, "docs")
    bound_fn = BoundFunction(search, index="docs")
    callable_obj = SearchTool()

    for mode in ("simple", "jsonschema", "openai"):
        p_schema = create_schema(partial_fn, mode=mode)
        assert p_schema.description == "Search an index."
        assert list(p_schema.parameters["properties"]) == ["query", "limit"]
        assert p_schema.parameters["properties"]["query"]["type"] == "string"
        assert p_schema.returns == {"type": "array", "items": {"type": "string"}}

        o_schema = create_schema(callable_obj, mode=mode)
        assert o_schema.description == "Search tool."
        assert list(o_schema.parameters["properties"]) == ["query"]
        assert o_schema.parameters["properties"]["query"]["type"] == "string"
        assert o_schema.returns == {"type": "array", "items": {"type": "string"}}

        b_schema = create_schema(bound_fn, mode=mode)
        assert b_schema.description == "Search an index."
        assert list(b_schema.parameters["properties"]) == ["query", "limit"]
        assert b_schema.returns == {"type": "array", "items": {"type": "string"}}

    assert bound_fn("cats") == ["docs", "cats"]
    assert "index (str):" not in (bound_fn.__doc__ or "")
    assert "query (str):" in (bound_fn.__doc__ or "")


def test_bound_function_positional_only_and_varargs() -> None:
    def fn(a: int, /, b: str, *rest: int, flag: bool = False) -> tuple[Any, ...]:
        return (a, b, rest, flag)

    from typing import Any

    bound = BoundFunction(fn, b="hi")
    assert bound(1, 2, 3, flag=True) == (1, "hi", (2, 3), True)


# -- #49: simple mode generic classes, JsonValue, TypeVar, ReadOnly, RootModel


type _Tree = int | list[_Tree]


def test_simple_mode_generic_classes_jsonvalue_typevar_readonly_rootmodel() -> None:
    @dataclass
    class Page[T]:
        items: list[T]

    class Box[T](TypedDict):
        value: T

    class Move(TypedDict):
        x: ReadOnly[int]

    def tool[T: int](
        page: Page[int],
        box: Box[str],
        move: Move,
        ids: _Ids,
        data: JsonValue,
        value: T,
    ) -> None: ...

    props = create_schema(tool).parameters["properties"]
    assert props["page"] == {
        "type": "object",
        "properties": {"items": {"type": "array", "items": {"type": "integer"}}},
        "required": ["items"],
    }
    assert props["box"] == {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
    }
    assert props["move"] == {
        "type": "object",
        "properties": {"x": {"type": "integer"}},
        "required": ["x"],
    }
    assert props["ids"] == {"type": "array", "items": {"type": "integer"}}
    assert props["data"] == {}
    assert props["value"] == {"type": "integer"}


def test_simple_mode_recursive_type_alias() -> None:
    def count(tree: _Tree) -> int:
        return 0

    params = create_schema(count).parameters
    assert params["properties"]["tree"] == {"$ref": "#/$defs/_Tree"}
    assert params["$defs"]["_Tree"] == {
        "anyOf": [
            {"type": "integer"},
            {"type": "array", "items": {"$ref": "#/$defs/_Tree"}},
        ]
    }


# -- #51: multiline first paragraph & NumPy/Google Keyword Args/Sphinx docs ---


def test_multiline_description_and_parameter_docstrings() -> None:
    def search(query: str) -> None:
        """Search all documents and return the best matches, ordered by
        score, without the archived ones.

        Second paragraph ignored.
        """  # noqa: D205

    def move(x: int, y: int) -> None:
        """Move.

        Parameters
        ----------
        x, y : int
            Where to.
        """

    def draw(x: int, *, color: str = "red") -> None:
        """Draw.

        Args:
            x: Position

        Keyword Args:
            color: Name of the color
        """

    def stop(delay: int) -> None:
        """Stop.

        :param delay: Seconds to wait"""  # noqa: D209

    assert create_schema(search).description == (
        "Search all documents and return the best matches, ordered by score, without the archived"
        " ones."
    )

    for func, expected in (
        (move, {"x": "Where to.", "y": "Where to."}),
        (draw, {"x": "Position", "color": "Name of the color"}),
        (stop, {"delay": "Seconds to wait"}),
    ):
        props = create_schema(func).parameters["properties"]
        assert {k: v.get("description") for k, v in props.items()} == expected
        model = Schema.for_function(func)
        assert {k: v.description for k, v in model.model_fields.items()} == expected
    assert Schema.for_function(stop).__doc__ == "Stop."


# -- #57: Decimal limits, non-JSON enums, const, exclude_types ----------------


def test_decimal_limits_and_non_json_enums_are_json_serializable() -> None:
    class Holiday(enum.Enum):
        NEW_YEAR = date(2026, 1, 1)

    def pay(
        amount: Annotated[Decimal, Field(gt=Decimal("0"), le=Decimal("99.5"))],
        day: Holiday = Holiday.NEW_YEAR,
    ) -> None: ...

    schema = create_schema(pay)
    dumped = json.dumps(schema.model_dump_openai())
    assert dumped
    props = schema.parameters["properties"]
    assert props["amount"]["exclusiveMinimum"] == 0.0
    assert props["amount"]["maximum"] == 99.5  # noqa: PLR2004
    assert props["day"]["enum"] == ["2026-01-01"]


def test_from_dict_preserves_const() -> None:
    kinds = [
        {"type": "object", "properties": {"kind": {"type": "string", "const": kind}}}
        for kind in ("email", "sms")
    ]
    parameters = {"type": "object", "properties": {"to": {"oneOf": kinds}}}
    schema = FunctionSchema.from_dict({"name": "send", "parameters": parameters})
    assert schema.parameters["properties"]["to"] == {
        "anyOf": [
            {"type": "object", "properties": {"kind": {"type": "string", "enum": ["email"]}}},
            {"type": "object", "properties": {"kind": {"type": "string", "enum": ["sms"]}}},
        ]
    }


def test_exclude_types_does_not_drop_matching_literal_values() -> None:
    class Context:
        pass

    def run(ctx: Context, scope: Literal["Context", "File"], text: str) -> None: ...

    for mode in ("simple", "openai", "jsonschema"):
        props = create_schema(run, exclude_types=[Context], mode=mode).parameters["properties"]
        assert list(props) == ["scope", "text"]
