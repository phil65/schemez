"""Simple-mode schemas for postponed annotations, unions, literals and recursion."""

from collections import deque  # noqa: TC003
from collections.abc import (  # noqa: TC003
    Iterable,
    Mapping,
    MutableMapping,
    Sequence,
    Set as AbstractSet,
)
import dataclasses
import datetime as dt
import enum
import json
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

import pydantic
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from schemez import create_schema


@dataclasses.dataclass
class Cfg:
    retries: int
    tags: list[str]
    ratio: float = 0.5


class TD(TypedDict):
    n: int
    label: NotRequired[str]


class Color(enum.IntEnum):
    RED = 1
    GREEN = 2


class Tree(BaseModel):
    name: str
    kids: list[Tree] = []


@dataclasses.dataclass
class Node:
    value: int
    next: Node | None = None


class Inner(BaseModel):
    depth: int = Field(3, description="How deep to go")


def _props(func: Any) -> dict[str, Any]:
    return create_schema(func).parameters["properties"]


def test_postponed_dataclass_and_typeddict_fields() -> None:
    def f(cfg: Cfg, td: TD) -> None:
        pass

    props = _props(f)
    assert props["cfg"]["properties"] == {
        "retries": {"type": "integer"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "ratio": {"type": "number", "default": 0.5},
    }
    assert props["cfg"]["required"] == ["retries", "tags"]
    assert props["td"]["properties"] == {"n": {"type": "integer"}, "label": {"type": "string"}}
    assert props["td"]["required"] == ["n"]


def test_union_becomes_any_of() -> None:
    def f(a: int | str, b: str | None = None, c: int | None = 1) -> None:
        pass

    props = _props(f)
    assert props["a"] == {"anyOf": [{"type": "integer"}, {"type": "string"}]}
    # An optional parameter with a None default stays a plain type (it may be omitted).
    assert props["b"] == {"type": "string"}
    assert props["c"] == {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": 1}


def test_literal_and_enum_types_follow_values() -> None:
    def f(
        b: Literal[1, 2],
        c: Color,
        s: Literal["x", "y"],
        mixed: Literal[1, "a"],
        flag: Literal[True] = True,
    ) -> None:
        pass

    props = _props(f)
    assert props["b"] == {"type": "integer", "enum": [1, 2]}
    assert props["c"] == {"type": "integer", "enum": [1, 2]}
    assert props["s"] == {"type": "string", "enum": ["x", "y"]}
    assert props["mixed"] == {
        "anyOf": [{"type": "integer", "enum": [1]}, {"type": "string", "enum": ["a"]}]
    }
    assert props["flag"] == {"type": "boolean", "enum": [True], "default": True}


def test_tuple_any_and_nested_field_metadata() -> None:
    def f(d: tuple[int, str], v: tuple[int, ...], e: Any, inner: Inner) -> None:
        pass

    props = _props(f)
    assert props["d"] == {
        "type": "array",
        "prefixItems": [{"type": "integer"}, {"type": "string"}],
        "minItems": 2,
        "maxItems": 2,
    }
    assert props["v"] == {"type": "array", "items": {"type": "integer"}}
    assert props["e"] == {}
    assert props["inner"]["properties"]["depth"] == {
        "type": "integer",
        "description": "How deep to go",
        "default": 3,
    }


def test_self_reference_uses_defs() -> None:
    def f(tree: Tree, node: Node) -> None:
        pass

    schema = create_schema(f)
    params = schema.parameters
    assert params["properties"]["tree"] == {"$ref": "#/$defs/Tree"}
    assert params["properties"]["node"] == {"$ref": "#/$defs/Node"}
    defs = params["$defs"]
    assert defs["Tree"]["properties"]["kids"] == {
        "type": "array",
        "items": {"$ref": "#/$defs/Tree"},
        "default": [],
    }
    assert defs["Node"]["properties"]["next"] == {"$ref": "#/$defs/Node"}


def test_recursive_return_type_carries_defs() -> None:
    def f() -> Tree:
        raise NotImplementedError

    returns = create_schema(f).returns
    assert returns["$ref"] == "#/$defs/Tree"
    assert "Tree" in returns["$defs"]


def test_parameter_model_from_any_of() -> None:
    def f(a: int | str, b: Literal[1, 2], e: Any) -> None:
        pass

    fields = create_schema(f).create_parameter_model().model_fields
    assert fields["a"].annotation == int | str
    assert fields["b"].annotation == Literal[1, 2]
    assert fields["e"].annotation is Any


def test_unresolvable_annotation_keeps_the_others() -> None:
    def f(name: str, other: NotImported, count: int = 1) -> None:  # noqa: F821  # ty: ignore[unresolved-reference]
        pass

    props = _props(f)
    assert props["name"] == {"type": "string"}
    assert props["other"] == {}
    assert props["count"] == {"type": "integer", "default": 1}


def test_model_dump_openai_preserves_defs() -> None:
    def f(tree: Tree) -> None:
        pass

    dumped = create_schema(f).model_dump_openai()
    params = dumped["function"]["parameters"]
    assert params["properties"]["tree"] == {"$ref": "#/$defs/Tree"}
    assert "$defs" in params
    assert "Tree" in params["$defs"]


class AliasedCall(BaseModel):
    tool_name: str = Field(alias="toolName", description="Tool to call")
    retries: int = Field(default=1, validation_alias="maxRetries", serialization_alias="out")
    mode: str = Field(default="a", validation_alias=AliasChoices("callMode", "mode_alt"))
    plain: bool = False


class ByNameOnly(BaseModel):
    model_config = ConfigDict(validate_by_alias=False, validate_by_name=True)

    tool_name: str = Field(alias="toolName")


def test_pydantic_fields_use_input_aliases() -> None:
    def call_tool(call: AliasedCall) -> str:
        return call.tool_name

    schema = create_schema(call_tool).parameters["properties"]["call"]
    expected = AliasedCall.model_json_schema(by_alias=True)
    assert list(schema["properties"]) == list(expected["properties"])
    assert list(schema["properties"]) == ["toolName", "maxRetries", "callMode", "plain"]
    assert schema["properties"]["toolName"]["description"] == "Tool to call"
    assert schema["required"] == ["toolName"]
    # What an LLM sends according to the schema validates against the function.
    payload = {"call": {"toolName": "search", "maxRetries": 3, "callMode": "b"}}
    assert pydantic.validate_call(call_tool)(**payload) == "search"


def test_pydantic_fields_without_alias_validation_keep_names() -> None:
    def call_tool(call: ByNameOnly) -> str:
        return call.tool_name

    schema = create_schema(call_tool).parameters["properties"]["call"]
    assert list(schema["properties"]) == ["tool_name"]
    assert schema["required"] == ["tool_name"]
    assert pydantic.validate_call(call_tool)(call={"tool_name": "x"}) == "x"


def test_abstract_collections_map_to_arrays_and_objects() -> None:
    def f(
        a: Mapping[str, int],
        b: MutableMapping[str, str],
        c: Iterable[str],
        d: AbstractSet[int],
        e: deque[int],
        g: Sequence,
        h: Mapping,
    ) -> None:
        pass

    props = _props(f)
    assert props["a"] == {"type": "object", "additionalProperties": {"type": "integer"}}
    assert props["b"] == {"type": "object", "additionalProperties": {"type": "string"}}
    assert props["c"] == {"type": "array", "items": {"type": "string"}}
    assert props["d"] == {"type": "array", "items": {"type": "integer"}}
    assert props["e"] == {"type": "array", "items": {"type": "integer"}}
    assert props["g"] == {"type": "array", "items": {}}
    assert props["h"] == {"type": "object", "additionalProperties": True}


class MyStr(str):
    __slots__ = ()


class MyInt(int):
    pass


def test_scalar_subclasses_and_pydantic_types() -> None:
    from pydantic import HttpUrl, SecretStr, TypeAdapter

    def f(a: MyStr, b: MyInt, url: HttpUrl, token: SecretStr) -> None:
        pass

    props = _props(f)
    assert props["a"] == {"type": "string"}
    assert props["b"] == {"type": "integer"}
    assert props["url"] == TypeAdapter(HttpUrl).json_schema()
    assert props["token"] == TypeAdapter(SecretStr).json_schema()


def test_annotated_field_metadata_is_kept() -> None:
    from typing import Annotated

    def f(
        count: Annotated[int, Field(description="How many", ge=1, le=10)],
        name: Annotated[str, Field(min_length=2, pattern="^[a-z]+$")] = "ab",
        tags: Annotated[list[str], Field(max_length=3)] = [],  # noqa: B006
    ) -> None:
        """Do it.

        Args:
            count: Docstring text, the Field description wins.
            name: The name.
            tags: The tags.
        """

    props = _props(f)
    assert props["count"] == {
        "type": "integer",
        "minimum": 1,
        "maximum": 10,
        "description": "How many",
    }
    assert props["name"] == {
        "type": "string",
        "minLength": 2,
        "pattern": "^[a-z]+$",
        "description": "The name.",
        "default": "ab",
    }
    assert props["tags"] == {
        "type": "array",
        "items": {"type": "string"},
        "maxItems": 3,
        "description": "The tags.",
        "default": [],
    }


def test_field_as_parameter_default() -> None:
    def f(
        a: int = Field(3, description="desc a"),
        b: str = Field(description="required b"),
        c: list[int] = Field(default_factory=list),  # noqa: B008
    ) -> None:
        pass

    schema = create_schema(f)
    props = schema.parameters["properties"]
    assert props["a"] == {"type": "integer", "description": "desc a", "default": 3}
    assert props["b"] == {"type": "string", "description": "required b"}
    assert props["c"] == {"type": "array", "items": {"type": "integer"}}
    assert schema.required == ["b"]


def test_nested_model_field_constraints() -> None:
    class Opts(BaseModel):
        limit: int = Field(5, ge=1, description="Max results")
        query: str = Field(min_length=1)

    def f(opts: Opts) -> None:
        pass

    props = _props(f)
    assert props["opts"]["properties"] == {
        "limit": {"type": "integer", "minimum": 1, "description": "Max results", "default": 5},
        "query": {"type": "string", "minLength": 1},
    }


def test_defaults_are_json_serializable() -> None:
    class Mode(enum.Enum):
        FAST = "fast"
        SLOW = "slow"

    def f(
        modes: list[Mode] = [Mode.FAST],  # noqa: B006
        by_name: dict[str, Mode] = {"x": Mode.SLOW},  # noqa: B006
        path: Path = Path("out"),
        when: dt.date = dt.date(2026, 1, 2),
        ids: tuple[int, ...] = (1, 2),
    ) -> None:
        pass

    schema = create_schema(f)
    json.dumps(schema.model_dump_openai())
    props = schema.parameters["properties"]
    assert props["modes"]["default"] == ["fast"]
    assert props["by_name"]["default"] == {"x": "slow"}
    assert props["path"]["default"] == "out"
    assert props["when"]["default"] == "2026-01-02"
    assert props["ids"]["default"] == [1, 2]
