"""Model and import helpers in ``schemez.helpers``."""

import json
import os.path
from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, Field, TypeAdapter, ValidationError
import pytest

from schemez import MimeType, ModelIdentifier, Schema
from schemez.helpers import (
    import_callable,
    import_class,
    iter_submodel_types,
    merge_models,
    resolve_type_string,
)


class _Config(BaseModel):
    name: str = "base"
    tags: list[str] = []
    options: dict[str, int] = {}
    note: str | None = None


@pytest.mark.parametrize("path", ["os.path.join", "os.path:join", "os:path.join"])
def test_import_callable_dot_and_colon_paths(path: str) -> None:
    assert import_callable(path) is os.path.join


def test_import_callable_errors() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        import_callable("")
    with pytest.raises(ValueError, match="Could not import"):
        import_callable("no_such_module_xyz.func")
    with pytest.raises(ValueError, match="isn't callable"):
        import_callable("os.sep")


def test_import_class() -> None:
    assert import_class("json.JSONDecoder") is json.JSONDecoder
    with pytest.raises(ValueError, match="Failed to import class"):
        import_class("json.loads")


def test_merge_models_deep_merges_lists_and_dicts() -> None:
    base = _Config(tags=["a", "b"], options={"x": 1}, note="keep")
    overlay = _Config(name="over", tags=["b", "c"], options={"y": 2})
    merged = merge_models(base, overlay)
    assert merged.name == "over"
    assert merged.tags == ["a", "b", "c"]
    assert merged.options == {"x": 1, "y": 2}
    assert merged.note == "keep"  # None in the overlay doesn't overwrite


def test_merge_models_rejects_other_types() -> None:
    class Other(BaseModel):
        pass

    with pytest.raises(TypeError, match="Cannot merge"):
        merge_models(_Config(), Other())  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("int", int),
        ("Any", Any),
        ("list", list),
        ("list[str]", list[str]),
        ("dict[str, Any]", dict[str, Any]),
        ("tuple[str, ...]", tuple[str, ...]),
        ("tuple[int, str]", tuple[int, str]),
        ("tuple[()]", tuple[()]),
        ("list[dict[str, set[int]]]", list[dict[str, set[int]]]),
        ("str | None", str | None),
        ("None | int | list[str | None]", None | int | list[str | None]),
        (" (int) ", int),
    ],
)
def test_resolve_type_string_safe(text: str, expected: Any) -> None:
    assert resolve_type_string(text) == expected


def test_resolve_type_string_safe_mode_blocks_other_names() -> None:
    with pytest.raises(ValueError, match="safe mode"):
        resolve_type_string("Optional[int]")
    with pytest.raises(ValueError, match="safe mode"):
        resolve_type_string("__import__('os')")
    assert resolve_type_string("Optional[int]", safe=False) == int | None


def test_resolve_type_string_supports_every_field_type() -> None:
    from schemez.schemadef.schemadef import FieldType

    for text in get_args(FieldType):
        if text != "enum":  # built from its values, not from the name
            context = {"Any": Any}
            assert resolve_type_string(text) == eval(text, context)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "int, str",
        "int if True else str",
        "[int][0]",
        "[c for c in [int]][0]",
        "().__class__",
        "str.__class__",
        "str.mro()",
        "(lambda: int)()",
        "(x := int)",
        "{'a': int}['a']",
        "f'{int}'",
        "list['int']",
        "list[1]",
        "list[int:str]",
        "list[*(int,)]",
        "dict[str, ...]",
        "tuple[..., int]",
        (
            "[c for c in ().__class__.__base__.__subclasses__()][0]"
            ".__init__.__globals__['mkdir']('marker') or str"
        ),
        "list[str.__init_subclass__()]",
        "int & str",
        "~int",
        "int or str",
        "await int",
        "int[str]",
        "...",
        "(" * 5000 + "int" + ")" * 5000,
        "|".join(["int"] * 100_000),
    ],
    ids=lambda x: x[:20],
)
def test_resolve_type_string_safe_mode_evaluates_nothing(text: str) -> None:
    with pytest.raises(ValueError, match="safe mode"):
        resolve_type_string(text)


def test_merge_models_recursive_dicts_nested_models_and_aliases() -> None:
    class Db(BaseModel):
        host: str = "localhost"
        port: int = 1

    class Cfg(Schema):
        db: Db = Field(default_factory=Db)
        dbs: dict[str, Db] = Field(default_factory=dict)
        opts: dict[str, dict[str, int]] = Field(default_factory=dict)

    base = Cfg(opts={"x": {"a": 1, "b": 2}}, dbs={"m": Db(host="prod")})
    assert base.merge(Cfg(opts={"x": {"b": 3}})).opts == {"x": {"a": 1, "b": 3}}
    assert base.merge(Cfg(dbs={"m": Db(port=9)})).dbs == {"m": Db(host="prod", port=9)}

    class Inner(BaseModel):
        x: int | None = None
        y: int | None = None

    class Mid(BaseModel):
        inner: Inner = Inner()

    class Top(Schema):
        mid: Mid = Mid()

    a, b = Top(mid=Mid(inner=Inner(x=1))), Top(mid=Mid(inner=Inner(y=2)))
    assert a.merge(b) == Top(mid=Mid(inner=Inner(x=1, y=2)))

    class Aliased(Schema):
        user_name: str = Field(default="nobody", alias="userName")
        port: int = 1

    merged = Aliased(userName="phil").merge(Aliased(port=3))
    assert merged == Aliased(userName="phil", port=3)


class _Cat(BaseModel):
    type: Literal["cat"] = "cat"


class _Dog(BaseModel):
    type: Literal["dog"] = "dog"


def test_merge_models_takes_the_overlay_member_of_a_union() -> None:
    class Cfg(Schema):
        pet: _Cat | _Dog = Field(default_factory=_Cat)
        pets: list[Annotated[_Cat | _Dog, Field(discriminator="type")]] = Field(default=[])

    merged = Cfg(pet=_Cat(), pets=[_Cat()]).merge(Cfg(pet=_Dog(), pets=[_Dog()]))
    assert merged == Cfg(pet=_Dog(), pets=[_Cat(), _Dog()])


def test_merge_models_keeps_equal_list_items_once() -> None:
    class Db(BaseModel):
        host: str
        port: int = 1
        user: str | None = None

    class Cfg(Schema):
        items: list[Db] = Field(default=[])

    cfg = Cfg(items=[Db(host="a")])
    assert cfg.merge(cfg) == cfg
    assert cfg.merge(Cfg(items=[Db(host="a"), Db(host="b")])).items == [Db(host="a"), Db(host="b")]


def test_merge_models_sees_overlay_values_changed_in_place() -> None:
    class Db(BaseModel):
        host: str = "localhost"
        port: int = 1

    class Cfg(Schema):
        tags: list[str] = Field(default=[])
        db: Db = Field(default_factory=Db)

    overlay = Cfg()
    base = Cfg(tags=["a"], db=Db(host="prod"))
    assert base.merge(overlay) == base
    overlay.tags.append("b")
    overlay.db.port = 9
    assert base.merge(overlay) == Cfg(tags=["a", "b"], db=Db(host="prod", port=9))


type _Pet = _Cat | _Dog


def test_iter_submodel_types_unwraps_annotated_and_type_aliases() -> None:
    tagged = Annotated[_Cat | _Dog, Field(discriminator="type")]

    class Config(BaseModel):
        plain: list[_Cat | _Dog]
        tagged: list[tagged]  # type: ignore[valid-type]
        by_name: dict[str, tagged]  # type: ignore[valid-type]
        alias: _Pet

    found = list(iter_submodel_types(Config))
    assert found == [
        ("plain[]", _Cat),
        ("plain[]", _Dog),
        ("tagged[]", _Cat),
        ("tagged[]", _Dog),
        ("by_name{}", _Cat),
        ("by_name{}", _Dog),
        ("alias", _Cat),
        ("alias", _Dog),
    ]


@pytest.mark.parametrize(
    "value",
    [
        "openai:gpt-5",
        "gpt-4.1",
        "openrouter:anthropic/claude-sonnet-4",
        "ollama:llama3.2:1b",
        "vertex_ai:gemini-2.5-pro@001",
    ],
)
def test_model_identifier_accepts_common_values(value: str) -> None:
    assert TypeAdapter(ModelIdentifier).validate_python(value) == value


@pytest.mark.parametrize("bad", ["", "has space", ":leading", "trailing:", "a//b", "a::b"])
def test_model_identifier_rejects_invalid_values(bad: str) -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(ModelIdentifier).validate_python(bad)


@pytest.mark.parametrize(
    "value",
    [
        "text/plain",
        "text/html; charset=utf-8",
        "application/vnd.ms-excel.sheet.macroEnabled.12",
        "application/merge-patch+json",
    ],
)
def test_mime_type_accepts_common_values(value: str) -> None:
    assert TypeAdapter(MimeType).validate_python(value) == value


@pytest.mark.parametrize("bad", ["", "text", "text/", "/plain", "text/plain extra"])
def test_mime_type_rejects_invalid_values(bad: str) -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(MimeType).validate_python(bad)
