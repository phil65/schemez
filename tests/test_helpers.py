"""Model and import helpers in ``schemez.helpers``."""

import json
import os.path
from typing import Any, get_args

from pydantic import BaseModel
import pytest

from schemez.helpers import (
    import_callable,
    import_class,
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
