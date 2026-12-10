"""Model and import helpers in ``schemez.helpers``."""

import json
import os.path
from typing import Any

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
    [("int", int), ("list[str]", list[str]), ("dict[str, Any]", dict[str, Any])],
)
def test_resolve_type_string_safe(text: str, expected: Any) -> None:
    assert resolve_type_string(text) == expected


def test_resolve_type_string_safe_mode_blocks_other_names() -> None:
    with pytest.raises(ValueError, match="safe mode"):
        resolve_type_string("Optional[int]")
    with pytest.raises(ValueError, match="safe mode"):
        resolve_type_string("__import__('os')")
    assert resolve_type_string("Optional[int]", safe=False) == int | None
