"""Models and handlers for the parameters of tool routes."""

import asyncio
from typing import Any, Literal

import pytest


pytest.importorskip("oxmodel")

from pydantic import ValidationError

from schemez import create_schema
from schemez.code_generation.route_helpers import (
    create_param_model,
    create_route_handler,
    generate_func_code,
)
from tests.functionschema.test_simple_mode_types import Tree  # noqa: TC001


def test_types_and_code() -> None:
    model = create_param_model({
        "properties": {
            "name": {"type": ["string", "null"], "description": "The name"},
            "level": {"enum": [1, 2]},
            "count": {"type": "integer"},
            "day": {"type": "string", "format": "date"},
        },
        "required": ["name", "level"],
    })
    assert model is not None
    fields = model.model_fields
    assert fields["name"].description == "The name"
    assert fields["level"].annotation == Literal[1, 2]
    with pytest.raises(ValidationError):
        model.model_validate({"name": "x", "level": 3})
    code = generate_func_code(fields)
    assert "(name: str, level: Any, count: int = None, day: str = None)" in code
    assert create_param_model({"type": "object", "properties": {}}) is None


def test_recursive_ref_from_simple_mode() -> None:
    def f(tree: Tree, extra: Any = None) -> None:
        pass

    model = create_param_model(dict(create_schema(f).parameters))
    assert model is not None
    tree = {"name": "a", "kids": [{"name": "b"}]}
    assert model.model_validate({"tree": tree}).model_dump(exclude_unset=True) == {"tree": tree}


def test_names_the_model_can_not_have() -> None:
    """Pydantic has a `schema` and a `copy` itself: tools still get their names."""

    def tool(schema: str, copy: int = 1, day: str = "") -> str:
        return f"{schema} {copy} {day}"

    model = create_param_model(dict(create_schema(tool).parameters))
    assert model is not None
    namespace: dict[str, Any] = {"route_handler": create_route_handler(tool, model), "Any": Any}
    exec(generate_func_code(model.model_fields), namespace)
    handler = namespace["dynamic_handler"]
    result = asyncio.run(handler(schema="a", copy="2", day="2026-01-01"))
    assert result == {"result": "a 2 2026-01-01"}
