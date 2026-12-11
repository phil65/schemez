"""Client code and stubs for a set of tools (``ToolsetCodeGenerator``)."""

import ast
from typing import Literal

from pydantic import BaseModel
import pytest

from schemez import ToolsetCodeGenerator


pytest.importorskip("datamodel_code_generator")


class Result(BaseModel):
    total: int


def greet(name: str, greeting: Literal["Hello", "Hi"] = "Hello") -> str:
    """Greet someone with a custom message."""
    return f"{greeting}, {name}!"


def add_numbers(a: int, b: int) -> Result:
    """Add two numbers together."""
    return Result(total=a + b)


def ping() -> str:
    """Check the server."""
    return "pong"


@pytest.fixture
def toolset() -> ToolsetCodeGenerator:
    return ToolsetCodeGenerator.from_callables([greet, add_numbers, ping])


@pytest.mark.parametrize("args_format", ["model", "explicit"])
@pytest.mark.parametrize("output_type", ["stubs", "implementation"])
def test_http_client_code_is_valid_python(
    toolset: ToolsetCodeGenerator, args_format: str, output_type: str
) -> None:
    code = toolset.generate_code(
        base_url="http://example.com",
        args_format=args_format,  # ty: ignore[invalid-argument-type]
        output_type=output_type,  # ty: ignore[invalid-argument-type]
    )
    tree = ast.parse(code)
    functions = {n.name for n in tree.body if isinstance(n, ast.AsyncFunctionDef)}
    assert {"greet", "add_numbers", "ping"} <= functions
    if output_type == "implementation":
        assert "http://example.com/tools/greet" in code


@pytest.mark.parametrize("args_format", ["model", "explicit"])
def test_mcp_client_code_is_valid_python(toolset: ToolsetCodeGenerator, args_format: str) -> None:
    code = toolset.generate_mcp_code(
        {"srv": "http://localhost:1/mcp"},
        args_format=args_format,  # ty: ignore[invalid-argument-type]
    )
    tree = ast.parse(code)
    functions = {n.name for n in tree.body if isinstance(n, ast.AsyncFunctionDef)}
    assert {"greet", "add_numbers", "ping", "call_mcp_tool"} <= functions


def test_tool_description_lists_every_tool(toolset: ToolsetCodeGenerator) -> None:
    description = toolset.generate_tool_description()
    assert description.startswith("Available functions:")
    for name in ("greet", "add_numbers", "ping"):
        assert name in description
    assert "Greet someone" in description
    assert ToolsetCodeGenerator([]).generate_tool_description().endswith("(no tools available)")


async def test_execution_namespace_runs_the_tools(toolset: ToolsetCodeGenerator) -> None:
    namespace = toolset.generate_execution_namespace()
    assert await namespace["greet"](name="Ada") == "Hello, Ada!"
    assert await namespace["ping"]() == "pong"


def lookup(key: str, mode: Literal["fast", "full"] = "fast") -> dict:
    """Look a key up."""
    return {}


@pytest.mark.parametrize("output_type", ["stubs", "implementation"])
def test_generated_signatures_resolve(output_type: str) -> None:
    """Names used in generated annotations (`typing.Any`, `Literal`) are imported."""
    import typing

    toolset = ToolsetCodeGenerator.from_callables([greet, lookup])
    code = toolset.generate_code(
        base_url="http://example.com",
        output_type=output_type,  # ty: ignore[invalid-argument-type]
    )
    namespace: dict[str, typing.Any] = {}
    exec(compile(code, "<generated>", "exec"), namespace)
    for name in ("greet", "lookup"):
        typing.get_type_hints(namespace[name])
