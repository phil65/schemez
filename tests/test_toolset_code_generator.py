"""Client code and stubs for a set of tools (``ToolsetCodeGenerator``)."""

import ast
from typing import Literal

from pydantic import BaseModel
import pytest

from schemez import ToolsetCodeGenerator


pytest.importorskip("oxmodel")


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


async def find(query: str) -> str:
    """Find something."""
    return query


@pytest.fixture
def odd_names() -> ToolsetCodeGenerator:
    """Tool names as MCP servers use them: dashes, keywords, digits, collisions."""
    from schemez import ToolCodeGenerator, create_schema

    names = ["resolve-library-id", "import", "2fa", "get-x", "get_x", "getX", "area_m²"]
    return ToolsetCodeGenerator([
        ToolCodeGenerator(create_schema(find, name_override=n), find, name_override=n)
        for n in names
    ])


def test_tool_names_become_identifiers(odd_names: ToolsetCodeGenerator) -> None:
    desc = odd_names.generate_tool_description()
    for name in ["resolve_library_id", "import_", "_2fa", "get_x", "get_x_2"]:
        assert f"async def {name}(*, query: str) -> str" in desc
    namespace = odd_names.generate_execution_namespace()
    assert {"resolve_library_id", "import_", "_2fa", "get_x", "get_x_2"} <= namespace.keys()


@pytest.mark.parametrize("args_format", ["model", "explicit"])
@pytest.mark.parametrize("output_type", ["stubs", "implementation"])
@pytest.mark.parametrize("client_type", ["http", "fastmcp"])
def test_odd_tool_names_generate_valid_code(
    odd_names: ToolsetCodeGenerator, args_format: str, output_type: str, client_type: str
) -> None:
    code = odd_names.generate_structured_code(client_type=client_type)  # type: ignore[arg-type]
    source = code.get_client_code(args_format, output_type, client_type)  # type: ignore[arg-type]
    ast.parse(source)
    if output_type == "implementation":  # the wire name is still used for the call
        assert "resolve-library-id" in source


def test_models_of_several_tools_in_one_module(odd_names: ToolsetCodeGenerator) -> None:
    """Every tool has its own input model, and the models are usable."""
    namespace: dict = {}
    exec(odd_names.generate_code(args_format="model"), namespace)
    names = [n for n in namespace if "Input" in n]
    assert names == [
        "ResolveLibraryIdInput",
        "ImportInput",
        "Tool2faInput",
        "GetXInput",
        "GetX2Input",
        "GetXInput_2",
        "AreaMInput",
    ]


def test_execution_namespace_has_the_return_models() -> None:
    def other() -> Result:
        """Another tool with a model as result."""
        return Result(total=0)

    namespace = ToolsetCodeGenerator.from_callables([
        add_numbers,
        other,
    ]).generate_execution_namespace()
    assert {"AddNumbersResponse", "OtherResponse"} <= namespace.keys()


def test_return_models_with_the_same_name() -> None:
    from schemez import FunctionSchema

    schemas = [
        FunctionSchema(name=name, returns={"type": "object", "properties": {name: {}}})
        for name in ("get_user", "getUser")
    ]
    namespace: dict = {}
    exec(ToolsetCodeGenerator.from_schemas(schemas).generate_return_models(), namespace)
    assert list(namespace["GetUserResponse"].model_fields) == ["get_user"]
    assert list(namespace["GetUserResponse_2"].model_fields) == ["getUser"]
