"""Client code and stubs for a set of tools (``ToolsetCodeGenerator``)."""

import ast
import sys
import types
from typing import Any, Literal

from pydantic import BaseModel
import pytest

from schemez import ToolCodeGenerator, ToolsetCodeGenerator, create_schema
from schemez.bind_kwargs import BoundFunction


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


@pytest.mark.parametrize("args_format", ["explicit", "model"])
@pytest.mark.parametrize("output_type", ["implementation", "stubs"])
def test_generate_mcp_code_compiles_and_uses_configured_server(
    args_format: Literal["explicit", "model"],
    output_type: Literal["implementation", "stubs"],
) -> None:
    async def hello(name: str) -> str:
        """Hello."""
        return name

    gen = ToolsetCodeGenerator.from_callables([hello])
    code = gen.generate_mcp_code({"srv": "http://x/mcp"}, args_format, output_type)
    compile(code, "<mcp>", "exec")
    if output_type == "implementation":
        assert 'call_mcp_tool("srv", "hello"' in code
        assert "http://localhost:8000" not in code

    with pytest.raises(ValueError, match="server_name is required"):
        gen.generate_mcp_code({"a": "http://a", "b": "http://b"})
    multi = gen.generate_mcp_code({"a": "http://a", "b": "http://b"}, server_name="b")
    compile(multi, "<mcp-multi>", "exec")
    assert 'call_mcp_tool("b", "hello"' in multi


async def test_routes_and_clients_support_lists_dicts_models_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI
    import httpx2

    class Item(BaseModel):
        label: str

    def tag(names: list[str], meta: dict[str, int], item: Item, limit: int = 10) -> dict[str, Any]:
        return {
            "names": names,
            "meta": meta,
            "item": item.model_dump() if isinstance(item, BaseModel) else item,
            "limit": limit,
        }

    def opt(limit: int | None = 5) -> dict[str, int | None]:
        return {"limit": limit}

    def kw(*, a: int = 1, b: int) -> int:
        return a + b

    def boom(sql: str) -> str:
        raise ConnectionError("database is down")

    app = FastAPI()
    gen = ToolsetCodeGenerator.from_callables([tag, opt, kw, boom])
    gen.add_all_routes(app)

    class LocalClient(httpx2.AsyncClient):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(
                transport=httpx2.ASGITransport(app=app, raise_app_exceptions=False), **kwargs
            )

    def load(fmt: Literal["explicit", "model"]) -> types.ModuleType:
        mod_name = f"_test_client_{fmt}"
        mod = types.ModuleType(mod_name)
        monkeypatch.setitem(sys.modules, mod_name, mod)
        exec(compile(gen.generate_code(args_format=fmt), mod_name, "exec"), mod.__dict__)
        mod.httpx2 = types.SimpleNamespace(  # type: ignore[attr-defined]
            AsyncClient=LocalClient,
            HTTPStatusError=httpx2.HTTPStatusError,
            Response=httpx2.Response,
        )
        return mod

    exp = load("explicit")
    mdl = load("model")

    expected = {"names": ["a", "b"], "meta": {"x": 1}, "item": {"label": "ok"}, "limit": 10}
    assert await exp.tag(names=["a", "b"], meta={"x": 1}, item={"label": "ok"}) == expected
    assert (
        await mdl.tag(mdl.TagInput(names=["a", "b"], meta={"x": 1}, item={"label": "ok"}))
        == expected
    )
    assert await mdl.opt(mdl.OptInput(limit=None)) == {"limit": 5}
    assert await exp.kw(b=2) == 3  # noqa: PLR2004

    with pytest.raises(httpx2.HTTPStatusError, match="database is down"):
        await exp.boom(sql="SELECT 1")
    with pytest.raises(httpx2.HTTPStatusError, match="database is down"):
        await mdl.boom(mdl.BoomInput(sql="SELECT 1"))


def test_route_handles_errors_async_callable_objects_bound_and_posonly() -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    def failing(sql: str) -> str:
        raise ConnectionError("database is down")

    class Echo:
        async def __call__(self, text: str) -> str:
            return text

    async def greet_async(prefix: str, text: str) -> str:
        return f"{prefix}:{text}"

    def add(a: int, b: int, /) -> int:
        return a + b

    app = FastAPI()
    for name, fn in {
        "failing": failing,
        "echo": Echo(),
        "bound": BoundFunction(greet_async, prefix="hi"),
        "add": add,
    }.items():
        ToolCodeGenerator(create_schema(fn, name_override=name), fn, name).add_route_to_app(app)

    client = TestClient(app, raise_server_exceptions=False)
    err = client.get("/tools/failing?sql=x")
    assert err.status_code == 500  # noqa: PLR2004
    assert "database is down" in err.json()["detail"]

    assert client.get("/tools/echo?text=hello").json() == {"result": "hello"}
    assert client.get("/tools/bound?text=world").json() == {"result": "hi:world"}
    assert client.get("/tools/add?a=1&b=2").json() == {"result": 3}


def test_tools_do_not_replace_names_of_the_generated_code() -> None:
    from schemez import FunctionSchema

    names = [
        *("__builtins__", "httpx2", "json", "_raise_for_tool_error", "Client", "call_mcp_tool"),
        *("LookupInput", "lookup", "ﬁnd"),
    ]
    schemas = [
        FunctionSchema(name=n, parameters={"type": "object", "properties": {"q": {}}})
        for n in names
    ]
    toolset = ToolsetCodeGenerator.from_schemas(schemas)
    assert toolset.python_names() == [
        "__builtins___2",
        "httpx2_2",
        "json_2",
        "_raise_for_tool_error_2",
        "Client_2",
        "call_mcp_tool_2",
        "LookupInput",
        "lookup",
        "find",  # as Python reads the name in source code
    ]
    code = toolset.generate_code(args_format="model")
    assert "async def lookup(input: LookupInput_2)" in code
    assert "/tools/call_mcp_tool" in code


async def test_client_reaches_tools_with_any_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """The name is encoded in the URL, so that it stays the last part of the path."""
    fastapi = pytest.importorskip("fastapi")
    import httpx2

    from schemez import ToolCodeGenerator, create_schema

    names = ["a/b", "what?", "50%", "../x", "müsli", "plain-name.v1"]
    app = fastapi.FastAPI()
    toolset = ToolsetCodeGenerator([
        ToolCodeGenerator(create_schema(find, name_override=n), find, name_override=n)
        for n in names
    ])
    toolset.add_all_routes(app)
    client = httpx2.AsyncClient
    transport = httpx2.ASGITransport(app=app)
    monkeypatch.setattr(httpx2, "AsyncClient", lambda: client(transport=transport))
    namespace: dict = {}
    exec(toolset.generate_code(), namespace)
    for name in toolset.python_names():
        assert await namespace[name](query=name) == name
