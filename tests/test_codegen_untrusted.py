"""Text from a schema ends up in generated code only as data, never as code.

Every generator gets schemas with quotes, line breaks and code in all their texts. The
result has to compile, without calls of `pwned` in its syntax tree and when it runs.
"""

import ast
import asyncio
import builtins
import inspect
import itertools
import json
import sys
import types
from typing import TYPE_CHECKING, Annotated, Any, Self

import pytest
import yamling


pytest.importorskip("oxmodel")

from pydantic import BaseModel, ConfigDict, Field, create_model

from schemez import FunctionSchema, Schema, ToolCodeGenerator, ToolsetCodeGenerator, create_schema
from schemez.code_generation.route_helpers import create_param_model, generate_func_code
from schemez.functionschema import create_constructor_schema
from schemez.helpers import (
    jsonschema_to_code,
    model_to_python_code,
    openapi_to_code,
    to_class_name,
    to_identifier,
)
from schemez.openapi import OpenAPICallableFactory, parse_operations
from schemez.tool_executor import HttpToolExecutor


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


HOSTILE = [
    'Look up."""\n    pass\npwned()\nasync def _z():\n    """x',
    "Look up.'''\n    pass\npwned()\nasync def _z():\n    '''x",
    '"+pwned()+"',
    "'+pwned()+'",
    '\\"""\npwned()\n"""',
    'ends with a quote"',
    'ends with quotes"""',
    "ends with a backslash\\",
    'both\\"',
    r"C:\Users\me \N{x} \x",
    "{pwned()}",
    "{{pwned()}} %s {} {0}",
    "\npwned()\n",
    "x\rpwned()\r",
    "x\x0cpwned()\x85pwned()\u2028pwned()\u2029pwned()",
    "x\nfrom __future__ import annotations\npwned()\n",
    "x: int = pwned()",
    "x): pwned()\ndef y(",
    "*, x=pwned()",
    "_x=pwned()",
    '_": pwned(), "x',
    "\u202epwned()\u2066",
    "[pwned()]",
    "import os; pwned()",
    "#\npwned()",
]

OUTPUT_TYPES = ["stubs", "implementation"]

pytestmark = pytest.mark.parametrize("text", HOSTILE, ids=range(len(HOSTILE)))


@pytest.fixture(autouse=True)
def pwned(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The function that the texts try to call."""
    calls: list[Any] = []
    monkeypatch.setattr(builtins, "pwned", lambda *args: calls.append(args), raising=False)
    yield calls
    sys.modules.pop("generated_module", None)
    assert not calls


def parameters(text: str, name: str = "q") -> dict[str, Any]:
    """An object schema with the text everywhere, and one harmless parameter name."""
    nested = {
        "type": "object",
        "title": text,
        "description": text,
        "properties": {text: {"type": "string", "description": text}, "n": {"type": "integer"}},
        "required": [text],
    }
    return {
        "type": "object",
        "title": text,
        "description": text,
        "properties": {
            "choice": {"enum": [text, "b"], "default": text, "description": text},
            name: {"type": "string", "description": text, "default": text, "title": text},
            "mixed": {"anyOf": [{"enum": [text, 1]}, {"type": "null"}], "default": None},
            "const": {"const": text},
            "pattern": {"type": "string", "pattern": text, "format": text},
            "many": {"type": "array", "items": {"enum": [text]}, "default": [text]},
            "nested": {**nested, "default": {text: text}},
            "ref": {"$ref": f"#/$defs/{text}"},
            "ref2": {"$ref": "#/$defs/Def"},
            "map": {"type": "object", "additionalProperties": {"enum": [text]}},
            "odd": {"type": text, "examples": [text], "$comment": text, "x-type": text},
            "union": {
                "oneOf": [nested, {"$ref": "#/$defs/Def"}],
                "discriminator": {"propertyName": text, "mapping": {text: text}},
            },
        },
        "required": ["choice"],
        "$defs": {text: nested, "Def": nested, "E": {"enum": [text, text + "2"], "title": text}},
    }


HELPERS = {"_encode_query_params", "_raise_for_tool_error"}
"""Functions of the generated HTTP client itself."""


def run(code: str) -> dict[str, Any]:
    """Check that the text isn't code in the source, and execute it."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        # A field or parameter may be called so (from the text `"+pwned()+"`)
        assert not (isinstance(node, ast.Call) and ast.unparse(node.func).endswith("pwned"))
    allowed = (
        *(ast.Import, ast.ImportFrom, ast.ClassDef, ast.AsyncFunctionDef, ast.TypeAlias),
        *(ast.Assign, ast.AnnAssign),
    )
    for statement in tree.body[ast.get_docstring(tree) is not None :]:
        if isinstance(statement, ast.FunctionDef) and statement.name in HELPERS:
            continue
        assert isinstance(statement, allowed), ast.unparse(statement)
    module = types.ModuleType("generated_module")
    sys.modules[module.__name__] = module  # where pydantic looks annotations up
    exec(compile(tree, "<generated>", "exec"), vars(module))
    return vars(module)


class FakeResponse:
    text = "text"
    data = "data"
    is_error = False

    def json(self) -> dict[str, Any]:
        return {"result": "data"}


class FakeClient:
    """Stands for `httpx2.AsyncClient` and `fastmcp.Client`: records what is called."""

    calls: list[tuple[Any, ...]]

    def __init__(self, *args: Any) -> None:
        pass

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        pass

    async def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append((url, kwargs.get("params")))
        return FakeResponse()

    post = get

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> FakeResponse:
        return await self.get(name, params=arguments)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> type[FakeClient]:
    FakeClient.calls = []
    monkeypatch.setattr("httpx2.AsyncClient", FakeClient)
    monkeypatch.setitem(sys.modules, "fastmcp", types.SimpleNamespace(Client=FakeClient))
    return FakeClient


def path_of(url: str) -> str:
    import httpx2

    return httpx2.URL(url).path


def functions(namespace: dict[str, Any]) -> list[Callable[..., Any]]:
    """Generated tool functions, without the helpers."""
    helpers = {"get_mcp_client", "call_mcp_tool", "close_all_mcp_connections"}
    return [v for k, v in namespace.items() if inspect.iscoroutinefunction(v) and k not in helpers]


def toolset(text: str) -> ToolsetCodeGenerator:
    """Tools with a hostile text everywhere but in the names of their parameters."""
    return ToolsetCodeGenerator.from_schemas([
        FunctionSchema(
            name=text,
            description=text,
            parameters=parameters(text),  # ty: ignore[invalid-argument-type]
            required=["choice"],
            returns=parameters(text),
        ),
        FunctionSchema(name=text, description=text, returns={"type": "array", "items": {}}),
        FunctionSchema(name=text),  # its name is in the docstring
    ])


@pytest.mark.parametrize("client_type", ["http", "fastmcp"])
@pytest.mark.parametrize(
    ("args_format", "output_type"),
    list(itertools.product(["model", "explicit"], ["stubs", "implementation"])),
)
def test_toolset_client(
    text: str, client_type: Any, args_format: Any, output_type: Any, client: type[FakeClient]
) -> None:
    generator = toolset(text)
    structured = generator.generate_structured_code("http://host", client_type=client_type)
    code = structured.get_client_code(args_format, output_type, client_type)
    if client_type == "fastmcp" and output_type == "implementation":
        code += generator.get_fastmcp_client_code({"http://host": text, text: text})
    namespace = run(code)
    tools = functions(namespace)
    assert [f.__name__ for f in tools] == generator.python_names()
    for func in tools[:2]:
        assert inspect.cleandoc(func.__doc__ or "").startswith(inspect.cleandoc(text))
    for func in tools:
        kwargs: dict[str, Any] = {}
        for param in inspect.signature(func).parameters.values():
            if param.name == "input":
                kwargs["input"] = namespace[param.annotation](choice="b")
            elif param.default is param.empty:
                kwargs[param.name] = "b"
        asyncio.run(func(**kwargs))
        if output_type == "implementation":
            called, params = client.calls.pop()
            assert (path_of(called) if client_type == "http" else called) == (
                f"/tools/{text}" if client_type == "http" else text
            )
            if kwargs and args_format == "explicit":
                assert params["q"] == params["choice"].replace("b", text) == text
    if output_type == "implementation":
        assert not client.calls


def test_mcp_client(text: str, client: type[FakeClient]) -> None:
    """The name of the server is in the calls, too."""
    generator = toolset(text)
    for args_format in ("model", "explicit"):
        servers = {text: text, "b": "b"}
        code = generator.generate_mcp_code(servers, args_format, server_name=text)  # ty: ignore[invalid-argument-type]
        namespace = run(code)
        assert namespace["SERVERS"] == servers
        asyncio.run(functions(namespace)[-1]())
        assert client.calls.pop() == (text, {})


def test_toolset_parameter_names(text: str) -> None:
    """A name that isn't an identifier is refused, one that can't be a field is left out."""
    schema = FunctionSchema(
        name="tool",
        parameters={"type": "object", "properties": {text: {"type": "string"}, "a": {}}},
    )
    generator = ToolsetCodeGenerator.from_schemas([schema])
    if not text.startswith("_"):
        with pytest.raises(ValueError, match="is not a valid parameter name"):
            generator.generate_code()
        return
    for args_format in ("model", "explicit"):
        for func in functions(run(generator.generate_code(args_format=args_format))):  # ty: ignore[invalid-argument-type]
            assert func.__name__ == "tool"


DOCSTRINGS = [
    "{text}\n\nArgs:\n    query: {line}\n\nKeyword Args:\n    limit (int): {line}",
    "{text}\n\nParameters\n----------\nquery, limit : str\n    {line}",
    "{text}\n\n:param query: {line}\n:param limit: {line}",
]


@pytest.mark.usefixtures("client")
@pytest.mark.parametrize("docstring", DOCSTRINGS, ids=["google", "numpy", "sphinx"])
def test_docstrings_and_fields(text: str, docstring: str) -> None:
    """Texts of a function: its docstring, and the `Field()` of a parameter."""

    def tool(
        query: str,
        *,
        limit: Annotated[str, Field(title=text)] = text,
        field: str = Field(text, description=text, examples=[text]),
    ) -> str:
        return query

    tool.__doc__ = docstring.format(text=text, line=" ".join(text.split()))
    for mode in ("simple", "openai", "jsonschema"):
        schema = create_schema(tool, name_override=text, mode=mode)  # ty: ignore[invalid-argument-type]
        assert schema.parameters["properties"]["field"]["description"] == text
        generator = ToolsetCodeGenerator([ToolCodeGenerator(schema, tool, name_override=text)])
        for args_format, output_type in itertools.product(["model", "explicit"], OUTPUT_TYPES):
            assert functions(run(generator.generate_code("http://h", "", args_format, output_type)))  # ty: ignore[invalid-argument-type]
            run(generator.generate_mcp_code({text: text}, args_format, output_type))  # ty: ignore[invalid-argument-type]
    run(model_to_python_code(Schema.for_function(tool)))

    class Tool:
        __init__ = tool

    schema = create_constructor_schema(type(text or "x", (Tool,), {"__doc__": tool.__doc__}))
    generator = ToolsetCodeGenerator.from_schemas([schema])
    for output_type in OUTPUT_TYPES:
        assert functions(run(generator.generate_code(output_type=output_type)))  # ty: ignore[invalid-argument-type]


def test_model_code(text: str) -> None:
    schema = FunctionSchema(
        name=text,
        description=text,
        parameters=parameters(text, name=text),  # ty: ignore[invalid-argument-type]
        returns=parameters(text, name=text),
    )
    generator = ToolCodeGenerator.from_schema(schema)
    name = to_class_name(text)
    assert name.isidentifier()
    params = generator.generate_parameter_model()
    returns = generator.generate_return_model()
    assert params
    assert returns
    for code, class_name in ((params, f"{name}Params"), (returns, f"{name}Response")):
        model = run(code)[class_name]
        assert model.model_validate({"choice": text}).choice == text
        assert {f.alias or n for n, f in model.model_fields.items()} >= {text, "choice"}
    run(jsonschema_to_code(parameters(text, name=text)))
    run(jsonschema_to_code(json.dumps(parameters(text, name=text)), "Model"))
    run(toolset(text).generate_return_models())
    model = Schema.from_json_schema(parameters(text, name=text))
    assert model.model_validate({"choice": text})


def test_model_code_base_class_and_name(text: str) -> None:
    schema = {"type": "object", "properties": {"a": {}}}
    with pytest.raises(ValueError, match="invalid class name"):
        jsonschema_to_code(schema, text)
    with pytest.raises(ValueError, match="invalid base class"):
        jsonschema_to_code(schema, base_class=text)


def test_code_of_a_model(text: str) -> None:
    fields: dict[str, Any] = {
        "a": (str, Field(text, description=text, title=text, examples=[text])),
        "b": (int, Field(1, alias=text)),
    }
    model = create_model(text, __config__=ConfigDict(title=text), __doc__=text, **fields)
    generated = run(model_to_python_code(model))[to_class_name(text)]
    assert generated().a == text


def test_openapi_models(text: str) -> None:
    schemas = parameters(text)["$defs"] | {"Params": parameters(text, name=text)}
    del schemas["Params"]["$defs"]
    spec = json.dumps({
        "openapi": "3.1.0",
        "info": {"title": text, "version": text, "description": text},
        "servers": [{"url": text}],
        "paths": {},
        "components": {"schemas": schemas},
    })
    spec = spec.replace("#/$defs/", "#/components/schemas/") + "\n"
    run(openapi_to_code(spec))


def test_openapi_operations(text: str) -> None:
    schemas = parameters(text)["$defs"]
    param: dict[str, Any] = {"in": "query", "description": text}
    operation = {
        "operationId": text,
        "summary": text,
        "description": text,
        "parameters": [
            {**param, "name": "q", "schema": {"type": "string", "enum": [text], "default": text}},
            {**param, "name": "d", "schema": {"type": "object", "default": {text: [text]}}},
        ],
        "requestBody": {"content": {f"application/json; x={text}": {"schema": parameters(text)}}},
        "responses": {"200": {"description": text}},
        "tags": [text],
    }

    async def handler(**kwargs: Any) -> dict[str, Any]:
        return kwargs

    factory = OpenAPICallableFactory(schemas, handler)
    operations = parse_operations({f"/{text}": {"get": operation, "put": {}}})
    tools = [factory.create_callable(name, config) for name, config in operations.items()]
    created = [factory.create_schema(name, config) for name, config in operations.items()]
    assert "choice" in created[0].parameters["properties"]
    for generator in (
        ToolsetCodeGenerator.from_callables(tools),
        ToolsetCodeGenerator.from_schemas(created),
    ):
        for args_format, output_type in itertools.product(
            ["model", "explicit"], ["stubs", "implementation"]
        ):
            code = generator.generate_code(args_format=args_format, output_type=output_type)  # ty: ignore[invalid-argument-type]
            assert functions(run(code))
        run(generator.generate_return_models() or "")


async def test_http_tool_executor(text: str, client: type[FakeClient], tmp_path: Path) -> None:
    schemas: list[Any] = [
        {"name": text, "description": text, "parameters": parameters(text, name=text)},
        {"name": f"{text}!", "description": text},
    ]
    executor = HttpToolExecutor(schemas, None, base_url="http://host")  # ty: ignore[invalid-argument-type]
    run(await executor.generate_tools_code())
    tools = await executor.get_tool_functions()
    assert list(tools) == [text, f"{text}!"]
    for name, func in tools.items():
        assert inspect.cleandoc(func.__doc__ or "").startswith(inspect.cleandoc(text))
        args = [m(choice=text) for m in inspect.get_annotations(func).values() if m is not str]
        await func(*args)
        assert path_of(client.calls.pop()[0]) == f"/tools/{name}"
    executor = HttpToolExecutor(schemas, None, base_url=text)  # ty: ignore[invalid-argument-type]
    files = await executor.save_to_files(tmp_path)
    run(files["tools"].read_text())
    tree = ast.parse(files["server_example"].read_text())
    urls = [k.value for k in ast.walk(tree) if isinstance(k, ast.keyword) and k.arg == "base_url"]
    assert [ast.literal_eval(url) for url in urls] == [text]


async def test_route_handler(text: str) -> None:
    pytest.importorskip("fastapi")
    from fastapi import FastAPI
    import httpx2

    async def tool(**kwargs: Any) -> str:
        return kwargs["choice"]

    schema = FunctionSchema(name=text, parameters=parameters(text, name=text))  # ty: ignore[invalid-argument-type]
    model = create_param_model(dict(schema.parameters))
    assert model
    run(generate_func_code(model.model_fields))
    app = FastAPI()
    ToolCodeGenerator(schema, tool, name_override="tool").add_route_to_app(app)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://host") as http:
        response = await http.get("/tools/tool", params={"choice": text})
    assert response.json() == {"result": text}


def test_route_handler_of_any_model(text: str) -> None:
    """Pydantic itself accepts every string as a field name."""
    for type_ in (str, list[str], dict[str, Any]):
        model = create_model("Model", **{text.lstrip("_"): (type_, "")})  # ty: ignore[no-matching-overload]
        run(generate_func_code(model.model_fields))


def test_execution_namespace(text: str) -> None:
    def tool() -> str:
        return "x"

    schema = create_schema(tool, name_override=text, description_override=text)
    schema = schema.model_copy(update={"returns": parameters(text, name=text)})
    generator = ToolsetCodeGenerator([ToolCodeGenerator(schema, tool, name_override=text)])
    namespace = generator.generate_execution_namespace()
    assert issubclass(namespace[f"{to_class_name(text)}Response"], BaseModel)


def test_yaml_comments(text: str) -> None:
    model = create_model(
        "Config", __base__=Schema, a=(int, Field(1, description=f"{text}\rb: 5")), b=(int, 2)
    )
    data = yamling.load_yaml(model().model_dump_yaml(comments=True), mode="safe")
    assert data == {"a": 1, "b": 2}


def test_literals(text: str) -> None:
    from schemez.helpers import docstring_literal, str_literal

    text = f"{text}\x00"
    for prefix, suffix in itertools.product(["", "a", '"', "'"], repeat=2):
        full = f"{prefix}{text}{suffix}"
        assert ast.literal_eval(str_literal(full[:-1])) == full[:-1]
        assert ast.literal_eval(docstring_literal(full[:-1])) == full[:-1]
        assert ast.literal_eval(str_literal(full)) == full
        assert ast.literal_eval(docstring_literal(full)) == full
    assert to_identifier(text).isidentifier()
