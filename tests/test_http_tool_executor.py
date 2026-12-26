"""Tests for HttpToolExecutor."""

import json
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any

import pytest

from schemez.tool_executor import HttpToolExecutor


if TYPE_CHECKING:
    from pydantic import BaseModel


class MockToolHandler:
    """Mock tool handler for testing."""

    def __init__(self):
        self.calls: list[tuple[str, BaseModel]] = []

    async def __call__(self, method_name: str, input_props: BaseModel) -> str:
        """Mock handler that records calls."""
        self.calls.append((method_name, input_props))

        match method_name:
            case "get_weather":
                location = getattr(input_props, "location", "Unknown")
                units = getattr(input_props, "units", "celsius")
                temp = "72°F" if units == "fahrenheit" else "22°C"
                return f"Weather in {location}: sunny, {temp}"

            case "create_calendar_event":
                title = getattr(input_props, "title", "Untitled")
                return f"Created event: {title}"

            case "simple_tool":
                message = getattr(input_props, "message", "")
                return f"Echo: {message}"

            case _:
                return f"Mock result for {method_name}: {input_props}"


@pytest.fixture
def weather_schema() -> dict[str, Any]:
    """Simple weather tool schema."""
    return {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather information",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name"},
                    "units": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "default": "celsius",
                    },
                },
                "required": ["location"],
            },
        },
    }


@pytest.fixture
def calendar_schema() -> dict[str, Any]:
    """Calendar event tool schema."""
    return {
        "type": "function",
        "function": {
            "name": "create_calendar_event",
            "description": "Create a calendar event",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Event title"},
                    "start_time": {"type": "string", "format": "date-time"},
                },
                "required": ["title"],
            },
        },
    }


@pytest.fixture
def mock_handler() -> MockToolHandler:
    """Mock tool handler."""
    return MockToolHandler()


class TestHttpToolExecutor:
    """Tests for HttpToolExecutor class."""


def test_init(weather_schema: dict[str, Any], mock_handler: MockToolHandler):
    """Test executor initialization."""
    executor = HttpToolExecutor(
        schemas=[weather_schema], handler=mock_handler, base_url="http://test:8000"
    )

    assert executor.schemas == [weather_schema]
    assert executor.handler == mock_handler
    assert executor.base_url == "http://test:8000"
    assert executor._tool_mappings is None
    assert executor._tools_code is None


async def test_load_schemas_from_dicts(
    weather_schema: dict[str, Any], mock_handler: MockToolHandler
):
    """Test loading schemas from dictionaries."""
    executor = HttpToolExecutor([weather_schema], mock_handler)

    schemas = await executor._load_schemas()

    assert len(schemas) == 1
    assert schemas[0] == weather_schema


async def test_load_schemas_from_files(
    weather_schema: dict[str, Any], mock_handler: MockToolHandler
):
    """Test loading schemas from files."""
    with tempfile.TemporaryDirectory() as temp_dir:
        schema_file = Path(temp_dir) / "weather.json"
        schema_file.write_text(json.dumps(weather_schema))

        executor = HttpToolExecutor([schema_file], mock_handler)
        schemas = await executor._load_schemas()

        assert len(schemas) == 1
        assert schemas[0] == weather_schema


async def test_get_tool_mappings(
    weather_schema: dict[str, Any],
    calendar_schema: dict[str, Any],
    mock_handler: MockToolHandler,
):
    """Test tool name to input class mappings."""
    executor = HttpToolExecutor([weather_schema, calendar_schema], mock_handler)

    mappings = await executor._get_tool_mappings()

    assert "get_weather" in mappings
    assert "create_calendar_event" in mappings
    assert mappings["get_weather"] == "GetWeatherInput"
    assert mappings["create_calendar_event"] == "CreateCalendarEventInput"


async def test_generate_tools_code(weather_schema: dict[str, Any], mock_handler: MockToolHandler):
    """Test generating HTTP wrapper tools code."""
    executor = HttpToolExecutor([weather_schema], mock_handler)

    tools_code = await executor.generate_tools_code()

    assert isinstance(tools_code, str)
    assert len(tools_code) > 0
    assert "GetWeatherInput" in tools_code
    assert "async def get_weather" in tools_code
    assert "httpx2.AsyncClient" in tools_code
    assert "__all__" in tools_code


async def test_generate_tools_code_caching(
    weather_schema: dict[str, Any], mock_handler: MockToolHandler
):
    """Test that tools code generation is cached."""
    executor = HttpToolExecutor([weather_schema], mock_handler)
    code1 = await executor.generate_tools_code()
    code2 = await executor.generate_tools_code()
    # Should be the same object (cached)
    assert code1 is code2


async def test_generate_server_app(weather_schema: dict[str, Any], mock_handler: MockToolHandler):
    """Test generating FastAPI server."""
    pytest.importorskip("fastapi")  # Skip if FastAPI not available
    executor = HttpToolExecutor([weather_schema], mock_handler)
    app = await executor.generate_server_app()
    assert app.title == "Tool Server"
    assert app.version == "1.0.0"


async def test_server_passes_the_arguments(
    weather_schema: dict[str, Any], mock_handler: MockToolHandler
):
    """The handler gets the validated arguments, wrong ones are reported."""
    pytest.importorskip("fastapi")
    pytest.importorskip("oxmodel")
    import httpx2

    ping = {"name": "ping", "parameters": {"type": "object", "properties": {}}}
    app = await HttpToolExecutor([weather_schema, ping], mock_handler).generate_server_app()
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        arguments = {"location": "Berlin", "units": "fahrenheit"}
        response = await client.post("/tools/get_weather", json=arguments)
        assert response.json() == "Weather in Berlin: sunny, 72°F"
        response = await client.post("/tools/get_weather", json={"location": "Rome"})
        assert response.json() == "Weather in Rome: sunny, 22°C"
        response = await client.post("/tools/ping", json={})
        assert response.status_code == 200  # noqa: PLR2004
        assert len(mock_handler.calls) == 3  # noqa: PLR2004

        for wrong in ({}, {"location": 5}, {"location": "Berlin", "units": "kelvin"}):
            response = await client.post("/tools/get_weather", json=wrong)
            assert response.status_code == 422  # noqa: PLR2004
            field = "units" if "units" in wrong else "location"
            assert [error["loc"] for error in response.json()["detail"]] == [[field]]
        response = await client.post("/tools/unknown", json={})
        assert response.status_code == 404  # noqa: PLR2004
        assert len(mock_handler.calls) == 3  # noqa: PLR2004


async def test_server_validates_with_the_original_schema():
    """Models, enums of numbers and null are valid if the schema says so."""
    pytest.importorskip("fastapi")
    pytest.importorskip("oxmodel")
    import httpx2

    properties = {
        "place": {"$ref": "#/$defs/Place"},
        "unit": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "days": {"enum": [1, 7]},
    }
    place = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    parameters = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "$defs": {"Place": place},
    }
    schema = {"type": "function", "function": {"name": "forecast", "parameters": parameters}}
    calls: list[dict[str, Any]] = []

    async def handler(name: str, tool_input: BaseModel) -> str:
        calls.append(tool_input.model_dump())
        return "ok"

    app = await HttpToolExecutor([schema], handler).generate_server_app()
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        arguments = {"place": {"city": "Rome"}, "unit": None, "days": 7}
        response = await client.post("/tools/forecast", json=arguments)
        assert (response.status_code, calls) == (200, [arguments])
        for wrong in ({"place": {}}, {"unit": 5}, {"days": 2}):
            response = await client.post("/tools/forecast", json=arguments | wrong)
            assert response.status_code == 422  # noqa: PLR2004


@pytest.mark.parametrize("background", [False, True])
async def test_start_server_in_running_loop(
    background: bool,
    weather_schema: dict[str, Any],
    mock_handler: MockToolHandler,
    monkeypatch: pytest.MonkeyPatch,
):
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("fastapi")
    served: list[tuple[str, int]] = []

    async def serve(self: Any) -> None:
        served.append((self.config.host, self.config.port))

    monkeypatch.setattr(uvicorn.Server, "serve", serve)
    executor = HttpToolExecutor([weather_schema], mock_handler)
    task = await executor.start_server("127.0.0.1", 1234, background=background)
    assert (task is not None) == background
    if task:
        await task
    assert served == [("127.0.0.1", 1234)]


async def test_get_tool_functions(weather_schema: dict[str, Any], mock_handler: MockToolHandler):
    """Test getting ready-to-use tool functions."""
    executor = HttpToolExecutor([weather_schema], mock_handler)
    tools = await executor.get_tool_functions()
    assert "get_weather" in tools
    assert callable(tools["get_weather"])


async def test_save_to_files(weather_schema: dict[str, Any], mock_handler: MockToolHandler):
    """Test saving generated code to files."""
    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = Path(temp_dir) / "output"
        executor = HttpToolExecutor([weather_schema], mock_handler)
        saved_files = await executor.save_to_files(output_dir)
        assert "tools" in saved_files
        assert "server_example" in saved_files
        tools_file = saved_files["tools"]
        server_file = saved_files["server_example"]
        assert tools_file.exists()
        assert server_file.exists()
        tools_content = tools_file.read_text("utf-8")
        assert "GetWeatherInput" in tools_content
        assert "async def get_weather" in tools_content


async def test_multiple_schemas(
    weather_schema: dict[str, Any], calendar_schema, mock_handler: MockToolHandler
):
    """Test with multiple tool schemas."""
    executor = HttpToolExecutor([weather_schema, calendar_schema], mock_handler)

    # Test tool mappings
    mappings = await executor._get_tool_mappings()
    assert len(mappings) == 2  # noqa: PLR2004

    # Test code generation
    code = await executor.generate_tools_code()
    assert "GetWeatherInput" in code
    assert "CreateCalendarEventInput" in code
    assert "async def get_weather" in code
    assert "async def create_calendar_event" in code

    # Test tool functions
    tools = await executor.get_tool_functions()
    assert len(tools) == 2  # noqa: PLR2004
    assert "get_weather" in tools
    assert "create_calendar_event" in tools


async def test_simple_manual_schema(mock_handler):
    """Test with a simple manually created schema."""
    simple_schema = {
        "type": "function",
        "function": {
            "name": "simple_tool",
            "description": "A simple test tool",
            "parameters": {
                "type": "object",
                "properties": {"message": {"type": "string", "description": "Input message"}},
                "required": ["message"],
            },
        },
    }

    executor = HttpToolExecutor([simple_schema], mock_handler)

    # Test generation
    code = await executor.generate_tools_code()
    assert "SimpleToolInput" in code
    assert "async def simple_tool" in code

    # Test tool functions
    tools = await executor.get_tool_functions()
    assert "simple_tool" in tools


async def test_invalid_schema_type(mock_handler: MockToolHandler):
    """Test with invalid schema type."""
    executor = HttpToolExecutor(
        [123],  # type: ignore
        mock_handler,
    )
    with pytest.raises(TypeError, match="Invalid schema type"):
        await executor._load_schemas()


async def test_nonexistent_file(mock_handler):
    """Test with nonexistent schema file."""
    nonexistent_file = Path("nonexistent.json")
    executor = HttpToolExecutor([nonexistent_file], mock_handler)

    with pytest.raises(FileNotFoundError):
        await executor._load_schemas()


async def test_base_url_customization(
    weather_schema: dict[str, Any], mock_handler: MockToolHandler
):
    """Test custom base URL in generated code."""
    custom_url = "http://custom:9000"
    executor = HttpToolExecutor([weather_schema], mock_handler, base_url=custom_url)

    code = await executor.generate_tools_code()

    assert custom_url in code


async def test_tool_mappings_caching(weather_schema: dict[str, Any], mock_handler: MockToolHandler):
    """Test that tool mappings are cached."""
    executor = HttpToolExecutor([weather_schema], mock_handler)

    mappings1 = await executor._get_tool_mappings()
    mappings2 = await executor._get_tool_mappings()

    # Should be the same object (cached)
    assert mappings1 is mappings2


async def test_tool_functions_and_their_models(mock_handler: MockToolHandler):
    """The generated module runs: input models work, a tool without parameters has none."""
    pytest.importorskip("oxmodel")
    point = {"type": "object", "properties": {"x-pos": {"type": "integer"}}}
    schemas: list[Any] = [
        {"name": "move_to", "parameters": {"type": "object", "properties": {"p": point}}},
        {"name": "ping", "parameters": {"type": "object", "properties": {}}},
    ]
    tools = await HttpToolExecutor(schemas, mock_handler).get_tool_functions()
    assert tools.keys() == {"move_to", "ping"}
    model = tools["move_to"].__globals__["MoveToInput"]
    assert model.model_validate({"p": {"x-pos": 1}}).model_dump() == {"p": {"x-pos": 1}}
    assert "input" not in tools["ping"].__annotations__


async def test_input_models_of_similar_tools(mock_handler: MockToolHandler):
    """`get_user` and `getUser` have their own input models; fields may be named like types."""
    pytest.importorskip("oxmodel")
    strings = {"type": "array", "items": {"type": "string"}}
    schemas: list[Any] = [
        {"name": "get_user", "parameters": {"type": "object", "properties": {"list": strings}}},
        {"name": "getUser", "parameters": {"type": "object", "properties": {"str": strings}}},
        {"name": "ping", "parameters": {"type": "object", "properties": {}}},
    ]
    executor = HttpToolExecutor(schemas, mock_handler)
    mappings = await executor._get_tool_mappings()
    assert mappings == {"get_user": "GetUserInput", "getUser": "GetUserInput_2", "ping": None}
    tools = await executor.get_tool_functions()
    for name, field in (("get_user", "list"), ("getUser", "str")):
        model = tools[name].__annotations__["input"]
        assert model.model_validate({field: ["x"]}).model_dump() == {field: ["x"]}


async def test_client_serializes_dates_and_returns_decoded_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx2

    schema = {
        "name": "add_event",
        "parameters": {
            "type": "object",
            "required": ["title"],
            "properties": {
                "title": {"type": "string"},
                "day": {"type": "string", "format": "date"},
            },
        },
    }

    async def handler(name: str, arguments: Any) -> str:
        return f"line 1\n{arguments.title} {arguments.day}"

    executor = HttpToolExecutor([schema], handler, base_url="http://test")
    app = await executor.generate_server_app()
    funcs = await executor.get_tool_functions()
    add_event = funcs["add_event"]
    input_cls = add_event.__globals__["AddEventInput"]

    orig_client = httpx2.AsyncClient

    class LocalClient(orig_client):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(transport=httpx2.ASGITransport(app=app), **kwargs)

    monkeypatch.setattr(httpx2, "AsyncClient", LocalClient)
    result = await add_event(input_cls(title="Launch", day="2026-01-01"))
    assert result == "line 1\nLaunch 2026-01-01"


async def test_tool_names_become_identifiers(mock_handler: MockToolHandler):
    """The functions are found by the name of the tool, which also stays in the URL."""
    pytest.importorskip("oxmodel")
    params = {"type": "object", "properties": {"q": {"type": "string"}}}
    names = ["resolve-library-id", "import", "get-x", "get_x", "Field", "GetXInput"]
    schemas: list[Any] = [
        {"name": n, "description": r"Reads C:\Users", "parameters": params} for n in names
    ]
    executor = HttpToolExecutor(schemas, mock_handler)
    tools = await executor.get_tool_functions()
    assert {name: func.__name__ for name, func in tools.items()} == {
        "resolve-library-id": "resolve_library_id",
        "import": "import_",
        "get-x": "get_x",
        "get_x": "get_x_2",
        "Field": "Field_2",
        "GetXInput": "GetXInput_3",
    }
    assert "/tools/resolve-library-id" in await executor.generate_tools_code()
