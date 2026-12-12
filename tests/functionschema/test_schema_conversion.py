"""Tests for schema conversion between OpenAI and Python formats."""

import inspect
from typing import TYPE_CHECKING, Any, Literal

import pytest

from schemez.functionschema import FunctionSchema, create_schema


if TYPE_CHECKING:
    from schemez import OpenAIFunctionTool


def test_from_dict_complete_tool() -> None:
    """Test creating schema from complete OpenAI tool definition."""
    tool_schema = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather information",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city",
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["C", "F"],
                        "default": "C",
                    },
                },
                "required": ["location"],
            },
        },
    }
    schema = FunctionSchema.from_dict(tool_schema)

    assert schema.name == "get_weather"
    assert schema.description == "Get weather information"
    props = schema.parameters["properties"]
    assert props["location"]["type"] == "string"
    assert props["unit"]["enum"] == ["C", "F"]
    assert schema.required == ["location"]


def test_from_dict_accepts_typed_openai_tool() -> None:
    """The OpenAI TypedDicts are accepted as they are (also by type checkers)."""
    tool: OpenAIFunctionTool = {
        "type": "function",
        "function": {
            "name": "greet",
            "description": "Greet someone",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    }
    schema = FunctionSchema.from_dict(tool)
    assert schema.name == "greet"
    assert schema.required == ["name"]


def test_from_dict_rejects_non_list_required() -> None:
    func = {"name": "f", "parameters": {"type": "object", "properties": {}, "required": "x"}}
    with pytest.raises(ValueError, match="required"):
        FunctionSchema.from_dict(func)


def test_from_dict_function_only() -> None:
    """Test creating schema from function definition only."""
    func_schema = {
        "name": "get_weather",
        "description": "Get weather information",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string"},
                "unit": {
                    "type": "string",
                    "enum": ["C", "F"],
                    "default": "C",
                },
            },
            "required": ["location"],
        },
    }
    schema = FunctionSchema.from_dict(func_schema)

    assert schema.name == "get_weather"
    assert schema.parameters["properties"]["unit"]["enum"] == ["C", "F"]  # pyright: ignore
    assert schema.required == ["location"]


def test_from_dict_invalid_schema() -> None:
    """Test creating schema from invalid input."""
    # Missing function field in tool definition
    with pytest.raises(ValueError, match='Tool with type "function" must have a "function" field'):
        FunctionSchema.from_dict({"type": "function"})

    # Missing name
    with pytest.raises(ValueError, match='Schema must have a "name" field'):
        FunctionSchema.from_dict({"parameters": {}})

    # Invalid tool type
    with pytest.raises(ValueError, match="Unknown tool type: chat"):
        FunctionSchema.from_dict({"type": "chat", "function": {}})

    # Parameters not a dict
    with pytest.raises(ValueError, match="Schema parameters must be a dictionary"):
        FunctionSchema.from_dict({
            "name": "test",
            "parameters": "not a dict",
        })


def test_roundtrip_conversion() -> None:
    """Test converting Python function to OpenAI schema and back."""

    def get_weather(
        location: str,
        unit: Literal["C", "F"] = "C",
        detailed: bool = False,
    ) -> dict[str, Any]:
        """Get weather information.

        Args:
            location: The city name
            unit: Temperature unit
            detailed: Include details
        """
        return {"temp": 22.5}

    # roundtrip
    schema1 = create_schema(get_weather)
    openai_schema = schema1.model_dump_openai()
    schema2 = FunctionSchema.from_dict(openai_schema)  # type: ignore

    # Compare key attributes
    assert schema1.name == schema2.name
    assert schema1.description == schema2.description
    assert schema1.parameters == schema2.parameters
    assert schema1.required == schema2.required


def test_schema_to_signature_roundtrip() -> None:
    """Test converting between function signatures and schemas."""

    def original_func(
        x: int,
        y: Literal["a", "b"] = "a",
        z: bool | None = None,
    ) -> dict[str, Any]:
        return {"x": x, "y": y, "z": z}

    # Create schema from original function
    schema = create_schema(original_func)
    sig = schema.to_python_signature()
    original_sig = inspect.signature(original_func)
    # Compare parameter names and kinds
    assert sig.parameters.keys() == original_sig.parameters.keys()
    # Compare parameter defaults
    for name, param in sig.parameters.items():
        orig_param = original_sig.parameters[name]
        if name in schema.required:
            assert param.default is inspect.Parameter.empty
        else:
            assert param.default == orig_param.default

        # Type comparisons
        if name == "y":
            assert param.annotation == Literal["a", "b"]
        else:
            # Handle forward references vs resolved types
            expected = orig_param.annotation
            if isinstance(expected, str):
                # Convert string annotation to actual type
                expected = eval(expected, globals(), locals())
            assert param.annotation == expected


def test_model_dump_openai_format() -> None:
    """Test the format of OpenAI schema output."""

    def func(x: int, y: str = "default") -> None:
        """Test function."""

    schema = create_schema(func)
    openai_schema = schema.model_dump_openai()

    assert isinstance(openai_schema, dict)
    assert openai_schema["type"] == "function"
    assert isinstance(openai_schema["function"], dict)

    function_def = openai_schema["function"]
    assert isinstance(function_def["name"], str)
    assert isinstance(function_def["description"], str)
    assert isinstance(function_def["parameters"], dict)

    params = function_def["parameters"]
    assert params["type"] == "object"
    assert isinstance(params["properties"], dict)
    assert isinstance(params.get("required"), list)


def test_complex_schema_conversion() -> None:
    """Test conversion of schemas with complex types like anyOf/oneOf."""
    # Example schema from your Git tools
    git_create_branch_schema = {
        "name": "git_create_branch",
        "description": "Creates a new branch from an optional base branch",
        "parameters": {
            "properties": {
                "repo_path": {"title": "Repo Path", "type": "string"},
                "branch_name": {"title": "Branch Name", "type": "string"},
                "base_branch": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                    "title": "Base Branch",
                },
            },
            "required": ["repo_path", "branch_name"],
            "title": "GitCreateBranch",
            "type": "object",
        },
    }

    # Convert to our schema
    schema = FunctionSchema.from_dict(git_create_branch_schema)

    # Verify basic properties
    assert schema.name == "git_create_branch"
    assert schema.description == "Creates a new branch from an optional base branch"

    # Verify parameters were converted correctly
    params = schema.parameters
    assert params["type"] == "object"

    # Check required fields
    assert "required" in params
    assert set(params["required"]) == {"repo_path", "branch_name"}

    # Check properties
    props = params["properties"]
    assert "repo_path" in props
    assert props["repo_path"]["type"] == "string"

    assert "branch_name" in props
    assert props["branch_name"]["type"] == "string"

    # Check nullable field was converted properly
    assert "base_branch" in props
    base_branch = props["base_branch"]
    assert base_branch["type"] == "string"
    assert base_branch.get("default") is None

    # Test roundtrip
    openai_schema = schema.model_dump_openai()
    roundtrip_schema = FunctionSchema.from_dict(openai_schema)  # type: ignore
    assert schema.parameters == roundtrip_schema.parameters


def test_array_schema_conversion() -> None:
    """Test conversion of schemas with array types."""
    # Example schema from your Git tools
    git_add_schema = {
        "name": "git_add",
        "description": "Adds file contents to the staging area",
        "parameters": {
            "properties": {
                "repo_path": {"title": "Repo Path", "type": "string"},
                "files": {"items": {"type": "string"}, "title": "Files", "type": "array"},
            },
            "required": ["repo_path", "files"],
            "title": "GitAdd",
            "type": "object",
        },
    }

    # Convert to our schema
    schema = FunctionSchema.from_dict(git_add_schema)

    # Verify array handling
    params = schema.parameters
    assert "files" in params["properties"]
    files_prop = params["properties"]["files"]
    assert files_prop["type"] == "array"
    assert files_prop["items"]["type"] == "string"

    # Test roundtrip
    openai_schema = schema.model_dump_openai()
    roundtrip_schema = FunctionSchema.from_dict(openai_schema)  # type: ignore
    assert schema.parameters == roundtrip_schema.parameters


if __name__ == "__main__":
    pytest.main([__file__])


def _mcp_tool(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    params = {"type": "object", "properties": properties, "required": required or []}
    return {"name": "tool", "parameters": params}


def test_from_dict_optional_members_keep_their_type() -> None:
    """`X | None` as pydantic / fastmcp writes it keeps X (not a string)."""
    tool = _mcp_tool({
        "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None},
        "tags": {
            "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}],
            "default": None,
        },
        "mode": {"anyOf": [{"type": "string", "enum": ["a", "b"]}, {"type": "null"}]},
        "num": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
    })
    schema = FunctionSchema.from_dict(tool)
    props = schema.parameters["properties"]
    assert props["limit"] == {"type": "integer"}
    assert props["tags"] == {"type": "array", "items": {"type": "string"}}
    assert props["mode"] == {"type": "string", "enum": ["a", "b"]}
    assert props["num"] == {"anyOf": [{"type": "integer"}, {"type": "string"}]}
    annotations = schema.get_annotations()
    assert annotations["limit"] == int | None
    assert annotations["tags"] == list[str] | None
    assert annotations["mode"] == Literal["a", "b"] | None
    assert annotations["num"] == int | str | None


def test_from_dict_type_lists() -> None:
    """JSON Schema type lists (`["string", "null"]`, common in MCP servers) work."""
    tool = _mcp_tool(
        {
            "name": {"type": ["string", "null"], "default": None},
            "value": {"type": ["integer", "string"]},
        },
        required=["value"],
    )
    schema = FunctionSchema.from_dict(tool)
    props = schema.parameters["properties"]
    assert props["name"] == {"type": "string"}
    assert props["value"] == {"anyOf": [{"type": "integer"}, {"type": "string"}]}
    sig = schema.to_python_signature()
    assert sig.parameters["name"].annotation == str | None
    assert sig.parameters["value"].annotation == int | str


def test_empty_return_schema_gives_any() -> None:
    """A tool without an output schema (e.g. MCP) returns anything, not a string."""
    from typing import Any

    from schemez import FunctionSchema

    schema = FunctionSchema.from_dict({
        "name": "t",
        "description": "d",
        "parameters": {"type": "object", "properties": {}},
    })
    schema = schema.model_copy(update={"returns": {}})
    assert schema.to_python_signature().return_annotation is Any
