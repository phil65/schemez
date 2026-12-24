"""HTTP tool executor for managing tool generation and execution."""

import asyncio
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from pydantic import BaseModel, ValidationError
from pydantic_core import from_json
from upath import UPath

from schemez import log
from schemez.functionschema import FunctionSchema
from schemez.helpers import (
    RESERVED_NAMES,
    docstring_literal,
    jsonschema_to_code,
    str_literal,
    strip_module_header,
    to_class_name,
    to_identifier,
    unique_name,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from fastapi import FastAPI
    from upath.types import JoinablePathLike

    from schemez.tool_executor.types import ToolHandler


logger = log.get_logger(__name__)


class HttpToolExecutor:
    """Manages HTTP tool generation and execution."""

    def __init__(
        self,
        schemas: Sequence[dict[str, Any] | JoinablePathLike],
        handler: ToolHandler,
        base_url: str = "http://localhost:8000",
    ) -> None:
        """Initialize the tool executor.

        Args:
            schemas: List of tool schema dictionaries or file paths
            handler: User-provided tool handler function
            base_url: Base URL for the tool server
        """
        self.schemas = schemas
        self.handler = handler
        self.base_url = base_url

        # Cached artifacts
        self._tool_mappings: dict[str, str | None] | None = None
        self._tools_code: str | None = None
        self._server_app: FastAPI | None = None
        self._tool_functions: dict[str, Callable[..., Any]] | None = None

    async def _load_schemas(self) -> list[dict[str, Any]]:
        """Load and normalize schemas from various sources."""
        loaded_schemas = []

        for schema in self.schemas:
            match schema:
                case dict():
                    loaded_schemas.append(schema)
                case str() | Path() | UPath():
                    text = UPath(schema).read_text("utf-8")
                    loaded_schemas.append(from_json(text))
                case _:
                    msg = f"Invalid schema type: {type(schema)}"
                    raise TypeError(msg)

        return loaded_schemas

    async def _get_tool_mappings(self) -> dict[str, str | None]:
        """Get tool name to input class mappings (None: a tool without parameters)."""
        if self._tool_mappings is None:
            self._tool_mappings = {}
            schemas = await self._load_schemas()

            for schema_dict in schemas:
                function_schema = FunctionSchema.from_dict(schema_dict)
                input_class_name = None
                if function_schema.parameters.get("properties"):
                    name = f"{to_class_name(function_schema.name)}Input"
                    input_class_name = unique_name(name, self._tool_mappings.values())
                self._tool_mappings[function_schema.name] = input_class_name

        return self._tool_mappings

    async def _get_function_names(self) -> dict[str, str]:
        """Get tool name to function name mappings (`resolve-id` -> `resolve_id`)."""
        tool_mappings = await self._get_tool_mappings()
        taken = {*RESERVED_NAMES, *filter(None, tool_mappings.values())}
        names: dict[str, str] = {}
        for tool_name in tool_mappings:
            names[tool_name] = unique_name(to_identifier(tool_name), taken)
            taken.add(names[tool_name])
        return names

    def _generate_http_wrapper(
        self, schema: FunctionSchema, name: str, input_class_name: str | None
    ) -> str:
        """Generate HTTP wrapper function (without `input` for a tool without parameters).

        Everything from the schema gets into the code as a literal or an identifier.
        """
        params = f"input: {input_class_name}" if input_class_name else ""
        payload = 'input.model_dump(mode="json")' if input_class_name else "{}"
        args_doc = "\n    Args:\n        input: Function parameters\n" if input_class_name else ""
        returns_doc = "    Returns:\n        String response from the tool server\n    "
        doc = docstring_literal(f"{schema.description or ''}\n{args_doc}\n{returns_doc}")
        url = f"{self.base_url}/tools/{quote(schema.name, safe='', errors='replace')}"

        return f"""
async def {name}({params}) -> str:
    {doc}
    import httpx2
    async with httpx2.AsyncClient() as client:
        response = await client.post(
            {str_literal(url)},
            json={payload},
            timeout=30.0
        )
        if response.is_error:
            detail = response.text
            try:
                body = response.json()
                if isinstance(body, dict) and "detail" in body:
                    detail = str(body["detail"])
            except Exception:
                pass
            msg = f"Tool error ({{response.status_code}}): {{detail}}"
            raise httpx2.HTTPStatusError(msg, request=response.request, response=response)
        return response.json()
"""

    async def generate_tools_code(self) -> str:
        """Generate HTTP wrapper tools as Python code."""
        if self._tools_code is not None:
            return self._tools_code

        start_time = time.time()
        logger.info("Starting tools code generation")

        schemas = await self._load_schemas()
        tool_mappings = await self._get_tool_mappings()
        function_names = await self._get_function_names()
        # No future import: executed code has no module where pydantic could look up strings.
        code_parts = ['"""Generated HTTP wrapper tools."""\n']

        # Generate models and wrappers for each tool
        all_exports = []
        for schema_dict in schemas:
            function_schema = FunctionSchema.from_dict(schema_dict)

            if input_class_name := tool_mappings[function_schema.name]:
                code = jsonschema_to_code(function_schema.parameters, input_class_name)
                code_parts.append(strip_module_header(code) + "\n")
                all_exports.append(input_class_name)
            name = function_names[function_schema.name]
            code_parts.append(self._generate_http_wrapper(function_schema, name, input_class_name))
            all_exports.append(name)

        # Add exports
        code_parts.append(f"\n__all__ = {all_exports}\n")

        self._tools_code = "\n".join(code_parts)
        elapsed = time.time() - start_time
        logger.info(f"Tools code generation completed in {elapsed:.2f}s")  # noqa: G004
        return self._tools_code

    async def generate_server_app(self) -> FastAPI:
        """Create configured FastAPI server.

        The handler gets the arguments as a model of the tool's parameters; arguments that
        don't fit the schema are answered with status 422.
        """
        from fastapi import FastAPI, HTTPException

        from schemez.code_generation.route_helpers import create_param_model

        if self._server_app is not None:
            return self._server_app

        class NoInput(BaseModel):
            """Input of a tool without parameters."""

        input_models: dict[str, type[BaseModel]] = {}
        for schema_dict in await self._load_schemas():
            name = FunctionSchema.from_dict(schema_dict).name
            # The original parameters: the cleaned ones of FunctionSchema refuse some valid
            # arguments (null for a required `string | null`)
            parameters = schema_dict.get("function", schema_dict).get("parameters", {})
            input_models[name] = create_param_model(parameters) or NoInput
        app = FastAPI(title="Tool Server", version="1.0.0")

        @app.post("/tools/{tool_name}")
        async def handle_tool_call(tool_name: str, input_data: dict[str, Any]) -> str:
            """Generic endpoint that routes all tool calls to user handler."""
            # Validate tool exists
            if tool_name not in input_models:
                tools = list(input_models)
                detail = f"Tool '{tool_name}' not found. Available: {tools}"
                raise HTTPException(status_code=404, detail=detail)

            try:
                tool_input = input_models[tool_name].model_validate(input_data)
            except ValidationError as e:
                errors = e.errors(include_url=False, include_context=False)
                raise HTTPException(status_code=422, detail=errors) from e

            # Call user's handler
            try:
                return await self.handler(tool_name, tool_input)
            except Exception as e:
                msg = f"Tool execution failed: {e}"
                raise HTTPException(status_code=500, detail=msg) from e

        self._server_app = app
        return app

    async def get_tool_functions(self) -> dict[str, Callable[..., Any]]:
        """Get ready-to-use tool functions."""
        if self._tool_functions is not None:
            return self._tool_functions

        start_time = time.time()
        logger.info("Starting tool functions generation")
        tools_code = await self.generate_tools_code()
        logger.debug("Generated %s characters of code", len(tools_code))
        namespace: dict[str, Any] = {}
        logger.debug("Executing generated tools code...")
        exec_start = time.time()
        exec(tools_code, namespace)
        exec_elapsed = time.time() - exec_start
        logger.debug("Code execution completed in %.2fs", exec_elapsed)

        # Extract tool functions
        function_names = await self._get_function_names()
        tool_functions: dict[str, Callable[..., Any]] = {
            tool_name: namespace[name] for tool_name, name in function_names.items()
        }
        self._tool_functions = tool_functions

        elapsed = time.time() - start_time
        logger.info(f"Tool functions generation completed in {elapsed:.2f}s")  # noqa: G004
        return tool_functions

    async def start_server(
        self, host: str = "0.0.0.0", port: int = 8000, background: bool = False
    ) -> asyncio.Task[None] | None:
        """Start the FastAPI server.

        Args:
            host: Host to bind to
            port: Port to bind to
            background: If True, run server in background task, else until it is stopped
        """
        import uvicorn

        app = await self.generate_server_app()
        server = uvicorn.Server(uvicorn.Config(app, host=host, port=port))
        if background:
            return asyncio.create_task(server.serve())

        await server.serve()
        return None

    async def save_to_files(self, output_dir: JoinablePathLike) -> dict[str, UPath]:
        """Save generated code to files.

        Args:
            output_dir: Directory to save files to

        Returns:
            Dictionary mapping file types to paths
        """
        output_dir = UPath(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        saved_files = {}

        # Save tools module
        tools_code = await self.generate_tools_code()
        tools_file = output_dir / "generated_tools.py"
        tools_file.write_text(tools_code)
        saved_files["tools"] = tools_file

        # Save server code (as template/example)
        server_template = f'''"""FastAPI server using HttpToolExecutor."""

import asyncio
from pathlib import Path

from schemez.tool_executor import HttpToolExecutor, ToolHandler
from pydantic import BaseModel


async def my_tool_handler(method_name: str, input_props: BaseModel) -> str:
    """Implement your tool logic here."""
    match method_name:
        case _:
            return f"Mock result for {{method_name}}: {{input_props}}"


async def main():
    """Start the server with your handler."""
    executor = HttpToolExecutor(
        schemas=[],  # Add your schema files/dicts here
        handler=my_tool_handler,
        base_url={str_literal(self.base_url)}
    )

    await executor.start_server()


if __name__ == "__main__":
    asyncio.run(main())
'''

        server_file = output_dir / "server_example.py"
        server_file.write_text(server_template)
        saved_files["server_example"] = server_file
        return saved_files
