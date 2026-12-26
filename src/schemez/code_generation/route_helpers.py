"""Helper functions for FastAPI route generation."""

import asyncio
import inspect
import json
import keyword
from types import NoneType
from typing import TYPE_CHECKING, Any, get_args, get_origin

from pydantic import BaseModel, ValidationError

from schemez.functionschema.helpers import determine_function_type
from schemez.helpers import get_object_name, str_literal, to_identifier
from schemez.introspection import get_signature


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from pydantic.fields import FieldInfo


def create_param_model(parameters_schema: dict[str, Any]) -> type[BaseModel] | None:
    """Create Pydantic model for parameter validation.

    Args:
        parameters_schema: JSON schema for tool parameters

    Returns:
        Pydantic model class or None if no parameters
    """
    if not parameters_schema.get("properties"):
        return None
    import oxmodel

    # Without formats: the tools get dates as they are in the request, as text.
    return oxmodel.load(parameters_schema, class_name="ToolInput", formats=False)


_BUILTIN_TYPES: dict[Any, str] = {t: t.__name__ for t in (str, int, float, bool)}


def _unwrap_optional(annotation: Any) -> Any:
    """Strip `NoneType` from a single-type optional union (`T | None` -> `T`)."""
    args = get_args(annotation)
    if args and NoneType in args:
        non_none = [arg for arg in args if arg is not NoneType]
        if len(non_none) == 1:
            return non_none[0]
    return annotation


def _is_list_annotation(annotation: Any) -> bool:
    unwrapped = _unwrap_optional(annotation)
    return unwrapped is list or get_origin(unwrapped) is list


def _needs_json_decode(annotation: Any) -> bool:
    """Whether a field expects a JSON object/model (or union containing one)."""
    unwrapped = _unwrap_optional(annotation)
    origin = get_origin(unwrapped)
    if unwrapped is dict or origin is dict:
        return True
    if isinstance(unwrapped, type) and issubclass(unwrapped, BaseModel):
        return True
    return any(_needs_json_decode(arg) for arg in get_args(unwrapped) if arg is not NoneType)


def _decode_query_value(value: Any, annotation: Any) -> Any:  # noqa: PLR0911
    """Decode JSON-encoded query values for dict, BaseModel, or list-of-objects fields."""
    if value is None:
        return None
    unwrapped = _unwrap_optional(annotation)
    if _is_list_annotation(unwrapped):
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except ValueError:
                return value
            return parsed if isinstance(parsed, list) else value
        if isinstance(value, list):
            item_args = get_args(unwrapped)
            item_ann = item_args[0] if item_args else Any
            if _needs_json_decode(item_ann) or _is_list_annotation(item_ann):
                return [_decode_query_value(item, item_ann) for item in value]
        return value
    if isinstance(value, str) and _needs_json_decode(unwrapped):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def generate_func_code(model_fields: dict[str, FieldInfo]) -> str:
    """Generate dynamic function code for FastAPI route handler.

    Args:
        model_fields: Model fields from Pydantic model

    Returns:
        Generated function code as string
    """
    required_params: list[str] = []
    optional_params: list[str] = []
    kwargs = []
    needs_query = False
    for field_name, field_info in model_fields.items():
        # The model calls a parameter `schema` `schema_`, with the real name as alias.
        name = field_info.alias or field_name
        if not name.isidentifier() or keyword.iskeyword(name):
            name = to_identifier(field_name)
        kwargs.append(f"{str_literal(field_name)}: {name}")
        # Only builtins resolve in the handler's namespace (enums, models: Any)
        annotation = _unwrap_optional(field_info.annotation)
        if _is_list_annotation(annotation):
            needs_query = True
            if field_info.is_required():
                required_params.append(f"{name}: Annotated[list[Any], Query()]")
            else:
                optional_params.append(f"{name}: Annotated[list[Any] | None, Query()] = None")
        else:
            type_name = _BUILTIN_TYPES.get(annotation, "Any")
            if field_info.is_required():
                required_params.append(f"{name}: {type_name}")
            else:
                optional_params.append(f"{name}: {type_name} = None")

    # Required params precede optional params so the signature is always valid Python
    param_str = ", ".join([*required_params, *optional_params])
    imports = "from typing import Annotated\nfrom fastapi import Query\n\n" if needs_query else ""
    return f"""
{imports}async def dynamic_handler({param_str}) -> dict[str, Any]:
    kwargs = {{{", ".join(kwargs)}}}
    return await route_handler(**kwargs)
"""


def _invoke_tool(tool_callable: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
    """Call `tool_callable`, passing positional-only arguments by position."""
    kw_args = dict(kwargs)
    try:
        params = get_signature(tool_callable).parameters.values()
    except TypeError, ValueError:
        params = ()
    pos_args = [
        kw_args.pop(param.name)
        for param in params
        if param.kind is inspect.Parameter.POSITIONAL_ONLY and param.name in kw_args
    ]
    return tool_callable(*pos_args, **kw_args)


def create_route_handler(
    tool_callable: Callable[..., Any], param_cls: type | None
) -> Callable[..., Awaitable[dict[str, Any]]]:
    """Create FastAPI route handler for a tool.

    Args:
        tool_callable: The tool function to execute
        param_cls: Pydantic model for parameter validation

    Returns:
        Async route handler function
    """

    async def route_handler(*args: Any, **kwargs: Any) -> dict[str, Any]:
        """Route handler for the tool."""
        from fastapi import HTTPException

        if param_cls:
            model_fields = getattr(param_cls, "model_fields", {})
            filtered = {
                k: _decode_query_value(v, model_fields[k].annotation) if k in model_fields else v
                for k, v in kwargs.items()
                if not (v is None and k in model_fields and not model_fields[k].is_required())
            }
            try:
                if issubclass(param_cls, BaseModel):
                    params_instance = param_cls.model_validate(filtered, by_name=True)
                else:
                    params_instance = param_cls(**filtered)
            except ValidationError as e:
                errors = e.errors(include_url=False, include_context=False)
                raise HTTPException(status_code=422, detail=errors) from e
            dct = params_instance.model_dump()  # Convert to dict and remove None values
            clean_params = {k: v for k, v in dct.items() if v is not None}
            result = await _execute_tool_function(tool_callable, **clean_params)
        else:
            result = await _execute_tool_function(tool_callable)
        return {"result": result}

    return route_handler


async def _execute_tool_function(tool_callable: Callable[..., Any], **kwargs: Any) -> Any:
    """Execute a tool function with the given parameters.

    Args:
        tool_callable: Tool function to execute
        **kwargs: Tool parameters

    Returns:
        Tool execution result
    """
    from fastapi import HTTPException

    try:
        if determine_function_type(tool_callable) == "async":
            result = await _invoke_tool(tool_callable, kwargs)
        else:
            # Run synchronous function in thread pool to avoid blocking
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(None, _invoke_tool, tool_callable, kwargs)
            if inspect.isawaitable(result):
                result = await result
    except HTTPException:
        raise
    except Exception as e:
        name = get_object_name(tool_callable, "unknown")
        raise HTTPException(status_code=500, detail=f"Error executing {name}: {e!s}") from e
    else:
        return result


if __name__ == "__main__":
    from schemez import create_schema

    def greet(name: str, greeting: str = "Hello") -> str:
        """Greet someone."""
        return f"{greeting}, {name}!"

    # Create a schema and demonstrate helper functions
    parameters_schema = create_schema(greet).parameters
    param_cls = create_param_model(dict(parameters_schema))
    print(f"Generated parameter model: {param_cls}")

    if param_cls:
        print(f"Model fields: {param_cls.model_fields}")
        func_code = generate_func_code(param_cls.model_fields)
        print(f"Generated function code:\n{func_code}")

    handler = create_route_handler(greet, param_cls)
    print(f"Generated route handler: {handler}")
