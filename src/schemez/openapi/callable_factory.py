"""Factory for creating typed callables from OpenAPI operations."""

from datetime import date, datetime
import inspect
import keyword
import re
from typing import TYPE_CHECKING, Any, Literal, Union
from urllib.parse import quote
from uuid import UUID

from pydantic_core import to_jsonable_python

from schemez.functionschema import FunctionSchema
from schemez.introspection import get_signature
from schemez.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


logger = get_logger(__name__)

FORMAT_MAP: dict[str, type] = {
    "date": date,
    "date-time": datetime,
    "uuid": UUID,
    "email": str,
    "uri": str,
    "hostname": str,
    "ipv4": str,
    "ipv6": str,
    "byte": bytes,
    "binary": bytes,
    "password": str,
}

_DOT_SEGMENT = re.compile(r"(?<![^/])\.\.?(?![^/])")
"""A `.` or `..` as whole segment of a path, which HTTP clients and servers resolve."""

_EXTRA_REQUEST_ARGS = ("headers", "cookies")


def _format_path_scalar(value: Any) -> str:
    """Format a JSON-serializable scalar for an OpenAPI path segment."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _format_path_value(value: Any) -> str:
    """Serialize and URL-encode a parameter value for an OpenAPI path segment."""
    jsonable = to_jsonable_python(value, bytes_mode="base64")
    if isinstance(jsonable, list):
        return ",".join(quote(_format_path_scalar(item), safe="") for item in jsonable)
    if isinstance(jsonable, dict):
        pairs = [
            f"{quote(str(k), safe='')},{quote(_format_path_scalar(v), safe='')}"
            for k, v in jsonable.items()
        ]
        return ",".join(pairs)
    return quote(_format_path_scalar(jsonable), safe="")


def _accepted_request_args(handler: Callable[..., Any]) -> set[str]:
    """Which of the optional `headers` / `cookies` arguments a request handler takes."""
    try:
        params = get_signature(handler).parameters.values()
    except TypeError, ValueError:  # no signature to inspect: assume the full interface
        return set(_EXTRA_REQUEST_ARGS)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return set(_EXTRA_REQUEST_ARGS)
    names = {p.name for p in params if p.kind is not inspect.Parameter.POSITIONAL_ONLY}
    return names.intersection(_EXTRA_REQUEST_ARGS)


class OpenAPICallableFactory:
    """Generates typed callables from OpenAPI operations."""

    def __init__(
        self,
        schemas: dict[str, dict[str, Any]],
        request_handler: Callable[..., Awaitable[dict[str, Any]]],
    ) -> None:
        """Initialize the factory.

        Args:
            schemas: Resolved component schemas from spec
            request_handler: Async callable performing HTTP requests, called with keyword
                arguments `method`, `path`, `params` (query) and `body` (JSON body or None),
                returning the response JSON. If it also takes `headers` / `cookies` (or
                `**kwargs`), `in: header` / `in: cookie` parameters are passed as dicts
                there (only when the call has any); handlers without them still work, those
                parameters are then dropped with a warning.
        """
        self._schemas = schemas
        self._request_handler = request_handler
        self._handler_extras = _accepted_request_args(request_handler)

    def resolve_schema_ref(self, schema: dict[str, Any]) -> dict[str, Any]:
        """Resolve $ref to actual schema."""
        if (
            (ref := schema.get("$ref"))
            and isinstance(ref, str)
            and ref.startswith("#/components/schemas/")
        ):
            name = ref.split("/")[-1]
            return self._schemas.get(name, schema)
        return schema

    def get_type_for_schema(  # noqa: PLR0911
        self,
        schema: dict[str, Any],
        _seen: frozenset[int | str] = frozenset(),
    ) -> type | Any:
        """Convert OpenAPI schema to Python type."""
        ref = schema.get("$ref")
        if isinstance(ref, str):
            if ref in _seen:
                return Any
            resolved = self.resolve_schema_ref(schema)
            if resolved is not schema:
                return self.get_type_for_schema(resolved, _seen | {ref, id(resolved)})
            logger.debug("Unresolved $ref in schema, using Any: %s", ref)
            return Any

        schema_id = id(schema)
        if schema_id in _seen:
            return Any
        seen = _seen | {schema_id}

        match schema.get("type"):
            case "string":
                if enum := schema.get("enum"):
                    return Literal[tuple(enum)]
                if fmt := schema.get("format"):
                    return FORMAT_MAP.get(fmt, str)
                return str

            case "integer":
                return int

            case "number":
                return float

            case "boolean":
                return bool

            case "array":
                if isinstance(items := schema.get("items"), dict):
                    item_type = self.get_type_for_schema(items, seen)
                    return list[item_type]
                return list[Any]

            case "object":
                # `additionalProperties: true` is a bool, not a schema
                if isinstance(additional_props := schema.get("additionalProperties"), dict):
                    value_type = self.get_type_for_schema(additional_props, seen)
                    type DictType = dict[str, value_type]
                    return DictType
                return dict[str, Any]

            case "null":
                return type(None)

            case None if "oneOf" in schema:
                types = [
                    self.get_type_for_schema(s, seen)
                    for s in schema["oneOf"]
                    if isinstance(s, dict)
                ]
                return Union[tuple(types)] if types else Any  # noqa: UP007

            case None if "anyOf" in schema:
                types = [
                    self.get_type_for_schema(s, seen)
                    for s in schema["anyOf"]
                    if isinstance(s, dict)
                ]
                return Union[tuple(types)] if types else Any  # noqa: UP007

            case None if "allOf" in schema:
                return dict[str, Any]

            case _:
                return Any

    def get_type_description(  # noqa: PLR0911
        self,
        schema: dict[str, Any],
        _seen: frozenset[int | str] = frozenset(),
    ) -> str:
        """Get human-readable type description for docstrings."""
        ref = schema.get("$ref")
        if isinstance(ref, str):
            if ref in _seen:
                return ref.rsplit("/", 1)[-1] or "any"
            resolved = self.resolve_schema_ref(schema)
            if resolved is not schema:
                return self.get_type_description(resolved, _seen | {ref, id(resolved)})
            return "any"

        schema_id = id(schema)
        if schema_id in _seen:
            return "any"
        seen = _seen | {schema_id}

        match schema.get("type"):
            case "string":
                if enum := schema.get("enum"):
                    return f"one of: {', '.join(repr(e) for e in enum)}"
                if fmt := schema.get("format"):
                    return f"string ({fmt})"
                return "string"

            case "array":
                if isinstance(items := schema.get("items"), dict):
                    item_type = self.get_type_description(items, seen)
                    return f"array of {item_type}"
                return "array"

            case "object":
                if isinstance(properties := schema.get("properties"), dict) and properties:
                    prop_types = [
                        f"{k}: {self.get_type_description(v, seen)}"
                        for k, v in properties.items()
                        if isinstance(v, dict)
                    ]
                    return f"object with {', '.join(prop_types)}"
                return "object"

            case t:
                return str(t) if t else "any"

    def create_schema(self, operation_id: str, config: dict[str, Any]) -> FunctionSchema:
        """Create a `FunctionSchema` for an OpenAPI operation."""
        properties: dict[str, Any] = {}
        required: list[str] = []
        for param in config.get("parameters", []):
            name = param["name"]
            schema = dict(param.get("schema") or {})
            if "description" not in schema and (desc := param.get("description")):
                schema["description"] = desc
            properties[name] = schema
            if param.get("required"):
                required.append(name)

        param_dict: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            param_dict["required"] = required
        if self._schemas:
            param_dict["components"] = {"schemas": self._schemas}
        return FunctionSchema.from_dict({
            "name": operation_id,
            "description": config.get("description") or None,
            "parameters": param_dict,
        })

    def create_docstring(self, config: dict[str, Any]) -> str:
        """Generate docstring from operation config."""
        lines: list[str] = []
        if description := config.get("description"):
            lines.append(description)
            lines.append("")

        if parameters := config.get("parameters"):
            lines.append("Args:")
            for param in parameters:
                schema = param.get("schema", {})
                description = schema.get("description", "No description")
                desc = param.get("description", description)
                required = " (required)" if param.get("required") else ""
                type_str = self.get_type_description(schema)
                lines.append(f"    {param['name']}: {desc}{required} ({type_str})")

        if responses := config.get("responses"):
            lines.append("")
            lines.append("Returns:")
            # YAML reads an unquoted `200:` as an int
            resps = [r for code, r in responses.items() if str(code).startswith("2")]
            lines.extend(f"    {r.get('description', '')}" for r in resps)

        return "\n".join(lines)

    def create_callable(
        self,
        operation_id: str,
        config: dict[str, Any],
    ) -> Callable[..., Awaitable[dict[str, Any]]]:
        """Create a typed async callable for an operation."""
        annotations: dict[str, Any] = {}
        required_params: set[str] = set()
        param_defaults: dict[str, Any] = {}

        sig_params: list[inspect.Parameter] = []
        seen_sig_names: set[str] = set()
        valid_sig = True
        for param in config.get("parameters", []):
            name = param["name"]
            schema = param.get("schema", {})

            param_type = self.get_type_for_schema(schema)
            is_required = param.get("required", False)
            annotations[name] = param_type if is_required else param_type | None

            if is_required:
                required_params.add(name)

            if "default" in schema:
                param_defaults[name] = schema["default"]

            if name.isidentifier() and not keyword.iskeyword(name) and name not in seen_sig_names:
                seen_sig_names.add(name)
                default = inspect.Parameter.empty if is_required else schema.get("default", None)
                sig_params.append(
                    inspect.Parameter(
                        name=name,
                        kind=inspect.Parameter.KEYWORD_ONLY,
                        default=default,
                        annotation=annotations[name],
                    )
                )
            else:
                valid_sig = False

        parameters = config.get("parameters", [])
        path_template = config["path"]
        method = config["method"]
        request_handler = self._request_handler
        handler_extras = self._handler_extras

        async def operation_method(**kwargs: Any) -> dict[str, Any]:
            """Dynamic method for API operation."""
            # `None` means "not given": never send it (no `?limit=None`)
            kwargs = {k: v for k, v in kwargs.items() if v is not None}
            missing = required_params - set(kwargs)
            if missing:
                msg = f"Missing required parameters: {', '.join(sorted(missing))}"
                raise ValueError(msg)

            path = path_template
            request_params: dict[str, Any] = {}
            request_body: dict[str, Any] = {}
            raw_body: Any = None
            has_raw_body = False
            extras: dict[str, dict[str, Any]] = {"headers": {}, "cookies": {}}

            for param in parameters:
                name = param["name"]
                if name not in kwargs and name in param_defaults:
                    kwargs[name] = param_defaults[name]

                if name in kwargs:
                    raw_val = kwargs[name]
                    match param["in"]:
                        case "path":
                            # Encoded: a value must not add path segments or a query
                            path = path.replace(f"{{{name}}}", _format_path_value(raw_val))
                        case "query":
                            request_params[name] = to_jsonable_python(raw_val, bytes_mode="base64")
                        case "body":
                            serialized = to_jsonable_python(raw_val, bytes_mode="base64")
                            if param.get("raw_body"):
                                raw_body = serialized
                                has_raw_body = True
                            else:
                                request_body[name] = serialized
                        case "header":
                            extras["headers"][name] = to_jsonable_python(
                                raw_val, bytes_mode="base64"
                            )
                        case "cookie":
                            extras["cookies"][name] = to_jsonable_python(
                                raw_val, bytes_mode="base64"
                            )

            # `quote` leaves dots as they are: a `..` would lead to another path
            path = _DOT_SEGMENT.sub(lambda match: match[0].replace(".", "%2E"), path)
            extra_args: dict[str, Any] = {}
            for arg, values in extras.items():
                if not values:
                    continue
                if arg in handler_extras:
                    extra_args[arg] = values
                else:
                    logger.warning(
                        "Request handler takes no %r argument, dropping %s for %s",
                        arg,
                        sorted(values),
                        operation_id,
                    )
            body: Any = raw_body if has_raw_body else (request_body if request_body else None)
            return await request_handler(
                method=method,
                path=path,
                params=request_params,
                body=body,
                **extra_args,
            )

        operation_method.__name__ = operation_id
        operation_method.__doc__ = self.create_docstring(config)
        operation_method.__annotations__ = {**annotations, "return": dict[str, Any]}
        if valid_sig:
            operation_method.__signature__ = inspect.Signature(  # ty: ignore[missing-attribute]
                parameters=sig_params,
                return_annotation=dict[str, Any],
            )

        return operation_method
