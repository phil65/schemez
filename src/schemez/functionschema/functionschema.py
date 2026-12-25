"""Module for creating OpenAI function schemas from Python functions."""

from collections.abc import (
    Callable,  # noqa: TC003
    Sequence,  # noqa: F401
)
import functools
import inspect
import operator
import typing
from typing import Annotated, Any, Literal, cast, get_args

import pydantic
from pydantic.fields import FieldInfo
from pydantic.json_schema import GenerateJsonSchema
from pydantic_core import PydanticUndefined

from schemez import log
from schemez.docstrings import get_docstring_info
from schemez.functionschema.helpers import (
    determine_function_type,
    pydantic_model_to_signature,
    resolve_type_annotation,
    types_match,
)
from schemez.functionschema.typedefs import (
    OpenAIFunctionDefinition,
    OpenAIFunctionTool,
    SchemaRefs,
    ToolParameters,
    clean_properties,
)
from schemez.helpers import get_object_name, jsonschema_to_code, to_class_name, unique_name
from schemez.introspection import get_docstring, get_resolved_hints, get_signature


if typing.TYPE_CHECKING:
    from collections.abc import Mapping


logger = log.get_logger(__name__)

TYPE_MAP = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list[Any],
    "object": dict[str, Any],
}


SchemaType = Literal["jsonschema", "openai", "simple"]


def _schema_to_python_type(details: dict[str, Any]) -> Any:  # noqa: PLR0911
    """Python type of a property schema (`enum`, `const`, `anyOf`, `type`; `Any` otherwise)."""
    if "enum" in details:
        return Literal[tuple(details["enum"])]
    if "const" in details:
        return Literal[details["const"]]
    if "anyOf" in details or "oneOf" in details:
        subschemas = details.get("anyOf", details.get("oneOf", []))
        members = [_schema_to_python_type(sub) for sub in subschemas]
        return functools.reduce(operator.or_, members) if members else Any
    type_ = details.get("type", "")
    if isinstance(type_, list):  # {"type": ["string", "null"]}
        return _schema_to_python_type({"anyOf": [{"type": t} for t in type_]})
    if type_ == "null":
        return type(None)
    if type_ == "array" and isinstance(items := details.get("items"), dict):
        return list[_schema_to_python_type(items)]
    return TYPE_MAP.get(type_, Any)


class FunctionSchema(pydantic.BaseModel):
    """Schema representing an OpenAI function definition and metadata.

    This class encapsulates all the necessary information to describe a function to the
    OpenAI API, including its name, description, parameters, return type, and execution
    characteristics. It follows the OpenAI function calling format while adding
    additional metadata useful for Python function handling.
    """

    name: str
    """The name of the function as it will be presented to the OpenAI API."""

    description: str | None = None
    """Optional description of what the function does."""

    parameters: ToolParameters = pydantic.Field(
        default_factory=lambda: ToolParameters(type="object", properties={}, required=[]),
    )
    """JSON Schema object describing the function's parameters."""

    required: list[str] = pydantic.Field(default_factory=list)
    """List of parameter names that are required (do not have default values)."""

    returns: dict[str, Any] = pydantic.Field(
        default_factory=lambda: {"type": "object"},
    )
    """JSON Schema object describing the function's return type."""

    model_config = pydantic.ConfigDict(frozen=True)

    def create_parameter_model(self) -> type[pydantic.BaseModel]:
        """Create a Pydantic model from the schema parameters."""
        fields: dict[str, Any] = {}
        properties = self.parameters.get("properties", {})
        required = self.parameters.get("required", self.required)

        for name, details in properties.items():
            if name.startswith("_"):  # TODO: kwarg for renaming instead perhaps?
                logger.debug("Skipping parameter %s due to leading underscore", name)
                continue
            param_type = _schema_to_python_type(details)

            # Handle optional types (if there's a default of None)
            default_value = details.get("default")
            if default_value is None and name not in required:
                param_type = param_type | None

            # Create a proper pydantic Field
            field = (
                param_type,
                pydantic.Field(default=... if name in required else default_value),
            )
            fields[name] = field

        return pydantic.create_model(f"{self.name}_params", **fields)

    def model_dump_openai(self) -> OpenAIFunctionTool:
        """Convert the schema to OpenAI's function calling format.

        Returns:
            A dictionary matching OpenAI's complete function tool definition format.
            {"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}
        """
        parameters: ToolParameters = {
            "type": "object",
            "properties": self.parameters["properties"],
            "required": self.required,
        }
        if "$defs" in self.parameters:
            parameters["$defs"] = self.parameters["$defs"]

        # First create the function definition
        function_def = OpenAIFunctionDefinition(
            name=self.name,
            description=self.description or "",
            parameters=parameters,
        )

        return OpenAIFunctionTool(type="function", function=function_def)

    def to_python_signature(self) -> inspect.Signature:
        """Convert the schema back to a Python function signature.

        This method creates a Python function signature from the OpenAI schema,
        mapping JSON schema types back to their Python equivalents.
        """
        model = self.create_parameter_model()
        # No return schema (e.g. an MCP tool without an output schema): anything.
        param_type = TYPE_MAP.get(self.returns.get("type"), Any)
        return pydantic_model_to_signature(model, param_type)

    def to_return_model_code(self, class_name: str | None = None) -> str:
        """Generate Pydantic code for the return type: a class, or a `type` alias.

        Args:
            class_name: Name for the class or alias (default: `GetUserResponse` for `get_user`)

        Returns:
            Generated Python code string
        """
        name = class_name or f"{to_class_name(self.name)}Response"
        return jsonschema_to_code(self.returns, name)

    def to_parameter_model_code(self, class_name: str | None = None) -> str:
        """Generate Pydantic model code for the parameters.

        Args:
            class_name: Name for the generated class (default: `GetUserParams` for `get_user`)

        Returns:
            Generated Python code string
        """
        name = class_name or f"{to_class_name(self.name)}Params"
        return jsonschema_to_code(self.parameters, name)

    def get_annotations(self, return_type: Any = str) -> dict[str, type[Any]]:
        """Get a dictionary of parameter names to their Python types.

        This can be used directly for __annotations__ assignment.

        Returns:
            Dictionary mapping parameter names to their Python types.
        """
        model = self.create_parameter_model()
        annotations: dict[str, Any] = {}
        for name, field in model.model_fields.items():
            annotations[name] = field.annotation
        annotations["return"] = return_type
        return annotations

    @classmethod
    def from_dict(
        cls,
        schema: Mapping[str, Any],
        output_schema: dict[str, Any] | None = None,
    ) -> FunctionSchema:
        """Create a FunctionSchema from a raw schema dictionary.

        Args:
            schema: OpenAI function schema dictionary (also an ``OpenAIFunctionTool``
                or ``OpenAIFunctionDefinition``).
                Can be either a direct function definition or a tool wrapper.
            output_schema: Optional dictionary specifying the return type.
                If not provided, an object type will be set.

        Raises:
            ValueError: If schema format is invalid or missing required fields
        """
        # Handle tool wrapper format
        if "type" in schema and schema["type"] == "function":
            if "function" not in schema:
                msg = 'Tool with type "function" must have a "function" field'
                raise ValueError(msg)
            schema = schema["function"]
        elif "type" in schema and schema.get("type") != "function":
            msg = f"Unknown tool type: {schema.get('type')}"
            raise ValueError(msg)

        # Get function name
        name = schema.get("name", schema.get("function", {}).get("name"))
        if not name:
            msg = 'Schema must have a "name" field'
            raise ValueError(msg)

        # Extract parameters
        param_dict = schema.get("parameters", {"type": "object", "properties": {}})
        if not isinstance(param_dict, dict):
            msg = "Schema parameters must be a dictionary"
            raise ValueError(msg)  # noqa: TRY004

        # Clean up properties that have advanced JSON Schema features
        properties = param_dict.get("properties", {})
        refs = SchemaRefs(param_dict)
        cleaned_props = clean_properties(properties, refs)
        required = param_dict.get("required", [])
        if not isinstance(required, list):
            msg = "Schema required field must be a list"
            raise ValueError(msg)  # noqa: TRY004
        parameters: ToolParameters = {"type": "object", "properties": cleaned_props}
        if required:
            parameters["required"] = required
        if refs.defs:  # recursive and large shared types
            parameters["$defs"] = refs.defs
        return cls(
            name=name,
            description=schema.get("description"),
            parameters=parameters,
            required=required,
            returns=output_schema or {"type": "object"},
        )


def create_schema(
    func: Callable[..., Any],
    name_override: str | None = None,
    description_override: str | None = None,
    exclude_types: list[type] | None = None,
    mode: SchemaType = "simple",
) -> FunctionSchema:
    """Create an OpenAI function schema from a Python function.

    If an iterator is passed, the schema return type is a list of the iterator's
    element type.
    Variable arguments (*args) and keyword arguments (**kwargs) are not
    supported in OpenAI function schemas and will be ignored with a warning.

    Args:
        func: Function to create schema for
        name_override: Optional name override (otherwise the function name)
        description_override: Optional description override
                              (otherwise the function docstring)
        exclude_types: Types to exclude from parameters (e.g., context types)
        mode: Schema generation mode
              - simple" (default) uses custom simple implementation,
              - "openai" for OpenAI function calling via Pydantic,
              - "jsonschema" for standard JSON schema via Pydantic
    """
    exclude_types = exclude_types or []
    if mode == "simple":
        return _create_schema_simple(func, name_override, description_override, exclude_types)
    return _create_schema_pydantic(
        func,
        name_override,
        description_override,
        exclude_types,
        use_openai_format=mode == "openai",
    )


def _first_paragraph(text: str) -> str | None:
    """Return the first paragraph of a docstring summary with wrapped lines joined."""
    if not text or not text.strip():
        return None
    first = text.strip().split("\n\n", 1)[0]
    joined = " ".join(line.strip() for line in first.splitlines() if line.strip())
    return joined or None


def _schema_proxy(
    func: Callable[..., Any],
    signature: inspect.Signature,
    hints: dict[str, Any],
) -> Callable[..., Any]:
    """Stand-in for `func` that carries a given signature and evaluated type hints.

    Used to feed pydantic-ai a callable whose signature lacks excluded parameters or
    whose annotations can't be evaluated as written (`TYPE_CHECKING`-only names),
    without mutating the user's callable.
    """

    def proxy(*args: Any, **kwargs: Any) -> Any:
        return func(*args, **kwargs)

    proxy.__name__ = get_object_name(func, "unknown")
    proxy.__qualname__ = getattr(func, "__qualname__", proxy.__name__)
    proxy.__module__ = getattr(func, "__module__", None) or __name__
    proxy.__doc__ = get_docstring(func)
    proxy.__signature__ = signature  # ty: ignore[missing-attribute]
    proxy.__annotations__ = hints
    return proxy


def _annotations_evaluate(func: Callable[..., Any]) -> bool:
    try:
        inspect.signature(func)
    except ValueError:
        return True  # no signature at all, not an annotation problem
    except Exception:  # noqa: BLE001
        return False
    return True


def _create_schema_pydantic(
    func: Callable[..., Any],
    name_override: str | None,
    description_override: str | None,
    exclude_types: list[type],
    use_openai_format: bool,
) -> FunctionSchema:
    """Create schema using Pydantic's internal schema generation."""
    from pydantic._internal import _decorators, _generate_schema, _typing_extra
    from pydantic._internal._config import ConfigWrapper
    from pydantic_core import core_schema

    # Try to use pydantic-ai's OpenAI-compatible generator if available
    schema_generator_cls: type[GenerateJsonSchema]
    if use_openai_format:
        from pydantic_ai.tools import GenerateToolJsonSchema

        schema_generator_cls = GenerateToolJsonSchema
    else:
        schema_generator_cls = GenerateJsonSchema
    name = get_object_name(func, "unknown")
    config = pydantic.ConfigDict(title=name)
    config_wrapper = ConfigWrapper(config)
    gen_schema = _generate_schema.GenerateSchema(config_wrapper)

    try:
        sig = get_signature(func)
    except ValueError:
        sig = inspect.signature(lambda: None)

    evaluable = _annotations_evaluate(func)
    is_plain_callable = inspect.isfunction(func) or inspect.ismethod(func)
    if evaluable and is_plain_callable:
        type_hints = _typing_extra.get_function_type_hints(func)
    else:  # TYPE_CHECKING-only names, partials, BoundFunction or callable objects
        type_hints = get_resolved_hints(func, include_extras=True)
    main_desc, param_docs = get_docstring_info(func, sig)
    try:
        from pydantic_ai._function_schema import function_schema

        schema_func = func
        filtered_params = [
            param
            for param in sig.parameters.values()
            if not any(
                types_match(
                    Any
                    if param.annotation is sig.empty
                    else type_hints.get(param.name, param.annotation),
                    exclude_type,
                )
                for exclude_type in exclude_types
            )
        ]
        # Avoid pydantic-ai's single_arg_name unwrapping (which flattens a single model
        # parameter into top-level fields and raises on RootModel of non-objects).
        non_var_params = [
            p
            for p in filtered_params
            if p.kind not in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
        ]
        sentinel: str | None = None
        if len(non_var_params) == 1:
            sentinel = unique_name("_schemez_sentinel", [p.name for p in filtered_params])
            filtered_params = [
                *filtered_params,
                inspect.Parameter(
                    sentinel,
                    inspect.Parameter.KEYWORD_ONLY,
                    default=None,
                    annotation=None,
                ),
            ]
        if (
            not evaluable
            or not is_plain_callable
            or sentinel is not None
            or len(filtered_params) != len(sig.parameters)
        ):
            # pydantic-ai reads signature and hints itself: hand it a stand-in
            proxy_hints = {
                p.name: type_hints.get(p.name, p.annotation)
                for p in filtered_params
                if p.name in type_hints or p.annotation is not sig.empty
            }
            if sentinel is not None:
                proxy_hints[sentinel] = None
            if "return" in type_hints:
                proxy_hints["return"] = type_hints["return"]
            new_sig = sig.replace(parameters=filtered_params)
            schema_func = _schema_proxy(func, new_sig, proxy_hints)
        pydantic_ai_schema = function_schema(schema_func, schema_generator_cls)
        # Convert to our format - now we can use the rich JSON schema directly
        json_schema = dict(pydantic_ai_schema.json_schema)
        props = dict(json_schema.get("properties", {}))
        if sentinel is not None:
            props.pop(sentinel, None)
        for param_name, prop in props.items():
            if isinstance(prop, dict) and "description" not in prop and param_name in param_docs:
                props[param_name] = {**prop, "description": param_docs[param_name]}
        # Create ToolParameters directly from the rich JSON schema
        # Copy extra fields like $defs alongside the standard ones
        extra = {
            k: v for k, v in json_schema.items() if k not in {"type", "properties", "required"}
        }
        params: dict[str, Any] = {
            "type": "object",
            "properties": props,
            **extra,
        }
        required_fields = [r for r in json_schema.get("required", []) if r != sentinel]
        if required_fields:
            params["required"] = required_fields
        parameters = cast(ToolParameters, params)

    except ImportError:
        # Fallback to original approach if pydantic-ai not available
        param_descriptions = param_docs

        fields: dict[str, core_schema.TypedDictField] = {}
        fallback_required_fields: list[str] = []

        for name, param in sig.parameters.items():
            if name == "self" and param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
                continue

            if param.kind in {  # Skip *args and **kwargs
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            }:
                continue

            if param.annotation is sig.empty:
                annotation = Any
            else:
                annotation = type_hints.get(name, param.annotation)

            # Skip excluded types
            if any(types_match(annotation, t) for t in exclude_types):
                continue

            # Create field info
            required = param.default is inspect.Parameter.empty
            if required:
                field_info = FieldInfo.from_annotation(annotation)
                fallback_required_fields.append(name)
            else:
                field_info = FieldInfo.from_annotated_attribute(annotation, param.default)

            if name in param_descriptions and field_info.description is None:
                field_info.description = param_descriptions[name]
            fields[name] = gen_schema._generate_td_field_schema(
                name,
                field_info,
                _decorators.DecoratorInfos(),
                required=required,
            )

        # Create typed dict schema
        core_config = config_wrapper.core_config(None)
        core_config["extra_fields_behavior"] = "forbid"
        schema_dict = core_schema.typed_dict_schema(fields, config=core_config)
        try:  # Generate JSON schema - this may fail for complex types
            json_schema = schema_generator_cls().generate(schema_dict)
            # Extract parameters
            fallback_parameters: ToolParameters = {
                "type": "object",
                "properties": json_schema.get("properties", {}),
            }

            if fallback_required_fields:
                fallback_parameters["required"] = fallback_required_fields
            parameters = fallback_parameters
            required_fields = fallback_required_fields
        except Exception:  # noqa: BLE001
            # If JSON schema generation fails, fall back to original implementation
            return _create_schema_simple(func, name_override, description_override, exclude_types)

    # Handle return type
    function_type = determine_function_type(func)
    return_hint = type_hints.get("return", Any)

    if function_type in {"sync_generator", "async_generator"}:
        element_type = next(
            (t for t in get_args(return_hint) if t is not type(None)),
            Any,
        )
        returns_dct = {
            "type": "array",
            "items": resolve_type_annotation(element_type, is_parameter=False),
        }
    else:
        returns = resolve_type_annotation(return_hint, is_parameter=False)
        returns_dct = dict(returns)

    return FunctionSchema(
        name=name_override or get_object_name(func, "unknown") or "unknown",
        description=description_override or _first_paragraph(main_desc),
        parameters=parameters,
        required=required_fields,
        returns=returns_dct,
    )


def _create_schema_simple(
    func: Callable[..., Any],
    name_override: str | None,
    description_override: str | None,
    exclude_types: list[type],
) -> FunctionSchema:
    """Original schema creation implementation."""
    # Parse function signature and docstring
    sig = get_signature(func)
    main_desc, param_docs = get_docstring_info(func, sig)

    # Annotated metadata (Field descriptions, constraints) is kept;
    # unresolvable hints stay strings (schema `{}`)
    hints = get_resolved_hints(func, include_extras=True)

    parameters: ToolParameters = {"type": "object", "properties": {}}
    required: list[str] = []
    defs: dict[str, Any] = {}
    params = list(sig.parameters.items())
    skip_first = (
        inspect.isfunction(func)
        and not inspect.ismethod(func)
        and params
        and params[0][0] == "self"
    )

    for i, (name, param) in enumerate(sig.parameters.items()):
        # Skip the first parameter for bound methods
        if skip_first and i == 0:
            continue
        if param.kind in {
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        }:
            continue

        # Skip parameters with excluded types
        param_type = hints.get(name, Any)
        if any(types_match(param_type, exclude_type) for exclude_type in exclude_types):
            continue

        param_doc = param_docs.get(name)

        default = param.default
        is_required = default is inspect.Parameter.empty
        if isinstance(default, FieldInfo):  # `x: int = Field(3, description=...)`
            param_type = Annotated[param_type, default]
            is_required = default.is_required()
            has_value = default.default is not PydanticUndefined
            default = default.default if has_value else inspect.Parameter.empty
        parameters["properties"][name] = resolve_type_annotation(
            param_type,
            description=param_doc,
            default=default,
            is_parameter=True,
            defs=defs,
        )

        if is_required:
            required.append(name)

    if required:  # Add required fields to parameters if any exist
        parameters["required"] = required
    if defs:  # recursive types, referenced as #/$defs/<name>
        parameters["$defs"] = defs
    # Handle return type with is_parameter=False
    function_type = determine_function_type(func)
    return_hint = hints.get("return", Any)

    if function_type in {"sync_generator", "async_generator"}:
        element_type = next(
            (t for t in get_args(return_hint) if t is not type(None)),
            Any,
        )
        prop = resolve_type_annotation(element_type, is_parameter=False)
        returns_dct = {"type": "array", "items": prop}
    else:
        returns = resolve_type_annotation(return_hint, is_parameter=False)
        returns_dct = dict(returns)

    return FunctionSchema(
        name=name_override or get_object_name(func, "unknown") or "unknown",
        description=description_override or _first_paragraph(main_desc),
        parameters=parameters,
        required=required,
        returns=returns_dct,
    )


if __name__ == "__main__":

    def get_weather(
        location: str,
        unit: Literal["C", "F"] = "C",
        detailed: bool = False,
    ) -> dict[str, str | float]:
        """Get the weather for a location.

        Args:
            location: City or address to get weather for
            unit: Temperature unit (Celsius or Fahrenheit)
            detailed: Include extended forecast
        """
        return {"temp": 22.5, "conditions": "sunny"}

    schema = create_schema(get_weather)
    signature = schema.to_python_signature()
    print(signature)
