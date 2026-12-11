import inspect
from typing import Any, Literal, NotRequired, TypedDict, cast


class PropertyBase(TypedDict, total=False):
    """Base schema property with common fields."""

    description: str
    format: str
    default: Any


class SimpleProperty(PropertyBase):
    """Schema property for primitive types."""

    type: Literal["string", "number", "integer", "boolean"]
    enum: NotRequired[list[Any]]


class ArrayProperty(PropertyBase):
    """Schema property for array types."""

    type: Literal["array"]
    items: Property


class ObjectProperty(PropertyBase):
    """Schema property for nested object types."""

    type: Literal["object"]
    properties: NotRequired[dict[str, Property]]
    required: NotRequired[list[str]]
    additionalProperties: NotRequired[bool]


Property = ArrayProperty | ObjectProperty | SimpleProperty


ToolParameters = TypedDict(
    "ToolParameters",
    {
        "type": Literal["object"],
        "properties": dict[str, Any],
        "required": NotRequired[list[str]],
        # Definitions of recursive types, referenced as `#/$defs/<name>`.
        "$defs": NotRequired[dict[str, Any]],
    },
)
"""Schema for tool parameters (JSON Schema object type)."""


class OpenAIFunctionDefinition(TypedDict):
    """Schema for the function definition part of an OpenAI tool.

    This represents the inner "function" object that contains the actual
    function metadata and parameters.
    """

    name: str
    description: str
    parameters: ToolParameters


class OpenAIFunctionTool(TypedDict):
    """Complete OpenAI tool definition for function calling.

    This represents the top-level tool object that wraps a function definition
    and identifies it as a function tool type.
    """

    type: Literal["function"]
    function: OpenAIFunctionDefinition


def _create_simple_property(
    type_str: Literal["string", "number", "integer", "boolean"],
    description: str | None = None,
    enum_values: list[Any] | None = None,
    default: Any = None,
    fmt: str | None = None,
) -> SimpleProperty:
    """Create a simple property."""
    prop: SimpleProperty = {"type": type_str}
    if description is not None:
        prop["description"] = description
    if enum_values is not None:
        prop["enum"] = enum_values
    if default is not inspect.Parameter.empty and default is not None:
        prop["default"] = default
    if fmt is not None:
        prop["format"] = fmt
    return prop


def _create_array_property(
    items: Property,
    description: str | None = None,
) -> ArrayProperty:
    """Create an array property."""
    prop: ArrayProperty = {
        "type": "array",
        "items": items,
    }
    if description is not None:
        prop["description"] = description
    return prop


def _create_object_property(
    description: str | None = None,
    properties: dict[str, Property] | None = None,
    required: list[str] | None = None,
    additional_properties: bool | None = None,
) -> ObjectProperty:
    """Create an object property.

    Args:
        description: Optional property description
        properties: Optional dict of property definitions
        required: Optional list of required property names
        additional_properties: Whether to allow additional properties

    Returns:
        Object property definition
    """
    prop: ObjectProperty = {"type": "object"}
    if description is not None:
        prop["description"] = description
    if properties is not None:
        prop["properties"] = properties
    if required is not None:
        prop["required"] = required
    if additional_properties is not None:
        prop["additionalProperties"] = additional_properties
    return prop


def clean_property(
    prop: dict[str, Any],
    description: str | None = None,
) -> Property:
    """Convert complex schema properties to simple OpenAI-compatible types.

    Args:
        prop: Complex property definition
        description: Optional property description

    Returns:
        Simplified Property compatible with OpenAI
    """
    description = description or prop.get("description")
    if isinstance(prop.get("type"), list):  # {"type": ["string", "null"]}
        members = [{**prop, "type": t} for t in prop["type"]]
        rest = {k: v for k, v in prop.items() if k != "type"}
        return clean_property({**rest, "anyOf": members}, description)
    if "anyOf" in prop or "oneOf" in prop:
        subschemas = [s for s in prop.get("anyOf", prop.get("oneOf", [])) if isinstance(s, dict)]
        members = [s for s in subschemas if s.get("type") != "null"]
        nullable = len(members) < len(subschemas)
        default = None if nullable else prop.get("default")
        if not members:
            return _create_simple_property("string", description=description)
        cleaned = [clean_property(m) for m in members]
        if len(cleaned) == 1:  # `X | None`: X, the default None makes it optional
            result = cleaned[0]
        else:
            unique: list[Property] = []
            for c in cleaned:
                if c not in unique:
                    unique.append(c)
            result = unique[0] if len(unique) == 1 else cast(Property, {"anyOf": unique})
        if description is not None:
            result["description"] = description
        if default is not None:
            result["default"] = default
        else:
            result.pop("default", None)
        return result

    if prop.get("type") == "array":
        items = prop.get("items", {"type": "string"})
        if isinstance(items, dict):
            items = clean_property(items)
        return _create_array_property(
            items=items,
            description=description or prop.get("description"),
        )

    if prop.get("type") == "object":
        sub_props = prop.get("properties", {})
        cleaned_props = {name: clean_property(p) for name, p in sub_props.items()}
        return _create_object_property(
            description=description or prop.get("description"),
            properties=cleaned_props,
            required=prop.get("required"),
        )

    type_str = prop.get("type", "string")
    if type_str not in {"string", "number", "integer", "boolean"}:
        type_str = "string"

    return _create_simple_property(
        type_str=type_str,
        description=description or prop.get("description"),
        enum_values=prop.get("enum"),
        default=prop.get("default"),
        fmt=prop.get("format"),
    )
