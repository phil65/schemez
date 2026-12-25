from collections import Counter
import functools
import inspect
import re
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict, cast

import referencing.exceptions

from schemez.helpers import unique_name
from schemez.jsonschema_utils import create_resolver, merge_schemas


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping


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
    additionalProperties: NotRequired[bool | Property]


Property = ArrayProperty | ObjectProperty | SimpleProperty


ToolParameters = TypedDict(
    "ToolParameters",
    {
        "type": Literal["object"],
        "properties": dict[str, Any],
        "required": NotRequired[list[str]],
        # Definitions of recursive and large shared types, referenced as `#/$defs/<name>`.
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
    type_str: Literal["string", "number", "integer", "boolean"] | None,
    description: str | None = None,
    enum_values: list[Any] | None = None,
    default: Any = None,
    fmt: str | None = None,
) -> SimpleProperty:
    """Create a simple property (without a type: any value)."""
    prop = cast(SimpleProperty, {} if type_str is None else {"type": type_str})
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
    additional_properties: bool | Property | None = None,
) -> ObjectProperty:
    """Create an object property.

    Args:
        description: Optional property description
        properties: Optional dict of property definitions
        required: Optional list of required property names
        additional_properties: Whether to allow additional properties, or their schema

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


MAX_COPIED_SIZE = 4_000
"""Characters up to which a definition used more than once is copied to every use."""


class SchemaRefs:
    """The `$ref` s of a schema, to replace them while its properties are cleaned.

    A reference becomes the cleaned schema it points to. Those to recursive types and to
    large ones with several uses stay (copies of definitions that use each other twice
    would double the size with every level), the cleaned definitions are in `defs`.
    """

    def __init__(self, schema: Mapping[str, Any]) -> None:
        self._schema = schema
        self.defs: dict[str, Any] = {}
        self._names: dict[int, str] = {}  # of those in `defs`, by id of the target
        self._active: set[int] = set()
        self._cleaned: dict[int, Property] = {}
        self._uses = Counter(_iter_refs(schema))

    @functools.cached_property
    def _resolver(self) -> Any:
        # Whatever dialect it names: only its references matter
        return create_resolver({k: v for k, v in self._schema.items() if k != "$schema"})

    def clean(self, ref: str) -> Property:
        """The cleaned target of a reference (`{}`, any value, if it can't be resolved)."""
        try:
            target = self._resolver.lookup(ref).contents
        except referencing.exceptions.Unresolvable:
            return cast(Property, {})
        if not isinstance(target, dict):
            return clean_property(target is not False)
        key = id(target)
        if key in self._active:
            self._set_name(key, ref)
        elif key not in self._cleaned:
            self._active.add(key)
            self._cleaned[key] = cleaned = clean_property(target, refs=self)
            self._active.remove(key)
            if self._uses[ref] > 1 and len(str(cleaned)) > MAX_COPIED_SIZE:
                self._set_name(key, ref)
            if key in self._names:
                self.defs[self._names[key]] = cleaned
        if key in self._names:
            return cast(Property, {"$ref": f"#/$defs/{self._names[key]}"})
        return self._cleaned[key]

    def _set_name(self, key: int, ref: str) -> None:
        if key not in self._names:
            name = re.sub(r"[^\w.-]", "", ref.rsplit("/", 1)[-1]) or "Model"
            self._names[key] = unique_name(name, self._names.values())


def _iter_refs(schema: Any) -> Iterator[str]:
    """Every `$ref` in a schema."""
    if isinstance(schema, dict):
        if isinstance(ref := schema.get("$ref"), str):
            yield ref
        schema = list(schema.values())
    if isinstance(schema, list):
        for item in schema:
            yield from _iter_refs(item)


def _type_of_values(values: list[Any]) -> str | None:
    """The JSON type of all the values, if they have a common one."""
    types = {type(value) for value in values}
    if types == {int, float}:
        return "number"
    names = {str: "string", bool: "boolean", int: "integer", float: "number"}
    return names.get(types.pop()) if len(types) == 1 else None


def _merge_cleaned(parts: list[Property]) -> Property:
    """The parts of an `allOf` as one property."""
    if len(parts) > 1 and any("$ref" in part for part in parts):  # its target is in `$defs`
        return cast(Property, {"allOf": parts})
    result = functools.reduce(merge_schemas, cast(list[dict[str, Any]], parts), {})
    for name, prop in result.get("properties", {}).items():
        if "allOf" in prop:  # in several parts
            result["properties"][name] = _merge_cleaned(prop["allOf"])
    return cast(Property, result)


def _clean_reference(prop: dict[str, Any], description: str | None, refs: SchemaRefs) -> Property:
    """Replace a `$ref` or `allOf` by the schema it stands for."""
    if "$ref" in prop:
        result = refs.clean(prop["$ref"]).copy()
    else:
        rest = {k: v for k, v in prop.items() if k not in {"allOf", "description", "default"}}
        parts = [rest, *(part for part in prop["allOf"] if isinstance(part, dict | bool))]
        cleaned = [clean_property(part, refs=refs) for part in parts]
        result = _merge_cleaned([part for part in cleaned if part != {}]).copy()
    if description is not None:
        result["description"] = description
    if prop.get("default") is not None and result.get("type") not in {"array", "object"}:
        cast(dict[str, Any], result)["default"] = prop["default"]
    return result


def clean_properties(properties: Mapping[str, Any], refs: SchemaRefs) -> dict[str, Property]:
    """Clean the properties of an object, without those that must not be given (`false`)."""
    return {k: clean_property(v, refs=refs) for k, v in properties.items() if v is not False}


def clean_property(  # noqa: PLR0911
    prop: dict[str, Any] | bool,
    description: str | None = None,
    refs: SchemaRefs | None = None,
) -> Property:
    """Convert complex schema properties to simple OpenAI-compatible types.

    Args:
        prop: Complex property definition, or `True` (any value) / `False` (no value)
        description: Optional property description
        refs: References of the schema with the property (default: those of `prop` itself)

    Returns:
        Simplified Property compatible with OpenAI
    """
    if isinstance(prop, bool):
        return cast(Property, {} if prop else {"not": {}})
    description = description or prop.get("description")
    refs = refs or SchemaRefs(prop)
    if "$ref" in prop or isinstance(prop.get("allOf"), list):
        return _clean_reference(prop, description, refs)
    if isinstance(prop.get("type"), list):  # {"type": ["string", "null"]}
        members = [{**prop, "type": t} for t in prop["type"]]
        rest = {k: v for k, v in prop.items() if k != "type"}
        return clean_property({**rest, "anyOf": members}, description, refs)
    if "anyOf" in prop or "oneOf" in prop:
        options = prop.get("anyOf", prop.get("oneOf", []))
        subschemas = [{} if s is True else s for s in options if s is True or isinstance(s, dict)]
        members = [s for s in subschemas if s.get("type") != "null"]
        nullable = len(members) < len(subschemas)
        default = None if nullable else prop.get("default")
        cleaned = [clean_property(m, refs=refs) for m in members or [{"type": "string"}]]
        if len(cleaned) == 1:  # `X | None`: X, the default None makes it optional
            result = cleaned[0].copy()
        else:
            unique: list[Property] = []
            for c in cleaned:
                if c not in unique:
                    unique.append(c)
            result = unique[0].copy() if len(unique) == 1 else cast(Property, {"anyOf": unique})
        if description is not None:
            result["description"] = description
        if default is not None:
            result["default"] = default
        else:
            result.pop("default", None)
        return result

    if prop.get("type") == "array" or ("type" not in prop and "items" in prop):
        items = prop.get("items", {"type": "string"})
        if items is False and "prefixItems" in prop:  # no items but those
            items = True
        if isinstance(items, dict | bool):
            items = clean_property(items, refs=refs)
        return _create_array_property(
            items=items,
            description=description or prop.get("description"),
        )

    if prop.get("type") == "object" or ("type" not in prop and "properties" in prop):
        cleaned_props = clean_properties(prop.get("properties", {}), refs)
        additional = prop.get("additionalProperties")
        if isinstance(additional, dict):
            additional = clean_property(additional, refs=refs)
        return _create_object_property(
            description=description or prop.get("description"),
            properties=cleaned_props,
            required=prop.get("required"),
            additional_properties=additional,
        )

    type_str = prop.get("type")
    if type_str is None:
        values = prop.get("enum") or ([prop["const"]] if "const" in prop else [])
        type_str = _type_of_values(values)
    elif type_str not in {"string", "number", "integer", "boolean"}:
        type_str = "string"

    enum_values = prop.get("enum")
    if enum_values is None and "const" in prop:
        enum_values = [prop["const"]]

    return _create_simple_property(
        type_str=cast(Any, type_str),
        description=description or prop.get("description"),
        enum_values=enum_values,
        default=prop.get("default"),
        fmt=prop.get("format"),
    )
