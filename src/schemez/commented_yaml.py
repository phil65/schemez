"""Utility functions for schema -> YAML conversion."""

import collections.abc
from datetime import date
from enum import Enum
import re
import sys
import types
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Secret, SecretBytes, SecretStr
from pydantic_core import PydanticSerializationError, to_jsonable_python


if TYPE_CHECKING:
    from pydantic import BaseModel


def to_yaml_data(value: Any) -> Any:  # noqa: PLR0911
    """Dumped data with plain YAML types only, so that a safe loader can read it back.

    PyYAML writes other types (enums, tuples, paths, UUIDs, ...) with `!!python/...` tags,
    which only its unsafe loader accepts. They become what pydantic validates back to the
    same value: the value of an enum, a list for a tuple, the text of a path, the import path
    of a class or function. Secrets are written in plain text. Objects without such a form
    are returned as they are.
    """
    match value:
        case None | bool() | date():  # date: also datetime
            return value
        case Enum():
            return to_yaml_data(value.value)
        case SecretStr() | SecretBytes() | Secret():
            return to_yaml_data(value.get_secret_value())
        case str():
            return str.__str__(value)  # without a subclass
        case int():
            return int(value)
        case float():
            return float(value)
        case bytes() | bytearray():
            return bytes(value)
        case collections.abc.Mapping():
            return {_to_yaml_key(k): to_yaml_data(v) for k, v in value.items()}
        case collections.abc.Set():
            items = [to_yaml_data(v) for v in value]
            hashable = all(isinstance(i, collections.abc.Hashable) for i in items)
            return set(items) if hashable else items
        case collections.abc.Sequence():
            return [to_yaml_data(v) for v in value]
        case type() | types.FunctionType() | types.BuiltinFunctionType():
            return _import_path(value) or value
    try:
        return to_jsonable_python(value)
    except PydanticSerializationError:
        return value


def _import_path(obj: Any) -> str | None:
    """The path of a class or function in a module, as a pydantic `ImportString` takes it."""
    module = sys.modules.get(obj.__module__)
    if getattr(module, obj.__name__, None) is obj:
        return f"{obj.__module__}.{obj.__name__}"
    return None  # a lambda, a method, a local function


def _to_yaml_key(key: Any) -> Any:
    """A mapping key: a list (from a tuple) can't be one, the JSON form `1,2` can."""
    data = to_yaml_data(key)
    if isinstance(data, collections.abc.Hashable):
        return data
    return next(iter(to_jsonable_python({key: None})))


def get_description(field_schema: dict[str, Any]) -> str | None:
    """Get first line of field description."""
    desc = field_schema.get("description", "")
    if desc:
        # Not only at "\n": YAML ends a comment at every line break
        first_line = desc.splitlines()[0].strip()
        return first_line[:100] + "..." if len(first_line) > 100 else first_line  # noqa: PLR2004
    return None


def find_schema_for_path(schema_obj: dict[str, Any], path: list[str]) -> dict[str, Any] | None:
    """Navigate schema to find definition for nested path."""
    current = schema_obj

    def resolve_ref(schema_part: dict[str, Any]) -> dict[str, Any] | None:
        """Resolve a $ref reference."""
        if "$ref" in schema_part:
            ref_path = schema_part["$ref"].replace("#/$defs/", "")
            if "$defs" in schema_obj and ref_path in schema_obj["$defs"]:
                return schema_obj["$defs"][ref_path]
        return None

    def resolve_anyof_oneof(schema_part: dict[str, Any]) -> dict[str, Any] | None:
        """Resolve anyOf/oneOf.

        Resolves  by finding the first non-null object type with $ref.
        """
        for union_key in ["anyOf", "oneOf"]:
            if union_key in schema_part:
                for option in schema_part[union_key]:
                    if "$ref" in option:
                        resolved = resolve_ref(option)
                        if resolved:
                            return resolved
                    elif option.get("type") == "object" and "properties" in option:
                        return option
        return None

    for i, segment in enumerate(path):
        # Handle properties
        if "properties" in current and segment in current["properties"]:
            current = current["properties"][segment]

            # If this is the last segment, return the field directly
            if i == len(path) - 1:
                return current

            # For non-last segments, we need to resolve to continue navigation
            # First try direct $ref
            resolved = resolve_ref(current)
            if resolved:
                current = resolved
                continue

            # Then try anyOf/oneOf
            resolved = resolve_anyof_oneof(current)
            if resolved:
                current = resolved
                continue

            # If no resolution possible, we can't continue
            return None

        # Handle array items
        if "items" in current:
            current = current["items"]
            resolved = resolve_ref(current)
            if resolved:
                current = resolved

        # Handle additionalProperties
        elif "additionalProperties" in current and isinstance(
            current["additionalProperties"], dict
        ):
            current = current["additionalProperties"]
            resolved = resolve_ref(current)
            if resolved:
                current = resolved
        else:
            return None
    return current


def create_yaml_description(
    model: type[BaseModel],
    exclude_none: bool = True,
    exclude_defaults: bool = False,
    exclude_unset: bool = False,
    indent: int = 2,
    default_flow_style: bool | None = None,
    allow_unicode: bool = True,
    comments: bool = False,
    sort_keys: bool = True,
    validate: bool = False,
    mode: Literal["json", "python"] = "python",
    expand_mode: Literal["minimal", "maximal", "default"] = "default",
) -> str:
    """Dump configuration to YAML string.

    Args:
        model: Model to dump
        exclude_none: Exclude fields with None values
        exclude_defaults: Exclude fields with default values
        exclude_unset: Exclude fields that are not set
        indent: Indentation level for YAML output
        default_flow_style: Default flow style for YAML output
        allow_unicode: Allow unicode characters in YAML output
        comments: Include descriptions as comments in the YAML output
        sort_keys: Sort keys in the YAML output
        mode: Output mode, either "json" or "python"
        validate: Validate the generated YAML against the JSON schema
        expand_mode: Expand mode, either "minimal", "maximal", or "default"

    Returns:
        YAML string representation of the model
    """
    import yamling

    from schemez.commented_yaml import process_yaml_lines
    from schemez.generators import SchemaDataGenerator

    json_schema = model.model_json_schema()
    generator = SchemaDataGenerator(json_schema)

    if expand_mode == "minimal":
        data = generator.generate_minimal()
    elif expand_mode == "maximal":
        data = generator.generate_maximal()
    else:  # default
        data = generator.generate()

    instance = model.model_validate(data) if validate else model.model_construct(**data)
    data = instance.model_dump(
        exclude_none=exclude_none,
        exclude_defaults=exclude_defaults,
        exclude_unset=exclude_unset,
        mode=mode,
    )
    base_yaml = yamling.dump_yaml(
        to_yaml_data(data),
        sort_keys=sort_keys,
        indent=indent,
        default_flow_style=default_flow_style,
        allow_unicode=allow_unicode,
    )
    if not comments:
        return base_yaml

    schema = model.model_json_schema()
    yaml_lines = base_yaml.strip().split("\n")
    commented_lines = process_yaml_lines(yaml_lines, schema, as_listitem=False, wrapped_in=None)

    return "\n".join(commented_lines)


def _values_over_lines(yaml_lines: list[str]) -> dict[int, int]:
    """Strings and flow collections that go over several lines: first to last line number."""
    import yaml

    text = "\n".join(yaml_lines)
    values: dict[int, int] = {}
    nodes = [yaml.compose(text, Loader=yaml.SafeLoader)]
    while nodes:
        node = nodes.pop()
        # Not True for block collections (False or None): their parts are looked at
        if isinstance(node, yaml.CollectionNode) and not node.flow_style:
            for item in node.value:  # nodes, or pairs of key and value
                nodes += item if isinstance(item, tuple) else [item]
        elif node.start_mark.line != node.end_mark.line:
            # Not the `line` of the marks: YAML has other line breaks than "\n", too
            marks = (node.start_mark, node.end_mark)
            first, last = (text.count("\n", 0, mark.index) for mark in marks)
            values[first] = last
    return values


def process_yaml_lines(
    yaml_lines: list[str],
    schema: dict[str, Any],
    as_listitem: bool = True,
    wrapped_in: str | None = None,
) -> list[str]:
    """Add comments to YAML lines based on schema descriptions.

    The comment is behind the value, or above the key if the value goes on in the next line.
    """
    result: list[str] = []
    path_stack: list[str] = []
    values_over_lines = _values_over_lines(yaml_lines)
    last_line_of_value = -1

    # Determine the base indent level for root model fields based on wrapping options
    base_indent = 0
    if wrapped_in:
        base_indent += 1
    if as_listitem:
        base_indent += 1

    for i, line in enumerate(yaml_lines):
        original_line = line
        if i <= last_line_of_value:
            result.append(original_line)
            continue
        last_line_of_value = values_over_lines.get(i, -1)
        stripped = line.lstrip()
        indent_level = (len(line) - len(stripped)) // 2

        # Check if this is a list item start
        if stripped.startswith("- "):
            result.append(original_line)
            continue

        # Adjust path stack based on indentation relative to base
        effective_indent = indent_level - base_indent
        while len(path_stack) > effective_indent and path_stack:
            path_stack.pop()

        # Check if this is a field definition
        if ":" in stripped and not stripped.startswith("#"):
            field_match = re.match(r"^([^:]+):\s*(.*)", stripped)
            if field_match:
                field_name, _value = field_match.groups()
                field_name = field_name.strip().strip('"').strip("'")

                # Update path stack
                if len(path_stack) == effective_indent:
                    path_stack.append(field_name)
                else:
                    path_stack = [*path_stack[:effective_indent], field_name]

                # Find schema for this field and add comment if description exists
                field_schema = find_schema_for_path(schema, path_stack)
                if field_schema:
                    desc = get_description(field_schema)
                    if desc and i in values_over_lines:
                        result.append(f"{line[: -len(stripped)]}# {desc}")
                    elif desc:
                        result.append(f"{line}  # {desc}")
                        continue

        # Keep original line if no comment added
        result.append(original_line)

    return result
