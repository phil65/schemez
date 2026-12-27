"""Helpers for BaseModels."""

import ast
import collections.abc
import contextlib
import dataclasses
import importlib
from itertools import count
import keyword
from pathlib import Path
import types
import typing
from typing import TYPE_CHECKING, Any, Literal, get_args, get_origin
import unicodedata
from urllib.request import urlopen

from pydantic import BaseModel, RootModel, Secret, SecretBytes, SecretStr
from pydantic_core import to_json


if TYPE_CHECKING:
    from collections.abc import Callable, Container, Iterator


def drop_none_defaults(data: Any, value: Any) -> Any:
    """A dump without the fields that are None by default, also those of nested models.

    Any other None is kept, it would come back as something else.

    Args:
        data: The dump of the value (`model_dump()`)
        value: What was dumped
    """
    match value, data:
        case RootModel(), _:
            return drop_none_defaults(data, value.root)
        case BaseModel(), dict():
            result = dict(data)
            for name, field in type(value).model_fields.items():
                key = name if name in data else field.serialization_alias
                if key not in data:
                    continue
                if data[key] is None and field.default is None:
                    del result[key]
                else:
                    result[key] = drop_none_defaults(data[key], getattr(value, name))
            return result
        case dict(), dict():
            return {
                k: drop_none_defaults(v, value[k]) if k in value else v for k, v in data.items()
            }
        case (list() | tuple(), list() | tuple()) if len(value) == len(data):
            items = [drop_none_defaults(d, v) for d, v in zip(data, value, strict=True)]
            return items if isinstance(data, list) else tuple(items)
    return data


_SECRET_TYPES = (Secret, SecretStr, SecretBytes)
_OMITTED: Any = object()


def prepare_yaml_data(
    data: Any,
    value: Any,
    *,
    include_secrets: bool = False,
    drop_none_default_fields: bool = False,
) -> Any:
    """Prepare a `model_dump(by_alias=False)` payload for YAML serialization.

    - Writes each model field under its validation input name (so `from_yaml` can reload it
      and `model_json_schema()` comments match).
    - Leaves out `Secret` / `SecretStr` / `SecretBytes` values unless `include_secrets=True`
      (in which case they are unwrapped to plain values). Of a list, tuple or set with a secret
      as an item, nothing is written: the other items alone would be another value.
    - Optionally drops fields whose value is `None` when their default is also `None`.

    Args:
        data: The dump of the value
        value: What was dumped
        include_secrets: Write secrets as plain values instead of leaving them out
        drop_none_default_fields: Leave out fields that are None by default
    """
    from schemez.functionschema.helpers import _input_name

    def prepare(data: Any, value: Any) -> Any:
        """The data to write, `_OMITTED` for a secret."""
        while isinstance(value, RootModel):
            value = value.root
        # The dump has the secret itself where `value` can't be followed (custom serializers),
        # `value` has it where the dump is masked (JSON mode)
        for secret in (value, data):
            if isinstance(secret, _SECRET_TYPES):
                return secret.get_secret_value() if include_secrets else _OMITTED
        match data:
            case collections.abc.Mapping():
                return prepare_mapping(data, value)
            case collections.abc.Set():
                items = [prepare(item, item) for item in data]
                if any(item is _OMITTED for item in items):
                    return _OMITTED
                hashable = all(isinstance(i, collections.abc.Hashable) for i in items)
                return set(items) if hashable else items
            case collections.abc.Sequence() if not isinstance(data, str | bytes | bytearray):
                paired = isinstance(value, collections.abc.Collection) and len(value) == len(data)
                raw_items = value if paired else data
                items = [prepare(d, raw) for d, raw in zip(data, raw_items, strict=True)]
                return _OMITTED if any(item is _OMITTED for item in items) else items
        return data

    def prepare_mapping(data: collections.abc.Mapping[Any, Any], value: Any) -> dict[Any, Any]:
        fields = type(value).model_fields if isinstance(value, BaseModel) else {}
        raw_values = _raw_values(data, value)
        result: dict[Any, Any] = {}
        for key, item in data.items():
            if isinstance(key, _SECRET_TYPES) and not include_secrets:
                continue
            field = fields.get(key)
            if drop_none_default_fields and field and item is None and field.default is None:
                continue
            prepared = prepare(item, raw_values.get(key, item))
            if prepared is not _OMITTED:
                result[_input_name(type(value), key, field) if field else key] = prepared
        return result

    result = prepare(data, value)
    return None if result is _OMITTED else result


def _raw_values(data: collections.abc.Mapping[Any, Any], value: Any) -> dict[Any, Any]:
    """The values that were dumped, by their key in the dump."""
    if isinstance(value, collections.abc.Mapping):
        # The keys of a JSON dump are strings, but in the same order
        by_position = zip(data, value.values(), strict=True) if len(data) == len(value) else ()
        return {**dict(by_position), **{key: value[key] for key in data if key in value}}
    raw = {key: getattr(value, key) for key in data if isinstance(key, str) and hasattr(value, key)}
    extra = value.model_extra if isinstance(value, BaseModel) else None
    return raw | (extra or {})


def jsonschema_to_code(
    schema: str | collections.abc.Mapping[str, Any],
    class_name: str | None = None,
    *,
    base_class: str = "pydantic.BaseModel",
) -> str:
    """Generate Pydantic model code from a JSON schema.

    An object with properties becomes a class, anything else (`{"type": "array"}`) a
    `type` alias.

    Args:
        schema: The schema, as JSON / YAML text or parsed
        class_name: Name for the class or alias of the schema itself: a capitalized
            identifier (default: from the title of the schema)
        base_class: Dotted path of the class to derive the models from

    Returns:
        A Python module

    Raises:
        ValueError: If the schema or the class name isn't valid
    """
    import oxmodel

    source = schema if isinstance(schema, str) else to_json(dict(schema))
    return oxmodel.generate(source, class_name=class_name, base_class=base_class).code


def strip_module_header(code: str) -> str:
    """Generated code without header comment and future import, to append it to other code."""
    return code.split("from __future__ import annotations\n", 1)[-1].strip()


RESERVED_NAMES = frozenset({
    *("__all__", "__builtins__", "_result", "Any", "BaseModel", "ConfigDict", "Field"),
    *("Literal", "RootModel", "typing", "json", "httpx2", "Client", "SERVERS"),
    *("_clients", "get_mcp_client", "call_mcp_tool", "close_all_mcp_connections"),
    *("_encode_query_params", "_raise_for_tool_error"),
})
"""Names the generated modules and namespaces use themselves: no tool may replace them."""


def str_literal(text: str) -> str:
    """Source of a string literal for any text: in double quotes if possible, else its repr.

    Generated code must not contain text from a schema in another form than this,
    `docstring_literal` or `to_identifier`: a quote in it would end the literal.
    """
    if text.isprintable() and "\\" not in text and '"' not in text:
        return f'"{text}"'
    return repr(text)


def docstring_literal(text: str) -> str:
    """Source of a string literal for any text: triple-quoted if possible, else its repr."""
    if (
        all(c.isprintable() or c == "\n" for c in text)
        and "\\" not in text
        and '"""' not in text
        and not text.endswith('"')
    ):
        return f'"""{text}"""'
    return repr(text)


def to_identifier(name: str) -> str:
    """A Python identifier for a tool name (`resolve-library-id` -> `resolve_library_id`).

    Characters not allowed in identifiers become `_`, a leading digit gets a `_` prefix
    and keywords a `_` suffix (`import` -> `import_`). The result is normalized, as
    Python does it with names in source code.
    """
    ident = "".join(c if f"_{c}".isidentifier() else "_" for c in name) or "_"
    ident = unicodedata.normalize("NFKC", ident)
    if not ident.isidentifier():  # a leading digit
        ident = f"_{ident}"
    return f"{ident}_" if keyword.iskeyword(ident) else ident


def to_class_name(name: str) -> str:
    """A class name for a tool or model name (`resolve-library-id` -> `ResolveLibraryId`)."""
    if name.isidentifier() and name[0].isupper():
        return unicodedata.normalize("NFKC", name)
    name = "".join(word[:1].upper() + word[1:] for word in to_identifier(name).split("_"))
    return name if name[:1].isupper() else f"Tool{name}"


def unique_name(name: str, taken: Container[str]) -> str:
    """The name, with a number if it is taken (`get_x` -> `get_x_2`)."""
    if name not in taken:
        return name
    return next(new for i in count(2) if (new := f"{name}_{i}") not in taken)


def import_callable(path: str) -> Callable[..., Any]:
    """Import a callable from a dotted path.

    Supports both dot and colon notation:
    - Dot notation: module.submodule.Class.method
    - Colon notation: module.submodule:Class.method

    Args:
        path: Import path using dots and/or colon

    Raises:
        ValueError: If path cannot be imported or result isn't callable
    """
    if not path:
        raise ValueError("Import path cannot be empty")

    # Normalize path - replace colon with dot if present
    normalized_path = path.replace(":", ".")
    parts = normalized_path.split(".")
    # Try importing progressively smaller module paths
    for i in range(len(parts), 0, -1):
        try:
            # Try current module path
            module_path = ".".join(parts[:i])
            module = importlib.import_module(module_path)
            obj = module
            for part in parts[i:]:  # Walk remaining parts as attributes
                obj = getattr(obj, part)

            if callable(obj):
                return obj

            msg = f"Found object at {path} but it isn't callable"
            raise ValueError(msg)

        except ImportError:
            # Try next shorter path
            continue
        except AttributeError:
            # Attribute not found - try next shorter path
            continue

    # If we get here, no import combination worked
    msg = f"Could not import callable from path: {path}"
    raise ValueError(msg)


def import_class(path: str) -> type:
    """Import a class from a dotted path.

    Args:
        path: Dot-separated path to the class

    Returns:
        The imported class

    Raises:
        ValueError: If path is invalid or doesn't point to a class
    """
    try:
        obj = import_callable(path)
        if not isinstance(obj, type):
            msg = f"{path} is not a class"
            raise TypeError(msg)  # noqa: TRY301
    except Exception as exc:
        msg = f"Failed to import class from {path}"
        raise ValueError(msg) from exc
    else:
        return obj


def _overlay_fields(overlay: Any, data: dict[str, Any]) -> dict[str, Any]:
    """The fields of an overlay that count in a merge: not None, and set or changed in place."""

    def is_untouched_default(name: str) -> bool:
        field = type(overlay).model_fields.get(name)
        if field is None or name in overlay.model_fields_set:
            return False
        value = getattr(overlay, name)
        if isinstance(value, collections.abc.Hashable):  # can't be changed in place
            return True
        default = field.get_default(call_default_factory=True, validated_data=vars(overlay))
        return bool(value == default)

    fields = {name: item for name, item in data.items() if item is not None}
    if not isinstance(overlay, BaseModel):  # a dataclass, it doesn't know what was set
        return fields
    return {name: item for name, item in fields.items() if not is_untouched_default(name)}


def _deep_merge(base: Any, overlay: Any, base_value: Any, overlay_value: Any) -> Any:
    """Recursively merge dicts and deduplicate-append lists.

    Args:
        base: The full dump of the base value
        overlay: The full dump of the overlay value
        base_value: The base value
        overlay_value: The overlay value
    """
    while isinstance(base_value, RootModel):
        base_value = base_value.root
    while isinstance(overlay_value, RootModel):
        overlay_value = overlay_value.root
    match (base, overlay):
        case (list(), list()):
            return [*base, *(item for item in overlay if item not in base)]
        case (dict(), dict()):
            if isinstance(overlay_value, BaseModel) or dataclasses.is_dataclass(overlay_value):
                overlay = _overlay_fields(overlay_value, overlay)
            base_values = _raw_values(base, base_value)
            overlay_values = _raw_values(overlay, overlay_value)
            result = dict(base)
            for key, item in overlay.items():
                old, new = base_values.get(key), overlay_values.get(key)
                # Another model (of a union) replaces the old one, their fields don't mix
                other_model = isinstance(new, BaseModel) and type(old) is not type(new)
                if key in result and not other_model:
                    item = _deep_merge(result[key], item, old, new)
                result[key] = item
            return result
        case _:
            return overlay


def merge_models[T: BaseModel](base: T, overlay: T) -> T:
    """Deep merge two Pydantic models.

    Fields of the overlay that are None or were never set don't change the base. Lists are
    appended without duplicates, dicts and nested models are merged.
    """
    if not isinstance(overlay, type(base)):
        msg = f"Cannot merge different types: {type(base)} and {type(overlay)}"
        raise TypeError(msg)

    base_data, overlay_data = (model.model_dump(by_alias=False) for model in (base, overlay))
    merged = _deep_merge(base_data, overlay_data, base, overlay)
    return base.__class__.model_validate(merged, by_name=True)


_SAFE_TYPES: dict[str, Any] = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "Any": Any,
    # Add other safe types as needed
}


def _resolve_type_node(node: ast.expr) -> Any:
    """Build a type from the syntax tree of a type string, using only `_SAFE_TYPES`.

    Raises:
        ValueError: If the expression has anything else in it
    """
    match node:
        case ast.Name(id=name) if name in _SAFE_TYPES:
            return _SAFE_TYPES[name]
        case ast.Constant(value=None):
            return None
        case ast.BinOp(left=left, op=ast.BitOr(), right=right):
            return _resolve_type_node(left) | _resolve_type_node(right)
        case ast.Subscript(value=ast.Name(id="tuple"), slice=ast.Tuple(elts=[item, end])) if (
            isinstance(end, ast.Constant) and end.value is ...
        ):
            return tuple[_resolve_type_node(item), ...]
        case ast.Subscript(value=ast.Name() as generic, slice=ast.Tuple(elts=items)):
            return _resolve_type_node(generic)[tuple(_resolve_type_node(i) for i in items)]
        case ast.Subscript(value=ast.Name() as generic, slice=item):
            return _resolve_type_node(generic)[_resolve_type_node(item)]
        case _:
            msg = f"Not allowed in a type: {ast.unparse(node)}"
            raise ValueError(msg)


def resolve_type_string(type_string: str, safe: bool = True) -> type:
    """Convert a string representation to an actual Python type.

    Args:
        type_string: String representation of a type (e.g. "list[str]", "int")
        safe: If True, nothing is evaluated: only str, int, float, bool, list, dict, set,
              tuple, Any and None are allowed, with type arguments and unions (`X | None`).
              If False, allows any valid Python type expression but has potential
              security implications if input is untrusted

    Returns:
        The corresponding Python type

    Raises:
        ValueError: If the type string cannot be resolved
    """
    if safe:
        try:
            return _resolve_type_node(ast.parse(type_string.strip(), mode="eval").body)
        except Exception as e:
            msg = f"Failed to resolve type {type_string} in safe mode"
            raise ValueError(msg) from e
    else:  # unsafe mode
        # Import common typing modules to make them available

        # Create a context with full typing module available
        type_context = {
            **vars(typing),
            **vars(collections.abc),
            **{t.__name__: t for t in __builtins__.values() if isinstance(t, type)},
        }

        try:
            return eval(type_string, {"__builtins__": {}}, type_context)
        except Exception as e:
            msg = f"Failed to resolve type {type_string} in unsafe mode"
            raise ValueError(msg) from e


def model_to_python_code(
    model: type[BaseModel] | collections.abc.Mapping[str, Any],
    *,
    class_name: str | None = None,
    model_type: str = "pydantic.BaseModel",
) -> str:
    """Convert a BaseModel or schema dict to Python code.

    Args:
        model: The BaseModel class or schema mapping to convert (a dict, or a
            TypedDict like ``ToolParameters``)
        class_name: Name for the generated class (default: the name of the BaseModel, or
            from the title of the schema)
        model_type: Dotted path of the class to derive the models from

    Returns:
        Generated Python code as string

    Raises:
        ValueError: If the schema or the class name isn't valid
    """
    if isinstance(model, collections.abc.Mapping):
        schema = model
    else:
        schema = model.model_json_schema()
        class_name = class_name or to_class_name(model.__name__)
    return jsonschema_to_code(schema, class_name, base_class=model_type)


def openapi_to_code(input_path: str) -> str:
    """Generate Pydantic model code for the component schemas of an OpenAPI specification.

    Args:
        input_path: URL or file path of the spec, or the spec text itself

    Raises:
        ValueError: If the document isn't an OpenAPI spec with component schemas
    """
    import oxmodel

    source: str | bytes | Path = input_path
    if input_path.startswith(("http://", "https://")):
        with urlopen(input_path, timeout=30) as response:
            source = response.read()
    elif "\n" not in input_path:
        with contextlib.suppress(OSError, ValueError):
            if (path := Path(input_path)).is_file():
                source = path
    return oxmodel.generate(source).code


def get_object_name(fn: Callable[..., Any] | types.ModuleType, fallback: str = "<unknown>") -> str:
    """Get the name of a function."""
    name = getattr(fn, "__name__", None)
    if name is None:
        return fallback
    assert isinstance(name, str)
    return name


def get_object_qualname(
    fn: Callable[..., Any] | types.ModuleType, fallback: str = "<unknown>"
) -> str:
    """Get the qualified name of a function."""
    name = getattr(fn, "__qualname__", None)
    if name is None:
        return fallback
    assert isinstance(name, str)
    return name


def iter_submodels(model: BaseModel, *, recursive: bool = True) -> Iterator[tuple[str, BaseModel]]:
    """Iterate through all nested BaseModel instances in fields.

    Supports field types:
    - BaseModel (direct instance)
    - list[BaseModel]
    - dict[str, BaseModel]

    Args:
        model: The BaseModel instance to iterate
        recursive: If True, also iterate through submodels of submodels

    Yields:
        Tuples of (path, submodel) where path is like "field", "field[0]", "field['key']"
    """

    def _iter(current: BaseModel, prefix: str) -> Iterator[tuple[str, BaseModel]]:
        for field_name in current.model_fields:
            value = getattr(current, field_name)
            if value is None:
                continue
            path = f"{prefix}.{field_name}" if prefix else field_name
            match value:
                case BaseModel() as submodel:
                    yield path, submodel
                    if recursive:
                        yield from _iter(submodel, path)
                case list() as items:
                    for idx, item in enumerate(items):
                        if isinstance(item, BaseModel):
                            item_path = f"{path}[{idx}]"
                            yield item_path, item
                            if recursive:
                                yield from _iter(item, item_path)
                case dict() as mapping:
                    for key, item in mapping.items():
                        if isinstance(item, BaseModel):
                            item_path = f"{path}[{key!r}]"
                            yield item_path, item
                            if recursive:
                                yield from _iter(item, item_path)

    yield from _iter(model, "")


def iter_submodel_types(
    model_cls: type[BaseModel], *, recursive: bool = True, include_union_members: bool = True
) -> Iterator[tuple[str, type[BaseModel]]]:
    """Iterate through all nested BaseModel types in field annotations.

    Supports field types:
    - BaseModel (direct type)
    - list[BaseModel]
    - dict[str, BaseModel]
    - BaseModel | OtherModel (unions, when include_union_members=True)

    Args:
        model_cls: The BaseModel class to iterate
        recursive: If True, also iterate through submodel types of submodels
        include_union_members: If True, yield each union member separately

    Yields:
        Tuples of (path, model_type) where path is like "field", "field[]", "field{}"
    """

    def _extract_model_types(
        annotation: Any,
        *,
        expand_unions: bool = True,
        seen_aliases: frozenset[Any] = frozenset(),
    ) -> Iterator[tuple[str, type[BaseModel]]]:
        """Extract BaseModel types from an annotation."""
        while isinstance(annotation, typing.TypeAliasType):
            if annotation in seen_aliases:
                return
            seen_aliases = seen_aliases | {annotation}
            annotation = annotation.__value__

        origin = get_origin(annotation)

        if origin is typing.Annotated:
            args = get_args(annotation)
            if args:
                yield from _extract_model_types(
                    args[0], expand_unions=expand_unions, seen_aliases=seen_aliases
                )
            return

        # Handle unions (X | Y or Union[X, Y])
        if origin in {types.UnionType, typing.Union}:
            union_args = [a for a in get_args(annotation) if a is not type(None)]
            # X | None is Optional, always expand; X | Y is a true union
            is_optional = len(union_args) == 1
            if is_optional or expand_unions:
                for arg in union_args:
                    yield from _extract_model_types(
                        arg, expand_unions=expand_unions, seen_aliases=seen_aliases
                    )
            return

        # Handle list[X]
        if origin is list:
            list_args = get_args(annotation)
            if list_args:
                for suffix, model_type in _extract_model_types(
                    list_args[0], expand_unions=expand_unions, seen_aliases=seen_aliases
                ):
                    yield f"[]{suffix}", model_type
            return

        # Handle dict[str, X]
        if origin is dict:
            dict_args = get_args(annotation)
            if len(dict_args) >= 2:  # noqa: PLR2004
                for suffix, model_type in _extract_model_types(
                    dict_args[1], expand_unions=expand_unions, seen_aliases=seen_aliases
                ):
                    yield f"{{}}{suffix}", model_type
            return

        # Direct BaseModel subclass
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            yield "", annotation

    def _iter(
        cls: type[BaseModel], prefix: str, seen: set[type[BaseModel]]
    ) -> Iterator[tuple[str, type[BaseModel]]]:
        for field_name, field_info in cls.model_fields.items():
            annotation = field_info.annotation
            if annotation is None:
                continue
            base_path = f"{prefix}.{field_name}" if prefix else field_name

            for suffix, model_type in _extract_model_types(
                annotation, expand_unions=include_union_members
            ):
                path = f"{base_path}{suffix}"
                yield path, model_type
                if recursive and model_type not in seen:
                    seen.add(model_type)
                    yield from _iter(model_type, path, seen)

    yield from _iter(model_cls, "", set())


def models_to_markdown_docs(
    *models: type[BaseModel],
    header_level: int = 2,
    expand_mode: Literal["minimal", "maximal", "default"] = "default",
    seed: int = 0,
    validate: bool = False,
    exclude_none: bool = True,
    exclude_defaults: bool = False,
    exclude_unset: bool = False,
    indent: int = 2,
    sort_keys: bool = True,
) -> str:
    """Generate markdown documentation with commented YAML examples for BaseModel classes.

    Creates markdown chapters for each model with:
    - Model name as header
    - Model docstring
    - Commented YAML example with test data

    Args:
        models: One or more BaseModel classes to document
        header_level: Starting header level (2 = h2, 3 = h3, etc.)
        expand_mode: YAML generation mode - "minimal", "maximal", or "default"
        seed: Seed for deterministic YAML generation
        validate: Whether to validate the generated test data
        exclude_none: Exclude fields with None values in YAML
        exclude_defaults: Exclude fields with default values in YAML
        exclude_unset: Exclude fields that are not set in YAML
        indent: Indentation level for YAML output
        sort_keys: Sort keys in the YAML output

    Returns:
        Markdown string with chapters for each model

    Example:
        ```python
        from pydantic import BaseModel, Field

        class Person(BaseModel):
            '''A person with basic information.'''

            name: str = Field(description='Full name')
            age: int = Field(description='Age in years')
            email: str | None = Field(default=None, description='Email address')

        class Company(BaseModel):
            '''A company entity.'''

            name: str = Field(description='Company name')
            founded: int = Field(description='Year founded')

        # Generate documentation
        docs = models_to_markdown_docs(Person, Company)
        print(docs)
        ```

        Output:
        ```markdown
        ## Person

        A person with basic information.

        ```yaml
        age: 0  # Age in years
        name: a  # Full name
        ```

        ## Company

        A company entity.

        ```yaml
        founded: 0  # Year founded
        name: a  # Company name
        ```
        ```
    """
    from schemez.commented_yaml import create_yaml_description

    sections = []
    header_prefix = "#" * header_level

    for model in models:
        model_name = model.__name__
        model_doc = model.__doc__ or ""
        model_doc = model_doc.strip()

        yaml_example = create_yaml_description(
            model,
            exclude_none=exclude_none,
            exclude_defaults=exclude_defaults,
            exclude_unset=exclude_unset,
            indent=indent,
            comments=True,
            sort_keys=sort_keys,
            validate=validate,
            expand_mode=expand_mode,
        )

        section = f"{header_prefix} {model_name}\n\n"
        if model_doc:
            section += f"{model_doc}\n\n"
        section += f"```yaml\n{yaml_example}\n```"

        sections.append(section)

    return "\n\n".join(sections)


if __name__ == "__main__":

    class TestModel(BaseModel):
        test_int: int = 1
        test_str: str = "test"
        test_float: float = 1.1
        test_bool: bool = True

    code = model_to_python_code(TestModel)
    print(code)
