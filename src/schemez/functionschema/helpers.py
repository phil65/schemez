"""Module for creating OpenAI function schemas from Python functions."""

import collections.abc
from collections.abc import Callable  # noqa: TC003
import copy
import dataclasses
from datetime import date, datetime, time, timedelta, timezone
import decimal
import enum
import functools
import inspect
import ipaddress
import math
from pathlib import Path
import re
import types
import typing
from typing import (
    Annotated,
    Any,
    Literal,
    NotRequired,
    ReadOnly,
    Required,
    TypeGuard,
    get_args,
    get_origin,
)
from uuid import UUID

import annotated_types
from pydantic import JsonValue, RootModel, TypeAdapter
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined, to_jsonable_python
import typing_extensions

from schemez import log
from schemez.introspection import get_resolved_hints


if typing.TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic import BaseModel

    from schemez.functionschema.typedefs import Property


logger = log.get_logger(__name__)

FunctionType = Literal["sync", "async", "sync_generator", "async_generator"]


_EMPTY = inspect.Parameter.empty
_JSON_SCALARS = (str, int, float, bool, enum.Enum)


@dataclasses.dataclass
class _Context:
    """State of one schema walk: recursive types end up in `defs` behind a `$ref`."""

    defs: dict[str, Any]
    stack: list[Any] = dataclasses.field(default_factory=list)
    recursive: set[Any] = dataclasses.field(default_factory=set)
    names: dict[Any, str] = dataclasses.field(default_factory=dict)
    type_vars: dict[typing.TypeVar, Any] = dataclasses.field(default_factory=dict)

    def def_name(self, typ: Any) -> str:
        if typ not in self.names:
            origin = get_origin(typ)
            base = getattr(typ, "__name__", None) or getattr(origin, "__name__", "Model")
            name, i = base, 2
            while name in self.names.values():
                name, i = f"{base}{i}", i + 1
            self.names[typ] = name
        return self.names[typ]


def resolve_type_annotation(
    typ: Any,
    description: str | None = None,
    default: Any = inspect.Parameter.empty,
    is_parameter: bool = True,
    defs: dict[str, Any] | None = None,
) -> Property:
    """Resolve a type annotation into an OpenAI schema type.

    Args:
        typ: Type to resolve
        description: Optional description
        default: Default value if any
        is_parameter: Whether this is for a parameter (affects dict schema)
        defs: Collects the definitions of recursive types, referenced as
            `#/$defs/<name>`; the caller puts them at the root of its schema.
            Without it, they are added to the returned schema as `$defs`.
    """
    ctx = _Context(defs={} if defs is None else defs)
    schema = _resolve(typ, ctx, is_parameter=is_parameter, optional=default is None)
    # a description from `Annotated[..., Field(description=...)]` wins (as in pydantic-ai)
    description = schema.pop("description", description)
    if description and (hint := _description_hint(typ)):
        description = f"{description} ({hint})"
    schema = _with_meta(schema, description, default)
    if defs is None and ctx.defs:
        schema["$defs"] = ctx.defs
    return typing.cast("Property", schema)


def _with_meta(schema: dict[str, Any], description: str | None, default: Any) -> dict[str, Any]:
    if description is not None:
        schema["description"] = description
    if default is _EMPTY or default is None:
        return schema
    try:  # enums, paths, dates, tuples, sets, ... as JSON values
        value = to_jsonable_python(default)
    except Exception:  # noqa: BLE001
        return schema
    is_scalar = isinstance(value, _JSON_SCALARS)
    is_container = isinstance(value, list | dict)
    if (is_scalar and schema.get("type") not in {"array", "object"}) or (
        is_container and schema.get("type") in {"array", "object"}
    ):
        schema["default"] = value
    return schema


_NUMERIC_CONSTRAINTS = {
    "gt": "exclusiveMinimum",
    "ge": "minimum",
    "lt": "exclusiveMaximum",
    "le": "maximum",
    "multiple_of": "multipleOf",
}
_LENGTH_KEYS = {
    "string": ("minLength", "maxLength"),
    "array": ("minItems", "maxItems"),
    "object": ("minProperties", "maxProperties"),
}


def _apply_metadata(schema: dict[str, Any], metadata: Sequence[Any]) -> dict[str, Any]:
    """Add constraints and docs of `Annotated` metadata / `Field()` to a schema.

    Handles `FieldInfo` (description, examples, dict `json_schema_extra` and its
    constraints) and `annotated_types` constraints (`Ge`, `MinLen`, `Interval`, ...,
    and pydantic's `pattern`), the keywords pydantic writes for them.
    """
    for item in metadata:
        if isinstance(item, FieldInfo):
            _apply_metadata(schema, item.metadata)
            if item.description is not None:
                schema["description"] = item.description
            if item.examples is not None:
                schema["examples"] = to_jsonable_python(item.examples)
            if isinstance(item.json_schema_extra, dict):
                schema.update(item.json_schema_extra)
            continue
        if not isinstance(item, annotated_types.BaseMetadata | annotated_types.GroupedMetadata):
            continue
        parts = item if isinstance(item, annotated_types.GroupedMetadata) else [item]
        for part in parts:
            for attr, key in _NUMERIC_CONSTRAINTS.items():
                if (value := getattr(part, attr, None)) is not None:
                    if isinstance(value, bool):
                        continue
                    if isinstance(value, decimal.Decimal):
                        value = float(value)
                    if isinstance(value, int | float) and math.isfinite(value):
                        schema[key] = value
            min_key, max_key = _LENGTH_KEYS.get(schema.get("type", ""), (None, None))
            if min_key and (value := getattr(part, "min_length", None)) is not None:
                schema[min_key] = value
            if max_key and (value := getattr(part, "max_length", None)) is not None:
                schema[max_key] = value
            if isinstance(pattern := getattr(part, "pattern", None), str):
                schema["pattern"] = pattern
    return schema


def _description_hint(typ: Any) -> str | None:
    """Format hint appended to the description of string-encoded types."""
    while True:
        if get_origin(typ) is Annotated:
            typ = get_args(typ)[0]
            continue
        if get_origin(typ) in {typing.Union, types.UnionType}:
            members = [t for t in get_args(typ) if t is not type(None)]
            if len(members) == 1:
                typ = members[0]
                continue
        break
    if typ in {datetime, date, time}:
        return "ISO 8601 format"
    hints = {
        timedelta: "ISO 8601 duration",
        timezone: "IANA timezone name",
        bytes: "base64 encoded",
        bytearray: "base64 encoded",
    }
    return hints.get(typ)


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    return "string"


def _enum_schema(values: list[Any]) -> dict[str, Any]:
    """`enum` schema whose `type` matches the values (`anyOf` per type if mixed)."""
    by_type: dict[str, list[Any]] = {}
    for raw in values:
        try:
            value = to_jsonable_python(raw)
        except Exception:  # noqa: BLE001
            value = str(raw)
        by_type.setdefault(_json_type(value), []).append(value)
    if len(by_type) == 1:
        [(type_str, vals)] = by_type.items()
        return {"type": type_str, "enum": vals}
    return {"anyOf": [{"type": t, "enum": vals} for t, vals in by_type.items()]}


def _subst_typevars(typ: Any, mapping: dict[typing.TypeVar, Any]) -> Any:
    """Substitute active TypeVars in `typ` using `mapping`."""
    if not mapping:
        return typ
    if isinstance(typ, typing.TypeVar):
        return mapping.get(typ, typ)
    return typ


def _resolve_with_typevars(
    key: Any,
    type_params: tuple[Any, ...],
    args: tuple[Any, ...],
    ctx: _Context,
    resolver: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Resolve `key` with `type_params -> args` bound in `ctx.type_vars` and cycle tracking."""
    if key in ctx.recursive:
        return {"$ref": f"#/$defs/{ctx.def_name(key)}"}
    if key in ctx.stack:
        ctx.recursive.add(key)
        return {"$ref": f"#/$defs/{ctx.def_name(key)}"}
    resolved_args = tuple(_subst_typevars(a, ctx.type_vars) for a in args)
    saved = ctx.type_vars.copy()
    for tp, arg in zip(type_params, resolved_args):
        if isinstance(tp, typing.TypeVar):
            ctx.type_vars[tp] = arg
    ctx.stack.append(key)
    try:
        schema = resolver()
    finally:
        ctx.stack.pop()
        ctx.type_vars = saved
    if key in ctx.recursive:
        name = ctx.def_name(key)
        ctx.defs[name] = schema
        return {"$ref": f"#/$defs/{name}"}
    return schema


def _resolve_class_fields(typ: Any, ctx: _Context, is_parameter: bool) -> dict[str, Any]:
    """Object schema of a dataclass, TypedDict or pydantic model (recursion via `$ref`)."""
    origin = get_origin(typ)
    target = origin if origin is not None else typ
    type_params = getattr(target, "__parameters__", ()) or getattr(target, "__type_params__", ())
    args = get_args(typ) if origin is not None else ()
    return _resolve_with_typevars(
        typ,
        type_params,
        args,
        ctx,
        lambda: _object_schema(target, ctx, is_parameter),
    )


def _input_name(model: Any, field_name: str, field_info: FieldInfo) -> str:
    """Name under which a pydantic model accepts a field on input.

    Mirrors `model_json_schema(by_alias=True)` (validation mode): the validation alias
    (first plain choice of an `AliasChoices`), unless the model disables validation by alias.
    """
    from pydantic import AliasChoices, AliasPath

    if model.model_config.get("validate_by_alias", True) is False:
        return field_name
    alias = field_info.validation_alias
    if alias is None:
        alias = field_info.alias
    if isinstance(alias, str):
        return alias
    choices = alias.choices if isinstance(alias, AliasChoices) else [alias]
    for choice in choices:
        if isinstance(choice, str):
            return choice
        if isinstance(choice, AliasPath) and len(choice.path) == 1:
            first = choice.path[0]
            if isinstance(first, str):
                return first
    return field_name


_READONLY_ORIGINS = (ReadOnly, typing_extensions.ReadOnly)


def _object_schema(typ: Any, ctx: _Context, is_parameter: bool) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    required: list[str] = []
    if dataclasses.is_dataclass(typ):
        hints = get_resolved_hints(typ)
        for field in dataclasses.fields(typ):
            if not field.init:
                continue
            field_type = hints.get(field.name, field.type)
            if isinstance(field.default, FieldInfo):
                info = field.default
                is_req = info.is_required()
                has_val = info.default is not PydanticUndefined
                field_default = info.default if has_val else _EMPTY
                prop = _resolve(
                    field_type,
                    ctx,
                    is_parameter=is_parameter,
                    optional=field_default is None,
                )
                _apply_metadata(prop, [info])
                properties[field.name] = _with_meta(prop, info.description, field_default)
                if is_req:
                    required.append(field.name)
            else:
                has_default = field.default is not dataclasses.MISSING
                field_default = field.default if has_default else _EMPTY
                prop = _resolve(
                    field_type,
                    ctx,
                    is_parameter=is_parameter,
                    optional=field_default is None,
                )
                properties[field.name] = _with_meta(prop, None, field_default)
                if not has_default and field.default_factory is dataclasses.MISSING:
                    required.append(field.name)
    elif typing.is_typeddict(typ):
        hints = get_resolved_hints(typ)
        required_keys = getattr(typ, "__required_keys__", set(hints))
        for field_name, field_type in hints.items():
            is_required = field_name in required_keys
            while (origin := get_origin(field_type)) in (
                Required,
                NotRequired,
                *_READONLY_ORIGINS,
            ):
                if origin is Required:
                    is_required = True
                elif origin is NotRequired:
                    is_required = False
                field_type = get_args(field_type)[0]
            properties[field_name] = _resolve(field_type, ctx, is_parameter=is_parameter)
            if is_required:
                required.append(field_name)
    else:  # pydantic model
        for field_name, field_info in typ.model_fields.items():
            field_default = _EMPTY if field_info.is_required() else field_info.default
            prop = _resolve(
                field_info.annotation,
                ctx,
                is_parameter=is_parameter,
                optional=field_default is None,
            )
            _apply_metadata(prop, [field_info])
            name = _input_name(typ, field_name, field_info)
            properties[name] = _with_meta(prop, field_info.description, field_default)
            if field_info.is_required():
                required.append(name)
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def _resolve(  # noqa: PLR0911
    typ: Any,
    ctx: _Context,
    *,
    is_parameter: bool,
    optional: bool = False,
) -> dict[str, Any]:
    """JSON schema of a type, without description and default.

    `optional`: the value defaults to None, so a `None` union member is dropped
    (the field can be omitted) instead of becoming `{"type": "null"}`.
    """
    # Handle anyOf/oneOf fields
    if isinstance(typ, dict) and ("anyOf" in typ or "oneOf" in typ):
        # For simplicity, treat it as a string (common pattern for optional fields)
        return {"type": "string"}

    if typ is Any or typ is object or typ is JsonValue:
        return {}
    if typ is None or typ is type(None):
        return {"type": "null"}
    if isinstance(typ, str | typing.ForwardRef):  # unresolvable annotation
        return {}
    if isinstance(typ, typing.TypeVar):
        if typ in ctx.type_vars:
            return _resolve(ctx.type_vars[typ], ctx, is_parameter=is_parameter, optional=optional)
        if typ.__constraints__:
            return _resolve(
                typing.Union[typ.__constraints__],  # noqa: UP007
                ctx,
                is_parameter=is_parameter,
                optional=optional,
            )
        if typ.__bound__ is not None:
            return _resolve(typ.__bound__, ctx, is_parameter=is_parameter, optional=optional)
        default_tv = getattr(typ, "__default__", typing.NoDefault)
        if default_tv is not typing.NoDefault:
            return _resolve(default_tv, ctx, is_parameter=is_parameter, optional=optional)
        return {}
    if isinstance(typ, typing.TypeAliasType):
        return _resolve_with_typevars(
            typ,
            (),
            (),
            ctx,
            lambda: _resolve(typ.__value__, ctx, is_parameter=is_parameter, optional=optional),
        )
    if isinstance(typ, typing.NewType):
        return _resolve(typ.__supertype__, ctx, is_parameter=is_parameter, optional=optional)

    origin = get_origin(typ)
    args = get_args(typ)

    if isinstance(origin, typing.TypeAliasType):
        return _resolve_with_typevars(
            typ,
            origin.__type_params__,
            args,
            ctx,
            lambda: _resolve(origin.__value__, ctx, is_parameter=is_parameter, optional=optional),
        )

    if origin in _READONLY_ORIGINS and args:
        return _resolve(args[0], ctx, is_parameter=is_parameter, optional=optional)

    if origin is Annotated:
        schema = _resolve(args[0], ctx, is_parameter=is_parameter, optional=optional)
        return _apply_metadata(schema, args[1:])

    # Union types (including Optional)
    if origin in {typing.Union, types.UnionType}:
        has_none = type(None) in args
        members = [t for t in args if t is not type(None)]
        if not members:
            return {"type": "null"}
        variants = [_resolve(t, ctx, is_parameter=is_parameter) for t in members]
        if has_none and not optional:
            variants.append({"type": "null"})
        unique: list[dict[str, Any]] = []
        for variant in variants:
            if variant not in unique:
                unique.append(variant)
        if any(v == {} for v in unique):
            return {}
        return unique[0] if len(unique) == 1 else {"anyOf": unique}

    if origin is Literal:
        return _enum_schema([a.value if isinstance(a, enum.Enum) else a for a in args])

    if (
        dataclasses.is_dataclass(typ)
        or typing.is_typeddict(typ)
        or (
            origin is not None and (dataclasses.is_dataclass(origin) or typing.is_typeddict(origin))
        )
    ):
        return _resolve_class_fields(typ, ctx, is_parameter)

    if isinstance(origin, type) and issubclass(origin, collections.abc.Mapping):
        value_type = args[1] if len(args) >= 2 else Any  # noqa: PLR2004
        return _mapping_schema(value_type, ctx, is_parameter=is_parameter)

    # Fixed-length tuples
    if origin is tuple and args and not (len(args) == 2 and args[1] is Ellipsis):  # noqa: PLR2004
        if args == ((),):
            return {"type": "array", "maxItems": 0}
        items = [_resolve(t, ctx, is_parameter=is_parameter) for t in args]
        return {"type": "array", "prefixItems": items, "minItems": len(args), "maxItems": len(args)}

    # Sequences, sets and other iterables (list[int], Iterable[str], deque[int], ...)
    if isinstance(origin, type) and _is_array_class(origin):
        item_type = args[0] if args else Any
        return {"type": "array", "items": _resolve(item_type, ctx, is_parameter=is_parameter)}

    if origin is re.Pattern or origin is type:
        return {"type": "string"}

    if not isinstance(typ, type):
        # Unknown non-type annotations allow any value rather than forcing string
        return {}

    if issubclass(typ, enum.Enum):
        return _enum_schema([e.value for e in typ])
    if issubclass(typ, RootModel) and typ is not RootModel:
        root_field = typ.model_fields["root"]

        def _resolve_root() -> dict[str, Any]:
            prop = _resolve(
                root_field.annotation, ctx, is_parameter=is_parameter, optional=optional
            )
            return _apply_metadata(prop, [root_field])

        return _resolve_with_typevars(typ, (), (), ctx, _resolve_root)
    if hasattr(typ, "model_fields"):  # pydantic model
        return _resolve_class_fields(typ, ctx, is_parameter)
    return _class_schema(typ, ctx, is_parameter=is_parameter)


def _class_schema(typ: type, ctx: _Context, *, is_parameter: bool) -> dict[str, Any]:  # noqa: PLR0911
    """Schema of a plain (non-generic) class; subclasses map like their base."""
    if issubclass(typ, bool):
        return {"type": "boolean"}
    if issubclass(typ, int):
        return {"type": "integer"}
    if issubclass(typ, float | decimal.Decimal):
        return {"type": "number"}
    if issubclass(typ, datetime):
        return {"type": "string", "format": "date-time"}
    if issubclass(typ, date):
        return {"type": "string", "format": "date"}
    if issubclass(typ, time):
        return {"type": "string", "format": "time"}
    if issubclass(
        typ,
        str | bytes | bytearray | Path | UUID | re.Pattern | timedelta | timezone,
    ) or typ in {ipaddress.IPv4Address, ipaddress.IPv6Address}:
        return {"type": "string"}
    if typ is complex:
        return {
            "type": "object",
            "properties": {"real": {"type": "number"}, "imag": {"type": "number"}},
        }
    if issubclass(typ, collections.abc.Mapping):
        return _mapping_schema(Any, ctx, is_parameter=is_parameter)
    if _is_array_class(typ):
        return {"type": "array", "items": {}}
    # anything pydantic knows (HttpUrl, SecretStr, NamedTuple, ...), else an object
    return _pydantic_schema(typ)


def _is_array_class(cls: type) -> bool:
    """Iterable classes that are JSON arrays (not strings, mappings, ranges, NamedTuples)."""
    return (
        issubclass(cls, collections.abc.Iterable)
        and not issubclass(cls, str | bytes | bytearray | range | collections.abc.Mapping)
        and not (issubclass(cls, tuple) and hasattr(cls, "_fields"))
    )


def _mapping_schema(value_type: Any, ctx: _Context, *, is_parameter: bool) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object"}
    if is_parameter:  # Only add additionalProperties for parameters
        if value_type is Any:
            schema["additionalProperties"] = True
        else:
            schema["additionalProperties"] = _resolve(value_type, ctx, is_parameter=True)
    return schema


def _pydantic_schema(typ: type) -> dict[str, Any]:
    return copy.deepcopy(_cached_pydantic_schema(typ))


@functools.lru_cache(maxsize=256)
def _cached_pydantic_schema(typ: type) -> dict[str, Any]:
    try:
        schema = TypeAdapter(typ).json_schema()
    except Exception:  # noqa: BLE001
        return {"type": "object"}
    if "$defs" in schema or "$ref" in schema:  # nothing to put the definitions in
        return {"type": "object"}
    schema.pop("title", None)
    return schema


def determine_function_type(func: Callable[..., Any]) -> FunctionType:
    """Determine the type of the function (of `__call__` for other callable objects)."""
    from schemez.bind_kwargs import BoundFunction

    while isinstance(func, (BoundFunction, functools.partial)):
        func = func.func
    if inspect.isasyncgenfunction(func):
        return "async_generator"
    if inspect.isgeneratorfunction(func):
        return "sync_generator"
    if inspect.iscoroutinefunction(func):
        return "async"
    if not isinstance(func, type) and inspect.isfunction(call := type(func).__call__):
        return determine_function_type(call)
    return "sync"


def get_param_type(param_details: Property) -> type[Any]:
    """Get the Python type for a parameter based on its schema details."""
    if "enum" in param_details:
        # For enum parameters, we just use str since we can't reconstruct
        # the exact enum class
        return str

    type_map = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "array": list,
        "object": dict,
    }
    return type_map.get(param_details.get("type", "string"), Any)


def is_optional_type(typ: type) -> TypeGuard[type]:
    """Check if a type is Optional[T] or T | None.

    Args:
        typ: Type to check

    Returns:
        True if the type is Optional, False otherwise
    """
    origin = get_origin(typ)
    if origin not in {typing.Union, types.UnionType}:
        return False
    args = get_args(typ)
    # Check if any of the union members is None or NoneType
    return any(arg is type(None) for arg in args)


def types_match(annotation: Any, exclude_type: type) -> bool:  # noqa: PLR0911
    """Check if annotation matches exclude_type using structural type comparison."""
    try:
        if annotation is exclude_type:
            return True
        if isinstance(annotation, type) and issubclass(annotation, exclude_type):
            return True
        if isinstance(annotation, typing.TypeAliasType):
            return types_match(annotation.__value__, exclude_type)

        origin = get_origin(annotation)
        if origin is Literal:
            return False
        if origin is Annotated:
            args = get_args(annotation)
            return bool(args) and types_match(args[0], exclude_type)
        if origin is not None:
            if origin is exclude_type or (
                isinstance(origin, type) and issubclass(origin, exclude_type)
            ):
                return True
            return any(types_match(arg, exclude_type) for arg in get_args(annotation))

        # Only fall back to text matching for annotations that are still strings / forward refs
        if isinstance(annotation, str | typing.ForwardRef):
            text = (
                annotation.__forward_arg__
                if isinstance(annotation, typing.ForwardRef)
                else annotation
            )
            # Ignore string literals inside text annotations (e.g. 'Literal["Context"]')
            stripped = re.sub(r"""(['"])(?:\\.|(?!\1).)*\1""", "", text)
            exclude_name = exclude_type.__name__
            exclude_full = f"{exclude_type.__module__}.{exclude_name}"
            patterns = (rf"\b{re.escape(exclude_name)}\b", rf"\b{re.escape(exclude_full)}\b")
            return any(re.search(pattern, stripped) for pattern in patterns)
    except Exception:  # noqa: BLE001
        pass

    return False


def pydantic_model_to_signature(
    model: type[BaseModel],
    return_type: type,
) -> inspect.Signature:
    """Convert a Pydantic model to an inspect.Signature.

    Model fields are represented as keyword-only parameters.

    Args:
        model: The Pydantic model to convert.
        return_type: The return type of the function.
    """
    parameters: list[inspect.Parameter] = []
    for name, field in model.model_fields.items():
        default = inspect.Parameter.empty if field.is_required() else field.default
        param = inspect.Parameter(
            name=name,
            kind=inspect.Parameter.KEYWORD_ONLY,
            annotation=field.annotation,
            default=default,
        )
        parameters.append(param)
    return inspect.Signature(parameters=parameters, return_annotation=return_type)
