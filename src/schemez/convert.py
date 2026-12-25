"""BaseModel tools."""

import copy
import dataclasses
import inspect
from typing import TYPE_CHECKING, Annotated, Any, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, create_model
from pydantic.fields import FieldInfo

from schemez.docstrings import get_docstring_info
from schemez.helpers import get_object_name
from schemez.introspection import get_resolved_hints, get_signature
from schemez.schema import Schema


if TYPE_CHECKING:
    from agentpool.common_types import AnyCallable


def get_function_model(func: AnyCallable, *, name: str | None = None) -> type[Schema]:
    """Convert a function's signature to a Pydantic model.

    `*args` and `**kwargs` have no field: a call without them is complete.

    Args:
        func: The function to convert (can be method)
        name: Optional name for the model

    Returns:
        Pydantic model representing the function parameters

    Example:
        >>> def greet(name: str, age: int | None = None) -> str:
        ...     '''Greet someone.
        ...     Args:
        ...         name: Person's name
        ...         age: Optional age
        ...     '''
        ...     return f"Hello {name}"
        >>> model = get_function_model(greet)
    """
    sig = get_signature(func)
    hints = get_resolved_hints(func, include_extras=True)
    fields: dict[str, Any] = {}
    description, param_docs = get_docstring_info(func, sig)

    for param_name, param in sig.parameters.items():
        # Skip self/cls for methods
        if param_name in {"self", "cls"}:
            continue
        if param.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}:
            continue

        annotation = hints.get(param_name, Any)
        doc = param_docs.get(param_name)
        if isinstance(param.default, FieldInfo):
            field = copy.copy(param.default)
            if field.description is None and doc is not None:
                field.description = doc
        elif doc is not None and not _has_annotated_description(annotation):
            field = Field(
                default=... if param.default is param.empty else param.default,
                description=doc,
            )
        else:
            field = Field(default=... if param.default is param.empty else param.default)
        fields[param_name] = (annotation, field)
    func_name = get_object_name(func, "unknown")
    model_name = name or f"{func_name}Params"
    return create_model(model_name, **fields, __base__=Schema, __doc__=description)


def get_ctor_basemodel(cls: type) -> type[Schema]:
    """Convert a class constructor to a Pydantic model.

    Args:
        cls: The class whose constructor to convert

    Returns:
        Pydantic model for the constructor parameters

    Example:
        >>> class Person:
        ...     def __init__(self, name: str, age: int | None = None):
        ...         self.name = name
        ...         self.age = age
        >>> model = get_ctor_basemodel(Person)
    """
    if issubclass(cls, BaseModel):
        if issubclass(cls, Schema):
            return cls

        # Create a new Schema-based model with the same fields
        fields: dict[str, Any] = {}
        for field_name, field_info in cls.model_fields.items():
            fields[field_name] = (field_info.annotation, _constructor_field(field_info))

        return create_model(cls.__name__, **fields, __base__=_schema_base(cls.model_config))

    if dataclasses.is_dataclass(cls):
        fields: dict[str, Any] = {}
        hints = get_resolved_hints(cls, include_extras=False)
        for field in dataclasses.fields(cls):
            if not field.init:
                continue
            if isinstance(field.default, FieldInfo):  # of a pydantic dataclass
                info = _constructor_field(field.default)
            elif field.default is not dataclasses.MISSING:
                info = Field(default=field.default)
            elif field.default_factory is not dataclasses.MISSING:
                info = Field(default_factory=field.default_factory)
            else:
                info = Field()
            fields[field.name] = (hints[field.name], info)
        base = _schema_base(getattr(cls, "__pydantic_config__", ConfigDict()))
        return create_model(cls.__name__, __base__=base, **fields)
    return get_function_model(cls.__init__, name=cls.__name__)


def _has_annotated_description(annotation: Any) -> bool:
    """Whether `Annotated[..., Field(description=...)]` already supplies a description."""
    if get_origin(annotation) is not Annotated:
        return False
    return any(
        isinstance(meta, FieldInfo) and meta.description is not None
        for meta in get_args(annotation)[1:]
    )


def _constructor_field(info: FieldInfo) -> FieldInfo:
    """A copy of a field that a dump of the model always has: it's an argument."""
    info = copy.copy(info)
    info.exclude = None
    info.exclude_if = None
    return info


def _schema_base(config: ConfigDict) -> type[Schema]:
    """`Schema` with the settings of a class that say whether fields go by name or alias."""
    names = ("populate_by_name", "validate_by_name", "validate_by_alias")
    settings = {name: config[name] for name in names if name in config}
    if not settings:
        return Schema

    class NamedSchema(Schema):
        model_config = ConfigDict(**settings)

    return NamedSchema


if __name__ == "__main__":

    class Person:
        """Person class."""

        def __init__(self, name: str, age: int | None = None) -> None:
            self.name = name
            self.age = age

        def func_google(self, name: str, age: int | None = None) -> None:
            """Do something."""

    model = get_function_model(Person.func_google)
    instance = model.model_validate({"name": "Test", "age": 30})
    print(instance, isinstance(instance, BaseModel))
