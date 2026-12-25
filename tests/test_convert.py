"""Models from functions and constructors (``schemez.convert``)."""

from dataclasses import dataclass, field
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError
import pydantic.dataclasses
import pytest

from schemez import Schema


def test_variable_arguments_are_no_fields() -> None:
    def func(a: int, *args: int, b: str = "x", **kwargs: str) -> None: ...

    model = Schema.for_function(func)
    assert {k: v.is_required() for k, v in model.model_fields.items()} == {"a": True, "b": False}
    assert model.model_validate({"a": 1}).model_dump() == {"a": 1, "b": "x"}


def test_optional_parameters_accept_none() -> None:
    def func(a: int | None, b: int | None = None, c: int | str | None = 1) -> None: ...

    model = Schema.for_function(func)
    assert model.model_fields["a"].is_required()
    instance = model.model_validate({"a": None})
    assert instance.model_dump() == {"a": None, "b": None, "c": 1}
    assert model.model_validate(instance.model_dump()) == instance
    with pytest.raises(ValidationError):
        model.model_validate({"a": "x"})


def test_dataclass_defaults() -> None:
    @dataclass
    class Conf:
        name: str
        port: int = 5
        note: str | None = None
        tags: list[str] = field(default_factory=lambda: ["a"])
        cached: int = field(default=0, init=False)

    model = Schema.for_class_ctor(Conf)
    instance = model.model_validate({"name": "x"})
    data = instance.model_dump()
    assert data == {"name": "x", "port": 5, "note": None, "tags": ["a"]}
    assert Conf(**data) == Conf("x")
    assert model.model_validate({"name": "y"}).model_dump()["tags"] is not data["tags"]
    with pytest.raises(ValidationError, match="name"):
        model.model_validate({})


def test_pydantic_model_keeps_its_fields() -> None:
    class Conf(BaseModel):
        name: str = Field(min_length=2, description="The name")
        tags: list[str] = Field(default_factory=list)
        user_id: int = Field(default=1, alias="userId", gt=0)

    model = Schema.for_class_ctor(Conf)
    assert issubclass(model, Schema)
    schema, original = model.model_json_schema(), Conf.model_json_schema()
    assert schema["properties"] == original["properties"]
    assert schema["required"] == original["required"]
    data = {"name": "ab", "userId": 3}
    assert model.model_validate(data).model_dump() == Conf(**data).model_dump()  # ty: ignore[invalid-argument-type]
    for wrong in ({"name": "a"}, {"name": "ab", "userId": 0}):
        with pytest.raises(ValidationError):
            model.model_validate(wrong)


def test_pydantic_dataclass_keeps_its_fields() -> None:
    @pydantic.dataclasses.dataclass
    class Conf:
        name: str
        port: int = Field(default=5, description="The port")
        tags: list[str] = Field(default_factory=lambda: ["a"])
        cached: int = Field(default=0, init=False)
        size: int = Field(gt=0, kw_only=True)

    model = Schema.for_class_ctor(Conf)
    schema = model.model_json_schema()
    assert schema["required"] == ["name", "size"]
    assert schema["properties"]["port"]["default"] == 5  # noqa: PLR2004
    assert schema["properties"]["port"]["description"] == "The port"
    data = model.model_validate({"name": "x", "size": 1}).model_dump()
    assert data == {"name": "x", "port": 5, "tags": ["a"], "size": 1}
    for wrong in ({"name": "x"}, {"name": "x", "size": 0}):
        with pytest.raises(ValidationError, match="size"):
            model.model_validate(wrong)


def test_excluded_fields_are_dumped() -> None:
    """The dump has the arguments of the constructor."""

    class Conf(BaseModel):
        key: str = Field(exclude=True)
        note: str = Field(default="", exclude=True)
        size: int = Field(default=1, exclude_if=lambda size: size == 0)

    data = {"key": "k", "note": "n", "size": 0}
    model = Schema.for_class_ctor(Conf)
    assert model.model_validate(data).model_dump() == data
    assert Conf.model_fields["note"].exclude


def test_fields_go_by_name_as_in_the_original() -> None:
    class Conf(BaseModel):
        model_config = ConfigDict(populate_by_name=True)

        user_id: int = Field(alias="userId")

    @pydantic.dataclasses.dataclass(config=ConfigDict(validate_by_name=True))
    class DataConf:
        user_id: int = Field(alias="userId")

    for cls in (Conf, DataConf):
        model = Schema.for_class_ctor(cls)
        for data in ({"user_id": 1}, {"userId": 1}):
            assert model.model_validate(data).model_dump() == {"user_id": 1}
        with pytest.raises(ValidationError, match="extra"):
            model.model_validate({"user_id": 1, "other": 2})


def test_for_function_keeps_field_defaults_and_annotated_descriptions() -> None:
    def search(
        query: Annotated[str, Field(description="The query")],
        limit: int = Field(10, le=50),
    ) -> None: ...

    model = Schema.for_function(search)
    instance = model(query="x")
    assert instance.model_dump() == {"query": "x", "limit": 10}
    assert model.model_fields["query"].description == "The query"
    with pytest.raises(ValidationError):
        model(query="x", limit=100)
