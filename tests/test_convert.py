"""Models from functions and constructors (``schemez.convert``)."""

from dataclasses import dataclass, field

from pydantic import BaseModel, Field, ValidationError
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
