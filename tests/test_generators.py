"""Test data generation from JSON schema."""

from datetime import date, datetime, time, timedelta
import ipaddress
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, HttpUrl, TypeAdapter, create_model
import pytest

from schemez import Schema
from schemez.generators import SchemaDataGenerator


@pytest.mark.parametrize("const", [0, False, "", None])
def test_falsy_const_is_used(const: object) -> None:
    generator = SchemaDataGenerator({"const": const})
    assert generator.generate() == const
    assert generator.generate_maximal() == const


class _Leaf(BaseModel):
    type: Literal["leaf"] = "leaf"
    name: str


class _Pair(BaseModel):
    type: Literal["pair"] = "pair"
    left: _Node
    right: _Node


type _Node = Annotated[_Leaf | _Pair, Field(discriminator="type")]


def test_recursive_discriminated_unions_generate_valid_data() -> None:
    """Pydantic writes discriminated unions as `oneOf`; recursive members must terminate."""
    schema = _Pair.model_json_schema()
    assert "oneOf" in schema["$defs"]["_Node"]
    for seed in range(5):
        generator = SchemaDataGenerator(schema, seed=seed)
        for data in (generator.generate(), generator.generate_maximal()):
            # The discriminator is emitted although it has a default (not "required").
            assert data["type"] == "pair"
            assert data["left"]["type"] == "leaf"
            _Pair.model_validate(data)
    TypeAdapter(_Node).validate_python(SchemaDataGenerator(_Leaf.model_json_schema()).generate())


def test_schema_without_finite_instance_is_a_clear_error() -> None:
    loop = {
        "type": "object",
        "properties": {"child": {"$ref": "#/$defs/Loop"}},
        "required": ["child"],
    }
    schema = {"$ref": "#/$defs/Loop", "$defs": {"Loop": loop}}
    with pytest.raises(ValueError, match="no finite instance"):
        SchemaDataGenerator(schema).generate()
    union_loop = {"oneOf": [{"$ref": "#/$defs/Loop"}]}
    schema = {
        "$ref": "#/$defs/Loop",
        "$defs": {"Loop": {**loop, "properties": {"child": union_loop}}},
    }
    with pytest.raises(ValueError, match="no finite instance"):
        SchemaDataGenerator(schema).generate_maximal()


class _Tree(BaseModel):
    name: str
    kids: list[_Tree]
    named: dict[str, _Tree]


def test_required_recursive_containers_stay_empty() -> None:
    """`kids: list[Tree]` has a finite instance (an empty list): no "no finite instance"."""
    schema = _Tree.model_json_schema()
    for seed in range(3):
        generator = SchemaDataGenerator(schema, seed=seed)
        for data in (
            generator.generate(),
            generator.generate_minimal(),
            generator.generate_maximal(),
        ):
            assert data["kids"] == []
            assert data["named"] == {}
            _Tree.model_validate(data)


def test_recursive_items_required_by_min_items_are_an_error() -> None:
    node = {
        "type": "object",
        "properties": {"kids": {"type": "array", "items": {"$ref": "#/$defs/N"}, "minItems": 1}},
        "required": ["kids"],
    }
    schema = {"$ref": "#/$defs/N", "$defs": {"N": node}}
    with pytest.raises(ValueError, match="no finite instance"):
        SchemaDataGenerator(schema).generate()
    with pytest.raises(ValueError, match="no finite instance"):
        SchemaDataGenerator(schema).generate_maximal()


@pytest.mark.parametrize(
    "limits",
    [
        {"gt": 0, "lt": 1},
        {"gt": 0.5, "lt": 1.5},
        {"gt": 0, "lt": 0.5},
        {"gt": 0, "le": 0.5},
        {"ge": 0.2, "lt": 0.5},
        {"ge": 0.2, "le": 0.5},
        {"ge": 0.5, "le": 0.5},
        {"ge": 0, "le": 1.5},
        {"gt": -1, "lt": 0.5},
        {"gt": 0, "lt": 2},
        {"gt": 0.5},
        {"lt": 0.5},
    ],
)
def test_floats_are_in_range(limits: dict[str, float]) -> None:
    adapter: TypeAdapter[float] = TypeAdapter(Annotated[float, Field(**limits)])  # ty: ignore[invalid-argument-type]
    schema = adapter.json_schema()
    adapter.validate_python(SchemaDataGenerator(schema).generate_maximal())
    for seed in range(5):
        value = SchemaDataGenerator(schema, seed=seed).generate()
        assert isinstance(value, float)
        adapter.validate_python(value)


def test_floats_with_wide_limits_are_like_integers() -> None:
    schema = {"type": "number", "minimum": 1, "maximum": 3}
    values = [SchemaDataGenerator(schema, seed=seed).generate() for seed in range(4)]
    assert values == [1, 2, 3, 1]
    assert SchemaDataGenerator(schema).generate_maximal() == 3  # noqa: PLR2004


@pytest.mark.parametrize(
    "field_type",
    [
        date,
        datetime,
        time,
        timedelta,
        UUID,
        HttpUrl,
        ipaddress.IPv4Address,
        ipaddress.IPv6Address,
        Annotated[str, Field(max_length=5)],
        Annotated[str, Field(min_length=3, max_length=5)],
        Annotated[int, Field(multiple_of=7, ge=1)],
        Annotated[float, Field(multiple_of=0.5, gt=0.0, lt=3.0)],
        dict[UUID, int],
    ],
)
@pytest.mark.parametrize("mode", ["minimal", "default", "maximal"])
def test_generate_test_data_handles_formats_lengths_multiples_and_property_names(
    field_type: object,
    mode: Literal["minimal", "default", "maximal"],
) -> None:
    model = create_model("Model", __base__=Schema, value=(field_type, ...))
    instance = model.generate_test_data(mode=mode)
    assert instance is not None
