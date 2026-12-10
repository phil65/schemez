"""Python types from OpenAPI schemas."""

from typing import Any, get_args

import pytest

from schemez.openapi.callable_factory import OpenAPICallableFactory


async def _handler(*args: Any) -> dict[str, Any]:
    return {}


def test_additional_properties_true_maps_to_any_values() -> None:
    factory = OpenAPICallableFactory({}, _handler)
    schema = {"type": "object", "additionalProperties": True}
    assert factory.get_type_for_schema(schema) == dict[str, Any]


def test_additional_properties_schema_types_the_values() -> None:
    factory = OpenAPICallableFactory({}, _handler)
    schema = {"type": "object", "additionalProperties": {"type": "integer"}}
    assert get_args(factory.get_type_for_schema(schema).__value__) == (str, int)


async def test_callable_builds_the_request() -> None:
    calls: list[dict[str, Any]] = []

    async def handler(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"ok": True}

    config = {
        "method": "post",
        "path": "/pets/{pet_id}",
        "description": "Update a pet.",
        "parameters": [
            {"name": "pet_id", "in": "path", "required": True, "schema": {"type": "integer"}},
            {"name": "verbose", "in": "query", "schema": {"type": "boolean", "default": False}},
            {"name": "name", "in": "body", "schema": {"type": "string"}},
        ],
        "responses": {"200": {"description": "The pet."}},
    }
    func = OpenAPICallableFactory({}, handler).create_callable("update_pet", config)
    assert func.__name__ == "update_pet"
    assert func.__annotations__["pet_id"] is int
    assert "pet_id: No description (required) (integer)" in (func.__doc__ or "")
    assert await func(pet_id=3, name="Rex") == {"ok": True}
    assert calls == [
        {"method": "post", "path": "/pets/3", "params": {"verbose": False}, "body": {"name": "Rex"}}
    ]
    with pytest.raises(ValueError, match="Missing required parameters: pet_id"):
        await func(name="Rex")


async def test_path_parameters_are_url_encoded() -> None:
    """A value can't change the path: `/`, `?`, `#` and `..` stay inside the segment."""
    paths: list[str] = []

    async def handler(**kwargs: Any) -> dict[str, Any]:
        paths.append(kwargs["path"])
        return {}

    config = {
        "method": "get",
        "path": "/files/{name}",
        "parameters": [{"name": "name", "in": "path", "required": True, "schema": {}}],
    }
    func = OpenAPICallableFactory({}, handler).create_callable("get_file", config)
    await func(name="../admin?x=1#y")
    assert paths == ["/files/..%2Fadmin%3Fx%3D1%23y"]
