"""Python types from OpenAPI schemas."""

from typing import Any, get_args

import pytest

from schemez.openapi.callable_factory import OpenAPICallableFactory
from schemez.openapi.loader import parse_operations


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


_LIST_CONFIG = {
    "method": "get",
    "path": "/pets",
    "parameters": [
        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
        {"name": "tag", "in": "query", "schema": {"type": "string"}},
        {"name": "X-Trace", "in": "header", "schema": {"type": "string"}},
        {"name": "session", "in": "cookie", "schema": {"type": "string"}},
    ],
}


async def test_none_arguments_are_not_sent() -> None:
    calls: list[dict[str, Any]] = []

    async def handler(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {}

    config = {
        "method": "post",
        "path": "/pets",
        "parameters": [
            {"name": "limit", "in": "query", "schema": {"type": "integer"}},
            {"name": "name", "in": "body", "schema": {"type": "string"}},
            {"name": "X-Trace", "in": "header", "schema": {"type": "string"}},
        ],
    }
    func = OpenAPICallableFactory({}, handler).create_callable("add_pet", config)
    await func(limit=None, name=None, **{"X-Trace": None})
    assert calls == [{"method": "post", "path": "/pets", "params": {}, "body": None}]


async def test_required_parameter_passed_as_none_is_missing() -> None:
    config = {
        "method": "get",
        "path": "/pets/{pet_id}",
        "parameters": [{"name": "pet_id", "in": "path", "required": True, "schema": {}}],
    }
    func = OpenAPICallableFactory({}, _handler).create_callable("get_pet", config)
    with pytest.raises(ValueError, match="Missing required parameters: pet_id"):
        await func(pet_id=None)


async def test_header_and_cookie_parameters_reach_the_handler() -> None:
    calls: list[dict[str, Any]] = []

    async def handler(
        method: str,
        path: str,
        params: dict[str, Any],
        body: dict[str, Any] | None,
        headers: dict[str, Any] | None = None,
        cookies: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        calls.append({"params": params, "headers": headers, "cookies": cookies})
        return {}

    func = OpenAPICallableFactory({}, handler).create_callable("list_pets", _LIST_CONFIG)
    await func(limit=5, **{"X-Trace": "abc", "session": "s1"})
    await func(limit=5)
    assert calls == [
        {"params": {"limit": 5}, "headers": {"X-Trace": "abc"}, "cookies": {"session": "s1"}},
        {"params": {"limit": 5}, "headers": None, "cookies": None},
    ]


async def test_path_level_header_parameters_are_sent() -> None:
    calls: list[dict[str, Any]] = []

    async def handler(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {}

    paths = {
        "/pets": {
            "parameters": [{"name": "X-Tenant", "in": "header", "required": True, "schema": {}}],
            "get": {"operationId": "list_pets"},
        }
    }
    config = parse_operations(paths)["list_pets"]
    func = OpenAPICallableFactory({}, handler).create_callable("list_pets", config)
    await func(**{"X-Tenant": "t1"})
    assert calls == [
        {
            "method": "get",
            "path": "/pets",
            "params": {},
            "body": None,
            "headers": {"X-Tenant": "t1"},
        }
    ]


async def test_old_style_handler_still_works() -> None:
    """A handler without `headers` / `cookies` arguments keeps working (they are dropped)."""
    calls: list[tuple[Any, ...]] = []

    async def handler(
        method: str, path: str, params: dict[str, Any], body: dict[str, Any] | None
    ) -> dict[str, Any]:
        calls.append((method, path, params, body))
        return {"ok": True}

    func = OpenAPICallableFactory({}, handler).create_callable("list_pets", _LIST_CONFIG)
    assert await func(limit=2, tag=None, **{"X-Trace": "abc", "session": "s1"}) == {"ok": True}
    assert calls == [("get", "/pets", {"limit": 2}, None)]


def test_response_codes_may_be_numbers() -> None:
    """YAML reads an unquoted `200:` as an int."""
    responses = {200: {"description": "The pets"}, 404: {"description": "Nothing"}}
    paths = {"/pets": {"get": {"operationId": "list_pets", "responses": responses}}}
    config = parse_operations(paths)["list_pets"]
    func = OpenAPICallableFactory({}, _handler).create_callable("list_pets", config)
    assert "The pets" in (func.__doc__ or "")
    assert "Nothing" not in (func.__doc__ or "")
