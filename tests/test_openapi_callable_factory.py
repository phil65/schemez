"""Python types from OpenAPI schemas."""

from datetime import UTC, datetime
from typing import Any, get_args

import httpx2
import pytest

from schemez import create_schema
from schemez.openapi.callable_factory import OpenAPICallableFactory
from schemez.openapi.loader import parse_operations
from schemez.openapi.resolver import resolve_openapi_refs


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
    """`/`, `?` and `#` in a value don't end the segment."""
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


@pytest.mark.parametrize(
    ("value", "path"),
    [
        (".", "/files/%2E/tags/%2E%2E"),
        ("..", "/files/%2E%2E/tags/...."),
        ("...", "/files/.../tags/......"),
        ("a..b", "/files/a..b/tags/a..ba..b"),
        ("%2e%2e", "/files/%252e%252e/tags/%252e%252e%252e%252e"),
    ],
)
async def test_dots_in_the_path_are_encoded(value: Any, path: str) -> None:
    """A `..` would lead to another operation: clients resolve it before they send."""

    async def handler(path: str, **kwargs: Any) -> dict[str, Any]:
        return {"path": path, "sent": httpx2.URL("http://host").join(path).raw_path.decode()}

    names = ("name", "a", "b")
    config = {
        "method": "delete",
        "path": "/files/{name}/tags/{a}{b}",
        "parameters": [{"name": name, "in": "path", "required": True} for name in names],
    }
    func = OpenAPICallableFactory({}, handler).create_callable("delete_tag", config)
    assert await func(**dict.fromkeys(names, value)) == {"path": path, "sent": path}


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


def test_recursive_schemas_do_not_recurse_infinitely() -> None:
    def ref(name: str) -> dict[str, str]:
        return {"$ref": f"#/components/schemas/{name}"}

    schemas = {
        "Category": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "children": {"type": "array", "items": ref("Category")},
            },
        },
        "Json": {"oneOf": [{"type": "string"}, {"type": "array", "items": ref("Json")}]},
        "Folder": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "parent": ref("Folder")},
        },
    }

    def post(schema: dict[str, Any]) -> dict[str, Any]:
        return {
            "post": {
                "requestBody": {"content": {"application/json": {"schema": schema}}},
                "responses": {},
            }
        }

    spec = resolve_openapi_refs(
        {
            "openapi": "3.0.3",
            "paths": {
                "/categories": post(ref("Category")),
                "/values": post({"type": "object", "properties": {"value": ref("Json")}}),
                "/folders": post(ref("Folder")),
            },
            "components": {"schemas": schemas},
        },
        "file:///spec.json",
    )
    factory = OpenAPICallableFactory(spec["components"]["schemas"], _handler)
    ops = parse_operations(spec["paths"])
    assert set(
        factory.create_callable("post_categories", ops["post_categories"]).__annotations__
    ) == {
        "name",
        "children",
        "return",
    }
    assert set(factory.create_callable("post_values", ops["post_values"]).__annotations__) == {
        "value",
        "return",
    }
    assert set(factory.create_callable("post_folders", ops["post_folders"]).__annotations__) == {
        "name",
        "parent",
        "return",
    }
    folder_schema = factory.create_schema("post_folders", ops["post_folders"])
    assert set(folder_schema.parameters["properties"]) == {"name", "parent"}
    assert "$defs" in folder_schema.parameters


async def test_swagger2_raw_body_and_jsonable_path_and_body_values() -> None:
    calls: list[dict[str, Any]] = []

    async def handler(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return kwargs

    pet = {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}}
    paths = {
        "/pets": {
            "post": {
                "operationId": "add_pet",
                "parameters": [{"in": "body", "name": "pet", "schema": pet}],
                "responses": {},
            }
        },
        "/events/{when}/{active}/{ids}": {
            "post": {
                "operationId": "send_event",
                "parameters": [
                    {
                        "name": "when",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string", "format": "date-time"},
                    },
                    {
                        "name": "active",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "boolean"},
                    },
                    {
                        "name": "ids",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "array", "items": {"type": "integer"}},
                    },
                ],
                "requestBody": {
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "at": {"type": "string", "format": "date-time"},
                                    "data": {"type": "string", "format": "byte"},
                                },
                            }
                        }
                    }
                },
                "responses": {},
            }
        },
    }
    ops = parse_operations(paths)
    factory = OpenAPICallableFactory({}, handler)
    add_pet = factory.create_callable("add_pet", ops["add_pet"])
    await add_pet(pet={"name": "Rex"})
    assert calls[-1]["body"] == {"name": "Rex"}

    send_event = factory.create_callable("send_event", ops["send_event"])
    dt = datetime(2026, 1, 1, tzinfo=UTC)
    await send_event(when=dt, active=True, ids=[1, 2], at=dt, data=b"hi")
    assert calls[-1]["path"] == "/events/2026-01-01T00%3A00%3A00Z/true/1,2"
    assert calls[-1]["body"] == {"at": "2026-01-01T00:00:00Z", "data": "aGk="}


def test_create_schema_for_openapi_operation() -> None:
    parameters = [
        {"name": "query", "in": "query", "required": True, "schema": {"type": "string"}},
        {"name": "X-Request-Id", "in": "header", "required": False, "schema": {"type": "string"}},
    ]
    paths = {
        "/search": {
            "get": {"operationId": "search", "parameters": parameters[:1], "responses": {}}
        },
        "/hdr": {"get": {"operationId": "hdr", "parameters": parameters, "responses": {}}},
    }
    ops = parse_operations(paths)
    factory = OpenAPICallableFactory({}, _handler)
    search_fn = factory.create_callable("search", ops["search"])
    for mode in ("simple", "jsonschema", "openai"):
        schema = create_schema(search_fn, mode=mode)
        assert list(schema.parameters["properties"]) == ["query"]
        assert schema.required == ["query"]

    hdr_schema = factory.create_schema("hdr", ops["hdr"])
    assert list(hdr_schema.parameters["properties"]) == ["query", "X-Request-Id"]
    assert hdr_schema.required == ["query"]


async def test_non_object_request_bodies_are_sent_whole() -> None:
    """Arrays, oneOf and plain values have no properties: send one `body` argument."""
    calls: list[dict[str, Any]] = []

    async def handler(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return kwargs

    def post(op_id: str, schema: dict[str, Any], *, required: bool = True) -> dict[str, Any]:
        body = {"required": required, "content": {"application/json": {"schema": schema}}}
        return {"post": {"operationId": op_id, "requestBody": body, "responses": {}}}

    obj = {"type": "object", "properties": {"name": {"type": "string"}}}
    paths = {
        "/array": post("array", {"type": "array", "items": {"type": "string"}}),
        "/one_of": post("one_of", {"oneOf": [obj, {"type": "string"}]}, required=False),
        "/text": post("text", {"type": "string"}),
    }
    ops = parse_operations(paths)
    factory = OpenAPICallableFactory({}, handler)

    for op_id in ("array", "one_of", "text"):
        assert [(p["name"], p["in"]) for p in ops[op_id]["parameters"]] == [("body", "body")]
    assert ops["array"]["parameters"][0]["required"] is True
    assert ops["one_of"]["parameters"][0]["required"] is False

    array_fn = factory.create_callable("array", ops["array"])
    assert (await array_fn(body=["a", "b"]))["body"] == ["a", "b"]
    with pytest.raises(ValueError, match="body"):
        await array_fn()
    one_of_fn = factory.create_callable("one_of", ops["one_of"])
    assert (await one_of_fn(body="x"))["body"] == "x"
    assert (await one_of_fn())["body"] is None


def test_raw_body_name_does_not_clash_with_a_parameter() -> None:
    paths = {
        "/items/{body}": {
            "put": {
                "operationId": "put_item",
                "parameters": [
                    {"name": "body", "in": "path", "required": True, "schema": {"type": "string"}}
                ],
                "requestBody": {
                    "content": {"application/json": {"schema": {"type": "array", "items": {}}}}
                },
                "responses": {},
            }
        }
    }
    names = [p["name"] for p in parse_operations(paths)["put_item"]["parameters"]]
    assert names == ["body", "body_2"]
