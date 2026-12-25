"""OpenAPI spec loading and operation parsing (``schemez.openapi.loader``)."""

import json
from typing import TYPE_CHECKING, Any

import pytest


pytest.importorskip("httpx2")
pytest.importorskip("yamling")

from schemez.openapi import load_openapi_spec, parse_operations


if TYPE_CHECKING:
    from pathlib import Path


def test_path_level_parameters_apply_to_every_operation() -> None:
    """Parameters declared on the path item belong to each of its operations."""
    pet_id = {"name": "pet_id", "in": "path", "required": True, "schema": {"type": "integer"}}
    paths = {
        "/pets/{pet_id}": {
            "parameters": [pet_id],
            "get": {"operationId": "get_pet"},
            "delete": {
                "operationId": "delete_pet",
                "parameters": [
                    {
                        "name": "pet_id",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string"},
                    },
                    {"name": "force", "in": "query", "schema": {"type": "boolean"}},
                ],
            },
        }
    }
    operations = parse_operations(paths)
    assert operations["get_pet"]["parameters"] == [pet_id]
    delete_params = operations["delete_pet"]["parameters"]
    assert [(p["name"], p["schema"]["type"]) for p in delete_params] == [
        ("pet_id", "string"),
        ("force", "boolean"),
    ]
    assert "parameters" not in operations  # the path-level key is no operation


def test_parse_operations_generates_ids_and_body_params() -> None:
    paths = {
        "/pets": {
            "post": {
                "requestBody": {
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {"name": {"type": "string"}},
                                "required": ["name"],
                            }
                        }
                    }
                },
            },
            "head": {"operationId": "ignored"},
        }
    }
    operations = parse_operations(paths)
    assert list(operations) == ["post_pets"]
    (param,) = operations["post_pets"]["parameters"]
    assert param["in"] == "body"
    assert param["required"] is True


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
def test_load_openapi_spec_from_file_resolves_refs(tmp_path: Path, suffix: str) -> None:
    (tmp_path / "schemas.yaml").write_text("Pet:\n  type: object\n  title: Pet\n")
    spec = {
        "openapi": "3.0.0",
        "info": {"title": "t", "version": "1"},
        "paths": {},
        "components": {"schemas": {"Pet": {"$ref": "./schemas.yaml#/Pet"}}},
    }
    path = tmp_path / f"api{suffix}"
    path.write_text(json.dumps(spec))
    loaded = load_openapi_spec(path)
    assert loaded["components"]["schemas"]["Pet"] == {"type": "object", "title": "Pet"}


def test_yaml_spec_cannot_construct_python_objects(tmp_path: Path) -> None:
    """Specs (and their external refs) are untrusted: the YAML loader must be safe."""
    spec = tmp_path / "spec.yaml"
    spec.write_text("openapi: 3.0.0\ninfo: !!python/object/apply:os.getpid []\npaths: {}\n")
    with pytest.raises(Exception, match="python/object"):
        load_openapi_spec(spec)


def test_yaml_external_ref_cannot_construct_python_objects(tmp_path: Path) -> None:
    (tmp_path / "pet.yaml").write_text("type: !!python/object/apply:os.getpid []\n")
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "openapi: 3.0.0\ninfo: {title: t, version: '1'}\npaths: {}\n"
        "components:\n  schemas:\n    Pet:\n      $ref: pet.yaml\n"
    )
    loaded = load_openapi_spec(spec)
    assert not isinstance(loaded["components"]["schemas"]["Pet"].get("type"), int)


def _body_params(schema: dict[str, Any]) -> list[dict[str, Any]]:
    body = {"required": True, "content": {"application/json": {"schema": schema}}}
    paths = {"/pets": {"post": {"operationId": "add_pet", "requestBody": body}}}
    return parse_operations(paths)["add_pet"]["parameters"]


def test_request_body_with_all_of() -> None:
    """The usual way to extend a schema: base and extension both give parameters."""
    base = {
        "type": "object",
        "required": ["name"],
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    }
    extended = {"allOf": [base, {"properties": {"tag": {"type": "string"}}}]}
    schema = {
        "allOf": [extended, {"required": ["age"], "properties": {"age": {"minimum": 0}}}],
        "properties": {"owner": {"allOf": [{"type": "string"}], "description": "The owner"}},
    }
    params = _body_params(schema)
    assert {p["name"]: (p["required"], p["schema"]) for p in params} == {
        "owner": (False, {"type": "string", "description": "The owner"}),
        "name": (True, {"type": "string"}),
        "age": (True, {"type": "integer", "minimum": 0}),
        "tag": (False, {"type": "string"}),
    }
    assert {p["in"] for p in params} == {"body"}


_NAMED = {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}}


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({"properties": None}, {}),
        ({"allOf": [_NAMED, {"properties": None}]}, {"name": True}),
        ({"properties": None, "required": True, "allOf": [_NAMED]}, {"name": True}),
        ({"properties": {"owner": {"required": True, "allOf": [_NAMED]}}}, {"owner": False}),
    ],
)
def test_mistakes_in_a_request_body(schema: dict[str, Any], expected: dict[str, bool]) -> None:
    """An empty `properties:` or `required: true` must not make the whole spec fail."""
    params = _body_params(schema)
    assert {p["name"]: p["required"] for p in params} == expected
    assert all(p["schema"]["type"] in {"string", "object"} for p in params)


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "array", "items": {"type": "string"}},
        {"oneOf": [{"type": "string"}, {"type": "integer"}]},
        {"allOf": [{"$ref": "#/components/schemas/Cyclic"}]},
    ],
)
def test_unsupported_request_body_is_logged(
    schema: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    assert _body_params(schema) == []
    assert "add_pet has no body" in caplog.text


@pytest.mark.parametrize(
    "content_type",
    [
        "application/json",
        "application/json; charset=utf-8",
        "application/merge-patch+json",
        "*/*",
        "application/x-www-form-urlencoded",
    ],
)
def test_request_body_accepts_non_exact_json_and_form_media_types(content_type: str) -> None:
    pet = {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}}
    paths = {
        "/pets": {
            "post": {
                "operationId": "add_pet",
                "requestBody": {"content": {content_type: {"schema": pet}}},
                "responses": {},
            }
        }
    }
    params = parse_operations(paths)["add_pet"]["parameters"]
    assert [p["name"] for p in params] == ["name"]


def test_readonly_body_fields_are_excluded_and_summary_is_fallback_description() -> None:
    schema = {
        "type": "object",
        "required": ["id", "name"],
        "properties": {
            "id": {"type": "integer", "readOnly": True},
            "name": {"type": "string"},
        },
    }
    paths = {
        "/pets": {
            "post": {
                "operationId": "add_pet",
                "summary": "Add a pet",
                "requestBody": {"content": {"application/json": {"schema": schema}}},
                "responses": {},
            }
        }
    }
    config = parse_operations(paths)["add_pet"]
    assert config["description"] == "Add a pet"
    assert [p["name"] for p in config["parameters"]] == ["name"]


def test_generated_operation_ids_are_sanitized_and_unique() -> None:
    plain = {"get": {"responses": {}}}
    ops = parse_operations({"/a/b": plain, "/a_b": plain, "/users/{id}": plain})
    assert list(ops) == ["get_a_b", "get_a_b_2", "get_users_id"]
