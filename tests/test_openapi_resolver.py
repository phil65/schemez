"""OpenAPI $ref resolution: local files, nested and external-internal refs."""

import json
from typing import TYPE_CHECKING, Any

import httpx2
import pytest
from upath import UPath

from schemez.openapi import load_openapi_spec, resolve_openapi_refs


if TYPE_CHECKING:
    from pathlib import Path

HOST = "https://api.example.com"


def _write(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _response_schema(spec: dict) -> dict:
    op = spec["paths"]["/pets"]["get"]
    return op["responses"]["200"]["content"]["application/json"]["schema"]


def test_relative_ref_of_local_spec(tmp_path: Path) -> None:
    _write(
        tmp_path / "schemas.json",
        {
            "Pet": {"type": "object", "properties": {"owner": {"$ref": "#/User"}}},
            "User": {"type": "object", "properties": {"name": {"type": "string"}}},
        },
    )
    api = _write(
        tmp_path / "api.json",
        {
            "openapi": "3.1.0",
            "paths": {
                "/pets": {
                    "get": {
                        "responses": {
                            "200": {
                                "content": {
                                    "application/json": {"schema": {"$ref": "./schemas.json#/Pet"}}
                                }
                            }
                        }
                    }
                }
            },
        },
    )
    schema = _response_schema(load_openapi_spec(api))
    assert schema["type"] == "object"
    # "#/User" inside schemas.json refers to schemas.json, not to the root spec
    assert schema["properties"]["owner"]["properties"]["name"] == {"type": "string"}


def test_nested_internal_refs_resolve_fully() -> None:
    spec = {
        "components": {
            "schemas": {
                "Pet": {"properties": {"owner": {"$ref": "#/components/schemas/User"}}},
                "User": {"properties": {"name": {"type": "string"}}},
            }
        },
        "x": {"$ref": "#/components/schemas/Pet"},
    }
    resolved = resolve_openapi_refs(spec, "http://example.invalid/api.json")
    assert resolved["x"]["properties"]["owner"] == {"properties": {"name": {"type": "string"}}}


def test_cyclic_internal_ref_terminates() -> None:
    spec = {
        "components": {
            "schemas": {"Node": {"properties": {"next": {"$ref": "#/components/schemas/Node"}}}}
        },
        "x": {"$ref": "#/components/schemas/Node"},
    }
    resolved = resolve_openapi_refs(spec, "http://example.invalid/api.json")
    assert resolved["x"]["properties"]["next"] == {"$ref": "#/components/schemas/Node"}


def test_missing_external_document_keeps_ref(tmp_path: Path) -> None:
    spec = {"x": {"$ref": "./missing.json#/Pet"}}
    resolved = resolve_openapi_refs(spec, (tmp_path / "api.json").as_uri())
    assert resolved["x"] == {"$ref": "./missing.json#/Pet"}


def test_shared_ref_resolved_once() -> None:
    spec = {
        "components": {"schemas": {"Big": {"properties": {"a": {"type": "string"}}}}},
        "x": [{"$ref": "#/components/schemas/Big"} for _ in range(3)],
    }
    resolved = resolve_openapi_refs(spec, "http://example.invalid/api.json")
    assert resolved["x"][0] is resolved["x"][1]
    assert resolved["x"][0] == {"properties": {"a": {"type": "string"}}}


def test_mutually_recursive_clique_resolves_in_linear_time() -> None:
    """Mutually recursive schemas are memoized instead of expanding exponentially."""
    n = 12
    schemas = {
        f"S{i}": {"properties": {f"p{j}": {"$ref": f"#/components/schemas/S{j}"} for j in range(n)}}
        for i in range(n)
    }
    resolved = resolve_openapi_refs({"components": {"schemas": schemas}}, "file:///spec.json")
    assert set(resolved["components"]["schemas"]) == set(schemas)


def test_percent_encoded_json_pointer_ref() -> None:
    """URI-encoded characters like `%7B` / `%7D` / `%20` in `$ref` pointers resolve."""
    param = {"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}
    spec = {
        "openapi": "3.0.3",
        "paths": {
            "/users/{id}": {"get": {"parameters": [param], "responses": {}}},
            "/users/{id}/posts": {
                "get": {
                    "parameters": [{"$ref": "#/paths/~1users~1%7Bid%7D/get/parameters/0"}],
                    "responses": {},
                }
            },
        },
    }
    resolved = resolve_openapi_refs(spec, "file:///spec.json")
    assert resolved["paths"]["/users/{id}/posts"]["get"]["parameters"] == [param]


def _serve(monkeypatch: pytest.MonkeyPatch, documents: dict[str, Any]) -> None:
    """Answer requests with these documents, or with a redirect if one is a string."""

    def handle_request(self: Any, request: httpx2.Request) -> httpx2.Response:
        document = documents.get(request.url.path)
        if document is None:
            return httpx2.Response(404, request=request)
        if isinstance(document, str):
            return httpx2.Response(302, headers={"Location": document}, request=request)
        return httpx2.Response(200, text=json.dumps(document), request=request)

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", handle_request)


def _schemas(**schemas: str) -> dict[str, Any]:
    refs = {name: {"$ref": ref} for name, ref in schemas.items()}
    return {"openapi": "3.1.0", "paths": {}, "components": {"schemas": refs}}


def _load_schemas(spec: Any) -> dict[str, Any]:
    return load_openapi_spec(spec)["components"]["schemas"]


@pytest.fixture
def local_file(tmp_path: Path) -> Path:
    return _write(tmp_path / "local.json", {"title": "local"})


def test_refs_of_a_remote_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(
        monkeypatch,
        {
            "/v1/spec.json": _schemas(a="pets.json", b="/pets.json", c="HTTPS://api.example.com/p"),
            "/v1/pets.json": {"title": "a"},
            "/pets.json": "/moved.json",
            "/moved.json": {"title": "b"},
            "/p": {"title": "c"},
        },
    )
    for url in (f"{HOST}/v1/spec.json", f"{HOST}/v1/spec.json".replace("https", "HTTPS")):
        schemas = _load_schemas(url)
        assert schemas == {"a": {"title": "a"}, "b": {"title": "b"}, "c": {"title": "c"}}


def test_remote_spec_has_no_refs_to_local_files(
    monkeypatch: pytest.MonkeyPatch, local_file: Path
) -> None:
    """Whether they are in the spec itself, in another document or behind a redirect."""
    other = UPath("memory://schemez-test/local.json")
    other.parent.mkdir(parents=True, exist_ok=True)
    other.write_text("title: local")
    uri = local_file.as_uri()
    refs = {
        "url": uri,
        "upper_case": uri.replace("file", "FILE"),
        "short": uri.replace("file://", "file:"),
        "path": str(local_file),
        "chained": f"http::{uri}",
        "local": uri.replace("file", "local"),
        "other": str(other),
    }
    _serve(
        monkeypatch,
        {
            "/spec.json": _schemas(**refs, nested="nested.json", redirect="redirect.json"),
            "/nested.json": {"properties": {"a": {"$ref": uri}}},
            "/redirect.json": uri,
            "/moved.json": f"{HOST}/spec.json",
        },
    )
    expected = {name: {"$ref": ref} for name, ref in refs.items()}
    expected["nested"] = {"properties": {"a": {"$ref": uri}}}
    expected["redirect"] = {"$ref": "redirect.json"}
    assert _load_schemas(f"{HOST}/spec.json") == expected
    assert _load_schemas(f"{HOST}/moved.json") == expected


def test_local_spec_has_refs_to_local_and_remote_documents(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, local_file: Path
) -> None:
    """The remote ones don't get the local file, although it is loaded already."""
    uri = local_file.as_uri()
    remote = {"title": "remote", "allOf": [{"$ref": uri}], "items": {"$ref": uri}}
    _serve(monkeypatch, {"/remote.json": remote})
    refs = {"a": "local.json", "b": uri, "c": str(local_file), "d": f"{HOST}/remote.json"}
    schemas = _load_schemas(_write(tmp_path / "spec.json", _schemas(**refs)))
    local = {"title": "local"}
    assert schemas == {"a": local, "b": local, "c": local, "d": remote}


def test_document_of_another_file_system() -> None:
    """It has refs to documents there, with the whole URL."""
    root = UPath("memory://schemez-refs")
    root.mkdir(parents=True, exist_ok=True)
    (root / "pet.json").write_text('{"title": "pet"}')
    refs = {"a": "memory://schemez-refs/pet.json", "b": "file:///pet.json"}
    spec = resolve_openapi_refs(_schemas(**refs), "memory://schemez-refs/spec.json")
    assert spec["components"]["schemas"] == {"a": {"title": "pet"}, "b": {"$ref": refs["b"]}}


@pytest.mark.parametrize("tag", ["!ENV HOME", "!include local.json"])
def test_tags_work_in_local_documents_only(
    monkeypatch: pytest.MonkeyPatch, local_file: Path, tag: str
) -> None:
    monkeypatch.chdir(local_file.parent)
    monkeypatch.setenv("HOME", "local")
    text = f"openapi: 3.1.0\npaths: {{}}\nx-tag: {tag}\n"

    def handle_request(self: Any, request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, text=text, request=request)

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", handle_request)
    with pytest.raises(Exception, match="could not determine a constructor"):
        load_openapi_spec(f"{HOST}/spec.yaml")
    spec = local_file.parent / "spec.json"
    ref = {"$ref": f"{HOST}/spec.yaml"}
    assert _load_schemas(_write(spec, _schemas(a=ref["$ref"]))) == {"a": ref}
    spec = local_file.parent / "spec.yaml"
    spec.write_text(text)
    assert load_openapi_spec(spec)["x-tag"] in ("local", {"title": "local"})
