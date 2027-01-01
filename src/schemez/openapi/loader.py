"""OpenAPI spec loading and parsing utilities."""

import re
from typing import TYPE_CHECKING, Any

import anyenv
import httpx2
from upath import UPath

from schemez.helpers import unique_name
from schemez.jsonschema_utils import merge_schemas
from schemez.log import get_logger
from schemez.openapi.resolver import is_http, parse_yaml, resolve_openapi_refs


if TYPE_CHECKING:
    from upath.types import JoinablePathLike


logger = get_logger(__name__)


def load_openapi_spec(url_or_path: JoinablePathLike, timeout: float = 30.0) -> dict[str, Any]:
    """Load and fully dereference an OpenAPI spec.

    Args:
        url_or_path: URL or path to the OpenAPI spec.
        timeout: HTTP timeout for fetching.

    Returns:
        Fully dereferenced OpenAPI spec.
    """
    if is_http(path_str := str(url_or_path)):
        response = httpx2.get(path_str, follow_redirects=True, timeout=timeout)
        response.raise_for_status()
        content = response.text
        base_url = path_str
    else:
        content = UPath(url_or_path).read_text(encoding="utf-8")
        base_url = UPath(url_or_path).resolve().as_uri()

    # Try to detect format and parse accordingly
    try:
        # First try JSON (faster to fail if not JSON)
        spec = anyenv.load_json(content)
    except anyenv.JsonLoadError:
        # Fall back to YAML
        spec = parse_yaml(content, base_url)

    return resolve_openapi_refs(spec, base_url, timeout)


def parse_operations(paths: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Parse OpenAPI paths into operation configurations."""
    operations = {}
    for path, path_item in paths.items():
        if not isinstance(path_item, dict):
            continue

        # Path-level parameters apply to every operation of the path
        path_params = _usable_params(path_item.get("parameters"))
        for method, operation in path_item.items():
            if method not in {"get", "post", "put", "delete", "patch"}:
                continue
            if not isinstance(operation, dict):
                continue

            # Generate operation ID if not provided
            op_id = operation.get("operationId")
            if not op_id:
                slug = re.sub(r"[^A-Za-z0-9_-]+", "_", path).strip("_")
                base_id = f"{method}_{slug}" if slug else method
                op_id = unique_name(base_id, operations)

            # Collect all parameters; an operation's own (same name and `in`) win
            own = _usable_params(operation.get("parameters"))
            overridden = {(p.get("name"), p.get("in")) for p in own}
            raw_params = [p for p in path_params if (p.get("name"), p.get("in")) not in overridden]
            raw_params += own
            # Swagger 2 `in: body` parameters represent the entire request body, not a single key
            params = [{**p, "raw_body": True} if p.get("in") == "body" else p for p in raw_params]

            # Handle request body
            if (
                (request_body := operation.get("requestBody"))
                and isinstance(request_body, dict)
                and isinstance(content := request_body.get("content"), dict)
                and (json_schema := _find_body_schema(content))
            ):
                json_schema = _merge_all_of(json_schema)
                if not (properties := json_schema.get("properties") or {}):
                    if _is_whole_body(json_schema):
                        # Arrays, plain values and oneOf/anyOf are sent whole as one argument
                        body_name = unique_name("body", {p.get("name") for p in params})
                        params.append({
                            "name": body_name,
                            "in": "body",
                            "raw_body": True,
                            "required": bool(request_body.get("required")),
                            "schema": json_schema,
                            "description": json_schema.get("description", ""),
                        })
                    else:
                        logger.warning(
                            "Only request bodies with properties are supported, %s has no body",
                            op_id,
                        )
                for name, prop in properties.items():
                    if isinstance(prop, dict):
                        schema = _merge_all_of(prop)
                        if schema.get("readOnly"):
                            continue
                        params.append({
                            "name": name,
                            "in": "body",
                            "required": name in json_schema.get("required", []),
                            "schema": schema,
                            "description": schema.get("description", ""),
                        })

            operations[op_id] = {
                "method": method,
                "path": path,
                "description": operation.get("description") or operation.get("summary") or "",
                "parameters": params,
                "responses": operation.get("responses", {}),
            }

    return operations


def _is_whole_body(schema: dict[str, Any]) -> bool:
    """Whether a body schema without properties is a value to send as it is."""
    body_type = schema.get("type")
    if isinstance(body_type, str) and body_type != "object":
        return True
    return isinstance(schema.get("oneOf") or schema.get("anyOf"), list)


def _find_body_schema(content: dict[str, Any]) -> dict[str, Any] | None:
    """Pick the request body schema from a `requestBody.content` mapping."""
    ranked: list[tuple[int, dict[str, Any]]] = []
    for raw_media_type, media_obj in content.items():
        if not isinstance(media_obj, dict):
            continue
        schema = media_obj.get("schema")
        if not isinstance(schema, dict):
            continue
        media_type = raw_media_type.split(";", 1)[0].strip().lower()
        if raw_media_type == "application/json":
            rank = 0
        elif media_type == "application/json":
            rank = 1
        elif media_type.startswith("application/") and media_type.endswith("+json"):
            rank = 2
        elif media_type == "*/*":
            rank = 3
        elif media_type in {"application/x-www-form-urlencoded", "multipart/form-data"}:
            rank = 4
        else:
            continue
        ranked.append((rank, schema))
    if not ranked:
        return None
    ranked.sort(key=lambda pair: pair[0])
    return ranked[0][1]


def _merge_all_of(schema: dict[str, Any]) -> dict[str, Any]:
    """The schema with the parts of its `allOf` merged, without unresolved refs."""
    if not isinstance(parts := schema.get("allOf"), list):
        return schema
    result = _mergeable({k: v for k, v in schema.items() if k != "allOf"})
    for part in parts:
        if isinstance(part, dict) and "$ref" not in part:
            result = merge_schemas(result, _mergeable(_merge_all_of(part)))
    return result


def _mergeable(schema: dict[str, Any]) -> dict[str, Any]:
    """Without mistakes of hand-written specs: empty `properties:`, `required: true`."""
    kinds = {"properties": dict, "required": list}
    return {k: v for k, v in schema.items() if k not in kinds or isinstance(v, kinds[k])}


def _usable_params(params: Any) -> list[dict[str, Any]]:
    """Parameter objects of a parameter list, without unresolved refs."""
    if not isinstance(params, list):
        return []
    return [p for p in params if isinstance(p, dict) and "$ref" not in p]
