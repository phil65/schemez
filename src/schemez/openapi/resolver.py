"""OpenAPI reference resolver with HTTP-aware resolution."""

from typing import Any, Self
from urllib.parse import unquote, urljoin, urlsplit

import httpx2
import yamling

from schemez.log import get_logger
from schemez.plain_yaml import load_plain_yaml


logger = get_logger(__name__)


class OpenAPIResolver:
    """Resolves $ref references in OpenAPI specs, including external HTTP refs."""

    def __init__(self, base_url: str, timeout: float = 30.0):
        """Initialize resolver.

        Args:
            base_url: Base URL of the OpenAPI spec (used for relative refs).
            timeout: HTTP request timeout in seconds.
        """
        self.base_url = base_url
        self.timeout = timeout
        self._cache: dict[str, dict[str, Any]] = {}
        self._client: httpx2.Client | None = None
        self._resolving: set[str] = set()  # Track refs being resolved to detect cycles
        # Resolved targets (shared, not copied; may contain cyclic $refs)
        self._resolved: dict[str, Any] = {}

    @property
    def client(self) -> httpx2.Client:
        if self._client is None:
            self._client = httpx2.Client(timeout=self.timeout, follow_redirects=True)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def resolve(self, spec: dict[str, Any]) -> dict[str, Any]:
        """Fully resolve all $ref in the spec.

        Internal refs (`#/...`) resolve against the document they appear in (the spec,
        or an external document), recursively; a cyclic ref, or one whose target can't
        be found or fetched, stays a `$ref`. So does one from a remote document to
        something else than a remote document.

        Args:
            spec: The OpenAPI spec dictionary.

        Returns:
            A new dictionary with all refs resolved.
        """
        self._resolving.clear()
        self._resolved.clear()
        self._cache[self.base_url] = spec
        return self._resolve_value(spec, self.base_url)

    def _resolve_value(self, value: Any, current_url: str) -> Any:
        """Recursively resolve refs in a value."""
        match value:
            case dict() if isinstance(value.get("$ref"), str):
                resolved = self._resolve_ref(value["$ref"], current_url)
                siblings = {k: v for k, v in value.items() if k != "$ref"}
                if siblings and isinstance(resolved, dict) and "$ref" not in resolved:
                    resolved = {**resolved, **self._resolve_value(siblings, current_url)}
                return resolved
            case dict():
                return {k: self._resolve_value(v, current_url) for k, v in value.items()}
            case list():
                return [self._resolve_value(item, current_url) for item in value]
            case _:
                return value

    def _resolve_ref(self, ref: str, current_url: str) -> Any:
        """Resolve a single $ref.

        Args:
            ref: The reference string (e.g., '../parameters/foo.yml#/codes').
            current_url: URL of the document containing this ref.

        Returns:
            The resolved schema/object.
        """
        # Split ref into URL part and JSON pointer
        url_part, pointer = ref.split("#", 1) if "#" in ref else (ref, "")
        # Same document for internal refs like #/components/schemas/Foo
        abs_url = urljoin(current_url, url_part) if url_part else current_url
        if not _may_reference(current_url, abs_url):
            logger.warning("Reference from %s to %s is not allowed", current_url, abs_url)
            return {"$ref": ref}
        full_ref = f"{abs_url}#{pointer}"
        if full_ref in self._resolved:
            return self._resolved[full_ref]
        if full_ref in self._resolving:  # Detect circular references
            logger.debug("Circular reference detected: %s", full_ref)
            return {"$ref": ref}  # Keep original ref to break cycle

        doc = self._fetch_document(abs_url)
        if doc is None:
            return {"$ref": ref}
        result = _navigate_pointer(doc, pointer) if pointer else doc
        if result is _MISSING:
            logger.warning("Unresolvable reference %r in %s", ref, current_url)
            return {"$ref": ref}
        self._resolving.add(full_ref)
        try:
            # Recursively resolve any refs in the target, relative to its document
            resolved = self._resolve_value(result, abs_url)
        finally:
            self._resolving.discard(full_ref)
        self._resolved[full_ref] = resolved
        return resolved

    def _fetch_document(self, url: str) -> dict[str, Any] | None:
        """Fetch and cache an external document (HTTP or any UPath); None on failure."""
        if url in self._cache:
            return self._cache[url]

        logger.debug("Fetching external ref: %s", url)
        try:
            if is_http(url):
                response = self.client.get(url)
                response.raise_for_status()
                content = response.text
            else:
                from upath import UPath

                content = UPath(url).read_text(encoding="utf-8")
            doc = parse_yaml(content, url)
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to fetch %s: %s", url, e)
            return None
        self._cache[url] = doc
        return doc


_MISSING: Any = object()


def is_http(url: str) -> bool:
    return url.lower().startswith(("http://", "https://"))


def is_local(url: str) -> bool:
    """Whether a document is a file of this machine (a path or a file URL)."""
    scheme = urlsplit(url).scheme
    return scheme in {"", "file"} or len(scheme) == 1  # a drive of Windows


def parse_yaml(text: str, url: str) -> dict[str, Any]:
    """The content of a YAML document. Only in local ones, yamling's own tags work.

    Raises:
        yaml.YAMLError: If the text isn't valid
        TypeError: If it has something else than a mapping
    """
    if is_local(url):
        # yamling 2.2 only includes files below a base path
        return yamling.load_yaml(text, mode="safe", include_base_path=".", verify_type=dict)
    data = load_plain_yaml(text)
    if not isinstance(data, dict):
        msg = f"Expected a mapping, got {type(data).__name__}"
        raise TypeError(msg)
    return data


def _may_reference(document: str, target: str) -> bool:
    """Whether a document may use another one: a remote one only those that are remote, too.

    That is any over HTTP, and for a document of another file system (`s3://...`) those there.
    """
    if is_local(document) or is_http(target):
        return True
    root = f"{urlsplit(document).scheme}://"
    return not is_http(document) and target.startswith(root) and "::" not in target


def _navigate_pointer(doc: dict[str, Any], pointer: str) -> Any:
    """Navigate a JSON pointer within a document.

    Args:
        doc: The document to navigate.
        pointer: JSON pointer like '/codes' or '/components/schemas/Foo'.

    Returns:
        The value at the pointer location, or `_MISSING`.
    """
    if not pointer or pointer == "/":
        return doc

    # Remove leading slash and split
    parts = pointer.lstrip("/").split("/")
    current: Any = doc

    for part in parts:
        # Handle URI percent-encoding and JSON pointer escaping
        cleaned = unquote(part).replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict):
            if cleaned not in current:
                return _MISSING
            current = current[cleaned]
        elif isinstance(current, list):
            try:
                current = current[int(cleaned)]
            except ValueError, IndexError:
                return _MISSING
        else:
            return _MISSING

    return current


def resolve_openapi_refs(
    spec: dict[str, Any],
    base_url: str,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Resolve all $ref in an OpenAPI spec.

    Args:
        spec: The OpenAPI spec dictionary.
        base_url: Base URL for resolving relative references. It also tells whether the spec
            is a local one: only then, it can refer to local files.
        timeout: HTTP timeout for fetching external refs.

    Returns:
        Spec with all resolvable refs inlined (cyclic ones stay `$ref`).
    """
    with OpenAPIResolver(base_url, timeout) as resolver:
        return resolver.resolve(spec)
