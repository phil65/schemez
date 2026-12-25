import inspect
import re
from typing import TYPE_CHECKING, Any

from schemez.helpers import get_object_name, get_object_qualname
from schemez.introspection import get_docstring, get_resolved_hints, get_signature


if TYPE_CHECKING:
    from collections.abc import Callable


def _get_annotations(func: Callable[..., Any]) -> dict[str, Any]:
    """`func.__annotations__`, resolved leniently if they can't be evaluated as written."""
    try:
        if hints := get_resolved_hints(func, include_extras=True):
            return hints
        return dict(getattr(func, "__annotations__", {}))
    except Exception:  # noqa: BLE001  (e.g. NameError for TYPE_CHECKING-only names)
        return {}


class BoundFunction[T]:
    """A function with pre-bound parameters.

    This class wraps a function and binds some parameters to fixed values,
    while updating the signature and docstring to reflect only the remaining
    parameters that can still be provided when calling.
    """

    def __init__(self, func: Callable[..., T], **bound_kwargs: Any):
        """Initialize with a function and parameters to bind.

        Args:
            func: The function to wrap
            **bound_kwargs: Parameters to bind to fixed values

        Raises:
            ValueError: If any parameter name is not in the function signature
        """
        self.func = func
        self.bound_kwargs = bound_kwargs
        self.__name__ = get_object_name(func, "unknown")
        self.__module__ = getattr(func, "__module__", __name__)
        self.__qualname__ = get_object_qualname(func, "unknown")
        self.__doc__ = remove_kwargs_from_docstring(get_docstring(func), self.bound_kwargs)
        self.__annotations__ = self._update_annotations(_get_annotations(func))
        self._orig_signature = get_signature(func)
        self.__signature__ = self._update_signature()

        # Verify all bound kwargs are valid parameters
        for param in bound_kwargs:
            if param not in self._orig_signature.parameters:
                name = get_object_name(func, "unknown")
                msg = f"Parameter {param!r} not found in signature of {name}"
                raise ValueError(msg)

    def __call__(self, *args: Any, **kwargs: Any) -> T:
        """Call the function with the bound parameters.

        Args:
            *args: Positional arguments for the function
            **kwargs: Keyword arguments for the function

        Returns:
            The return value from the wrapped function
        """
        bound = self.__signature__.bind(*args, **kwargs)
        merged = {**self.bound_kwargs, **bound.arguments}
        var_pos_param = next(
            (
                p.name
                for p in self._orig_signature.parameters.values()
                if p.kind == inspect.Parameter.VAR_POSITIONAL
            ),
            None,
        )
        has_var_pos = bool(var_pos_param and bound.arguments.get(var_pos_param))
        call_args: list[Any] = []
        call_kwargs: dict[str, Any] = {}
        for p in self._orig_signature.parameters.values():
            if p.kind == inspect.Parameter.POSITIONAL_ONLY:
                if p.name in merged:
                    call_args.append(merged[p.name])
            elif p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
                if has_var_pos:
                    if p.name in merged:
                        call_args.append(merged[p.name])
                    elif p.default is not inspect.Parameter.empty:
                        call_args.append(p.default)
                elif p.name in merged:
                    call_kwargs[p.name] = merged[p.name]
            elif p.kind == inspect.Parameter.VAR_POSITIONAL:
                if p.name in bound.arguments:
                    call_args.extend(bound.arguments[p.name])
            elif p.kind == inspect.Parameter.KEYWORD_ONLY:
                if p.name in merged:
                    call_kwargs[p.name] = merged[p.name]
            elif p.kind == inspect.Parameter.VAR_KEYWORD and p.name in bound.arguments:
                call_kwargs.update(bound.arguments[p.name])
        return self.func(*call_args, **call_kwargs)

    def _update_signature(self) -> inspect.Signature:
        """Create a new signature excluding bound parameters.

        Returns:
            Updated signature without bound parameters
        """
        params = [
            p
            for name, p in self._orig_signature.parameters.items()
            if name not in self.bound_kwargs
        ]
        return self._orig_signature.replace(parameters=params)

    def _update_annotations(self, annotations: dict[str, Any]) -> dict[str, Any]:
        """Remove bound parameters from annotations.

        Args:
            annotations: Original function annotations

        Returns:
            Updated annotations dictionary
        """
        return {name: ann for name, ann in annotations.items() if name not in self.bound_kwargs}


def remove_kwargs_from_docstring(docstring: str | None, kwargs: dict[str, Any]) -> str | None:
    """Update docstring to remove bound parameters.

    Args:
        docstring: Original function docstring
        kwargs: kwargs to remove from docstring

    Returns:
        Updated docstring with bound parameters removed
    """
    if not docstring:
        return docstring

    lines = docstring.splitlines()
    new_lines = []

    # Find the Args section and modify it
    in_args_section = False
    args_indent: int | None = None
    param_indent: int | None = None
    skip_lines = False
    param_re = re.compile(r"^(\s*)(\w+)\s*(?:\([^)]*\))?\s*:")

    for line in lines:
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        # Check if entering Args section
        if stripped in {"Args:", "Arguments:", "Keyword Args:", "Keyword Arguments:"}:
            in_args_section = True
            args_indent = indent
            param_indent = None
            skip_lines = False
            new_lines.append(line)
            continue
        if in_args_section and stripped and args_indent is not None and indent <= args_indent:
            in_args_section = False
            skip_lines = False
        if in_args_section and (m := param_re.match(line)):
            line_indent = len(m.group(1))
            if param_indent is None or line_indent <= param_indent:
                param_indent = line_indent
                skip_lines = m.group(2) in kwargs

        # Add the line if not skipping
        if not skip_lines:
            new_lines.append(line)

    return "\n".join(new_lines)


if __name__ == "__main__":
    import asyncio

    async def search_db(
        query: str,
        k: int = 5,
        filters: dict[str, list[str]] | None = None,
        min_score: float = 0.7,
    ) -> list[dict[str, Any]]:
        """Search the database for relevant information.

        Args:
            query: Search query text
            k: Number of results to return
            filters: Filters to apply to search
                     2nd line
            min_score: Minimum relevance score

        Returns:
            List of search results

        Example:
            >>> await search_db("quantum computing", k=3)
        """
        print(f"query={query}, k={k}, filters={filters}, min_score={min_score}")
        return [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.8}]

    # Create a bound version
    simple_search = BoundFunction(search_db, k=3, min_score=0.8)
    print("Original function:")
    print(f"Signature: {inspect.signature(search_db)}")
    print(f"Docstring:\n{search_db.__doc__}")

    # Print bound function info
    print("\nBound function:")
    print(f"Signature: {inspect.signature(simple_search)}")
    print(f"Docstring:\n{simple_search.__doc__}")

    # Run both functions to compare
    async def run_test() -> None:
        print("\nCalling original function:")
        result1 = await search_db("quantum computing")
        print(f"Result: {result1}")

        print("\nCalling bound function:")
        result2 = await simple_search("quantum computing")
        print(f"Result: {result2}")

    asyncio.run(run_test())
