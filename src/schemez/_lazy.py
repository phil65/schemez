"""Lazy re-exports for package ``__init__`` modules.

A barrel ``__init__`` that imports every submodule makes ``from schemez import Schema``
and ``import schemez.functionschema`` (which imports its parent package first) pay for
everything else: code generation, storage, schema definitions, the asyncio-based
executable wrapper. ``lazy_exports`` gives a package a module
``__getattr__`` instead: each name loads its submodule on first access. Unlike
PEP 810's ``__lazy_modules__`` this also works on Python 3.14.

The package keeps the eager imports in an ``if TYPE_CHECKING:`` block and installs the
``__getattr__`` under ``if not TYPE_CHECKING:``: type checkers and IDEs see the real
names (and still flag unknown ones), the runtime sees the lazy table.
``tests/test_lazy_imports.py`` checks that the block, the table and ``__all__`` agree.

(Same helper as ``anyenv._lazy`` and ``aclientp._lazy``.)
"""

import importlib
import sys
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


def lazy_exports(
    package: str,
    exports: Mapping[str, tuple[str, ...]],
    computed: Mapping[str, Callable[[], Any]] | None = None,
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Return ``__getattr__`` and ``__dir__`` for ``package``.

    Args:
        package: The package's ``__name__``.
        exports: Absolute module name -> the names re-exported from it (the same shape as
            the ``from module import (...)`` statements they replace).
        computed: Name -> factory for values that cost something to compute
            (``__version__`` reads the package metadata).

    Names that are not exports resolve to submodules of ``package`` (``schemez.helpers``
    stays reachable as an attribute even though nothing imported it eagerly). A resolved
    value is stored in the package namespace, so ``__getattr__`` runs once per name.
    """
    origin = {name: module for module, names in exports.items() for name in names}
    computed = dict(computed or {})
    namespace = sys.modules[package].__dict__

    def __getattr__(name: str) -> Any:  # noqa: N807
        if factory := computed.get(name):
            value = factory()
        elif module_name := origin.get(name):
            module = importlib.import_module(module_name)
            try:
                value = getattr(module, name)
            except AttributeError:  # ``from pkg import submodule``
                value = importlib.import_module(f"{module_name}.{name}")
        elif name.isidentifier() and not (name.startswith("__") and name.endswith("__")):
            try:
                value = importlib.import_module(f"{package}.{name}")
            except ModuleNotFoundError as e:
                if e.name != f"{package}.{name}":
                    raise
                msg = f"module {package!r} has no attribute {name!r}"
                raise AttributeError(msg, name=name, obj=sys.modules[package]) from None
        else:
            msg = f"module {package!r} has no attribute {name!r}"
            raise AttributeError(msg, name=name, obj=sys.modules[package])
        namespace[name] = value
        return value

    def __dir__() -> list[str]:  # noqa: N807
        return sorted({*namespace, *origin, *computed})

    return __getattr__, __dir__
