"""Lazy re-exports in the package ``__init__`` (``schemez._lazy``).

``schemez`` loads its exports on first access, so ``from schemez import Schema`` and
``import schemez.functionschema`` don't pay for code generation, storage, schema
definitions and asyncio. These tests keep the public API as it was with eager imports
(``public_api_snapshot.json``: every public name of a fresh ``import schemez`` before
the switch), keep the ``TYPE_CHECKING`` block, the export table and ``__all__`` in step,
and check the import costs in fresh interpreters.
"""

import ast
from concurrent.futures import ThreadPoolExecutor
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import schemez


SNAPSHOT: list[str] = json.loads((Path(__file__).parent / "public_api_snapshot.json").read_text())[
    "schemez"
]
# Public names that are neither re-exports nor in ``__all__``.
EXTRA_PUBLIC = {"version"}
SRC = Path(schemez.__file__ or "").parent


def _run(code: str, *args: str) -> str:
    env = {**os.environ, "PYDANTIC_DISABLE_PLUGINS": "__all__"}
    result = subprocess.run(
        [sys.executable, "-c", code, *args], capture_output=True, text=True, check=False, env=env
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def _declared() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """The ``TYPE_CHECKING`` imports and the ``lazy_exports`` table, module -> names."""
    tree = ast.parse((SRC / "__init__.py").read_text())
    type_checking: dict[str, list[str]] = {}
    table: dict[str, list[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING":
            for stmt in node.body:
                if isinstance(stmt, ast.ImportFrom) and stmt.module:
                    names = type_checking.setdefault(stmt.module, [])
                    names.extend(alias.name for alias in stmt.names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "lazy_exports":
            exports = node.args[1]
            assert isinstance(exports, ast.Dict)
            for key, value in zip(exports.keys, exports.values, strict=True):
                assert isinstance(key, ast.Constant)
                assert isinstance(value, ast.Tuple)
                table[key.value] = [ast.literal_eval(elt) for elt in value.elts]
    return type_checking, table


def test_type_checking_block_matches_export_table() -> None:
    """Type checkers see exactly the names the package resolves at runtime."""
    type_checking, table = _declared()
    assert table
    assert {m: sorted(n) for m, n in type_checking.items()} == {
        m: sorted(n) for m, n in table.items()
    }


def test_all_matches_exports() -> None:
    """``__all__`` lists every export (and ``__version__``), each once, all in ``dir()``."""
    _, table = _declared()
    exported = {name for names in table.values() for name in names}
    assert len(schemez.__all__) == len(set(schemez.__all__))
    assert set(schemez.__all__) == exported | {"__version__"}
    assert set(schemez.__all__) <= set(dir(schemez))


def test_exports_resolve_to_their_source() -> None:
    """Each export is the very object its source module defines."""
    _, table = _declared()
    for source, names in table.items():
        origin = importlib.import_module(source)
        for name in names:
            assert getattr(schemez, name) is getattr(origin, name), f"schemez.{name}"


def test_snapshot_names_still_resolve() -> None:
    """Every public name of the eager ``__init__`` still works, attribute and from-import."""
    for name in SNAPSHOT:
        assert getattr(schemez, name) is not None, f"schemez.{name}"
    assert set(SNAPSHOT) - EXTRA_PUBLIC <= set(dir(schemez))
    # From a cold start: ``from schemez import a, b, ...`` for all of them at once.
    _run(f"from schemez import {', '.join(SNAPSHOT)}")


def test_version_and_metadata() -> None:
    out = _run(
        "import schemez, importlib.metadata as m\n"
        "print(schemez.__version__ == m.version('schemez'))"
    )
    assert out.strip() == "True"
    assert schemez.__title__ == "Schemez"


def test_unknown_names_raise_attribute_error() -> None:
    """Unknown names are AttributeErrors (``hasattr`` works), unknown from-imports ImportErrors."""
    assert not hasattr(schemez, "no_such_name")
    assert not hasattr(schemez, "NoSuchClass")
    assert getattr(schemez, "__wrapped__", None) is None
    with pytest.raises(ImportError):
        exec("from schemez import no_such_name", {})


def test_submodules_resolve_as_attributes() -> None:
    """``schemez.helpers`` worked when the eager ``__init__`` had imported it."""
    out = _run("import schemez; print(schemez.helpers.__name__, schemez.code_generation.__name__)")
    assert out.split() == ["schemez.helpers", "schemez.code_generation"]


def test_schema_import_skips_the_rest() -> None:
    """``from schemez import Schema`` (what most dependents need) loads no other subsystem."""
    out = _run(
        "import sys\n"
        "from schemez import Schema\n"
        "print(sorted(m for m in sys.modules if m.startswith('schemez')))\n"
        "print('asyncio' in sys.modules)"
    )
    modules_line, asyncio_line = out.splitlines()
    loaded = set(ast.literal_eval(modules_line))
    for heavy in (
        "schemez.code_generation",
        "schemez.functionschema",
        "schemez.schemadef",
        "schemez.storage",
        "schemez.code",
    ):
        assert heavy not in loaded, heavy
    assert asyncio_line == "False"


def _modules() -> list[str]:
    """Every module of the package, by dotted name."""
    modules = []
    for path in sorted(SRC.rglob("*.py")):
        parts = path.relative_to(SRC.parent).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        modules.append(".".join(parts))
    return modules


# Modules that need optional dependencies (extras) at import time.
_OPTIONAL = {"schemez.openapi": ("httpx2", "anyenv", "yamling")}


def _importable(module: str) -> bool:
    for prefix, requirements in _OPTIONAL.items():
        if module == prefix or module.startswith(f"{prefix}."):
            return all(importlib.util.find_spec(r) is not None for r in requirements)
    return True


def test_modules_import_standalone() -> None:
    """Each module imports on its own in a fresh interpreter.

    The eager ``__init__`` fixed one import order for everything; lazy loading must
    not uncover import cycles or modules that only worked because a sibling loaded first.
    """
    code = "import importlib, sys\nimportlib.import_module(sys.argv[1])\n"
    env = {**os.environ, "PYDANTIC_DISABLE_PLUGINS": "__all__"}
    modules = [m for m in _modules() if _importable(m)]

    def check(module: str) -> tuple[str, str] | None:
        result = subprocess.run(
            [sys.executable, "-c", code, module],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        return (module, result.stderr) if result.returncode else None

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        failures = [f for f in pool.map(check, modules) if f]
    assert not failures, failures
