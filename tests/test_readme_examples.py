"""Run the README's Python examples, so they stay in sync with the code.

The blocks run in order as one module (later blocks use names from earlier
ones; a real file, so pydantic finds the attribute docstrings). Comment lines
right after a ``print(...)`` line are its expected output.
"""

import asyncio
import contextlib
import io
from pathlib import Path
import re
import runpy

import pytest


README = Path(__file__).parent.parent / "README.md"
FENCE = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)
BLOCKS = FENCE.findall(README.read_text(encoding="utf-8"))


def expected_prints(code: str) -> list[str]:
    """Return the expected output written as comments below each print() call."""
    expected = []
    lines = code.splitlines()
    for i, line in enumerate(lines):
        if not line.startswith("print("):
            continue
        out = []
        for following in lines[i + 1 :]:
            if not following.startswith("#"):
                break
            out.append(following.removeprefix("# ").removeprefix("#"))
        if out:
            expected.append("\n".join(out))
    return expected


def test_readme_examples_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Every README block runs and prints what its comments claim."""
    pytest.importorskip("datamodel_code_generator")
    pytest.importorskip("yaml")
    assert BLOCKS
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "readme_examples.py"
    script.write_text("\n\n".join(BLOCKS), encoding="utf-8")
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        namespace = runpy.run_path(str(script), run_name="readme_examples")
        asyncio.run(namespace["main"]())
    for code in BLOCKS:
        for expected in expected_prints(code):
            assert expected in stdout.getvalue()
