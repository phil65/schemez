import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Generator, Iterator  # noqa: TC003
import functools
from typing import Any

import pytest

from schemez.bind_kwargs import BoundFunction
from schemez.functionschema import FunctionSchema, determine_function_type
from schemez.functionschema.executable import ExecutableFunction, create_executable


def test_sync_generator_execution() -> None:
    """Test sync generator functions are properly schematized."""

    def gen(n: int) -> Generator[int]:
        yield from range(n)

    # Test execution
    exe = create_executable(gen)
    assert exe.run(3) == [0, 1, 2]


def test_async_generator_sync_execution() -> None:
    """Test synchronous execution of async generators."""

    async def agen(n: int) -> AsyncGenerator[str]:
        """Generate n strings."""
        for i in range(n):
            yield str(i)

    exe = create_executable(agen)
    # Test that we can run an async generator synchronously
    assert exe.run(3) == ["0", "1", "2"]


async def test_async_generator_execution() -> None:
    """Test async generator functions are properly schematized."""

    async def agen(n: int) -> AsyncGenerator[str]:
        for i in range(n):
            yield str(i)

    # Test execution
    exe = create_executable(agen)
    assert await exe.arun(3) == ["0", "1", "2"]

    collected = [item async for item in exe.astream(3)]
    assert collected == ["0", "1", "2"]


async def test_run_inside_running_loop() -> None:
    """Sync run() works from code that runs in an event loop (worker thread)."""
    from schemez.functionschema.executable import create_executable

    async def add(a: int, b: int) -> int:
        return a + b

    async def gen(n: int):
        for i in range(n):
            yield i

    assert create_executable(add).run(1, 2) == 3  # noqa: PLR2004
    assert create_executable(gen).run(3) == [0, 1, 2]


async def _add(x: int, y: int) -> int:
    return x + y


async def _count(x: int, y: int) -> AsyncIterator[int]:
    for i in range(x, y):
        yield i


class _Adder:
    async def __call__(self, x: int, y: int) -> int:
        return x + y


class _Counter:
    async def __call__(self, x: int, y: int) -> AsyncIterator[int]:
        for i in range(x, y):
            yield i


class _SyncCounter:
    def __call__(self, x: int, y: int) -> Iterator[int]:
        yield from range(x, y)


@pytest.mark.parametrize(
    ("func", "function_type", "expected"),
    [
        (_Adder(), "async", 3),
        (BoundFunction(_add, y=2), "async", 3),
        (BoundFunction(_Adder(), y=2), "async", 3),
        (functools.partial(BoundFunction(_add), y=2), "async", 3),
        (lambda x, y=2: _add(x, y), "sync", 3),
        (_Counter(), "async_generator", [1]),
        (BoundFunction(_count, y=2), "async_generator", [1]),
        (_SyncCounter(), "sync_generator", [1]),
        (BoundFunction(_SyncCounter(), y=2), "sync_generator", [1]),
        (int, "sync", 1),
    ],
)
async def test_callable_objects(func: Any, function_type: str, expected: Any) -> None:
    """The type of a callable object is that of its `__call__`, or of what it wraps."""
    assert determine_function_type(func) == function_type
    exe = ExecutableFunction(FunctionSchema(name="func"), func)
    args = (1, 2) if isinstance(func, (_Adder, _Counter, _SyncCounter)) else (1,)
    assert await exe.arun(*args) == expected
    assert await asyncio.to_thread(exe.run, *args) == expected
    assert exe.run(*args) == expected  # inside the running loop
    items = expected if isinstance(expected, list) else [expected]
    assert [x async for x in exe.astream(*args)] == items


async def test_executable_of_a_bound_function() -> None:
    exe = create_executable(BoundFunction(_add, y=2))
    assert exe.function_type == "async"
    assert await exe.arun(1) == 3  # noqa: PLR2004


async def test_task_returned_by_a_sync_function_is_not_awaited() -> None:
    """It's the handle of work the function started."""

    def start() -> asyncio.Task[str]:
        return asyncio.create_task(asyncio.sleep(0, "done"))

    exe = create_executable(start)
    tasks: list[Any] = [await exe.arun(), *[x async for x in exe.astream()]]
    assert [isinstance(task, asyncio.Task) for task in tasks] == [True, True]
    assert await asyncio.gather(*tasks) == ["done", "done"]
