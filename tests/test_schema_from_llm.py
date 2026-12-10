"""``Schema.from_llm`` (needs the ``ai`` extra: agentpool)."""

from typing import Any

import pytest

from schemez import Schema


agentpool = pytest.importorskip("agentpool")


class Person(Schema):
    name: str
    age: int


async def test_from_llm_sends_each_prompt_as_its_own_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The prompts reach the model one by one, not as the repr of a tuple."""
    from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

    seen: list[Any] = []

    async def stream(messages: list[Any], info: AgentInfo) -> Any:
        seen.extend(messages[-1].parts)
        tool = info.output_tools[0]
        yield {0: DeltaToolCall(name=tool.name, json_args='{"name": "Alice", "age": 30}')}

    original = agentpool.Agent

    def make_agent(*args: Any, model: Any = None, **kwargs: Any) -> Any:
        return original(*args, model=FunctionModel(stream_function=stream), **kwargs)

    monkeypatch.setattr(agentpool, "Agent", make_agent)
    result = await Person.from_llm("Alice is 30.", "She lives in Paris.")
    assert result == Person(name="Alice", age=30)
    contents = [c for part in seen for c in part.content]
    assert "Alice is 30." in contents
    assert "She lives in Paris." in contents
