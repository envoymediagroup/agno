"""An async generator tool taking a framework-injected agent or team skips validate_call, as any
other tool taking one does.

validate_call resolves the Agent's or Team's own annotations, some of which their modules import
only under TYPE_CHECKING. The async generator branch ran before the skip, so the wrap failed, the
tool stayed unwrapped, and Agno logged a warning with its stack on every registration.
"""

from inspect import isasyncgenfunction
from typing import Any, AsyncIterator

from agno.agent.agent import Agent
from agno.team.team import Team
from agno.tools.function import Function


async def delegate(agent: Agent, agent_id: str, task: str) -> AsyncIterator[Any]:
    yield f"{agent_id}: {task}"


async def route(team: Team, task: str) -> AsyncIterator[Any]:
    yield task


def test_an_async_generator_taking_an_agent_is_registered_unwrapped_and_without_a_warning(monkeypatch):
    warnings = []
    monkeypatch.setattr("agno.tools.function.log_warning", lambda message, *args, **kwargs: warnings.append(message))
    function = Function(name="delegate", entrypoint=delegate)

    function.process_entrypoint()

    assert function.entrypoint is delegate
    assert isasyncgenfunction(function.entrypoint)
    assert list(function.parameters["properties"]) == ["agent_id", "task"]
    assert warnings == []


def test_an_async_generator_taking_a_team_is_left_unwrapped():
    assert Function._wrap_callable(route) is route
