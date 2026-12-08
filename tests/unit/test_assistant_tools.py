"""The tools an assistant can use, written once for every front end: the MCP
servers now, the GUI's chat later."""

import asyncio
import json

import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer

from collectra.assistant.tools import (
    TOOL_ERRORS,
    ImageResult,
    ToolFailure,
    ToolKind,
    tool,
    tools_of,
)
from collectra.mcp_server.adapter import add_tools


class Example:
    """A toolset, as BuilderTools and ResultsTools are."""

    def __init__(self, greeting: str):
        self.greeting = greeting

    @tool(ToolKind.READ)
    def greet(self, name: str) -> dict:
        """Say hello to someone."""
        return {"said": f"{self.greeting}, {name}"}

    @tool(ToolKind.EDIT)
    def rename(self, old: str, new: str, reason: str) -> dict:
        """Rename something."""
        if old == new:
            raise ToolFailure(f"{old!r} is already called that")
        if old == "missing":
            raise KeyError("'No entry called missing'")
        return {"renamed": [old, new], "reason": reason}

    @tool(ToolKind.RUN)
    def picture(self) -> ImageResult:
        """A one-pixel picture."""
        return ImageResult(data=b"\x89PNG", format="png")

    def not_a_tool(self) -> None:
        """A helper, not offered to the assistant."""


def call(server, tool_name, **arguments):
    async def go():
        async with Client(server) as client:
            return await client.call_tool(tool_name, arguments)

    return asyncio.run(go())


def listed(server):
    async def go():
        async with Client(server) as client:
            return {t.name: t for t in (await client.list_tools()).tools}

    return asyncio.run(go())


@pytest.fixture
def server():
    server = MCPServer(name="test")
    add_tools(server, Example("Hello"))
    return server


def test_a_toolset_s_tools_are_its_marked_methods_in_order():
    found = tools_of(Example("Hi"))
    assert [(t.name, t.kind) for t in found] == [
        ("greet", ToolKind.READ),
        ("rename", ToolKind.EDIT),
        ("picture", ToolKind.RUN),
    ]
    assert found[0].function("Ann") == {"said": "Hi, Ann"}
    assert found[0].description == "Say hello to someone."


def test_the_errors_a_tool_may_raise_include_a_failure():
    assert ToolFailure in TOOL_ERRORS and KeyError in TOOL_ERRORS


def test_every_tool_is_served_with_its_schema(server):
    tools = listed(server)
    assert set(tools) == {"greet", "rename", "picture"}
    assert tools["rename"].input_schema["required"] == ["old", "new", "reason"]
    assert tools["greet"].description == "Say hello to someone."


def test_a_tool_s_kind_says_what_it_may_do(server):
    tools = listed(server)
    assert tools["greet"].annotations.read_only_hint is True
    assert tools["rename"].annotations.read_only_hint is False
    assert tools["rename"].annotations.destructive_hint is False
    assert tools["picture"].annotations.open_world_hint is True  # it can cost money


def test_a_tool_s_answer_is_its_result(server):
    result = call(server, "greet", name="Ann")
    assert json.loads(result.content[0].text) == {"said": "Hello, Ann"}


def test_a_failure_is_an_error_in_plain_words(server):
    result = call(server, "rename", old="a", new="a", reason="r")
    assert result.is_error
    assert result.content[0].text.endswith(": 'a' is already called that")


def test_a_key_error_loses_its_quotes(server):
    result = call(server, "rename", old="missing", new="b", reason="r")
    assert result.is_error
    assert result.content[0].text.endswith(": No entry called missing")


def test_an_image_is_sent_as_an_image(server):
    result = call(server, "picture")
    assert result.content[0].type == "image"
    assert result.content[0].mime_type == "image/png"
