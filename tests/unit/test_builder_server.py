"""The builder MCP server (``collectra mcp``): its tools, as Claude calls them."""

import asyncio
import json

import pytest
import yaml
from mcp import Client

from collectra import registry
from collectra.main import main
from collectra.mcp_server.builder import build_builder_server

TOOLS = {
    "collectra_guide",
    "list_tasks",
    "describe_task",
    "list_resource_types",
    "describe_resource_type",
    "list_examples",
    "read_example",
    "list_pipelines",
    "read_pipeline",
    "validate_pipeline",
    "draw_pipeline",
    "list_pipeline_edits",
    "new_pipeline",
    "update_pipeline",
    "add_task",
    "update_task",
    "rename_task",
    "remove_task",
    "add_resource",
    "update_resource",
    "rename_resource",
    "remove_resource",
    "set_value",
    "undo_edit",
    "estimate_try",
    "try_pipeline",
}


@pytest.fixture(autouse=True)
def api_keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


@pytest.fixture
def server(tmp_path):
    return build_builder_server(roots=[tmp_path])


def call(server, tool_name, **arguments):
    async def go():
        async with Client(server) as client:
            return await client.call_tool(tool_name, arguments)

    return asyncio.run(go())


def answer(server, tool_name, **arguments):
    result = call(server, tool_name, **arguments)
    assert not result.is_error, result.content[0].text
    if result.structured_content is not None:
        return result.structured_content.get("result", result.structured_content)
    return json.loads(result.content[0].text)


def listed(server):
    async def go():
        async with Client(server) as client:
            return {t.name: t for t in (await client.list_tools()).tools}

    return asyncio.run(go())


def test_the_server_offers_every_builder_tool(server):
    tools = listed(server)
    assert set(tools) == TOOLS
    assert all(tool.description for tool in tools.values())
    assert tools["read_pipeline"].annotations.read_only_hint is True
    assert tools["add_task"].annotations.read_only_hint is False
    assert tools["try_pipeline"].annotations.open_world_hint is True


def test_the_instructions_say_where_it_may_work_and_to_read_the_guide(server, tmp_path):
    assert server.name == "collectra"
    assert "collectra_guide" in server.instructions
    assert str(tmp_path) in server.instructions
    assert "any folder" in build_builder_server().instructions


def test_a_tool_that_fails_says_why(server, tmp_path):
    result = call(server, "describe_task", type="Nope")
    assert result.is_error
    assert "No task called 'Nope'" in result.content[0].text


def test_a_curator_s_pipeline_built_from_nothing(server, tmp_path):
    """Build the read-a-label recipe with the tools, as Claude would."""
    folder = str(tmp_path / "labels")
    answer(
        server,
        "new_pipeline",
        folder=folder,
        name="Labels",
        description="Read the collector and date from label photos.",
        ext="label",
        reason="the curator asked for collectors and dates",
    )
    answer(
        server,
        "set_value",
        folder=folder,
        name="llm",
        value="claude-sonnet-5-5",
        reason="one model for every reader",
    )
    found = answer(
        server,
        "add_task",
        folder=folder,
        name="label_reader",
        type="collectra.LLM",
        input="specimen_photo",
        output=["collector", "date"],
        settings={
            "model": "llm",
            "template": "Read this label.\n\ncollector: ...\ndate: ...\n\n"
            "{specimen_photo}\n",
        },
        comment="One language model reads the whole photo.",
        reason="the curator asked for collectors and dates",
    )
    assert found["problems"] == []
    checked = answer(server, "validate_pipeline", folder=folder)
    assert checked["errors"] == 0 and checked["warnings"] == 0
    written = yaml.safe_load((tmp_path / "labels" / "pipeline.yaml").read_text())
    assert written["label_reader"]["model"] == "llm"
    recipe = registry.example("read-a-label")
    assert [written[t]["type"] for t in ["label_reader"]] == recipe.tasks()
    edits = answer(server, "list_pipeline_edits", folder=folder)
    assert [e["edit"] for e in edits] == ["set_value", "add_task"]


def test_collectra_mcp_serves_the_builder(monkeypatch, tmp_path):
    from collectra.mcp_server import builder

    served = {}

    class Server:
        def run(self, transport):
            served["transport"] = transport

    def build(roots=None):
        served["roots"] = roots
        return Server()

    monkeypatch.setattr(builder, "build_builder_server", build)
    main(["mcp", str(tmp_path)])
    assert served == {"roots": [tmp_path], "transport": "stdio"}
    main(["mcp"])
    assert served["roots"] is None
