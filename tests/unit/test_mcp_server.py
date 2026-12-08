"""A pipeline's MCP server: its tools, called as Claude would call them."""

import asyncio
import base64
import io

import pytest
import yaml
from mcp import Client
from PIL import Image as PILImage

from collectra.cli import invoke
from collectra.mcp_server.server import build_server
from tests.unit.test_mcp_results import make_pipeline, write_page

TOOLS = {
    "describe_pipeline",
    "list_pages",
    "read_page",
    "view_image",
    "find_values",
    "filter_evaluation",
    "view_evaluation_box",
    "edit_value",
    "list_edits",
    "gui_status",
    "gui_show",
}


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "results"
    write_page(folder, "a")
    write_page(folder, "b", summary="Graptolites in shale")
    return folder


@pytest.fixture
def server(tmp_path, folder):
    return build_server(make_pipeline(tmp_path), roots=[folder])


def call(server, tool, **arguments):
    async def go():
        async with Client(server) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(go())


def list_tools(server):
    async def go():
        async with Client(server) as client:
            return (await client.list_tools()).tools

    return asyncio.run(go())


def test_the_server_is_named_and_described_after_the_pipeline(server):
    assert server.name == "Described"
    assert "Summarise pages." in server.instructions
    assert "describe_pipeline" in server.instructions


def test_the_server_offers_its_tools(server):
    tools = {tool.name: tool for tool in list_tools(server)}
    assert set(tools) == TOOLS
    assert all(tool.description for tool in tools.values())
    assert tools["read_page"].annotations.read_only_hint is True
    assert tools["edit_value"].annotations.read_only_hint is False


def test_describe_pipeline_gives_the_tasks_and_artefacts(server):
    result = call(server, "describe_pipeline")
    assert not result.is_error
    description = result.structured_content
    assert description["name"] == "Described"
    assert [t["name"] for t in description["tasks"]] == ["summariser"]


def test_list_pages_and_read_page(server, folder):
    pages = call(server, "list_pages", folder=str(folder)).structured_content
    assert [p["page"] for p in pages["pages"]] == ["a.dsc", "b.dsc"]
    page = call(server, "read_page", page=pages["pages"][1]["path"]).structured_content
    values = {a["id"]: a.get("value") for a in page["artefacts"]}
    assert values["summary"] == "Graptolites in shale"


def test_view_image_returns_the_image(server, folder):
    result = call(server, "view_image", page=str(folder / "a.dsc"), artefact="crop")
    (content,) = result.content
    assert content.type == "image" and content.mime_type == "image/jpeg"
    image = PILImage.open(io.BytesIO(base64.b64decode(content.data)))
    assert image.size == (100, 50)


def test_find_values(server, folder):
    result = call(
        server, "find_values", folder=str(folder), artefact="summary", pattern="shale"
    )
    assert [f["page"] for f in result.structured_content["result"]] == ["b.dsc"]


def test_edit_value_saves_and_records_the_edit(server, folder):
    page = folder / "a.dsc"
    result = call(
        server,
        "edit_value",
        page=str(page),
        artefact="summary",
        value="A page about graptolites",
        reason="misread",
    )
    assert result.structured_content["changed"] is True
    saved = yaml.safe_load((page / "results.yaml").read_text())["summary"]["data"]
    assert saved == "A page about graptolites"
    edits = call(server, "list_edits", page=str(page)).structured_content["result"]
    assert [(e["old"], e["reason"]) for e in edits] == [
        ("A page about fossils", "misread")
    ]


def test_a_failed_call_is_an_error_with_a_plain_message(server, folder):
    result = call(
        server,
        "edit_value",
        page=str(folder / "a.dsc"),
        artefact="genus",
        value="x",
        reason="why",
    )
    assert result.is_error
    assert "No artefact 'genus'" in result.content[0].text


def test_a_folder_outside_the_allowed_ones_is_an_error(server, tmp_path):
    result = call(server, "list_pages", folder=str(tmp_path))
    assert result.is_error
    assert "outside the allowed folders" in result.content[0].text


# --- the command that starts it --------------------------------------------------


def test_the_pipeline_has_an_mcp_command(tmp_path, capsys):
    with pytest.raises(SystemExit):
        invoke(make_pipeline(tmp_path), ["--help"])
    assert "mcp" in capsys.readouterr().out


def test_the_mcp_command_serves_the_pipeline_over_stdio(tmp_path, folder, monkeypatch):
    served = []
    monkeypatch.setattr(
        "mcp.server.mcpserver.MCPServer.run",
        lambda self, transport="stdio": served.append((self.name, transport)),
    )
    built = []
    from collectra.mcp_server import server as server_module

    real_build = server_module.build_server
    monkeypatch.setattr(
        server_module,
        "build_server",
        lambda pipeline, roots=None: built.append(roots) or real_build(pipeline, roots),
    )
    invoke(make_pipeline(tmp_path), ["mcp", str(folder)])
    assert served == [("Described", "stdio")]
    assert built == [[folder]]


def test_an_evaluation_is_filtered_and_its_boxes_shown(server, folder):
    from tests.unit.test_mcp_results import write_evaluation

    evaluation = write_evaluation(folder / "boxes.csv", folder)
    found = call(
        server, "filter_evaluation", file=str(evaluation), outcome="FN", label="label"
    ).structured_content
    assert found["matches"] == 2 and found["boxes"][0]["marked_id"] == "label-1"
    shown = call(server, "view_evaluation_box", file=str(evaluation), row=3)
    image = PILImage.open(io.BytesIO(base64.b64decode(shown.content[0].data)))
    assert image.size == (200, 100)
