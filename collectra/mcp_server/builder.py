"""The builder MCP server: so Claude can build and edit pipelines from what a
curator asks for.

Start it with ``collectra mcp [FOLDERS...]``. Its tools are those of
``collectra.assistant.tools.builder.BuilderTools``.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from collectra.assistant.tools.builder import BuilderTools

from .adapter import add_tools

__all__ = ["build_builder_server", "instructions"]


def instructions(roots: list[Path]) -> str:
    """What Claude is told about the server when it connects."""
    where = (
        "Pipelines can be created and edited only inside: "
        + ", ".join(str(root) for root in roots)
        + "."
        if roots
        else "Pipelines can be created and edited in any folder."
    )
    return f"""\
This server builds and edits Collectra pipelines, which turn images of museum
and herbarium collections into data, for curators who are not programmers.

A pipeline is a pipeline.yaml file in its own folder: tasks (find regions,
classify, read text, ask a language model for fields) joined by the names of
the artefacts they take and make. {where}

Call collectra_guide first: it explains how pipelines work and how to build
one with a curator. Then use list_examples for the recipe closest to what is
asked, and list_tasks and describe_task for the tasks and their settings.

Every edit is checked, logged with your reason and can be undone
(undo_edit); each returns the problems left after it. Problems with check
model or api_key are setup steps for the curator, not mistakes. Before
try_pipeline, which can cost money, tell the curator what estimate_try says
and wait for them to agree.
"""


def _version() -> str:
    try:
        return version("collectra")
    except PackageNotFoundError:  # pragma: no cover - only when not installed
        return ""


def build_builder_server(roots: list[Path] | None = None) -> MCPServer:
    """The builder server, limited to ``roots`` when they are given."""
    tools = BuilderTools(roots=roots)
    server = MCPServer(
        name="collectra",
        description="Build and edit Collectra pipelines.",
        instructions=instructions(tools.roots),
        version=_version(),
    )
    add_tools(server, tools)
    return server
