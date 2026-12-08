"""Serving a toolset (``collectra.assistant.tools``) as an MCP server's tools."""

from __future__ import annotations

import functools
import inspect

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from collectra.assistant.tools import TOOL_ERRORS, ImageResult, Tool, ToolKind, tools_of

__all__ = ["ANNOTATIONS", "add_tools", "message"]

ANNOTATIONS = {
    ToolKind.READ: ToolAnnotations(read_only_hint=True, open_world_hint=False),
    ToolKind.EDIT: ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,  # every edit is recorded and can be undone
        idempotent_hint=True,
        open_world_hint=False,
    ),
    ToolKind.RUN: ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=True,  # it may call a paid model
    ),
}


def message(error: BaseException) -> str:
    """A tool's error in plain words: a KeyError's message without the quotes
    Python puts around it."""
    if isinstance(error, KeyError) and error.args and isinstance(error.args[0], str):
        return error.args[0].strip("'\"")
    return str(error)


def _served(found: Tool):
    """The tool as the MCP server calls it: its errors as messages, and its
    images as MCP images."""
    signature = inspect.signature(found.function)
    returns_image = signature.return_annotation in (ImageResult, "ImageResult")

    @functools.wraps(found.function)
    def call(*args, **kwargs):
        try:
            result = found.function(*args, **kwargs)
        except TOOL_ERRORS as error:
            raise ToolError(message(error)) from error
        if isinstance(result, ImageResult):
            return Image(data=result.data, format=result.format)
        return result

    if returns_image:
        call.__signature__ = signature.replace(return_annotation=Image)
        call.__annotations__ = {**call.__annotations__, "return": Image}
    return call


def add_tools(server: MCPServer, toolset: object) -> None:
    """Serve each tool of ``toolset`` from ``server``."""
    for found in tools_of(toolset):
        server.add_tool(
            _served(found),
            name=found.name,
            description=found.description,
            annotations=ANNOTATIONS[found.kind],
        )
