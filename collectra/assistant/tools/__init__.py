"""The tools an assistant can use, written once for every front end.

A toolset is a class whose tools are methods marked with ``@tool(kind)``. A
tool's typed signature and docstring are its schema and description, which
the MCP servers (``collectra.mcp_server.adapter``) and, later, the GUI's chat
read in the same way. A tool returns plain data, or an ``ImageResult``, and
raises ``ToolFailure`` (or another of ``TOOL_ERRORS``) with a message in plain
words when it cannot do what it was asked.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

__all__ = [
    "TOOL_ERRORS",
    "ImageResult",
    "Tool",
    "ToolFailure",
    "ToolKind",
    "tool",
    "tools_of",
]

_MARK = "__collectra_tool__"


class ToolKind(StrEnum):
    """What a tool may do, so a front end can ask before it is used."""

    READ = "read"  # reads only
    EDIT = "edit"  # changes a file, in a way that is recorded and can be undone
    RUN = "run"  # runs a pipeline, which can take time and cost money


class ToolFailure(Exception):
    """A tool cannot do what it was asked; the message says why, in plain words."""


# The errors a tool's message is shown for, as the answer to the assistant:
# the ways a request can be wrong, as opposed to a bug.
TOOL_ERRORS = (ToolFailure, ValueError, KeyError, PermissionError, FileNotFoundError)


class ImageResult(BaseModel):
    """An image a tool gives back, such as a crop or a drawing of a pipeline."""

    data: bytes
    format: str  # png, jpeg...


@dataclass(frozen=True)
class Tool:
    """One tool of a toolset: its name, the bound method, and what it may do."""

    name: str
    function: Callable[..., Any]
    kind: ToolKind

    @property
    def description(self) -> str:
        return inspect.getdoc(self.function) or ""


def tool(kind: ToolKind) -> Callable:
    """Mark a toolset's method as a tool that may do ``kind`` of thing."""

    def mark(function: Callable) -> Callable:
        setattr(function, _MARK, kind)
        return function

    return mark


def tools_of(toolset: object) -> list[Tool]:
    """The tools of ``toolset``, in the order its class declares them."""
    found = []
    for cls in reversed(type(toolset).__mro__):
        for name, value in vars(cls).items():
            kind = getattr(value, _MARK, None)
            if kind is not None and name not in [t.name for t in found]:
                found.append(Tool(name, getattr(toolset, name), kind))
    return found
