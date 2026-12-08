"""An MCP server for one pipeline, so Claude can understand and check its results.

Start it with ``<pipeline> mcp [FOLDERS...]``. Its tools are those of
``ResultsTools``; see ``PipelineResults`` for what each does with the results.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp.server.mcpserver import MCPServer

from collectra.assistant.tools.results import ResultsTools

from .adapter import add_tools
from .results import EDITS_FILE

if TYPE_CHECKING:
    from collectra.pipelines.base import Pipeline


def instructions(pipeline: Pipeline, roots: list[Path] | None) -> str:
    """What Claude is told about the server when it connects."""
    where = (
        "Results can be read and edited only inside: "
        + ", ".join(str(root) for root in roots)
        + "."
        if roots
        else "Results can be read and edited in any folder."
    )
    return f"""\
This server gives access to the {pipeline.name} Collectra pipeline: {pipeline.description}

A pipeline is a DAG of tasks. Each task reads artefacts and makes new ones:
images, crops of images, links and texts. Running the pipeline on an input
makes a results folder (a page) ending in .{pipeline.ext}, holding the input
and a results.yaml file with every artefact made from it. {where}

Call describe_pipeline first: it says what each task and artefact is for, and
gives each task's settings. For a task that asks a language model, those
include the prompt, which defines each field it extracts.

To check results, use list_pages and read_page, and view_image to see an image
or crop, such as the label a text was read from. Use find_values to look for
a value, or a kind of error, across all the pages in a folder.

An object detector's evaluation (saved by evaluate --boxes) lists each box as
a true positive, a false positive or a false negative. filter_evaluation finds
the ones asked for, such as the false negatives of a class, and
view_evaluation_box shows one.

edit_value changes a text artefact on a page. Edit only when the image or the
pipeline's rules show the value is wrong, and give a short, specific reason.
Every edit is recorded in the page's {EDITS_FILE} with the old value and the
reason; list_edits shows them.

The user may be checking the results in the pipeline's GUI as you work.
gui_status says whether it is open and which page it shows: when the user
says "this page", it is that one. gui_show opens a page there, and can select
an artefact, so you can point the user to what you found. An edit to the page
open in the GUI shows there at once.
"""


def build_server(pipeline: Pipeline, roots: list[Path] | None = None) -> MCPServer:
    """The MCP server for ``pipeline``, limited to ``roots`` when they are given."""
    tools = ResultsTools(pipeline, roots=roots)
    server = MCPServer(
        name=pipeline.name,
        description=pipeline.description,
        instructions=instructions(pipeline, tools.results.roots),
        version=str(pipeline.version),
    )
    add_tools(server, tools)
    return server
