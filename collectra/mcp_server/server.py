"""An MCP server for one pipeline, so Claude can understand and check its results.

Start it with ``<pipeline> mcp [FOLDERS...]``; see ``PipelineResults`` for what
each tool does with the results.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from .gui import GUIClient
from .results import EDITS_FILE, PipelineResults

if TYPE_CHECKING:
    from collectra.pipelines.base import Pipeline

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
EDITS = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,  # every edit is recorded with the old value
    idempotent_hint=True,
    open_world_hint=False,
)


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
    results = PipelineResults(pipeline, roots=roots)
    gui = GUIClient(pipeline.name)
    server = MCPServer(
        name=pipeline.name,
        description=pipeline.description,
        instructions=instructions(pipeline, results.roots),
        version=str(pipeline.version),
    )

    def checked(call):
        try:
            return call()
        except (ValueError, PermissionError, FileNotFoundError, KeyError) as error:
            raise ToolError(str(error).strip("'\"")) from error

    @server.tool(annotations=READ_ONLY)
    def describe_pipeline() -> dict[str, Any]:
        """Describe the pipeline: what it is for, its tasks (with their
        descriptions, inputs, outputs and settings, such as prompts) and its
        artefacts (with their types and what makes them)."""
        return checked(results.describe)

    @server.tool(annotations=READ_ONLY)
    def list_pages(folder: str, offset: int = 0, limit: int = 100) -> dict[str, Any]:
        """List the results folders (pages) in a folder, in name order. Use
        offset and limit to go through a long list a part at a time."""
        return checked(lambda: results.pages(folder, offset=offset, limit=limit))

    @server.tool(annotations=READ_ONLY)
    def read_page(page: str) -> dict[str, Any]:
        """Read a page: each artefact's id, label, type and parents, and each
        text's value. Images are marked image: true; see them with view_image."""
        return checked(lambda: results.read(page))

    @server.tool(annotations=READ_ONLY)
    def view_image(page: str, artefact: str) -> Image:
        """Show an image artefact of a page, given by id or label: a crop is
        cut out and turned upright as the pipeline sees it."""
        data, format = checked(lambda: results.image(page, artefact))
        return Image(data=data, format=format)

    @server.tool(annotations=READ_ONLY)
    def find_values(
        folder: str, artefact: str, pattern: str = "", regex: bool = False
    ) -> list[dict[str, Any]]:
        """Find an artefact's values (by label) across the pages in a folder
        that contain the pattern, ignoring case; or that match it as a regular
        expression if regex is true. An empty pattern gives every value."""
        return checked(lambda: results.find(folder, artefact, pattern, regex=regex))

    @server.tool(annotations=EDITS)
    def edit_value(page: str, artefact: str, value: str, reason: str) -> dict[str, Any]:
        """Change a text artefact on a page, given by id or by label (when the
        page has only one with that label). The change is saved at once and
        recorded with the old value and your reason. The result's gui field
        says whether the GUI reloaded the page ("reloaded"), updated its tables
        ("updated") or is not open."""
        outcome = checked(lambda: results.edit(page, artefact, value, reason))
        if outcome["changed"]:
            outcome["gui"] = gui.changed(str(results._page(page)))
        return outcome

    @server.tool(annotations=READ_ONLY)
    def list_edits(page: str) -> list[dict[str, Any]]:
        """List the recorded edits of a page, oldest first: when, by whom, the
        artefact, the old and new values and the reason."""
        return checked(lambda: results.edits(page))

    @server.tool(annotations=READ_ONLY)
    def gui_status() -> dict[str, Any]:
        """Whether the pipeline's GUI is open, and the page it shows: the page
        the user is looking at."""
        return gui.status()

    @server.tool(annotations=EDITS)
    def gui_show(page: str, artefact: str = "") -> dict[str, Any]:
        """Open a page in the GUI, to show it to the user, and select one of
        its artefacts (by id or label) if one is given. The page must be in
        the GUI's list of pages."""
        path = str(checked(lambda: results._page(page)))
        return checked(lambda: gui.show(path, artefact or None))

    return server
