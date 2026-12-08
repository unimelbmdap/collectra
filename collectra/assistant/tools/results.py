"""The tools for one pipeline's results: describe the pipeline, and read,
find and edit its pages; see ``PipelineResults`` for what each does."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from collectra.assistant.tools import ImageResult, ToolKind, tool
from collectra.mcp_server.gui import GUIClient
from collectra.mcp_server.results import PipelineResults

if TYPE_CHECKING:
    from collectra.pipelines.base import Pipeline

__all__ = ["ResultsTools"]


class ResultsTools:
    """The tools for ``pipeline``'s results, limited to ``roots`` when given."""

    def __init__(self, pipeline: Pipeline, roots: list[Path] | None = None):
        self.results = PipelineResults(pipeline, roots=roots)
        self.gui = GUIClient(pipeline.name)

    @tool(ToolKind.READ)
    def describe_pipeline(self) -> dict[str, Any]:
        """Describe the pipeline: what it is for, its tasks (with their
        descriptions, inputs, outputs and settings, such as prompts) and its
        artefacts (with their types and what makes them)."""
        return self.results.describe()

    @tool(ToolKind.READ)
    def list_pages(
        self, folder: str, offset: int = 0, limit: int = 100
    ) -> dict[str, Any]:
        """List the results folders (pages) in a folder, in name order. Use
        offset and limit to go through a long list a part at a time."""
        return self.results.pages(folder, offset=offset, limit=limit)

    @tool(ToolKind.READ)
    def read_page(self, page: str) -> dict[str, Any]:
        """Read a page: each artefact's id, label, type and parents, and each
        text's value. Images are marked image: true; see them with view_image."""
        return self.results.read(page)

    @tool(ToolKind.READ)
    def view_image(self, page: str, artefact: str) -> ImageResult:
        """Show an image artefact of a page, given by id or label: a crop is
        cut out and turned upright as the pipeline sees it."""
        data, format = self.results.image(page, artefact)
        return ImageResult(data=data, format=format)

    @tool(ToolKind.READ)
    def find_values(
        self, folder: str, artefact: str, pattern: str = "", regex: bool = False
    ) -> list[dict[str, Any]]:
        """Find an artefact's values (by label) across the pages in a folder
        that contain the pattern, ignoring case; or that match it as a regular
        expression if regex is true. An empty pattern gives every value."""
        return self.results.find(folder, artefact, pattern, regex=regex)

    @tool(ToolKind.READ)
    def filter_evaluation(
        self,
        file: str,
        outcome: str = "",
        label: str = "",
        page: str = "",
        min_confidence: float | None = None,
        max_confidence: float | None = None,
        min_iou: float | None = None,
        max_iou: float | None = None,
        offset: int = 0,
        limit: int = 50,
        confused_with: str = "",
    ) -> dict[str, Any]:
        """Filter the boxes of an object detector's evaluation: a CSV file that
        `evaluate --boxes` saved, one box a row. Give any of: outcome (true
        positive, false positive or false negative, i.e. a marked box the
        detector missed; "FN" or "missed" will do), label (the class, such as
        primary_label), confused_with (the other class, when a box was found
        as one: for a false negative, the class the detector called it; for a
        false positive, the class of the marked box it lies on; so "the
        primary labels found as extra annotations" are the false negatives of
        primary_label confused with extra_annotation), page (part of the page's
        name), and ranges of
        confidence and of iou. iou is how well a true positive fits, or for
        the others how near the nearest box of the same class came. counts
        gives how many of each outcome each class has in the whole file. Each
        box has its row, its page's path and, for a true positive or a false
        negative, marked_id: the marked artefact, which gui_show can select.
        A false positive is not on the page: see it with view_evaluation_box."""
        return self.results.evaluation(
            file,
            outcome=outcome,
            label=label,
            page=page,
            min_confidence=min_confidence,
            max_confidence=max_confidence,
            min_iou=min_iou,
            max_iou=max_iou,
            offset=offset,
            limit=limit,
            confused_with=confused_with,
        )

    @tool(ToolKind.READ)
    def view_evaluation_box(
        self, file: str, row: int, margin: float = 0.5
    ) -> ImageResult:
        """Show one box of an evaluation (by its row, from filter_evaluation)
        drawn on its image, with margin (a share of the box's size) around it:
        green for a true positive, red for a false positive, orange for a
        marked box the detector missed."""
        data, format = self.results.evaluation_box(file, row, margin=margin)
        return ImageResult(data=data, format=format)

    @tool(ToolKind.EDIT)
    def edit_value(
        self, page: str, artefact: str, value: str, reason: str
    ) -> dict[str, Any]:
        """Change a text artefact on a page, given by id or by label (when the
        page has only one with that label). The change is saved at once and
        recorded with the old value and your reason. The result's gui field
        says whether the GUI reloaded the page ("reloaded"), updated its tables
        ("updated") or is not open."""
        outcome = self.results.edit(page, artefact, value, reason)
        if outcome["changed"]:
            outcome["gui"] = self.gui.changed(str(self.results._page(page)))
        return outcome

    @tool(ToolKind.READ)
    def list_edits(self, page: str) -> list[dict[str, Any]]:
        """List the recorded edits of a page, oldest first: when, by whom, the
        artefact, the old and new values and the reason."""
        return self.results.edits(page)

    @tool(ToolKind.READ)
    def gui_status(self) -> dict[str, Any]:
        """Whether the pipeline's GUI is open, and the page it shows: the page
        the user is looking at."""
        return self.gui.status()

    @tool(ToolKind.EDIT)
    def gui_show(self, page: str, artefact: str = "") -> dict[str, Any]:
        """Open a page in the GUI, to show it to the user, and select one of
        its artefacts (by id or label) if one is given. The page must be in
        the GUI's list of pages."""
        path = str(self.results._page(page))
        return self.gui.show(path, artefact or None)
