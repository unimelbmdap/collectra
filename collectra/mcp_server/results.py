"""Describe a pipeline, and read, find and edit its results, for an MCP server.

Every edit is written to the page's results and recorded, with the old value
and a reason, in the page's edits file (``EDITS_FILE``).
"""

from __future__ import annotations

import io
import re
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from PIL import Image as PILImage
from PIL import ImageDraw

from collectra.commons.files import CollectraFile
from collectra.display import DisplayContext
from collectra.evaluator.detection import read_outcomes_csv
from collectra.gui.data_display import CollectraGraph
from pydantic import ValidationError

from collectra.types.base import ArtefactNode
from collectra.types.geolocation import Geolocation
from collectra.types.images import Image
from collectra.types.texts import Text
from collectra.utils import load_class_from_string, resolve_files

if TYPE_CHECKING:
    from collectra.pipelines.base import Pipeline

RESULTS_FILE = "results.yaml"
EDITS_FILE = "edits.yaml"
EDITED_BY = "Claude (MCP)"

OUTCOME_COLOURS = {
    "true positive": (0, 170, 0),
    "false positive": (230, 0, 0),
    "false negative": (255, 140, 0),
}
# The ways an outcome may be asked for, besides its own name.
OUTCOME_WORDS = {
    "tp": "true positive",
    "hit": "true positive",
    "found": "true positive",
    "fp": "false positive",
    "false alarm": "false positive",
    "fn": "false negative",
    "miss": "false negative",
    "missed": "false negative",
}


def _outcome(said: str) -> str:
    """The outcome ``said`` means: "false negatives", "FN" and "missed" all
    mean a false negative."""
    words = " ".join(said.lower().replace("_", " ").replace("-", " ").split())
    for word in (words, words.removesuffix("es"), words.removesuffix("s")):
        if word in OUTCOME_COLOURS:
            return word
        if word in OUTCOME_WORDS:
            return OUTCOME_WORDS[word]
    raise ValueError(
        f"{said!r} is not an outcome: they are " + ", ".join(OUTCOME_COLOURS)
    )


class PipelineResults:
    """A pipeline's description and its results folders, for reading and editing.

    Args:
        pipeline: the pipeline whose results these are.
        roots: if given, only folders inside these may be read or edited.
    """

    # Images are made no larger than this on their longest side before they
    # are sent: enough to read a label, small enough to send quickly.
    MAX_IMAGE_EDGE = 1568

    def __init__(self, pipeline: Pipeline, roots: list[Path] | None = None):
        self.pipeline = pipeline
        self.roots = [Path(root).expanduser().resolve() for root in roots or []]
        self._lock = threading.Lock()

    # --- describing the pipeline ------------------------------------------------

    def describe(self) -> dict[str, Any]:
        """The pipeline's description, tasks and artefacts, as plain data."""
        pipeline = self.pipeline
        pipeline._ensure_workflow_connected()
        manager = pipeline.node_manager
        tasks = []
        for node in manager.get_task_nodes():
            task = node.get_task()
            settings = {
                key: value
                for key, value in task.serialize().items()
                if key not in {"type", "name", "description", "input", "output"}
            }
            tasks.append(
                {
                    "name": node.name,
                    "type": task.get_class_path(),
                    "description": task.description,
                    "inputs": [a.name for a in manager.get_parents_artefact(node)],
                    # Each run of the task gets all of these at once, as a list.
                    "inputs_given_as_lists": sorted(task.many_inputs),
                    "outputs": [a.name for a in manager.get_children_artefact(node)],
                    "settings": settings,
                }
            )
        artefacts = []
        for node in manager.get_artefact_nodes():
            artefact_type = pipeline.artefact_type(node)
            made_by, made_from = pipeline.artefact_makers(node)
            artefacts.append(
                {
                    "name": node.name,
                    "type": artefact_type.__name__,
                    "description": artefact_type.description(made_by, made_from),
                    "made_by": made_by,
                    "made_from": made_from,
                }
            )
        return {
            "name": pipeline.name,
            "description": pipeline.description,
            "version": pipeline.version,
            "results_folder_extension": f".{pipeline.ext}",
            "tasks": tasks,
            "artefacts": artefacts,
        }

    # --- listing and reading pages ------------------------------------------------

    def pages(self, folder: str | Path, offset: int = 0, limit: int = 100) -> dict:
        """The results folders (pages) in a folder, in name order, a part at a time."""
        folder = self._allowed(folder)
        found = [
            path
            for path in resolve_files([folder], [f".{self.pipeline.ext}"])
            if path.is_dir()
        ]
        part = found[offset : offset + limit] if limit > 0 else found[offset:]
        return {
            "total": len(found),
            "offset": offset,
            "pages": [{"page": path.name, "path": str(path)} for path in part],
        }

    def read(self, page: str | Path) -> dict:
        """A page's artefacts: each one's id, label, type and parents, and a
        text's value. Images are marked ``image: true``: see ``image``."""
        page = self._page(page)
        graph, records = self._graph(page)
        context = DisplayContext(records, page)
        artefacts = []
        for node_id in graph.nodes:
            node = graph.get_node(node_id)
            if node is None:  # a parent named on the page that it does not have
                continue
            entry = {
                "id": node_id,
                "label": node.label,
                "type": node.type,
                "parents": graph.parents(node_id),
            }
            kind = self._kind(node.type)
            if kind is Text:
                entry["value"] = self._text(context, records, node_id)
            elif kind is Image:
                entry["image"] = True
            elif kind is Geolocation:
                entry.update(self._geolocation(records[node_id]))
            artefacts.append(entry)
        return {
            "page": page.name,
            "path": str(page),
            "artefacts": artefacts,
            "edits": len(self.edits(page)),
        }

    def image(self, page: str | Path, artefact: str) -> tuple[bytes, str]:
        """An image artefact as JPEG (or PNG for masks) bytes, cropped and turned
        upright as the pipeline sees it, and made smaller if it is large."""
        page = self._page(page)
        graph, _ = self._graph(page)
        node_id = self._resolve(graph, artefact)
        node = graph.get_node(node_id)
        cls_ = load_class_from_string(node.type)
        if not issubclass(cls_, Image):
            raise ValueError(f"{artefact!r} is not an image: it is a {node.type}")
        loaded = ArtefactNode(node.label, types={cls_})
        loaded.process(node.label, page)
        item = loaded.items[node_id]
        format = "png" if "Segmentation" in cls_.__name__ else "jpeg"
        with tempfile.TemporaryDirectory() as folder:
            # PNG takes any image (a JPEG file cannot hold transparency).
            path = Path(folder) / "image.png"
            item.extract(path)
            image = PILImage.open(path)
            image.load()
        if max(image.size) > self.MAX_IMAGE_EDGE:
            image.thumbnail((self.MAX_IMAGE_EDGE, self.MAX_IMAGE_EDGE))
        buffer = io.BytesIO()
        if format == "jpeg" and image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        image.save(buffer, format=format.upper())
        return buffer.getvalue(), format

    # --- finding values --------------------------------------------------------------

    def find(
        self, folder: str | Path, label: str, pattern: str, regex: bool = False
    ) -> list[dict]:
        """The values of an artefact, across the pages in a folder, that contain
        ``pattern`` (ignoring case), or match it as a regular expression."""
        matcher = re.compile(pattern if regex else re.escape(pattern), re.IGNORECASE)
        found = []
        for listed in self.pages(folder, limit=0)["pages"]:
            page = Path(listed["path"])
            for artefact in self.read(page)["artefacts"]:
                value = artefact.get("value")
                if artefact["label"] != label or value is None:
                    continue
                if matcher.search(value):
                    found.append(
                        {
                            "page": page.name,
                            "path": str(page),
                            "id": artefact["id"],
                            "value": value,
                        }
                    )
        return found

    # --- editing ----------------------------------------------------------------------

    def edit(self, page: str | Path, artefact: str, value: str, reason: str) -> dict:
        """Set a text artefact's value, given by id or by label, and record the
        change with the old value and the reason."""
        if not reason.strip():
            raise ValueError("Give a reason for the edit: it is kept with the record")
        page = self._page(page)
        with self._lock:
            collectra_file = CollectraFile.from_data(page)
            graph = CollectraGraph.from_collectra_file(collectra_file)
            records = self._records(graph)
            node_id = self._resolve(graph, artefact)
            node = graph.get_node(node_id)
            if self._kind(node.type) is not Text:
                raise ValueError(
                    f"{artefact!r} is not a text: it is a {node.type}, "
                    "and only texts can be edited"
                )
            context = DisplayContext(records, page)
            old = self._text(context, records, node_id)
            if old == value:
                return {"changed": False, "id": node_id, "old": old, "new": value}
            path = context.text_path(node_id)
            if path:
                path.write_text(value, encoding="utf-8")
            else:
                graph.set_data(node_id, value)
                collectra_file.data = graph.to_data()
                collectra_file.save()
            self._record(page, node.label, node_id, old, value, reason)
        return {"changed": True, "id": node_id, "old": old, "new": value}

    # --- an evaluation's boxes ------------------------------------------------------

    def evaluation(
        self,
        file: str | Path,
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
    ) -> dict:
        """The boxes of a detector's evaluation (a file ``evaluate --boxes``
        saved) that match every filter given, a part at a time, with how many
        of each outcome each class has in the whole file."""
        outcomes = read_outcomes_csv(self._allowed(file))
        wanted = _outcome(outcome) if outcome else None

        def within(value, low, high) -> bool:
            if low is None and high is None:
                return True
            return value is not None and (
                (low is None or value >= low) and (high is None or value <= high)
            )

        matches = [
            (row, item)
            for row, item in enumerate(outcomes, start=1)
            if (wanted is None or item.outcome == wanted)
            and (not label or item.label == label)
            and (not page or page in Path(item.page).name)
            and (not confused_with or item.confused_with == confused_with)
            and within(item.confidence, min_confidence, max_confidence)
            and within(item.iou, min_iou, max_iou)
        ]
        counts: dict[str, dict[str, int]] = {}
        for item in outcomes:
            by_outcome = counts.setdefault(item.label, {})
            by_outcome[item.outcome] = by_outcome.get(item.outcome, 0) + 1
        part = matches[offset : offset + limit] if limit > 0 else matches[offset:]

        def rounded(value: float | None) -> float | None:
            return None if value is None else round(value, 3)

        return {
            "total": len(outcomes),
            "matches": len(matches),
            "offset": offset,
            "counts": counts,
            "boxes": [
                {
                    "row": row,
                    "page": Path(item.page).name,
                    "path": item.page,
                    "image": item.image,
                    "class": item.label,
                    "outcome": item.outcome,
                    "confused_with": item.confused_with,
                    "confidence": rounded(item.confidence),
                    "iou": rounded(item.iou),
                    "marked_id": item.marked_id,
                    "box": [rounded(v) for v in (item.x1, item.y1, item.x2, item.y2)],
                }
                for row, item in part
            ],
        }

    def evaluation_box(
        self, file: str | Path, row: int, margin: float = 0.5
    ) -> tuple[bytes, str]:
        """A box of an evaluation, drawn on its image with ``margin`` (a share
        of its size) around it: green for a true positive, red for a false
        positive and orange for a false negative (the marked box missed)."""
        outcomes = read_outcomes_csv(self._allowed(file))
        if not 1 <= row <= len(outcomes):
            raise ValueError(
                f"There is no row {row}: the evaluation has rows 1 to {len(outcomes)}"
            )
        item = outcomes[row - 1]
        page = self._page(item.page)
        # The box is in the coordinates of the file as it is stored.
        image = PILImage.open(page / item.image).convert("RGB")
        width, height = image.size
        left, top = item.x1 * width, item.y1 * height
        right, bottom = item.x2 * width, item.y2 * height
        line = max(3, round(max(width, height) / 300))
        ImageDraw.Draw(image).rectangle(
            (round(left), round(top), round(right) - 1, round(bottom) - 1),
            outline=OUTCOME_COLOURS[item.outcome],
            width=line,
        )
        around_x, around_y = margin * (right - left), margin * (bottom - top)
        image = image.crop(
            (
                max(0, round(left - around_x)),
                max(0, round(top - around_y)),
                min(width, round(right + around_x)),
                min(height, round(bottom + around_y)),
            )
        )
        if max(image.size) > self.MAX_IMAGE_EDGE:
            image.thumbnail((self.MAX_IMAGE_EDGE, self.MAX_IMAGE_EDGE))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=95, subsampling=0)
        return buffer.getvalue(), "jpeg"

    def edits(self, page: str | Path) -> list[dict]:
        """The recorded edits of a page, oldest first."""
        path = self._page(page) / EDITS_FILE
        if not path.is_file():
            return []
        return yaml.safe_load(path.read_text(encoding="utf-8")) or []

    # --- helpers ----------------------------------------------------------------------

    def _record(self, page, label, node_id, old, new, reason) -> None:
        records = self.edits(page)
        records.append(
            {
                "time": datetime.now().isoformat(timespec="seconds"),
                "by": EDITED_BY,
                "artefact": label,
                "id": node_id,
                "old": old,
                "new": new,
                "reason": reason.strip(),
            }
        )
        (page / EDITS_FILE).write_text(
            yaml.safe_dump(records, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    def _allowed(self, path: str | Path) -> Path:
        path = Path(path).expanduser().resolve()
        if self.roots and not any(path.is_relative_to(root) for root in self.roots):
            allowed = ", ".join(str(root) for root in self.roots)
            raise PermissionError(f"{path} is outside the allowed folders: {allowed}")
        return path

    def _page(self, page: str | Path) -> Path:
        page = self._allowed(page)
        if not (page / RESULTS_FILE).is_file():
            raise ValueError(f"{page} is not a results folder: it has no results file")
        return page

    @staticmethod
    def _graph(page: Path) -> tuple[CollectraGraph, dict]:
        graph = CollectraGraph.from_collectra_file(CollectraFile.from_data(page))
        return graph, PipelineResults._records(graph)

    @staticmethod
    def _records(graph: CollectraGraph) -> dict:
        return {
            node_id: {**graph.get_node(node_id).model_dump(), "label": node.label}
            for node_id in graph.nodes
            if (node := graph.get_node(node_id))
        }

    @staticmethod
    def _resolve(graph: CollectraGraph, artefact: str) -> str:
        if graph.get_node(artefact) is not None:
            return artefact
        ids = [i for i in graph.nodes if graph.get_label(i) == artefact]
        if not ids:
            raise ValueError(f"No artefact {artefact!r} on this page")
        if len(ids) > 1:
            raise ValueError(
                f"The page has {len(ids)} artefacts labelled {artefact!r}: "
                f"give one by its id ({', '.join(ids)})"
            )
        return ids[0]

    @staticmethod
    def _kind(type_path: str) -> type | None:
        try:
            cls_ = load_class_from_string(type_path)
        except Exception:
            return None  # an unknown type is neither a text nor an image
        for kind in (Text, Image, Geolocation):
            if isinstance(cls_, type) and issubclass(cls_, kind):
                return kind
        return None

    @staticmethod
    def _geolocation(record: dict) -> dict:
        """A geolocation's text and fields, or why it cannot be on the earth."""
        keys = ("latitude", "longitude", "datum", "uncertainty_m", "verbatim", "method")
        given = {key: record[key] for key in keys if key in record}
        try:
            point = Geolocation(name=record.get("label", ""), **given)
        except ValidationError as error:
            return {"problem": f"not a valid geolocation: {error}"}
        return {
            "value": point(),
            "geolocation": {key: getattr(point, key) for key in keys},
        }

    @staticmethod
    def _text(context: DisplayContext, records: dict, node_id: str) -> str:
        path = context.text_path(node_id)
        if path:
            return path.read_text(encoding="utf-8")
        record = records[node_id]
        return "" if record.get("path") else str(record.get("data") or "")
