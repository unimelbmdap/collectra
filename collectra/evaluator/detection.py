"""Scoring an object detector's boxes against boxes marked by hand.

The measures are the usual ones for object detection, worked out as COCO does:

- **AP50**: average precision for one class, counting a box as found when it
  overlaps a marked box of the same class by at least half (IoU >= 0.5).
- **AP50-95**: the mean of the average precision at IoU 0.5, 0.55, ... 0.95,
  which rewards boxes that fit closely.
- **mAP50, mAP50-95**: those, averaged over the classes that have marked
  boxes.
- **Precision, recall, F1**: at IoU 0.5, counting only the boxes the detector
  is at least ``threshold`` sure of, as the pipeline keeps when it runs.

Average precision uses every box, however unsure (detectors are run with a
very low threshold to evaluate), sorted from the surest down, and is read at
COCO's 101 recall points.

It needs no machine-learning library, so every detector is scored the same way.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel
from rich.table import Table

__all__ = [
    "IOU_THRESHOLDS",
    "Box",
    "ClassMetrics",
    "DetectionReport",
    "detection_metrics",
    "iou",
]

IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * step, 2) for step in range(10))
RECALL_POINTS = tuple(step / 100 for step in range(101))


class Box(BaseModel):
    """A box on a page, as left, top, right and bottom (in any units, the same
    for every box of a page). A detector's box has a confidence; a marked box
    has none."""

    page: str
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float | None = None


def iou(a: Box, b: Box) -> float:
    """How much two boxes overlap: their intersection over their union."""
    width = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    height = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = width * height
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def _sure_first(boxes: list[Box]) -> list[Box]:
    def sureness(box: Box) -> float:
        return 1.0 if box.confidence is None else box.confidence

    return sorted(boxes, key=sureness, reverse=True)


def _matches(gold: list[Box], predicted: list[Box], threshold: float) -> list[bool]:
    """For each predicted box, surest first, whether it finds a marked box not
    already found, overlapping it by at least ``threshold``."""
    by_page: dict[str, list[Box]] = {}
    for box in gold:
        by_page.setdefault(box.page, []).append(box)
    found: set[int] = set()
    hits = []
    for box in predicted:
        best, best_iou = None, threshold
        for candidate in by_page.get(box.page, []):
            if id(candidate) in found:
                continue
            overlap = iou(box, candidate)
            if overlap >= best_iou:
                best, best_iou = candidate, overlap
        if best is not None:
            found.add(id(best))
        hits.append(best is not None)
    return hits


def _average_precision(hits: list[bool], marked: int) -> float:
    """COCO's average precision, from whether each box (surest first) is a hit."""
    recalls, precisions = [], []
    true = 0
    for count, hit in enumerate(hits, start=1):
        true += hit
        recalls.append(true / marked)
        precisions.append(true / count)
    # The best precision at each recall or beyond.
    for index in range(len(precisions) - 2, -1, -1):
        precisions[index] = max(precisions[index], precisions[index + 1])
    total, index = 0.0, 0
    for point in RECALL_POINTS:
        while index < len(recalls) and recalls[index] < point:
            index += 1
        total += precisions[index] if index < len(recalls) else 0.0
    return total / len(RECALL_POINTS)


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


class ClassMetrics(BaseModel):
    """How well one class is found. ``ap50`` and ``ap50_95`` are None for a
    class with no marked boxes."""

    label: str
    support: int  # marked boxes
    predictions: int  # boxes found at the threshold
    hits: int  # of those, the ones that match a marked box
    ap50: float | None
    ap50_95: float | None
    precision: float
    recall: float
    f1: float


class DetectionReport(BaseModel):
    """How well a detector finds the marked boxes, overall and per class."""

    classes: list[ClassMetrics]
    map50: float
    map50_95: float
    precision: float
    recall: float
    f1: float
    threshold: float
    pages: int = 0
    title: str = ""

    def rows(self) -> list[dict]:
        """One row for all classes, then one per class."""

        def row(label, support, predictions, map50, map50_95, p, r, f1) -> dict:
            return {
                "class": label,
                "support": support,
                "predictions": predictions,
                "mAP50": map50,
                "mAP50-95": map50_95,
                "precision": p,
                "recall": r,
                "F1": f1,
            }

        rows = [
            row(
                "all",
                sum(c.support for c in self.classes),
                sum(c.predictions for c in self.classes),
                self.map50,
                self.map50_95,
                self.precision,
                self.recall,
                self.f1,
            )
        ]
        for c in self.classes:
            rows.append(
                row(
                    c.label,
                    c.support,
                    c.predictions,
                    c.ap50,
                    c.ap50_95,
                    c.precision,
                    c.recall,
                    c.f1,
                )
            )
        return rows

    def save_csv(self, path: Path) -> None:
        rows = self.rows()
        with open(path, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: "" if v is None else v for k, v in row.items()})

    def table(self) -> Table:
        """The report as a rich table, the "all" row first and in bold."""
        table = Table(title=self.title or None, title_justify="left")
        table.add_column("Class", style="bold")
        for heading in ("Boxes", "Found", "mAP50", "mAP50-95", "P", "R", "F1"):
            table.add_column(heading, justify="right", no_wrap=True)

        def number(value) -> str:
            return "–" if value is None else f"{value:.3f}"

        for index, row in enumerate(self.rows()):
            table.add_row(
                row["class"],
                str(row["support"]),
                str(row["predictions"]),
                *(number(row[k]) for k in ("mAP50", "mAP50-95")),
                *(number(row[k]) for k in ("precision", "recall", "F1")),
                style="bold" if index == 0 else None,
                end_section=index == 0,
            )
        return table


def detection_metrics(
    gold: Iterable[Box],
    predicted: Iterable[Box],
    threshold: float,
    classes: Iterable[str] = (),
) -> DetectionReport:
    """Score ``predicted`` boxes against ``gold`` (marked) boxes. ``classes``
    gives the order of the classes; others follow in the order they appear."""
    gold, predicted = list(gold), list(predicted)
    labels = list(dict.fromkeys([*classes, *(b.label for b in gold + predicted)]))
    results = []
    for label in labels:
        marked = [b for b in gold if b.label == label]
        found = _sure_first([b for b in predicted if b.label == label])
        kept = [b for b in found if b.confidence is None or b.confidence >= threshold]
        hits = sum(_matches(marked, kept, IOU_THRESHOLDS[0]))
        aps = (
            [
                _average_precision(_matches(marked, found, t), len(marked))
                for t in IOU_THRESHOLDS
            ]
            if marked
            else None
        )
        precision = hits / len(kept) if kept else 0.0
        recall = hits / len(marked) if marked else 0.0
        results.append(
            ClassMetrics(
                label=label,
                support=len(marked),
                predictions=len(kept),
                hits=hits,
                ap50=aps[0] if aps else None,
                ap50_95=sum(aps) / len(aps) if aps else None,
                precision=precision,
                recall=recall,
                f1=_f1(precision, recall),
            )
        )
    scored = [c for c in results if c.ap50 is not None]
    hits = sum(c.hits for c in results)
    kept = sum(c.predictions for c in results)
    marked = sum(c.support for c in results)
    precision = hits / kept if kept else 0.0
    recall = hits / marked if marked else 0.0
    return DetectionReport(
        classes=results,
        map50=sum(c.ap50 for c in scored) / len(scored) if scored else 0.0,
        map50_95=sum(c.ap50_95 for c in scored) / len(scored) if scored else 0.0,
        precision=precision,
        recall=recall,
        f1=_f1(precision, recall),
        threshold=threshold,
    )
