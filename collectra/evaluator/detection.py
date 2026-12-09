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

It can also say what happened to each box (a true positive, a false positive or
a false negative: in object detection there are no true negatives, as the empty
background cannot be counted), and give a confusion matrix of which class each
marked box was taken for.

It needs no machine-learning library, so every detector is scored the same way.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from rich.table import Table

__all__ = [
    "IOU_THRESHOLDS",
    "Box",
    "BoxOutcome",
    "ClassMetrics",
    "ConfusionMatrix",
    "DetectionReport",
    "box_outcomes",
    "confusion_matrix",
    "detection_metrics",
    "iou",
    "read_outcomes_csv",
    "save_outcomes_csv",
]

IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * step, 2) for step in range(10))
RECALL_POINTS = tuple(step / 100 for step in range(101))
BACKGROUND = "background"


class Box(BaseModel):
    """A box on an image of a page, as left, top, right and bottom (in any
    units, the same for every box of the image). A detector's box has a
    confidence; a marked box has none, and may have the id of its artefact."""

    page: str
    image: str = ""
    id: str = ""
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


def _where(box: Box) -> tuple[str, str]:
    return box.page, box.image


def _by_image(boxes: list[Box]) -> dict[tuple[str, str], list[Box]]:
    by_image: dict[tuple[str, str], list[Box]] = {}
    for box in boxes:
        by_image.setdefault(_where(box), []).append(box)
    return by_image


def _pairs(
    gold: list[Box], predicted: list[Box], threshold: float
) -> list[tuple[Box | None, float]]:
    """For each predicted box, surest first, the marked box it finds (one not
    already found, overlapping it by at least ``threshold``) and the overlap."""
    by_image = _by_image(gold)
    found: set[int] = set()
    pairs = []
    for box in predicted:
        best, best_iou = None, threshold
        for candidate in by_image.get(_where(box), []):
            if id(candidate) in found:
                continue
            overlap = iou(box, candidate)
            if overlap >= best_iou:
                best, best_iou = candidate, overlap
        if best is not None:
            found.add(id(best))
        pairs.append((best, best_iou))
    return pairs


def _matches(gold: list[Box], predicted: list[Box], threshold: float) -> list[bool]:
    """For each predicted box, surest first, whether it finds a marked box."""
    return [best is not None for best, _ in _pairs(gold, predicted, threshold)]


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


def _kept(boxes: Iterable[Box], threshold: float) -> list[Box]:
    return [b for b in boxes if b.confidence is None or b.confidence >= threshold]


def _labels(classes: Iterable[str], boxes: Iterable[Box]) -> list[str]:
    return list(dict.fromkeys([*classes, *(b.label for b in boxes)]))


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
        Path(path).parent.mkdir(parents=True, exist_ok=True)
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
    results = []
    for label in _labels(classes, gold + predicted):
        marked = [b for b in gold if b.label == label]
        found = _sure_first([b for b in predicted if b.label == label])
        kept = _kept(found, threshold)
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


Outcome = Literal["true positive", "false positive", "false negative"]


class BoxOutcome(BaseModel):
    """What happened to one box, at the threshold and the IoU that count.

    The box is the detector's for a true or false positive, and the marked one
    for a false negative (a box the detector missed). ``iou`` is how much it
    overlaps: for a true positive, the box it found; otherwise the nearest box
    of the same class on the other side, so a near miss shows as one.

    ``confused_with`` is the other class, when the box was found as one: for a
    missed box, the class the detector called it; for a false positive, the
    class of the marked box it lies on. These pairs are the off-diagonal cells
    of the confusion matrix."""

    page: str
    image: str
    label: str
    outcome: Outcome
    confused_with: str = ""
    confidence: float | None
    iou: float
    marked_id: str  # the marked box's artefact, for a true positive or a miss
    x1: float
    y1: float
    x2: float
    y2: float


def box_outcomes(
    gold: Iterable[Box],
    predicted: Iterable[Box],
    threshold: float,
    iou_threshold: float = IOU_THRESHOLDS[0],
    classes: Iterable[str] = (),
) -> list[BoxOutcome]:
    """Each box the detector kept at ``threshold``, and each marked box it
    missed, as a true positive, a false positive or a false negative; in order
    of page, image and class (``classes`` first)."""
    gold, predicted = list(gold), list(predicted)
    labels = _labels(classes, gold + predicted)
    outcomes = []
    taken_for: dict[int, str] = {}  # a box's id: the other class it was matched to
    for marked, found in _any_class_pairs(
        gold, _kept(predicted, threshold), iou_threshold
    ):
        if marked.label != found.label:
            taken_for[id(marked)], taken_for[id(found)] = found.label, marked.label

    def outcome(box: Box, kind: Outcome, overlap: float, marked_id: str):
        outcomes.append(
            BoxOutcome(
                page=box.page,
                image=box.image,
                label=box.label,
                outcome=kind,
                confused_with=(
                    "" if kind == "true positive" else taken_for.get(id(box), "")
                ),
                confidence=box.confidence,
                iou=overlap,
                marked_id=marked_id,
                x1=box.x1,
                y1=box.y1,
                x2=box.x2,
                y2=box.y2,
            )
        )

    def nearest(box: Box, others: list[Box]) -> float:
        return max(
            (iou(box, other) for other in others if _where(other) == _where(box)),
            default=0.0,
        )

    for label in labels:
        marked = [b for b in gold if b.label == label]
        kept = _kept(_sure_first([b for b in predicted if b.label == label]), threshold)
        found = set()
        for box, (best, overlap) in zip(kept, _pairs(marked, kept, iou_threshold)):
            if best is None:
                outcome(box, "false positive", nearest(box, marked), "")
            else:
                found.add(id(best))
                outcome(box, "true positive", overlap, best.id)
        for box in marked:
            if id(box) not in found:
                outcome(box, "false negative", nearest(box, kept), box.id)
    order = {label: index for index, label in enumerate(labels)}
    return sorted(outcomes, key=lambda o: (o.page, o.image, order[o.label]))


def save_outcomes_csv(outcomes: list[BoxOutcome], path: Path) -> None:
    """Save the outcomes, one box a row, with ``class`` for the label."""
    names = ["class" if name == "label" else name for name in BoxOutcome.model_fields]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        for item in outcomes:
            writer.writerow(
                "" if value is None else value for value in item.model_dump().values()
            )


def read_outcomes_csv(path: Path) -> list[BoxOutcome]:
    """The outcomes saved by ``save_outcomes_csv``, in the file's order."""
    names = ["class" if name == "label" else name for name in BoxOutcome.model_fields]
    with open(path, newline="") as stream:
        reader = csv.DictReader(stream)
        older = [name for name in names if name != "confused_with"]
        if reader.fieldnames not in (names, older):
            raise ValueError(
                f"{path} is not a file of an evaluation's boxes, as "
                "evaluate --boxes saves it"
            )
        return [
            BoxOutcome(
                **{
                    **row,
                    "label": row["class"],
                    "confidence": row["confidence"] or None,
                    "confused_with": row.get("confused_with", ""),
                }
            )
            for row in reader
        ]


class ConfusionMatrix(BaseModel):
    """How many marked boxes of each class (a row) the detector took for each
    class (a column). The last row and column are the background: a box found
    where nothing was marked, and a marked box that was missed."""

    labels: list[str]
    counts: list[list[int]]

    def table(self) -> Table:
        table = Table(
            title="Confusion matrix: marked (rows), found (columns)",
            title_justify="left",
        )
        table.add_column("", style="bold")
        for label in self.labels:
            table.add_column(label, justify="right")
        for row, (label, counts) in enumerate(zip(self.labels, self.counts)):
            table.add_row(
                label,
                *(
                    f"[green]{count}[/green]" if row == column and count else str(count)
                    for column, count in enumerate(counts)
                ),
            )
        return table

    def save_csv(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["marked / found", *self.labels])
            for label, counts in zip(self.labels, self.counts):
                writer.writerow([label, *counts])


def confusion_matrix(
    gold: Iterable[Box],
    predicted: Iterable[Box],
    threshold: float,
    iou_threshold: float = IOU_THRESHOLDS[0],
    classes: Iterable[str] = (),
) -> ConfusionMatrix:
    """Match the boxes kept at ``threshold`` to marked boxes whatever their
    class, closest overlap first, each box at most once; then count each match
    by the marked class and the class it was found as."""
    gold, predicted = list(gold), _kept(predicted, threshold)
    labels = [*_labels(classes, gold + predicted), BACKGROUND]
    index = {label: position for position, label in enumerate(labels)}
    counts = [[0] * len(labels) for _ in labels]
    background = index[BACKGROUND]
    matched = set()
    for marked, found in _any_class_pairs(gold, predicted, iou_threshold):
        matched |= {id(marked), id(found)}
        counts[index[marked.label]][index[found.label]] += 1
    for box in gold:
        if id(box) not in matched:
            counts[index[box.label]][background] += 1
    for box in predicted:
        if id(box) not in matched:
            counts[background][index[box.label]] += 1
    return ConfusionMatrix(labels=labels, counts=counts)


def _any_class_pairs(
    gold: list[Box], found: list[Box], iou_threshold: float
) -> list[tuple[Box, Box]]:
    """Marked and found boxes on the same image matched whatever their class,
    closest overlap first, each box at most once."""
    pairs = []
    found_by_image = _by_image(found)
    for where, marked in _by_image(gold).items():
        here = found_by_image.get(where, [])
        overlaps = sorted(
            (
                (iou(m, f), m_index, f_index)
                for m_index, m in enumerate(marked)
                for f_index, f in enumerate(here)
            ),
            reverse=True,
        )
        used_marked, used_found = set(), set()
        for overlap, m_index, f_index in overlaps:
            if overlap < iou_threshold:
                break
            if m_index in used_marked or f_index in used_found:
                continue
            used_marked.add(m_index)
            used_found.add(f_index)
            pairs.append((marked[m_index], here[f_index]))
    return pairs
