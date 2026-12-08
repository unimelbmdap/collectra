"""Scoring an object detector against marked-up pages: COCO-style average
precision (mAP50, mAP50-95), and precision and recall at the task's threshold."""

import pytest

from collectra.evaluator.detection import (
    IOU_THRESHOLDS,
    Box,
    detection_metrics,
    iou,
)


def box(label, x1, y1, x2, y2, confidence=None, page="p1"):
    return Box(
        page=page, label=label, x1=x1, y1=y1, x2=x2, y2=y2, confidence=confidence
    )


def test_iou():
    assert iou(box("a", 0, 0, 2, 2), box("a", 0, 0, 2, 2)) == 1
    assert iou(box("a", 0, 0, 2, 2), box("a", 1, 0, 3, 2)) == pytest.approx(1 / 3)
    assert iou(box("a", 0, 0, 1, 1), box("a", 2, 2, 3, 3)) == 0
    assert iou(box("a", 0, 0, 0, 0), box("a", 0, 0, 0, 0)) == 0


def test_the_iou_thresholds_are_cocos():
    assert IOU_THRESHOLDS[0] == 0.5 and IOU_THRESHOLDS[-1] == pytest.approx(0.95)
    assert len(IOU_THRESHOLDS) == 10


def test_perfect_predictions_score_one():
    gold = [box("label", 0, 0, 1, 1), box("stamp", 2, 2, 3, 3)]
    predicted = [box("label", 0, 0, 1, 1, 0.9), box("stamp", 2, 2, 3, 3, 0.8)]
    report = detection_metrics(gold, predicted, threshold=0.25)
    assert report.map50 == pytest.approx(1)
    assert report.map50_95 == pytest.approx(1)
    assert report.precision == 1 and report.recall == 1
    assert [c.label for c in report.classes] == ["label", "stamp"]


def test_a_loose_box_counts_only_at_the_lower_ious():
    # IoU 0.6: a match at 0.5, 0.55 and 0.6, but not from 0.65 up.
    gold = [box("label", 0, 0, 10, 10)]
    predicted = [box("label", 0, 0, 10, 6, 0.9)]
    report = detection_metrics(gold, predicted, threshold=0.25)
    assert report.map50 == pytest.approx(1)
    assert report.map50_95 == pytest.approx(0.3)


def test_a_surer_false_detection_lowers_the_average_precision():
    gold = [box("label", 0, 0, 1, 1)]
    predicted = [box("label", 5, 5, 6, 6, 0.9), box("label", 0, 0, 1, 1, 0.8)]
    report = detection_metrics(gold, predicted, threshold=0.25)
    assert report.map50 == pytest.approx(0.5)
    assert report.precision == 0.5 and report.recall == 1


def test_a_missed_box_halves_the_recall():
    gold = [box("label", 0, 0, 1, 1), box("label", 2, 2, 3, 3)]
    predicted = [box("label", 0, 0, 1, 1, 0.9)]
    report = detection_metrics(gold, predicted, threshold=0.25)
    assert report.recall == 0.5 and report.precision == 1
    assert report.map50 == pytest.approx(51 / 101)  # COCO's 101 recall points


def test_a_box_of_the_wrong_class_does_not_match():
    gold = [box("label", 0, 0, 1, 1)]
    predicted = [box("stamp", 0, 0, 1, 1, 0.9)]
    report = detection_metrics(gold, predicted, threshold=0.25)
    assert report.map50 == 0 and report.recall == 0 and report.precision == 0
    # A class with nothing marked is not in the mean, but its false
    # detections still count against the precision.
    assert [c.label for c in report.classes] == ["label", "stamp"]
    stamp = report.classes[1]
    assert stamp.support == 0 and stamp.ap50 is None and stamp.predictions == 1


def test_two_detections_of_one_box_are_one_hit_and_one_false():
    gold = [box("label", 0, 0, 1, 1)]
    predicted = [box("label", 0, 0, 1, 1, 0.9), box("label", 0, 0, 1, 1, 0.8)]
    report = detection_metrics(gold, predicted, threshold=0.25)
    assert report.precision == 0.5 and report.recall == 1


def test_precision_and_recall_use_only_detections_at_the_threshold():
    gold = [box("label", 0, 0, 1, 1), box("label", 2, 2, 3, 3)]
    predicted = [box("label", 0, 0, 1, 1, 0.9), box("label", 2, 2, 3, 3, 0.1)]
    report = detection_metrics(gold, predicted, threshold=0.5)
    assert report.recall == 0.5 and report.precision == 1
    assert report.map50 == pytest.approx(1)  # every detection counts for AP


def test_boxes_on_other_pages_do_not_match():
    gold = [box("label", 0, 0, 1, 1, page="p1")]
    predicted = [box("label", 0, 0, 1, 1, 0.9, page="p2")]
    assert detection_metrics(gold, predicted, threshold=0.25).recall == 0


def test_classes_are_in_the_order_given():
    gold = [box("stamp", 0, 0, 1, 1), box("label", 2, 2, 3, 3)]
    report = detection_metrics(gold, [], threshold=0.25, classes=["label", "stamp"])
    assert [c.label for c in report.classes] == ["label", "stamp"]
    assert report.classes[0].f1 == 0


def test_nothing_to_score():
    report = detection_metrics([], [], threshold=0.25)
    assert report.map50 == 0 and report.map50_95 == 0
    assert report.precision == 0 and report.recall == 0 and report.f1 == 0


def test_the_report_as_rows_and_a_table(tmp_path):
    gold = [box("label", 0, 0, 1, 1)]
    report = detection_metrics(gold, [box("label", 0, 0, 1, 1, 0.9)], threshold=0.25)
    rows = report.rows()
    assert rows[0]["class"] == "all" and rows[0]["mAP50"] == pytest.approx(1)
    assert rows[1]["class"] == "label" and rows[1]["support"] == 1
    path = tmp_path / "metrics.csv"
    report.save_csv(path)
    lines = path.read_text().splitlines()
    assert lines[0].startswith("class,") and len(lines) == 3
    assert report.table().row_count == 2
