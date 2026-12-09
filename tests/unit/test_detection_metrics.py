"""Scoring an object detector against marked-up pages: COCO-style average
precision (mAP50, mAP50-95), and precision and recall at the task's threshold."""

import pytest

from collectra.evaluator.detection import (
    IOU_THRESHOLDS,
    Box,
    box_outcomes,
    confusion_matrix,
    detection_metrics,
    iou,
    read_outcomes_csv,
    save_outcomes_csv,
)


def box(label, x1, y1, x2, y2, confidence=None, page="p1", image="", id=""):
    return Box(
        page=page,
        image=image,
        id=id,
        label=label,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        confidence=confidence,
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


def test_boxes_on_other_images_of_a_page_do_not_match():
    gold = [box("label", 0, 0, 1, 1, image="front.jpg")]
    predicted = [box("label", 0, 0, 1, 1, 0.9, image="back.jpg")]
    assert detection_metrics(gold, predicted, threshold=0.25).recall == 0


def test_each_box_is_a_true_positive_a_false_positive_or_a_false_negative():
    gold = [
        box("label", 0, 0, 10, 10, id="label-0"),
        box("label", 20, 20, 30, 30, id="label-1"),
    ]
    predicted = [
        box("label", 0, 0, 10, 8, 0.9),  # finds label-0, IoU 0.8
        box("label", 22, 20, 32, 30, 0.8),  # misses label-1: IoU 0.67 < 0.7
        box("label", 50, 50, 60, 60, 0.1),  # below the threshold: left out
    ]
    outcomes = box_outcomes(gold, predicted, threshold=0.25, iou_threshold=0.7)
    found = {(o.outcome, o.marked_id, o.confidence) for o in outcomes}
    assert found == {
        ("true positive", "label-0", 0.9),
        ("false positive", "", 0.8),
        ("false negative", "label-1", None),
    }
    by_kind = {o.outcome: o for o in outcomes}
    assert by_kind["true positive"].iou == pytest.approx(0.8)
    # A near miss says how near it came, either way.
    assert by_kind["false positive"].iou == pytest.approx(80 / 120)
    assert by_kind["false negative"].iou == pytest.approx(80 / 120)
    # The box given is the detector's, or for a missed box the marked one.
    assert (by_kind["false positive"].x1, by_kind["false negative"].x1) == (22, 20)


def test_a_box_far_from_any_other_has_no_overlap():
    outcomes = box_outcomes([box("label", 0, 0, 1, 1)], [], threshold=0.25)
    assert [(o.outcome, o.iou) for o in outcomes] == [("false negative", 0.0)]


def test_outcomes_are_in_order_of_page_then_class(tmp_path):
    gold = [box("stamp", 0, 0, 1, 1, page="b"), box("label", 0, 0, 1, 1, page="a")]
    outcomes = box_outcomes(gold, [], threshold=0.25, classes=["stamp", "label"])
    assert [(o.page, o.label) for o in outcomes] == [("a", "label"), ("b", "stamp")]
    path = tmp_path / "boxes.csv"
    save_outcomes_csv(outcomes, path)
    lines = path.read_text().splitlines()
    assert lines[0].startswith(
        "page,image,class,outcome,confused_with,confidence,iou,marked_id"
    )
    assert len(lines) == 3 and ",false negative,," in lines[1]


def test_the_confusion_matrix(tmp_path):
    gold = [
        box("label", 0, 0, 1, 1),
        box("label", 2, 2, 3, 3),
        box("stamp", 4, 4, 5, 5),
        box("stamp", 6, 6, 7, 7),
    ]
    predicted = [
        box("label", 0, 0, 1, 1, 0.9),  # right
        box("stamp", 2, 2, 3, 3, 0.8),  # a label taken for a stamp
        box("stamp", 4, 4, 5, 5, 0.7),  # right
        box("label", 9, 9, 10, 10, 0.6),  # nothing there
        box("stamp", 6, 6, 7, 7, 0.1),  # below the threshold: the stamp is missed
    ]
    matrix = confusion_matrix(gold, predicted, threshold=0.25)
    assert matrix.labels == ["label", "stamp", "background"]
    # Rows are the marked class, columns what the detector called it.
    assert matrix.counts == [[1, 1, 0], [0, 1, 1], [1, 0, 0]]
    assert matrix.table().row_count == 3
    path = tmp_path / "confusion.csv"
    matrix.save_csv(path)
    lines = path.read_text().splitlines()
    assert lines[0] == "marked / found,label,stamp,background"
    assert lines[1] == "label,1,1,0"


def test_one_marked_box_is_matched_once_in_the_confusion_matrix():
    gold = [box("label", 0, 0, 1, 1)]
    predicted = [box("label", 0, 0, 1, 1, 0.9), box("stamp", 0, 0, 1, 0.9, 0.8)]
    matrix = confusion_matrix(gold, predicted, threshold=0.25, classes=["label"])
    assert matrix.labels == ["label", "stamp", "background"]
    assert matrix.counts == [[1, 0, 0], [0, 0, 0], [0, 1, 0]]


def test_a_box_found_on_an_image_with_nothing_marked_is_background():
    predicted = [box("label", 0, 0, 1, 1, 0.9, page="empty")]
    matrix = confusion_matrix([box("label", 0, 0, 1, 1)], predicted, threshold=0.25)
    assert matrix.counts == [[0, 1], [1, 0]]


def test_a_box_found_as_another_class_says_which(tmp_path):
    """The missed box says what it was found as, and the false positive what
    was really there, matched as the confusion matrix matches them."""
    gold = [box("label", 0, 0, 1, 1, id="label-0"), box("stamp", 2, 2, 3, 3)]
    predicted = [
        box("stamp", 0, 0, 1, 1, 0.9),  # the label, taken for a stamp
        box("stamp", 2, 2, 3, 3, 0.8),  # right
        box("label", 5, 5, 6, 6, 0.7),  # nothing there
    ]
    outcomes = box_outcomes(gold, predicted, threshold=0.25)
    seen = {(o.label, o.outcome, o.confused_with) for o in outcomes}
    assert seen == {
        ("label", "false negative", "stamp"),
        ("stamp", "false positive", "label"),
        ("stamp", "true positive", ""),
        ("label", "false positive", ""),
    }
    matrix = confusion_matrix(gold, predicted, threshold=0.25)
    assert matrix.counts[0][1] == 1  # the same one label, found as a stamp
    path = tmp_path / "boxes.csv"
    save_outcomes_csv(outcomes, path)
    assert path.read_text().startswith(
        "page,image,class,outcome,confused_with,confidence"
    )
    assert read_outcomes_csv(path) == outcomes


def test_a_file_saved_before_confused_with_is_still_read(tmp_path):
    path = tmp_path / "boxes.csv"
    path.write_text(
        "page,image,class,outcome,confidence,iou,marked_id,x1,y1,x2,y2\n"
        "p,a.jpg,label,false negative,,0.0,label-0,0,0,1,1\n"
    )
    [outcome] = read_outcomes_csv(path)
    assert outcome.confused_with == "" and outcome.confidence is None


def test_the_csv_files_are_saved_into_a_missing_folder(tmp_path):
    gold = [box("label", 0, 0, 1, 1)]
    predicted = [box("label", 0, 0, 1, 1, 0.9)]
    folder = tmp_path / "missing" / "nested"
    detection_metrics(gold, predicted, threshold=0.25).save_csv(folder / "m.csv")
    save_outcomes_csv(box_outcomes(gold, predicted, threshold=0.25), folder / "b.csv")
    confusion_matrix(gold, predicted, threshold=0.25).save_csv(folder / "c.csv")
    assert all((folder / name).is_file() for name in ("m.csv", "b.csv", "c.csv"))
