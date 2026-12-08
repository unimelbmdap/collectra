"""``evaluate``: every object detector can be scored against pages whose
regions were marked by hand, with the same command and the same metrics."""

import pytest
import yaml
from PIL import Image as PILImage

from collectra import ObjectDetectorRFDETR, ObjectDetectorYOLO
from collectra.cli import CLI_KIND
from collectra.pipelines.base import Pipeline
from collectra.tasks.object_detection.base import ObjectDetector
from tests.unit.detector_plugin import Scripted

SCRIPTED = "tests.unit.detector_plugin.Scripted"


@pytest.fixture(autouse=True)
def fresh_script():
    Scripted.FOUND = {}
    Scripted.THRESHOLDS = []
    Scripted.FOLDERS = []
    Scripted.RESOLUTIONS = []


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "finder"
    folder.mkdir()
    (folder / "pipeline.yaml").write_text(
        yaml.safe_dump(
            {
                "Finder": {
                    "type": "collectra.Pipeline",
                    "ext": "finder",
                    "version": "0.1.0",
                },
                "finder": {
                    "type": SCRIPTED,
                    "input": "photo",
                    "output": ["label", "stamp"],
                    "threshold": 0.4,
                },
            },
            sort_keys=False,
        )
    )
    return folder


def make_page(root, name, boxes, partition=""):
    """A page whose ``boxes`` (label, x, y, w, h) were marked by hand."""
    page = root / f"{name}.finder"
    page.mkdir(parents=True)
    PILImage.new("RGB", (100, 80)).save(page / f"{name}.png")
    data = {
        "results": {
            "type": "collectra.Results",
            **({"partition": partition} if partition else {}),
        },
        "photo": {"type": "collectra.Image", "id": "photo", "data": f"{name}.png"},
    }
    for index, (label, x, y, w, h) in enumerate(boxes):
        data.setdefault(label, []).append(
            {
                "type": "collectra.ImageCrop",
                "id": f"{label}-{index}",
                "parents": "photo",
                "data": f"{name}.png",
                "x_center": x,
                "y_center": y,
                "width_relative": w,
                "height_relative": h,
            }
        )
    (page / "results.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return page


def finder(folder) -> Scripted:
    pipeline = Pipeline.from_file(folder)
    pipeline.connect()
    return pipeline.node_manager.resolve_node("finder").get_task()


@pytest.fixture
def pages(tmp_path):
    root = tmp_path / "gold"
    make_page(root, "a", [("label", 0.3, 0.3, 0.2, 0.2), ("stamp", 0.7, 0.7, 0.1, 0.1)])
    make_page(root, "b", [("label", 0.5, 0.5, 0.4, 0.4)], partition="test")
    return root


def test_a_detector_that_finds_every_box_scores_one(folder, pages, capsys):
    Scripted.FOUND = {
        "a.png": [
            ("label", 0.3, 0.3, 0.2, 0.2, 0.9),
            ("stamp", 0.7, 0.7, 0.1, 0.1, 0.8),
        ],
        "b.png": [("label", 0.5, 0.5, 0.4, 0.4, 0.95)],
    }
    report = finder(folder).evaluate([str(pages)])
    assert report.map50 == pytest.approx(1) and report.map50_95 == pytest.approx(1)
    assert report.precision == 1 and report.recall == 1
    assert report.pages == 2
    assert {c.label: c.support for c in report.classes} == {"label": 2, "stamp": 1}
    printed = capsys.readouterr().out
    assert "mAP50-95" in printed and "Finder" in printed


def test_the_detectors_own_messages_are_not_printed_for_each_page(
    folder, pages, capsys
):
    """At the low threshold they count hundreds of boxes, for every page."""
    import logging

    from tests.unit.detector_plugin import LOGGER

    handler = LOGGER.handlers[0]
    handler.setStream(__import__("sys").stdout)  # capsys's, as at import
    logging.disable(logging.DEBUG)  # someone's own setting, kept
    try:
        finder(folder).evaluate([str(pages)])
        assert logging.root.manager.disable == logging.DEBUG
    finally:
        logging.disable(logging.NOTSET)
    printed = capsys.readouterr().out
    assert "objects in the image" not in printed and "mAP50" in printed
    assert "tables" not in printed
    LOGGER.warning("a warning")  # warnings were never hidden, and logging is back
    assert "a warning" in capsys.readouterr().out


def test_it_runs_with_a_low_threshold_and_puts_the_tasks_back(folder, pages):
    # A box less sure than the task's threshold still counts for mAP.
    Scripted.FOUND = {"b.png": [("label", 0.5, 0.5, 0.4, 0.4, 0.1)]}
    task = finder(folder)
    report = task.evaluate([str(pages)])
    assert set(Scripted.THRESHOLDS) == {ObjectDetector.EVALUATION_THRESHOLD}
    assert task.threshold == 0.4
    assert report.threshold == 0.4
    label = report.classes[0]
    assert label.ap50 == pytest.approx(51 / 101)  # found one of the two labels
    assert label.recall == 0  # but not at the task's threshold


def test_a_threshold_can_be_given_for_precision_and_recall(folder, pages):
    Scripted.FOUND = {"b.png": [("label", 0.5, 0.5, 0.4, 0.4, 0.1)]}
    report = finder(folder).evaluate([str(pages)], threshold=0.05)
    assert report.threshold == 0.05 and report.classes[0].recall == 0.5


def test_only_the_pages_of_a_partition(folder, pages):
    Scripted.FOUND = {"b.png": [("label", 0.5, 0.5, 0.4, 0.4, 0.9)]}
    report = finder(folder).evaluate([str(pages)], partition="test")
    assert report.pages == 1 and report.recall == 1


def test_pages_can_be_given_one_by_one(folder, pages):
    Scripted.FOUND = {"b.png": [("label", 0.5, 0.5, 0.4, 0.4, 0.9)]}
    report = finder(folder).evaluate([str(pages / "b.finder"), str(pages / "b.finder")])
    assert report.pages == 1 and report.recall == 1


def test_a_page_without_the_tasks_input_is_left_out(folder, pages, capsys):
    """Its marked boxes would otherwise all count as missed."""
    page = make_page(pages, "c", [("label", 0.5, 0.5, 0.2, 0.2)])
    data = yaml.safe_load((page / "results.yaml").read_text())
    data["sheet"] = data.pop("photo")
    (page / "results.yaml").write_text(yaml.safe_dump(data))
    Scripted.FOUND = {
        "a.png": [
            ("label", 0.3, 0.3, 0.2, 0.2, 0.9),
            ("stamp", 0.7, 0.7, 0.1, 0.1, 0.8),
        ],
        "b.png": [("label", 0.5, 0.5, 0.4, 0.4, 0.95)],
    }
    report = finder(folder).evaluate([str(pages)])
    assert report.pages == 2 and report.recall == 1
    printed = capsys.readouterr().out
    assert "1 page" in printed and "photo" in printed


def test_pages_none_of_which_have_the_input_are_an_error(folder, tmp_path):
    page = make_page(tmp_path / "gold", "c", [("label", 0.5, 0.5, 0.2, 0.2)])
    data = yaml.safe_load((page / "results.yaml").read_text())
    data["sheet"] = data.pop("photo")
    (page / "results.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="photo"):
        finder(folder).evaluate([str(tmp_path / "gold")])


def test_a_partition_with_no_pages_is_an_error(folder, pages):
    with pytest.raises(ValueError, match="No pages"):
        finder(folder).evaluate([str(pages)], partition="nothing")


def test_the_metrics_can_be_saved(folder, pages, tmp_path):
    output = tmp_path / "metrics.csv"
    finder(folder).evaluate([str(pages)], output=output)
    assert output.read_text().startswith("class,")


def test_each_box_can_be_saved_with_what_happened_to_it(folder, pages, tmp_path):
    """True positives, false positives and false negatives, one box a row, with
    the page and the marked box's id, to find them again."""
    import csv

    Scripted.FOUND = {
        "a.png": [
            ("label", 0.3, 0.3, 0.2, 0.2, 0.9),  # found
            ("stamp", 0.1, 0.9, 0.1, 0.1, 0.8),  # nothing there; the stamp missed
        ],
    }
    boxes = tmp_path / "boxes.csv"
    finder(folder).evaluate([str(pages)], boxes=boxes)
    rows = list(csv.DictReader(boxes.open()))
    seen = {(row["class"], row["outcome"], row["marked_id"]) for row in rows}
    assert seen == {
        ("label", "true positive", "label-0"),
        ("stamp", "false positive", ""),
        ("stamp", "false negative", "stamp-1"),
        ("label", "false negative", "label-0"),  # on page b
    }
    page_a = (pages / "a.finder").resolve()
    assert {row["page"] for row in rows} == {
        str(page_a),
        str(page_a.parent / "b.finder"),
    }
    assert {row["image"] for row in rows} == {"a.png", "b.png"}


def test_an_image_outside_its_page_keeps_its_whole_path(folder, tmp_path):
    from collectra.tasks.object_detection.base import _relative_to

    assert _relative_to(tmp_path / "x.png", tmp_path / "page") == str(
        tmp_path / "x.png"
    )


def test_the_confusion_matrix_can_be_shown_and_saved(folder, pages, tmp_path, capsys):
    Scripted.FOUND = {
        "a.png": [
            ("stamp", 0.3, 0.3, 0.2, 0.2, 0.9),  # the label, taken for a stamp
            ("stamp", 0.7, 0.7, 0.1, 0.1, 0.8),
        ],
        "b.png": [("label", 0.5, 0.5, 0.4, 0.4, 0.95)],
    }
    path = tmp_path / "confusion.csv"
    finder(folder).evaluate([str(pages)], confusion=path)
    assert path.read_text().splitlines() == [
        "marked / found,label,stamp,background",
        "label,1,1,0",
        "stamp,0,1,0",
        "background,0,0,0",
    ]
    assert "Confusion matrix" in capsys.readouterr().out


def test_another_model_can_be_scored(folder, pages):
    task = finder(folder)
    task.evaluate([str(pages)], model="other.pt")
    assert task.model == "other.pt"


def test_it_runs_at_the_models_own_resolution_unless_the_task_sets_one(folder, pages):
    finder(folder).evaluate([str(pages)])
    assert set(Scripted.RESOLUTIONS) == {None}


def test_it_runs_at_the_tasks_resolution(folder, pages):
    task = finder(folder)
    task.resolution = 960  # as if set in pipeline.yaml
    task.evaluate([str(pages)])
    assert set(Scripted.RESOLUTIONS) == {960}


def test_another_resolution_can_be_scored(folder, pages):
    finder(folder).evaluate([str(pages)], resolution=640)
    assert set(Scripted.RESOLUTIONS) == {640}


def test_the_model_is_found_from_the_pipelines_folder(folder, pages):
    # As when running: a model's path is relative to the pipeline's folder.
    finder(folder).evaluate([str(pages)])
    assert Scripted.FOLDERS == [folder.resolve()]


def test_a_crop_found_inside_a_crop_is_compared_where_it_is(folder, tmp_path):
    """Boxes are compared in the coordinates of the file, so a detector that
    runs on a crop is scored where its boxes really are."""
    root = tmp_path / "gold"
    page = make_page(root, "c", [])
    data = yaml.safe_load((page / "results.yaml").read_text())
    data["photo"] = {
        "type": "collectra.ImageCrop",
        "id": "photo",
        "data": "c.png",
        "x_center": 0.75,
        "y_center": 0.5,
        "width_relative": 0.5,
        "height_relative": 1.0,
    }
    data["label"] = [
        {
            "type": "collectra.ImageCrop",
            "id": "label-0",
            "parents": "photo",
            "data": "c.png",
            "x_center": 0.75,
            "y_center": 0.5,
            "width_relative": 0.25,
            "height_relative": 0.5,
        }
    ]
    (page / "results.yaml").write_text(yaml.safe_dump(data))
    # Relative to the crop (the right half), the label is in the middle.
    Scripted.FOUND = {"c.png": [("label", 0.5, 0.5, 0.5, 0.5, 0.9)]}
    report = finder(folder).evaluate([str(root)])
    assert report.map50_95 == pytest.approx(1)


def test_every_object_detector_has_the_evaluate_command():
    for cls in (ObjectDetectorYOLO, ObjectDetectorRFDETR, Scripted):
        assert cls.evaluate is ObjectDetector.evaluate
    assert getattr(ObjectDetector.evaluate, CLI_KIND) == "command"


def test_the_command_line(folder, pages, tmp_path):
    from collectra.cli import invoke

    Scripted.FOUND = {"b.png": [("label", 0.5, 0.5, 0.4, 0.4, 0.9)]}
    pipeline = Pipeline.from_file(folder)
    pipeline.connect()
    output = tmp_path / "m.csv"
    invoke(
        pipeline,
        [
            "task",
            "finder",
            "evaluate",
            str(pages),
            "--partition",
            "test",
            "--output",
            str(output),
            "--resolution",
            "512",
        ],
        name="finder",
    )
    assert "label" in output.read_text()
    assert set(Scripted.RESOLUTIONS) == {512}
