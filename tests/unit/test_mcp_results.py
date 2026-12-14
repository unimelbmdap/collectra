"""The results layer of a pipeline's MCP server: describe, read, find and edit.

Every edit is written to the page's results and recorded, with the old value
and a reason, in the page's edits file.
"""

import io

import pytest
import yaml
from PIL import Image as PILImage

from collectra import Pipeline
from collectra.mcp_server.results import EDITS_FILE, PipelineResults
from collectra.tasks.base import Task
from collectra.types import Image, Text


class Summarise(Task):
    """Summarise a page in one sentence."""

    def run(self, image: Image) -> Text:
        return Text(name=self.get_output_name(), data="summary")


def make_pipeline(tmp_path):
    (tmp_path / "pipeline").mkdir(exist_ok=True)
    config = {
        "summariser": {
            "type": f"{__name__}.Summarise",
            "input": ["page"],
            "output": ["summary"],
            "preamble": "Summarise the page.",
        },
    }
    return Pipeline(
        "Described",
        "dsc",
        "0.1.0",
        path=str(tmp_path / "pipeline"),
        pipeline_metadata={"description": "Summarise pages."},
        **config,
    )


def write_page(folder, name, summary="A page about fossils", size=(200, 100), **extra):
    page = folder / f"{name}.dsc"
    page.mkdir(parents=True)
    PILImage.new("RGB", size, "white").save(page / f"{name}.jpg")
    results = {
        "results": {"type": "collectra.Results", "workflow": "Described"},
        "page": {"type": "collectra.Image", "id": "page", "data": f"{name}.jpg"},
        "crop": {
            "type": "collectra.ImageCrop",
            "id": "crop",
            "parents": "page",
            "data": f"{name}.jpg",
            "orientation": "north",
            "x_center": 0.5,
            "y_center": 0.5,
            "width_relative": 0.5,
            "height_relative": 0.5,
        },
        "summary": {
            "type": "collectra.Text",
            "id": "summary",
            "parents": "crop",
            "data": summary,
        },
        **extra,
    }
    (page / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False))
    return page


@pytest.fixture
def results(tmp_path):
    return PipelineResults(make_pipeline(tmp_path))


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "results"
    write_page(folder, "b", summary="Graptolites in shale")
    write_page(folder, "a")
    (folder / "notes.txt").write_text("not a page")
    return folder


def saved_value(page, label):
    return yaml.safe_load((page / "results.yaml").read_text())[label]["data"]


# --- describing the pipeline -----------------------------------------------------


def test_the_pipeline_is_described_with_its_tasks_and_artefacts(results):
    summary = results.describe()
    assert summary["name"] == "Described"
    assert summary["description"] == "Summarise pages."
    assert summary["results_folder_extension"] == ".dsc"
    (task,) = summary["tasks"]
    assert task["name"] == "summariser"
    assert task["description"] == "Summarise a page in one sentence."
    assert task["inputs"] == ["page"] and task["outputs"] == ["summary"]
    assert task["inputs_given_as_lists"] == []
    assert task["settings"]["preamble"] == "Summarise the page."
    artefacts = {a["name"]: a for a in summary["artefacts"]}
    assert artefacts["page"]["description"] == "Input Image"
    assert artefacts["summary"] == {
        "name": "summary",
        "type": "Text",
        "description": "Text made from page by summariser",
        "made_by": ["summariser"],
        "made_from": ["page"],
    }


# --- listing and reading pages ---------------------------------------------------


def test_pages_are_the_results_folders_in_a_folder_in_order(results, folder):
    listing = results.pages(folder)
    assert listing["total"] == 2
    assert [p["page"] for p in listing["pages"]] == ["a.dsc", "b.dsc"]
    assert listing["pages"][0]["path"] == str(folder / "a.dsc")


def test_pages_can_be_listed_a_part_at_a_time(results, folder):
    listing = results.pages(folder, offset=1, limit=1)
    assert listing["total"] == 2
    assert [p["page"] for p in listing["pages"]] == ["b.dsc"]


def test_a_page_is_read_as_its_artefacts_with_their_values(results, folder):
    page = results.read(folder / "a.dsc")
    artefacts = {a["id"]: a for a in page["artefacts"]}
    assert artefacts["summary"] == {
        "id": "summary",
        "label": "summary",
        "type": "collectra.Text",
        "parents": ["crop"],
        "value": "A page about fossils",
    }
    assert artefacts["crop"]["image"] is True
    assert "value" not in artefacts["crop"]
    assert page["edits"] == 0


def test_a_text_kept_in_its_own_file_is_read_from_it(results, folder):
    page = write_page(
        folder,
        "c",
        tei={
            "type": "collectra.Text",
            "id": "tei",
            "parents": "page",
            "data": "tei.xml",
        },
    )
    (page / "tei.xml").write_text("<TEI/>")
    artefacts = {a["id"]: a for a in results.read(page)["artefacts"]}
    assert artefacts["tei"]["value"] == "<TEI/>"


def test_links_and_unknown_types_are_listed_without_a_value(results, folder):
    page = write_page(
        folder,
        "c",
        printed={"type": "collectra.Link", "id": "printed", "parents": "crop"},
        odd={"type": "collectra.NoSuchType", "id": "odd", "data": "x"},
    )
    artefacts = {a["id"]: a for a in results.read(page)["artefacts"]}
    for name in ("printed", "odd"):
        assert "value" not in artefacts[name] and "image" not in artefacts[name]


def test_a_parent_the_page_does_not_have_is_left_out(results, folder):
    # As a detector leaves it when it finds nothing: "label: []", while the
    # texts read from the label still name it as their parent.
    page = write_page(
        folder,
        "c",
        label=[],
        genus={
            "type": "collectra.Text",
            "id": "genus",
            "parents": "label",
            "data": "Correa",
        },
    )
    artefacts = {a["id"]: a for a in results.read(page)["artefacts"]}
    assert "label" not in artefacts
    assert artefacts["genus"]["value"] == "Correa"
    found = results.find(folder, "genus", "Correa")
    assert [f["page"] for f in found] == ["c.dsc"]


def test_a_geolocation_is_read_as_its_text_and_its_fields(results, folder):
    page = write_page(
        folder,
        "c",
        place={
            "type": "collectra.Geolocation",
            "id": "place",
            "parents": "summary",
            "latitude": -37.8136,
            "longitude": 144.9631,
            "verbatim": "37°48'49\"S 144°57'47\"E",
        },
    )
    [place] = [a for a in results.read(page)["artefacts"] if a["id"] == "place"]
    assert place["value"] == "-37.8136, 144.9631"
    assert place["geolocation"] == {
        "latitude": -37.8136,
        "longitude": 144.9631,
        "datum": "WGS84",
        "uncertainty_m": None,
        "verbatim": "37°48'49\"S 144°57'47\"E",
        "method": "",
    }
    found = results.find(folder, "place", "-37.81")
    assert [f["page"] for f in found] == ["c.dsc"]


def test_a_geolocation_that_cannot_be_on_the_earth_says_why(results, folder):
    page = write_page(
        folder,
        "c",
        place={
            "type": "collectra.Geolocation",
            "id": "place",
            "latitude": 137.8,
            "longitude": 1,
        },
    )
    [place] = [a for a in results.read(page)["artefacts"] if a["id"] == "place"]
    assert "value" not in place
    assert "latitude" in place["problem"]


def test_an_image_artefact_is_given_as_an_image(results, folder):
    data, format = results.image(folder / "a.dsc", "crop")
    image = PILImage.open(io.BytesIO(data))
    assert format == "jpeg"
    assert image.size == (100, 50)  # the crop, half of each side


def test_a_transparent_image_is_given_as_a_jpeg(results, tmp_path):
    page = write_page(tmp_path / "png", "p")
    PILImage.new("RGBA", (200, 100)).save(page / "p.png")
    data = yaml.safe_load((page / "results.yaml").read_text())
    data["page"]["data"] = "p.png"
    (page / "results.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    image_data, format = results.image(page, "page")
    assert format == "jpeg"
    assert PILImage.open(io.BytesIO(image_data)).mode == "RGB"


def test_a_large_image_is_made_smaller(results, tmp_path):
    page = write_page(tmp_path / "big", "big", size=(4000, 2000))
    data, _ = results.image(page, "page")
    assert max(PILImage.open(io.BytesIO(data)).size) == PipelineResults.MAX_IMAGE_EDGE


def test_a_text_is_not_an_image(results, folder):
    with pytest.raises(ValueError, match="not an image"):
        results.image(folder / "a.dsc", "summary")


def test_a_folder_that_is_not_a_page_is_refused(results, folder):
    with pytest.raises(ValueError, match="not a results folder"):
        results.read(folder)


# --- finding values --------------------------------------------------------------


def test_values_are_found_across_pages(results, folder):
    found = results.find(folder, "summary", "FOSSIL")
    assert found == [
        {
            "page": "a.dsc",
            "path": str(folder / "a.dsc"),
            "id": "summary",
            "value": "A page about fossils",
        }
    ]


def test_values_can_be_found_with_a_regular_expression(results, folder):
    found = results.find(folder, "summary", r"^Grapto\w+ in", regex=True)
    assert [f["page"] for f in found] == ["b.dsc"]


def test_an_empty_pattern_finds_every_value(results, folder):
    assert len(results.find(folder, "summary", "")) == 2


# --- editing ----------------------------------------------------------------------


def test_an_edit_is_saved_and_recorded(results, folder):
    page = folder / "a.dsc"
    outcome = results.edit(page, "summary", "A page about graptolites", "misread")
    assert outcome == {
        "changed": True,
        "id": "summary",
        "old": "A page about fossils",
        "new": "A page about graptolites",
    }
    assert saved_value(page, "summary") == "A page about graptolites"
    (record,) = yaml.safe_load((page / EDITS_FILE).read_text())
    assert record["artefact"] == "summary" and record["id"] == "summary"
    assert record["old"] == "A page about fossils"
    assert record["new"] == "A page about graptolites"
    assert record["reason"] == "misread"
    assert record["by"] == "Claude (MCP)"
    assert record["time"]


def test_edits_are_listed_and_counted(results, folder):
    page = folder / "a.dsc"
    results.edit(page, "summary", "one", "first")
    results.edit(page, "summary", "two", "second")
    assert [e["new"] for e in results.edits(page)] == ["one", "two"]
    assert results.read(page)["edits"] == 2


def test_a_page_without_edits_has_none(results, folder):
    assert results.edits(folder / "a.dsc") == []


def test_setting_the_same_value_changes_and_records_nothing(results, folder):
    page = folder / "a.dsc"
    outcome = results.edit(page, "summary", "A page about fossils", "check")
    assert outcome["changed"] is False
    assert not (page / EDITS_FILE).exists()


def test_a_text_kept_in_its_own_file_is_edited_there(results, folder):
    page = write_page(
        folder,
        "c",
        tei={
            "type": "collectra.Text",
            "id": "tei",
            "parents": "page",
            "data": "tei.xml",
        },
    )
    (page / "tei.xml").write_text("<TEI/>")
    results.edit(page, "tei", "<TEI>text</TEI>", "fill in")
    assert (page / "tei.xml").read_text() == "<TEI>text</TEI>"
    assert saved_value(page, "tei") == "tei.xml"


def test_an_artefact_can_be_edited_by_id_when_its_label_has_several(results, folder):
    # As collectra numbers them: summary-1, summary-2.
    second = {
        "type": "collectra.Text",
        "id": "summary-2",
        "parents": "crop",
        "data": "Second",
    }
    page = folder / "a.dsc"
    data = yaml.safe_load((page / "results.yaml").read_text())
    data["summary"] = [{**data["summary"], "id": "summary-1"}, second]
    (page / "results.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(ValueError, match="2 artefacts.*id"):
        results.edit(page, "summary", "x", "why")
    results.edit(page, "summary-2", "Changed", "why")
    values = yaml.safe_load((page / "results.yaml").read_text())["summary"]
    assert [v["data"] for v in values] == ["A page about fossils", "Changed"]


def test_an_artefact_is_edited_by_its_label_when_its_id_differs(results, folder):
    page = folder / "a.dsc"
    data = yaml.safe_load((page / "results.yaml").read_text())
    data["summary"]["id"] = "summary-1"
    (page / "results.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    assert results.edit(page, "summary", "Changed", "why")["id"] == "summary-1"


def test_only_texts_can_be_edited(results, folder):
    with pytest.raises(ValueError, match="not a text"):
        results.edit(folder / "a.dsc", "crop", "x", "why")


def test_an_unknown_artefact_is_refused(results, folder):
    with pytest.raises(ValueError, match="No artefact 'genus'"):
        results.edit(folder / "a.dsc", "genus", "x", "why")


def test_an_edit_needs_a_reason(results, folder):
    with pytest.raises(ValueError, match="reason"):
        results.edit(folder / "a.dsc", "summary", "x", "  ")


# --- limiting access to some folders ------------------------------------------------


def test_folders_outside_the_allowed_ones_are_refused(tmp_path, folder):
    other = write_page(tmp_path / "other", "z")
    results = PipelineResults(make_pipeline(tmp_path), roots=[folder])
    assert results.read(folder / "a.dsc")["page"] == "a.dsc"
    for call in (
        lambda: results.read(other),
        lambda: results.pages(tmp_path),
        lambda: results.edit(other, "summary", "x", "why"),
    ):
        with pytest.raises(PermissionError, match="outside"):
            call()


class Gather(Task):
    """Gather every summary of a page."""

    accepts_many = True

    def run(self, summaries: Text) -> Text:
        return Text(name=self.get_output_name(), data="gathered")


def test_inputs_given_all_at_once_are_named(tmp_path):
    (tmp_path / "pipeline").mkdir()
    pipeline = Pipeline(
        "Gathered",
        "gth",
        "0.1.0",
        path=str(tmp_path / "pipeline"),
        summariser={
            "type": f"{__name__}.Summarise",
            "input": "page",
            "output": "summary",
        },
        gatherer={"type": f"{__name__}.Gather", "input": "summary+", "output": "all"},
    )
    tasks = {t["name"]: t for t in PipelineResults(pipeline).describe()["tasks"]}
    assert tasks["gatherer"]["inputs"] == ["summary"]
    assert tasks["gatherer"]["inputs_given_as_lists"] == ["summary"]


# --- an evaluation's boxes ----------------------------------------------------------


def write_evaluation(path, folder):
    """A detector's evaluation of pages a and b, as ``evaluate --boxes`` saves it."""
    from collectra.evaluator.detection import BoxOutcome, save_outcomes_csv

    def row(
        page, label, outcome, confidence, iou, marked_id="", box=(0.25, 0.25), other=""
    ):
        x1, y1 = box
        return BoxOutcome(
            page=str(folder / f"{page}.dsc"),
            image=f"{page}.jpg",
            label=label,
            outcome=outcome,
            confused_with=other,
            confidence=confidence,
            iou=iou,
            marked_id=marked_id,
            x1=x1,
            y1=y1,
            x2=x1 + 0.5,
            y2=y1 + 0.5,
        )

    save_outcomes_csv(
        [
            row("a", "label", "true positive", 0.9, 0.95, "label-0"),
            row("a", "label", "false negative", None, 0.4, "label-1", other="stamp"),
            row("a", "stamp", "false positive", 0.6, 0.0, other="label"),
            row("b", "label", "false negative", None, 0.0, "label-0"),
            row("b", "label", "false positive", 0.3, 0.45),
        ],
        path,
    )
    return path


@pytest.fixture
def evaluation(folder):
    return write_evaluation(folder / "boxes.csv", folder)


def test_an_evaluation_is_filtered_by_outcome_and_class(results, evaluation, folder):
    found = results.evaluation(evaluation, outcome="false negative", label="label")
    assert found["total"] == 5 and found["matches"] == 2
    assert [(r["row"], r["page"], r["marked_id"]) for r in found["boxes"]] == [
        (2, "a.dsc", "label-1"),
        (4, "b.dsc", "label-0"),
    ]
    first = found["boxes"][0]
    assert first["path"] == str(folder / "a.dsc") and first["image"] == "a.jpg"
    assert first["confidence"] is None and first["box"] == [0.25, 0.25, 0.75, 0.75]
    # What the whole file holds, to say how many there are of each.
    assert found["counts"] == {
        "label": {"true positive": 1, "false negative": 2, "false positive": 1},
        "stamp": {"false positive": 1},
    }


@pytest.mark.parametrize(
    "said", ["false negatives", "FN", "false_negative", "Missed", "misses"]
)
def test_an_outcome_can_be_said_in_several_ways(results, evaluation, said):
    assert results.evaluation(evaluation, outcome=said)["matches"] == 2


def test_an_unknown_outcome_says_what_there_are(results, evaluation):
    with pytest.raises(ValueError, match="true positive, false positive"):
        results.evaluation(evaluation, outcome="true negative")


def test_an_evaluation_is_filtered_by_page_confidence_and_overlap(results, evaluation):
    assert results.evaluation(evaluation, page="b.dsc")["matches"] == 2
    sure = results.evaluation(evaluation, min_confidence=0.5, max_confidence=0.8)
    assert [r["row"] for r in sure["boxes"]] == [3]
    near = results.evaluation(evaluation, min_iou=0.3, max_iou=0.5)
    assert [r["row"] for r in near["boxes"]] == [2, 5]  # near misses


def test_an_evaluation_is_read_a_part_at_a_time(results, evaluation):
    part = results.evaluation(evaluation, offset=1, limit=2)
    assert part["matches"] == 5 and [r["row"] for r in part["boxes"]] == [2, 3]
    assert len(results.evaluation(evaluation, limit=0)["boxes"]) == 5


def test_a_file_that_is_not_an_evaluation_is_refused(results, folder):
    other = folder / "other.csv"
    other.write_text("name,value\na,1\n")
    with pytest.raises(ValueError, match="evaluate --boxes"):
        results.evaluation(other)
    with pytest.raises(FileNotFoundError):
        results.evaluation(folder / "missing.csv")


def test_an_evaluation_outside_the_allowed_folders_is_refused(tmp_path, folder):
    evaluation = write_evaluation(tmp_path / "boxes.csv", folder)
    allowed = PipelineResults(make_pipeline(tmp_path), roots=[folder])
    with pytest.raises(PermissionError):
        allowed.evaluation(evaluation)


def test_a_box_of_an_evaluation_is_shown_where_it_is(results, evaluation):
    data, format = results.evaluation_box(evaluation, 3)
    assert format == "jpeg"
    image = PILImage.open(io.BytesIO(data))
    # The box (100 x 50 of the 200 x 100 page), with half its size around it.
    assert image.size == (200, 100)
    red, green, blue = image.getpixel((50, 50))  # its left edge: a false positive
    assert red > 200 and green < 80 and blue < 80
    data, _ = results.evaluation_box(evaluation, 1, margin=0.1)
    image = PILImage.open(io.BytesIO(data))
    assert image.size == (120, 60)
    red, green, blue = image.getpixel((10, 30))  # a true positive
    assert green > 100 and red < 80


def test_a_row_that_is_not_in_the_evaluation_is_refused(results, evaluation):
    with pytest.raises(ValueError, match="rows 1 to 5"):
        results.evaluation_box(evaluation, 6)


def test_a_large_box_is_made_smaller(results, evaluation, monkeypatch):
    monkeypatch.setattr(PipelineResults, "MAX_IMAGE_EDGE", 50)
    data, _ = results.evaluation_box(evaluation, 3)
    assert max(PILImage.open(io.BytesIO(data)).size) == 50


def test_an_evaluation_is_filtered_by_the_class_a_box_was_confused_with(
    results, evaluation
):
    """The labels found as stamps: the missed labels confused with a stamp."""
    found = results.evaluation(evaluation, label="label", confused_with="stamp")
    assert [(r["row"], r["confused_with"]) for r in found["boxes"]] == [(2, "stamp")]
    assert found["boxes"][0]["outcome"] == "false negative"
