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
