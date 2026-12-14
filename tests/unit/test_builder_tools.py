"""The builder's tools, called as an assistant would call them."""

import shutil
from pathlib import Path
from unittest.mock import ANY

import pytest
from PIL import Image as PILImage

from collectra.assistant.tools import ImageResult, ToolFailure
from collectra.assistant.tools.builder import BuilderTools
from collectra.pipelines.definition import DefinitionError

FIXTURE = Path(__file__).parent.parent / "data" / "definition"
MEASURE = "tests.unit.builder_plugin.MeasureImage"


@pytest.fixture(autouse=True)
def api_keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


@pytest.fixture
def root(tmp_path) -> Path:
    root = tmp_path / "pipelines"
    root.mkdir()
    return root


@pytest.fixture
def tools(root) -> BuilderTools:
    return BuilderTools(roots=[root])


@pytest.fixture
def herbarium(root) -> Path:
    folder = root / "herbarium"
    shutil.copytree(FIXTURE, folder)
    for model in ("label_detector.pt", "label_type.pt"):
        (folder / model).write_bytes(b"")
    return folder


@pytest.fixture
def measuring(tools, root) -> Path:
    """A pipeline that runs offline: it measures each image."""
    folder = root / "measure"
    tools.new_pipeline(str(folder), "Measure", "Measure images.", "measure", reason="r")
    tools.add_task(
        str(folder), "measurer", MEASURE, input="photo", output="size", reason="r"
    )
    return folder


# --- what there is ----------------------------------------------------------------


def test_the_guide_explains_collectra():
    guide = BuilderTools().collectra_guide()
    assert "## What a pipeline is" in guide
    assert "## How to talk to curators" in guide


def test_list_tasks_gives_short_cards(tools):
    tasks = {t["type"]: t for t in tools.list_tasks()}
    assert tasks["collectra.LLM"]["category"] == "extract fields"
    assert "API key" in tasks["collectra.LLM"]["needs"]
    found = tools.list_tasks(category="find regions")
    assert found and all(t["category"] == "find regions" for t in found)


def test_list_tasks_says_which_cannot_be_loaded(tools, monkeypatch):
    from importlib.metadata import EntryPoint

    from collectra import registry

    broken = EntryPoint("other.Broken", "not_installed_package:Broken", "x")
    monkeypatch.setattr(registry, "_entry_points", lambda group: [broken])
    [task] = tools.list_tasks()
    assert task["type"] == "other.Broken"
    assert "not_installed_package" in task["unavailable"]
    assert tools.list_tasks(category="classify") == []


def test_describe_task_gives_the_whole_card(tools):
    card = tools.describe_task("LLM")
    assert card["type"] == "collectra.LLM"
    assert "template" in card["settings"]["properties"]
    assert card["requires"][0]["kind"] == "install"
    assert "label_reader:" in card["example"]


def test_resource_types(tools):
    assert tools.list_resource_types() == [
        {"type": "collectra.EntityLookup", "summary": ANY},
        {"type": "collectra.GeoConverter", "summary": ANY},
    ]
    card = tools.describe_resource_type("collectra.EntityLookup")
    assert "id_column" in card["settings"]["properties"]


def test_recipes(tools):
    names = [e["name"] for e in tools.list_examples()]
    assert "match-to-a-list" in names
    recipe = tools.read_example("match-to-a-list")
    assert recipe["pipeline"].startswith("# Match to a list")
    assert recipe["files"] == ["genera.txt"]
    assert recipe["tasks"] == ["collectra.LLM"]


# --- where it may work ------------------------------------------------------------


def test_a_folder_outside_the_roots_is_refused(tools, tmp_path):
    with pytest.raises(ToolFailure, match="outside the folders"):
        tools.read_pipeline(str(tmp_path / "elsewhere"))


def test_without_roots_any_folder_may_be_used(herbarium):
    assert BuilderTools().read_pipeline(str(herbarium))["name"] == "Herbarium"


def test_list_pipelines_finds_them_under_a_folder(tools, root, herbarium, measuring):
    hidden = root / ".cache" / "old"
    shutil.copytree(FIXTURE, hidden)
    found = tools.list_pipelines(str(root))
    assert [p["name"] for p in found] == ["Herbarium", "Measure"]
    assert found[0]["folder"] == str(herbarium)
    assert found[0]["tasks"] == 3


def test_a_folder_with_a_broken_pipeline_is_listed_with_why(tools, root):
    (root / "broken").mkdir()
    (root / "broken" / "pipeline.yaml").write_text("llm: x\n")
    [found] = tools.list_pipelines(str(root))
    assert "type: collectra.Pipeline" in found["problem"]


# --- reading and building pipelines ------------------------------------------------


def test_read_pipeline(tools, herbarium):
    found = tools.read_pipeline(str(herbarium))
    assert found["name"] == "Herbarium"
    assert found["text"].startswith("# A pipeline for the definition tests")
    reader = next(t for t in found["tasks"] if t["name"] == "label_reader")
    assert reader == {
        "name": "label_reader",
        "type": "collectra.LLM",
        "input": ["label"],
        "output": ["genus", "collector"],
    }
    assert found["resources"] == ["genera_lookup"]
    assert found["values"] == {"llm": "claude-sonnet-5-5", "system_prompt": ANY}
    assert found["problems"] == []


def test_a_new_pipeline_from_nothing(tools, root):
    found = tools.new_pipeline(
        str(root / "labels"), "Labels", "Read labels.", "labels", reason="asked"
    )
    assert found["name"] == "Labels" and found["tasks"] == []


def test_a_new_pipeline_from_a_recipe(tools, root):
    found = tools.new_pipeline(
        str(root / "genera"),
        "Genera",
        "Read the genus.",
        "gen",
        from_example="match-to-a-list",
        reason="asked",
    )
    assert [t["name"] for t in found["tasks"]] == ["genus_reader"]
    assert (root / "genera" / "genera.txt").is_file()


def test_a_new_pipeline_will_not_replace_one(tools, herbarium):
    with pytest.raises(DefinitionError, match="already has a pipeline"):
        tools.new_pipeline(str(herbarium), "X", "Y.", "x", reason="r")


def test_editing_tasks(tools, herbarium):
    folder = str(herbarium)
    found = tools.update_task(folder, "label_type", input="lable", reason="typo")
    assert any("Nothing makes 'lable'" in p["message"] for p in found["problems"])
    tools.update_task(folder, "label_type", input="label", reason="fixed")
    tools.add_task(
        folder,
        "barcode_reader",
        "collectra.LLM",
        input="barcode",
        output="barcode_text",
        settings={"model": "llm", "template": "Read it.\n\n{barcode}\n"},
        comment="Barcodes too.",
        reason="asked",
    )
    tools.rename_task(folder, "barcode_reader", "barcodes", reason="shorter")
    assert tools.remove_task(folder, "barcodes", reason="not needed")["problems"] == []
    tools.update_task(folder, "label_reader", unset=["system"], reason="r")
    assert (
        "system:"
        not in (herbarium / "pipeline.yaml").read_text().split("label_reader:")[1]
    )


def test_editing_resources_and_values(tools, herbarium):
    folder = str(herbarium)
    (herbarium / "people.txt").write_text("J. Smith\n")
    tools.add_resource(
        folder,
        "people",
        "collectra.EntityLookup",
        settings={"file": "people.txt"},
        reason="r",
    )
    tools.update_resource(folder, "people", settings={"limit": 5}, reason="r")
    tools.rename_resource(folder, "people", "collectors", reason="r")
    tools.remove_resource(folder, "collectors", reason="r")
    tools.set_value(folder, "llm", "claude-opus-5-5", reason="better")
    assert tools.read_pipeline(folder)["values"]["llm"] == "claude-opus-5-5"


def test_the_pipeline_s_own_entry(tools, herbarium):
    folder = str(herbarium)
    tools.update_pipeline(folder, description="Herbarium labels.", reason="r")
    tools.update_pipeline(folder, name="Herbaria", version="1.1", reason="r")
    found = tools.read_pipeline(folder)
    assert found["name"] == "Herbaria"
    assert "Herbarium labels." in found["text"]
    with pytest.raises(ToolFailure, match="Nothing to change"):
        tools.update_pipeline(folder, reason="r")


def test_an_edit_that_cannot_be_made_says_why(tools, herbarium):
    with pytest.raises(DefinitionError, match="threshold"):
        tools.update_task(
            str(herbarium), "label_detector", settings={"threshold": 3}, reason="r"
        )


def test_validate_counts_the_problems(tools, herbarium):
    tools.update_task(str(herbarium), "label_type", input="lable", reason="r")
    found = tools.validate_pipeline(str(herbarium))
    assert found["errors"] == 0 and found["warnings"] == 1
    assert found["problems"][0]["check"] == "wiring"


def test_draw_pipeline_gives_a_png(tools, herbarium, monkeypatch):
    from collectra.pipelines.definition import PipelineDefinition

    monkeypatch.setattr(PipelineDefinition, "draw", lambda self: b"\x89PNG")
    assert tools.draw_pipeline(str(herbarium)) == ImageResult(
        data=b"\x89PNG", format="png"
    )


def test_the_edit_log_and_undo(tools, herbarium):
    folder = str(herbarium)
    tools.set_value(folder, "llm", "claude-opus-5-5", reason="better")
    [edit] = tools.list_pipeline_edits(folder)
    assert edit["edit"] == "set_value" and edit["reason"] == "better"
    tools.undo_edit(folder, reason="dearer")
    assert tools.read_pipeline(folder)["values"]["llm"] == "claude-sonnet-5-5"


# --- trying a pipeline on a sample -------------------------------------------------


@pytest.fixture
def sample(root) -> Path:
    path = root / "samples" / "sheet.jpg"
    path.parent.mkdir()
    PILImage.new("RGB", (40, 30), "white").save(path)
    return path


def test_estimate_try_says_what_a_try_needs_and_costs(tools, herbarium, sample):
    found = tools.estimate_try(str(herbarium), str(sample))
    assert found["can_run"] is True
    assert found["costs_money"] == [
        {"task": "label_reader", "model": "claude-sonnet-5-5"}
    ]
    assert set(found["needs_gpu"]) == {"label_detector", "label_type"}
    assert "label_reader" in found["summary"]


def test_estimate_try_says_what_stops_a_try(tools, herbarium, sample):
    tools.update_task(
        str(herbarium), "label_reader", input="label", output="label", reason="r"
    )
    found = tools.estimate_try(str(herbarium), str(sample))
    assert found["can_run"] is False
    assert found["blocking"]


def test_a_local_model_costs_nothing(tools, herbarium, sample):
    tools.set_value(str(herbarium), "llm", "ollama:qwen2.5vl:7b", reason="free")
    assert tools.estimate_try(str(herbarium), str(sample))["costs_money"] == []


def test_try_pipeline_runs_on_the_sample(tools, measuring, sample):
    found = tools.try_pipeline(str(measuring), str(sample))
    assert Path(found["page"]) == measuring / "tries" / "sheet.measure"
    values = {a["label"]: a.get("value") for a in found["artefacts"]}
    assert values["size"] == "40 x 30"
    assert found["errors"] == []
    assert found["usage"] == []


def test_try_pipeline_will_not_run_a_pipeline_with_errors(tools, herbarium, sample):
    tools.update_task(
        str(herbarium), "label_reader", input="label", output="label", reason="r"
    )
    with pytest.raises(ToolFailure, match="label"):
        tools.try_pipeline(str(herbarium), str(sample))


def test_a_sample_must_be_a_file_in_the_roots(tools, measuring, tmp_path):
    with pytest.raises(ToolFailure, match="No sample"):
        tools.try_pipeline(str(measuring), str(measuring / "missing.jpg"))
    with pytest.raises(ToolFailure, match="outside the folders"):
        tools.estimate_try(str(measuring), str(tmp_path / "x.jpg"))


def test_a_recipe_from_another_package_is_named_with_its_package(tools, monkeypatch):
    from importlib.metadata import EntryPoint

    from collectra import registry

    plugin = EntryPoint("other", "tests.unit.example_plugin", registry.EXAMPLE_GROUP)
    installed = registry._entry_points
    monkeypatch.setattr(
        registry,
        "_entry_points",
        lambda group: [
            *installed(group),
            *([plugin] if group == registry.EXAMPLE_GROUP else []),
        ],
    )
    names = [e["name"] for e in tools.list_examples()]
    assert "other/read-a-label" in names and "read-a-label" in names


def test_a_task_that_is_not_registered_costs_nothing_known(tools, measuring, sample):
    found = tools.estimate_try(str(measuring), str(sample))
    assert found["can_run"] is True
    assert found["costs_money"] == [] and found["needs_gpu"] == []
    assert found["summary"] == "Trying it on sheet.jpg costs nothing."
