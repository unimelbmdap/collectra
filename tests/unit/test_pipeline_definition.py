"""A pipeline file as data that can be edited without disturbing what is not edited."""

import shutil
from pathlib import Path

import pytest
import yaml

from collectra.pipelines.definition import (
    DefinitionError,
    EntryKind,
    PipelineDefinition,
)

FIXTURE = Path(__file__).parent.parent / "data" / "definition"


@pytest.fixture
def folder(tmp_path) -> Path:
    folder = tmp_path / "herbarium"
    shutil.copytree(FIXTURE, folder)
    return folder


@pytest.fixture
def definition(folder) -> PipelineDefinition:
    return PipelineDefinition.load(folder)


def text(folder) -> str:
    return (folder / "pipeline.yaml").read_text()


def changed_lines(before: str, after: str) -> list[str]:
    """The lines of ``after`` that are not in ``before``, and the reverse."""
    import difflib

    return [
        line
        for line in difflib.unified_diff(before.splitlines(), after.splitlines(), n=0)
        if line[:1] in "+-" and not line.startswith(("+++", "---"))
    ]


# --- reading ----------------------------------------------------------------------


def test_a_pipeline_can_be_loaded_from_its_folder_or_its_file(folder):
    assert PipelineDefinition.load(folder).path == folder / "pipeline.yaml"
    assert PipelineDefinition.load(folder / "pipeline.yaml").folder == folder


def test_saving_without_edits_changes_nothing(folder, definition):
    before = text(folder)
    definition.save()
    assert text(folder) == before


def test_the_text_is_the_file_as_it_is(folder, definition):
    assert definition.text == text(folder)


def test_the_pipeline_s_name_and_entries(definition):
    assert definition.name == "Herbarium"
    assert definition.kind("Herbarium") == EntryKind.PIPELINE
    assert definition.kind("label_detector") == EntryKind.TASK
    assert definition.kind("genera_lookup") == EntryKind.RESOURCE
    assert definition.kind("llm") == EntryKind.VALUE
    assert definition.tasks() == ["label_detector", "label_type", "label_reader"]
    assert definition.resources() == ["genera_lookup"]
    assert definition.values() == ["llm", "system_prompt"]


def test_an_entry_is_plain_data(definition):
    entry = definition.entry("label_reader")
    assert entry["tools"] == ["genera_lookup"]
    assert type(entry) is dict and type(entry["output"]) is list
    assert definition.entry("llm") == "claude-sonnet-5-5"


def test_an_unknown_entry_says_so(definition):
    with pytest.raises(DefinitionError, match="No entry called 'nope'"):
        definition.entry("nope")


def test_an_artefact_entry_is_an_artefact(tmp_path):
    (tmp_path / "pipeline.yaml").write_text(
        "P:\n  type: collectra.Pipeline\n  ext: p\n  version: 1\n"
        "example:\n  type: collectra.Text\n  data: example.md\n"
    )
    assert PipelineDefinition.load(tmp_path).kind("example") == EntryKind.ARTEFACT


def test_an_entry_of_a_type_that_cannot_be_loaded_is_still_a_task(tmp_path):
    (tmp_path / "pipeline.yaml").write_text(
        "P:\n  type: collectra.Pipeline\n  ext: p\n  version: 1\n"
        "reader:\n  type: other_package.Reader\n  input: page\n"
    )
    assert PipelineDefinition.load(tmp_path).kind("reader") == EntryKind.TASK


def test_a_file_without_a_pipeline_entry_says_how_to_add_one(tmp_path):
    (tmp_path / "pipeline.yaml").write_text("llm: claude-sonnet-5-5\n")
    with pytest.raises(DefinitionError, match="type: collectra.Pipeline"):
        PipelineDefinition.load(tmp_path)


def test_a_folder_without_a_pipeline_says_so(tmp_path):
    with pytest.raises(DefinitionError, match="No pipeline.yaml"):
        PipelineDefinition.load(tmp_path)


# --- creating ---------------------------------------------------------------------


def test_create_makes_a_folder_with_a_pipeline(tmp_path):
    definition = PipelineDefinition.create(
        tmp_path / "labels", "Labels", "Read the labels.", "labels"
    )
    assert definition.name == "Labels"
    entry = definition.entry("Labels")
    assert entry == {
        "type": "collectra.Pipeline",
        "ext": "labels",
        "version": "1.0",
        "description": "Read the labels.",
    }
    assert (tmp_path / "labels" / "pipeline.yaml").is_file()


def test_create_will_not_overwrite_a_pipeline(folder):
    with pytest.raises(DefinitionError, match="already has a pipeline"):
        PipelineDefinition.create(folder, "Other", "Another.", "other")


# --- editing: only what is edited changes ------------------------------------------


def test_updating_a_task_changes_only_its_own_lines(folder, definition):
    before = text(folder)
    definition.update_task("label_type", settings={"model": "new.pt"}, reason="r")
    assert changed_lines(before, text(folder)) == [
        "-  model: label_type.pt",
        "+  model: new.pt",
    ]


def test_an_update_keeps_the_entry_s_own_list_style_and_comments(folder, definition):
    definition.update_task("label_reader", settings={"max_tool_calls": 3}, reason="r")
    after = text(folder)
    assert "  model: llm   # the shared value above\n" in after
    assert "  max_tool_calls: 3\n" in after
    definition.update_task("label_type", output=["handwritten", "printed", "typed"])
    assert "    - typed\n" in text(folder)


def test_long_text_is_not_wrapped(folder, definition):
    long = "Find the label on a sheet, " * 6
    definition.update_task("label_detector", settings={"description": long.strip()})
    assert f"  description: {long.strip()}\n" in text(folder)


def test_text_of_several_lines_is_written_as_a_block(folder, definition):
    definition.update_task("label_reader", settings={"template": "Read.\n\n{label}\n"})
    assert "  template: |\n    Read.\n\n    {label}\n" in text(folder)


def test_a_setting_can_be_removed(folder, definition):
    definition.update_task("label_detector", unset=["orient"])
    assert "orient" not in definition.entry("label_detector")
    assert "orient:" not in text(folder)


def test_inputs_and_outputs_can_be_changed(definition):
    definition.update_task("label_type", input="barcode", output="kind")
    entry = definition.entry("label_type")
    assert entry["input"] == "barcode" and entry["output"] == "kind"


def test_adding_a_task_puts_it_at_the_end_with_its_comment(folder, definition):
    before = text(folder)
    definition.add_task(
        "barcode_reader",
        "collectra.LLM",
        input="barcode",
        output="barcode_text",
        settings={"model": "llm", "template": "Read the barcode.\n\n{barcode}\n"},
        comment="Barcodes are read by the same model.",
        reason="the curator asked for barcodes",
    )
    after = text(folder)
    assert after.startswith(before)
    assert after[len(before) :] == (
        "\n# Barcodes are read by the same model.\n"
        "barcode_reader:\n"
        "  type: collectra.LLM\n"
        "  input: barcode\n"
        "  output: barcode_text\n"
        "  model: llm\n"
        "  template: |\n"
        "    Read the barcode.\n"
        "\n"
        "    {barcode}\n"
    )
    assert definition.kind("barcode_reader") == EntryKind.TASK


def test_a_task_name_already_used_is_refused(folder, definition):
    before = text(folder)
    with pytest.raises(DefinitionError, match="already an entry called 'llm'"):
        definition.add_task("llm", "collectra.LLM", input="label", output="x")
    assert text(folder) == before


def test_a_task_with_a_wrong_setting_is_refused_and_nothing_is_written(
    folder, definition
):
    before = text(folder)
    with pytest.raises(DefinitionError, match="threshold"):
        definition.update_task("label_detector", settings={"threshold": 3})
    assert text(folder) == before
    assert definition.edits() == []


def test_a_task_of_a_type_that_does_not_exist_is_refused(definition):
    with pytest.raises(DefinitionError, match="collectra.Nope"):
        definition.add_task("x", "collectra.Nope", input="label", output="y")


def test_updating_an_entry_that_is_not_a_task_is_refused(definition):
    with pytest.raises(DefinitionError, match="'llm' is a value, not a task"):
        definition.update_task("llm", settings={"model": "x"})


def test_removing_a_task_takes_its_comment_with_it(folder, definition):
    definition.remove_task("label_reader", reason="not needed")
    after = text(folder)
    assert "label_reader" not in after
    assert "# the shared value above" not in after
    assert "# The end of the file.\n" in after  # the file's own last comment stays
    assert "# Known genera. Not every genus is here.\n" in after


def test_removing_a_task_keeps_the_comment_of_the_next_entry(folder, definition):
    definition.remove_task("label_type")
    after = text(folder)
    assert "label_type" not in after
    assert "llm: claude-sonnet-5-5\n" in after


def test_renaming_a_task_changes_only_its_name(folder, definition):
    before = text(folder)
    definition.rename_task("label_type", "label_kind", reason="clearer")
    assert changed_lines(before, text(folder)) == ["-label_type:", "+label_kind:"]


def test_renaming_to_a_name_already_used_is_refused(definition):
    with pytest.raises(DefinitionError, match="already an entry called 'llm'"):
        definition.rename_task("label_type", "llm")


# --- resources and shared values -------------------------------------------------


def test_adding_a_resource(folder, definition):
    (folder / "people.txt").write_text("J. Smith\n")
    definition.add_resource(
        "collectors_lookup",
        "collectra.EntityLookup",
        settings={"file": "people.txt", "description": "Collectors"},
    )
    assert definition.kind("collectors_lookup") == EntryKind.RESOURCE


def test_a_resource_whose_file_is_missing_is_refused(definition):
    with pytest.raises(DefinitionError, match="not found"):
        definition.add_resource(
            "x_lookup", "collectra.EntityLookup", settings={"file": "missing.txt"}
        )


def test_a_resource_with_an_unknown_setting_is_refused(definition):
    with pytest.raises(DefinitionError, match="colour"):
        definition.update_resource("genera_lookup", settings={"colour": "red"})


def test_renaming_a_resource_renames_it_where_tasks_use_it(definition):
    definition.update_task("label_reader", output="genus")
    definition.update_task("label_reader", settings={"answer_from": "genera_lookup"})
    definition.rename_resource("genera_lookup", "genus_lookup")
    entry = definition.entry("label_reader")
    assert entry["tools"] == ["genus_lookup"]
    assert entry["answer_from"] == "genus_lookup"


def test_a_resource_in_use_cannot_be_removed(definition):
    with pytest.raises(DefinitionError, match="label_reader"):
        definition.remove_resource("genera_lookup")


def test_an_unused_resource_can_be_removed(definition):
    definition.update_task("label_reader", unset=["tools"])
    definition.remove_resource("genera_lookup")
    assert "genera_lookup" not in definition.resources()


def test_a_shared_value_can_be_changed_and_added(folder, definition):
    before = text(folder)
    definition.set_value("llm", "claude-opus-5-5", reason="better reading")
    assert changed_lines(before, text(folder)) == [
        "-llm: claude-sonnet-5-5",
        "+llm: claude-opus-5-5",
    ]
    definition.set_value("cheap_llm", "claude-haiku-5-5", comment="For easy fields.")
    assert text(folder).endswith("\n# For easy fields.\ncheap_llm: claude-haiku-5-5\n")


def test_a_shared_value_of_several_lines_is_a_block(folder, definition):
    definition.set_value("system_prompt", "You read labels.\nBe exact.\n")
    assert "system_prompt: |\n  You read labels.\n  Be exact.\n" in text(folder)


def test_set_value_will_not_replace_a_task(definition):
    with pytest.raises(DefinitionError, match="'label_type' is a task, not a value"):
        definition.set_value("label_type", "x")


def test_renaming_a_shared_value_renames_it_where_tasks_use_it(definition):
    definition.rename_value("llm", "reader_model")
    assert definition.entry("label_reader")["model"] == "reader_model"
    assert definition.entry("reader_model") == "claude-sonnet-5-5"


def test_a_shared_value_in_use_cannot_be_removed(definition):
    with pytest.raises(DefinitionError, match="label_reader"):
        definition.remove_value("system_prompt")


def test_an_unused_shared_value_can_be_removed(definition):
    definition.set_value("unused", "x")
    definition.remove_value("unused")
    assert "unused" not in definition.values()


# --- the edit log and undo -------------------------------------------------------


def test_every_edit_is_logged_with_its_reason(folder, definition):
    definition.update_task(
        "label_type", settings={"model": "new.pt"}, reason="retrained"
    )
    [edit] = definition.edits()
    assert edit.edit == "update_task" and edit.entry == "label_type"
    assert edit.old["model"] == "label_type.pt" and edit.new["model"] == "new.pt"
    assert edit.reason == "retrained"
    logged = yaml.safe_load((folder / "pipeline_edits.yaml").read_text())
    assert logged[0]["reason"] == "retrained"


def test_the_log_survives_loading_again(folder, definition):
    definition.set_value("llm", "claude-opus-5-5", reason="r")
    assert len(PipelineDefinition.load(folder).edits()) == 1


def test_undo_puts_the_file_back_as_it_was(folder, definition):
    before = text(folder)
    definition.add_task("x", "collectra.ConcatenateText", input="genus", output="y")
    definition.remove_task("label_type")
    definition.undo()
    definition.undo()
    assert text(folder) == before
    assert [edit.edit for edit in definition.edits()][-2:] == ["undo", "undo"]


def test_undo_with_nothing_to_undo_says_so(definition):
    with pytest.raises(DefinitionError, match="Nothing to undo"):
        definition.undo()


def test_undo_refuses_when_the_file_was_changed_by_hand_since(folder, definition):
    definition.set_value("llm", "claude-opus-5-5")
    (folder / "pipeline.yaml").write_text(text(folder) + "\nadded: by hand\n")
    with pytest.raises(DefinitionError, match="changed since"):
        PipelineDefinition.load(folder).undo()


def test_an_edit_after_the_file_was_changed_by_hand_uses_the_new_file(folder):
    definition = PipelineDefinition.load(folder)
    (folder / "pipeline.yaml").write_text(text(folder) + "\nadded: by hand\n")
    definition.set_value("llm", "claude-opus-5-5")
    assert "added: by hand" in text(folder)


# --- drawing ----------------------------------------------------------------------


def test_draw_gives_a_png_of_the_graph(definition):
    pytest.importorskip("graphviz")
    if not shutil.which("dot"):
        pytest.skip("Graphviz's dot is not installed")
    png = definition.draw()
    assert png.startswith(b"\x89PNG")


def test_the_graph_in_dot(definition):
    dot = definition.dot()
    assert '"label_detector"' in dot and '"label"' in dot
    assert '"sheet" -> "label_detector"' in dot
    assert '"label_detector" -> "label"' in dot
    assert '"label" -> "label_reader"' in dot


# --- what cannot be read or written ----------------------------------------------


def test_a_registered_task_that_cannot_be_loaded_says_why(monkeypatch):
    from importlib.metadata import EntryPoint

    from collectra import registry
    from collectra.pipelines.definition import load_type

    broken = EntryPoint("other.Broken", "not_installed_package:Broken", "x")
    monkeypatch.setattr(
        registry,
        "_entry_points",
        lambda group: [broken] if group == "collectra.tasks" else [],
    )
    with pytest.raises(DefinitionError, match="not_installed_package"):
        load_type("other.Broken")


def test_a_type_must_be_given_in_full():
    from collectra.pipelines.definition import load_type

    with pytest.raises(DefinitionError, match="full name"):
        load_type("LLM")


def test_a_file_that_is_not_yaml_says_so(tmp_path):
    (tmp_path / "pipeline.yaml").write_text("P: [unclosed\n")
    with pytest.raises(DefinitionError, match="not valid YAML"):
        PipelineDefinition.load(tmp_path)


def test_a_file_that_is_not_a_mapping_says_so(tmp_path):
    (tmp_path / "pipeline.yaml").write_text("- a\n- b\n")
    with pytest.raises(DefinitionError, match="mapping of entries"):
        PipelineDefinition.load(tmp_path)


def test_draw_renders_the_dot_as_a_png(monkeypatch, definition):
    graphviz = pytest.importorskip("graphviz")
    drawn = {}

    class Source:
        def __init__(self, dot):
            drawn["dot"] = dot

        def pipe(self, format):
            drawn["format"] = format
            return b"\x89PNG"

    monkeypatch.setattr(graphviz, "Source", Source)
    assert definition.draw() == b"\x89PNG"
    assert drawn == {"dot": definition.dot(), "format": "png"}


def test_a_write_that_fails_leaves_the_file_as_it_was(monkeypatch, folder, definition):
    before = text(folder)

    def fail(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr("collectra.pipelines.definition.os.replace", fail)
    with pytest.raises(OSError, match="disk full"):
        definition.save()
    assert text(folder) == before
    assert [p.name for p in folder.iterdir() if p.name.startswith(".pipeline")] == []


# --- the pipeline's own entry, and starting from a recipe ---------------------------


def test_the_pipeline_s_own_entry_can_be_changed(folder, definition):
    before = text(folder)
    definition.update_pipeline(settings={"version": "1.1"}, reason="new prompt")
    assert changed_lines(before, text(folder)) == [
        "-  version: 1.0",
        "+  version: '1.1'",
    ]
    assert definition.edits()[-1].edit == "update_pipeline"


def test_the_pipeline_can_be_renamed(folder, definition):
    definition.rename_pipeline("Herbaria", reason="clearer")
    assert definition.name == "Herbaria"
    assert text(folder).count("Herbarium:") == 0


def test_a_pipeline_can_start_from_a_recipe(tmp_path):
    from collectra import registry

    recipe = registry.example("match-to-a-list")
    definition = PipelineDefinition.from_example(
        tmp_path / "mine", recipe, "Genera", "Read the genus.", "gen"
    )
    assert definition.name == "Genera"
    assert definition.entry("Genera") == {
        "type": "collectra.Pipeline",
        "ext": "gen",
        "version": "1.0",
        "description": "Read the genus.",
    }
    assert (tmp_path / "mine" / "genera.txt").is_file()  # the files it uses
    assert not (tmp_path / "mine" / "recipe.yaml").exists()
    assert "# Match to a list" in definition.text  # its comments
    assert definition.tasks() == ["genus_reader"]
    assert definition.edits() == []  # a new pipeline has no history


def test_starting_from_a_recipe_will_not_overwrite_a_pipeline(folder):
    from collectra import registry

    with pytest.raises(DefinitionError, match="already has a pipeline"):
        PipelineDefinition.from_example(
            folder, registry.example("read-a-label"), "X", "Y.", "x"
        )
