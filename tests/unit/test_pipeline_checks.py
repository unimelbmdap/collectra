"""Checking a pipeline definition: problems in plain words, before anything runs."""

import shutil
from pathlib import Path

import pytest

from collectra.pipelines.checks import Problem
from collectra.pipelines.definition import PipelineDefinition

FIXTURE = Path(__file__).parent.parent / "data" / "definition"


@pytest.fixture(autouse=True)
def api_keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


@pytest.fixture
def folder(tmp_path) -> Path:
    folder = tmp_path / "herbarium"
    shutil.copytree(FIXTURE, folder)
    for model in ("label_detector.pt", "label_type.pt"):
        (folder / model).write_bytes(b"")
    return folder


@pytest.fixture
def definition(folder) -> PipelineDefinition:
    return PipelineDefinition.load(folder)


def problems(definition, entry=None) -> list[Problem]:
    found = definition.validate()
    return [p for p in found if entry is None or p.entry == entry]


def messages(definition, entry=None) -> str:
    return "\n".join(p.message for p in problems(definition, entry))


def write(tmp_path, body: str) -> PipelineDefinition:
    (tmp_path / "pipeline.yaml").write_text(
        "P:\n  type: collectra.Pipeline\n  ext: p\n  version: 1\n" + body
    )
    return PipelineDefinition.load(tmp_path)


def test_a_good_pipeline_has_no_problems(definition):
    assert problems(definition) == []


def test_a_problem_says_how_serious_it_is_and_what_it_is_about(tmp_path):
    definition = write(tmp_path, "x:\n  type: collectra.Nope\n  input: page\n")
    [problem] = problems(definition)
    assert problem.severity == "error"
    assert problem.entry == "x"
    assert "collectra.Nope" in problem.message


def test_a_type_whose_package_is_not_installed(tmp_path):
    definition = write(tmp_path, "x:\n  type: other_package.Reader\n  input: page\n")
    assert "other_package" in messages(definition, "x")


def test_an_unknown_setting_is_a_warning(definition):
    definition.update_task("label_type", settings={"colour": "red"})
    [problem] = problems(definition, "label_type")
    assert problem.severity == "warning"
    assert "'colour' is not a setting of collectra.ImageClassifierTorchvision" in (
        problem.message
    )


def test_another_name_for_a_setting_is_not_a_problem(definition):
    definition.update_task(
        "label_reader", settings={"prompt": "Read {label}"}, unset=["template"]
    )
    assert problems(definition, "label_reader") == []


def test_an_old_name_for_a_setting_is_a_warning(definition):
    definition.update_task("label_detector", settings={"imgsz": 640})
    [problem] = problems(definition, "label_detector")
    assert problem.severity == "warning"
    assert "'imgsz' is an old name for 'resolution'" in problem.message


def test_a_wrong_value_is_an_error(folder, definition):
    text = (folder / "pipeline.yaml").read_text()
    (folder / "pipeline.yaml").write_text(
        text.replace("  orient:\n  - label\n", "  threshold: lots\n")
    )
    [problem] = problems(PipelineDefinition.load(folder), "label_detector")
    assert problem.severity == "error"
    assert "threshold" in problem.message


def test_an_input_that_nothing_makes(definition):
    definition.update_task("label_type", input="lable")
    [problem] = problems(definition, "label_type")
    assert problem.severity == "warning"
    assert "Nothing makes 'lable'" in problem.message
    assert "label" in problem.message  # the close match is suggested


def test_the_page_s_own_input_is_not_a_problem(definition):
    assert problems(definition, "label_detector") == []


def test_an_output_made_by_two_tasks(definition):
    definition.add_task(
        "other", "collectra.ConcatenateText", input="genus", output="label"
    )
    found = problems(definition, "other")
    assert any(
        p.severity == "error" and "'label' is made by both" in p.message for p in found
    )


def test_a_task_named_like_an_artefact(definition):
    definition.add_task(
        "genus", "collectra.ConcatenateText", input="collector", output="x"
    )
    assert "'genus' is the name of a task and of an artefact" in messages(
        definition, "genus"
    )


def test_a_loop(definition):
    definition.update_task("label_type", input="genus")
    definition.update_task("label_reader", input="handwritten")
    found = messages(definition)
    assert "loop" in found
    assert "label_type" in found and "label_reader" in found


def test_an_input_of_a_type_the_task_cannot_take(definition):
    definition.add_task(
        "joiner", "collectra.ConcatenateText", input="label", output="x"
    )
    found = problems(definition, "joiner")
    assert any(
        "takes Text" in p.message
        and "'label'" in p.message
        and "ImageCrop" in p.message
        for p in found
    )


def test_a_link_can_go_where_its_target_could(definition):
    definition.add_task(
        "handwriting_reader",
        "collectra.LLM",
        input="handwritten",
        output="handwriting",
        settings={"model": "llm", "template": "{handwritten}"},
    )
    assert problems(definition, "handwriting_reader") == []


def test_a_many_input_on_a_task_that_cannot_take_one(definition):
    definition.update_task("label_type", input="label+")
    assert "cannot take all of 'label' at once" in messages(definition, "label_type")


def test_a_task_that_needs_a_trained_model_and_has_none(definition):
    definition.update_task("label_type", unset=["model"])
    [problem] = problems(definition, "label_type")
    assert problem.severity == "warning"
    assert "has no trained model yet" in problem.message
    assert "train one in Collectra" in problem.message


def test_a_model_file_that_is_not_there(folder, definition):
    (folder / "label_type.pt").unlink()
    [problem] = problems(definition, "label_type")
    assert problem.severity == "warning"
    assert "label_type.pt" in problem.message


def test_a_missing_lookup_file_is_an_error(folder, definition):
    (folder / "genera.txt").unlink()
    found = problems(definition, "genera_lookup")
    assert [p.severity for p in found] == ["error"]
    assert "genera.txt" in found[0].message


def test_a_tool_that_is_not_a_resource(definition):
    definition.update_task("label_reader", settings={"tools": ["genera_lookup"]})
    definition.update_resource("genera_lookup", settings={"limit": 5})
    assert problems(definition, "label_reader") == []
    definition.rename_resource("genera_lookup", "genus_lookup")
    text = definition.text.replace("tools: [genus_lookup]", "tools: [nothing]")
    definition.path.write_text(text)
    found = messages(PipelineDefinition.load(definition.folder), "label_reader")
    assert "nothing" in found


def test_a_missing_api_key(monkeypatch, definition):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    [problem] = problems(definition, "label_reader")
    assert problem.severity == "warning"
    assert "ANTHROPIC_API_KEY" in problem.message


def test_an_api_key_stored_with_the_pipeline_is_enough(monkeypatch, definition):
    from collectra.pipelines.env import PipelineEnv

    monkeypatch.delenv("ANTHROPIC_API_KEY")
    PipelineEnv("Herbarium").store("ANTHROPIC_API_KEY", "stored-key")
    assert problems(definition, "label_reader") == []


def test_a_local_model_needs_no_api_key(monkeypatch, definition):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    definition.set_value("llm", "ollama:qwen2.5vl:7b")
    assert problems(definition, "label_reader") == []


def test_a_model_whose_provider_cannot_be_told(definition):
    definition.set_value("llm", "mystery-model")
    [problem] = problems(definition, "label_reader")
    assert problem.severity == "error"
    assert "provider" in problem.message


def test_problems_are_in_the_order_of_the_file(definition):
    definition.update_task("label_detector", settings={"colour": "red"})
    definition.update_task("label_type", settings={"colour": "red"})
    assert [p.entry for p in problems(definition)] == ["label_detector", "label_type"]


def test_an_edit_returns_the_problems_left_after_it(definition):
    found = definition.update_task("label_type", input="lable")
    assert any("Nothing makes 'lable'" in p.message for p in found)


def test_an_artefact_given_in_the_file_has_its_own_type(tmp_path):
    (tmp_path / "example.md").write_text("An example.\n")
    definition = write(
        tmp_path,
        "example:\n  type: collectra.Text\n  data: example.md\n"
        "joiner:\n  type: collectra.ConcatenateText\n  input: example\n  output: x\n",
    )
    assert problems(definition) == []


def test_what_a_task_that_cannot_be_loaded_makes_is_not_checked(tmp_path):
    definition = write(
        tmp_path,
        "reader:\n  type: other_package.Reader\n  input: page\n  output: words\n"
        "joiner:\n  type: collectra.ConcatenateText\n  input: words\n  output: x\n",
    )
    assert [p.entry for p in problems(definition)] == ["reader"]


def test_keys_that_cannot_be_read_are_not_there(monkeypatch, definition):
    from collectra.pipelines.env import PipelineEnv

    monkeypatch.delenv("ANTHROPIC_API_KEY")
    path = PipelineEnv("Herbarium").path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("- not a mapping\n")
    assert "ANTHROPIC_API_KEY" in messages(definition, "label_reader")


def test_a_problem_names_the_check_that_found_it(folder, definition, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    definition.update_task("label_type", input="lable", settings={"colour": "red"})
    (folder / "label_detector.pt").unlink()
    found = {(p.entry, p.check) for p in problems(definition)}
    assert found == {
        ("label_detector", "model"),
        ("label_type", "setting"),
        ("label_type", "wiring"),
        ("label_reader", "api_key"),
    }


@pytest.mark.parametrize(
    "body, check",
    [
        ("x:\n  type: collectra.Nope\n  input: page\n", "type"),
        (
            "x:\n  type: collectra.ConcatenateText\n  input: page\n  output: y\n"
            "  separator: [not, text]\n",
            "value",
        ),
        (
            "a:\n  type: collectra.ConcatenateText\n  input: p\n  output: q\n"
            "b:\n  type: collectra.ConcatenateText\n  input: q\n  output: p\n",
            "loop",
        ),
    ],
)
def test_the_checks_by_name(tmp_path, body, check):
    assert check in {p.check for p in problems(write(tmp_path, body))}


def test_a_type_mismatch_and_a_tool_have_their_own_checks(definition):
    definition.add_task(
        "joiner", "collectra.ConcatenateText", input="label", output="x"
    )
    assert {p.check for p in problems(definition, "joiner")} == {"types"}
    text = definition.text.replace("tools: [genera_lookup]", "tools: [nothing]")
    definition.path.write_text(text)
    found = problems(PipelineDefinition.load(definition.folder), "label_reader")
    assert [p.check for p in found] == ["resource"]
