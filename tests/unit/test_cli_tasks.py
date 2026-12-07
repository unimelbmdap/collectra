"""``collectra tasks``: the installed tasks, without needing a pipeline."""

import cappa
import pytest

from collectra.main import main
from tests.unit.test_task_registry import with_plugin  # noqa: F401 (a fixture)


@pytest.fixture(autouse=True)
def wide_terminal(monkeypatch):
    """Wide enough that rich does not cut a task's name in a table."""
    monkeypatch.setenv("COLUMNS", "200")


def run(capsys, *arguments) -> str:
    main(list(arguments))
    return capsys.readouterr().out


def test_tasks_lists_every_installed_task(capsys):
    out = run(capsys, "tasks")
    assert "collectra.LLM" in out
    assert "collectra.ObjectDetectorRFDETR" in out
    assert "find regions" in out
    assert "trained model" in out


def test_tasks_lists_a_task_from_another_package(capsys, with_plugin):
    assert "tests.unit.registry_plugin.ShoutText" in run(capsys, "tasks")


def test_tasks_with_a_name_shows_that_task(capsys):
    out = run(capsys, "tasks", "collectra.ObjectDetectorRFDETR")
    assert "collectra.ObjectDetectorRFDETR" in out
    assert "Image" in out and "ImageCrop" in out
    assert "threshold" in out
    assert "type: collectra.ObjectDetectorRFDETR" in out  # the example


def test_a_task_can_be_named_without_its_package(capsys):
    out = run(capsys, "tasks", "LLM")
    assert "collectra.LLM" in out


def test_a_task_shows_its_setting_descriptions(capsys, with_plugin):
    out = run(capsys, "tasks", "tests.unit.registry_plugin.ShoutText")
    assert "exclamation" in out
    assert "Add an exclamation mark." in out
    needs = out[out.index("Need") :]
    assert "install" in needs and "shout-text" in needs


def test_an_unknown_task_is_an_error(capsys):
    with pytest.raises(cappa.Exit) as error:
        main(["tasks", "collectra.Nope"])
    assert error.value.code == 1
    assert "collectra.Nope" in str(error.value.message)


def test_a_bare_name_given_by_two_packages_is_an_error(capsys, monkeypatch):
    from importlib.metadata import EntryPoint

    from collectra import registry

    twins = [
        EntryPoint("one.Reader", "one:Reader", registry.TASK_GROUP),
        EntryPoint("two.Reader", "two:Reader", registry.TASK_GROUP),
    ]
    monkeypatch.setattr(registry, "_entry_points", lambda group: twins)
    with pytest.raises(cappa.Exit) as error:
        main(["tasks", "Reader"])
    assert "one.Reader" in str(error.value.message)
    assert "two.Reader" in str(error.value.message)


def test_names_in_brackets_print_as_typed(capsys, monkeypatch):
    from collectra import registry

    with pytest.raises(cappa.Exit) as error:
        main(["tasks", "[bold]x"])
    assert "[bold]x" in str(error.value.message)


def test_without_a_pipeline_other_commands_still_need_one():
    with pytest.raises(SystemExit, match="--pipeline"):
        main(["run", "a.jpg"])


def test_a_task_that_cannot_be_loaded_is_listed_with_a_warning(capsys, monkeypatch):
    from importlib.metadata import EntryPoint

    from collectra import registry

    installed = registry._entry_points
    broken = EntryPoint("other.Broken", "not_installed_package:Broken", "x")

    def entry_points(group):
        found = installed(group)
        return [*found, broken] if group == registry.TASK_GROUP else found

    monkeypatch.setattr(registry, "_entry_points", entry_points)
    out = run(capsys, "tasks")
    assert "other.Broken" in out
    assert "not_installed_package" in out
    assert "collectra.LLM" in out


def test_a_task_with_no_settings_example_or_needs_still_shows(capsys, monkeypatch):
    from importlib.metadata import EntryPoint

    from collectra import registry

    plain = EntryPoint(
        "tests.Undocumented",
        "tests.unit.registry_plugin:Undocumented",
        registry.TASK_GROUP,
    )
    monkeypatch.setattr(registry, "_entry_points", lambda group: [plain])
    out = run(capsys, "tasks", "tests.Undocumented")
    assert "tests.Undocumented" in out
    assert "Example" not in out


def test_a_setting_s_type_is_shown_in_plain_words(capsys):
    out = run(capsys, "tasks", "LLMCanonicaliser")
    assert "list of string or path" in out


def test_a_setting_that_must_be_given_says_so(capsys):
    out = run(capsys, "tasks", "LLM")
    model_row = next(line for line in out.splitlines() if "│ model " in line)
    assert "required" in model_row
