"""``collectra examples``: the recipes, without needing a pipeline."""

import cappa
import pytest

from collectra.main import main


@pytest.fixture(autouse=True)
def wide_terminal(monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")


def run(capsys, *arguments) -> str:
    main(list(arguments))
    return capsys.readouterr().out


def test_examples_lists_every_recipe(capsys):
    out = run(capsys, "examples")
    assert "read-a-label" in out and "match-to-a-catalogue" in out
    assert "collectra.LLM" in out
    assert "trained model" in out


def test_examples_with_a_name_shows_that_recipe(capsys):
    out = run(capsys, "examples", "find-then-read")
    assert "When to use it" in out
    assert "collectra.ObjectDetectorRFDETR" in out
    assert "type: collectra.ObjectDetectorRFDETR" in out  # the pipeline itself
    assert "find-then-read" in out  # where its folder is


def test_an_unknown_recipe_is_an_error(capsys):
    with pytest.raises(cappa.Exit) as raised:
        main(["examples", "nope"])
    assert raised.value.code == 1


def test_a_recipe_from_another_package_is_listed_with_its_package(capsys, monkeypatch):
    from importlib.metadata import EntryPoint

    from collectra import registry

    plugin = EntryPoint("other", "tests.unit.example_plugin", registry.EXAMPLE_GROUP)
    installed = registry._entry_points
    monkeypatch.setattr(
        registry,
        "_entry_points",
        lambda group: [plugin] if group == registry.EXAMPLE_GROUP else installed(group),
    )
    assert "other/read-a-label" in run(capsys, "examples")
