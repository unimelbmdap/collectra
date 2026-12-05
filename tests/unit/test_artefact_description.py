"""An artefact's --help says what type it is and which task makes it.

An input artefact, made by no task, is described as "Input <type>".
"""

import pytest

from collectra import Pipeline
from collectra.cli import invoke
from collectra.tasks.base import Task
from collectra.types import Image, Text
from collectra.types.base import Artefact


class Summarise(Task):
    """Summarise a page in one sentence."""

    def run(self, image: Image) -> Text:
        return Text(name=self.get_output_name(), data="summary")


def pipeline(tmp_path, **extra):
    config = {
        "summariser": {
            "type": f"{__name__}.Summarise",
            "input": ["page"],
            "output": ["summary"],
        },
        **extra,
    }
    return Pipeline("Described", "dsc", "0.1.0", path=str(tmp_path), **config)


def artefact_help(pipeline, *argv):
    with pytest.raises(SystemExit):
        invoke(pipeline, ["artefact", *argv, "--help"])


def test_an_input_artefact_is_described_by_its_type(tmp_path, capsys):
    artefact_help(pipeline(tmp_path), "page")
    assert "Input Image" in capsys.readouterr().out


def test_an_artefact_is_described_by_its_type_and_the_task_that_makes_it(
    tmp_path, capsys
):
    artefact_help(pipeline(tmp_path), "summary")
    assert "Text made by summariser" in capsys.readouterr().out


def test_the_artefact_list_shows_each_description(tmp_path, capsys):
    artefact_help(pipeline(tmp_path))
    out = capsys.readouterr().out
    assert "Input Image" in out
    assert "Text made by summariser" in out
    assert "CLI capabilities" not in out


def test_an_artefact_made_by_several_tasks_names_them_all(tmp_path, capsys):
    second = {
        "type": f"{__name__}.Summarise",
        "input": ["page"],
        "output": ["summary"],
    }
    artefact_help(pipeline(tmp_path, second_summariser=second), "summary")
    assert "Text made by summariser and second_summariser" in (capsys.readouterr().out)


def test_the_artefact_base_class_gives_the_default_description():
    assert Text.description([]) == "Input Text"
    assert Text.description(["reader"]) == "Text made by reader"
    assert Artefact.description(["a", "b"]) == "Artefact made by a and b"


class Shouted(Text):
    @classmethod
    def description(cls, tasks):
        return "Text in capitals"


class Shout(Task):
    """Shout a page."""

    def run(self, image: Image) -> Shouted:
        return Shouted(name=self.get_output_name(), data="SHOUT")


def test_an_artefact_type_can_give_its_own_description(tmp_path, capsys):
    shout = {"type": f"{__name__}.Shout", "input": ["page"], "output": ["shouted"]}
    artefact_help(pipeline(tmp_path, shout=shout), "shouted")
    assert "Text in capitals" in capsys.readouterr().out
