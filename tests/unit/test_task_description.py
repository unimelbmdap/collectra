"""A task's ``description``: given in its settings, or the first line of its docstring.

The description is what ``--help`` shows for the task.
"""

import pytest

from collectra import Pipeline
from collectra.cli import invoke
from collectra.tasks.base import Task
from collectra.types import Image, Text


class Summarise(Task):
    """Summarise a page in one sentence.

    A longer explanation that --help should not show.
    """

    def run(self, image: Image) -> Text:
        return Text(name=self.get_output_name(), data="summary")


class Undocumented(Summarise):
    pass


def test_the_description_is_the_first_line_of_the_docstring():
    assert Summarise("s").description == "Summarise a page in one sentence."


def test_a_task_without_a_docstring_takes_its_parents_first_line():
    assert Undocumented("u").description == "Summarise a page in one sentence."


def test_a_given_description_is_used_instead_of_the_docstring():
    task = Summarise("s", description="Write a one-line summary.")
    assert task.description == "Write a one-line summary."


def test_an_empty_description_falls_back_to_the_docstring():
    assert Summarise("s", description="").description == (
        "Summarise a page in one sentence."
    )


def test_a_description_taken_from_the_docstring_is_not_saved():
    assert "description" not in Summarise("s").serialize()


def test_a_given_description_is_saved():
    task = Summarise("s", description="Write a one-line summary.")
    assert task.serialize()["description"] == "Write a one-line summary."


def test_the_task_help_shows_the_description(capsys):
    with pytest.raises(SystemExit):
        invoke(Summarise("s"), ["--help"], name="task")
    out = capsys.readouterr().out
    assert "Summarise a page in one sentence." in out
    assert "longer explanation" not in out


def test_the_task_help_shows_a_given_description(capsys):
    task = Summarise("s", description="Write a one-line summary.")
    with pytest.raises(SystemExit):
        invoke(task, ["--help"], name="task")
    assert "Write a one-line summary." in capsys.readouterr().out


def pipeline(tmp_path):
    config = {
        "summary": {
            "type": f"{__name__}.Summarise",
            "input": ["page"],
            "output": ["summarised"],
            "description": "Write a one-line summary.",
        },
        "other": {
            "type": f"{__name__}.Summarise",
            "input": ["page"],
            "output": ["other_summary"],
        },
    }
    return Pipeline("Described", "dsc", "0.1.0", path=str(tmp_path), **config)


def test_the_pipeline_task_list_shows_each_tasks_description(tmp_path, capsys):
    with pytest.raises(SystemExit):
        invoke(pipeline(tmp_path), ["task", "--help"])
    out = capsys.readouterr().out
    assert "Write a one-line summary." in out
    assert "Summarise a page in one sentence." in out
    assert "longer explanation" not in out


def test_a_pipeline_tasks_help_shows_its_description(tmp_path, capsys):
    with pytest.raises(SystemExit):
        invoke(pipeline(tmp_path), ["task", "summary", "--help"])
    out = capsys.readouterr().out
    assert "Write a one-line summary." in out
    assert "longer explanation" not in out
