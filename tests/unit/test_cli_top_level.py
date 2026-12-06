"""Tasks and artefacts are commands of the pipeline itself: ``grapto label_reader ...``.

``grapto task ...`` and ``grapto artefact ...`` still work but are deprecated,
and --help lists the pipeline's commands, its tasks and its artefacts
under their own headings.
"""

from dataclasses import dataclass

import cappa
import pytest

from collectra import Pipeline
from collectra.cli import GroupedHelpFormatter, command, group, invoke
from collectra.tasks.base import Task
from collectra.types import Image, Text


class Reader:
    """Read a page."""

    def __init__(self, calls):
        self.calls = calls

    @command
    def run(self, inputs: list[str]):
        """Run the reader."""
        self.calls.append(("reader-run", inputs))


class Crops:
    """Crops of labels."""

    @command
    def extract(self):
        """Extract the crops."""


class App:
    def __init__(self, tasks=None, artefacts=None):
        self.calls = []
        self.tasks = {"reader": Reader(self.calls)} if tasks is None else tasks
        self.artefacts = {"crop": Crops()} if artefacts is None else artefacts

    @command
    def run(self, inputs: list[str]):
        """Run the whole app."""
        self.calls.append(("app-run", inputs))

    @group(name="task", top_level=(1, "Tasks"), deprecated="give the name directly")
    def cli_tasks(self):
        """Operate on one of the tasks."""
        return self.tasks

    @group(name="artefact", top_level=(2, "Artefacts"))
    def cli_artefacts(self):
        """Operate on one of the artefacts."""
        return self.artefacts


def help_text(obj, argv, capsys):
    with pytest.raises(SystemExit):
        invoke(obj, [*argv, "--help"])
    return capsys.readouterr().out


def test_a_task_is_a_command_of_the_app_itself():
    app = App()
    invoke(app, ["reader", "run", "a.jpg"])
    assert app.calls == [("reader-run", ["a.jpg"])]


def test_the_app_keeps_its_own_commands():
    app = App()
    invoke(app, ["run", "a.jpg"])
    assert app.calls == [("app-run", ["a.jpg"])]


def test_the_old_group_still_works_but_says_it_is_deprecated(capsys):
    app = App()
    invoke(app, ["task", "reader", "run", "a.jpg"])
    assert app.calls == [("reader-run", ["a.jpg"])]
    captured = capsys.readouterr()
    assert "`task` is deprecated: give the name directly" in (
        captured.out + captured.err
    )


def test_help_groups_commands_tasks_and_artefacts(capsys):
    out = help_text(App(), [], capsys)
    headings = [out.index(h) for h in ("Subcommands", "Tasks", "Artefacts")]
    assert headings == sorted(headings)
    subcommands, tasks, artefacts = headings
    assert subcommands < out.index("Run the whole app.") < tasks
    assert tasks < out.index("Read a page.") < artefacts
    assert artefacts < out.index("Crops of labels.")


def test_help_marks_the_old_group_as_deprecated(capsys):
    out = help_text(App(), [], capsys)
    line = next(l for l in out.splitlines() if l.strip().startswith("task "))
    assert "(deprecated)" in line


def test_a_group_lists_its_children_in_its_own_help(capsys):
    out = help_text(App(), ["task"], capsys)
    assert "reader" in out and "Read a page." in out


def test_a_task_named_like_a_command_is_refused():
    app = App(tasks={"run": Reader([])})
    with pytest.raises(ValueError, match="'run'.*command"):
        invoke(app, ["run", "a.jpg"])


def test_a_task_and_an_artefact_with_the_same_name_are_refused():
    app = App(tasks={"crop": Reader([])})
    with pytest.raises(ValueError, match="'crop'"):
        invoke(app, ["crop", "extract"])


# --- a real pipeline -----------------------------------------------------------


class Summarise(Task):
    """Summarise a page in one sentence."""

    def run(self, image: Image) -> Text:
        return Text(name=self.get_output_name(), data="summary")


def pipeline(tmp_path):
    config = {
        "summariser": {
            "type": f"{__name__}.Summarise",
            "input": ["page"],
            "output": ["summary"],
        },
    }
    return Pipeline("Described", "dsc", "0.1.0", path=str(tmp_path), **config)


def test_a_pipeline_task_is_a_command_of_the_pipeline(tmp_path, capsys):
    out = help_text(pipeline(tmp_path), ["summariser"], capsys)
    assert "Summarise a page in one sentence." in out


def test_a_pipeline_artefact_is_a_command_of_the_pipeline(tmp_path, capsys):
    out = help_text(pipeline(tmp_path), ["summary"], capsys)
    assert "Text made from page by summariser" in out


def test_pipeline_help_groups_its_tasks_and_artefacts(tmp_path, capsys):
    out = help_text(pipeline(tmp_path), [], capsys)
    subcommands, tasks, artefacts = (
        out.index(h) for h in ("Subcommands", "Tasks", "Artefacts")
    )
    assert out.index("run ", subcommands) < tasks  # names are in Usage too
    assert out.index("summariser", tasks) < artefacts
    assert artefacts < out.index("Input Image")


def test_pipeline_task_and_artefact_groups_are_deprecated(tmp_path, capsys):
    out = help_text(pipeline(tmp_path), [], capsys)
    for name in ("task", "artefact"):
        line = next(l for l in out.splitlines() if l.strip().startswith(f"{name} "))
        assert "(deprecated)" in line


@dataclass
class Tool:
    pass


def test_the_help_formatter_keeps_a_commands_description_and_epilog(capsys):
    tool = cappa.Command(
        Tool, name="tool", help="Short.", description="Longer.", epilog="The end."
    )
    with pytest.raises(SystemExit):
        cappa.invoke(tool, argv=["--help"], help_formatter=GroupedHelpFormatter())
    out = capsys.readouterr().out
    assert out.index("Short.") < out.index("Longer.") < out.index("The end.")
