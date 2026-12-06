"""--help lists each command by the first line of its docstring.

The rest of a docstring is shown only in the command's own --help. A pipeline
is described by its ``description``, set in its YAML entry, or by default
"The <name> Collectra Pipeline".
"""

import pytest
import yaml

from collectra import Pipeline
from collectra.cli import command, group, invoke, subcommands


class Settings:
    """Show or change the settings.

    Settings are kept in a file next to the pipeline.
    """

    @command
    def show(self):
        """Show the settings."""


class Child:
    """A child object.

    With more about it.
    """

    @command
    def go(self):
        """Go."""


class App:
    """The app.

    A long explanation of the app.
    """

    @command
    def split(self, folder: str):
        """Split results into partitions.

        For example: split results --train 80%.
        """

    @subcommands(name="settings")
    def cli_settings(self):
        """Work with the settings.

        More about settings.
        """
        return Settings()

    @group(name="children")
    def cli_children(self):
        """Operate on a child.

        More about children.
        """
        return {"child": Child()}


def help_text(obj, argv, capsys):
    with pytest.raises(SystemExit):
        invoke(obj, [*argv, "--help"])
    return capsys.readouterr().out


def test_commands_are_listed_by_the_first_line_of_their_docstring(capsys):
    out = help_text(App(), [], capsys)
    assert "Split results into partitions." in out
    assert "Work with the settings." in out
    assert "Operate on a child." in out
    for rest in ("For example", "More about settings", "More about children"):
        assert rest not in out


def test_an_objects_help_is_the_first_line_of_its_class_docstring(capsys):
    out = help_text(App(), [], capsys)
    assert "The app." in out
    assert "long explanation" not in out


def test_a_groups_children_are_listed_by_their_first_line(capsys):
    out = help_text(App(), ["children"], capsys)
    assert "A child object." in out
    assert "With more about it" not in out


def test_a_commands_own_help_keeps_the_rest_of_its_docstring(capsys):
    out = help_text(App(), ["split"], capsys)
    assert out.index("Split results into partitions.") < out.index("For example")


def test_a_subcommand_objects_own_help_keeps_the_rest(capsys):
    out = help_text(App(), ["settings"], capsys)
    assert out.index("Work with the settings.") < out.index("More about settings.")


# --- the pipeline's description --------------------------------------------------


def pipeline(tmp_path, **metadata):
    return Pipeline(
        "Grapto", "grapto", "1.0", path=str(tmp_path), pipeline_metadata=metadata
    )


def test_a_pipeline_is_described_by_default_by_its_name(tmp_path):
    assert pipeline(tmp_path).description == "The Grapto Collectra Pipeline"


def test_a_pipeline_takes_its_description_from_its_settings(tmp_path):
    described = pipeline(tmp_path, description="Read graptolite labels.")
    assert described.description == "Read graptolite labels."


def test_a_pipeline_reads_its_description_from_its_yaml_entry(tmp_path):
    (tmp_path / "pipeline.yaml").write_text(
        yaml.safe_dump(
            {
                "Grapto": {
                    "type": "collectra.Pipeline",
                    "ext": "grapto",
                    "version": "1.0",
                    "description": "Read graptolite labels.",
                }
            }
        )
    )
    assert Pipeline.from_file(tmp_path).description == "Read graptolite labels."


def test_the_pipeline_help_shows_its_description(tmp_path, capsys):
    out = help_text(
        pipeline(tmp_path, description="Read graptolite labels."), [], capsys
    )
    assert "Read graptolite labels." in out
    assert "Main workflow management class" not in out


def test_the_pipeline_help_shows_the_default_description(tmp_path, capsys):
    out = help_text(pipeline(tmp_path), [], capsys)
    assert "The Grapto Collectra Pipeline" in out


def test_a_default_description_is_not_saved(tmp_path):
    assert "description" not in pipeline(tmp_path).pipeline_metadata


class Wrapped:
    @command
    def env(self):
        """Set, show, delete or clear the environment variables stored for this
        pipeline.

        Variables are kept per pipeline.
        """


def test_a_first_sentence_that_wraps_is_listed_whole(capsys):
    out = help_text(Wrapped(), [], capsys)
    assert "for this pipeline." in " ".join(out.split())
    assert "kept per pipeline" not in out


def test_a_task_description_from_a_wrapped_docstring_is_whole():
    from collectra.tasks.base import Task

    class Long(Task):
        """Read the fields of a label, such as the registration number and the
        locality.

        More detail.
        """

    assert Long("l").description == (
        "Read the fields of a label, such as the registration number and the locality."
    )
