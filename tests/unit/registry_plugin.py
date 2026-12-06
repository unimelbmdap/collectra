"""A task as another package would write one, for the registry and card tests."""

from pydantic import Field

from collectra.tasks.base import Task
from collectra.tasks.metadata import Requirement, TaskCategory
from collectra.types.texts import Text


class ShoutText(Task):
    """Turn each text into capitals.

    It stands for a task installed from another package.
    """

    category = TaskCategory.TIDY_TEXT
    requires = (Requirement.install("shout-text"),)
    example = """\
shout:
  type: tests.unit.registry_plugin.ShoutText
  input: text
  output: loud_text
  exclamation: true
"""

    exclamation: bool = Field(default=False, description="Add an exclamation mark.")

    def run(self, *texts: Text) -> Text:
        mark = "!" if self.exclamation else ""
        return Text(name=self.get_output_name(), data=texts[0].data.upper() + mark)


class Undocumented(Task):

    def run(self, *texts: Text) -> Text:
        return texts[0]


class Engine:
    """Something with no JSON form, such as a loaded model."""


class WithEngine(Task):
    """Use a loaded engine."""

    engine: Engine | None = None

    def run(self, *texts: Text) -> Text:
        return texts[0]
