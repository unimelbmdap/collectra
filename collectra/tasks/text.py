"""Tasks for combining and transforming text artefacts."""

from __future__ import annotations

from pydantic import Field

from collectra.tasks.metadata import TaskCategory
from collectra.tasks.text_output import TextOutputTask
from collectra.types.texts import Text

__all__ = ["ConcatenateText"]


class ConcatenateText(TextOutputTask):
    """Join every input Text artefact into one Text artefact.

    All the texts of a page, from every input, are joined in order with
    ``separator`` (a new line by default) into one text.
    """

    category = TaskCategory.TIDY_TEXT
    example = """\
all_label_text:
  type: collectra.ConcatenateText
  input:
  - label_text
  - annotation_text
  output: all_text
  separator: "\\n\\n"
"""

    collective: bool = Field(
        default=True,
        description="Join every text of a page from all the inputs into one. "
        "Set it to false to make one text from each combination of inputs.",
    )
    separator: str = Field(
        default="\n",
        description="What goes between the texts joined.",
    )

    def input_type(self) -> type:
        return Text

    def output_type(self) -> type:
        return Text

    def run(self, *texts: Text) -> Text:
        for text in texts:
            if not isinstance(text, Text):
                raise TypeError(f"text must be Text, got {type(text)}")
        return self.text_output(self.separator.join(str(text()) for text in texts))
