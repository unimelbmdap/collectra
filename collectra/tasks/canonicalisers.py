"""Matching text to the canonical form of an entity, with BM25 and an LLM.

Classes:
    LLMCanonicaliser: finds the entities closest to the text, then asks the LLM
        which one the text refers to.
"""

__all__ = ["LLMCanonicaliser"]

import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import Field, field_validator

from collectra.tasks.bm25_index import BM25Index
from collectra.tasks.llms import LLM as CollectraLLM
from collectra.tasks.metadata import TaskCategory
from collectra.types.texts import Text

load_dotenv()


class LLMCanonicaliser(CollectraLLM):
    """Asks the LLM which known entity the input text refers to.

    With an entity file, the ``count`` entities that best match the text (by
    BM25 over words and their character trigrams, so misspellings still match)
    are offered to the LLM. A list of entities is offered whole.

    For new pipelines, an ``LLM`` task with an ``EntityLookup`` in its
    ``tools`` (and ``answer_from`` to answer with a record's id) does the same
    job and more.
    """

    category = TaskCategory.TIDY_TEXT
    example = """\
genus_canonicaliser:
  type: collectra.LLMCanonicaliser
  model: claude-sonnet-5-5
  input: genus
  output: genus_canonical
  entities: genera.txt
  count: 5
"""

    entities: list[str] | Path = Field(
        default_factory=list,
        description="The known values to choose from: a list, names separated "
        "by commas, or a text file with one per line.",
    )
    count: int = Field(
        default=5,
        description="How many of a file's values, those closest to the text, "
        "to offer the model.",
    )

    def __init__(self, name: str, model: str, **kwargs):
        super().__init__(name, model, **kwargs)
        self._index: BM25Index | None = None

    @field_validator("entities", mode="before")
    @classmethod
    def _a_list_or_a_file(cls, value: Any) -> Any:
        """A list stays a list. Text is a file if it is one, or looks like one
        (it has a suffix), and otherwise names separated by commas."""
        if isinstance(value, (list, tuple)):
            return [str(entity) for entity in value]
        path = Path(value)
        if path.exists() or path.suffix:
            return path
        return str(value).split(",")

    def _entity_index(self) -> BM25Index:
        """The entity file's index, built the first time it is needed."""
        if self._index is None:
            with open(self.entities, "r") as f:
                names = [line.strip() for line in f if line.strip()]
            self._index = BM25Index([str(i) for i in range(len(names))], names)
        return self._index

    def retrieve_entities(self, query_data: str) -> dict[str, list[str]]:
        """The best-matching entities, best first, each with its line numbers."""
        entities: dict[str, list[str]] = {}
        for document, _ in self._entity_index().search(query_data, k=self.count):
            entities.setdefault(document.page_content, []).append(document.id)
        return entities

    def run(self, *args: Text) -> Text:
        """Canonicalize the input text against known entities.

        Args:
            text (str): Input text to canonicalize.

        Returns:
            str: Canonicalized text if a match is found, otherwise original text.
        """
        prompt, pattern = self.pre_run()

        entity_stem = re.sub("_.*", "", self.name)
        task_inputs = list(args)
        query_data: str = ", ".join(
            [
                str(task_input.data)
                for task_input in task_inputs
                if entity_stem in task_input.name
            ]
        )
        entities = ""

        if isinstance(self.entities, Path):
            entities_dict = self.retrieve_entities(query_data)
            entities = ", ".join(list(entities_dict.keys()))
        else:
            entities = ", ".join(self.entities)

        messages = self.replace_inputs(pattern, prompt, *args, entities=entities)

        self.messages.append(messages)

        self.check_inputs(*args)

        response = self.invoke()

        return self.text_output(response)
