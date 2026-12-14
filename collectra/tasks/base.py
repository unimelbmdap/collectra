"""Base task class for Collectra workflows.

This module defines the fundamental task interface used throughout the Collectra system.
It provides the base classes that all tasks must inherit from and implements the core task execution lifecycle.

Classes:
    Task: Base class for all workflow tasks
"""

__all__ = ["MANY", "Many", "Task", "TaskNode", "flatten_entry", "split_input"]

import inspect
import sys
import re
from itertools import product
from pathlib import Path
from typing import Annotated, Any, ClassVar, Generic, Literal

from cappa import Arg
from pydantic import BaseModel, ConfigDict, Field, model_validator

from collectra.commons import (
    EntityMixin,
    LenientAttributes,
    Node,
    NodeStatus,
    T,
    TaskContext,
)
from collectra.cli import command, split_docstring
from collectra.tasks.metadata import Requirement, TaskCategory

MANY = "+"
"""Written after an input's name (``genus+``), it gives the task all the
artefacts of that input at once, as one ``Many``, rather than one at a time."""


def split_input(spec: str) -> tuple[str, bool]:
    """An input as written in a pipeline file: its name, and whether it is many."""
    spec = spec.strip()
    if spec.endswith(MANY):
        return spec[: -len(MANY)].strip(), True
    return spec, False


class Many(list):
    """All the artefacts of one many input (``name+``), given to a task as one
    argument. It is a list that knows the input's name, even when empty."""

    def __init__(self, name: str, items=()):
        super().__init__(items)
        self.name = name

    def __repr__(self) -> str:
        return f"Many({self.name!r}, {list(self)!r})"


def flatten_entry(entry: list) -> list:
    """The artefacts of an entry, with those of each ``Many`` in place."""
    return [
        item
        for argument in entry
        for item in (argument if isinstance(argument, Many) else [argument])
    ]


class Task(LenientAttributes, EntityMixin, BaseModel, Generic[T]):
    """Abstract base class for all tasks in Collectra workflows.

    Defines the common interface and behavior that all tasks must implement.

    Attributes:
        name (str): Unique identifier for the task within the workflow.
        input (list[str]): List of input parameter names.
        output (list[str]): List of output names.
        context (TaskContext): Runtime context for task execution.
        fusion (bool): Opt-in feature fusion for task types that support it.
        description (str): What the task does, shown by --help. Defaults to
            the first line of the task class's docstring.
    """

    model_config = ConfigDict(
        extra="allow",
        validate_assignment=True,
        arbitrary_types_allowed=True,
        protected_namespaces=(),
    )

    # Whether ``run`` can take a ``Many`` (an input written ``name+``).
    accepts_many: ClassVar[bool] = False

    # What the task's card says about it (see ``collectra.cards``): the kind of
    # job it does, what it needs before it can run, and a minimal pipeline
    # entry for it, in YAML. Each task class sets its own.
    category: ClassVar[TaskCategory] = TaskCategory.OTHER
    requires: ClassVar[tuple[Requirement, ...]] = ()
    example: ClassVar[str] = ""

    name: str
    collective: bool = Field(
        default=False,
        description="Run once on every input artefact of a page together, "
        "rather than once for each.",
    )
    fusion: bool = Field(
        default=False,
        description="For a multi-view image (several RGB views stacked as "
        "channels), combine the views after each is looked at, for task types "
        "that support it.",
    )
    platforms: list[Literal["linux", "darwin", "win32"]] = Field(
        default_factory=list,
        description="Operating systems on which this task runs: linux, darwin "
        "(macOS), or win32. Empty allows every platform. Skipped tasks do not "
        "save empty outputs, so they can run on a supported machine later.",
    )
    batch_size: int = Field(
        default=1,
        ge=1,
        description="How many inputs to work on at once, across pages, when "
        "the pipeline runs on many files. 1 works on one at a time.",
    )
    description: str = Field(
        default="",
        description="What the task does, in a sentence, shown in --help and "
        "the GUI. Empty uses the first line of the task type's description.",
    )
    # Runtime wiring, set by the pipeline: neither validated, printed nor dumped.
    pipeline: Any = Field(default=None, exclude=True, repr=False)
    context: TaskContext = Field(default_factory=TaskContext, exclude=True, repr=False)

    def __init__(self, name: str, **kwargs) -> None:
        super().__init__(name=name, **kwargs)

    @model_validator(mode="after")
    def _describe_from_docstring(self) -> "Task":
        if not self.description:
            # Set directly: assigning would validate the model again.
            object.__setattr__(self, "description", self.docstring_description())
        return self

    @classmethod
    def docstring_description(cls) -> str:
        """The summary of the class's docstring, or of its nearest parent's."""
        return split_docstring(inspect.getdoc(cls))[0]

    def attributes_to_ignore(self) -> set:
        ignore = super().attributes_to_ignore() | {"pipeline", "context"}
        if self.description == self.docstring_description():
            ignore.add("description")  # derived, so not worth saving
        return ignore

    def skip_reason(self) -> str:
        """Why the pipeline should skip this task on this computer, if anything."""
        if self.platforms and sys.platform not in self.platforms:
            return f"configured for {', '.join(self.platforms)}; this computer is {sys.platform}"
        return ""

    def validate_resources(self, resources: dict[str, Any]) -> None:
        """Check that the pipeline resources this task refers to exist.

        Called when the pipeline connects. Tasks that name resources override
        this to raise a clear error early rather than fail on the first file.
        """

    # Tasks are stateful, long-lived objects held by graph nodes: compare by identity.
    def __eq__(self, other: object) -> bool:
        return self is other

    __hash__ = object.__hash__

    @property
    def input_specs(self) -> list[str]:
        """The inputs as written in the pipeline file, marks included."""
        if not hasattr(self, "input"):
            return []
        return [self.input] if isinstance(self.input, str) else list(self.input)

    @property
    def input_names(self) -> list[str]:
        """The names of the input artefact nodes, without marks."""
        return [split_input(spec)[0] for spec in self.input_specs]

    @property
    def many_inputs(self) -> set[str]:
        """The inputs written ``name+``, which the task takes all at once."""
        return {name for name, many in map(split_input, self.input_specs) if many}

    @property
    def input_dict(self) -> dict[str, list]:
        return {name: [] for name in self.input_names}

    def prepare_inputs(self, parents: list) -> list:
        """The arguments of each ``run`` call, from the input nodes ``parents``.

        The task runs once for each combination of the artefacts of its inputs
        that belong together (an artefact made from another goes with it). A
        many input (``name+``) adds one ``Many`` to each call, with those of its
        artefacts that belong with the rest of the call, or none.
        """
        input_dict = self.input_dict
        for parent in parents:
            if parent.name in input_dict:
                input_dict[parent.name].extend(parent.items.values())

        if self.collective:
            collective_entries = [
                item for values in input_dict.values() for item in values
            ]
            return [collective_entries] if collective_entries else []

        many = self.many_inputs
        # Inputs that are empty (READY but no items) are left out of the calls.
        single = {k: v for k, v in input_dict.items() if v and k not in many}
        if not single and not any(input_dict[k] for k in many):
            return []

        entries = []
        for combination in product(*single.values()):
            chosen = dict(zip(single, combination))
            if not all(self._belongs(item, chosen) for item in combination):
                continue
            entries.append(
                [
                    (
                        Many(k, [i for i in input_dict[k] if self._belongs(i, chosen)])
                        if k in many
                        else chosen[k]
                    )
                    for k in input_dict
                    if k in many or k in chosen
                ]
            )
        return entries

    @staticmethod
    def _belongs(item, chosen: dict) -> bool:
        """Whether ``item`` was made from no other artefact of the call than
        those ``chosen`` for it (input name to artefact)."""
        for parent_id in item.parents:
            parent_key = re.sub("-.*", "", parent_id)
            if parent_key in chosen and chosen[parent_key].id != parent_id:
                return False
        return True

    def run(self, *args) -> T | None:
        """Run the task execution logic.

        This method contains the core task execution logic and must be
        implemented by all subclasses.

        """
        raise NotImplementedError("Subclasses must implement this method.")

    def prefetch(self, entries: list[list]) -> None:
        """Optionally compute results for many input entries in one batch.

        The pipeline calls this with the entries of several files (each entry is
        the list of artefacts a later ``run`` call will receive) when
        ``batch_size`` is above 1. Tasks that can batch their work override this
        to cache results for ``run`` to reuse; the default does nothing.
        """

    def clear_prefetch(self) -> None:
        """Discard anything cached by ``prefetch``."""

    def files_per_batch(self, batch_api: bool = False) -> int:
        """How many files the pipeline gathers for one ``prefetch``.

        ``batch_api`` says the run asked for providers' batch APIs; tasks that
        can use one take more files at a time then.
        """
        return self.batch_size

    def get_output_name(self) -> str:
        name = (
            f"{self.get_name()}_output"
            if not hasattr(self, "output")
            else self.output[0] if isinstance(self.output, list) else self.output
        )
        return name

    def __call__(self, *args) -> T | None:
        """Run the task with the provided arguments.

        Args:
            **kwargs: Keyword arguments for task execution.

        Returns:

        """
        return self.run(*args)

    @command(name="run")
    def cli_run(
        self,
        inputs: list[str],
        output: Path | None = None,
        verbose: bool = False,
        usage: bool = False,
        render: bool = False,
        force: Annotated[
            bool,
            Arg(
                help="Rerun tasks whose outputs already exist, replacing those outputs. By default such tasks are skipped."
            ),
        ] = False,
        batch_size: Annotated[
            int | None,
            Arg(
                help="Inputs to send to the model at once, for tasks that can batch their work. Omit to keep the task's own setting."
            ),
        ] = None,
    ) -> None:
        """Run this task for the supplied input files."""
        self._run_from_cli(
            inputs,
            batch_size=batch_size,
            output=output,
            verbose=verbose,
            usage=usage,
            render=render,
            force=force,
        )

    def _run_from_cli(
        self, inputs: list[str], batch_size: int | None = None, **options
    ) -> None:
        """Run this task alone through its pipeline, with the run ``options``."""
        if batch_size is not None:
            if batch_size < 1:
                raise ValueError("--batch-size must be at least 1")
            self.batch_size = batch_size
        if self.pipeline is None:
            raise RuntimeError(f"Task {self.name!r} is not attached to a pipeline")
        self.pipeline.cli_run(inputs, task=self.name, single=True, **options)


class TaskNode(Node):

    task: Task

    def get_task(self) -> Task:
        return self.task
