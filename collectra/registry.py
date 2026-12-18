"""The tasks and resources installed with Collectra or with other packages.

A package makes its tasks known with entry points in its ``pyproject.toml``::

    [project.entry-points."collectra.tasks"]
    "mypackage.MyTask" = "mypackage.tasks:MyTask"

The entry point's name is what a pipeline file writes as the task's ``type``,
and its value is where the class is. Collectra registers its own tasks the same
way, so tasks from every package are listed and loaded alike. Listing reads
only the packages' metadata: no task module is imported until one is loaded.

Recipes (small, complete, commented pipelines that show how tasks are used
together) are found the same way. The entry point names a module whose folder
holds one folder per recipe, each with a ``pipeline.yaml`` and a
``recipe.yaml``::

    [project.entry-points."collectra.examples"]
    "mypackage" = "mypackage.examples"
"""

from __future__ import annotations

import re
import warnings
from importlib.metadata import EntryPoint, entry_points
from importlib.resources import files
from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

__all__ = [
    "EXAMPLE_GROUP",
    "Example",
    "ExampleError",
    "RESOURCE_GROUP",
    "TASK_GROUP",
    "MOVED_TASKS",
    "TaskNotInstalled",
    "TaskUnavailable",
    "UnknownExample",
    "UnknownTask",
    "example",
    "examples",
    "load_resource",
    "load_task",
    "not_installed",
    "resolve_task",
    "resource_entries",
    "resource_package",
    "task_entries",
    "task_package",
]

TASK_GROUP = "collectra.tasks"
RESOURCE_GROUP = "collectra.resources"
EXAMPLE_GROUP = "collectra.examples"
RECIPE_FILE = "recipe.yaml"

# Tasks that moved out of Collectra, by the name a pipeline file may still give.
MOVED_TASKS = {
    "collectra.ObjectDetectorYOLO": "collectra_yolo.ObjectDetectorYOLO",
    "collectra.ObjectDetectionYOLO": "collectra_yolo.ObjectDetectorYOLO",
    "collectra.ImageClassifierYOLO": "collectra_yolo.ImageClassifierYOLO",
    "collectra.ImageSegmenterYOLO": "collectra_yolo.ImageSegmenterYOLO",
    "collectra.ImageSegmentationYOLO": "collectra_yolo.ImageSegmenterYOLO",
}

# How to install each package that tasks moved to.
PACKAGE_INSTALLS = {
    "collectra_yolo": 'pip install "collectra_yolo @ '
    'git+https://github.com/unimelbmdap/collectra_yolo.git"',
}


class UnknownTask(KeyError):
    """No installed package registers a task (or resource) by that name."""

    def __str__(self) -> str:
        return str(self.args[0])


class TaskUnavailable(ImportError):
    """A task is registered, but its code cannot be imported here."""


class TaskNotInstalled(ImportError):
    """A task is in a package that is not installed, such as collectra_yolo."""


def not_installed(type_name: str) -> TaskNotInstalled | None:
    """The error for a task whose package is not installed, saying how to install it.

    None when the name belongs to no package Collectra knows how to install.
    """
    new_name = MOVED_TASKS.get(type_name, type_name)
    package = new_name.partition(".")[0]
    if package not in PACKAGE_INSTALLS:
        return None
    moved = f"is now {new_name}," if new_name != type_name else "is"
    return TaskNotInstalled(
        f"{type_name} {moved} in the {package} package, which is not installed. "
        f"Install it with: {PACKAGE_INSTALLS[package]}"
    )


def _entry_points(group: str) -> list[EntryPoint]:
    return list(entry_points(group=group))


def _entries(group: str) -> dict[str, EntryPoint]:
    return {
        entry.name: entry
        for entry in sorted(_entry_points(group), key=lambda entry: entry.name)
    }


def task_entries() -> dict[str, EntryPoint]:
    """Every registered task, by the type a pipeline file gives it, in name order."""
    return _entries(TASK_GROUP)


def resource_entries() -> dict[str, EntryPoint]:
    """Every registered resource, by the type a pipeline file gives it."""
    return _entries(RESOURCE_GROUP)


def _load(group: str, name: str, what: str) -> type:
    entry = _entries(group).get(name)
    if entry is None:
        raise UnknownTask(f"No {what} called {name!r} is installed.")
    try:
        return entry.load()
    except ModuleNotFoundError as error:
        raise TaskUnavailable(
            f"The {what} {name!r} cannot be loaded: it needs {error.name!r}, "
            "which is not installed."
        ) from error


def load_task(name: str) -> type:
    """The task class registered as ``name``, imported now."""
    return _load(TASK_GROUP, name, "task")


def load_resource(name: str) -> type:
    """The resource class registered as ``name``, imported now."""
    return _load(RESOURCE_GROUP, name, "resource")


def resolve_task(name: str) -> str:
    """The registered type of a task given by its type or by its class name alone.

    ``LLM`` finds ``collectra.LLM``. A class name that two packages register
    is not enough: the error names both.
    """
    entries = task_entries()
    name = MOVED_TASKS.get(name, name)
    if name in entries:
        return name
    if missing := not_installed(name):
        raise UnknownTask(str(missing))
    matches = [full for full in entries if full.rpartition(".")[2] == name]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise UnknownTask(
            f"More than one task is called {name!r}: {', '.join(matches)}. "
            "Give the full name."
        )
    raise UnknownTask(f"No task called {name!r} is installed.")


def _package(group: str, name: str, what: str) -> str:
    entry = _entries(group).get(name)
    if entry is None:
        raise UnknownTask(f"No {what} called {name!r} is installed.")
    if entry.dist is None:
        return ""
    return re.sub(r"[-_.]+", "-", entry.dist.name).lower()


def task_package(name: str) -> str:
    """The name of the installed package that registers the task ``name``.

    Empty for an entry point that belongs to no installed package.
    """
    return _package(TASK_GROUP, name, "task")


def resource_package(name: str) -> str:
    """The name of the installed package that registers the resource ``name``."""
    return _package(RESOURCE_GROUP, name, "resource")


# --- recipes ------------------------------------------------------------------------


class UnknownExample(KeyError):
    """No installed package ships a recipe by that name."""

    def __str__(self) -> str:
        return str(self.args[0])


class ExampleError(ValueError):
    """A recipe's ``recipe.yaml`` cannot be read."""


class Example(BaseModel):
    """A recipe: a small, complete pipeline that shows how tasks are used
    together, with comments that explain it.

    Attributes:
        name: The recipe's folder name, such as ``find-then-read``.
        package: The name of the entry point that ships it: ``collectra`` for
            Collectra's own.
        folder: The folder holding its ``pipeline.yaml`` and any files the
            pipeline uses, such as a lookup's list.
        title: A few words.
        summary: What the pipeline does, in a sentence or two.
        when_to_use: The kind of request it answers, in a curator's words.
    """

    name: str
    package: str
    folder: Path
    title: str
    summary: str
    when_to_use: str

    @property
    def pipeline_text(self) -> str:
        """The recipe's ``pipeline.yaml``, comments and all."""
        return (self.folder / "pipeline.yaml").read_text(encoding="utf-8")

    def tasks(self) -> list[str]:
        """The types of the tasks the recipe uses, in the order of its file."""
        from collectra.pipelines.definition import PipelineDefinition

        definition = PipelineDefinition.load(self.folder)
        types = [definition.entry(task)["type"] for task in definition.tasks()]
        return list(dict.fromkeys(types))

    def requires(self) -> list:
        """What its tasks need before it can run (``Requirement``): each kind
        of need once (each package to install once), as the first task that
        needs it describes it. A task that is not installed is left out."""
        from collectra.cards import task_summary

        needs: dict = {}
        for task in self.tasks():
            try:
                summary = task_summary(task)
            except (UnknownTask, TaskUnavailable):
                continue  # not installed here: its card cannot say
            for requirement in summary.requires:
                needs.setdefault(requirement.label, requirement)
        return list(needs.values())


def _recipes(entry: EntryPoint) -> list[Example]:
    try:
        root = Path(str(files(entry.value)))
    except ModuleNotFoundError as error:
        warnings.warn(
            f"The recipes of {entry.name!r} cannot be found: {error.name!r} is "
            "not installed.",
            stacklevel=3,
        )
        return []
    found = []
    for folder in sorted(root.iterdir()):
        recipe = folder / RECIPE_FILE
        if not recipe.is_file():
            continue
        try:
            about = yaml.safe_load(recipe.read_text(encoding="utf-8")) or {}
            found.append(
                Example(name=folder.name, package=entry.name, folder=folder, **about)
            )
        except (yaml.YAMLError, TypeError, ValidationError) as error:
            raise ExampleError(f"{recipe} is not a recipe: {error}") from error
    return found


def examples() -> list[Example]:
    """Every installed recipe, in name order (then package order)."""
    found = [
        example for entry in _entry_points(EXAMPLE_GROUP) for example in _recipes(entry)
    ]
    return sorted(found, key=lambda example: (example.name, example.package))


def example(name: str) -> Example:
    """The recipe called ``name``, or ``package/name`` where two packages
    ship a recipe of the same name."""
    package, _, short = name.rpartition("/")
    matches = [
        found
        for found in examples()
        if found.name == short and package in ("", found.package)
    ]
    if len(matches) == 1:
        return matches[0]
    if matches:
        names = ", ".join(f"{found.package}/{found.name}" for found in matches)
        raise UnknownExample(
            f"More than one example is called {name!r}: {names}. Give one of those."
        )
    raise UnknownExample(f"No example called {name!r} is installed.")
