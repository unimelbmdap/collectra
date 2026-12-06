"""The tasks and resources installed with Collectra or with other packages.

A package makes its tasks known with entry points in its ``pyproject.toml``::

    [project.entry-points."collectra.tasks"]
    "mypackage.MyTask" = "mypackage.tasks:MyTask"

The entry point's name is what a pipeline file writes as the task's ``type``,
and its value is where the class is. Collectra registers its own tasks the same
way, so tasks from every package are listed and loaded alike. Listing reads
only the packages' metadata: no task module is imported until one is loaded.
"""

from __future__ import annotations

import re
from importlib.metadata import EntryPoint, entry_points

__all__ = [
    "RESOURCE_GROUP",
    "TASK_GROUP",
    "TaskUnavailable",
    "UnknownTask",
    "load_resource",
    "load_task",
    "resolve_task",
    "resource_entries",
    "task_entries",
    "task_package",
]

TASK_GROUP = "collectra.tasks"
RESOURCE_GROUP = "collectra.resources"


class UnknownTask(KeyError):
    """No installed package registers a task (or resource) by that name."""

    def __str__(self) -> str:
        return str(self.args[0])


class TaskUnavailable(ImportError):
    """A task is registered, but its code cannot be imported here."""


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
    if name in entries:
        return name
    matches = [full for full in entries if full.rpartition(".")[2] == name]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise UnknownTask(
            f"More than one task is called {name!r}: {', '.join(matches)}. "
            "Give the full name."
        )
    raise UnknownTask(f"No task called {name!r} is installed.")


def task_package(name: str) -> str:
    """The name of the installed package that registers the task ``name``.

    Empty for an entry point that belongs to no installed package.
    """
    entry = task_entries().get(name)
    if entry is None:
        raise UnknownTask(f"No task called {name!r} is installed.")
    if entry.dist is None:
        return ""
    return re.sub(r"[-_.]+", "-", entry.dist.name).lower()
