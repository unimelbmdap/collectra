"""Task cards: what a task does, takes, makes and needs, as plain data.

A card is built from the task class alone: its docstring, its ``category``,
``requires`` and ``example``, the artefact types of its ``run`` method and the
JSON Schema of its settings. It is what the builder MCP server and
``collectra tasks`` show, so that a task can be chosen and written correctly.
"""

from __future__ import annotations

import inspect
from typing import Any, Union, get_args, get_origin, get_type_hints

from pydantic import BaseModel, ConfigDict, create_model
from pydantic.json_schema import GenerateJsonSchema

from collectra import registry
from collectra.cli import split_docstring
from collectra.tasks.metadata import Requirement, TaskCategory

__all__ = [
    "ResourceCard",
    "ResourceSummary",
    "TaskCard",
    "TaskSummary",
    "resource_card",
    "resource_summaries",
    "run_types",
    "setting_type",
    "task_card",
    "task_summary",
]

# Fields of every task that are not settings a pipeline file gives it.
NOT_SETTINGS = {"name", "pipeline", "context"}


class TaskSummary(BaseModel):
    """The short form of a card, for a list of tasks."""

    type: str
    summary: str
    category: TaskCategory
    requires: list[Requirement]


class TaskCard(TaskSummary):
    """Everything said about a kind of task.

    Attributes:
        type: What a pipeline file writes as the task's ``type``.
        summary: What the task does, in one line.
        details: The rest of its docstring: when to use it, how its
            outputs are named.
        category: The kind of job it does.
        requires: What it needs before it can run.
        inputs: The artefact types it takes.
        takes_many: Whether an input may be written ``name+``, to give the task
            all of that input's artefacts at once.
        outputs: The artefact types it makes.
        settings: The JSON Schema of its settings.
        example: A minimal pipeline entry for it, in YAML.
        package: The installed package it comes from.
    """

    details: str
    inputs: list[str]
    takes_many: bool
    outputs: list[str]
    settings: dict[str, Any]
    example: str
    package: str


class _LenientSchema(GenerateJsonSchema):
    """Leaves a setting's type open where it has no JSON Schema (a loaded model)."""

    def handle_invalid_for_json_schema(self, schema, error_info):
        return {}


def _type_name(task_class: type) -> str:
    """The registered type of a task class, or its import path if it has none."""
    value = f"{task_class.__module__}:{task_class.__qualname__}"
    for name, entry in registry.task_entries().items():
        if entry.value == value:
            return name
    return f"{task_class.__module__}.{task_class.__qualname__}"


def _artefact_types(hint: Any) -> list[type]:
    """The artefact classes in a type hint, without lists or None."""
    if get_origin(hint) is list:
        return _artefact_types(get_args(hint)[0])
    if get_origin(hint) is Union or type(hint).__name__ == "UnionType":
        return [cls for arg in get_args(hint) for cls in _artefact_types(arg)]
    if hint is type(None):
        return []
    return [hint]


def run_types(task_class: type) -> tuple[list[type], list[type]]:
    """The artefact classes a task's ``run`` takes (its positional arguments)
    and makes, each once."""
    hints = get_type_hints(task_class.run)
    positional = (
        inspect.Parameter.VAR_POSITIONAL,
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    inputs = [
        cls
        for parameter in inspect.signature(task_class.run).parameters.values()
        if parameter.kind in positional and parameter.name in hints
        for cls in _artefact_types(hints[parameter.name])
    ]
    outputs = _artefact_types(hints.get("return", type(None)))
    return list(dict.fromkeys(inputs)), list(dict.fromkeys(outputs))


def _run_types(task_class: type) -> tuple[list[str], list[str]]:
    """The names of the artefact types ``run`` takes and makes."""
    inputs, outputs = run_types(task_class)
    return [cls.__name__ for cls in inputs], [cls.__name__ for cls in outputs]


def _declared_at(task_class: type, name: str) -> int:
    """How far up the class's ancestry the setting ``name`` was first declared:
    0 for the class itself."""
    return max(
        index
        for index, cls in enumerate(task_class.__mro__)
        if name in getattr(cls, "__pydantic_fields__", {})
    )


def _settings_schema(task_class: type) -> dict[str, Any]:
    """The JSON Schema of the settings a pipeline file can give the task."""
    settings = [
        (name, field)
        for name, field in task_class.model_fields.items()
        if name not in NOT_SETTINGS and not field.exclude
    ]
    # The task's own settings first, then its parents', those every task has last.
    settings.sort(key=lambda setting: _declared_at(task_class, setting[0]))
    fields = {name: (field.annotation, field) for name, field in settings}
    settings = create_model(
        f"{task_class.__name__}Settings",
        __config__=ConfigDict(arbitrary_types_allowed=True),
        **fields,
    )
    schema = settings.model_json_schema(schema_generator=_LenientSchema)
    schema.pop("title", None)
    return schema


def setting_type(schema: dict[str, Any]) -> str:
    """A setting's type in a word or two, from its JSON Schema."""
    if "anyOf" in schema:
        kinds = [setting_type(option) for option in schema["anyOf"]]
        return " or ".join(dict.fromkeys(kinds))
    if schema.get("format") == "path":
        return "path"
    kind = schema.get("type", "any")
    if kind == "array":
        return f"list of {setting_type(schema.get('items', {}))}"
    return {"null": "none", "object": "mapping"}.get(kind, kind)


def _task_class(task: str | type) -> type:
    return registry.load_task(task) if isinstance(task, str) else task


def _docstring(task_class: type) -> tuple[str, str]:
    """The summary and details of the class's own docstring, not an inherited one,
    which would describe another class."""
    doc = task_class.__dict__.get("__doc__")
    summary, details = split_docstring(inspect.cleandoc(doc) if doc else None)
    return summary or "", details or ""


def task_summary(task: str | type) -> TaskSummary:
    """The short card of a task, given by its registered type or its class."""
    task_class = _task_class(task)
    return TaskSummary(
        type=task if isinstance(task, str) else _type_name(task_class),
        summary=_docstring(task_class)[0],
        category=task_class.category,
        requires=list(task_class.requires),
    )


def task_card(task: str | type) -> TaskCard:
    """The full card of a task, given by its registered type or its class."""
    task_class = _task_class(task)
    short = task_summary(task)
    inputs, outputs = _run_types(task_class)
    entries = registry.task_entries()
    return TaskCard(
        **short.model_dump(),
        details=_docstring(task_class)[1],
        inputs=inputs,
        takes_many=task_class.accepts_many,
        outputs=outputs,
        settings=_settings_schema(task_class),
        example=task_class.example,
        package=registry.task_package(short.type) if short.type in entries else "",
    )


class ResourceSummary(BaseModel):
    """The short form of a resource's card, for a list of resources."""

    type: str
    summary: str


class ResourceCard(ResourceSummary):
    """Everything said about a kind of resource, such as a lookup.

    Attributes:
        type: What a pipeline file writes as the resource's ``type``.
        summary: What it is for, in one line.
        details: The rest of its docstring.
        settings: The JSON Schema of its settings.
        example: A minimal pipeline entry for it, in YAML.
        package: The installed package it comes from.
    """

    details: str
    settings: dict[str, Any]
    example: str
    package: str


def resource_summaries() -> list[ResourceSummary]:
    """The short card of every installed resource, in name order."""
    return [
        ResourceSummary(type=name, summary=_docstring(registry.load_resource(name))[0])
        for name in registry.resource_entries()
    ]


def resource_card(name: str) -> ResourceCard:
    """The full card of the resource registered as ``name``."""
    resource_class = registry.load_resource(name)
    summary, details = _docstring(resource_class)
    return ResourceCard(
        type=name,
        summary=summary,
        details=details,
        settings=_settings_schema(resource_class),
        example=resource_class.example,
        package=registry.resource_package(name),
    )
