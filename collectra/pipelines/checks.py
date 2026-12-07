"""Checking a pipeline definition: what is wrong with it, in plain words,
before anything runs.

Each problem is about one entry and is an *error* (the pipeline will not run
as it is) or a *warning* (it may run, but probably not as meant). Problems
that are an entry's alone, such as a setting with a wrong value, are found by
``entry_problems``; an edit that leaves such an error is refused. The rest,
such as an input nothing makes, depend on the whole pipeline and are found by
``validate``, which a pipeline being built may have for a while.
"""

from __future__ import annotations

import difflib
import os
import warnings
from typing import Any, Literal

import networkx as nx
from pydantic import BaseModel, ValidationError

from collectra.pipelines.definition import (
    WIRING,
    DefinitionError,
    EntryKind,
    PipelineDefinition,
    load_type,
)
from collectra.tasks.base import split_input
from collectra.tasks.metadata import RequirementKind
from collectra.utils import change_dir

__all__ = ["Problem", "entry_problems", "validate"]

# The environment variable that holds each provider's API key. A provider not
# here, such as ollama, runs locally or is set up some other way.
API_KEYS = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "google": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    "google-gla": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    "mistral": ("MISTRAL_API_KEY",),
    "xai": ("XAI_API_KEY",),
    "groq": ("GROQ_API_KEY",),
}


# The checks, by what they look at:
#   type      an entry's type cannot be loaded
#   value     an entry cannot be built from its settings
#   setting   a setting the task does not know, or knows by an old name
#   model     a trained model the task needs is not there yet
#   resource  a tool or lookup a task names is not a working resource
#   api_key   a language model's provider, or its API key
#   wiring    inputs and outputs: what makes what, and the names used
#   types     an input of a kind of artefact its task cannot take
#   loop      tasks that each need what the next makes
Check = Literal[
    "type",
    "value",
    "setting",
    "model",
    "resource",
    "api_key",
    "wiring",
    "types",
    "loop",
]


class Problem(BaseModel):
    """Something wrong with a pipeline.

    Attributes:
        severity: ``error`` if the pipeline will not run as it is,
            ``warning`` if it may run but probably not as meant.
        entry: The entry it is about.
        message: What is wrong and, where it can, what to do, in plain words.
        check: Which check found it (see ``Check``), so problems of one kind
            can be told apart without reading the message.
    """

    severity: Literal["error", "warning"]
    entry: str
    message: str
    check: Check


def _error(check: Check, entry: str, message: str) -> Problem:
    return Problem(severity="error", entry=entry, message=message, check=check)


def _warning(check: Check, entry: str, message: str) -> Problem:
    return Problem(severity="warning", entry=entry, message=message, check=check)


def _why(error: Exception) -> str:
    """An error raised while building an entry, in a sentence."""
    if isinstance(error, ValidationError):
        reasons = []
        for detail in error.errors():
            where = ".".join(str(part) for part in detail["loc"])
            message = detail["msg"].removeprefix("Value error, ")
            reasons.append(f"{where}: {message}" if where else message)
        return "; ".join(reasons)
    return str(error)


def _build(definition: PipelineDefinition, name: str) -> tuple[Any, Any, list]:
    """The class of the task or resource ``name`` and the object built from it
    as the pipeline would build it (each None if it cannot be), and the
    problems found doing so."""
    try:
        cls = load_type(definition.entry(name)["type"])
    except DefinitionError as error:
        return None, None, [_error("type", name, str(error))]
    settings = definition.resolved(name)
    try:
        with change_dir(definition.folder), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return cls, cls(name, **settings), []
    except Exception as error:  # a task may raise anything it likes
        return cls, None, [_error("value", name, f"{name}: {_why(error)}")]


def _setting_problems(definition: PipelineDefinition, name: str, cls: type) -> list:
    """A task's settings it does not know, and those it knows by an old name."""
    known = set(cls.model_fields) | set(WIRING)
    known |= set(getattr(cls, "SETTING_ALIASES", {}))
    renamed = getattr(cls, "RENAMED_SETTINGS", {})
    problems = []
    type_name = definition.entry(name)["type"]
    for key in definition.entry(name):
        if key in renamed:
            problems.append(
                _warning(
                    "setting",
                    name,
                    f"{key!r} is an old name for {renamed[key]!r}: use "
                    f"{renamed[key]!r} instead",
                )
            )
        elif key not in known:
            problems.append(
                _warning(
                    "setting",
                    name,
                    f"{key!r} is not a setting of {type_name}, so it is ignored. "
                    "See the task's card for the settings it has.",
                )
            )
    return problems


def _model_problems(definition: PipelineDefinition, name: str, cls: type) -> list:
    """A task that needs a trained model and has none, or whose file is missing."""
    needs = [
        requirement
        for requirement in getattr(cls, "requires", ())
        if requirement.kind == RequirementKind.TRAINED_MODEL
    ]
    if not needs:
        return []
    model = definition.resolved(name).get("model")
    if not model:
        return [
            _warning(
                "model", name, f"{name} has no trained model yet: {needs[0].detail}."
            )
        ]
    path = (definition.folder / str(model)).expanduser()
    if isinstance(model, str) and path.suffix and not path.exists():
        return [
            _warning(
                "model",
                name,
                f"{name}'s model file {model} is not there. Train the model, or "
                "give the path of the file it was saved to.",
            )
        ]
    return []


def entry_problems(definition: PipelineDefinition, name: str) -> list[Problem]:
    """The problems of the entry ``name`` on its own: its type, its settings
    and, for a task, its trained model."""
    return _check_entry(definition, name)[1]


def _check_entry(definition: PipelineDefinition, name: str) -> tuple[Any, list]:
    """The entry ``name`` built, or None, and its problems on its own."""
    kind = definition.kind(name)
    if kind not in (EntryKind.TASK, EntryKind.RESOURCE):
        return None, []
    cls, built, problems = _build(definition, name)
    if kind == EntryKind.TASK and cls is not None:
        problems += _setting_problems(definition, name, cls)
        if built is not None:
            problems += _model_problems(definition, name, cls)
    return built, problems


class _Graph:
    """What the pipeline's tasks take and make, read from the file alone."""

    def __init__(self, definition: PipelineDefinition):
        self.definition = definition
        self.makers: dict[str, list[str]] = {}
        for task in definition.tasks():
            for output in definition.outputs(task):
                self.makers.setdefault(output, []).append(task)
        for artefact in definition.artefacts():
            self.makers.setdefault(artefact, []).append(artefact)
        self.classes: dict[str, type | None] = {}
        for task in definition.tasks():
            try:
                self.classes[task] = load_type(definition.entry(task)["type"])
            except DefinitionError:
                self.classes[task] = None

    def input_names(self, task: str) -> list[str]:
        return [split_input(spec)[0] for spec in self.definition.inputs(task)]

    def types_of(self, artefact: str, seen: frozenset = frozenset()) -> list[type]:
        """The classes the artefact ``artefact`` may be, or [] if unknown. A
        link may be whatever its task was given."""
        from collectra.cards import run_types
        from collectra.types.links import Link

        makers = self.makers.get(artefact, [])
        if len(makers) != 1 or artefact in seen:
            return []
        maker = makers[0]
        if maker in self.definition.artefacts():
            # An artefact entry's type loads, or it would count as a task.
            return [load_type(self.definition.entry(maker)["type"])]
        cls = self.classes.get(maker)
        if cls is None:
            return []
        made = run_types(cls)[1]
        if Link not in made:
            return made
        given = [
            found
            for name in self.input_names(maker)
            for found in self.types_of(name, seen | {artefact})
        ]
        return [*[t for t in made if t is not Link], *given] if given else []


def _wiring_problems(definition: PipelineDefinition, graph: _Graph) -> list[Problem]:
    problems = []
    names = set(graph.makers)
    for task in definition.tasks():
        names.update(graph.input_names(task))
    unmade = [
        name
        for task in definition.tasks()
        for name in graph.input_names(task)
        if name not in graph.makers
    ]
    root = unmade[0] if unmade else None
    for task in definition.tasks():
        if task in names:
            problems.append(
                _error(
                    "wiring",
                    task,
                    f"{task!r} is the name of a task and of an artefact: give one "
                    "of them another name",
                )
            )
        for spec in definition.inputs(task):
            name, many = split_input(spec)
            if name not in graph.makers and name != root:
                message = f"Nothing makes {name!r}, which {task} takes."
                close = difflib.get_close_matches(name, sorted(graph.makers), n=1)
                if close:
                    message += f" Did you mean {close[0]!r}?"
                problems.append(_warning("wiring", task, message))
            cls = graph.classes.get(task)
            if many and cls is not None and not cls.accepts_many:
                problems.append(
                    _error(
                        "wiring",
                        task,
                        f"{task} cannot take all of {name!r} at once: remove the "
                        f"'+' to run it once for each {name}",
                    )
                )
            problems += _type_problems(graph, task, name)
        for output in definition.outputs(task):
            makers = graph.makers[output]
            if len(makers) > 1 and makers[0] != task:
                problems.append(
                    _error(
                        "wiring",
                        task,
                        f"{output!r} is made by both {makers[0]} and {task}: give "
                        "one of them another name",
                    )
                )
    return problems


def _type_problems(graph: _Graph, task: str, name: str) -> list[Problem]:
    from collectra.cards import run_types

    cls = graph.classes.get(task)
    given = graph.types_of(name)
    if cls is None or not given:
        return []
    takes = run_types(cls)[0]
    if not takes or any(issubclass(g, t) for g in given for t in takes):
        return []
    return [
        _error(
            "types",
            task,
            f"{task} takes {' or '.join(t.__name__ for t in takes)}, but "
            f"{name!r} is {' or '.join(g.__name__ for g in given)}",
        )
    ]


def _loop_problems(definition: PipelineDefinition, graph: _Graph) -> list[Problem]:
    edges = nx.DiGraph()
    for task in definition.tasks():
        for name in graph.input_names(task):
            for maker in graph.makers.get(name, []):
                edges.add_edge(maker, task)
    try:
        cycle = nx.find_cycle(edges)
    except nx.NetworkXNoCycle:
        return []
    tasks = [edge[0] for edge in cycle]
    order = definition.names()
    first = min(tasks, key=order.index)
    path = " → ".join([*tasks, tasks[0]])
    return [
        _error(
            "loop",
            first,
            f"These tasks make a loop, each needing what the next makes: {path}",
        )
    ]


def _stored_names(pipeline: str) -> set[str]:
    from collectra.pipelines.env import EnvError, PipelineEnv

    try:
        return {entry.name for entry in PipelineEnv(pipeline).entries()}
    except EnvError:
        return set()


def _key_problems(definition: PipelineDefinition, task: str, built: Any) -> list:
    """An LLM task whose model's provider cannot be told, or has no API key."""
    from collectra.tasks.llms import LLM, LLMSetupError, model_id

    if not isinstance(built, LLM) or not isinstance(built.model, str):
        return []
    try:
        provider = model_id(built.model).split(":", 1)[0]
    except LLMSetupError as error:
        return [_error("api_key", task, str(error))]
    keys = API_KEYS.get(provider)
    if not keys:
        return []
    available = set(os.environ) | _stored_names(definition.name)
    if any(key in available for key in keys):
        return []
    return [
        _warning(
            "api_key",
            task,
            f"{task} uses {built.model}, which needs {keys[0]}. Store it with "
            f"the pipeline's `env set {keys[0]}` command, or set it in the "
            "environment.",
        )
    ]


def validate(definition: PipelineDefinition) -> list[Problem]:
    """Everything wrong with the pipeline, in the order of the file."""
    problems: list[Problem] = []
    built: dict[str, Any] = {}
    for name in definition.names():
        built[name], found = _check_entry(definition, name)
        problems += found
    resources = {
        name: built[name]
        for name in definition.resources()
        if built.get(name) is not None
    }
    broken = set(definition.resources()) - set(resources)
    for task in definition.tasks():
        if built.get(task) is None:
            continue
        if not broken & _named_by(definition, task):
            try:
                built[task].validate_resources(resources)
            except ValueError as error:
                problems.append(_error("resource", task, str(error)))
        problems += _key_problems(definition, task, built[task])
    graph = _Graph(definition)
    problems += _wiring_problems(definition, graph)
    problems += _loop_problems(definition, graph)
    order = {name: index for index, name in enumerate(definition.names())}
    return sorted(problems, key=lambda p: order.get(p.entry, len(order)))


def _named_by(definition: PipelineDefinition, task: str) -> set[str]:
    """The entries a task's settings name."""
    names = set()
    for key, value in definition.entry(task).items():
        if key in WIRING:
            continue
        values = value if isinstance(value, list) else [value]
        names.update(item for item in values if isinstance(item, str))
    return names
