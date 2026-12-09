"""A pipeline file as data that can be read, checked and edited in place.

``PipelineDefinition`` is for building and changing a pipeline, not running it:
nothing is imported to read it, and an edit rewrites only the lines of the
entries it changes, so comments and layout written by hand stay as they were.
Each edit is checked first (a task that could not be built is refused, with
nothing written), recorded in ``pipeline_edits.yaml`` with its reason, and can
be undone.

The file is divided into one block per top-level entry. A block is the
comment lines and blank lines just before its entry (its *lead*) and the
entry's own lines (its *body*); comment lines after the last entry are the
file's *tail*. Joined, the blocks give back the file exactly.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.scalarstring import LiteralScalarString

from collectra import registry
from collectra.tasks.base import split_input

__all__ = ["DefinitionError", "Edit", "EntryKind", "PipelineDefinition", "load_type"]

PIPELINE_FILE = "pipeline.yaml"
EDITS_FILE = "pipeline_edits.yaml"
HISTORY_FOLDER = ".pipeline_history"
# Keys of a task's entry that wire it into the graph rather than set it up.
WIRING = ("type", "input", "output")


class DefinitionError(ValueError):
    """The pipeline file cannot be read, or an edit cannot be made."""


class EntryKind(StrEnum):
    """What a top-level entry of a pipeline file is."""

    PIPELINE = "pipeline"
    TASK = "task"
    RESOURCE = "resource"
    ARTEFACT = "artefact"
    VALUE = "value"


class Edit(BaseModel):
    """One edit to a pipeline file, as it is logged.

    Attributes:
        edit: What was done, such as ``update_task`` or ``undo``.
        entry: The entry it was done to.
        old: The entry before (a name, for a rename).
        new: The entry after (a name, for a rename).
        reason: Why, in the words of whoever asked for it.
        time: When, as an ISO date and time.
    """

    edit: str
    entry: str
    old: Any = None
    new: Any = None
    reason: str = ""
    time: str = ""


def load_type(type_name: str) -> type:
    """The class an entry's ``type`` names: a registered task or resource, or
    any class by its import path. Raises a DefinitionError that says why not."""
    try:
        if type_name in registry.task_entries():
            return registry.load_task(type_name)
        if type_name in registry.resource_entries():
            return registry.load_resource(type_name)
    except registry.TaskUnavailable as error:
        raise DefinitionError(str(error)) from error
    module_name, _, class_name = type_name.rpartition(".")
    if not module_name:
        raise DefinitionError(
            f"There is no task called {type_name!r}. Give its full name, "
            "such as collectra.LLM."
        )
    import importlib

    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        raise DefinitionError(
            f"{type_name!r} cannot be loaded: {error.name} is not installed. "
            "Install the package that provides it."
        ) from error
    try:
        return getattr(module, class_name)
    except AttributeError:
        raise DefinitionError(
            f"There is no task, resource or artefact called {type_name!r}."
        ) from None


def _kind_of(value: Any) -> EntryKind:
    if not isinstance(value, dict) or not isinstance(value.get("type"), str):
        return EntryKind.VALUE
    try:
        cls = load_type(value["type"])
    except DefinitionError:
        return EntryKind.TASK  # a task whose package is missing is still a task
    from collectra.pipelines.base import Pipeline
    from collectra.resources.base import Resource
    from collectra.tasks.base import Task

    if not isinstance(cls, type) or issubclass(cls, Task):
        return EntryKind.TASK
    if issubclass(cls, Pipeline):
        return EntryKind.PIPELINE
    if issubclass(cls, Resource):
        return EntryKind.RESOURCE
    return EntryKind.ARTEFACT


def _blank_or_comment(line: str) -> bool:
    return not line.strip() or line.startswith("#")


@dataclass
class _Block:
    name: str
    lead: str
    body: str


def _split(text: str, names: list[str], starts: list[int]) -> tuple[list[_Block], str]:
    """The file's blocks, one per entry, and its tail."""
    lines = text.splitlines(keepends=True)
    blocks, lead_start = [], 0
    for index, (name, start) in enumerate(zip(names, starts)):
        end = starts[index + 1] if index + 1 < len(starts) else len(lines)
        body_end = end
        while body_end > start + 1 and _blank_or_comment(lines[body_end - 1]):
            body_end -= 1
        blocks.append(
            _Block(
                name,
                "".join(lines[lead_start:start]),
                "".join(lines[start:body_end]),
            )
        )
        lead_start = body_end
    return blocks, "".join(lines[lead_start:])


def _literal_text(value: Any) -> Any:
    """``value`` with each text of several lines marked to be written as a block."""
    if isinstance(value, str) and "\n" in value:
        return LiteralScalarString(value)
    if isinstance(value, list):
        return [_literal_text(item) for item in value]
    if isinstance(value, dict):
        return {key: _literal_text(item) for key, item in value.items()}
    return value


def _plain(value: Any) -> Any:
    """``value``, as ruamel read it, as plain dicts, lists and scalars."""
    return json.loads(json.dumps(value, default=str))


def _sequence_offset(text: str) -> int | None:
    """How far a list's dashes are indented past their key in ``text``: 0 or 2,
    or None if it has no block list."""
    lines = text.splitlines()
    for previous, line in zip(lines, lines[1:]):
        stripped = line.lstrip(" ")
        if stripped.startswith("- ") and previous.rstrip().endswith(":"):
            key_indent = len(previous) - len(previous.lstrip(" "))
            return (len(line) - len(stripped)) - key_indent
    return None


class PipelineDefinition:
    """A ``pipeline.yaml`` file, read as data and edited in place.

    Load one with ``PipelineDefinition.load(folder)``, or start one with
    ``create``. Every edit re-reads the file first, so it builds on changes
    made by hand, and returns the problems the pipeline has after it.
    """

    def __init__(self, path: Path, text: str):
        self.path = Path(path)
        self._set_text(text)

    # --- reading ------------------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path) -> PipelineDefinition:
        """The pipeline in ``path``: a folder holding ``pipeline.yaml``, or the file."""
        path = Path(path).expanduser().resolve()
        file = path / PIPELINE_FILE if path.is_dir() else path
        if not file.is_file():
            raise DefinitionError(f"No {PIPELINE_FILE} in {path}")
        return cls(file, file.read_text(encoding="utf-8"))

    @classmethod
    def create(
        cls, folder: str | Path, name: str, description: str, ext: str
    ) -> PipelineDefinition:
        """Start a pipeline called ``name`` in ``folder``, whose results folders
        end in ``.ext``."""
        folder = Path(folder).expanduser().resolve()
        file = folder / PIPELINE_FILE
        if file.exists():
            raise DefinitionError(f"{folder} already has a pipeline")
        folder.mkdir(parents=True, exist_ok=True)
        entry = {
            "type": "collectra.Pipeline",
            "ext": ext,
            "version": "1.0",
            "description": description,
        }
        definition = cls(file, _dump({name: entry}, offset=2))
        _write_atomically(file, definition.text)
        return definition

    @classmethod
    def from_example(
        cls, folder: str | Path, example: Any, name: str, description: str, ext: str
    ) -> PipelineDefinition:
        """Start a pipeline in ``folder`` from a recipe (a ``registry.Example``):
        its pipeline file, comments and all, and the files it uses, with the
        pipeline's own entry made this one's."""
        import shutil

        folder = Path(folder).expanduser().resolve()
        if (folder / PIPELINE_FILE).exists():
            raise DefinitionError(f"{folder} already has a pipeline")
        folder.mkdir(parents=True, exist_ok=True)
        for source in sorted(Path(example.folder).iterdir()):
            if source.is_file() and source.name != "recipe.yaml":
                shutil.copy2(source, folder / source.name)
        definition = cls.load(folder)
        attributes = {"ext": ext, "version": "1.0", "description": description}
        blocks = []
        for block in definition._blocks:
            if block.name == definition.name:
                document = _rt_yaml().load(block.body)
                entry = document[definition.name]
                entry.update(attributes)
                body = _dump({name: entry}, _sequence_offset(block.body) or 0)
                block = _Block(name, block.lead, body)
            blocks.append(block)
        text = "".join(b.lead + b.body for b in blocks) + definition._tail
        definition._set_text(text)
        definition.save()
        return definition

    def _set_text(self, text: str) -> None:
        try:
            data = _rt_yaml().load(text) or CommentedMap()
        except Exception as error:
            raise DefinitionError(f"{self.path} is not valid YAML: {error}") from error
        if not isinstance(data, dict):
            raise DefinitionError(f"{self.path} should hold a mapping of entries")
        names = [str(key) for key in data]
        starts = [data.lc.key(key)[0] for key in data]
        self.text = text
        self._data = {str(key): _plain(value) for key, value in data.items()}
        self._blocks, self._tail = _split(text, names, starts)
        self._kinds = {name: _kind_of(value) for name, value in self._data.items()}
        pipelines = self._named(EntryKind.PIPELINE)
        if not pipelines:
            raise DefinitionError(
                f"{self.path} does not declare a pipeline. Add an entry such as:\n"
                "MyPipeline:\n  type: collectra.Pipeline\n  ext: my\n  version: 1.0"
            )
        self.name = pipelines[0]

    def _named(self, kind: EntryKind) -> list[str]:
        return [name for name, found in self._kinds.items() if found == kind]

    @property
    def folder(self) -> Path:
        """The folder the pipeline file is in."""
        return self.path.parent

    def names(self) -> list[str]:
        """Every entry's name, in the order of the file."""
        return list(self._data)

    def kind(self, name: str) -> EntryKind:
        """What the entry ``name`` is."""
        self.entry(name)
        return self._kinds[name]

    def tasks(self) -> list[str]:
        """The names of the tasks, in the order of the file."""
        return self._named(EntryKind.TASK)

    def resources(self) -> list[str]:
        """The names of the resources, in the order of the file."""
        return self._named(EntryKind.RESOURCE)

    def artefacts(self) -> list[str]:
        """The names of the artefacts given in the file itself."""
        return self._named(EntryKind.ARTEFACT)

    def values(self) -> list[str]:
        """The names of the shared values, in the order of the file."""
        return self._named(EntryKind.VALUE)

    def entry(self, name: str) -> Any:
        """The entry ``name`` as plain data: a dict for a task, resource or
        artefact, the value itself for a shared value."""
        if name not in self._data:
            raise DefinitionError(f"No entry called {name!r}")
        return self._data[name]

    def resolved(self, name: str) -> dict:
        """A task's or resource's entry without its ``type``, with each setting
        that names a shared value given that value, as the pipeline gives it."""
        entry = dict(self.entry(name))
        entry.pop("type", None)
        for key, value in entry.items():
            if (
                key not in WIRING
                and isinstance(value, str)
                and self._kinds.get(value) == EntryKind.VALUE
            ):
                entry[key] = self._data[value]
        return entry

    def inputs(self, name: str) -> list[str]:
        """A task's inputs as written, many ones with their ``+``."""
        return _names(self.entry(name).get("input"))

    def outputs(self, name: str) -> list[str]:
        """A task's outputs."""
        return _names(self.entry(name).get("output"))

    def references(self, name: str) -> list[str]:
        """The entries whose settings name the entry ``name``."""
        return [
            other
            for other, entry in self._data.items()
            if other != name
            and isinstance(entry, dict)
            and any(
                value == name or (isinstance(value, list) and name in value)
                for key, value in entry.items()
                if key not in WIRING
            )
        ]

    def save(self) -> None:
        """Write the text as it is to the file."""
        _write_atomically(self.path, self.text)

    # --- checking and drawing -----------------------------------------------------

    def validate(self) -> list:
        """Everything wrong with the pipeline, as ``Problem`` objects in the
        order of the file: errors stop it running, warnings may not."""
        from collectra.pipelines import checks

        return checks.validate(self)

    def dot(self) -> str:
        """The pipeline's graph in Graphviz's DOT language: tasks as boxes,
        artefacts as ovals, an arrow for each input and output."""
        quote = json.dumps
        lines = [f"digraph {quote(self.name)} {{", "  rankdir=TB;"]
        for task in self.tasks():
            lines.append(
                f"  {quote(task)} [shape=box, style=filled, fillcolor=lightblue];"
            )
        for task in self.tasks():
            for spec in self.inputs(task):
                lines.append(f"  {quote(split_input(spec)[0])} -> {quote(task)};")
            for output in self.outputs(task):
                lines.append(f"  {quote(task)} -> {quote(output)};")
        return "\n".join([*lines, "}", ""])

    def draw(self) -> bytes:
        """The pipeline's graph as a PNG image."""
        import graphviz

        return graphviz.Source(self.dot()).pipe(format="png")

    # --- editing the pipeline's own entry -----------------------------------------

    def update_pipeline(
        self,
        settings: dict | None = None,
        unset: list[str] | tuple[str, ...] = (),
        reason: str = "",
    ) -> list:
        """Change the pipeline's own attributes, such as its description,
        version or results-folder extension (``ext``)."""
        self._reload()
        return self._update(
            "update_pipeline",
            self.name,
            EntryKind.PIPELINE,
            dict(settings or {}),
            unset,
            reason,
        )

    def rename_pipeline(self, new_name: str, reason: str = "") -> list:
        """Give the pipeline a new name."""
        self._reload()
        return self._rename(
            "rename_pipeline", self.name, new_name, EntryKind.PIPELINE, reason
        )

    # --- editing tasks ------------------------------------------------------------

    def add_task(
        self,
        name: str,
        type: str,
        input: str | list[str] | None = None,
        output: str | list[str] | None = None,
        settings: dict | None = None,
        comment: str = "",
        reason: str = "",
    ) -> list:
        """Add a task at the end of the file, with ``comment`` above it."""
        self._reload()
        entry = {"type": type}
        if input is not None:
            entry["input"] = input
        if output is not None:
            entry["output"] = output
        entry.update(settings or {})
        return self._add("add_task", name, entry, comment, reason)

    def update_task(
        self,
        name: str,
        settings: dict | None = None,
        input: str | list[str] | None = None,
        output: str | list[str] | None = None,
        unset: list[str] | tuple[str, ...] = (),
        reason: str = "",
    ) -> list:
        """Change a task's settings, inputs or outputs, and remove the settings
        named in ``unset``. Other settings and their comments stay as they are."""
        self._reload()
        changes = dict(settings or {})
        if input is not None:
            changes["input"] = input
        if output is not None:
            changes["output"] = output
        return self._update("update_task", name, EntryKind.TASK, changes, unset, reason)

    def rename_task(self, name: str, new_name: str, reason: str = "") -> list:
        """Give a task a new name. Only its name changes."""
        self._reload()
        return self._rename("rename_task", name, new_name, EntryKind.TASK, reason)

    def remove_task(self, name: str, reason: str = "") -> list:
        """Remove a task, with the comments just above it."""
        self._reload()
        self._expect(name, EntryKind.TASK)
        return self._remove("remove_task", name, reason)

    # --- editing resources --------------------------------------------------------

    def add_resource(
        self,
        name: str,
        type: str,
        settings: dict | None = None,
        comment: str = "",
        reason: str = "",
    ) -> list:
        """Add a resource, such as a lookup a task can use, at the end of the file."""
        self._reload()
        entry = {"type": type, **(settings or {})}
        return self._add("add_resource", name, entry, comment, reason)

    def update_resource(
        self,
        name: str,
        settings: dict | None = None,
        unset: list[str] | tuple[str, ...] = (),
        reason: str = "",
    ) -> list:
        """Change a resource's settings."""
        self._reload()
        return self._update(
            "update_resource",
            name,
            EntryKind.RESOURCE,
            dict(settings or {}),
            unset,
            reason,
        )

    def rename_resource(self, name: str, new_name: str, reason: str = "") -> list:
        """Give a resource a new name, and use it where tasks name the resource."""
        self._reload()
        return self._rename(
            "rename_resource", name, new_name, EntryKind.RESOURCE, reason
        )

    def remove_resource(self, name: str, reason: str = "") -> list:
        """Remove a resource no task uses."""
        self._reload()
        self._expect(name, EntryKind.RESOURCE)
        self._refuse_if_used(name, "resource")
        return self._remove("remove_resource", name, reason)

    # --- editing shared values ----------------------------------------------------

    def set_value(
        self, name: str, value: Any, comment: str = "", reason: str = ""
    ) -> list:
        """Set a shared value, which settings use by its name; a new one goes
        at the end of the file, with ``comment`` above it."""
        self._reload()
        if name not in self._data:
            return self._add("set_value", name, value, comment, reason)
        self._expect(name, EntryKind.VALUE)
        old = self._data[name]
        blocks = [
            (
                _Block(b.name, b.lead, _dump({name: _literal_text(value)}))
                if b.name == name
                else b
            )
            for b in self._blocks
        ]
        return self._commit("set_value", name, blocks, old, value, reason)

    def rename_value(self, name: str, new_name: str, reason: str = "") -> list:
        """Give a shared value a new name, and use it where settings name the value."""
        self._reload()
        return self._rename("rename_value", name, new_name, EntryKind.VALUE, reason)

    def remove_value(self, name: str, reason: str = "") -> list:
        """Remove a shared value no setting uses."""
        self._reload()
        self._expect(name, EntryKind.VALUE)
        self._refuse_if_used(name, "shared value")
        return self._remove("remove_value", name, reason)

    # --- the log and undo ---------------------------------------------------------

    @property
    def _edits_path(self) -> Path:
        return self.folder / EDITS_FILE

    @property
    def _history(self) -> Path:
        return self.folder / HISTORY_FOLDER

    def edits(self) -> list[Edit]:
        """Every edit made to the pipeline, the first first."""
        if not self._edits_path.exists():
            return []
        logged = yaml.safe_load(self._edits_path.read_text(encoding="utf-8")) or []
        return [Edit(**record) for record in logged]

    def _log(self, edit: Edit) -> None:
        records = [record.model_dump() for record in self.edits()]
        records.append(edit.model_dump())
        _write_atomically(
            self._edits_path,
            yaml.safe_dump(records, sort_keys=False, allow_unicode=True, width=4096),
        )

    def _snapshots(self) -> list[int]:
        if not self._history.is_dir():
            return []
        return sorted(
            int(path.name.split(".")[0]) for path in self._history.glob("*.before.yaml")
        )

    def undo(self, reason: str = "") -> list:
        """Put the file back as it was before the last edit not yet undone."""
        self._reload()
        snapshots = self._snapshots()
        if not snapshots:
            raise DefinitionError("Nothing to undo")
        number = snapshots[-1]
        before = self._history / f"{number:04d}.before.yaml"
        after = self._history / f"{number:04d}.after.yaml"
        if after.read_text(encoding="utf-8") != self.text:
            raise DefinitionError(
                f"{self.path.name} has changed since the last edit, so it cannot be "
                "undone. Edit it again instead."
            )
        undone = [edit for edit in self.edits() if edit.edit != "undo"]
        entry = undone[-1].entry if undone else ""
        text = before.read_text(encoding="utf-8")
        _write_atomically(self.path, text)
        self._set_text(text)
        before.unlink()
        after.unlink()
        self._log(Edit(edit="undo", entry=entry, reason=reason, time=_now()))
        return self.validate()

    # --- how edits are made -------------------------------------------------------

    def _reload(self) -> None:
        """Read the file again, in case it was changed by hand."""
        self._set_text(self.path.read_text(encoding="utf-8"))

    def _expect(self, name: str, kind: EntryKind) -> None:
        found = self.kind(name)
        if found != kind:
            raise DefinitionError(f"{name!r} is a {found.value}, not a {kind.value}")

    def _refuse_new_name(self, name: str) -> None:
        if name in self._data:
            raise DefinitionError(f"There is already an entry called {name!r}")

    def _refuse_if_used(self, name: str, what: str) -> None:
        users = self.references(name)
        if users:
            raise DefinitionError(
                f"The {what} {name!r} is used by {', '.join(users)}: change "
                f"{'them' if len(users) > 1 else 'it'} first"
            )

    def _offset(self) -> int:
        """The list style of the file: dashes indented 0 or 2 past their key."""
        offset = _sequence_offset(self.text)
        return 2 if offset is None else offset

    def _add(self, edit: str, name: str, entry: Any, comment: str, reason: str) -> list:
        self._refuse_new_name(name)
        lead = "" if self.text.endswith("\n") or not self.text else "\n"
        lead += "\n" + "".join(f"# {line}\n" for line in comment.splitlines())
        body = _dump({name: _literal_text(entry)}, self._offset())
        tail_block = _Block("", self._tail, "")
        blocks = [*self._blocks, tail_block, _Block(name, lead, body)]
        return self._commit(
            edit, name, blocks, None, entry, reason, tail="", check=True
        )

    def _update(
        self,
        edit: str,
        name: str,
        kind: EntryKind,
        changes: dict,
        unset: list[str] | tuple[str, ...],
        reason: str,
    ) -> list:
        self._expect(name, kind)
        block = next(b for b in self._blocks if b.name == name)
        offset = _sequence_offset(block.body)
        document = _rt_yaml().load(block.body)
        entry = document[name]
        for key in unset:
            entry.pop(key, None)
        for key, value in changes.items():
            entry[key] = _in_style_of(entry.get(key), _literal_text(value))
        body = _dump(document, self._offset() if offset is None else offset)
        old = self._data[name]
        blocks = [
            _Block(b.name, b.lead, body) if b is block else b for b in self._blocks
        ]
        return self._commit(edit, name, blocks, old, _plain(entry), reason, check=True)

    def _rename(
        self, edit: str, name: str, new_name: str, kind: EntryKind, reason: str
    ) -> list:
        self._expect(name, kind)
        self._refuse_new_name(new_name)
        users = set(self.references(name)) if kind != EntryKind.TASK else set()
        blocks = []
        for block in self._blocks:
            if block.name == name:
                first, _, rest = block.body.partition("\n")
                first = new_name + first[first.index(":") :]
                block = _Block(new_name, block.lead, f"{first}\n{rest}")
            elif block.name in users:
                block = _Block(block.name, block.lead, _renamed(block, name, new_name))
            blocks.append(block)
        return self._commit(edit, name, blocks, name, new_name, reason)

    def _remove(self, edit: str, name: str, reason: str) -> list:
        old = self._data[name]
        blocks = [b for b in self._blocks if b.name != name]
        return self._commit(edit, name, blocks, old, None, reason)

    def _commit(
        self,
        edit: str,
        name: str,
        blocks: list[_Block],
        old: Any,
        new: Any,
        reason: str,
        tail: str | None = None,
        check: bool = False,
    ) -> list:
        """Check, record and write an edit whose result is ``blocks``."""
        tail = self._tail if tail is None else tail
        text = "".join(b.lead + b.body for b in blocks) + tail
        edited = PipelineDefinition(self.path, text)
        if check:
            from collectra.pipelines import checks

            errors = [
                p for p in checks.entry_problems(edited, name) if p.severity == "error"
            ]
            if errors:
                raise DefinitionError("\n".join(p.message for p in errors))
        self._history.mkdir(exist_ok=True)
        number = (self._snapshots() or [0])[-1] + 1
        (self._history / f"{number:04d}.before.yaml").write_text(
            self.text, encoding="utf-8"
        )
        (self._history / f"{number:04d}.after.yaml").write_text(text, encoding="utf-8")
        _write_atomically(self.path, text)
        self._set_text(text)
        self._log(
            Edit(
                edit=edit,
                entry=name,
                old=_plain(old),
                new=_plain(new),
                reason=reason,
                time=_now(),
            )
        )
        return self.validate()


def _names(value: Any) -> list[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else [str(item) for item in value]


def _in_style_of(old: Any, new: Any) -> Any:
    """``new``, a list written on one line, ``[a, b]``, if ``old`` was."""
    if isinstance(old, CommentedSeq) and isinstance(new, list) and old.fa.flow_style():
        new = CommentedSeq(new)
        new.fa.set_flow_style()
    return new


def _renamed(block: _Block, name: str, new_name: str) -> str:
    """A block's body with each setting that names ``name`` naming ``new_name``."""
    document = _rt_yaml().load(block.body)
    entry = document[block.name]
    for key, value in entry.items():
        if key in WIRING:
            continue
        if value == name:
            entry[key] = new_name
        elif isinstance(value, list):
            for index, item in enumerate(value):
                if item == name:
                    value[index] = new_name
    offset = _sequence_offset(block.body)
    return _dump(document, 2 if offset is None else offset)


def _rt_yaml(offset: int = 2) -> YAML:
    """A ruamel YAML that keeps comments, quotes and long lines as they are."""
    rt = YAML()
    rt.preserve_quotes = True
    rt.width = 4096
    rt.indent(mapping=2, sequence=offset + 2, offset=offset)
    return rt


def _dump(data: Any, offset: int = 2) -> str:
    stream = io.StringIO()
    _rt_yaml(offset).dump(data, stream)
    return stream.getvalue()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _write_atomically(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so it is never left half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
