"""The tools for building and editing pipelines from what a curator asks for.

Every change goes through a checked edit of ``PipelineDefinition``: no tool
takes a whole pipeline file. Each edit is logged with its reason, can be
undone, and returns the problems the pipeline has after it.
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import Any

from collectra import registry
from collectra.assistant.tools import ImageResult, ToolFailure, ToolKind, tool
from collectra.pipelines.definition import (
    PIPELINE_FILE,
    DefinitionError,
    PipelineDefinition,
)
from collectra.tasks.metadata import RequirementKind

__all__ = ["BuilderTools", "guide"]

# Where a try-run's results folder goes, inside the pipeline's folder.
TRIES_FOLDER = "tries"
# Folders not searched for pipelines: results of tries, and hidden folders.
_SKIPPED = {TRIES_FOLDER}


def guide() -> str:
    """The guide to Collectra for an assistant (``guide.md``)."""
    return (files("collectra.assistant") / "guide.md").read_text(encoding="utf-8")


def _problems(found: list) -> dict[str, Any]:
    return {"problems": [problem.model_dump() for problem in found]}


class BuilderTools:
    """The builder's tools, which may create and edit pipelines only inside
    ``roots`` when they are given, and anywhere when not."""

    def __init__(self, roots: list[Path] | None = None):
        self.roots = [Path(root).expanduser().resolve() for root in roots or []]

    def _path(self, path: str) -> Path:
        resolved = Path(path).expanduser().resolve()
        if self.roots and not any(resolved.is_relative_to(r) for r in self.roots):
            raise ToolFailure(
                f"{resolved} is outside the folders this server may use: "
                + ", ".join(str(root) for root in self.roots)
            )
        return resolved

    def _definition(self, folder: str) -> PipelineDefinition:
        return PipelineDefinition.load(self._path(folder))

    # --- what there is ------------------------------------------------------------

    @tool(ToolKind.READ)
    def collectra_guide(self) -> str:
        """The guide to Collectra: what a pipeline is (tasks, artefacts, how
        they are wired by name), resources and shared values, results,
        training, and how to build a pipeline with a curator. Read it before
        building or changing a pipeline."""
        return guide()

    @tool(ToolKind.READ)
    def list_tasks(self, category: str = "") -> list[dict[str, Any]]:
        """List the installed tasks with a line on what each does, its
        category and what it needs (a trained model, an API key...). Give a
        category (find regions, classify, prepare images, read text, extract
        fields, tidy text, other) to list only those."""
        from collectra.cards import task_summary

        found = []
        for name in registry.task_entries():
            try:
                summary = task_summary(name)
            except registry.TaskUnavailable as error:
                if not category:
                    found.append({"type": name, "unavailable": str(error)})
                continue
            if category and summary.category.value != category:
                continue
            found.append(
                {
                    "type": name,
                    "summary": summary.summary,
                    "category": summary.category.value,
                    "needs": [requirement.label for requirement in summary.requires],
                }
            )
        return found

    @tool(ToolKind.READ)
    def describe_task(self, type: str) -> dict[str, Any]:
        """A task's whole card: what it does and when to use it, the artefact
        types it takes and makes, what it needs, the JSON Schema of its
        settings, and an example entry. Give its type (collectra.LLM) or its
        class name alone (LLM)."""
        from collectra.cards import task_card

        return task_card(registry.resolve_task(type)).model_dump(mode="json")

    @tool(ToolKind.READ)
    def list_resource_types(self) -> list[dict[str, Any]]:
        """List the installed kinds of resource (helpers that tasks use by
        name, such as a lookup of known values), with a line on each."""
        from collectra.cards import resource_summaries

        return [summary.model_dump() for summary in resource_summaries()]

    @tool(ToolKind.READ)
    def describe_resource_type(self, type: str) -> dict[str, Any]:
        """A kind of resource's whole card: what it is for, the JSON Schema
        of its settings, and an example entry."""
        from collectra.cards import resource_card

        return resource_card(type).model_dump(mode="json")

    @tool(ToolKind.READ)
    def list_examples(self) -> list[dict[str, Any]]:
        """List the recipes: small, complete pipelines that show how tasks are
        used together, with when to use each, the tasks it uses and what it
        needs. Start from the closest one."""
        found = []
        for example in registry.examples():
            name = example.name
            if example.package != "collectra":
                name = f"{example.package}/{name}"
            found.append(
                {
                    "name": name,
                    "title": example.title,
                    "summary": example.summary,
                    "when_to_use": example.when_to_use,
                    "tasks": example.tasks(),
                    "needs": [requirement.label for requirement in example.requires()],
                }
            )
        return found

    @tool(ToolKind.READ)
    def read_example(self, name: str) -> dict[str, Any]:
        """Read a recipe: its pipeline file, whose comments explain it, and
        the names of the other files it uses (such as a lookup's list)."""
        example = registry.example(name)
        return {
            "name": example.name,
            "title": example.title,
            "summary": example.summary,
            "when_to_use": example.when_to_use,
            "tasks": example.tasks(),
            "pipeline": example.pipeline_text,
            "files": sorted(
                path.name
                for path in example.folder.iterdir()
                if path.is_file() and path.name not in (PIPELINE_FILE, "recipe.yaml")
            ),
        }

    # --- reading pipelines --------------------------------------------------------

    @tool(ToolKind.READ)
    def list_pipelines(self, folder: str) -> list[dict[str, Any]]:
        """List the pipelines in a folder and the folders inside it: each
        one's folder, name, description and number of tasks."""
        root = self._path(folder)
        found = []
        for file in sorted(root.rglob(PIPELINE_FILE)):
            parts = file.relative_to(root).parts[:-1]
            if any(part.startswith(".") or part in _SKIPPED for part in parts):
                continue
            try:
                definition = PipelineDefinition.load(file)
            except DefinitionError as error:
                found.append({"folder": str(file.parent), "problem": str(error)})
                continue
            entry = definition.entry(definition.name)
            found.append(
                {
                    "folder": str(file.parent),
                    "name": definition.name,
                    "description": entry.get("description", ""),
                    "tasks": len(definition.tasks()),
                }
            )
        return found

    def _summary(self, definition: PipelineDefinition) -> dict[str, Any]:
        return {
            "name": definition.name,
            "folder": str(definition.folder),
            "text": definition.text,
            "tasks": [
                {
                    "name": task,
                    "type": definition.entry(task).get("type"),
                    "input": definition.inputs(task),
                    "output": definition.outputs(task),
                }
                for task in definition.tasks()
            ],
            "resources": definition.resources(),
            "values": {name: definition.entry(name) for name in definition.values()},
            **_problems(definition.validate()),
        }

    @tool(ToolKind.READ)
    def read_pipeline(self, folder: str) -> dict[str, Any]:
        """Read a pipeline: its file as written, its tasks (with their types,
        inputs and outputs), resources and shared values, and its problems."""
        return self._summary(self._definition(folder))

    @tool(ToolKind.READ)
    def validate_pipeline(self, folder: str) -> dict[str, Any]:
        """Check a pipeline. Each problem is an error (it will not run as it
        is) or a warning, about one entry, in plain words; check names the
        kind of problem (model and api_key are setup steps, not mistakes)."""
        found = self._definition(folder).validate()
        errors = sum(problem.severity == "error" for problem in found)
        return {
            **_problems(found),
            "errors": errors,
            "warnings": len(found) - errors,
        }

    @tool(ToolKind.READ)
    def draw_pipeline(self, folder: str) -> ImageResult:
        """A picture of the pipeline's graph: tasks as boxes, artefacts as
        ovals, an arrow for each input and output."""
        return ImageResult(data=self._definition(folder).draw(), format="png")

    @tool(ToolKind.READ)
    def list_pipeline_edits(self, folder: str) -> list[dict[str, Any]]:
        """The pipeline's edit log, oldest first: each edit, the entry it was
        made to, the entry before and after, the reason and when."""
        return [edit.model_dump() for edit in self._definition(folder).edits()]

    # --- building and editing -----------------------------------------------------

    @tool(ToolKind.EDIT)
    def new_pipeline(
        self,
        folder: str,
        name: str,
        description: str,
        ext: str,
        reason: str,
        from_example: str = "",
    ) -> dict[str, Any]:
        """Start a pipeline in a new folder. ext is the extension of its
        results folders (a short word, such as labels). Give from_example, a
        recipe's name, to start from that recipe (its pipeline, comments and
        files) instead of from nothing."""
        path = self._path(folder)
        if from_example:
            example = registry.example(from_example)
            definition = PipelineDefinition.from_example(
                path, example, name, description, ext
            )
        else:
            definition = PipelineDefinition.create(path, name, description, ext)
        return self._summary(definition)

    @tool(ToolKind.EDIT)
    def update_pipeline(
        self,
        folder: str,
        reason: str,
        name: str = "",
        description: str = "",
        ext: str = "",
        version: str = "",
    ) -> dict[str, Any]:
        """Change the pipeline's name, description, results-folder extension
        (ext) or version. Give only what changes."""
        definition = self._definition(folder)
        settings = {
            key: value
            for key, value in (
                ("description", description),
                ("ext", ext),
                ("version", version),
            )
            if value
        }
        if not settings and not name:
            raise ToolFailure(
                "Nothing to change: give a name, description, ext or version"
            )
        found = []
        if settings:
            found = definition.update_pipeline(settings=settings, reason=reason)
        if name:
            found = definition.rename_pipeline(name, reason=reason)
        return _problems(found)

    @tool(ToolKind.EDIT)
    def add_task(
        self,
        folder: str,
        name: str,
        type: str,
        reason: str,
        input: str | list[str] | None = None,
        output: str | list[str] | None = None,
        settings: dict[str, Any] | None = None,
        comment: str = "",
    ) -> dict[str, Any]:
        """Add a task at the end of the pipeline. input and output are
        artefact names (an input written name+ gives the task all of them at
        once); settings are as the task's card describes them; comment is
        written above the task, to explain it to whoever reads the file."""
        definition = self._definition(folder)
        return _problems(
            definition.add_task(
                name, type, input, output, settings, comment=comment, reason=reason
            )
        )

    @tool(ToolKind.EDIT)
    def update_task(
        self,
        folder: str,
        name: str,
        reason: str,
        settings: dict[str, Any] | None = None,
        input: str | list[str] | None = None,
        output: str | list[str] | None = None,
        unset: list[str] | None = None,
    ) -> dict[str, Any]:
        """Change a task: give the settings that change, a new input or
        output, and in unset the settings to remove. Everything else, with its
        comments, stays as it is."""
        definition = self._definition(folder)
        return _problems(
            definition.update_task(
                name, settings, input, output, unset or (), reason=reason
            )
        )

    @tool(ToolKind.EDIT)
    def rename_task(
        self, folder: str, name: str, new_name: str, reason: str
    ) -> dict[str, Any]:
        """Give a task a new name."""
        return _problems(self._definition(folder).rename_task(name, new_name, reason))

    @tool(ToolKind.EDIT)
    def remove_task(self, folder: str, name: str, reason: str) -> dict[str, Any]:
        """Remove a task, with the comments just above it."""
        return _problems(self._definition(folder).remove_task(name, reason))

    @tool(ToolKind.EDIT)
    def add_resource(
        self,
        folder: str,
        name: str,
        type: str,
        reason: str,
        settings: dict[str, Any] | None = None,
        comment: str = "",
    ) -> dict[str, Any]:
        """Add a resource, such as a lookup of known values that a language
        model task can search (tools: [name]) or answer from (answer_from:
        name). A file it reads must already be in the pipeline's folder."""
        definition = self._definition(folder)
        return _problems(
            definition.add_resource(
                name, type, settings, comment=comment, reason=reason
            )
        )

    @tool(ToolKind.EDIT)
    def update_resource(
        self,
        folder: str,
        name: str,
        reason: str,
        settings: dict[str, Any] | None = None,
        unset: list[str] | None = None,
    ) -> dict[str, Any]:
        """Change a resource's settings."""
        definition = self._definition(folder)
        return _problems(
            definition.update_resource(name, settings, unset or (), reason=reason)
        )

    @tool(ToolKind.EDIT)
    def rename_resource(
        self, folder: str, name: str, new_name: str, reason: str
    ) -> dict[str, Any]:
        """Give a resource a new name, and use it where tasks name it."""
        return _problems(
            self._definition(folder).rename_resource(name, new_name, reason)
        )

    @tool(ToolKind.EDIT)
    def remove_resource(self, folder: str, name: str, reason: str) -> dict[str, Any]:
        """Remove a resource that no task uses."""
        return _problems(self._definition(folder).remove_resource(name, reason))

    @tool(ToolKind.EDIT)
    def set_value(
        self, folder: str, name: str, value: Any, reason: str, comment: str = ""
    ) -> dict[str, Any]:
        """Set a shared value, such as llm: claude-sonnet-5-5, which any
        task's setting can use by its name (model: llm). A new one goes at the
        end of the file."""
        definition = self._definition(folder)
        return _problems(
            definition.set_value(name, value, comment=comment, reason=reason)
        )

    @tool(ToolKind.EDIT)
    def undo_edit(self, folder: str, reason: str) -> dict[str, Any]:
        """Undo the pipeline's last edit, putting the file back as it was."""
        return _problems(self._definition(folder).undo(reason=reason))

    # --- trying a pipeline --------------------------------------------------------

    def _sample(self, sample: str) -> Path:
        path = self._path(sample)
        if not path.is_file():
            raise ToolFailure(f"No sample file at {path}")
        return path

    @tool(ToolKind.READ)
    def estimate_try(self, folder: str, sample: str) -> dict[str, Any]:
        """Say what trying the pipeline on one sample image would need and
        cost, before try_pipeline: whether it can run, the errors that stop
        it, the tasks that call a paid model, and those that need a GPU. Tell
        the curator, and wait for them to agree."""
        from collectra.cards import task_summary

        definition = self._definition(folder)
        path = self._sample(sample)
        blocking = [
            p.model_dump() for p in definition.validate() if p.severity == "error"
        ]
        paid, gpu = [], []
        for task in definition.tasks():
            try:
                kinds = {
                    r.kind
                    for r in task_summary(definition.entry(task)["type"]).requires
                }
            except (registry.UnknownTask, registry.TaskUnavailable):
                continue
            model = definition.resolved(task).get("model")
            if RequirementKind.COSTS_MONEY in kinds and not str(model).startswith(
                "ollama:"
            ):
                paid.append({"task": task, "model": model})
            if RequirementKind.GPU in kinds:
                gpu.append(task)
        if blocking:
            summary = "It cannot run until its errors are fixed."
        elif paid:
            summary = (
                "Trying it on "
                + path.name
                + " calls a paid model in "
                + ", ".join(entry["task"] for entry in paid)
                + ": the provider charges for each call, usually cents for one image."
            )
        else:
            summary = f"Trying it on {path.name} costs nothing."
        if gpu and not blocking:
            summary += " Without a GPU, " + ", ".join(gpu) + " will be slow."
        return {
            "sample": str(path),
            "can_run": not blocking,
            "blocking": blocking,
            "costs_money": paid,
            "needs_gpu": gpu,
            "summary": summary,
        }

    @tool(ToolKind.RUN)
    def try_pipeline(self, folder: str, sample: str) -> dict[str, Any]:
        """Run the pipeline on one sample image, only after the curator has
        agreed to what estimate_try said. Its results folder goes in the
        pipeline's tries folder; the answer gives each artefact made (texts
        with their values), any errors, and what the language models used
        and cost."""
        from collectra.mcp_server.results import PipelineResults
        from collectra.pipelines.base import Pipeline

        definition = self._definition(folder)
        path = self._sample(sample)
        errors = [p for p in definition.validate() if p.severity == "error"]
        if errors:
            raise ToolFailure(
                "The pipeline cannot run until these are fixed: "
                + "; ".join(f"{p.entry}: {p.message}" for p in errors)
            )
        pipeline = Pipeline.from_file(definition.folder)
        output = definition.folder / TRIES_FOLDER
        pipeline.run("", files=[str(path)], output=str(output))
        page = output / path.name.replace(path.suffix, f".{pipeline.ext}")
        read = PipelineResults(pipeline, roots=[output]).read(page)
        return {
            "page": str(page),
            "artefacts": read["artefacts"],
            "errors": pipeline.run_errors,
            "usage": [
                {
                    "task": task,
                    "model": entry.model,
                    "calls": entry.calls,
                    "input_tokens": entry.input_tokens,
                    "output_tokens": entry.output_tokens,
                    "cost": str(entry.cost),
                }
                for task, entry in pipeline.usage.tasks.items()
            ],
        }
