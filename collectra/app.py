"""Commands of Collectra itself, which need no pipeline: ``collectra tasks``,
``collectra examples`` and ``collectra mcp``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import cappa
from rich.console import Console
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from collectra import registry
from collectra.cards import TaskCard, setting_type, task_card, task_summary
from collectra.cli import Positional, command

__all__ = ["COMMANDS", "CollectraApp"]


def _console() -> Console:
    return Console(highlight=False)


def _needs(requires) -> str:
    return ", ".join(requirement.label for requirement in requires)


def _settings_table(card: TaskCard) -> Table:
    table = Table(title="Settings", title_justify="left", title_style="bold")
    table.add_column("Setting", style="bold", no_wrap=True)
    table.add_column("Type")
    table.add_column("Default")
    table.add_column("What it is")
    required = set(card.settings.get("required", []))
    for name, schema in card.settings.get("properties", {}).items():
        default = schema.get("default")
        if name in required:
            shown = Text("required", style="bold yellow")
        else:
            shown = Text("" if default is None else repr(default))
        table.add_row(
            Text(name),
            Text(setting_type(schema)),
            shown,
            Text(schema.get("description", "")),
        )
    return table


def _needs_table(card: TaskCard) -> Table:
    table = Table(title="Needs", title_justify="left", title_style="bold")
    table.add_column("Need", style="bold", no_wrap=True)
    table.add_column("Detail")
    for requirement in card.requires:
        table.add_row(Text(requirement.kind.value), Text(requirement.detail))
    return table


def _show_card(card: TaskCard) -> None:
    console = _console()
    console.print(Text(card.type, style="bold"), soft_wrap=True)
    console.print(Text(card.summary))
    if card.details:
        console.print()
        console.print(Text(card.details))
    console.print()
    facts = Table.grid(padding=(0, 2))
    facts.add_column(style="bold")
    facts.add_column()
    takes = ", ".join(card.inputs)
    if card.takes_many:
        takes += " (an input written name+ gives it all of them at once)"
    facts.add_row("Category", Text(card.category.value))
    facts.add_row("Takes", Text(takes))
    facts.add_row("Makes", Text(", ".join(card.outputs)))
    if card.package:
        facts.add_row("Package", Text(card.package))
    console.print(facts)
    if card.requires:
        console.print()
        console.print(_needs_table(card))
    if card.settings.get("properties"):
        console.print()
        console.print(_settings_table(card))
    if card.example:
        console.print()
        console.print(Text("Example", style="bold"))
        console.print(Syntax(card.example.rstrip(), "yaml", background_color="default"))


def _show_list() -> None:
    table = Table(title="Collectra tasks", title_justify="left", title_style="bold")
    table.add_column("Task", style="bold", no_wrap=True)
    table.add_column("Category", no_wrap=True)
    table.add_column("What it does")
    table.add_column("Needs")
    for name in registry.task_entries():
        try:
            summary = task_summary(name)
        except registry.TaskUnavailable as error:
            table.add_row(
                Text(name),
                Text(""),
                Text.assemble(("! ", "bold yellow"), str(error)),
                Text(""),
            )
            continue
        table.add_row(
            Text(name),
            Text(summary.category.value),
            Text(summary.summary),
            Text(_needs(summary.requires)),
        )
    _console().print(table)


def _show_examples() -> None:
    table = Table(title="Collectra recipes", title_justify="left", title_style="bold")
    table.add_column("Recipe", style="bold", no_wrap=True)
    table.add_column("What it shows")
    table.add_column("Tasks")
    table.add_column("Needs")
    for example in registry.examples():
        name = example.name
        if example.package != "collectra":
            name = f"{example.package}/{name}"
        table.add_row(
            Text(name),
            Text(example.title),
            Text("\n".join(example.tasks())),
            Text(_needs(example.requires())),
        )
    _console().print(table)


def _show_example(example: registry.Example) -> None:
    console = _console()
    console.print(Text(example.title, style="bold"))
    console.print(Text(example.summary))
    console.print()
    facts = Table.grid(padding=(0, 2))
    facts.add_column(style="bold", no_wrap=True)
    facts.add_column()
    facts.add_row("When to use it", Text(example.when_to_use))
    facts.add_row("Tasks", Text(", ".join(example.tasks())))
    facts.add_row("Needs", Text(_needs(example.requires())))
    facts.add_row("Package", Text(example.package))
    console.print(facts)
    console.print()
    console.print(Text(str(example.folder), style="dim"), soft_wrap=True)
    console.print(
        Syntax(example.pipeline_text.rstrip(), "yaml", background_color="default")
    )


class CollectraApp:
    """Collectra: build pipelines that read collection images.

    These commands need no pipeline. To work with a pipeline, give it with
    ``--pipeline PATH``, or use its own command.
    """

    @command
    def tasks(self, name: Annotated[str | None, Positional] = None) -> None:
        """List the tasks that can go in a pipeline, or describe one of them.

        A task can be named by its full type (collectra.LLM) or by its class
        name alone (LLM).
        """
        if name is None:
            _show_list()
            return
        try:
            card = task_card(registry.resolve_task(name))
        except (registry.UnknownTask, registry.TaskUnavailable) as error:
            raise cappa.Exit(Text(str(error), style="red"), code=1) from error
        _show_card(card)

    @command
    def examples(self, name: Annotated[str | None, Positional] = None) -> None:
        """List the recipes, small complete pipelines that show how tasks are
        used together, or show one of them with its pipeline file.

        A recipe that two packages ship is named package/name.
        """
        if name is None:
            _show_examples()
            return
        try:
            example = registry.example(name)
        except registry.UnknownExample as error:
            raise cappa.Exit(Text(str(error), style="red"), code=1) from error
        _show_example(example)

    @command
    def mcp(self, *folders: Path) -> None:
        """Serve the pipeline builder to Claude as an MCP server, over stdin
        and stdout, so a curator can ask for a pipeline in plain words.

        Given folders, pipelines can be created and edited only inside them.
        Add it to Claude Code with: claude mcp add collectra -- collectra mcp FOLDER
        """
        from collectra.mcp_server import builder

        builder.build_builder_server(roots=list(folders) or None).run("stdio")


# The commands that run without a pipeline.
COMMANDS = frozenset({"tasks", "examples", "mcp"})
