"""Commands of Collectra itself, which need no pipeline: ``collectra tasks``."""

from __future__ import annotations

from typing import Annotated, Any

import cappa
from rich.console import Console
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from collectra import registry
from collectra.cards import TaskCard, task_card, task_summary
from collectra.cli import Positional, command

__all__ = ["COMMANDS", "CollectraApp"]


def _console() -> Console:
    return Console(highlight=False)


def _needs(requires) -> str:
    return ", ".join(requirement.label for requirement in requires)


def _setting_type(schema: dict[str, Any]) -> str:
    """A setting's type in a word or two, from its JSON Schema."""
    if "anyOf" in schema:
        kinds = [_setting_type(option) for option in schema["anyOf"]]
        return " or ".join(dict.fromkeys(kinds))
    if schema.get("format") == "path":
        return "path"
    kind = schema.get("type", "any")
    if kind == "array":
        return f"list of {_setting_type(schema.get('items', {}))}"
    return {"null": "none", "object": "mapping"}.get(kind, kind)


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
            Text(_setting_type(schema)),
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


# The commands that run without a pipeline.
COMMANDS = frozenset({"tasks"})
