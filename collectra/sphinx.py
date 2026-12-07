"""Sphinx directives that put task cards in the docs, so they follow the code.

Add ``"collectra.sphinx"`` to ``extensions`` in ``conf.py``, then:

.. code-block:: rst

    .. collectra-task:: collectra.ObjectDetectorRFDETR

    .. collectra-tasks::

The first shows one task's card: what it does, what it takes, makes and needs,
its settings and an example. Its ``:no-description:`` option leaves out what
the task does, for a page that already says it. The second is a table of every installed task.
Both are built from ``collectra.cards``, as ``collectra tasks`` is.
"""

from __future__ import annotations

import re
from typing import Any

from docutils import nodes
from docutils.parsers.rst import directives
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective

from collectra import registry
from collectra.cards import TaskCard, setting_type, task_card, task_summary

__all__ = ["card_rst", "escape", "setup", "tasks_rst"]

_SPECIAL = "\\*`|_"
# A command-line option, such as --batch-size, which Sphinx would otherwise
# print with a dash in place of its two hyphens.
_OPTION = re.compile(r"(?<![\w-])--[A-Za-z][\w-]*")


def _escape_plain(text: str) -> str:
    return "".join(f"\\{char}" if char in _SPECIAL else char for char in text)


def escape(text: str) -> str:
    """``text`` as reStructuredText that reads exactly as typed."""
    pieces, end = [], 0
    for option in _OPTION.finditer(text):
        pieces += [_escape_plain(text[end : option.start()]), f"``{option.group()}``"]
        end = option.end()
    return "".join([*pieces, _escape_plain(text[end:])])


def _literal(value: Any) -> str:
    return f"``{value!r}``"


def _table(title: str, header: list[str], rows: list[list[str]]) -> list[str]:
    lines = [f".. list-table:: {title}", "   :header-rows: 1", ""]
    for row in [header, *rows]:
        first, *rest = row
        lines.append(f"   * - {first}".rstrip())
        lines.extend(f"     - {cell}".rstrip() for cell in rest)
    return [*lines, ""]


def card_rst(card: TaskCard, description: bool = True) -> list[str]:
    """The lines of reStructuredText that show a task's card.

    Without ``description`` the summary and details are left out, for a page
    that already says what the task does.
    """
    lines = []
    if description:
        lines += [card.summary, ""]
        if card.details:
            lines += [*card.details.splitlines(), ""]
    takes = escape(", ".join(card.inputs))
    if card.takes_many:
        takes += " (an input written ``name+`` gives it all of them at once)"
    lines += [
        f":Category: {escape(card.category.value)}",
        f":Takes: {takes}",
        f":Makes: {escape(', '.join(card.outputs))}",
    ]
    if card.package:
        lines.append(f":Package: {escape(card.package)}")
    lines.append("")
    if card.requires:
        rows = [
            [escape(requirement.kind.value), escape(requirement.detail)]
            for requirement in card.requires
        ]
        lines += [".. rubric:: Needs", "", *_table("", ["Need", "Detail"], rows)]
    properties = card.settings.get("properties", {})
    if properties:
        required = set(card.settings.get("required", []))
        rows = []
        for name, schema in properties.items():
            default = schema.get("default")
            if name in required:
                shown = "required"
            else:
                shown = "" if default is None else _literal(default)
            description = escape(schema.get("description", ""))
            rows.append(
                [f"``{name}``", escape(setting_type(schema)), shown, description]
            )
        header = ["Setting", "Type", "Default", "What it is"]
        lines += [".. rubric:: Settings", "", *_table("", header, rows)]
    if card.example:
        lines += [".. rubric:: Example", "", ".. code-block:: yaml", ""]
        lines += [f"   {line}".rstrip() for line in card.example.splitlines()]
        lines.append("")
    return lines


def tasks_rst() -> list[str]:
    """The lines of reStructuredText of a table of every installed task."""
    rows = []
    for name in registry.task_entries():
        try:
            summary = task_summary(name)
        except registry.TaskUnavailable as error:
            rows.append([f"``{name}``", "", escape(str(error)), ""])
            continue
        needs = ", ".join(requirement.label for requirement in summary.requires)
        rows.append(
            [
                f"``{name}``",
                escape(summary.category.value),
                summary.summary,
                escape(needs),
            ]
        )
    header = ["Task", "Category", "What it does", "Needs"]
    return _table("Collectra tasks", header, rows)


class _RstDirective(SphinxDirective):
    """A directive whose output is reStructuredText, parsed in place: the
    lines its subclass's ``lines`` method gives."""

    def run(self) -> list[nodes.Node]:
        container = nodes.container()
        source = self.get_source_info()[0]
        content = StringList(self.lines(), source=source)
        self.state.nested_parse(content, self.content_offset, container)
        return container.children


class TaskDirective(_RstDirective):
    """``.. collectra-task:: TYPE``: one task's card.

    ``:no-description:`` leaves out what the task does, for a page that
    already says it.
    """

    required_arguments = 1
    option_spec = {"no-description": directives.flag}

    def lines(self) -> list[str]:
        name = self.arguments[0]
        description = "no-description" not in self.options
        try:
            card = task_card(registry.resolve_task(name))
            return card_rst(card, description=description)
        except (registry.UnknownTask, registry.TaskUnavailable) as error:
            raise self.error(str(error)) from error


class TasksDirective(_RstDirective):
    """``.. collectra-tasks::``: a table of every installed task."""

    def lines(self) -> list[str]:
        return tasks_rst()


def setup(app) -> dict[str, Any]:
    """Register the directives with Sphinx."""
    app.add_directive("collectra-task", TaskDirective)
    app.add_directive("collectra-tasks", TasksDirective)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
