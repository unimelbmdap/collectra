"""Task cards in the docs: the ``collectra-task`` and ``collectra-tasks`` directives."""

import io
import textwrap

import pytest

from collectra import registry
from collectra.cards import task_card
from collectra.sphinx import card_rst, escape, tasks_rst
from tests.unit.registry_plugin import ShoutText


def build(tmp_path, body: str) -> tuple[str, str]:
    """Build a one-page site whose page is ``body``: its HTML and the warnings."""
    from sphinx.application import Sphinx
    from sphinx.util.docutils import docutils_namespace

    source = tmp_path / "source"
    source.mkdir()
    (source / "conf.py").write_text("extensions = ['collectra.sphinx']\n")
    (source / "index.rst").write_text("Tasks\n=====\n\n" + textwrap.dedent(body))
    warnings = io.StringIO()
    # Each build keeps its docutils registrations to itself, as sphinx-build does.
    with docutils_namespace():
        app = Sphinx(
            str(source),
            str(source),
            str(tmp_path / "html"),
            str(tmp_path / "doctrees"),
            "html",
            status=None,
            warning=warnings,
            freshenv=True,
        )
        app.build()
    return (tmp_path / "html" / "index.html").read_text(), warnings.getvalue()


def test_escape_keeps_text_as_typed():
    assert escape(r"a *b* `c` |d| e_ f\g") == r"a \*b\* \`c\` \|d\| e\_ f\\g"


def test_the_rst_of_a_card():
    rst = "\n".join(card_rst(task_card(ShoutText)))
    assert "Turn each text into capitals." in rst
    assert "It stands for a task installed from another package." in rst
    assert ":Category: tidy text" in rst
    assert ":Takes: Text" in rst
    assert ":Makes: Text" in rst
    assert ".. rubric:: Needs" in rst
    assert "shout-text" in rst
    assert ".. rubric:: Settings" in rst
    assert "``exclamation``" in rst
    assert "Add an exclamation mark." in rst
    assert "``False``" in rst  # the default, as typed
    assert ".. code-block:: yaml" in rst
    assert "     type: tests.unit.registry_plugin.ShoutText" in rst


def test_a_setting_that_must_be_given_says_so():
    rst = "\n".join(card_rst(task_card("collectra.LLM")))
    row = rst[rst.index("``model``") :]
    assert row.splitlines()[2].strip() == "- required"


def test_a_task_that_takes_many_says_how():
    rst = "\n".join(card_rst(task_card("collectra.LLM")))
    assert "name+" in rst


def test_the_list_of_tasks():
    rst = "\n".join(tasks_rst())
    for name in registry.task_entries():
        assert f"``{name}``" in rst
    assert "find regions" in rst


def test_every_task_s_card_builds_without_warnings(tmp_path):
    body = "\n".join(
        f"{name}\n{'-' * len(name)}\n\n.. collectra-task:: {name}\n"
        for name in registry.task_entries()
    )
    html, warnings = build(tmp_path, body + "\nAll\n---\n\n.. collectra-tasks::\n")
    assert warnings == ""
    assert "How sure the model must be" in html  # a detector setting
    assert "label_reader" in html  # the LLM example


def test_a_task_can_be_given_by_its_class_name_alone(tmp_path):
    html, warnings = build(tmp_path, ".. collectra-task:: LLM\n")
    assert warnings == ""
    assert "Ask a language model" in html


def test_an_unknown_task_is_an_error_in_the_build(tmp_path):
    _, warnings = build(tmp_path, ".. collectra-task:: collectra.Nope\n")
    assert "ERROR" in warnings and "collectra.Nope" in warnings


def test_a_card_can_leave_out_its_description():
    rst = "\n".join(card_rst(task_card(ShoutText), description=False))
    assert "Turn each text into capitals." not in rst
    assert "It stands for a task" not in rst
    assert ":Category: tidy text" in rst


def test_the_directive_can_leave_out_the_description(tmp_path):
    html, warnings = build(
        tmp_path, ".. collectra-task:: collectra.LLM\n   :no-description:\n"
    )
    assert warnings == ""
    assert "Ask a language model" not in html
    assert "How much the answers vary" in html


def test_command_line_options_are_literals_so_dashes_stay_as_typed():
    assert escape("shown by --help, or --batch-size 2") == (
        "shown by ``--help``, or ``--batch-size`` 2"
    )


def test_a_task_that_cannot_be_loaded_is_listed_with_why(monkeypatch):
    from importlib.metadata import EntryPoint

    broken = EntryPoint("other.Broken", "not_installed_package:Broken", "x")
    monkeypatch.setattr(registry, "_entry_points", lambda group: [broken])
    rst = "\n".join(tasks_rst())
    assert "``other.Broken``" in rst
    assert "not\\_installed\\_package" in rst
