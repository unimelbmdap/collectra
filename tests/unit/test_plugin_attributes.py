"""A task another package registers is also an attribute of collectra."""

from importlib.metadata import EntryPoint

import pytest

import collectra
from collectra import registry
from collectra.utils import load_class_from_string


class PluggedIn:
    """A stand-in for a task class that another package provides."""


@pytest.fixture
def plugin(monkeypatch):
    """Register the stand-in as ``collectra.PluggedIn``, as a plugin package does."""
    entry = EntryPoint(
        "collectra.PluggedIn", f"{__name__}:PluggedIn", registry.TASK_GROUP
    )
    installed = registry._entry_points
    monkeypatch.setattr(
        registry,
        "_entry_points",
        lambda group: [entry] if group == registry.TASK_GROUP else installed(group),
    )
    yield entry
    vars(collectra).pop("PluggedIn", None)


def test_a_registered_task_is_an_attribute_of_collectra(plugin):
    assert collectra.PluggedIn is PluggedIn


def test_a_pipeline_file_can_name_a_registered_task_as_collectra_dot_its_name(plugin):
    assert load_class_from_string("collectra.PluggedIn") is PluggedIn


def test_an_unknown_name_is_still_an_attribute_error():
    with pytest.raises(AttributeError, match="NoSuchTask"):
        collectra.NoSuchTask
    assert not hasattr(collectra, "NoSuchTask")


def test_names_starting_with_an_underscore_never_ask_the_registry(monkeypatch):
    def fail(group):
        raise AssertionError("the registry was asked")

    monkeypatch.setattr(registry, "_entry_points", fail)
    assert not hasattr(collectra, "__wrapped__")
    assert not hasattr(collectra, "_private")


def test_a_registered_task_that_cannot_be_imported_says_what_is_missing(monkeypatch):
    broken = EntryPoint(
        "collectra.Broken", "no_such_module_anywhere:Broken", registry.TASK_GROUP
    )
    monkeypatch.setattr(
        registry,
        "_entry_points",
        lambda group: [broken] if group == registry.TASK_GROUP else [],
    )
    with pytest.raises(registry.TaskUnavailable, match="no_such_module_anywhere"):
        collectra.Broken


def test_the_built_in_names_do_not_use_the_registry(monkeypatch):
    def fail(group):
        raise AssertionError("the registry was asked")

    monkeypatch.setattr(registry, "_entry_points", fail)
    assert collectra.Image.__name__ == "Image"
