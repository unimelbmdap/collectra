"""The task registry: tasks found through the ``collectra.tasks`` entry points."""

import subprocess
import sys
import textwrap
from importlib.metadata import EntryPoint

import pytest

import collectra.tasks
from collectra import registry
from collectra.resources.base import Resource
from collectra.tasks.base import Task
from collectra.utils import load_class_from_string
from tests.unit.registry_plugin import ShoutText

PLUGIN = EntryPoint(
    "tests.unit.registry_plugin.ShoutText",
    "tests.unit.registry_plugin:ShoutText",
    registry.TASK_GROUP,
)


def public_task_names() -> set[str]:
    """The tasks ``collectra.tasks`` exports, without former names or base classes."""
    names = set()
    for name in collectra.tasks.__all__:
        value = getattr(collectra.tasks, name)
        if not (isinstance(value, type) and issubclass(value, Task)):
            continue
        if value.__name__ != name or value.run is Task.run:
            continue  # a former name, or a base class with no run of its own
        names.add(f"collectra.{name}")
    return names


@pytest.fixture
def with_plugin(monkeypatch):
    """The installed entry points, and one from another package."""
    installed = registry._entry_points

    def entry_points(group):
        found = installed(group)
        return [*found, PLUGIN] if group == registry.TASK_GROUP else found

    monkeypatch.setattr(registry, "_entry_points", entry_points)


def test_every_public_task_is_registered():
    assert set(registry.task_entries()) == public_task_names()


def test_former_names_are_not_registered():
    assert "collectra.ObjectDetectionRFDETR" not in registry.task_entries()


@pytest.mark.parametrize("name", sorted(public_task_names()))
def test_a_task_is_registered_by_the_type_a_pipeline_file_gives_it(name):
    assert registry.load_task(name) is load_class_from_string(name)


@pytest.mark.parametrize("name", ["collectra.EntityLookup", "collectra.GeoConverter"])
def test_the_resources_are_registered(name):
    loaded = registry.load_resource(name)
    assert issubclass(loaded, Resource)
    assert loaded is load_class_from_string(name)


def test_the_registered_resources():
    assert list(registry.resource_entries()) == [
        "collectra.EntityLookup",
        "collectra.GeoConverter",
    ]


def test_entries_are_in_name_order():
    names = list(registry.task_entries())
    assert names == sorted(names)


def test_listing_the_tasks_imports_none_of_them():
    script = textwrap.dedent(
        """
        import sys
        from collectra import registry
        assert registry.task_entries()
        loaded = [name for name in sys.modules if name.startswith('collectra.tasks.')]
        assert not loaded, loaded
        assert 'torch' not in sys.modules
    """
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_a_task_from_another_package_is_found(with_plugin):
    assert "tests.unit.registry_plugin.ShoutText" in registry.task_entries()
    assert registry.load_task("tests.unit.registry_plugin.ShoutText") is ShoutText


def test_an_unknown_task_says_so():
    with pytest.raises(registry.UnknownTask, match="No task called 'collectra.Nope'"):
        registry.load_task("collectra.Nope")


def test_an_unknown_resource_says_so():
    with pytest.raises(registry.UnknownTask, match="No resource called 'Nope'"):
        registry.load_resource("Nope")


def test_a_task_whose_package_is_missing_says_what_to_install(monkeypatch):
    broken = EntryPoint("other.Broken", "not_installed_package.tasks:Broken", "x")
    monkeypatch.setattr(registry, "_entry_points", lambda group: [broken])
    with pytest.raises(registry.TaskUnavailable) as error:
        registry.load_task("other.Broken")
    assert "other.Broken" in str(error.value)
    assert "not_installed_package" in str(error.value)


def test_the_package_a_task_comes_from():
    assert registry.task_package("collectra.LLM") == "collectra"


def test_a_task_with_no_package_has_an_empty_package_name(with_plugin):
    # An entry point made in code, as here, belongs to no installed package.
    assert registry.task_package("tests.unit.registry_plugin.ShoutText") == ""


def test_a_task_can_be_found_by_its_full_type():
    assert registry.resolve_task("collectra.LLM") == "collectra.LLM"


def test_a_task_can_be_found_by_its_class_name_alone():
    assert registry.resolve_task("LLM") == "collectra.LLM"


def test_a_class_name_two_packages_give_names_both(monkeypatch):
    twins = [
        EntryPoint("one.Reader", "one:Reader", registry.TASK_GROUP),
        EntryPoint("two.Reader", "two:Reader", registry.TASK_GROUP),
    ]
    monkeypatch.setattr(registry, "_entry_points", lambda group: twins)
    with pytest.raises(registry.UnknownTask, match="one.Reader.*two.Reader"):
        registry.resolve_task("Reader")


def test_finding_an_unknown_task_says_so():
    with pytest.raises(registry.UnknownTask, match="No task called 'Nope'"):
        registry.resolve_task("Nope")


def test_the_package_of_an_unknown_task_says_so():
    with pytest.raises(registry.UnknownTask, match="No task called 'Nope'"):
        registry.task_package("Nope")
