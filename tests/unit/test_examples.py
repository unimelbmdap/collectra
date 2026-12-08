"""The examples library: recipes, small complete pipelines that show how
several tasks are used together."""

from importlib.metadata import EntryPoint

import pytest

from collectra import registry
from collectra.pipelines.definition import PipelineDefinition
from collectra.tasks.metadata import RequirementKind

RECIPES = {
    "read-a-label",
    "find-then-read",
    "find-without-training",
    "classify-then-route",
    "match-to-a-list",
    "match-to-a-catalogue",
    "combine-many",
    "shared-settings",
}
# Problems a recipe may have where it is installed: it ships no trained model,
# and no API key.
SETUP_CHECKS = {"model", "api_key"}

PLUGIN = EntryPoint("other", "tests.unit.example_plugin", registry.EXAMPLE_GROUP)


@pytest.fixture
def with_plugin(monkeypatch):
    """The installed recipes, and those of another package."""
    installed = registry._entry_points

    def entry_points(group):
        found = installed(group)
        return [*found, PLUGIN] if group == registry.EXAMPLE_GROUP else found

    monkeypatch.setattr(registry, "_entry_points", entry_points)


def test_collectra_s_own_recipes_are_found():
    assert {example.name for example in registry.examples()} == RECIPES


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_a_recipe_says_what_it_is_for(name):
    example = registry.example(name)
    assert example.package == "collectra"
    assert example.title and example.summary and example.when_to_use
    assert example.folder.name == name


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_a_recipe_is_a_pipeline_that_works(name):
    definition = PipelineDefinition.load(registry.example(name).folder)
    found = definition.validate()
    assert [p for p in found if p.severity == "error"] == []
    assert {p.check for p in found} <= SETUP_CHECKS, found


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_a_recipe_uses_only_registered_tasks(name):
    example = registry.example(name)
    assert example.tasks()
    assert set(example.tasks()) <= set(registry.task_entries())


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_a_recipe_explains_itself_in_its_comments(name):
    text = registry.example(name).pipeline_text
    comments = [line for line in text.splitlines() if line.lstrip().startswith("#")]
    assert len(comments) >= 3


def test_what_a_recipe_uses_and_needs():
    example = registry.example("find-then-read")
    assert example.tasks() == ["collectra.ObjectDetectorRFDETR", "collectra.LLM"]
    kinds = [requirement.kind for requirement in example.requires()]
    assert RequirementKind.TRAINED_MODEL in kinds
    assert RequirementKind.API_KEY in kinds
    labels = [r.label for r in registry.example("classify-then-route").requires()]
    assert labels.count("GPU") == 1  # two tasks need one, said once
    assert "install collectra[sam3]" in labels and "install collectra[ml]" in labels


def test_the_recipes_are_listed_by_name():
    names = [example.name for example in registry.examples()]
    assert names == sorted(names)


def test_an_unknown_recipe_says_so():
    with pytest.raises(registry.UnknownExample, match="No example called 'nope'"):
        registry.example("nope")


def test_another_package_s_recipes_are_found(with_plugin):
    found = [(e.package, e.name) for e in registry.examples()]
    assert ("other", "read-a-label") in found
    assert ("collectra", "read-a-label") in found
    assert "not-a-recipe" not in {name for _, name in found}


def test_a_name_two_packages_use_needs_its_package(with_plugin):
    with pytest.raises(registry.UnknownExample, match="other/read-a-label"):
        registry.example("read-a-label")
    assert registry.example("other/read-a-label").package == "other"
    assert registry.example("collectra/read-a-label").package == "collectra"
    assert registry.example("find-then-read").package == "collectra"


def test_a_recipe_from_a_package_that_cannot_be_imported_is_left_out(monkeypatch):
    broken = EntryPoint("broken", "not_installed_package", registry.EXAMPLE_GROUP)
    monkeypatch.setattr(registry, "_entry_points", lambda group: [broken])
    with pytest.warns(UserWarning, match="not_installed_package"):
        assert registry.examples() == []


def test_a_recipe_file_that_is_not_right_says_where_it_is(tmp_path, monkeypatch):
    recipe = tmp_path / "recipes" / "broken"
    recipe.mkdir(parents=True)
    (recipe / "recipe.yaml").write_text("title: No summary\n")
    (tmp_path / "recipes" / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    entry = EntryPoint("mine", "recipes", registry.EXAMPLE_GROUP)
    monkeypatch.setattr(registry, "_entry_points", lambda group: [entry])
    with pytest.raises(registry.ExampleError, match="broken.*summary"):
        registry.examples()


def test_a_recipe_whose_task_is_not_installed_still_says_what_it_can(with_plugin):
    example = registry.example("other/read-a-label")
    assert example.tasks() == ["tests.unit.registry_plugin.ShoutText"]
    assert example.requires() == []  # ShoutText is not registered here
