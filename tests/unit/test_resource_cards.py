"""Resource cards: what a resource is for and its settings, as task cards give
for tasks."""

import pytest

from collectra import registry
from collectra.cards import resource_card, resource_summaries


def test_the_card_of_the_entity_lookup():
    card = resource_card("collectra.EntityLookup")
    assert card.type == "collectra.EntityLookup"
    assert card.summary
    assert card.package == "collectra"
    properties = card.settings["properties"]
    assert list(properties)[0] == "file"  # its own settings first
    assert "id_column" in properties and "description" in properties
    assert "name" not in properties
    assert card.settings["required"] == ["file"]
    assert card.example.startswith("genera_lookup:")


def test_every_resource_has_a_summary():
    summaries = resource_summaries()
    assert [s.type for s in summaries] == list(registry.resource_entries())
    assert all(s.summary for s in summaries)


def test_an_unknown_resource_says_so():
    with pytest.raises(registry.UnknownTask, match="No resource called"):
        resource_card("collectra.Nope")
