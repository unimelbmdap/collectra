"""The canonicaliser finds candidates with BM25, then asks the LLM."""

import pytest

from collectra.tasks.canonicalisers import LLMCanonicaliser
from collectra.types.texts import Text
from tests.unit.scripted_llm import Scripted, prompt_parts


def prompt(model, request=0) -> str:
    """The text of a request's prompt, its parts on separate lines."""
    return "\n".join(
        p for p in prompt_parts(model.requests[request]) if isinstance(p, str)
    )


# --- LLMCanonicaliser --------------------------------------------------------------


def test_the_canonicaliser_puts_its_entities_into_the_prompt():
    model = Scripted(["Acacia"])
    task = LLMCanonicaliser(
        "genus_canonical",
        "m",
        entities="Acacia,Banksia",
        template="Read: {genus}\nChoose from: {entities}",
    )
    task.__dict__["llm"] = model
    result = task.run(Text(name="genus", data="Acaca"))
    assert result() == "Acacia"
    assert prompt_parts(model.requests[0]) == [
        "Read:",
        "Acaca",
        "Choose from:",
        "Acacia, Banksia",
    ]


@pytest.fixture
def genera(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "genera.txt"
    path.write_text(
        "Monograptus\nClimacograptus\n\nDidymograptus\nOrthograptus\nMonograptus\n"
    )
    return path


def canonicaliser(entities, model, **kwargs):
    task = LLMCanonicaliser(
        "genus_canonicaliser",
        "m",
        entities=str(entities),
        template="Entities:\n{entities}\n\nDraft text:\n{genus_draft}",
        **kwargs,
    )
    task.__dict__["llm"] = model
    return task


def test_the_canonicaliser_offers_the_closest_entities_from_its_file(genera):
    model = Scripted(["Monograptus"])
    task = canonicaliser(genera, model, count=3)
    result = task.run(Text(name="genus_draft", data="Monograptas"))
    assert result() == "Monograptus"
    entities = prompt_parts(model.requests[0])[1].split(", ")
    assert entities[0] == "Monograptus"
    assert len(entities) == 2


def test_an_entity_listed_twice_is_offered_once_with_both_lines(genera):
    task = canonicaliser(genera, Scripted([]))
    found = task.retrieve_entities("Monograptus")
    assert found["Monograptus"] == ["0", "4"]


def test_the_entity_file_is_indexed_once_and_nothing_is_written(genera, tmp_path):
    task = canonicaliser(genera, Scripted([]))
    task.retrieve_entities("Monograptus")
    index = task._index
    genera.write_text("Changed\n")
    task.retrieve_entities("Orthograptus")
    assert task._index is index
    assert sorted(p.name for p in tmp_path.iterdir()) == ["genera.txt"]


def test_a_draft_that_matches_nothing_offers_no_entities(genera):
    model = Scripted(["''"])
    task = canonicaliser(genera, model)
    assert task.run(Text(name="genus_draft", data="zzz"))() == ""
    assert "graptus" not in prompt(model)


def test_the_old_embedding_model_setting_is_accepted_and_ignored(genera):
    task = canonicaliser(genera, Scripted([]), embedding_model="text-embedding-3-large")
    assert "Monograptus" in task.retrieve_entities("Monograptus")


def test_entities_can_be_a_list():
    task = LLMCanonicaliser("genus_canonical", "m", entities=["Acacia", "Banksia"])
    assert task.entities == ["Acacia", "Banksia"]


def test_entities_can_be_a_file(tmp_path):
    names = tmp_path / "genera.txt"
    names.write_text("Acacia\n")
    task = LLMCanonicaliser("genus_canonical", "m", entities=str(names))
    assert task.entities == names


def test_a_file_name_that_is_not_there_yet_is_still_a_file():
    task = LLMCanonicaliser("genus_canonical", "m", entities="genera.txt")
    assert str(task.entities) == "genera.txt" and not isinstance(task.entities, list)
