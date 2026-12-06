"""An LLM's answer can be held to the ids of a lookup table (``answer_from``)."""

import logging

import pandas as pd
import pytest

from collectra import Pipeline
from collectra.tasks.llms import LLM
from collectra.types.texts import Text
from tests.unit.scripted_llm import Scripted, answer, lookup

TAXA = pd.DataFrame(
    {
        "IRN": [19037, 18903, 18788],
        "Genus": ["Adelograptus", "Adelograptus", "Didymograptus"],
        "Species": ["antiquus", "victoriae", None],
    }
)


def build(tmp_path, replies=(), tools=None, **llm):
    TAXA.to_csv(tmp_path / "taxa.csv", index=False)
    (tmp_path / "genera.txt").write_text("Adelograptus\nDidymograptus\n")
    reader = {
        "type": "collectra.LLM",
        "model": "m",
        "template": "{note}",
        "input": "note",
        "output": "taxon_irn",
        "answer_from": "taxa_lookup",
        **llm,
    }
    if tools is not None:
        reader["tools"] = tools
    pipeline = Pipeline(
        "Ids",
        "ids",
        "0.1.0",
        path=str(tmp_path),
        taxa_lookup={
            "type": "collectra.EntityLookup",
            "file": "taxa.csv",
            "id_column": "IRN",
        },
        genera_lookup={"type": "collectra.EntityLookup", "file": "genera.txt"},
        reader=reader,
    )
    pipeline.connect()
    task = pipeline.node_manager.resolve_node("reader").get_task()
    task.__dict__["llm"] = Scripted(list(replies))
    return pipeline, task


def note(text="Adelograptus victoriae"):
    return Text(name="note", data=text)


# --- the option ---------------------------------------------------------------------


def test_answer_from_defaults_to_none():
    assert LLM("t", "m", template="x").answer_from is None


def test_the_lookup_answered_from_is_one_of_the_tools():
    task = LLM("t", "m", template="x", answer_from="taxa")
    assert task.tools == ["taxa"]
    task = LLM("t", "m", template="x", tools=["genera", "taxa"], answer_from="taxa")
    assert task.tools == ["genera", "taxa"]


def test_answer_from_needs_a_single_output():
    with pytest.raises(ValueError, match="answer_from.*one output"):
        LLM("t", "m", template="x", output=["a", "b"], answer_from="taxa")


def test_an_unknown_lookup_is_refused_when_the_pipeline_connects(tmp_path):
    with pytest.raises(ValueError, match="unknown tool 'nothing'"):
        build(tmp_path, answer_from="nothing")


def test_a_lookup_without_ids_is_refused_when_the_pipeline_connects(tmp_path):
    with pytest.raises(ValueError, match="answer_from.*genera_lookup.*id_column"):
        build(tmp_path, answer_from="genera_lookup")


# --- the answer ---------------------------------------------------------------------


def test_an_id_from_the_lookup_is_kept(tmp_path):
    _, task = build(
        tmp_path, [lookup("victoriae", name="taxa_lookup"), answer("18903")]
    )
    result = task.run(note())
    assert result() == "18903" and result.name == "taxon_irn"


@pytest.mark.parametrize(
    "reply", ["18903", " 18903\n", '"18903"', "'18903'", "IRN 18903", "irn: 18903."]
)
def test_an_id_is_read_through_quotes_and_its_column_name(tmp_path, reply):
    _, task = build(tmp_path, [answer(reply)])
    assert task.run(note())() == "18903"


@pytest.mark.parametrize("reply", ['""', "none", "None.", "N/A", "null", "-"])
def test_no_match_is_an_empty_answer(tmp_path, reply, caplog):
    _, task = build(tmp_path, [answer(reply)])
    with caplog.at_level(logging.WARNING):
        assert task.run(note())() == ""
    assert "not an id" not in caplog.text


@pytest.mark.parametrize("reply", ["99999", "Adelograptus victoriae", "18903 or 19037"])
def test_an_answer_that_is_not_an_id_is_empty_and_logged(tmp_path, reply, caplog):
    _, task = build(tmp_path, [answer(reply)])
    with caplog.at_level(logging.WARNING):
        assert task.run(note())() == ""
    assert "reader" in caplog.text and "not an id" in caplog.text
    assert "taxa_lookup" in caplog.text


def test_the_model_can_call_the_lookup(tmp_path):
    _, task = build(
        tmp_path,
        [lookup("victoriae", name="taxa_lookup"), answer("18903")],
        tools=["genera_lookup"],
    )
    assert task.tools == ["genera_lookup", "taxa_lookup"]
    assert task.run(note())() == "18903"
    assert task.llm.function_tools[0] == ["genera_lookup", "taxa_lookup"]


def test_the_preamble_says_to_answer_with_an_id_or_nothing():
    task = LLM("t", "m", template="x", answer_from="taxa")
    assert "taxa" in task.preamble and '""' in task.preamble
    assert "Do not guess" in task.preamble
    task = LLM("t", "m", template="x", preamble="Find the taxon.", answer_from="taxa")
    assert task.preamble.startswith("Find the taxon.\n\n")
    assert LLM("t", "m", template="x", preamble="P").preamble == "P"
