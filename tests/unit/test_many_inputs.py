"""Many-to-one inputs: an input written ``name+`` gives a task all its artefacts at once.

Without the mark, a task runs once for each artefact (or each combination of
artefacts) of its inputs. With it, the task runs once with every artefact of
that input in a list, a ``Many``, which knows the input's name even when empty.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from collectra import Pipeline
from collectra.tasks.base import MANY, Many, Task, flatten_entry, split_input
from collectra.tasks.llms import LLM
from collectra.types.images import Image
from collectra.types.texts import Text
from tests.unit.scripted_llm import Scripted, prompt_parts, prompt_text
from tests.unit.test_pipeline_stages import files  # noqa: F401

THIS = "tests.unit.test_many_inputs"


def text(name: str, value: str, id: str | None = None, parents=()) -> Text:
    return Text(name=name, id=id or name, data=value, parents=list(parents))


def node(name: str, *items) -> SimpleNamespace:
    return SimpleNamespace(name=name, items={item.id: item for item in items})


class Takes(Task):
    """A task that can take a list of artefacts for an input."""

    accepts_many = True

    def run(self, *args):
        return None


# --- the mark ------------------------------------------------------------------


def test_the_mark_is_a_plus_after_the_name():
    assert MANY == "+"
    assert split_input("genus+") == ("genus", True)
    assert split_input("genus") == ("genus", False)
    assert split_input(" genus + ") == ("genus", True)


def test_a_task_knows_its_input_names_and_which_are_many():
    task = Takes("t", input=["primary_label", "genus+"])
    assert task.input_names == ["primary_label", "genus"]
    assert task.many_inputs == {"genus"}


def test_a_single_input_may_be_a_string():
    task = Takes("t", input="genus+")
    assert task.input_names == ["genus"]
    assert task.many_inputs == {"genus"}


def test_a_task_without_inputs_has_none():
    task = Takes("t")
    assert task.input_names == []
    assert task.many_inputs == set()


def test_many_is_a_list_with_the_input_name():
    many = Many("genus", [1, 2])
    assert many == [1, 2]
    assert many.name == "genus"
    assert Many("genus").name == "genus" and Many("genus") == []
    assert repr(Many("genus", [1])) == "Many('genus', [1])"


def test_an_entry_is_flattened_into_its_artefacts():
    a, b, c = text("x", "a", "x-1"), text("x", "b", "x-2"), text("y", "c")
    assert flatten_entry([c, Many("x", [a, b])]) == [c, a, b]


# --- preparing the inputs ---------------------------------------------------------


def test_all_the_artefacts_of_a_many_input_make_one_entry():
    a, b = text("genus", "A", "genus-1"), text("genus", "B", "genus-2")
    (entry,) = Takes("t", input="genus+").prepare_inputs([node("genus", a, b)])
    assert entry == [[a, b]]
    assert isinstance(entry[0], Many) and entry[0].name == "genus"


def test_entries_keep_the_order_of_the_inputs():
    a, b = text("genus", "A", "genus-1"), text("genus", "B", "genus-2")
    sheet = text("sheet", "S")
    task = Takes("t", input=["genus+", "sheet"])
    (entry,) = task.prepare_inputs([node("sheet", sheet), node("genus", a, b)])
    assert entry == [[a, b], sheet]


def test_a_task_still_runs_once_per_artefact_of_its_other_inputs():
    one, two = text("note", "1", "note-1"), text("note", "2", "note-2")
    a = text("genus", "A")
    task = Takes("t", input=["note", "genus+"])
    entries = task.prepare_inputs([node("note", one, two), node("genus", a)])
    assert entries == [[one, [a]], [two, [a]]]


def test_a_many_input_takes_only_the_artefacts_of_the_entry_they_belong_to():
    labels = [text("label", "L1", "label-1"), text("label", "L2", "label-2")]
    genus = [
        text("genus", "A", "genus-1", parents=["label-1"]),
        text("genus", "B", "genus-2", parents=["label-2"]),
        text("genus", "C", "genus-3", parents=["label-1"]),
    ]
    task = Takes("t", input=["label", "genus+"])
    entries = task.prepare_inputs([node("label", *labels), node("genus", *genus)])
    assert entries == [[labels[0], [genus[0], genus[2]]], [labels[1], [genus[1]]]]


def test_an_empty_many_input_is_given_as_an_empty_list():
    a = text("genus", "A")
    task = Takes("t", input=["genus+", "note+"])
    (entry,) = task.prepare_inputs([node("genus", a), node("note")])
    assert entry == [[a], []]
    assert entry[1].name == "note"


def test_a_many_input_that_is_missing_from_the_graph_is_an_empty_list():
    a = text("genus", "A")
    (entry,) = Takes("t", input=["genus+", "note+"]).prepare_inputs([node("genus", a)])
    assert entry == [[a], []]


def test_nothing_runs_when_every_input_is_empty():
    task = Takes("t", input=["genus+", "note"])
    assert task.prepare_inputs([node("genus"), node("note")]) == []


def test_inputs_without_the_mark_work_as_before():
    one, two = text("note", "1", "note-1"), text("note", "2", "note-2")
    task = Takes("t", input="note")
    assert task.prepare_inputs([node("note", one, two)]) == [[one], [two]]


def test_artefacts_that_do_not_belong_together_are_not_combined():
    labels = [text("label", "L1", "label-1"), text("label", "L2", "label-2")]
    genus = [
        text("genus", "A", "genus-1", parents=["label-1"]),
        text("genus", "B", "genus-2", parents=["label-2"]),
    ]
    task = Takes("t", input=["label", "genus"])
    entries = task.prepare_inputs([node("label", *labels), node("genus", *genus)])
    assert entries == [[labels[0], genus[0]], [labels[1], genus[1]]]


def test_a_task_must_say_how_it_runs():
    with pytest.raises(NotImplementedError):
        Task("t").run()


# --- the pipeline -----------------------------------------------------------------


class Split(Task):
    """Make one Text for each line of a page's text."""

    def run(self, image: Image) -> list[Text]:
        return [
            Text(name=self.get_output_name(), data=line)
            for line in ("first line", "second line")
        ]


class Join(Task):
    accepts_many = True

    def run(self, lines: Text, notes: Text | None = None) -> Text:
        values = [t() for t in lines] + [f"note: {t()}" for t in notes or []]
        return Text(name=self.get_output_name(), data=" + ".join(values))


class Refuses(Task):
    def run(self, lines: Text) -> Text:
        return Text(name=self.get_output_name(), data="")


def pipeline(tmp_path, second: dict) -> Pipeline:
    return Pipeline(
        "Many",
        "many",
        "0.1.0",
        path=str(tmp_path),
        first={"type": f"{THIS}.Split", "input": ["page"], "output": ["line"]},
        second={"input": ["line+"], "output": ["joined"], **second},
    )


def saved(tmp_path, key: str) -> list[dict]:
    data = yaml.safe_load((tmp_path / "input" / "a.many" / "results.yaml").read_text())
    return data[key] if isinstance(data[key], list) else [data[key]]


def test_the_graph_uses_the_name_without_the_mark(tmp_path):
    pipe = pipeline(tmp_path, {"type": f"{THIS}.Join"})
    pipe.connect()
    manager = pipe.node_manager
    assert manager.has_node("line") and not manager.has_node("line+")
    task = manager.resolve_node("second")
    assert [a.name for a in manager.get_parents_artefact(task)] == ["line"]


def test_the_task_keeps_the_input_as_written(tmp_path):
    pipe = pipeline(tmp_path, {"type": f"{THIS}.Join"})
    pipe.connect()
    task = pipe.node_manager.resolve_node("second").get_task()
    assert task.serialize()["input"] == ["line+"]


def test_a_task_that_cannot_take_a_list_says_so(tmp_path):
    with pytest.raises(ValueError, match=r"'second'.*cannot take.*'line\+'"):
        pipeline(tmp_path, {"type": f"{THIS}.Refuses"}).connect()


def test_the_task_runs_once_with_every_artefact(tmp_path, files):
    pipeline(tmp_path, {"type": f"{THIS}.Join"}).run(files=files[:1])
    (joined,) = saved(tmp_path, "joined")
    assert joined["data"] == "first line + second line"


def test_the_output_has_every_artefact_as_a_parent(tmp_path, files):
    pipeline(tmp_path, {"type": f"{THIS}.Join"}).run(files=files[:1])
    (joined,) = saved(tmp_path, "joined")
    assert joined["parents"] == [line["id"] for line in saved(tmp_path, "line")]


# --- the LLM task -----------------------------------------------------------------


def llm(**kwargs) -> LLM:
    return LLM(
        "summary", "m", template="Values:\n{genus}\nEnd", input="genus+", **kwargs
    )


def test_an_llm_can_take_a_list():
    assert LLM.accepts_many is True
    assert Task.accepts_many is False


def test_the_texts_of_a_list_are_joined_by_the_delimiter():
    genus = Many("genus", [text("genus", "Monograptus"), text("genus", "Isograptus")])
    content = llm().replace_inputs(*llm().get_pattern_matches()[::-1], genus)
    assert {"type": "text", "text": "Monograptus\n---\nIsograptus"} in content


def test_the_delimiter_can_be_set():
    task = llm(delimiter=" | ")
    genus = Many("genus", [text("genus", "A"), text("genus", "B")])
    content = task.replace_inputs(*task.get_pattern_matches()[::-1], genus)
    assert {"type": "text", "text": "A | B"} in content


def test_the_default_delimiter_is_a_rule_between_lines():
    assert llm().delimiter == "\n---\n"


def test_an_empty_list_fills_the_placeholder_with_an_empty_value():
    content = llm().replace_inputs(*llm().get_pattern_matches()[::-1], Many("genus"))
    assert {"type": "text", "text": "''"} in content


def test_the_images_of_a_list_are_given_one_by_one_with_the_delimiter_between(
    raw_img_path,
):
    first = Image(name="genus", id="genus-1", data=str(raw_img_path))
    second = Image(name="genus", id="genus-2", data=str(raw_img_path))
    task = llm()
    content = task.replace_inputs(
        *task.get_pattern_matches()[::-1], Many("genus", [first, second])
    )
    kinds = [block["type"] for block in content]
    assert kinds == ["text", "image", "text", "image", "text"]
    assert content[2] == {"type": "text", "text": "---"}


def test_a_list_counts_as_one_input_when_the_prompt_is_checked():
    task = llm()
    genus = Many("genus", [text("genus", "A"), text("genus", "B"), text("genus", "C")])
    task._build_messages((genus,))  # check_inputs raises if the count is off


def test_an_llm_in_a_pipeline_asks_once_with_every_value(tmp_path, files):
    fake = Scripted(reply=lambda prompt: "two lines")
    with patch.object(LLM, "llm", property(lambda self: fake)):
        pipeline(
            tmp_path,
            {"type": "collectra.LLM", "model": "m", "template": "Lines:\n{line}"},
        ).run(files=files[:1])
    (request,) = fake.requests
    assert "first line\n---\nsecond line" in prompt_text(request)
    (joined,) = saved(tmp_path, "joined")
    assert joined["data"] == "two lines"
    assert len(joined["parents"]) == 2


class NoNotes(Task):
    """Find no notes on the page."""

    def run(self, image: Image) -> list[Text]:
        return []


def test_a_task_still_runs_when_another_task_made_nothing_for_a_many_input(
    tmp_path, files
):
    pipe = Pipeline(
        "Many",
        "many",
        "0.1.0",
        path=str(tmp_path),
        first={"type": f"{THIS}.Split", "input": ["page"], "output": ["line"]},
        notes={"type": f"{THIS}.NoNotes", "input": ["page"], "output": ["note"]},
        second={
            "type": f"{THIS}.Join",
            "input": ["line+", "note+"],
            "output": ["joined"],
        },
    )
    pipe.run(files=files[:1])
    (joined,) = saved(tmp_path, "joined")
    assert joined["data"] == "first line + second line"  # and no notes


def notes_pipeline(tmp_path) -> Pipeline:
    return Pipeline(
        "Many",
        "many",
        "0.1.0",
        path=str(tmp_path),
        first={"type": f"{THIS}.Split", "input": ["page"], "output": ["line"]},
        notes={"type": f"{THIS}.NoNotes", "input": ["page"], "output": ["note"]},
        second={
            "type": f"{THIS}.Join",
            "input": ["line+", "note+"],
            "output": ["joined"],
        },
    )


def test_run_alone_a_task_takes_a_many_input_missing_from_the_results_as_empty(
    tmp_path, files
):
    # Saved results keep no node for an output that was empty, so a page
    # whose notes were never found has no note node at all.
    notes_pipeline(tmp_path).run("first", single=True, files=files[:1])
    page = str(tmp_path / "input" / "a.many")
    notes_pipeline(tmp_path).run("second", single=True, files=[page])
    (joined,) = saved(tmp_path, "joined")
    assert joined["data"] == "first line + second line"


def test_run_alone_a_task_still_waits_for_its_other_inputs(tmp_path, files):
    pipe = Pipeline(
        "Many",
        "many",
        "0.1.0",
        path=str(tmp_path),
        first={"type": f"{THIS}.Split", "input": ["page"], "output": ["line"]},
        notes={"type": f"{THIS}.Split", "input": ["page"], "output": ["note"]},
        second={
            "type": f"{THIS}.Join",
            "input": ["line+", "note"],
            "output": ["joined"],
        },
    )
    pipe.run("first", single=True, files=files[:1])
    page = str(tmp_path / "input" / "a.many")
    pipe.run("second", single=True, files=[page])
    data = yaml.safe_load((tmp_path / "input" / "a.many" / "results.yaml").read_text())
    assert "joined" not in data
