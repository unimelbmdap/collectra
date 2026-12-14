"""LLMClassifier: a language model picks one class for an image, made a Link."""

import pytest
import yaml
from PIL import Image as PILImage
from pydantic_ai.messages import ModelResponse, ToolCallPart

from collectra.commons import TaskContext
from collectra.tasks.llms import (
    LLM,
    LLMClassifier,
    LLMTask,
    StructuredOutputUnsupported,
)
from collectra.tasks.metadata import TaskCategory
from collectra.types.images import Image
from collectra.types.links import Link
from collectra.types.texts import Text
from tests.unit.scripted_llm import USAGE, Scripted, prompt_text
from utils.get_types import get_param_types, get_return_type, unpack_types

CLASSES = ["hourglass_confirmed", "hourglass_false_positive"]


def choose(choice, reason="", id="c1"):
    """A reply that gives the classification."""
    fields = {"choice": choice}
    if reason:
        fields["reason"] = reason
    return ModelResponse(
        parts=[ToolCallPart("Classification", fields, tool_call_id=id)], usage=USAGE
    )


def classifier(model=None, **kwargs):
    kwargs.setdefault("input", "hourglass")
    kwargs.setdefault("output", CLASSES)
    task = LLMClassifier("hourglass_checker", "m", **kwargs)
    task.__dict__["llm"] = model or Scripted([choose("hourglass_confirmed")])
    return task


@pytest.fixture
def crop(tmp_path):
    path = tmp_path / "crop.png"
    PILImage.new("RGB", (20, 30), "white").save(path)
    return Image(name="hourglass", id="hourglass", data=path)


# --- what it is ----------------------------------------------------------------


def test_it_shares_the_llm_base_with_the_text_task():
    assert issubclass(LLMClassifier, LLMTask)
    assert issubclass(LLM, LLMTask)
    assert not issubclass(LLMClassifier, LLM)
    assert LLMClassifier.category == TaskCategory.CLASSIFY


def test_it_takes_images_or_texts_and_makes_links():
    assert unpack_types(LLMClassifier.run, get_return_type) == {"return": Link}
    assert unpack_types(LLMClassifier.run, get_param_types) == {"args": (Image, Text)}


def test_it_is_registered_by_its_short_name():
    import collectra
    from collectra.pipelines.definition import load_type

    assert collectra.LLMClassifier is LLMClassifier
    assert load_type("collectra.LLMClassifier") is LLMClassifier


# --- classifying ---------------------------------------------------------------


def test_the_chosen_class_links_to_the_image(crop):
    model = Scripted([choose("hourglass_false_positive", "It is a clock.")])
    link = classifier(model).run(crop)
    assert isinstance(link, Link)
    assert link.name == "hourglass_false_positive"
    assert link.target is crop
    assert link.reason == "It is a clock."


def test_the_image_reaches_the_model(crop):
    model = Scripted([choose("hourglass_confirmed")])
    classifier(model, template="Is this an hourglass? {hourglass}").run(crop)
    assert model.requests[0][0].parts[0].content[0] == "Is this an hourglass?"
    assert prompt_text(model.requests[0]) == "Is this an hourglass?"


def test_an_answer_that_is_not_a_class_is_sent_back_to_the_model(crop):
    model = Scripted([choose("clock", id="c1"), choose("hourglass_confirmed", id="c2")])
    link = classifier(model).run(crop)
    assert link.name == "hourglass_confirmed"
    assert len(model.requests) == 2


def test_the_answer_form_allows_only_the_classes():
    schema = classifier().output_model.model_json_schema()
    assert schema["properties"]["choice"]["enum"] == CLASSES
    assert schema["required"] == ["choice"]
    assert "reason" in schema["properties"]


def test_the_model_is_told_the_classes_and_their_descriptions(crop):
    model = Scripted([choose("hourglass_confirmed")])
    task = classifier(
        model,
        system="You are an art historian.\n",
        classes={
            "hourglass_confirmed": "A sandglass of any style.",
            "hourglass_false_positive": "Anything else, such as a clock or vase.",
        },
    )
    task.run(crop)
    instructions = model.requests[0][0].instructions
    assert instructions.startswith(
        "You are an art historian.\n\nAnswer with exactly one of these classes:\n"
    )
    assert "- hourglass_confirmed: A sandglass of any style." in instructions
    assert (
        "- hourglass_false_positive: Anything else, such as a clock or vase."
        in instructions
    )


def test_a_class_without_a_description_is_listed_by_its_name(crop):
    model = Scripted([choose("hourglass_confirmed")])
    task = classifier(model, classes={"hourglass_confirmed": "A sandglass."})
    task.run(crop)
    instructions = model.requests[0][0].instructions
    assert "- hourglass_confirmed: A sandglass." in instructions
    assert "- hourglass_false_positive\n" in instructions + "\n"


def test_without_reasons_the_form_has_no_reason_and_the_link_none(crop):
    model = Scripted([choose("hourglass_confirmed")])
    task = classifier(model, reason=False)
    assert "reason" not in task.output_model.model_json_schema()["properties"]
    link = task.run(crop)
    assert not hasattr(link, "reason")


def test_an_empty_reason_is_not_kept(crop):
    link = classifier(Scripted([choose("hourglass_confirmed", "")])).run(crop)
    assert not hasattr(link, "reason")


def test_without_a_template_the_prompt_is_made_from_the_inputs(crop):
    task = classifier(input=["hourglass", "title"])
    assert task.template == (
        "Classify this hourglass.\n\n{hourglass}\n\nIts title, for context:\n{title}"
    )


def test_the_link_goes_to_the_first_input_given_on_its_own(crop):
    model = Scripted([choose("hourglass_confirmed")])
    task = classifier(model, input=["title", "hourglass"])
    link = task.run(Text(name="title", data="Vanitas"), crop)
    assert link.target.name == "title"


def test_a_model_that_cannot_fill_a_form_is_refused(crop):
    task = classifier(Scripted([], supports_tools=False))
    with pytest.raises(StructuredOutputUnsupported, match="hourglass_checker"):
        task.run(crop)


def test_its_usage_is_recorded(crop, tmp_path):
    task = classifier()
    usage_file = tmp_path / "not-yet" / "usage.yaml"
    task.context = TaskContext(usage_file=usage_file)
    task.run(crop)
    usage = yaml.safe_load(usage_file.read_text())["hourglass_checker"]
    assert usage["requests"] == 1
    assert usage["input_tokens"] == 3


def test_prefetched_answers_are_used_without_asking_again(crop):
    model = Scripted([choose("hourglass_false_positive")])
    task = classifier(model)
    task.prefetch([[crop]])
    link = task.run(crop)
    assert link.name == "hourglass_false_positive"
    assert len(model.requests) == 1


# --- settings that do not fit ----------------------------------------------------


def test_it_needs_two_classes_at_least():
    with pytest.raises(ValueError, match="at least two"):
        LLMClassifier("c", "m", input="x", output="only_one")


def test_a_description_must_be_for_one_of_its_classes():
    with pytest.raises(ValueError, match="'clock' is not one of its outputs"):
        LLMClassifier("c", "m", input="x", output=CLASSES, classes={"clock": "?"})


def test_it_needs_an_input_given_on_its_own(crop):
    task = classifier(Scripted([choose("hourglass_confirmed")]))
    with pytest.raises(ValueError, match="an input to link"):
        task._link_target(())


# --- the link keeps its reason when saved ----------------------------------------


def test_a_links_extra_fields_are_saved_and_loaded(crop):
    link = Link(name="hourglass_confirmed", target=crop, reason="Two bulbs of sand.")
    saved = link.serialize()
    assert saved["reason"] == "Two bulbs of sand."
    assert Link(name="hourglass_confirmed", **saved).reason == "Two bulbs of sand."


def test_a_link_without_extra_fields_saves_as_before(crop):
    saved = Link(name="hourglass_confirmed", target=crop).serialize()
    assert set(saved) <= {"type", "id", "parents"}


def test_the_base_leaves_the_form_of_the_answer_to_its_subclasses():
    with pytest.raises(NotImplementedError):
        LLMTask("t", "m", template="x")._output_type(True)


def test_without_inputs_or_a_template_there_is_no_prompt(crop):
    task = LLMClassifier("c", "m", output=CLASSES)
    assert task.template == ""
    with pytest.raises(ValueError, match="has no prompt"):
        task.run(crop)
