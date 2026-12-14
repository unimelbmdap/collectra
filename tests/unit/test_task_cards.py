"""Task cards: what Claude, or a person, is told about each kind of task."""

import json

import pytest
import yaml

from collectra import registry
from collectra.cards import TaskCard, TaskSummary, task_card, task_summary
from collectra.tasks.metadata import Requirement, RequirementKind, TaskCategory
from collectra.utils import load_class_from_string
from tests.unit.registry_plugin import ShoutText, Undocumented
from tests.unit.test_task_registry import public_task_names

TASKS = sorted(public_task_names())
ARTEFACT_TYPES = {
    "Image",
    "ImageCrop",
    "ImageSegmentation",
    "Text",
    "Link",
    "Geolocation",
}


@pytest.fixture(scope="module")
def cards() -> dict[str, TaskCard]:
    return {name: task_card(name) for name in TASKS}


@pytest.mark.parametrize("name", TASKS)
def test_every_task_has_its_own_docstring(name):
    """Not one inherited from a base class, which would describe the wrong task."""
    assert registry.load_task(name).__dict__.get("__doc__")


@pytest.mark.parametrize("name", TASKS)
def test_every_task_has_a_category(name, cards):
    assert cards[name].category != TaskCategory.OTHER


@pytest.mark.parametrize("name", TASKS)
def test_every_task_says_what_it_takes_and_makes(name, cards):
    card = cards[name]
    assert card.inputs and set(card.inputs) <= ARTEFACT_TYPES
    assert card.outputs and set(card.outputs) <= ARTEFACT_TYPES


@pytest.mark.parametrize("name", TASKS)
def test_every_example_is_one_entry_that_makes_the_task(name, cards):
    example = yaml.safe_load(cards[name].example)
    assert isinstance(example, dict) and len(example) == 1
    [(task_name, settings)] = example.items()
    task_class = load_class_from_string(settings.pop("type"))
    assert task_class is registry.load_task(name)
    task_class(task_name, **settings)


@pytest.mark.parametrize("name", TASKS)
def test_every_card_can_be_sent_as_json(name, cards):
    json.loads(cards[name].model_dump_json())


def test_a_card_of_an_llm(cards):
    card = cards["collectra.LLM"]
    assert card.type == "collectra.LLM"
    assert card.package == "collectra"
    assert card.inputs == ["Text", "Image"]
    assert card.outputs == ["Text"]
    assert card.takes_many is True
    assert card.category == TaskCategory.EXTRACT_FIELDS
    kinds = {requirement.kind for requirement in card.requires}
    assert {RequirementKind.API_KEY, RequirementKind.COSTS_MONEY} <= kinds


def test_a_card_of_a_detector(cards):
    card = cards["collectra.ObjectDetectorRFDETR"]
    assert card.inputs == ["Image"]
    assert card.outputs == ["ImageCrop"]
    assert card.takes_many is False
    assert card.category == TaskCategory.FIND_REGIONS
    assert RequirementKind.TRAINED_MODEL in {r.kind for r in card.requires}
    threshold = card.settings["properties"]["threshold"]
    assert threshold["type"] == "number"


def test_the_settings_leave_out_the_name_and_runtime_wiring(cards):
    properties = cards["collectra.ObjectDetectorRFDETR"].settings["properties"]
    assert not {"name", "pipeline", "context"} & set(properties)


def test_the_card_of_a_task_from_another_package():
    card = task_card(ShoutText)
    assert card.type == "tests.unit.registry_plugin.ShoutText"
    assert card.summary == "Turn each text into capitals."
    assert card.details == "It stands for a task installed from another package."
    assert card.category == TaskCategory.TIDY_TEXT
    assert card.requires == [Requirement.install("shout-text")]
    assert card.inputs == ["Text"] and card.outputs == ["Text"]
    exclamation = card.settings["properties"]["exclamation"]
    assert exclamation["description"] == "Add an exclamation mark."
    assert exclamation["default"] is False
    assert card.package == ""


def test_a_task_with_nothing_said_about_it_still_has_a_card():
    card = task_card(Undocumented)
    assert card.category == TaskCategory.OTHER
    assert card.requires == [] and card.example == ""
    assert card.details == ""


def test_a_summary_is_the_short_form_of_a_card():
    summary = task_summary("collectra.LLM")
    assert isinstance(summary, TaskSummary)
    card = task_card("collectra.LLM")
    assert summary.type == card.type and summary.summary == card.summary
    assert summary.category == card.category and summary.requires == card.requires


def test_requirements_read_as_short_labels():
    assert Requirement.install("collectra[ml]").label == "install collectra[ml]"
    assert Requirement.api_key("an LLM provider").label == "API key"
    assert Requirement.costs_money("per page").label == "costs money"
    assert Requirement.gpu("needs CUDA").label == "GPU"
    assert Requirement.trained_model("train it").label == "trained model"


def test_a_card_of_a_registered_class_has_its_registered_type():
    assert task_card(registry.load_task("collectra.LLM")).type == "collectra.LLM"


def test_a_setting_with_no_json_form_is_left_open():
    from tests.unit.registry_plugin import WithEngine

    engine = task_card(WithEngine).settings["properties"]["engine"]
    assert {"type": "null"} in engine["anyOf"]


# --- settings declared as described fields (phase 1e) ------------------------------

# Every task declares its settings as fields with descriptions.
DECLARED = TASKS
DETECTOR_SETTINGS = {"model", "threshold", "resolution", "epochs", "orient"}
WIRING = {"type", "input", "output"}

# Settings each task must list on its card, beyond the ones every task has.
OWN_SETTINGS = {
    "collectra.LLM": {
        "model",
        "template",
        "preamble",
        "system",
        "temperature",
        "max_tokens",
        "cache",
        "batch",
        "tools",
        "max_tool_calls",
        "answer_from",
        "delimiter",
    },
    "collectra.LLMCanonicaliser": {"model", "template", "entities", "count"},
    "collectra.ObjectDetectorDETR": DETECTOR_SETTINGS,
    "collectra.ObjectDetectorRFDETR": DETECTOR_SETTINGS,
    "collectra.ObjectDetectorSam3": DETECTOR_SETTINGS | {"prompt", "prompts"},
    "collectra.ObjectDetectorYOLO": DETECTOR_SETTINGS | {"iou", "singletons"},
    "collectra.ImageClassifierHuggingFace": {"model"},
    "collectra.ImageClassifierTorchvision": {"model", "fusion"},
    "collectra.ImageClassifierYOLO": {"model"},
    "collectra.ImageSegmenterRFDETR": {"model", "threshold", "device", "resolution"},
    "collectra.ImageSegmenterSam3": {"model", "prompt", "prompts", "threshold"},
    "collectra.ImageSegmenterYOLO": {"model", "threshold", "device", "resolution"},
    "collectra.ImageOrienter": {"model"},
    "collectra.ConcatenateText": {"separator", "collective"},
    "collectra.LineDetectorRLSA": {"deskew", "max_skew_degrees", "padding_fraction"},
    "collectra.LineDetectorSurya": {"merge_horizontal", "min_height"},
    "collectra.OCRHuggingFace": {"model", "prompt", "max_new_tokens", "device"},
    "collectra.OCRSuraya": {"output_extension"},
}


@pytest.mark.parametrize("name", DECLARED)
def test_runtime_state_is_not_listed_as_a_setting(name, cards):
    assert "original_model_path" not in cards[name].settings["properties"]


@pytest.mark.parametrize("name", DECLARED)
def test_every_setting_is_described(name, cards):
    properties = cards[name].settings["properties"]
    undescribed = [
        key for key, value in properties.items() if not value.get("description")
    ]
    assert not undescribed


@pytest.mark.parametrize("name", DECLARED)
def test_an_example_uses_only_declared_settings(name, cards):
    [settings] = yaml.safe_load(cards[name].example).values()
    assert set(settings) - WIRING <= set(cards[name].settings["properties"])


@pytest.mark.parametrize("name", DECLARED)
def test_settings_are_described_on_the_fields_not_the_docstring(name, cards):
    assert "Attributes:" not in cards[name].details


@pytest.mark.parametrize("name", sorted(OWN_SETTINGS))
def test_a_card_lists_the_task_s_own_settings(name, cards):
    assert OWN_SETTINGS[name] <= set(cards[name].settings["properties"])


@pytest.mark.parametrize("name", sorted(registry.resource_entries()))
def test_every_resource_setting_is_described(name):
    fields = registry.load_resource(name).model_fields
    assert not [
        key for key, field in fields.items() if key != "name" and not field.description
    ]


@pytest.mark.parametrize("name", sorted(registry.resource_entries()))
def test_resource_settings_are_described_on_the_fields_not_the_docstring(name):
    assert "For a table:" not in (registry.load_resource(name).__doc__ or "")


def test_a_task_s_own_settings_come_before_those_every_task_has(cards):
    names = list(cards["collectra.LLM"].settings["properties"])
    assert names.index("model") < names.index("collective")
    assert names.index("template") < names.index("collective")


def test_a_card_says_which_settings_must_be_given(cards):
    assert cards["collectra.LLM"].settings["required"] == ["model"]


@pytest.mark.parametrize("name", TASKS)
def test_every_setting_has_a_type(name, cards):
    from collectra.cards import setting_type

    properties = cards[name].settings["properties"]
    untyped = [key for key, value in properties.items() if "any" in setting_type(value)]
    assert not untyped
