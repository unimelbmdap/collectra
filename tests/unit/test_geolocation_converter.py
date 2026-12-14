"""The GeolocationConverter task: a label's coordinates, as text, made into a
Geolocation by the GeoConverter; a model, with the converter as its tool, only
for what the converter cannot read alone."""

import logging
from unittest.mock import patch

import pytest
import yaml
from pydantic_ai.messages import ModelResponse, ToolCallPart

import collectra
from collectra import Pipeline
from collectra.tasks.base import Task
from collectra.tasks.geolocation import GeolocationConverter
from collectra.types.geolocation import Geolocation
from collectra.types.images import Image
from collectra.types.texts import Text
from collectra.utils import load_class_from_string
from tests.unit.scripted_llm import USAGE, Scripted, prompt_parts
from tests.unit.test_pipeline_stages import files  # noqa: F401

THIS = "tests.unit.test_geolocation_converter"


def prompt_text(messages) -> str:
    """The whole opening prompt's text."""
    return "\n".join(part for part in prompt_parts(messages) if isinstance(part, str))


def convert(text, id="t1", **args) -> ModelResponse:
    """A reply that calls the converter."""
    return ModelResponse(
        parts=[ToolCallPart("geo_converter", {"text": text, **args}, tool_call_id=id)],
        usage=USAGE,
    )


def build(tmp_path, replies=None, converter_settings=None, **settings):
    task = {
        "type": "collectra.GeolocationConverter",
        "input": ["geolocation", "locality"],
        "output": "geolocation_decimal",
        "converter": "geo_converter",
        **settings,
    }
    pipeline = Pipeline(
        "Places",
        "plc",
        "0.1.0",
        path=str(tmp_path),
        geo_converter={"type": "collectra.GeoConverter", **(converter_settings or {})},
        genera={"type": "collectra.EntityLookup", "file": "genera.txt"},
        converter=task,
    )
    (tmp_path / "genera.txt").write_text("Correa\n")
    pipeline.connect()
    found = pipeline.node_manager.resolve_node("converter").get_task()
    model = None
    if replies is not None:
        model = Scripted(list(replies))
        found.__dict__["llm"] = model
    return found, model


def texts(coordinates="37°48'S 144°58'E", locality="Melbourne, Victoria"):
    return (
        Text(name="geolocation", id="geolocation", data=coordinates),
        Text(name="locality", id="locality", data=locality),
    )


# --- without a model -------------------------------------------------------------------


def test_coordinates_the_converter_reads_are_converted_without_a_model(tmp_path):
    task, _ = build(tmp_path)
    found = task.run(*texts())
    assert isinstance(found, Geolocation)
    assert found.name == "geolocation_decimal"
    assert (found.latitude, found.longitude) == pytest.approx((-37.8, 144.966667))
    assert found.verbatim == "37°48'S 144°58'E"
    assert found.method.startswith("degrees, minutes")
    assert found.uncertainty_m and found.datum == "WGS84"


def test_the_converters_settings_are_used(tmp_path):
    task, _ = build(
        tmp_path,
        converter_settings={"latitude_hemisphere": "S", "longitude_hemisphere": "E"},
    )
    assert task.run(*texts("37°48' 144°58'")).latitude == pytest.approx(-37.8)


def test_no_coordinates_make_nothing(tmp_path):
    task, _ = build(tmp_path)
    assert task.run(*texts("  ")) is None
    assert task.run(Text(name="locality", id="locality", data="Melbourne")) is None


def test_without_a_model_what_cannot_be_converted_makes_nothing_and_says_why(
    tmp_path, caplog
):
    task, _ = build(tmp_path)
    with caplog.at_level(logging.INFO, logger="collectra"):
        assert task.run(*texts("37°48' 144°58'")) is None
    assert "37°48' 144°58'" in caplog.text and "hemisphere" in caplog.text


def test_the_coordinates_are_the_first_input_whatever_the_order_of_the_texts(tmp_path):
    task, _ = build(tmp_path)
    coordinates, locality = texts()
    assert task.run(locality, coordinates).latitude == pytest.approx(-37.8)


# --- with a model ----------------------------------------------------------------------


def test_a_model_converts_what_the_converter_cannot_read_alone(tmp_path):
    replies = [
        convert("37°48' 144°58'", latitude_hemisphere="S", longitude_hemisphere="E"),
        "conversion-1",
    ]
    task, model = build(tmp_path, replies, model="m")
    found = task.run(*texts("37°48' 144°58'"))
    assert (found.latitude, found.longitude) == pytest.approx((-37.8, 144.966667))
    assert found.verbatim == "37°48' 144°58'"
    assert "hemisphere given" in found.method
    assert model.function_tools[0] == ["geo_converter"]
    asked = prompt_text(model.requests[0])
    assert "Melbourne, Victoria" in asked and "37°48' 144°58'" in asked


def test_a_model_that_reads_the_coordinates_otherwise_is_recorded(tmp_path):
    # An OCR slip: "l44" for "144".
    replies = [convert("37°48'S 144°58'E"), "conversion-1"]
    task, _ = build(tmp_path, replies, model="m")
    found = task.run(*texts("37°48'S l44°58'E"))
    assert found.longitude == pytest.approx(144.966667)
    assert found.verbatim == "37°48'S l44°58'E"
    assert "read as \"37°48'S 144°58'E\"" in found.method


def test_the_model_is_not_asked_when_the_converter_reads_it(tmp_path):
    task, model = build(tmp_path, [], model="m")
    assert task.run(*texts()).latitude == pytest.approx(-37.8)
    assert model.requests == []


@pytest.mark.parametrize("said", ["none", "I could not convert it.", "conversion-99"])
def test_a_model_that_gives_no_conversion_makes_nothing(tmp_path, said, caplog):
    task, _ = build(tmp_path, [said], model="m")
    with caplog.at_level(logging.WARNING, logger="collectra"):
        assert task.run(*texts("near Ballarat")) is None
    if said != "none":
        assert "not a conversion" in caplog.text


def test_an_answer_with_its_id_in_words_is_read(tmp_path):
    replies = [
        convert("37°48'S 144°58'E", latitude_hemisphere="S"),
        "The answer is conversion-1.",
    ]
    task, _ = build(tmp_path, replies, model="m")
    assert task.run(*texts("37°48'S l44°58'E")).latitude == pytest.approx(-37.8)


def test_the_converter_is_the_models_tool(tmp_path):
    task, _ = build(tmp_path, model="m")
    assert task.tools == ["geo_converter"]
    task, _ = build(tmp_path, model="m", tools=["genera"])
    assert task.tools == ["genera", "geo_converter"]


def test_a_template_is_written_from_the_inputs_unless_one_is_given(tmp_path):
    task, _ = build(tmp_path, model="m")
    assert "{geolocation}" in task.template and "{locality}" in task.template
    task, _ = build(tmp_path, model="m", template="Convert {geolocation}.")
    assert task.template == "Convert {geolocation}."


def test_only_the_entries_the_converter_cannot_read_go_to_the_model_at_once(tmp_path):
    def respond(messages):
        asked = prompt_text(messages)
        if len(messages) == 1:
            text = "37°48' 144°58'" if "37°48' 144°58'" in asked else "near Ballarat"
            return convert(text, latitude_hemisphere="S", longitude_hemisphere="E")
        return "conversion-1" if "37°48' 144°58'" in asked else "none"

    task, model = build(tmp_path, [], model="m", batch_size=4)
    model.respond = respond
    entries = [
        list(texts()),
        list(texts("37°48' 144°58'")),
        list(texts("near Ballarat")),
    ]
    task.prefetch(entries)
    assert len({prompt_text(r) for r in model.requests}) == 2
    asked = len(model.requests)
    assert task.run(*entries[1]).latitude == pytest.approx(-37.8)
    assert task.run(*entries[2]) is None
    assert len(model.requests) == asked  # answered from the batch


# --- in a pipeline ----------------------------------------------------------------------


def test_an_unknown_converter_is_refused_when_the_pipeline_connects(tmp_path):
    with pytest.raises(ValueError, match="converter 'nothing'"):
        build(tmp_path, converter="nothing")


def test_a_converter_that_is_not_a_geoconverter_is_refused(tmp_path):
    with pytest.raises(ValueError, match="'genera' is not a GeoConverter"):
        build(tmp_path, converter="genera")


def test_its_output_is_a_geolocation(tmp_path):
    task, _ = build(tmp_path)
    node = task.pipeline.node_manager.resolve_node("geolocation_decimal")
    assert Geolocation in node.types


class Read(Task):
    def run(self, image: Image) -> list[Text]:
        return [
            Text(name="geolocation", data="37°48'49\"S 144°57'47\"E"),
            Text(name="locality", data="Melbourne"),
        ]


def test_a_pipeline_saves_the_geolocation_with_the_page(tmp_path, files):
    pipeline = Pipeline(
        "Places",
        "plc",
        "0.1.0",
        path=str(tmp_path),
        geo_converter={"type": "collectra.GeoConverter"},
        reader={
            "type": f"{THIS}.Read",
            "input": ["page"],
            "output": ["geolocation", "locality"],
        },
        converter={
            "type": "collectra.GeolocationConverter",
            "input": ["geolocation", "locality"],
            "output": "geolocation_decimal",
            "converter": "geo_converter",
        },
    )
    pipeline.run(files=files[:1])
    saved = yaml.safe_load((tmp_path / "input" / "a.plc" / "results.yaml").read_text())
    point = saved["geolocation_decimal"]
    assert point["type"] == "collectra.Geolocation"
    assert point["latitude"] == pytest.approx(-37.813611)
    assert point["verbatim"] == "37°48'49\"S 144°57'47\"E"
    assert "geolocation" in point["parents"]


def test_it_is_a_collectra_task():
    assert collectra.GeolocationConverter is GeolocationConverter
    assert (
        load_class_from_string("collectra.GeolocationConverter") is GeolocationConverter
    )


def test_without_a_model_nothing_is_fetched_at_once(tmp_path):
    task, _ = build(tmp_path, batch_size=4)
    task.prefetch([list(texts("37°48' 144°58'"))])
    assert task._prefetched == {}
