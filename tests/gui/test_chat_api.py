"""The GUI's chat tab: the backend's side, which runs the conversation with the
assistant's tools for the open pipeline and its pages."""

import json

import pytest
import yaml
from PIL import Image
from pydantic_ai.messages import BinaryContent, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from collectra.assistant.tools.builder import BuilderTools
from collectra.gui import assistant_link
from collectra.gui.backend import GUIBackend
from collectra.gui.chat_api import CHAT_FOLDER, DEFAULT_MODEL
from collectra.pipelines.base import Pipeline

MEASURE = "tests.unit.builder_plugin.MeasureImage"


def script(*turns):
    """A model that answers each request with the next of ``turns``."""
    requests = []

    async def stream(messages, info: AgentInfo):
        requests.append(messages)
        for index, piece in enumerate(turns[len(requests) - 1]):
            if isinstance(piece, str):
                yield piece
            else:
                name, args = piece
                yield {
                    index: DeltaToolCall(
                        name=name, json_args=json.dumps(args), tool_call_id=f"c{index}"
                    )
                }

    model = FunctionModel(stream_function=stream)
    model.requests = requests
    return model


@pytest.fixture(autouse=True)
def links_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(assistant_link, "link_folder", lambda: tmp_path / "links")


@pytest.fixture
def folder(tmp_path):
    """A pipeline's folder: it measures each photo."""
    folder = tmp_path / "measure"
    tools = BuilderTools()
    tools.new_pipeline(str(folder), "Measure", "Measure photos.", "measure", reason="r")
    tools.add_task(
        str(folder), "measurer", MEASURE, input="photo", output="size", reason="r"
    )
    return folder


def make_page(root, name):
    page = root / f"{name}.measure"
    page.mkdir()
    Image.new("RGB", (40, 30)).save(page / "photo.png")
    (page / "results.yaml").write_text(
        yaml.safe_dump(
            {
                "photo": {
                    "type": "collectra.Image",
                    "id": "photo",
                    "data": "photo.png",
                },
                "size": [
                    {
                        "type": "collectra.Text",
                        "id": "size-1",
                        "parents": "photo",
                        "data": "40 x 30",
                    }
                ],
            }
        )
    )
    return page


@pytest.fixture
def page(tmp_path):
    return make_page(tmp_path, "p1")


def open_backend(folder, page=None) -> GUIBackend:
    backend = GUIBackend(Pipeline.from_file(folder))
    if page is not None:
        backend._collectra_folders = [
            {
                "name": page.name,
                "path": str(page),
                "yaml_path": str(page / "results.yaml"),
                "image_path": None,
            }
        ]
        found = backend.load_collectra_folder(0)
        assert backend.load_yaml(found["yaml_path"])["success"]
    return backend


@pytest.fixture
def backend(folder):
    return open_backend(folder)


def answer(backend, *turns):
    """Have the chat answered by a scripted model."""
    model = script(*turns)
    backend._chat_session().model = model
    return model


def finish(backend):
    backend._chat_session().wait(timeout=10)
    return backend.chat_poll(0)


def of_type(polled, kind):
    return [event for event in polled["events"] if event["type"] == kind]


def prompt_of(model, request=0) -> UserPromptPart:
    return next(
        part
        for message in model.requests[request]
        for part in getattr(message, "parts", [])
        if isinstance(part, UserPromptPart)
    )


# --- talking -------------------------------------------------------------------------


def test_a_message_is_answered(backend):
    answer(backend, ["Hello."])
    assert backend.chat_send("Hi")["success"]
    polled = finish(backend)
    assert polled["success"] and polled["state"] == "idle"
    assert [e["text"] for e in of_type(polled, "text")] == ["Hello."]


def test_a_message_while_answering_is_refused(backend):
    backend._chat_session()._state = "running"
    found = backend.chat_send("Hi")
    assert not found["success"] and "still answering" in found["error"]


def test_the_chat_uses_the_tools_for_the_pipeline_and_for_building(backend):
    answer(
        backend,
        [("describe_pipeline", {}), ("list_examples", {})],
        ["Done."],
    )
    backend.chat_send("What is this?")
    polled = finish(backend)
    assert [e["name"] for e in of_type(polled, "tool")] == [
        "describe_pipeline",
        "list_examples",
    ]
    assert [e["ok"] for e in of_type(polled, "tool_result")] == [True, True]


def test_the_chat_is_told_how_to_help(backend):
    instructions = backend._chat_session().instructions
    assert "Building Collectra pipelines" in instructions  # the guide
    assert "describe_pipeline" in instructions  # the results tools
    assert "Measure" in instructions  # this pipeline
    assert "Apply?" in instructions  # how the chat asks


def test_an_edit_to_a_pipeline_waits_for_the_curator(backend, folder):
    answer(
        backend,
        [
            (
                "set_value",
                {"folder": str(folder), "name": "llm", "value": "x", "reason": "r"},
            )
        ],
        ["Set."],
    )
    backend.chat_send("Add a value")
    polled = finish(backend)
    assert polled["state"] == "waiting"
    [ask] = of_type(polled, "approval")
    assert "llm:" not in (folder / "pipeline.yaml").read_text()
    assert backend.chat_decide(ask["id"], True)["success"]
    polled = finish(backend)
    assert "llm: x" in (folder / "pipeline.yaml").read_text()
    assert of_type(polled, "changed") == [
        {"type": "changed", "what": "pipeline", "folder": str(folder.resolve())}
    ]


def test_an_edit_to_another_pipeline_changes_nothing_here(backend, tmp_path):
    other = tmp_path / "other"
    BuilderTools().new_pipeline(str(other), "Other", "", "other", reason="r")
    answer(
        backend,
        [
            (
                "set_value",
                {"folder": str(other), "name": "llm", "value": "x", "reason": "r"},
            )
        ],
        ["Set."],
    )
    backend.chat_send("Add a value there")
    backend.chat_decide(of_type(finish(backend), "approval")[0]["id"], True)
    assert of_type(finish(backend), "changed") == []


def test_checking_results_does_not_ask(folder, page):
    backend = open_backend(folder, page)
    answer(backend, [("read_page", {"page": str(page)})], ["Read."])
    backend.chat_send("Read it")
    polled = finish(backend)
    assert polled["state"] == "idle" and of_type(polled, "approval") == []


def test_deciding_nothing_is_an_error(backend):
    found = backend.chat_decide("c0", True)
    assert not found["success"] and "nothing waiting" in found["error"]


def test_a_turn_can_be_stopped_and_a_new_chat_started(backend):
    answer(backend, ["One."], ["Two."])
    backend.chat_send("a")
    finish(backend)
    assert backend.chat_stop()["success"]
    assert backend.chat_new()["success"]
    assert backend.chat_poll(0)["events"] == []


# --- what the GUI shows -----------------------------------------------------------


def test_the_open_page_goes_with_the_message(folder, page):
    backend = open_backend(folder, page)
    model = answer(backend, ["I see it."])
    backend.chat_send("Is this right?")
    finish(backend)
    texts = [item for item in prompt_of(model).content if isinstance(item, str)]
    assert any(str(page.resolve()) in text for text in texts)


def test_a_selected_text_goes_with_its_value(folder, page):
    backend = open_backend(folder, page)
    model = answer(backend, ["Yes."])
    backend.chat_send("Is this right?", "size-1")
    finish(backend)
    context = " ".join(i for i in prompt_of(model).content if isinstance(i, str))
    assert "size-1" in context and "40 x 30" in context
    assert not any(isinstance(i, BinaryContent) for i in prompt_of(model).content)


def test_a_selected_image_goes_as_an_image(folder, page):
    backend = open_backend(folder, page)
    model = answer(backend, ["A photo."])
    backend.chat_send("What is this?", "photo")
    finish(backend)
    assert any(isinstance(i, BinaryContent) for i in prompt_of(model).content)


def test_a_selection_that_is_gone_is_left_out(folder, page):
    backend = open_backend(folder, page)
    model = answer(backend, ["Hm."])
    backend.chat_send("And this?", "gone-1")
    finish(backend)
    context = " ".join(i for i in prompt_of(model).content if isinstance(i, str))
    assert "gone-1" not in context


def test_with_no_page_open_only_the_pipeline_is_said(backend, folder):
    model = answer(backend, ["Hi."])
    backend.chat_send("Hi")
    finish(backend)
    context = " ".join(i for i in prompt_of(model).content if isinstance(i, str))
    assert str(folder.resolve()) in context and "No page is open" in context


# --- the model --------------------------------------------------------------------


def test_the_default_model_is_the_pipelines_llm(folder):
    BuilderTools().set_value(str(folder), "llm", "openai:gpt-5", reason="r")
    assert open_backend(folder).chat_poll(0)["model"] == "openai:gpt-5"


def test_with_no_llm_the_default_model_is_used(backend):
    assert backend.chat_poll(0)["model"] == DEFAULT_MODEL


def test_a_chosen_model_is_remembered(backend, folder):
    assert backend.chat_set_model("ollama:qwen2.5vl:7b")["model"] == (
        "ollama:qwen2.5vl:7b"
    )
    assert open_backend(folder).chat_poll(0)["model"] == "ollama:qwen2.5vl:7b"


def test_a_model_that_cannot_be_told_apart_is_refused(backend):
    found = backend.chat_set_model("mystery")
    assert not found["success"] and "provider" in found["error"]
    assert backend.chat_poll(0)["model"] == DEFAULT_MODEL


def test_a_blank_model_goes_back_to_the_default(backend):
    backend.chat_set_model("ollama:qwen2.5vl:7b")
    assert backend.chat_set_model("  ")["model"] == DEFAULT_MODEL


def test_the_model_cannot_change_while_answering(backend):
    backend._chat_session()._state = "running"
    found = backend.chat_set_model("openai:gpt-5")
    assert not found["success"] and "still answering" in found["error"]


# --- saved conversations -----------------------------------------------------------


def test_conversations_are_kept_in_the_pipelines_folder(backend, folder):
    answer(backend, ["Hello."])
    backend.chat_send("Hi")
    finish(backend)
    assert list((folder / CHAT_FOLDER).glob("*.json"))


def test_the_last_conversation_is_open_again_next_time(backend, folder):
    answer(backend, ["Hello."])
    backend.chat_send("Hi")
    finish(backend)
    again = open_backend(folder)
    assert of_type(again.chat_poll(0), "user")[0]["text"] == "Hi"


def test_conversations_are_listed_newest_first_and_can_be_opened(backend):
    answer(backend, ["One."], ["Two."])
    backend.chat_send("first")
    finish(backend)
    backend.chat_new()
    backend.chat_send("second")
    finish(backend)
    listed = backend.chat_conversations()["conversations"]
    assert [c["title"] for c in listed] == ["second", "first"]
    assert backend.chat_open(listed[1]["path"])["success"]
    assert of_type(backend.chat_poll(0), "user")[0]["text"] == "first"


def test_a_conversation_from_elsewhere_cannot_be_opened(backend, tmp_path):
    stray = tmp_path / "stray.json"
    stray.write_text("{}")
    found = backend.chat_open(str(stray))
    assert not found["success"] and "not one of this pipeline's" in found["error"]


def test_with_no_pipeline_folder_conversations_go_in_the_state_folder(
    tmp_path, monkeypatch
):
    from collectra.gui import chat_api

    monkeypatch.setattr(chat_api, "user_state_dir", lambda *a, **k: str(tmp_path / "s"))

    class Bare:
        name = "bare"
        version = "1"
        ext = "bare"

    backend = GUIBackend(Bare())
    assert backend._chat_session().folder == tmp_path / "s" / "chats" / "bare"
    assert backend.chat_poll(0)["model"] == DEFAULT_MODEL


# --- pages named in the chat -----------------------------------------------------------


def test_the_poll_says_the_pipelines_extension(backend):
    # So the tab can tell a page's name in a reply.
    assert backend.chat_poll(0)["ext"] == "measure"


def test_a_page_named_in_the_chat_opens_in_the_window(folder, page):
    backend = open_backend(folder, page)
    backend.take_assistant_requests()
    for named in (page.name, str(page)):
        assert backend.chat_show_page(named) == {"success": True}
        assert backend.take_assistant_requests() == [{"action": "open", "index": 0}]


def test_a_page_not_in_the_window_is_said(folder, page):
    backend = open_backend(folder, page)
    shown = backend.chat_show_page("elsewhere.measure")
    assert shown["success"] is False
    assert "elsewhere.measure" in shown["error"] and "not in" in shown["error"]
