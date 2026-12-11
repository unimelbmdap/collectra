"""The assistant's chat: a conversation with a language model that can use
Collectra's tools, asking the curator before the ones that change a pipeline."""

import json

import pytest
from pydantic_ai.messages import BinaryContent, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from collectra.assistant.chat import Chat
from collectra.assistant.tools import ImageResult, ToolFailure, ToolKind, tool


class Labels:
    """A small toolset: one read, one edit, one that fails, one image."""

    def __init__(self):
        self.edited = []

    @tool(ToolKind.READ)
    def read_label(self, page: str) -> dict:
        """Read a page's label."""
        return {"page": page, "text": "Acacia"}

    @tool(ToolKind.EDIT)
    def edit_label(self, page: str, text: str) -> dict:
        """Change a page's label."""
        self.edited.append((page, text))
        return {"changed": True}

    @tool(ToolKind.READ)
    def broken(self) -> dict:
        """Always fails."""
        raise ToolFailure("the label is missing")

    @tool(ToolKind.READ)
    def search(self, matches: bool = False) -> list | dict:
        """Find labels: a list of them, or a part of the matches."""
        if matches:
            return {"total": 40, "matches": 7, "boxes": []}
        return [{"page": "a"}, {"page": "b"}]

    @tool(ToolKind.READ)
    def pages(self) -> dict:
        """List the pages a part at a time."""
        return {"total": 12, "pages": []}

    @tool(ToolKind.READ)
    def buggy(self) -> dict:
        """Fails as a bug would."""
        return None.label

    @tool(ToolKind.READ)
    def picture(self) -> ImageResult:
        """A picture."""
        return ImageResult(data=b"\x89PNG", format="png")


def script(*turns):
    """A model that answers each request with the next of ``turns``: a list
    of text pieces and tool calls (``(name, args)``)."""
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


def tool_returns(model, request: int) -> dict:
    """The tool results the model was given in its ``request``-th request."""
    return {
        part.tool_name: part.content
        for message in model.requests[request]
        for part in getattr(message, "parts", [])
        if isinstance(part, ToolReturnPart)
    }


@pytest.fixture
def labels():
    return Labels()


def make_chat(tmp_path, model, labels, **kwargs) -> Chat:
    return Chat(
        model=model,
        toolsets=[labels],
        instructions="You check labels.",
        folder=tmp_path / "chats",
        approve=lambda found: found.kind == ToolKind.EDIT,
        **kwargs,
    )


def events(chat, *types):
    found = chat.poll(0)["events"]
    return [e for e in found if not types or e["type"] in types]


def test_a_reply_streams_as_text_and_ends_with_its_usage(tmp_path, labels):
    chat = make_chat(tmp_path, script(["Hello", ", curator."]), labels)
    chat.send("Hi")
    chat.wait()
    assert events(chat, "user")[0]["text"] == "Hi"
    assert "".join(e["text"] for e in events(chat, "text")) == "Hello, curator."
    [usage] = events(chat, "usage")
    assert usage["input_tokens"] > 0 and usage["output_tokens"] > 0
    assert usage["cost"] is None  # a test model has no price
    assert chat.poll(0)["state"] == "idle"


def test_poll_gives_only_the_events_since(tmp_path, labels):
    chat = make_chat(tmp_path, script(["One."], ["Two."]), labels)
    chat.send("a")
    chat.wait()
    first = chat.poll(0)
    chat.send("b")
    chat.wait()
    later = chat.poll(first["since"])
    assert [e["type"] for e in later["events"]][0] == "user"
    assert later["events"][0]["text"] == "b"


def test_a_tool_that_only_reads_runs_without_asking(tmp_path, labels):
    model = script([("read_label", {"page": "p1"})], ["It says Acacia."])
    chat = make_chat(tmp_path, model, labels)
    chat.send("What does p1 say?")
    chat.wait()
    [call] = events(chat, "tool")
    assert call["name"] == "read_label" and call["args"] == {"page": "p1"}
    assert call["kind"] == "read"
    [result] = events(chat, "tool_result")
    assert result["id"] == call["id"] and result["ok"] is True
    assert tool_returns(model, 1)["read_label"] == {"page": "p1", "text": "Acacia"}


def test_an_edit_waits_for_the_curator(tmp_path, labels):
    model = script([("edit_label", {"page": "p1", "text": "Banksia"})], ["Changed."])
    chat = make_chat(tmp_path, model, labels)
    chat.send("Make it Banksia")
    chat.wait()
    assert chat.poll(0)["state"] == "waiting"
    [ask] = events(chat, "approval")
    assert ask["name"] == "edit_label" and ask["args"]["text"] == "Banksia"
    assert labels.edited == []
    chat.decide(ask["id"], True)
    chat.wait()
    assert labels.edited == [("p1", "Banksia")]
    assert events(chat, "decided") == [
        {"type": "decided", "id": ask["id"], "approved": True}
    ]
    assert events(chat, "text")[-1]["text"] == "Changed."
    assert chat.poll(0)["state"] == "idle"


def test_an_edit_the_curator_refuses_is_not_made(tmp_path, labels):
    model = script([("edit_label", {"page": "p1", "text": "Banksia"})], ["Left it."])
    chat = make_chat(tmp_path, model, labels)
    chat.send("Make it Banksia")
    chat.wait()
    [ask] = events(chat, "approval")
    chat.decide(ask["id"], False)
    chat.wait()
    assert labels.edited == []
    assert "did not agree" in str(tool_returns(model, 1)["edit_label"])


def test_two_edits_go_on_once_both_are_decided(tmp_path, labels):
    model = script(
        [
            ("edit_label", {"page": "p1", "text": "A"}),
            ("edit_label", {"page": "p2", "text": "B"}),
        ],
        ["Changed one."],
    )
    chat = make_chat(tmp_path, model, labels)
    chat.send("Change both")
    chat.wait()
    first, second = events(chat, "approval")
    chat.decide(first["id"], True)
    assert chat.poll(0)["state"] == "waiting"
    chat.decide(second["id"], False)
    chat.wait()
    assert labels.edited == [("p1", "A")]
    assert chat.poll(0)["state"] == "idle"


def test_deciding_a_call_that_is_not_waiting_is_refused(tmp_path, labels):
    chat = make_chat(tmp_path, script(["Hi."]), labels)
    with pytest.raises(ValueError, match="nothing waiting"):
        chat.decide("c0", True)


def test_a_tool_that_fails_tells_the_model_why(tmp_path, labels):
    model = script([("broken", {})], ["Sorry."])
    chat = make_chat(tmp_path, model, labels)
    chat.send("Try it")
    chat.wait()
    [result] = events(chat, "tool_result")
    assert result["ok"] is False and result["text"] == "the label is missing"
    assert tool_returns(model, 1)["broken"] == {"error": "the label is missing"}


def test_a_tool_with_a_bug_fails_without_ending_the_turn(tmp_path, labels):
    # The model is told, and can go on with other tools or answer anyway.
    model = script([("buggy", {})], ["Sorry, that search is broken."])
    chat = make_chat(tmp_path, model, labels)
    chat.send("Try it")
    chat.wait()
    [result] = events(chat, "tool_result")
    assert result["ok"] is False
    assert "AttributeError" in result["text"] and "label" in result["text"]
    assert "error" in tool_returns(model, 1)["buggy"]
    assert not events(chat, "error")
    assert events(chat, "text")[-1]["text"] == "Sorry, that search is broken."


def test_a_result_says_how_many_it_found(tmp_path, labels):
    # For the chat to say "2 found": a list's length, or a part's matches or total.
    calls = [
        ("search", {}),
        ("search", {"matches": True}),
        ("pages", {}),
        ("read_label", {"page": "p"}),
    ]
    model = script(calls, ["Done."])
    chat = make_chat(tmp_path, model, labels)
    chat.send("Look")
    chat.wait()
    results = events(chat, "tool_result")
    assert [r.get("count") for r in results] == [2, 7, 12, None]
    assert "count" not in results[-1]


def test_an_image_from_a_tool_goes_to_the_model_as_an_image(tmp_path, labels):
    model = script([("picture", {})], ["A picture."])
    chat = make_chat(tmp_path, model, labels)
    chat.send("Show me")
    chat.wait()
    images = [
        item
        for message in model.requests[1]
        for part in getattr(message, "parts", [])
        for item in (
            part.content
            if isinstance(getattr(part, "content", None), list)
            else [getattr(part, "content", None)]
        )
        if isinstance(item, BinaryContent)
    ]
    assert images and images[0].media_type == "image/png"


def test_what_the_gui_shows_goes_with_the_message(tmp_path, labels):
    model = script(["I see it."])
    chat = make_chat(tmp_path, model, labels)
    crop = ImageResult(data=b"\xff\xd8", format="jpeg")
    chat.send("Is this right?", context="Page p1 is open.", images=[crop])
    chat.wait()
    [prompt] = [
        part
        for message in model.requests[0]
        for part in getattr(message, "parts", [])
        if isinstance(part, UserPromptPart)
    ]
    texts = [item for item in prompt.content if isinstance(item, str)]
    assert any("Is this right?" in text for text in texts)
    assert any("Page p1 is open." in text for text in texts)
    assert any(isinstance(item, BinaryContent) for item in prompt.content)
    assert events(chat, "user")[0]["context"] == "Page p1 is open."


def test_a_change_is_reported_for_the_gui(tmp_path, labels):
    model = script([("edit_label", {"page": "p1", "text": "B"})], ["Done."])
    changes = lambda name, args: {"what": "page", "page": args["page"]}  # noqa: E731
    chat = make_chat(tmp_path, model, labels, changes=changes)
    chat.send("Change it")
    chat.wait()
    chat.decide(events(chat, "approval")[0]["id"], True)
    chat.wait()
    assert events(chat, "changed") == [
        {"type": "changed", "what": "page", "page": "p1"}
    ]


def test_a_read_changes_nothing(tmp_path, labels):
    model = script([("read_label", {"page": "p1"})], ["Read."])
    chat = make_chat(tmp_path, model, labels, changes=lambda name, args: None)
    chat.send("Read it")
    chat.wait()
    assert events(chat, "changed") == []


def test_a_model_that_fails_is_an_error_in_the_chat(tmp_path, labels):
    async def fail(messages, info):
        raise RuntimeError("no API key")
        yield ""  # pragma: no cover - makes this a generator

    chat = make_chat(tmp_path, FunctionModel(stream_function=fail), labels)
    chat.send("Hi")
    chat.wait()
    [error] = events(chat, "error")
    assert "no API key" in error["message"]
    assert chat.poll(0)["state"] == "idle"


def test_a_model_given_by_name_that_cannot_be_used_is_an_error(tmp_path, labels):
    chat = make_chat(tmp_path, "mystery-model", labels)
    chat.send("Hi")
    chat.wait()
    assert "provider" in events(chat, "error")[0]["message"]


def test_a_turn_can_be_stopped(tmp_path, labels):
    import asyncio

    async def slow(messages, info):
        yield "Thinking"
        await asyncio.sleep(30)
        yield " more"  # pragma: no cover - stopped first

    chat = make_chat(tmp_path, FunctionModel(stream_function=slow), labels)
    chat.send("Hi")
    chat.wait_for("text")
    chat.stop()
    chat.wait()
    assert events(chat, "stopped")
    assert chat.poll(0)["state"] == "idle"


def test_stopping_when_idle_does_nothing(tmp_path, labels):
    chat = make_chat(tmp_path, script(["Hi."]), labels)
    chat.stop()
    assert events(chat) == []


def test_a_message_while_a_turn_runs_is_refused(tmp_path, labels):
    import asyncio

    async def slow(messages, info):
        yield "Thinking"
        await asyncio.sleep(30)
        yield " more"  # pragma: no cover - stopped first

    chat = make_chat(tmp_path, FunctionModel(stream_function=slow), labels)
    chat.send("Hi")
    chat.wait_for("text")
    with pytest.raises(ValueError, match="still answering"):
        chat.send("Again")
    chat.stop()
    chat.wait()


def test_the_model_remembers_the_conversation(tmp_path, labels):
    model = script(["First."], ["Second."])
    chat = make_chat(tmp_path, model, labels)
    chat.send("one")
    chat.wait()
    chat.send("two")
    chat.wait()
    said = [
        part.content
        for message in model.requests[1]
        for part in getattr(message, "parts", [])
        if isinstance(part, UserPromptPart)
    ]
    assert len(said) == 2


def test_a_conversation_is_saved_and_can_be_opened_again(tmp_path, labels):
    chat = make_chat(tmp_path, script(["First."]), labels)
    chat.send("one")
    chat.wait()
    [saved] = (tmp_path / "chats").glob("*.json")
    model = script(["Second."])
    again = make_chat(tmp_path, model, labels)
    again.open(saved)
    assert [e["type"] for e in events(again)][:2] == ["user", "text"]
    again.send("two")
    again.wait()
    assert len([m for m in model.requests[0] if m.kind == "request"]) == 2
    assert list((tmp_path / "chats").glob("*.json")) == [saved]  # the same file


def test_the_latest_conversation(tmp_path, labels):
    assert Chat.latest(tmp_path / "chats") is None
    chat = make_chat(tmp_path, script(["First."]), labels)
    chat.send("one")
    chat.wait()
    assert Chat.latest(tmp_path / "chats") == next((tmp_path / "chats").glob("*.json"))


def test_a_new_conversation_forgets_the_last(tmp_path, labels):
    model = script(["First."], ["Second."])
    chat = make_chat(tmp_path, model, labels)
    chat.send("one")
    chat.wait()
    chat.new()
    assert events(chat) == []
    chat.send("two")
    chat.wait()
    assert len([m for m in model.requests[1] if m.kind == "request"]) == 1
    assert len(list((tmp_path / "chats").glob("*.json"))) == 2


def test_the_cost_so_far(tmp_path, labels):
    chat = make_chat(tmp_path, script(["One."], ["Two."]), labels)
    chat.send("a")
    chat.wait()
    chat.send("b")
    chat.wait()
    total = chat.poll(0)["usage"]
    assert total["input_tokens"] > 0
    assert total["cost"] is None and total["unpriced"] == 2


def test_the_model_can_be_changed(tmp_path, labels):
    chat = make_chat(tmp_path, script(["One."]), labels)
    chat.model = script(["From the other model."])
    chat.send("a")
    chat.wait()
    assert events(chat, "text")[-1]["text"] == "From the other model."


def test_a_priced_answer_is_saved_and_its_cost_shown(tmp_path, labels, monkeypatch):
    from decimal import Decimal

    from pydantic_ai.usage import RunUsage

    # Providers' prices come as a Decimal, which JSON cannot hold.
    monkeypatch.setattr(RunUsage, "cost", property(lambda self: Decimal("0.0125")))
    chat = make_chat(tmp_path, script(["Hello."]), labels)
    chat.send("Hi")
    chat.wait(timeout=10)
    polled = chat.poll(0)
    assert polled["state"] == "idle"
    assert polled["usage"]["cost"] == 0.0125
    assert json.loads(chat.path.read_text())["events"][-1]["cost"] == 0.0125


def test_a_turn_that_cannot_be_saved_still_ends(tmp_path, labels, monkeypatch):
    chat = make_chat(tmp_path, script(["Hello."]), labels)

    def fail():
        raise OSError("the disk is full")

    monkeypatch.setattr(chat, "_save", fail)
    chat.send("Hi")
    chat.wait(timeout=10)
    assert chat.poll(0)["state"] == "idle"
    assert "the disk is full" in events(chat, "error")[0]["message"]


def test_an_opened_conversation_is_saved_if_its_folder_has_gone(tmp_path, labels):
    import shutil

    chat = make_chat(tmp_path, script(["First."]), labels)
    chat.send("one")
    chat.wait()
    [saved] = (tmp_path / "chats").glob("*.json")
    again = make_chat(tmp_path, script(["Second."]), labels)
    again.open(saved)
    shutil.rmtree(tmp_path / "chats")
    again.send("two")
    again.wait()
    assert saved.exists()
