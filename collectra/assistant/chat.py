"""The assistant's chat: a conversation with a language model that can use
Collectra's tools, for the GUI's chat tab.

Collectra runs the conversation itself, with pydantic-ai, so any provider it
supports can answer (including a local model through ollama). A turn runs in
the background; the GUI sends a message, then polls for what has happened
since it last asked: text as it streams, each tool call and its result, and a
question when a tool needs the curator's agreement before it is used.

Each conversation is saved as one JSON file in the chat's folder after every
turn, so it can be opened again later.
"""

from __future__ import annotations

import functools
import json
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic_ai import (
    Agent,
    BinaryContent,
    DeferredToolRequests,
    DeferredToolResults,
    ToolDenied,
    ToolReturn,
)
from pydantic_ai import Tool as AgentTool
from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessagesTypeAdapter,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
)
from pydantic_ai.models import Model
from pydantic_ai.run import AgentRunResultEvent

from collectra.assistant.tools import TOOL_ERRORS, ImageResult, Tool, tools_of

__all__ = ["Chat"]

DENIED = "The curator did not agree to this, so it was not done."
RESULT_LENGTH = 300  # how much of a tool's result an event shows


def _media_type(image: ImageResult) -> str:
    return f"image/{'jpeg' if image.format == 'jpg' else image.format}"


def _binary(image: ImageResult) -> BinaryContent:
    return BinaryContent(data=image.data, media_type=_media_type(image))


def _agent_tool(found: Tool, approve: bool) -> AgentTool:
    """``found`` as a pydantic-ai tool. Its errors go back to the model as
    ``{"error": message}``, and an image as an image."""

    @functools.wraps(found.function)
    def call(*args, **kwargs):
        try:
            result = found.function(*args, **kwargs)
        except TOOL_ERRORS as error:
            message = error.args[0] if isinstance(error, KeyError) else str(error)
            return ToolReturn({"error": str(message)}, metadata={"ok": False})
        except Exception as error:  # a bug: say so, and let the model go on
            message = f"The tool failed ({type(error).__name__}: {error})"
            return ToolReturn({"error": message}, metadata={"ok": False})
        if isinstance(result, ImageResult):
            return ToolReturn(_binary(result), metadata={"ok": True})
        return result

    return AgentTool(
        call,
        takes_ctx=False,
        name=found.name,
        description=found.description,
        requires_approval=approve,
    )


def _count(content: Any) -> int | None:
    """How many things a tool found, when it says: a list's length, or a
    part's ``matches`` or ``total``."""
    if isinstance(content, list):
        return len(content)
    if isinstance(content, dict):
        for key in ("matches", "total"):
            if isinstance(content.get(key), int):
                return content[key]
    return None


def _shown(content: Any) -> str:
    """A tool's result, cut short for the chat."""
    if isinstance(content, BinaryContent):
        return "an image"
    text = content if isinstance(content, str) else json.dumps(content, default=str)
    return text if len(text) <= RESULT_LENGTH else text[:RESULT_LENGTH] + "…"


class Chat:
    """One conversation at a time with ``model``, which can use the tools of
    ``toolsets``. A tool for which ``approve(tool)`` is true waits for the
    curator to agree (``decide``) before it runs. After a tool runs,
    ``changes(name, args)`` may say what the GUI should show again, as a dict
    that becomes a "changed" event."""

    def __init__(
        self,
        model: str | Model,
        toolsets: list[object],
        instructions: str,
        folder: Path,
        approve: Callable[[Tool], bool],
        changes: Callable[[str, dict], dict | None] | None = None,
    ):
        self.model = model
        self.instructions = instructions
        self.folder = Path(folder)
        self.changes = changes
        self._tools = {t.name: t for toolset in toolsets for t in tools_of(toolset)}
        self._approve = approve
        self._lock = threading.Condition()
        self._future = None
        self._reset()

    def _reset(self):
        self.path: Path | None = None
        self._events: list[dict] = []
        self._messages: list = []
        self._state = "idle"
        self._pending: dict[str, bool | None] = {}
        self._calls: dict[str, tuple[str, dict]] = {}

    # What the GUI asks

    @property
    def state(self) -> str:
        """idle, running (a turn is under way) or waiting (for ``decide``)."""
        return self._state

    def poll(self, since: int = 0) -> dict:
        """The events after the first ``since``, the state of the turn, and
        the usage of the whole conversation."""
        with self._lock:
            return {
                "events": self._events[since:],
                "since": len(self._events),
                "state": self._state,
                "usage": self._usage(),
            }

    def _usage(self) -> dict:
        used = [e for e in self._events if e["type"] == "usage"]
        costs = [e["cost"] for e in used if e["cost"] is not None]
        return {
            "input_tokens": sum(e["input_tokens"] for e in used),
            "output_tokens": sum(e["output_tokens"] for e in used),
            "cost": sum(costs) if costs else None,
            "unpriced": len(used) - len(costs),
        }

    def wait(self, timeout: float | None = None):
        """Wait until the turn is no longer running."""
        with self._lock:
            self._lock.wait_for(lambda: self._state != "running", timeout)

    def wait_for(self, kind: str, timeout: float | None = None):
        """Wait until there is an event of type ``kind``."""
        with self._lock:
            self._lock.wait_for(
                lambda: any(e["type"] == kind for e in self._events), timeout
            )

    # What the curator does

    def send(self, text: str, context: str = "", images: list[ImageResult] = ()):
        """Send the curator's ``text``, with ``context`` (what the GUI shows)
        and ``images`` (such as the selected crop)."""
        with self._lock:
            if self._state != "idle":
                raise ValueError("still answering: wait, or stop this turn first")
            self._emit({"type": "user", "text": text, "context": context})
            self._state = "running"
        prompt: list = [text]
        if context:
            prompt.append(f"What the curator sees in the GUI:\n{context}")
        prompt.extend(_binary(image) for image in images)
        self._start(prompt, None)

    def decide(self, call_id: str, approved: bool):
        """Agree (or not) to the tool call ``call_id``; once every waiting
        call is decided, the turn goes on."""
        with self._lock:
            if call_id not in self._pending or self._state != "waiting":
                raise ValueError(f"nothing waiting with id {call_id!r}")
            self._pending[call_id] = approved
            self._emit({"type": "decided", "id": call_id, "approved": approved})
            if any(decision is None for decision in self._pending.values()):
                return
            decisions = DeferredToolResults(
                approvals={
                    id: True if ok else ToolDenied(DENIED)
                    for id, ok in self._pending.items()
                }
            )
            self._pending = {}
            self._state = "running"
        self._start(None, decisions)

    def stop(self):
        """Stop the turn that is running, if there is one."""
        with self._lock:
            future = self._future if self._state == "running" else None
        if future is not None:
            future.cancel()

    def new(self):
        """Start a new conversation, in a new file."""
        self.stop()
        self.wait()
        with self._lock:
            self._reset()

    def open(self, path: Path):
        """Go on with the conversation saved in ``path``."""
        self.stop()
        self.wait()
        saved = json.loads(Path(path).read_text())
        with self._lock:
            self._reset()
            self.path = Path(path)
            self._events = saved["events"]
            self._messages = ModelMessagesTypeAdapter.validate_python(saved["messages"])
            self._lock.notify_all()

    @staticmethod
    def latest(folder: Path) -> Path | None:
        """The conversation in ``folder`` saved last, if there is one."""
        saved = sorted(Path(folder).glob("*.json"), key=lambda p: p.stat().st_mtime)
        return saved[-1] if saved else None

    # Running a turn

    def _emit(self, event: dict):
        """Add ``event``; the caller holds the lock."""
        self._events.append(event)
        self._lock.notify_all()

    def _add(self, event: dict):
        with self._lock:
            self._emit(event)

    def _model(self) -> Model:
        if isinstance(self.model, Model):
            return self.model
        from pydantic_ai.models import infer_model

        from collectra.tasks.llms import model_id

        return infer_model(model_id(self.model))

    def _start(self, prompt, decisions):
        from collectra.tasks.llms import _submit

        future = _submit(self._turn(prompt, decisions))
        with self._lock:
            self._future = future
        future.add_done_callback(self._finished)

    async def _turn(self, prompt, decisions):
        agent = Agent(
            self._model(),
            instructions=self.instructions,
            tools=[_agent_tool(t, self._approve(t)) for t in self._tools.values()],
            output_type=[str, DeferredToolRequests],
        )
        async with agent.run_stream_events(
            prompt, message_history=self._messages, deferred_tool_results=decisions
        ) as stream:
            async for event in stream:
                self._on(event)

    def _on(self, event: AgentStreamEvent | AgentRunResultEvent):
        if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
            if event.part.content:
                self._add({"type": "text", "text": event.part.content})
        elif isinstance(event, PartDeltaEvent) and isinstance(
            event.delta, TextPartDelta
        ):
            self._add({"type": "text", "text": event.delta.content_delta})
        elif isinstance(event, FunctionToolCallEvent):
            self._called(event.part, "tool")
        elif isinstance(event, FunctionToolResultEvent):
            self._returned(event.part)
        elif isinstance(event, AgentRunResultEvent):
            self._ended(event.result)

    def _called(self, part, kind: str):
        args = part.args_as_dict()
        self._calls[part.tool_call_id] = (part.tool_name, args)
        event = {"type": kind, "id": part.tool_call_id, "name": part.tool_name}
        if kind == "tool":
            found = self._tools.get(part.tool_name)
            event["kind"] = str(found.kind) if found else ""
        self._add(event | {"args": args})

    def _returned(self, part):
        content = getattr(part, "content", None)
        failed = (getattr(part, "metadata", None) or {}).get("ok") is False
        denied = getattr(part, "outcome", None) == "denied" or content == DENIED
        ok = (
            not failed
            and not denied
            and getattr(part, "part_kind", "") == ("tool-return")
        )
        text = content["error"] if failed else _shown(content)
        event = {"type": "tool_result", "id": part.tool_call_id, "ok": ok, "text": text}
        count = _count(content) if ok else None
        if count is not None:
            event["count"] = count
        self._add(event)
        name, args = self._calls.get(part.tool_call_id, (part.tool_name, {}))
        changed = self.changes(name, args) if ok and self.changes else None
        if changed:
            self._add({"type": "changed"} | changed)

    def _ended(self, result):
        self._messages = result.all_messages()
        usage = result.usage
        self._add(
            {
                "type": "usage",
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                # A provider's price is a Decimal, which JSON cannot hold.
                "cost": None if usage.cost is None else float(usage.cost),
            }
        )
        if isinstance(result.output, DeferredToolRequests):
            for part in result.output.approvals:
                self._called(part, "approval")
                with self._lock:
                    self._pending[part.tool_call_id] = None

    def _finished(self, future):
        with self._lock:
            if future.cancelled():
                self._emit({"type": "stopped"})
            elif future.exception() is not None:
                error = future.exception()
                self._emit({"type": "error", "message": str(error) or repr(error)})
            try:
                self._save()
            except Exception as error:  # the turn must still end
                self._emit({"type": "error", "message": f"Could not save: {error}"})
            self._state = "waiting" if self._pending else "idle"
            self._future = None
            self._lock.notify_all()

    def _save(self):
        if self.path is None:
            stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
            self.path = self.folder / f"{stamp}.json"
        saved = {
            "model": self.model if isinstance(self.model, str) else None,
            "messages": ModelMessagesTypeAdapter.dump_python(
                self._messages, mode="json"
            ),
            "events": self._events,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(saved, indent=1))
