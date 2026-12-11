"""The GUI's chat tab: a conversation with the assistant, which can check the
open pipeline's results and build or edit pipelines, without leaving the window.

``ChatAPI`` is a part of ``GUIBackend``: its ``chat_*`` methods are what the
chat tab calls. The conversation itself is a ``collectra.assistant.chat.Chat``:
a message starts a turn in the background, and the tab polls for what it says
and does. A tool that changes a pipeline, or runs one, waits for the curator
to agree ("Apply?") first; an edit to a page's values does not, as it is
recorded and shows in the window at once.

Conversations are saved in the pipeline's folder, in ``.chats``.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from platformdirs import user_state_dir

from collectra.assistant.tools import ImageResult, Tool, ToolKind

if TYPE_CHECKING:
    from collectra.assistant.chat import Chat
    from collectra.gui.data_display import CollectraGraph
    from collectra.pipelines.base import Pipeline

__all__ = ["CHAT_FOLDER", "DEFAULT_MODEL", "ChatAPI"]

CHAT_FOLDER = ".chats"
MODEL_FILE = "model.txt"  # the model the curator chose, in the chat folder
DEFAULT_MODEL = "anthropic:claude-opus-5-5"
TITLE_LENGTH = 60

CHAT_NOTES = """\
## This chat

You are talking with the curator in the chat tab of the {name} pipeline's
window. Its pipeline file is in {where}. Each message comes with what the
window shows: the page that is open, and the artefact the curator selected,
with its image when it is an image. When they say "this", they mean that.

When you call a tool that changes a pipeline or runs one, the window asks the
curator "Apply?", and the tool runs only if they agree. So first say, in a
sentence, what it will change and why. If they do not agree, ask what they
would like instead. An edit to a page's value (edit_value) is made without
asking; it is recorded and shows in the window at once.

A change to this window's own pipeline takes effect when the window restarts;
the chat offers the curator a restart button. Keep answers short.
"""


def _failure(error: Exception) -> dict:
    return {"success": False, "error": str(error)}


class ChatAPI:
    """The chat tab's side of ``GUIBackend``."""

    _pipeline: Pipeline
    _graph: CollectraGraph | None
    _chat: Chat | None = None
    _chat_results = None  # ResultsTools, when the pipeline has a folder
    _chat_model: str = DEFAULT_MODEL
    _collectra_folders: list[dict]

    # --- the conversation ------------------------------------------------------

    def _pipeline_folder(self) -> Path | None:
        path = getattr(self._pipeline, "path", None)
        return Path(path).resolve() if path else None

    def _chat_folder(self) -> Path:
        folder = self._pipeline_folder()
        if folder is not None:
            return folder / CHAT_FOLDER
        state = Path(user_state_dir("collectra", appauthor=False))
        return state / "chats" / self._pipeline.name

    def _chat_session(self) -> Chat:
        """The conversation, begun (or opened again) when first asked for."""
        if self._chat is None:
            from collectra.assistant.chat import Chat
            from collectra.assistant.tools.builder import BuilderTools, guide
            from collectra.assistant.tools.results import ResultsTools
            from collectra.mcp_server.builder import instructions as building
            from collectra.mcp_server.server import instructions as checking

            folder = self._pipeline_folder()
            toolsets: list[object] = []
            parts = [guide()]
            if folder is not None:
                self._chat_results = ResultsTools(self._pipeline)
                toolsets.append(self._chat_results)
                parts.append(checking(self._pipeline, None))
            toolsets.append(BuilderTools())
            parts.append(building([]))
            parts.append(
                CHAT_NOTES.format(
                    name=self._pipeline.name, where=folder or "no folder yet"
                )
            )
            self._chat_model = self._chosen_model()
            self._chat = Chat(
                model=self._chat_model,
                toolsets=toolsets,
                instructions="\n\n".join(parts),
                folder=self._chat_folder(),
                approve=self._chat_asks,
                changes=self._chat_changed,
            )
            latest = Chat.latest(self._chat.folder)
            if latest is not None:
                self._chat.open(latest)
        return self._chat

    @staticmethod
    def _chat_asks(found: Tool) -> bool:
        """Whether the curator must agree before ``found`` is used: every
        tool that changes a pipeline or runs one."""
        from collectra.assistant.tools.builder import BuilderTools

        builds = isinstance(getattr(found.function, "__self__", None), BuilderTools)
        return builds and found.kind != ToolKind.READ

    def _chat_changed(self, name: str, args: dict) -> dict | None:
        """What the window should show again after the tool ``name`` ran."""
        folder = self._pipeline_folder()
        if "folder" not in args or folder is None:
            return None
        if Path(str(args["folder"])).expanduser().resolve() != folder:
            return None
        return {"what": "pipeline", "folder": str(folder)}

    def _chat_context(self, node_id: str) -> tuple[str, list[ImageResult]]:
        """What the window shows, for the assistant: the pipeline, the open
        page, and the selected artefact (with its image, if it is one)."""
        folder = self._pipeline_folder()
        lines = [
            f"Pipeline: {self._pipeline.name}" + (f", in {folder}." if folder else ".")
        ]
        page = self._open_page()
        if page is None:
            lines.append("No page is open.")
            return "\n".join(lines), []
        lines.append(f"Open page: {page}")
        node = self._graph.get_node(node_id) if node_id and self._graph else None
        images = []
        if node is not None:
            lines.append(
                f"Selected artefact: {node_id} (label {node.label}, type {node.type})"
            )
            try:
                data, format = self._chat_results.results.image(page, node_id)
                images.append(ImageResult(data=data, format=format))
            except ValueError:  # not an image
                lines.append(f"Its value: {node.data}")
        return "\n".join(lines), images

    # --- what the chat tab calls ----------------------------------------------------

    def chat_send(self, text: str, node_id: str = "") -> dict:
        """Send the curator's message, with what the window shows; ``node_id``
        is the selected artefact, if any."""
        session = self._chat_session()
        try:
            context, images = self._chat_context(node_id)
            session.send(text, context=context, images=images)
        except ValueError as error:
            return _failure(error)
        return {"success": True}

    def chat_poll(self, since: int = 0) -> dict:
        """What has happened since the first ``since`` events, the state of the
        turn (idle, running or waiting), the cost so far and the model."""
        polled = self._chat_session().poll(since)
        return {
            "success": True,
            "model": self._chat_model,
            "ext": self._pipeline.ext,
        } | polled

    def chat_show_page(self, page: str) -> dict:
        """Open a page named in the chat (by its folder's name or path) in the
        window, if it is in the window's list of pages."""
        named = Path(page).expanduser()
        for index, folder in enumerate(self._collectra_folders):
            path = Path(folder["path"])
            if named == path or str(named) == path.name:
                self._assistant_ask({"action": "open", "index": index})
                return {"success": True}
        return _failure(ValueError(f"{page} is not in the window's list of pages"))

    def chat_decide(self, call_id: str, approved: bool) -> dict:
        """The curator's answer to "Apply?" for the tool call ``call_id``."""
        try:
            self._chat_session().decide(call_id, approved)
        except ValueError as error:
            return _failure(error)
        return {"success": True}

    def chat_stop(self) -> dict:
        self._chat_session().stop()
        return {"success": True}

    def chat_new(self) -> dict:
        """Start a new conversation; the last one stays saved."""
        self._chat_session().new()
        return {"success": True}

    def chat_conversations(self) -> dict:
        """The saved conversations, newest first, each titled by its first
        message."""
        session = self._chat_session()
        saved = sorted(
            session.folder.glob("*.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        return {
            "success": True,
            "conversations": [
                {
                    "path": str(path),
                    "title": _title(path),
                    "when": datetime.fromtimestamp(path.stat().st_mtime).isoformat(
                        timespec="minutes"
                    ),
                    "current": path == session.path,
                }
                for path in saved
            ],
        }

    def chat_open(self, path: str) -> dict:
        """Go on with a saved conversation."""
        session = self._chat_session()
        found = Path(path).expanduser().resolve()
        if found.parent != session.folder.resolve() or found.suffix != ".json":
            return _failure(ValueError(f"{found} is not one of this pipeline's chats"))
        session.open(found)
        return {"success": True}

    # --- the model -------------------------------------------------------------

    def _chosen_model(self) -> str:
        """The model the curator chose, or the pipeline's shared ``llm``
        value, or the default."""
        chosen = self._chat_folder() / MODEL_FILE
        if chosen.is_file():
            return chosen.read_text().strip()
        folder = self._pipeline_folder()
        if folder is not None:
            from collectra.pipelines.definition import PipelineDefinition

            definition = PipelineDefinition.load(folder)
            if "llm" in definition.values():
                return str(definition.entry("llm"))
        return DEFAULT_MODEL

    def chat_set_model(self, model: str) -> dict:
        """Use ``model`` (as provider:model) from the next message on, and
        remember it; a blank one goes back to the default."""
        from collectra.tasks.llms import LLMSetupError, model_id

        session = self._chat_session()
        chosen = self._chat_folder() / MODEL_FILE
        try:
            if session.state == "running":
                raise ValueError("still answering: stop this turn first")
            model = model.strip()
            if model:
                model = model_id(model)
        except (ValueError, LLMSetupError) as error:
            return _failure(error)
        if model:
            chosen.parent.mkdir(parents=True, exist_ok=True)
            chosen.write_text(model + "\n")
        else:
            chosen.unlink(missing_ok=True)
            model = self._chosen_model()
        self._chat_model = session.model = model
        return {"success": True, "model": model}


def _title(path: Path) -> str:
    events = json.loads(path.read_text()).get("events", [])
    text = next((e["text"] for e in events if e["type"] == "user"), "")
    return text if len(text) <= TITLE_LENGTH else text[:TITLE_LENGTH] + "…"
