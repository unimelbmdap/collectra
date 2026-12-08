"""A local link from an assistant, through the pipeline's MCP server, to the GUI.

While the GUI is open it serves a small HTTP API on 127.0.0.1, on a port the
system picks. The port and a secret token are written to a link file, named
after the pipeline and readable only by the user, so the MCP server can find
the GUI and nothing else can use it. Every request must carry the token.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from platformdirs import user_state_dir

Handler = Callable[[dict], dict]


def link_folder() -> Path:
    """Where the link files of open GUIs are kept."""
    return Path(user_state_dir("collectra", appauthor=False)) / "gui-links"


def link_path(pipeline_name: str) -> Path:
    """The link file of a pipeline's GUI."""
    return link_folder() / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', pipeline_name)}.json"


def read_link(pipeline_name: str) -> dict | None:
    """The port and token of the pipeline's open GUI, or None if none is open."""
    try:
        link = json.loads(link_path(pipeline_name).read_text())
        os.kill(int(link["pid"]), 0)  # raises if that GUI has gone
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return link


class AssistantLink:
    """Serve ``handlers``, keyed by (method, path), while the GUI is open."""

    def __init__(self, pipeline_name: str, handlers: Mapping[tuple[str, str], Handler]):
        self.pipeline_name = pipeline_name
        self.handlers = dict(handlers)
        self.token = secrets.token_urlsafe(32)
        self.port: int | None = None
        self._server: ThreadingHTTPServer | None = None

    def start(self) -> None:
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._request_handler())
        self.port = self._server.server_address[1]
        threading.Thread(
            target=self._server.serve_forever, name="assistant-link", daemon=True
        ).start()
        path = link_path(self.pipeline_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Created private: the token in it is what lets a caller drive the GUI.
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.chmod(path, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            json.dump(
                {"port": self.port, "token": self.token, "pid": os.getpid()}, stream
            )

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        self._server = None
        path = link_path(self.pipeline_name)
        try:
            if json.loads(path.read_text()).get("token") == self.token:
                path.unlink()  # only our own: a newer GUI may have replaced it
        except (OSError, ValueError):
            pass

    def _request_handler(self) -> type[BaseHTTPRequestHandler]:
        link = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self._answer("GET")

            def do_POST(self) -> None:
                self._answer("POST")

            def _answer(self, method: str) -> None:
                if self.headers.get("Authorization") != f"Bearer {link.token}":
                    return self._send(403, {"error": "A valid token is needed"})
                handler = link.handlers.get((method, self.path))
                if handler is None:
                    return self._send(404, {"error": f"No {method} {self.path}"})
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(length) or b"{}")
                    return self._send(200, handler(body))
                except ValueError as error:
                    return self._send(400, {"error": str(error)})

            def _send(self, status: int, body: Any) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args) -> None:
                pass  # keep the GUI's console quiet

        return Handler
