"""The MCP server's side of the GUI link: talk to the pipeline's open GUI, if any.

The GUI serves the link while it is open (see ``collectra.gui.assistant_link``);
this finds it through its link file and calls it.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from collectra.gui import assistant_link


class GUIClosed(Exception):
    """The pipeline's GUI is not open, or does not answer."""


class GUIClient:
    """Calls to the open GUI of the pipeline named ``pipeline_name``."""

    TIMEOUT = 5  # seconds: the GUI answers at once unless it has gone

    def __init__(self, pipeline_name: str):
        self.pipeline_name = pipeline_name

    def status(self) -> dict:
        """Whether the GUI is open and, if it is, the page it shows."""
        try:
            return {"open": True, **self._request("GET", "/state")}
        except GUIClosed:
            return {"open": False}

    def show(self, page: str, artefact: str | None = None) -> dict:
        """Open a page in the GUI, and select an artefact if one is given."""
        try:
            return self._request("POST", "/open", {"page": page, "artefact": artefact})
        except GUIClosed:
            name = self.pipeline_name
            raise ValueError(
                f"The {name} GUI is not open: start it with its gui command, "
                f"such as `{name.lower()} gui FOLDER`"
            ) from None

    def changed(self, page: str) -> str:
        """Tell the GUI a page changed: "reloaded" if it was the open page,
        "updated" if not, or "not open" if there is no GUI to tell."""
        try:
            reloaded = self._request("POST", "/changed", {"page": page})["reloaded"]
        except (GUIClosed, ValueError):
            return "not open"
        return "reloaded" if reloaded else "updated"

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        link = assistant_link.read_link(self.pipeline_name)
        if link is None:
            raise GUIClosed()
        request = urllib.request.Request(
            f"http://127.0.0.1:{link['port']}{path}",
            data=json.dumps(body).encode() if body is not None else None,
            method=method,
        )
        request.add_header("Authorization", f"Bearer {link['token']}")
        request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=self.TIMEOUT) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise ValueError(
                json.loads(error.read()).get("error", str(error))
            ) from None
        except OSError as error:  # refused, timed out: the GUI has gone
            raise GUIClosed() from error
