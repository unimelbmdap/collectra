"""The MCP server's side of the GUI link: see the open page, show a page, and
tell the GUI when an edit changed a page."""

import asyncio

import pytest
from mcp import Client

from collectra.gui import assistant_link
from collectra.gui.assistant_link import AssistantLink
from collectra.mcp_server.gui import GUIClient
from collectra.mcp_server.server import build_server
from tests.unit.test_mcp_results import make_pipeline, write_page


@pytest.fixture(autouse=True)
def links_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(assistant_link, "link_folder", lambda: tmp_path / "links")


class FakeGUI:
    """The GUI's handlers, recording what they were asked."""

    def __init__(self, page=None):
        self.page = page
        self.calls = []

    def handlers(self):
        def state(body):
            return {"pipeline": "Described", "page": self.page, "pages": 2}

        def show(body):
            if body["page"].endswith("missing.dsc"):
                raise ValueError("not in the GUI's list of pages")
            self.calls.append(("open", body))
            return {"shown": True, **body}

        def changed(body):
            self.calls.append(("changed", body))
            return {"reloaded": body["page"] == self.page}

        return {
            ("GET", "/state"): state,
            ("POST", "/open"): show,
            ("POST", "/changed"): changed,
        }


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "results"
    write_page(folder, "a")
    write_page(folder, "b")
    return folder


@pytest.fixture
def gui(folder):
    fake = FakeGUI(page=str(folder / "a.dsc"))
    link = AssistantLink("Described", fake.handlers())
    link.start()
    yield fake
    link.stop()


@pytest.fixture
def server(tmp_path, folder):
    return build_server(make_pipeline(tmp_path), roots=[folder])


def call(server, tool, **arguments):
    async def go():
        async with Client(server) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(go())


# --- the client -----------------------------------------------------------------------


def test_the_client_sees_the_open_page(gui, folder):
    assert GUIClient("Described").status() == {
        "open": True,
        "pipeline": "Described",
        "page": str(folder / "a.dsc"),
        "pages": 2,
    }


def test_the_client_knows_when_no_gui_is_open():
    assert GUIClient("Described").status() == {"open": False}


def test_the_client_treats_a_gui_that_stopped_answering_as_closed(gui, monkeypatch):
    monkeypatch.setattr(GUIClient, "TIMEOUT", 0.5)
    link = assistant_link.read_link("Described")
    link["port"] = 1  # nothing listens there
    monkeypatch.setattr(assistant_link, "read_link", lambda name: link)
    assert GUIClient("Described").status() == {"open": False}


def test_showing_without_a_gui_says_how_to_open_one():
    with pytest.raises(ValueError, match="not open.*gui"):
        GUIClient("Described").show("/x.dsc")


def test_a_gui_error_is_passed_on(gui):
    with pytest.raises(ValueError, match="not in the GUI's list"):
        GUIClient("Described").show("/missing.dsc")


def test_telling_about_a_change_without_a_gui_is_harmless():
    assert GUIClient("Described").changed("/x.dsc") == "not open"


# --- the tools ------------------------------------------------------------------------


def test_gui_status_tool(server, gui, folder):
    status = call(server, "gui_status").structured_content
    assert status["open"] is True and status["page"] == str(folder / "a.dsc")


def test_gui_show_tool_opens_a_page_and_artefact(server, gui, folder):
    page = str(folder / "b.dsc")
    result = call(server, "gui_show", page=page, artefact="summary")
    assert not result.is_error
    assert gui.calls == [("open", {"page": page, "artefact": "summary"})]


def test_gui_show_tool_refuses_a_page_outside_the_allowed_folders(
    server, gui, tmp_path
):
    other = write_page(tmp_path / "other", "z")
    result = call(server, "gui_show", page=str(other))
    assert result.is_error and "outside" in result.content[0].text
    assert gui.calls == []


def test_gui_show_tool_without_a_gui_is_an_error(server, folder):
    result = call(server, "gui_show", page=str(folder / "a.dsc"))
    assert result.is_error and "not open" in result.content[0].text


def test_an_edit_tells_the_gui_which_page_changed(server, gui, folder):
    page = str(folder / "a.dsc")
    result = call(
        server, "edit_value", page=page, artefact="summary", value="New", reason="why"
    )
    assert result.structured_content["gui"] == "reloaded"
    assert gui.calls == [("changed", {"page": page})]


def test_an_edit_to_a_page_not_open_in_the_gui_updates_its_tables(server, gui, folder):
    page = str(folder / "b.dsc")
    result = call(
        server, "edit_value", page=page, artefact="summary", value="New", reason="why"
    )
    assert result.structured_content["gui"] == "updated"


def test_an_edit_without_a_gui_says_so(server, folder):
    result = call(
        server,
        "edit_value",
        page=str(folder / "a.dsc"),
        artefact="summary",
        value="New",
        reason="why",
    )
    assert result.structured_content["gui"] == "not open"


def test_an_edit_that_changes_nothing_does_not_tell_the_gui(server, gui, folder):
    page = str(folder / "a.dsc")
    call(
        server,
        "edit_value",
        page=page,
        artefact="summary",
        value="A page about fossils",
        reason="why",
    )
    assert gui.calls == []
