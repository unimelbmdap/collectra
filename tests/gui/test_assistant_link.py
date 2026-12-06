"""The GUI's link for an assistant: a local HTTP server that the pipeline's MCP
server calls to see the open page, show a page, or say a page has changed.
"""

import json
import os
import stat
import urllib.error
import urllib.request

import pytest
import yaml
from PIL import Image

from collectra.gui import assistant_link
from collectra.gui.assistant_link import AssistantLink, link_path, read_link
from collectra.gui.backend import GUIBackend

REAL_LINK_FOLDER = assistant_link.link_folder  # before the tests replace it


def test_link_files_are_kept_in_collectras_state_folder():
    folder = REAL_LINK_FOLDER()
    assert folder.name == "gui-links" and "collectra" in folder.parts


@pytest.fixture(autouse=True)
def links_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(assistant_link, "link_folder", lambda: tmp_path / "links")


def request(link, method, path, body=None, token=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{link['port']}{path}", data=data, method=method
    )
    req.add_header("Authorization", f"Bearer {token or link['token']}")
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


@pytest.fixture
def served():
    calls = []

    def show(body):
        if body.get("page") == "bad":
            raise ValueError("No such page")
        calls.append(body)
        return {"shown": True}

    link = AssistantLink(
        "Grapto",
        {
            ("GET", "/state"): lambda body: {"page": "/a.grapto"},
            ("POST", "/open"): show,
        },
    )
    link.start()
    yield link, calls
    link.stop()


# --- the link server ---------------------------------------------------------------


def test_starting_writes_a_private_link_file(served):
    link, _ = served
    data = json.loads(link_path("Grapto").read_text())
    assert data["port"] == link.port and data["pid"] == os.getpid()
    assert len(data["token"]) >= 32
    assert stat.S_IMODE(link_path("Grapto").stat().st_mode) == 0o600


def test_read_link_finds_a_running_gui(served):
    link, _ = served
    assert read_link("Grapto")["port"] == link.port


def test_read_link_ignores_a_missing_or_dead_link(tmp_path):
    assert read_link("Grapto") is None
    path = link_path("Grapto")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"port": 1, "token": "t", "pid": 2**22 + 12345}))
    assert read_link("Grapto") is None
    path.write_text("not json")
    assert read_link("Grapto") is None


def test_a_request_with_the_token_is_answered(served):
    assert request(read_link("Grapto"), "GET", "/state") == (200, {"page": "/a.grapto"})


def test_a_request_without_the_token_is_refused(served):
    status, body = request(read_link("Grapto"), "GET", "/state", token="wrong")
    assert status == 403 and "token" in body["error"]


def test_a_posted_body_reaches_its_handler(served):
    _, calls = served
    status, body = request(read_link("Grapto"), "POST", "/open", {"page": "/a.grapto"})
    assert (status, body) == (200, {"shown": True})
    assert calls == [{"page": "/a.grapto"}]


def test_a_handler_error_is_a_plain_message(served):
    status, body = request(read_link("Grapto"), "POST", "/open", {"page": "bad"})
    assert (status, body) == (400, {"error": "No such page"})


def test_an_unknown_path_is_not_found(served):
    status, body = request(read_link("Grapto"), "GET", "/nothing")
    assert status == 404 and body["error"]


def test_a_body_that_is_not_json_is_refused(served):
    link = read_link("Grapto")
    req = urllib.request.Request(
        f"http://127.0.0.1:{link['port']}/open", data=b"{oops", method="POST"
    )
    req.add_header("Authorization", f"Bearer {link['token']}")
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(req, timeout=5)
    assert error.value.code == 400


def test_stopping_removes_the_link_file(served):
    link, _ = served
    link.stop()
    assert not link_path("Grapto").exists()
    link.stop()  # stopping twice is harmless


def test_stopping_leaves_a_newer_guis_link_file(served):
    link, _ = served
    link_path("Grapto").write_text(json.dumps({"port": 9, "token": "x", "pid": 1}))
    link.stop()
    assert link_path("Grapto").exists()


def test_stopping_after_the_link_file_has_gone_is_harmless(served):
    link, _ = served
    link_path("Grapto").unlink()
    link.stop()
    assert link.port is not None and not link_path("Grapto").exists()


def test_link_files_are_named_safely():
    assert link_path("My Pipeline/2").name == "My_Pipeline_2.json"


# --- the backend's side ----------------------------------------------------------------


class FakePipeline:
    name = "demo"
    version = "1.0"
    ext = "collectra"


def make_page(root, name):
    folder = root / f"{name}.collectra"
    folder.mkdir()
    Image.new("RGB", (40, 30)).save(folder / "page.png")
    (folder / "results.yaml").write_text(
        yaml.safe_dump(
            {
                "page": {"type": "collectra.Image", "id": "page", "data": "page.png"},
                "words": [
                    {
                        "type": "collectra.Text",
                        "id": "words-1",
                        "parents": "page",
                        "data": "hello",
                    },
                    {
                        "type": "collectra.Text",
                        "id": "words-2",
                        "parents": "page",
                        "data": "there",
                    },
                ],
            }
        )
    )
    return folder


@pytest.fixture
def pages(tmp_path):
    return [make_page(tmp_path, "p1"), make_page(tmp_path, "p2")]


@pytest.fixture
def backend(pages):
    backend = GUIBackend(FakePipeline())
    backend._collectra_folders = [
        {
            "name": page.name,
            "path": str(page),
            "yaml_path": str(page / "results.yaml"),
            "image_path": None,
        }
        for page in pages
    ]
    # As the window does: get the page's paths, then load it.
    folder = backend.load_collectra_folder(0)
    assert backend.load_yaml(folder["yaml_path"])["success"]
    return backend


def test_the_state_is_the_open_page(backend, pages):
    state = backend._assistant_state({})
    assert state == {"pipeline": "demo", "page": str(pages[0]), "pages": 2}


def test_the_state_without_an_open_page(pages):
    assert GUIBackend(FakePipeline())._assistant_state({})["page"] is None


def test_showing_a_page_asks_the_window_to_open_it(backend, pages):
    shown = backend._assistant_open({"page": str(pages[1])})
    assert shown == {"shown": True, "page": str(pages[1]), "artefact": None}
    assert backend.take_assistant_requests() == [{"action": "open", "index": 1}]
    assert backend.take_assistant_requests() == []


def test_showing_an_artefact_selects_its_label(backend, pages):
    backend._assistant_open({"page": str(pages[1]), "artefact": "words-2"})
    assert backend.take_assistant_requests() == [
        {"action": "open", "index": 1, "label": "words"}
    ]
    backend._assistant_open({"page": str(pages[1]), "artefact": "words"})
    assert backend.take_assistant_requests()[0]["label"] == "words"


def test_showing_a_page_that_is_not_in_the_list_is_refused(backend, tmp_path):
    other = make_page(tmp_path, "other")
    with pytest.raises(ValueError, match="not in the GUI's list"):
        backend._assistant_open({"page": str(other)})


def test_showing_an_unknown_artefact_is_refused(backend, pages):
    with pytest.raises(ValueError, match="No artefact 'genus'"):
        backend._assistant_open({"page": str(pages[0]), "artefact": "genus"})


def test_a_change_to_the_open_page_reloads_it(backend, pages):
    results = pages[0] / "results.yaml"
    data = yaml.safe_load(results.read_text())
    data["words"][0]["data"] = "changed"
    results.write_text(yaml.safe_dump(data))
    assert backend._assistant_changed({"page": str(pages[0])}) == {"reloaded": True}
    assert backend.take_assistant_requests() == [{"action": "reload"}]
    assert backend._graph.get_data("words-1") == "changed"  # so no save undoes it


def test_a_change_to_another_page_refreshes_the_tables(backend, pages):
    assert backend._assistant_changed({"page": str(pages[1])}) == {"reloaded": False}
    assert backend.take_assistant_requests() == [{"action": "refresh"}]


def test_the_backend_starts_its_link_with_its_handlers(backend):
    link = backend.start_assistant_link()
    try:
        status, state = request(read_link("demo"), "GET", "/state")
        assert status == 200 and state["page"] == backend._assistant_state({})["page"]
    finally:
        link.stop()
