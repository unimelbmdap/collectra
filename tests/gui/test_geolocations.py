"""The GUI's map of geolocations: one point for each loaded page that has one."""

import os
import time

import pytest
import yaml

from collectra.gui.backend import GUIBackend
from collectra.pipelines.base import Pipeline


def write_page(root, name, **entries):
    page = root / f"{name}.plc"
    page.mkdir(parents=True)
    (page / "results.yaml").write_text(
        yaml.safe_dump(
            {"results": {"type": "collectra.Results"}, **entries}, allow_unicode=True
        )
    )
    return page


def place(latitude, longitude, id="place", **extra):
    return {
        "type": "collectra.Geolocation",
        "id": id,
        "latitude": latitude,
        "longitude": longitude,
        **extra,
    }


@pytest.fixture
def pages(tmp_path):
    root = tmp_path / "pages"
    return [
        write_page(
            root,
            "a",
            place=place(-37.8, 144.9, uncertainty_m=2400, verbatim="37°48'S 144°54'E"),
        ),
        write_page(
            root, "b", note={"type": "collectra.Text", "id": "note", "data": "no place"}
        ),
        write_page(
            root,
            "c",
            place=[place(-12.1, 49.3, id="place-1"), place(-13.2, 49.7, id="place-2")],
        ),
        write_page(root, "d", place=place(137.8, 1)),  # not on the earth: left out
        write_page(root, "e", other=place(1, 2, id="other")),
    ]


@pytest.fixture
def backend(tmp_path, pages):
    (tmp_path / "pipeline").mkdir()
    found = GUIBackend(
        Pipeline("Places", "plc", "0.1.0", path=str(tmp_path / "pipeline"))
    )
    found._collectra_folders = [
        {"name": page.name, "path": str(page), "yaml_path": str(page / "results.yaml")}
        for page in pages
    ]
    return found


def test_each_page_with_a_geolocation_of_the_label_is_a_point(backend, pages):
    found = backend.get_geolocations("place")
    assert found["success"] is True
    assert found["label"] == "place" and found["total"] == 5
    assert all(
        p["coordinate_review_status"] == "converted_directly" for p in found["points"]
    )
    assert [
        {
            k: v
            for k, v in p.items()
            if k
            not in {
                "method",
                "datum",
                "coordinate_review_status",
                "coordinate_review_reason",
                "coordinate_candidates",
            }
        }
        for p in found["points"]
    ] == [
        {
            "index": 0,
            "page": "a.plc",
            "path": str(pages[0]),
            "id": "place",
            "latitude": -37.8,
            "longitude": 144.9,
            "uncertainty_m": 2400,
            "verbatim": "37°48'S 144°54'E",
        },
        {
            "index": 2,
            "page": "c.plc",
            "path": str(pages[2]),
            "id": "place-1",
            "latitude": -12.1,
            "longitude": 49.3,
            "uncertainty_m": None,
            "verbatim": "",
        },
        {
            "index": 2,
            "page": "c.plc",
            "path": str(pages[2]),
            "id": "place-2",
            "latitude": -13.2,
            "longitude": 49.7,
            "uncertainty_m": None,
            "verbatim": "",
        },
    ]


def test_it_says_how_many_pages_have_one(backend):
    assert backend.get_geolocations("place")["pages"] == 2
    assert backend.get_geolocations("other")["pages"] == 1


def test_a_page_that_cannot_be_read_is_left_out(backend, pages):
    (pages[0] / "results.yaml").write_text("place: [unclosed")
    found = backend.get_geolocations("place")
    assert [p["page"] for p in found["points"]] == ["c.plc", "c.plc"]


def test_a_page_whose_results_have_gone_is_left_out(backend, pages):
    (pages[0] / "results.yaml").unlink()
    found = backend.get_geolocations("place")
    assert [p["page"] for p in found["points"]] == ["c.plc", "c.plc"]


def test_an_entry_of_a_type_that_cannot_be_found_is_left_out(backend, pages):
    (pages[0] / "results.yaml").write_text(
        yaml.safe_dump({"place": {**place(-37.8, 144.9), "type": "no.such.Type"}})
    )
    found = backend.get_geolocations("place")
    assert [p["page"] for p in found["points"]] == ["c.plc", "c.plc"]


def test_pages_are_read_again_only_when_they_change(backend, pages, monkeypatch):
    backend.get_geolocations("place")
    reads = []
    real = yaml.load
    monkeypatch.setattr(yaml, "load", lambda *a, **k: reads.append(1) or real(*a, **k))
    backend.get_geolocations("place")
    assert reads == []
    results = pages[0] / "results.yaml"
    results.write_text(yaml.safe_dump({"place": place(-38, 145)}))
    later = time.time() + 5
    os.utime(results, (later, later))
    found = backend.get_geolocations("place")
    assert len(reads) == 1
    assert found["points"][0]["latitude"] == -38


def test_with_no_pages_there_are_no_points(tmp_path):
    (tmp_path / "pipeline").mkdir()
    backend = GUIBackend(
        Pipeline("Places", "plc", "0.1.0", path=str(tmp_path / "pipeline"))
    )
    assert backend.get_geolocations("place") == {
        "success": True,
        "label": "place",
        "total": 0,
        "pages": 0,
        "points": [],
        "tiles": None,
    }


def test_a_tile_server_of_ones_own_can_be_set(backend, monkeypatch):
    monkeypatch.setenv(
        "COLLECTRA_MAP_TILES", "https://tiles.example.org/{z}/{x}/{y}.png"
    )
    monkeypatch.setenv("COLLECTRA_MAP_ATTRIBUTION", "© Example Museum")
    assert backend.get_geolocations("place")["tiles"] == {
        "url": "https://tiles.example.org/{z}/{x}/{y}.png",
        "attribution": "© Example Museum",
    }
    monkeypatch.delenv("COLLECTRA_MAP_ATTRIBUTION")
    assert backend.get_geolocations("place")["tiles"]["attribution"] == ""


def test_the_pipelines_geolocations_are_listed_for_the_map_tab(tmp_path):
    pipeline = Pipeline(
        "Places",
        "plc",
        "0.1.0",
        path=str(tmp_path),
        geo_converter={"type": "collectra.GeoConverter"},
        converter={
            "type": "collectra.GeolocationConverter",
            "input": ["geolocation"],
            "output": "geolocation_decimal",
            "converter": "geo_converter",
        },
    )
    found = GUIBackend(pipeline).get_geolocation_labels()
    assert found == {"success": True, "labels": ["geolocation_decimal"]}


def test_a_pipeline_without_geolocations_lists_none(tmp_path):
    (tmp_path / "pipeline").mkdir()
    backend = GUIBackend(
        Pipeline("Places", "plc", "0.1.0", path=str(tmp_path / "pipeline"))
    )
    assert backend.get_geolocation_labels() == {"success": True, "labels": []}


def test_a_pipeline_that_cannot_connect_lists_none(tmp_path, monkeypatch):
    (tmp_path / "pipeline").mkdir()
    pipeline = Pipeline("Places", "plc", "0.1.0", path=str(tmp_path / "pipeline"))

    def broken():
        raise ValueError("no")

    monkeypatch.setattr(pipeline, "_ensure_workflow_connected", broken)
    assert GUIBackend(pipeline).get_geolocation_labels() == {
        "success": True,
        "labels": [],
    }


def test_map_exposes_review_reason_and_both_candidates(backend, pages):
    from collectra.resources.geo_converter import GeoConverter

    found = GeoConverter(name="geo").convert("0.50N-11.10E").geolocation("place")
    (pages[0] / "results.yaml").write_text(yaml.safe_dump({"place": found.serialize()}))
    point = backend.get_geolocations("place")["points"][0]
    assert point["coordinate_review_status"] == "needs_review"
    assert "convention" in point["coordinate_review_reason"]
    assert len(point["coordinate_candidates"]) == 2
