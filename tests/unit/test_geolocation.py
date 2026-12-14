"""A geolocation: a decimal latitude and longitude, with what the label said."""

import math

import pytest
import yaml
from pydantic import ValidationError

import collectra
from collectra.types.base import ArtefactNode
from collectra.types.geolocation import Geolocation
from collectra.utils import load_class_from_string


def point(**kwargs) -> Geolocation:
    defaults = dict(name="geolocation_decimal", latitude=-37.8136, longitude=144.9631)
    return Geolocation(**{**defaults, **kwargs})


# --- its fields -------------------------------------------------------------------


def test_it_is_a_collectra_type():
    assert collectra.Geolocation is Geolocation
    assert load_class_from_string("collectra.Geolocation") is Geolocation


def test_a_latitude_and_longitude_are_needed():
    with pytest.raises(ValidationError):
        Geolocation(name="g", latitude=-37.8)
    with pytest.raises(ValidationError):
        Geolocation(name="g", longitude=144.9)


@pytest.mark.parametrize(
    "field, value",
    [
        ("latitude", 90.01),
        ("latitude", -91),
        ("longitude", 180.5),
        ("longitude", -181),
        ("latitude", math.nan),
        ("longitude", math.inf),
        ("latitude", "south"),
        ("uncertainty_m", -1),
    ],
)
def test_a_value_that_cannot_be_on_the_earth_is_refused(field, value):
    with pytest.raises(ValidationError):
        point(**{field: value})


def test_the_ends_of_the_ranges_are_allowed():
    assert point(latitude=-90, longitude=180).latitude == -90


def test_numbers_written_as_text_are_read():
    # A typographic minus, as a label or a model may write it.
    item = point(latitude="−37.8", longitude=" 144.96 ")
    assert (item.latitude, item.longitude) == (-37.8, 144.96)


def test_it_keeps_what_the_label_said_and_how_it_was_converted():
    item = point(
        verbatim="37°48'49\"S 144°57'47\"E", method="degrees, minutes, seconds"
    )
    assert item.datum == "WGS84"
    assert item.uncertainty_m is None
    assert item.verbatim.startswith("37°48")


def test_its_text_is_the_latitude_and_longitude():
    assert point()() == "-37.8136, 144.9631"
    assert point(latitude=10, longitude=-0.1234567891)() == "10, -0.123457"


# --- degrees, minutes and seconds --------------------------------------------------


@pytest.mark.parametrize(
    "latitude, longitude, said",
    [
        (-37.8136, 144.9631, ("37°48′49″ S", "144°57′47″ E")),
        (51.5, -0.1278, ("51°30′00″ N", "0°07′40″ W")),
        (0, 0, ("0°00′00″ N", "0°00′00″ E")),
        (-37.9999999, 179.99999, ("38°00′00″ S", "180°00′00″ E")),
    ],
)
def test_it_is_said_in_degrees_minutes_and_seconds(latitude, longitude, said):
    assert point(latitude=latitude, longitude=longitude).dms() == said


# --- distance ----------------------------------------------------------------------


def test_the_distance_between_two_places_is_along_the_earth():
    melbourne = point()
    sydney = point(latitude=-33.8688, longitude=151.2093)
    assert melbourne.distance_km(sydney) == pytest.approx(713.4, abs=1)
    assert melbourne.distance_km(melbourne) == 0


def test_the_distance_is_short_across_the_date_line():
    east = point(latitude=0, longitude=179.9)
    west = point(latitude=0, longitude=-179.9)
    assert east.distance_km(west) == pytest.approx(22.2, abs=0.1)


# --- saving and loading ---------------------------------------------------------------


def test_it_is_saved_without_empty_details():
    saved = point().serialize()
    assert saved["type"] == "collectra.Geolocation"
    assert (saved["latitude"], saved["longitude"], saved["datum"]) == (
        -37.8136,
        144.9631,
        "WGS84",
    )
    for empty in ("uncertainty_m", "verbatim", "method"):
        assert empty not in saved


def test_it_is_saved_with_its_details():
    saved = point(uncertainty_m=1850, verbatim="37°48'S", method="m").serialize()
    assert (saved["uncertainty_m"], saved["verbatim"], saved["method"]) == (
        1850,
        "37°48'S",
        "m",
    )


def test_it_is_loaded_from_a_page(tmp_path):
    page = tmp_path / "a.hespi"
    page.mkdir()
    saved = point(id="geolocation_decimal", uncertainty_m=1850, parents=["geolocation"])
    (page / "results.yaml").write_text(
        yaml.safe_dump(
            {
                "results": {"type": "collectra.Results"},
                "geolocation_decimal": saved.serialize(),
            },
            allow_unicode=True,
        )
    )
    node = ArtefactNode("geolocation_decimal", types={Geolocation})
    node.process("geolocation_decimal", page)
    [loaded] = node.items.values()
    assert isinstance(loaded, Geolocation)
    assert loaded() == "-37.8136, 144.9631"
    assert loaded.uncertainty_m == 1850 and loaded.parents == ["geolocation"]


def test_it_is_loaded_with_others_from_a_page_for_a_task(tmp_path):
    # As a task's inputs are loaded: by batch_process.
    page = tmp_path / "a.hespi"
    page.mkdir()
    (page / "results.yaml").write_text(
        yaml.safe_dump(
            {
                "results": {"type": "collectra.Results"},
                "geolocation_decimal": point(id="geolocation_decimal").serialize(),
            }
        )
    )
    node = ArtefactNode("geolocation_decimal", types={Geolocation})
    [loaded] = ArtefactNode.batch_process(page, [node])
    assert isinstance(loaded, Geolocation) and loaded.latitude == -37.8136


def test_an_entry_whose_type_is_not_an_artefact_is_still_read_as_text(tmp_path):
    from collectra.types.texts import Text

    page = tmp_path / "a.hespi"
    page.mkdir()
    (page / "results.yaml").write_text(
        yaml.safe_dump({"note": {"type": "holotype", "where": "Melbourne"}})
    )
    node = ArtefactNode("note", types={Text})
    node.process("note", page)
    [loaded] = node.items.values()
    assert "holotype" in loaded()


def test_it_is_not_read_from_a_file_of_its_own():
    assert Geolocation.file_extensions() == set()


# --- shown in the GUI -----------------------------------------------------------------


def test_it_is_described_in_words():
    item = point(uncertainty_m=1850, verbatim="37°48'49\"S 144°57'47\"E", method="dms")
    assert item.describe() == [
        "Latitude: -37.8136 (37°48′49″ S)",
        "Longitude: 144.9631 (144°57′47″ E)",
        "Datum: WGS84",
        "Uncertainty: ±1.85 km",
        "The label says: 37°48'49\"S 144°57'47\"E",
        "Converted from: dms",
    ]


def test_a_small_uncertainty_is_in_metres_and_missing_details_are_left_out():
    said = "\n".join(point(uncertainty_m=30).describe())
    assert "Uncertainty: ±30 m" in said
    assert "label says" not in said and "Converted" not in said


def test_it_is_shown_on_a_map_with_its_page_and_fields(tmp_path):
    from collectra.display import DisplayContext

    item = point(id="geolocation_decimal", uncertainty_m=1850)
    shown = item.display(DisplayContext({}, tmp_path))
    assert shown == {
        "coordinate_review_status": "converted_directly",
        "coordinate_review_reason": "",
        "coordinate_candidates": [],
        "kind": "geolocation",
        "label": "geolocation_decimal",
        "target_id": "geolocation_decimal",
        "latitude": -37.8136,
        "longitude": 144.9631,
        "uncertainty_m": 1850,
        "lines": item.describe(),
        "page": str(tmp_path.resolve()),
    }
