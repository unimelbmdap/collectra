"""The GeoConverter: what a label says about a place, converted to a decimal
latitude and longitude by code, never guessed."""

import pytest

import collectra
from collectra.resources.geo_converter import (
    Conversion,
    ConversionRefused,
    GeoConverter,
)
from collectra.types.geolocation import Geolocation
from collectra.utils import load_class_from_string

# Flinders Peak, the worked example of the Geocentric Datum of Australia's
# technical manual: GDA94, and MGA zone 55.
FLINDERS_PEAK = (-(37 + 57 / 60 + 3.7203 / 3600), 144 + 25 / 60 + 29.5244 / 3600)
FLINDERS_PEAK_MGA = (273741.297, 5796489.777)


@pytest.fixture
def converter():
    return GeoConverter(name="geo_converter")


def place(conversion: Conversion) -> tuple[float, float]:
    return conversion.latitude, conversion.longitude


# --- degrees, as labels write them -----------------------------------------------


@pytest.mark.parametrize(
    "text, latitude, longitude, method",
    [
        (
            "37°48'49\"S 144°57'47\"E",
            -37.813611,
            144.963056,
            "degrees, minutes, seconds",
        ),
        ("37° 48.5' S, 144° 57.75' E", -37.808333, 144.9625, "degrees, minutes"),
        ("S 37.8136 E 144.9631", -37.8136, 144.9631, "decimal degrees"),
        ("-37.8136, 144.9631", -37.8136, 144.9631, "decimal degrees"),
        ("37 48 S 144 58 E", -37.8, 144.966667, "degrees, minutes"),
        ("Lat. 37°48'S Long. 144°58'E", -37.8, 144.966667, "degrees, minutes"),
        (
            "Latitude: 37°48′S, Longitude: 144°58′E",
            -37.8,
            144.966667,
            "degrees, minutes",
        ),
        ("37º48’S 144º58’E", -37.8, 144.966667, "degrees, minutes"),
        ("144°58'E 37°48'S", -37.8, 144.966667, "degrees, minutes"),
        ("37 deg 48 min S, 144 deg 58 min E", -37.8, 144.966667, "degrees, minutes"),
        ("37°48' South 144°58' East", -37.8, 144.966667, "degrees, minutes"),
        ("51°30'N 0°07'40\"W", 51.5, -0.127778, "degrees, minutes, seconds"),
        ("37S 144E", -37.0, 144.0, "degrees"),
        ("S37.8 E144.9", -37.8, 144.9, "decimal degrees"),
        ("37deg48min S 144deg58min E", -37.8, 144.966667, "degrees, minutes"),
    ],
)
def test_degrees_are_read_however_a_label_writes_them(
    converter, text, latitude, longitude, method
):
    found = converter.convert(text)
    assert place(found) == pytest.approx((latitude, longitude), abs=1e-6)
    assert found.method.startswith(method)
    assert found.verbatim == text


def test_without_a_hemisphere_it_is_refused(converter):
    with pytest.raises(ConversionRefused, match="hemisphere"):
        converter.convert("37°48' 144°58'")
    with pytest.raises(ConversionRefused, match="hemisphere"):
        converter.convert("37.8136 144.9631")


def test_a_hemisphere_can_be_given_as_the_locality_shows_it(converter):
    found = converter.convert(
        "37°48' 144°58'", latitude_hemisphere="S", longitude_hemisphere="E"
    )
    assert place(found) == pytest.approx((-37.8, 144.966667), abs=1e-6)
    assert "hemisphere given" in found.method


def test_labels_saying_which_is_the_longitude_are_followed(converter):
    # As a Hespi label gives it: the longitude first, without hemispheres.
    found = converter.convert(
        "Long.: 52° 57' 00\" Lat.: 03° 18' 00\"",
        latitude_hemisphere="N",
        longitude_hemisphere="W",
    )
    assert place(found) == pytest.approx((3.3, -52.95))
    labelled = converter.convert("Longitude 144°58'E, Latitude 37°48'S")
    assert place(labelled) == pytest.approx((-37.8, 144.966667))


def test_a_collection_can_say_its_hemispheres_once():
    converter = GeoConverter(
        name="geo_converter", latitude_hemisphere="S", longitude_hemisphere="E"
    )
    assert converter.convert("37°48' 144°58'").latitude == pytest.approx(-37.8)
    # What the label says comes first.
    assert converter.convert("37°48'N 144°58'E").latitude == pytest.approx(37.8)


def test_a_hemisphere_must_be_one_of_its_letters(converter):
    with pytest.raises(ConversionRefused, match="hemisphere"):
        converter.convert("37°48' 144°58'", latitude_hemisphere="E")
    with pytest.raises(ValueError):
        GeoConverter(name="g", longitude_hemisphere="north")


@pytest.mark.parametrize(
    "text, why",
    [
        ("37°75'S 144°58'E", "minutes"),
        ("37°48'75\"S 144°58'E", "seconds"),
        ("97°S 10°E", "latitude"),
        ("37°S 190°E", "longitude"),
        ("near Ballarat", "no coordinates"),
        ("37°48'S", "only one"),
        ("37°48'N 37°48'S", "two latitudes"),
        ("144°E 145°W", "two longitudes"),
        ("37 48 50 12 S 144 E", "cannot tell"),
        ("37°48'S 144°58'", "cannot tell which hemisphere"),
        ("37°48'S l44°58'E", "next to a number"),
        ("37°48'S 144°5O'E", "next to a number"),
        ("37 48 144", "cannot tell where the latitude ends"),
        ("37°S 144°E 12°S", "which two numbers"),
        ("Zone 61 273741 5796490 MGA94", "not a grid zone"),
        ("Zone 55 MGA94 12345", "easting and northing"),
        ("UTM Zone 55 273741 5796490 WGS84", "north or south"),
    ],
)
def test_what_cannot_be_a_place_is_refused_with_why(converter, text, why):
    with pytest.raises(ConversionRefused, match=why):
        converter.convert(text)


# --- how precise the label is --------------------------------------------------------


@pytest.mark.parametrize(
    "text, low, high",
    [
        ("37S 144E", 100_000, 200_000),  # whole degrees
        ("37°48'S 144°58'E", 2_000, 3_000),  # whole minutes
        ("37°48'49\"S 144°57'47\"E", 30, 50),  # whole seconds
        ("-37.8, 144.9", 10_000, 16_000),  # a tenth of a degree
        ("-37.8136, 144.9631", 10, 20),  # four decimals
    ],
)
def test_the_uncertainty_comes_from_how_precisely_the_label_is_written(
    converter, text, low, high
):
    assert low <= converter.convert(text).uncertainty_m <= high


def test_the_least_precise_of_the_two_sets_the_uncertainty(converter):
    mixed = converter.convert("37°48'49\"S 144°58'E").uncertainty_m
    assert mixed == converter.convert("37°48'S 144°58'E").uncertainty_m


# --- datums --------------------------------------------------------------------------


def test_it_is_given_in_wgs84_unless_asked_for_another(converter):
    assert converter.convert("-37.8, 144.9").datum == "WGS84"
    gda = GeoConverter(name="g", datum="GDA2020").convert("-37.8, 144.9")
    assert gda.datum == "GDA2020"


def test_a_datum_it_does_not_know_is_refused():
    with pytest.raises(ValueError, match="datum"):
        GeoConverter(name="g", datum="Mars2000")


def test_a_label_without_a_datum_is_taken_as_in_the_one_it_gives(converter):
    found = converter.convert("-37.8, 144.9")
    assert place(found) == (-37.8, 144.9)
    assert "datum not stated" in found.method


def test_a_datum_on_the_label_is_shifted_to_the_one_it_gives(converter):
    plain = converter.convert("37°57'03.7203\"S 144°25'29.5244\"E GDA94")
    old = converter.convert("37°57'03.7203\"S 144°25'29.5244\"E AGD66")
    # AGD66 is about 200 m from GDA94 and WGS84 in Victoria.
    shift = Geolocation(name="a", latitude=plain.latitude, longitude=plain.longitude)
    other = Geolocation(name="b", latitude=old.latitude, longitude=old.longitude)
    assert 150 < shift.distance_km(other) * 1000 < 250
    assert "AGD66" in old.method


def test_a_datum_can_be_given(converter):
    given = converter.convert("37°57'S 144°25'E", datum="AGD66")
    said = converter.convert("37°57'S 144°25'E AGD66")
    assert place(given) == place(said)


# --- grids ---------------------------------------------------------------------------


def test_a_grid_reference_is_converted_with_its_zone():
    converter = GeoConverter(name="g", datum="GDA94")
    found = converter.convert("Zone 55 E 273741.297 N 5796489.777 (MGA94)")
    assert place(found) == pytest.approx(FLINDERS_PEAK, abs=1e-6)
    assert found.method.startswith("grid: MGA zone 55")


@pytest.mark.parametrize(
    "text",
    [
        "55H 273741E 5796490N GDA94",
        "MGA94 Zone 55 273741 5796490",
        "E 273741 N 5796490 MGA zone 55",
    ],
)
def test_a_grid_reference_is_read_however_a_label_writes_it(text):
    found = GeoConverter(name="g", datum="GDA94").convert(text)
    assert place(found) == pytest.approx(FLINDERS_PEAK, abs=2e-5)


def test_a_grid_reference_without_its_zone_is_refused(converter):
    with pytest.raises(ConversionRefused, match="zone"):
        converter.convert("273741E 5796490N MGA94")
    found = GeoConverter(name="g", datum="GDA94").convert(
        "273741E 5796490N MGA94", zone=55
    )
    assert place(found) == pytest.approx(FLINDERS_PEAK, abs=2e-5)


def test_amg_without_its_year_is_refused_unless_the_datum_is_given(converter):
    with pytest.raises(ConversionRefused, match="AGD66 or AGD84"):
        converter.convert("AMG Zone 55 273741 5796490")
    assert converter.convert("AMG Zone 55 273741 5796490", datum="AGD66").latitude


def test_a_grid_reference_without_its_datum_is_refused(converter):
    with pytest.raises(ConversionRefused, match="datum"):
        converter.convert("Zone 55 273741 5796490")


def test_a_datum_given_that_it_does_not_know_is_refused(converter):
    with pytest.raises(ConversionRefused, match="datum 'Mars'"):
        converter.convert("-37.8, 144.9", datum="Mars")


def test_amg84_and_mga2020(converter):
    agd84 = converter.convert("AMG84 Zone 55 273741 5796490")
    assert "AGD84" in agd84.method
    assert agd84.latitude == pytest.approx(-37.95, abs=0.01)
    gda2020 = GeoConverter(name="g", datum="GDA2020").convert(
        "MGA2020 Zone 55 273741.297 5796489.777"
    )
    assert place(gda2020) == pytest.approx(FLINDERS_PEAK, abs=1e-6)
    assert gda2020.method == "grid: MGA zone 55 (GDA2020)"


def test_utm_north_or_south_from_its_band_or_as_given(converter):
    banded = converter.convert("55H 273741E 5796490N WGS84")
    given = converter.convert(
        "UTM Zone 55 273741 5796490 WGS84", latitude_hemisphere="S"
    )
    assert place(banded) == place(given)
    assert banded.latitude == pytest.approx(-37.95, abs=0.01)


def test_utm_in_wgs84(converter):
    found = converter.convert("UTM 55S 273741 5796490 WGS84")
    assert found.latitude == pytest.approx(-37.95, abs=0.01)
    assert found.longitude == pytest.approx(144.42, abs=0.01)


def test_a_grid_reference_is_as_uncertain_as_its_rounding(converter):
    found = converter.convert("Zone 55 273700 5796500 MGA94")
    assert 100 <= found.uncertainty_m <= 150  # to the nearest 100 m


# --- as a tool, for a language model ----------------------------------------------------


def test_as_a_tool_each_conversion_is_kept_under_an_id(converter):
    tool = converter.as_tool()
    assert tool.name == "geo_converter"
    said = tool.function("37°48'S 144°58'E")
    assert said.startswith("conversion-1: -37.8, 144.966667")
    kept = converter.conversion("conversion-1")
    assert place(kept) == pytest.approx((-37.8, 144.966667))
    assert tool.function("37°48' 144°58'", "S", "E").startswith("conversion-2: ")


def test_as_a_tool_a_refusal_says_why_and_keeps_nothing(converter):
    said = converter.as_tool().function("near Ballarat")
    assert said.startswith("Could not convert: ") and "no coordinates" in said
    with pytest.raises(KeyError):
        converter.conversion("conversion-1")


def test_a_conversion_becomes_a_geolocation(converter):
    found = converter.convert("37°48'S 144°58'E")
    item = found.geolocation("geolocation_decimal", parents=["geolocation"])
    assert isinstance(item, Geolocation)
    assert (item.latitude, item.longitude) == place(found)
    assert item.verbatim == "37°48'S 144°58'E"
    assert item.method == found.method and item.uncertainty_m == found.uncertainty_m
    assert item.parents == ["geolocation"]


def test_it_is_a_collectra_resource():
    assert collectra.GeoConverter is GeoConverter
    assert load_class_from_string("collectra.GeoConverter") is GeoConverter


def test_compact_coordinates_preserve_both_interpretations(converter):
    found = converter.convert("0.50N-11.10E").geolocation("place")
    assert found.coordinate_review_status == "needs_review"
    assert len(found.coordinate_candidates) == 2
    assert found.coordinate_candidates[1].latitude == pytest.approx(50 / 60)
    assert found.coordinate_candidates[1].longitude == pytest.approx(11 + 10 / 60)
    assert "not a confirmed position" in " ".join(found.describe())
    assert found.display(type("Context", (), {"directory": "/tmp"})())[
        "coordinate_candidates"
    ]


def test_collection_can_declare_compact_coordinate_format():
    converter = GeoConverter(name="geo", coordinate_format="degrees_minutes")
    found = converter.convert("0.50N-11.10E")
    assert found.latitude == pytest.approx(50 / 60)
    assert found.coordinate_review_status == "converted_with_assumptions"
    assert not found.coordinate_candidates


def test_explicit_decimal_and_datum_assumptions(converter):
    found = converter.convert("-37.8136, 144.9631")
    assert found.coordinate_review_status == "converted_with_assumptions"
    assert "datum" in found.coordinate_review_reason
    found = converter.convert("37°48'S 144°58'E WGS84")
    assert found.coordinate_review_status == "converted_directly"
