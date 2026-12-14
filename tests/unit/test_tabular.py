"""Artefacts in the GUI's table: the cells each type shows, and how a cell typed
into the table is checked before it is saved."""

import pytest

from collectra.types.base import Artefact
from collectra.types.geolocation import Geolocation
from collectra.types.texts import Text


def place(**fields):
    return Geolocation(
        name="place", id="place", latitude=-37.8, longitude=144.96, **fields
    )


def test_an_artefact_is_not_in_the_table_unless_its_type_says_so():
    assert Artefact.tabular_columns == ()
    assert Artefact.tabular_numeric is False


def test_an_artefact_cannot_be_changed_from_the_table_unless_its_type_says_so():
    class Plain(Artefact):
        def __call__(self):
            return ""

    item = Plain(name="plain", id="plain")
    assert item.tabular() == {}
    with pytest.raises(ValueError, match="can't be changed in the table"):
        item.from_tabular("", "anything")


def test_a_text_is_one_column_of_its_text():
    text = Text(name="note", id="note", data="Correa")
    assert Text.tabular_columns == ("",)
    assert Text.tabular_numeric is False
    assert text.tabular() == {"": "Correa"}


def test_a_text_takes_what_is_typed():
    text = Text(name="note", id="note", data="Corea")
    changed = text.from_tabular("", "Correa")
    assert changed.data == "Correa"
    assert text.data == "Corea"  # a copy: nothing changes until it is saved


def test_a_text_has_no_other_column():
    with pytest.raises(ValueError, match="no column 'x'"):
        Text(name="note", id="note", data="a").from_tabular("x", "b")


def test_a_geolocation_is_two_columns_of_numbers():
    assert Geolocation.tabular_columns == ("latitude", "longitude")
    assert Geolocation.tabular_numeric is True
    assert place().tabular() == {"latitude": "-37.8", "longitude": "144.96"}


def test_a_typed_latitude_or_longitude_is_saved_with_a_note_of_the_edit():
    before = place(verbatim="37°48'S 144°58'E", method="degrees and minutes")
    changed = before.from_tabular("latitude", " −37.81 ")
    assert changed.latitude == -37.81
    assert changed.longitude == 144.96
    assert changed.verbatim == "37°48'S 144°58'E"
    assert changed.method == "degrees and minutes; latitude edited in the table"
    again = changed.from_tabular("latitude", "-37.82")
    assert again.method == "degrees and minutes; latitude edited in the table"
    assert place().from_tabular("longitude", "145").method == (
        "longitude edited in the table"
    )


def test_the_same_number_again_is_no_edit():
    before = place(method="degrees and minutes")
    assert before.from_tabular("latitude", "-37.80") is before


@pytest.mark.parametrize(
    "column, text, reason",
    [
        ("latitude", "137.8", "Latitude must be between −90 and 90"),
        ("latitude", "-91", "Latitude must be between −90 and 90"),
        ("longitude", "181", "Longitude must be between −180 and 180"),
        ("latitude", "37S", "Latitude must be a number of degrees"),
        ("longitude", "nan", "Longitude must be a number of degrees"),
        ("latitude", "", "A geolocation needs a latitude"),
        ("datum", "GDA94", "A geolocation has no column 'datum' in the table"),
    ],
)
def test_a_value_that_is_not_a_place_on_the_earth_is_refused(column, text, reason):
    with pytest.raises(ValueError) as refused:
        place().from_tabular(column, text)
    assert str(refused.value) == reason


def test_one_saved_off_the_earth_can_be_put_right_one_number_at_a_time():
    broken = Geolocation.model_construct(
        name="place", id="place", latitude=137.8, longitude=200.0, method=""
    )
    half = broken.from_tabular("latitude", "37.8")
    assert (half.latitude, half.longitude) == (37.8, 200.0)  # one cell at a time
    fixed = broken.from_tabular("longitude", "144").from_tabular("latitude", "37.8")
    assert (fixed.latitude, fixed.longitude) == (37.8, 144)
