"""Converting what a label says about a place to a decimal latitude and longitude.

Every conversion is done by code: a language model may read a label and choose
what to convert, but never does the arithmetic. A conversion that cannot be
made with certainty is refused, with why, rather than guessed.

Classes:
    GeoConverter: the resource, used directly or as a tool for a model.
    Conversion: a converted place, with how it was converted.
    ConversionRefused: why a text could not be converted.
"""

from __future__ import annotations

import itertools
import math
import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, PrivateAttr, field_validator

from collectra.types.geolocation import (
    EARTH_RADIUS_KM,
    Geolocation,
    CoordinateReview,
    CoordinateCandidate,
)

from .base import Resource

__all__ = ["Conversion", "ConversionRefused", "GeoConverter"]

# Geographic datums, by name, with their EPSG codes.
DATUMS = {"WGS84": 4326, "GDA94": 4283, "GDA2020": 7844, "AGD66": 4202, "AGD84": 4203}


class ConversionRefused(ValueError):
    """The text cannot be converted with certainty; the message says why."""


class Conversion(CoordinateReview):
    """A place converted from what a label says."""

    latitude: float
    longitude: float
    datum: str
    uncertainty_m: float | None = None
    method: str
    verbatim: str

    def geolocation(self, name: str, **kwargs) -> Geolocation:
        """This conversion as a ``Geolocation`` artefact named ``name``."""
        return Geolocation(name=name, **self.model_dump(), **kwargs)


def _datum_name(text: str) -> str | None:
    """A datum's name as ``DATUMS`` has it, or None if it is not one."""
    name = re.sub(r"[\s_-]", "", str(text)).upper()
    return name if name in DATUMS else None


def _round(metres: float) -> float:
    """An uncertainty to two significant figures: it is never more exact."""
    digits = 1 - math.floor(math.log10(metres))
    return float(round(metres, digits))


def _distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    a = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * 1000 * math.asin(min(1.0, math.sqrt(a)))


def _precision_uncertainty(latitude: float, longitude: float, step: float) -> float:
    """How far off a place written to ``step`` degrees may be: the distance
    across one step of latitude and longitude, toward the equator."""
    towards_equator = -step if latitude > 0 else step
    return _round(
        _distance_m(latitude, longitude, latitude + towards_equator, longitude + step)
    )


@lru_cache(maxsize=64)
def _transformer(source: int, target: int):
    from pyproj import Transformer

    return Transformer.from_crs(source, target, always_xy=True)


def _transform(source: int, target: int, x: float, y: float) -> tuple[float, float]:
    """``(longitude, latitude)`` in ``target`` of ``x, y`` in ``source``."""
    if source == target:
        return x, y
    return _transformer(source, target).transform(x, y)


# --- reading the text ----------------------------------------------------------------

_MARKS = {
    "′": "'", "’": "'", "‘": "'", "`": "'", "´": "'",
    "″": '"', "“": '"', "”": '"', "º": "°", "˚": "°", "−": "-",
}  # fmt: skip
_WORDS = [
    (r"\bNORTH\b", "N"),
    (r"\bSOUTH\b", "S"),
    (r"\bEAST\b", "E"),
    (r"\bWEST\b", "W"),
    (r"(?<![A-Z])DEG(REES?)?(?![A-Z])\.?", "°"),
    (r"(?<![A-Z])MIN(UTES?)?(?![A-Z])\.?", "'"),
    (r"(?<![A-Z])SEC(ONDS?)?(?![A-Z])\.?", '"'),
]
_DATUM_WORDS = re.compile(
    r"\b(WGS|GDA|AGD|AMG|MGA)\s*-?\s*(84|94|2020|66)?(?![\d])|\bUTM\b"
)
_TOKENS = re.compile(r"(?P<num>[-+]?\d+(?:\.\d+)?)|(?P<unit>[°'\"])|(?P<word>[A-Z]+)")
_UNITS = {"°": 0, "'": 1, '"': 2}
_UNIT_NAMES = ["degrees", "minutes", "seconds"]


def _normalise(text: str) -> str:
    for mark, plain in _MARKS.items():
        text = text.replace(mark, plain)
    text = text.replace("''", '"').upper()
    for pattern, plain in _WORDS:
        text = re.sub(pattern, plain, text)
    return text


@dataclass
class _Number:
    text: str
    unit: int | None = None  # 0 degrees, 1 minutes, 2 seconds, if marked

    @property
    def value(self) -> float:
        return abs(float(self.text))

    @property
    def negative(self) -> bool:
        return self.text.startswith("-")

    @property
    def decimals(self) -> int:
        return len(self.text.split(".")[1]) if "." in self.text else 0


@dataclass
class _Group:
    numbers: list[_Number] = field(default_factory=list)
    hemisphere: str = ""


def _groups(text: str) -> list[_Group]:
    """The coordinates in ``text``: numbers, with their hemisphere letter."""
    items: list[_Number | str] = []
    for token in _TOKENS.finditer(text):
        if token["num"]:
            items.append(_Number(token["num"]))
        elif token["unit"]:
            if items and isinstance(items[-1], _Number) and items[-1].unit is None:
                items[-1].unit = _UNITS[token["unit"]]
        elif token["word"] in ("N", "S", "E", "W"):
            items.append(token["word"])
    letters = [item for item in items if isinstance(item, str)]
    numbers = [item for item in items if isinstance(item, _Number)]
    if not numbers:
        return []
    if letters:
        groups: list[_Group] = []
        before = isinstance(items[0], str)  # "S 37.8 E 144.9", or "37.8 S 144.9 E"
        current = _Group()
        for item in items:
            if isinstance(item, str):
                if before:
                    if current.numbers or current.hemisphere:
                        groups.append(current)
                    current = _Group(hemisphere=item)
                else:
                    current.hemisphere = item
                    groups.append(current)
                    current = _Group()
            else:
                current.numbers.append(item)
        if current.numbers:
            if not before:
                raise ConversionRefused(
                    f"cannot tell which hemisphere {current.numbers[0].text} is in"
                )
            groups.append(current)
        return groups
    groups = []
    for number in numbers:
        if not groups or (number.unit == 0 and groups[-1].numbers):
            groups.append(_Group())
        groups[-1].numbers.append(number)
    if len(groups) == 1 and all(number.unit is None for number in numbers):
        # "37 48 144 58": as many numbers for each.
        if len(numbers) not in (2, 4, 6):
            raise ConversionRefused(
                f"cannot tell where the latitude ends in {len(numbers)} numbers"
            )
        half = len(numbers) // 2
        groups = [_Group(numbers[:half]), _Group(numbers[half:])]
    return groups


@dataclass
class _Coordinate:
    value: float  # unsigned degrees
    finest: int  # 0 degrees, 1 minutes, 2 seconds
    decimals: int
    negative: bool
    hemisphere: str

    @property
    def step(self) -> float:
        """How precisely it is written, in degrees."""
        return (1, 1 / 60, 1 / 3600)[self.finest] * 10**-self.decimals


def _coordinate(group: _Group) -> _Coordinate:
    numbers = group.numbers
    places = [number.unit for number in numbers]
    if len(numbers) > 3 or (None not in places and places != sorted(set(places))):
        said = " ".join(number.text for number in numbers)
        raise ConversionRefused(
            f"cannot tell the degrees, minutes and seconds in {said}"
        )
    if None in places:
        places = list(range(len(numbers)))
    value = 0.0
    for number, place in zip(numbers, places):
        if place and number.value >= 60:
            raise ConversionRefused(
                f"{number.text} {_UNIT_NAMES[place]} is not under 60"
            )
        value += number.value / 60**place
    last = numbers[-1]
    return _Coordinate(
        value=value,
        finest=places[-1],
        decimals=last.decimals,
        negative=numbers[0].negative,
        hemisphere=group.hemisphere,
    )


def _grid_numbers(text: str) -> tuple[float | None, float | None]:
    """The easting and northing in ``text``: marked E and N, or by their size."""
    easting = northing = None
    marked = re.findall(
        r"\b([EN])\s*(\d{5,7}(?:\.\d+)?)\b|\b(\d{5,7}(?:\.\d+)?)\s*([EN])\b", text
    )
    for before, number, after_number, after in marked:
        letter, value = (before, number) if before else (after, after_number)
        if letter == "E":
            easting = value
        else:
            northing = value
    if easting is None or northing is None:
        plain = re.findall(r"(?<![\d.])(\d{5,7}(?:\.\d+)?)(?![\d.])", text)
        sixes = [n for n in plain if len(n.split(".")[0]) == 6 and n != northing]
        sevens = [n for n in plain if len(n.split(".")[0]) == 7 and n != easting]
        easting = easting or (sixes[0] if len(sixes) == 1 else None)
        northing = northing or (sevens[0] if len(sevens) == 1 else None)
    return easting, northing


def _grid_step(value: str) -> float:
    """How precisely a grid number is written, in metres."""
    if "." in value:
        return 10 ** -len(value.split(".")[1])
    zeros = len(value) - len(value.rstrip("0"))
    return float(10 ** min(zeros, 3))


class GeoConverter(Resource):
    """Converts what a label says about a place to a decimal latitude and
    longitude: degrees in any of the ways labels write them, and grid
    references (MGA, AMG and UTM), shifted to one datum.

    A text that cannot be converted with certainty is refused, with why: one
    without a hemisphere, unless it is given; a grid reference without its
    zone or datum. As a tool, a model gives it the text with what the label
    shows around it (the hemisphere, zone or datum), and each conversion is
    kept under an id, for the model to answer with.
    """

    example = """\
geo_converter:
  type: collectra.GeoConverter
  datum: WGS84
  latitude_hemisphere: S
  longitude_hemisphere: E
"""

    description: str = Field(
        default="Converts coordinates written on a label (degrees, minutes and "
        "seconds, decimal degrees, or a grid reference) to a decimal latitude "
        "and longitude.",
        description="What the converter does, in a sentence. A language model "
        "sees it when the converter is offered as a tool.",
    )
    datum: str = Field(
        default="WGS84",
        description="The datum to give places in: WGS84, GDA94, GDA2020, AGD66 "
        "or AGD84. A label in another datum is shifted to it.",
    )
    latitude_hemisphere: str = Field(
        default="",
        description="N or S, for a collection whose labels leave it out; what a "
        "label says comes first.",
    )
    longitude_hemisphere: str = Field(
        default="",
        description="E or W, for a collection whose labels leave it out; what a "
        "label says comes first.",
    )

    coordinate_format: Literal["auto", "decimal_degrees", "degrees_minutes"] = Field(
        default="auto",
        description="Convention for compact DD.MM hemisphere notation: auto retains both interpretations for review. Explicit degree/minute symbols always take precedence.",
    )

    _conversions: dict[str, Conversion] = PrivateAttr(default_factory=dict)
    _counter: itertools.count = PrivateAttr(default_factory=lambda: itertools.count(1))
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    @field_validator("datum")
    @classmethod
    def _a_known_datum(cls, value: str) -> str:
        name = _datum_name(value)
        if name is None:
            raise ValueError(f"datum {value!r} is not one of {', '.join(DATUMS)}")
        return name

    @field_validator("latitude_hemisphere", "longitude_hemisphere")
    @classmethod
    def _a_hemisphere_letter(cls, value: str, info) -> str:
        letters = "NS" if info.field_name == "latitude_hemisphere" else "EW"
        value = value.strip().upper()
        if value not in ("", *letters):
            raise ValueError(f"{info.field_name} must be {' or '.join(letters)}")
        return value

    # --- converting ------------------------------------------------------------------

    def convert(
        self,
        text: str,
        latitude_hemisphere: str = "",
        longitude_hemisphere: str = "",
        zone: int = 0,
        datum: str = "",
    ) -> Conversion:
        """Convert ``text``, or raise ``ConversionRefused`` saying why not.

        The hemispheres, zone and datum are for what the label does not say
        but its context shows; what the label says comes first.
        """
        given_datum = _datum_name(datum) if datum else None
        if datum and given_datum is None:
            raise ConversionRefused(
                f"datum {datum!r} is not one of {', '.join(DATUMS)}"
            )
        plain = _normalise(text)
        systems = {
            match.group(0).replace(" ", "").replace("-", "")
            for match in _DATUM_WORDS.finditer(plain)
        }
        is_grid = (
            bool(re.search(r"\bZONE\b", plain))
            or bool(
                systems & {"UTM", "MGA", "MGA94", "MGA2020", "AMG", "AMG66", "AMG84"}
            )
            or bool(re.search(r"\d{5,}", plain))
        )
        if is_grid:
            found = self._grid(plain, systems, latitude_hemisphere, zone, given_datum)
        else:
            found = self._degrees(
                _DATUM_WORDS.sub(" ", plain),
                systems,
                latitude_hemisphere,
                longitude_hemisphere,
                given_datum,
            )
        result = Conversion(**found, verbatim=text)
        assumptions = [
            note.strip()
            for note in result.method.split(";")[1:]
            if "not stated" in note or "hemisphere given" in note
        ]
        if datum and not any(_datum_name(system) for system in systems):
            assumptions.append(f"source datum supplied from context: {datum}")
        if assumptions:
            result.coordinate_review_status = "converted_with_assumptions"
            result.coordinate_review_reason = "; ".join(assumptions).replace(
                "hemisphere given",
                "hemisphere supplied from context or collection settings",
            )
        # Only compact, unsigned DD.MM with hemisphere suffixes: ordinary
        # decimal coordinates and explicit unit symbols are not ambiguous here.
        compact = (
            re.fullmatch(
                r"\s*(\d{1,3})\.(\d{2})([NS])\s*[-,; ]+\s*(\d{1,3})\.(\d{2})([EW])\s*",
                plain,
            )
            if not is_grid
            else None
        )
        if compact and all(int(compact[i]) < 60 for i in (2, 5)):
            rewritten = (
                f"{compact[1]}°{compact[2]}'{compact[3]} "
                f"{compact[4]}°{compact[5]}'{compact[6]}"
            )
            alternative = self._degrees(
                rewritten,
                systems,
                latitude_hemisphere,
                longitude_hemisphere,
                given_datum,
            )
            if self.coordinate_format == "degrees_minutes":
                result = Conversion(
                    **alternative,
                    verbatim=text,
                    coordinate_review_status="converted_with_assumptions",
                    coordinate_review_reason="Compact degrees/minutes convention supplied by collection settings. "
                    + result.coordinate_review_reason,
                )
            elif self.coordinate_format == "auto" and (
                result.latitude != alternative["latitude"]
                or result.longitude != alternative["longitude"]
            ):
                result.coordinate_review_status = "needs_review"
                result.coordinate_review_reason = (
                    "Compact notation could mean decimal degrees or degrees and minutes. "
                    "Confirm the collection's coordinate convention. "
                    + result.coordinate_review_reason
                )
                result.coordinate_candidates = [
                    CoordinateCandidate(**item)
                    for item in [
                        {
                            "latitude": result.latitude,
                            "longitude": result.longitude,
                            "interpretation": "decimal degrees",
                        },
                        {
                            "latitude": alternative["latitude"],
                            "longitude": alternative["longitude"],
                            "interpretation": "degrees and minutes",
                        },
                    ]
                ]
        return result

    def _degrees(
        self, plain, systems, latitude_given, longitude_given, given_datum
    ) -> dict:
        # A letter stuck to a number, other than a hemisphere's, is a slip of
        # reading (as "l44" for 144): never read around it.
        for stuck in re.finditer(r"([A-Z]+)(?=\d)|(?<=\d)([A-Z]+)", plain):
            word = stuck.group(1) or stuck.group(2)
            if word not in ("N", "S", "E", "W"):
                raise ConversionRefused(f'cannot read "{word}" next to a number')
        groups = _groups(plain)
        if not groups:
            raise ConversionRefused("there are no coordinates in it")
        if len(groups) == 1:
            raise ConversionRefused("there is only one coordinate in it")
        if len(groups) > 2:
            raise ConversionRefused("cannot tell which two numbers are the coordinates")
        first, second = map(_coordinate, groups)
        letters = first.hemisphere + second.hemisphere
        if letters.count("N") + letters.count("S") == 2:
            raise ConversionRefused("it gives two latitudes")
        if letters.count("E") + letters.count("W") == 2:
            raise ConversionRefused("it gives two longitudes")
        latitude_said = re.search(r"\bLAT", plain)
        longitude_said = re.search(r"\bLONG?", plain)
        if first.hemisphere in ("E", "W") or second.hemisphere in ("N", "S"):
            first, second = second, first
        elif (
            not letters
            and latitude_said
            and longitude_said
            and longitude_said.start() < latitude_said.start()
        ):
            first, second = second, first  # "Long. 52° Lat. 3°"
        signed = first.negative or second.negative
        notes = []
        latitude = self._signed(
            first,
            "NS",
            latitude_given,
            self.latitude_hemisphere,
            signed,
            "latitude",
            notes,
        )
        longitude = self._signed(
            second,
            "EW",
            longitude_given,
            self.longitude_hemisphere,
            signed,
            "longitude",
            notes,
        )
        if abs(latitude) > 90:
            raise ConversionRefused(
                f"a latitude of {first.value:g}° is not on the earth"
            )
        if abs(longitude) > 180:
            raise ConversionRefused(
                f"a longitude of {second.value:g}° is not on the earth"
            )
        finest = max(first.finest, second.finest)
        if finest:
            method = ", ".join(_UNIT_NAMES[: finest + 1])
        else:
            method = (
                "decimal degrees" if first.decimals or second.decimals else "degrees"
            )
        step = max(first.step, second.step)
        source = self._source_datum(systems, given_datum, notes)
        longitude, latitude = _transform(
            DATUMS[source], DATUMS[self.datum], longitude, latitude
        )
        return {
            "latitude": latitude,
            "longitude": longitude,
            "datum": self.datum,
            "uncertainty_m": _precision_uncertainty(latitude, longitude, step),
            "method": "; ".join([method, *dict.fromkeys(notes)]),
        }

    @staticmethod
    def _signed(coordinate, letters, given, default, signed, what, notes) -> float:
        hemisphere = coordinate.hemisphere
        if not hemisphere and not signed:
            given = (given or "").strip().upper()
            if given and given not in letters:
                raise ConversionRefused(
                    f"the {what} hemisphere must be {' or '.join(letters)}, not {given!r}"
                )
            hemisphere = given or default
            if not hemisphere:
                raise ConversionRefused(
                    f"it does not say the {what}'s hemisphere ({' or '.join(letters)}): "
                    "give it if the locality makes it clear"
                )
            notes.append("hemisphere given")
        if hemisphere:
            return -coordinate.value if hemisphere == letters[1] else coordinate.value
        return -coordinate.value if coordinate.negative else coordinate.value

    def _source_datum(self, systems, given_datum, notes) -> str:
        """The datum the label is in: as it says, as given, or the one given out."""
        said = [_datum_name(name) for name in systems if _datum_name(name)]
        source = said[0] if said else given_datum
        if source is None:
            notes.append(f"datum not stated, taken as {self.datum}")
            return self.datum
        if source != self.datum:
            notes.append(f"datum {source} shifted to {self.datum}")
        return source

    def _grid(self, plain, systems, latitude_given, zone, given_datum) -> dict:
        found_zone = re.search(
            # A year after the system ("MGA94") is never its zone.
            r"(?:\bZONE|\b(?:MGA|AMG|UTM)(?:\s*-?\s*(?:94|2020|66|84)(?!\d))?+)"
            r"\s*(?:ZONE)?\s*(\d{1,2})([A-Z])?\b"
            r"|\b(\d{1,2})([C-HJ-NP-X])\b",
            plain,
        )
        letter = ""
        if found_zone:
            number = found_zone.group(1) or found_zone.group(3)
            letter = found_zone.group(2) or found_zone.group(4) or ""
            zone = int(number)
        if not zone:
            raise ConversionRefused(
                "it does not say the grid zone: give it if it is known"
            )
        if not 1 <= zone <= 60:
            raise ConversionRefused(f"zone {zone} is not a grid zone (1 to 60)")
        easting, northing = _grid_numbers(
            _DATUM_WORDS.sub(
                " ", plain.replace(found_zone.group(0), " ") if found_zone else plain
            )
        )
        if easting is None or northing is None:
            raise ConversionRefused("cannot tell the easting and northing in it")
        notes = []
        if systems & {"AMG66"} or (given_datum == "AGD66" and not systems & {"AMG84"}):
            system, source, code = "AMG", "AGD66", 20200 + zone
        elif systems & {"AMG84"} or given_datum == "AGD84":
            system, source, code = "AMG", "AGD84", 20300 + zone
        elif "AMG" in systems:
            raise ConversionRefused(
                "AMG may be in AGD66 or AGD84: give the datum if it is known"
            )
        elif systems & {"MGA2020", "GDA2020"} or given_datum == "GDA2020":
            system, source, code = "MGA", "GDA2020", 7800 + zone
        elif systems & {"MGA", "MGA94", "GDA94"} or given_datum == "GDA94":
            system, source, code = "MGA", "GDA94", 28300 + zone
        elif systems & {"WGS84"} or given_datum == "WGS84":
            south = letter == "S" or ("C" <= letter <= "M" if letter else False)
            if not letter:
                given = (latitude_given or self.latitude_hemisphere).strip().upper()
                if given not in ("N", "S"):
                    raise ConversionRefused(
                        "it does not say whether the zone is north or south of the equator"
                    )
                south = given == "S"
            system, source, code = "UTM", "WGS84", (32700 if south else 32600) + zone
        else:
            raise ConversionRefused(
                "it does not say the grid's datum: give it if it is known"
            )
        longitude, latitude = _transform(
            code, DATUMS[self.datum], float(easting), float(northing)
        )
        if source != self.datum:
            notes.append(f"datum {source} shifted to {self.datum}")
        step = max(_grid_step(easting), _grid_step(northing))
        return {
            "latitude": latitude,
            "longitude": longitude,
            "datum": self.datum,
            "uncertainty_m": _round(step * math.sqrt(2)),
            "method": "; ".join([f"grid: {system} zone {zone} ({source})", *notes]),
        }

    # --- as a tool -------------------------------------------------------------------

    def conversion(self, conversion_id: str) -> Conversion:
        """A conversion made as a tool, by its id."""
        return self._conversions[conversion_id]

    def as_tool(self):
        """The converter as a tool: a model gives it the text, and what the
        label shows around it; each conversion is kept under an id."""
        from pydantic_ai import Tool

        def convert(
            text: str,
            latitude_hemisphere: str = "",
            longitude_hemisphere: str = "",
            zone: int = 0,
            datum: str = "",
        ) -> str:
            """Convert coordinates as the label writes them.

            Args:
                text: The coordinates exactly as the label writes them.
                latitude_hemisphere: N or S, only if the label leaves it out
                    and the locality makes it clear.
                longitude_hemisphere: E or W, likewise.
                zone: A grid reference's zone, if the label leaves it out.
                datum: The datum (WGS84, GDA94, GDA2020, AGD66, AGD84), if the
                    label leaves it out and it is known.
            """
            try:
                found = self.convert(
                    text, latitude_hemisphere, longitude_hemisphere, zone, datum
                )
            except ConversionRefused as refused:
                return f"Could not convert: {refused}"
            with self._lock:
                conversion_id = f"conversion-{next(self._counter)}"
                self._conversions[conversion_id] = found
            uncertainty = (
                f", within {found.uncertainty_m:g} m" if found.uncertainty_m else ""
            )
            return (
                f"{conversion_id}: {found.geolocation('conversion')()} "
                f"({found.datum}{uncertainty}; {found.method})"
            )

        return Tool(convert, name=self.name, description=self.description)
