"""A place on the earth, as a decimal latitude and longitude.

A ``Geolocation`` is usually converted from what a label says (kept as
``verbatim``), so it can be checked against it. Its fields map to Darwin Core:
``decimalLatitude``, ``decimalLongitude``, ``geodeticDatum``,
``coordinateUncertaintyInMeters``, ``verbatimCoordinates`` and
``georeferenceProtocol``.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, Field, TypeAdapter, ValidationError

from .base import Artefact

__all__ = ["Geolocation"]

EARTH_RADIUS_KM = 6371.0088  # the mean radius
DECIMALS = 6  # about 0.1 m: as precise as any label


def _number(value):
    """Read a number written as text, with a typographic minus too."""
    if isinstance(value, str):
        return value.strip().replace("−", "-")
    return value


Latitude = Annotated[
    float,
    BeforeValidator(_number),
    Field(ge=-90, le=90, allow_inf_nan=False, description="Decimal degrees north."),
]
Longitude = Annotated[
    float,
    BeforeValidator(_number),
    Field(ge=-180, le=180, allow_inf_nan=False, description="Decimal degrees east."),
]


_COLUMNS = {
    "latitude": (Latitude, "Latitude", 90),
    "longitude": (Longitude, "Longitude", 180),
}


def _decimal(value: float) -> str:
    return f"{value:.{DECIMALS}f}".rstrip("0").rstrip(".")


def _dms(value: float, positive: str, negative: str) -> str:
    """Degrees, minutes and whole seconds, carried over when they round to 60."""
    seconds = round(abs(value) * 3600)
    degrees, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    side = negative if value < 0 else positive
    return f"{degrees}°{minutes:02d}′{seconds:02d}″ {side}"


class CoordinateCandidate(BaseModel):
    latitude: Latitude
    longitude: Longitude
    interpretation: str


class CoordinateReview(BaseModel):
    coordinate_review_status: Literal[
        "converted_directly", "converted_with_assumptions", "needs_review"
    ] = "converted_directly"
    coordinate_review_reason: str = ""
    coordinate_candidates: list[CoordinateCandidate] = Field(default_factory=list)


class Geolocation(Artefact, CoordinateReview):
    """A decimal latitude and longitude, with what the label said and how it
    was converted."""

    latitude: Latitude
    longitude: Longitude
    datum: str = Field(default="WGS84", description="The geodetic datum.")
    uncertainty_m: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = Field(
        default=None, description="How far off it may be, in metres."
    )
    verbatim: str = Field(default="", description="What the label said.")
    method: str = Field(default="", description="How it was converted.")

    @staticmethod
    def file_extensions() -> set[str]:
        return set()

    def __call__(self) -> str:
        return f"{_decimal(self.latitude)}, {_decimal(self.longitude)}"

    tabular_columns = ("latitude", "longitude")
    tabular_numeric = True

    def tabular(self) -> dict[str, str]:
        return {
            "latitude": _decimal(self.latitude),
            "longitude": _decimal(self.longitude),
        }

    def from_tabular(self, column: str, text: str) -> Geolocation:
        if column not in _COLUMNS:
            raise ValueError(f"A geolocation has no column {column!r} in the table")
        kind, name, limit = _COLUMNS[column]
        if not str(text).strip():
            raise ValueError(f"A geolocation needs a {column}")
        try:
            if not math.isfinite(float(_number(text))):
                raise ValueError
        except ValueError:
            raise ValueError(f"{name} must be a number of degrees") from None
        try:
            value = TypeAdapter(kind).validate_python(text)
        except ValidationError:  # a number, so it is out of range
            raise ValueError(f"{name} must be between −{limit} and {limit}") from None
        if value == getattr(self, column):
            return self
        note = f"{column} edited in the table"
        method = self.method or ""
        if note not in method:
            method = f"{method}; {note}" if method else note
        changed = self.model_copy(update={column: value, "method": method})
        return changed

    def dms(self) -> tuple[str, str]:
        """The latitude and longitude in degrees, minutes and seconds."""
        return (
            _dms(self.latitude, "N", "S"),
            _dms(self.longitude, "E", "W"),
        )

    def distance_km(self, other: Geolocation) -> float:
        """The great-circle distance to ``other``, in kilometres."""
        lat1, lon1, lat2, lon2 = map(
            math.radians,
            (self.latitude, self.longitude, other.latitude, other.longitude),
        )
        a = (
            math.sin((lat2 - lat1) / 2) ** 2
            + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
        )
        return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))

    def serialize(self) -> dict:
        serialized = super().serialize()
        serialized["coordinate_candidates"] = [
            c.model_dump() for c in self.coordinate_candidates
        ]
        for empty in ("uncertainty_m", "verbatim", "method"):
            if serialized.get(empty) in (None, ""):
                serialized.pop(empty, None)
        return serialized

    def describe(self) -> list[str]:
        """Its fields in words, one a line."""
        north, east = self.dms()
        lines = [
            f"Latitude: {_decimal(self.latitude)} ({north})",
            f"Longitude: {_decimal(self.longitude)} ({east})",
            f"Datum: {self.datum}",
        ]
        if self.coordinate_review_status != "converted_directly":
            lines.append(
                "Coordinate status: " + self.coordinate_review_status.replace("_", " ")
            )
            lines.append(self.coordinate_review_reason)
        if self.coordinate_review_status == "needs_review":
            lines.append("Provisional interpretation; not a confirmed position.")
        for candidate in self.coordinate_candidates:
            lines.append(
                f"Possible {candidate.interpretation}: {candidate.latitude:.6f}, {candidate.longitude:.6f}"
            )
        if self.uncertainty_m is not None:
            metres = self.uncertainty_m
            said = f"{metres / 1000:g} km" if metres >= 1000 else f"{metres:g} m"
            lines.append(f"Uncertainty: ±{said}")
        if self.verbatim:
            lines.append(f"The label says: {self.verbatim}")
        if self.method:
            lines.append(f"Converted from: {self.method}")
        return lines

    def display(self, context) -> dict:
        """A map with this place and those of the other pages, drawn by the
        GUI's displays/geolocation.js, beside its fields in words."""
        return {
            **self.model_dump(include=set(CoordinateReview.model_fields)),
            "kind": "geolocation",
            "label": self.name,
            "target_id": self.id,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "uncertainty_m": self.uncertainty_m,
            "lines": self.describe(),
            "page": str(context.directory),
        }
