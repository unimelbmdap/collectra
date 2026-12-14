"""Making a label's coordinates, as text, into a Geolocation.

Classes:
    GeolocationConverter: converts with a GeoConverter, asking a language
        model (with the converter as its tool) only for what the converter
        cannot read alone.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import Field, model_validator

from collectra.resources.geo_converter import ConversionRefused, GeoConverter
from collectra.tasks.base import Many
from collectra.tasks.llms import LLM, NO_ANSWER
from collectra.tasks.metadata import Requirement, TaskCategory
from collectra.types.geolocation import Geolocation
from collectra.types.texts import Text

from ..logger import get_logger

__all__ = ["GeolocationConverter"]

logger = get_logger(__name__)

PREAMBLE = """\
Convert the coordinates a specimen label gives with the {converter} tool. Never
work out a latitude or longitude yourself: only the tool's numbers are used.

Give the tool the coordinates as the label writes them. Correct a reading only
where it is plainly a slip (such as "l44" for "144"). Give a hemisphere, grid
zone or datum only when the label or its locality makes it clear: a locality in
Australia is south and east. If the tool cannot convert them, read why, and try
again with what it needs if the label shows it.

Answer with only the id of the conversion that gives the label's place (such as
conversion-1), or none if the coordinates cannot be converted."""

CONVERSION_ID = re.compile(r"\bconversion-\d+\b")


class GeolocationConverter(LLM):
    """Make a label's coordinates, as text, into a Geolocation.

    The first input is the coordinates as the label (or a consolidator) gives
    them; any others, such as the locality, are context for a model. The
    ``converter`` (a GeoConverter) converts what it can read alone, without a
    model. With a ``model``, the rest goes to it, with the converter as its
    tool: it may give the hemisphere, zone or datum the label's context shows,
    and answers with the id of a conversion, so every number comes from the
    converter. Text that cannot be converted makes no Geolocation.
    """

    category = TaskCategory.TIDY_TEXT
    requires = (
        Requirement.api_key("only with a model, from its provider"),
        Requirement.costs_money("only with a model, for the labels it is asked about"),
    )
    example = """\
geolocation_converter:
  type: collectra.GeolocationConverter
  input:
  - geolocation
  - locality
  output: geolocation_decimal
  converter: geo_converter
  model: claude-sonnet-5-5
"""

    model: str = Field(
        default="",
        description="A language model, for coordinates the converter cannot "
        "read alone (as provider:model). Empty converts only what it can read.",
    )
    converter: str = Field(
        description="The name of the pipeline's GeoConverter, which does every "
        "conversion."
    )

    def __init__(self, name: str, model: str = "", **kwargs):
        super().__init__(name, model, **kwargs)
        if self.converter not in self.tools:
            self.tools.append(self.converter)

    @model_validator(mode="before")
    @classmethod
    def _a_prompt_from_the_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict) or data.get("template") or data.get("prompt"):
            return data
        data = dict(data)
        names = data.get("input") or []
        names = [names] if isinstance(names, str) else list(names)
        names = [re.sub(r"\+$", "", str(name)) for name in names]
        parts = (
            [f"The coordinates as the label gives them:\n{{{names[0]}}}"]
            if names
            else []
        )
        for name in names[1:]:
            parts.append(f"Its {name.replace('_', ' ')}, for context:\n{{{name}}}")
        data["template"] = "\n\n".join(parts) or "{coordinates}"
        data["preamble"] = data.get("preamble") or PREAMBLE.format(
            converter=data.get("converter", "converter")
        )
        return data

    def validate_resources(self, resources: dict[str, Any]) -> None:
        if self.converter not in resources:
            raise ValueError(
                f"Task {self.name!r} uses converter {self.converter!r}, which is "
                f"not in the pipeline. Available: {', '.join(sorted(resources)) or 'none'}"
            )
        if not isinstance(resources[self.converter], GeoConverter):
            raise ValueError(
                f"Task {self.name!r}: {self.converter!r} is not a GeoConverter"
            )
        super().validate_resources(resources)

    # --- converting ------------------------------------------------------------------

    @property
    def _geo(self) -> GeoConverter:
        return self.pipeline.resource(self.converter)

    def _coordinates(self, args: tuple) -> Text | None:
        """The coordinates text among ``args``: the first input's."""
        first = self.input_names[0]
        for arg in args:
            if not isinstance(arg, Many) and arg.name == first:
                return arg
        return None

    def _try(self, args: tuple) -> tuple[Text | None, Geolocation | None, str]:
        """The coordinates, their Geolocation if the converter reads them
        alone, and why not if it cannot."""
        coordinates = self._coordinates(args)
        if coordinates is None or not str(coordinates()).strip():
            return None, None, "there are no coordinates"
        try:
            found = self._geo.convert(str(coordinates()))
        except ConversionRefused as refused:
            return coordinates, None, str(refused)
        return coordinates, found.geolocation(self.get_output_name()), ""

    def prefetch(self, entries: list[list]) -> None:
        """Ask the model, at once, about only the entries the converter
        cannot read alone."""
        if not self.model:
            return
        hard = []
        for entry in entries:
            coordinates, found, _ = self._try(tuple(entry))
            if coordinates is not None and found is None:
                hard.append(entry)
        super().prefetch(hard)

    def run(self, *args: Text) -> Geolocation | None:
        """The Geolocation of the coordinates in ``args``, or None if they
        cannot be converted."""
        coordinates, found, why = self._try(args)
        if found is not None or coordinates is None:
            return found
        verbatim = str(coordinates())
        if not self.model:
            logger.info("Task '%s' could not convert %r: %s", self.name, verbatim, why)
            return None
        content = self._build_messages(args)
        cached = self._prefetched.get(self._cache_key(content))
        answer = self.invoke(cached.pop(0) if cached else None)
        conversion_id = CONVERSION_ID.search(answer)
        if (
            conversion_id is None
            or conversion_id.group(0) not in self._geo._conversions
        ):
            if answer.strip().strip(".").lower() not in NO_ANSWER:
                logger.warning(
                    "Task '%s' answered %r for %r, which is not a conversion: "
                    "saved as nothing",
                    self.name,
                    answer,
                    verbatim,
                )
            return None
        conversion = self._geo.conversion(conversion_id.group(0))
        method = conversion.method
        if conversion.verbatim != verbatim:
            method += f'; read as "{conversion.verbatim}"'
        updates = {"verbatim": verbatim, "method": method}
        if conversion.verbatim != verbatim:
            updates["coordinate_review_status"] = "needs_review"
            updates["coordinate_review_reason"] = (
                conversion.coordinate_review_reason
                + f' Model read the original coordinates as "{conversion.verbatim}"; check against the label.'
            ).strip()
        return conversion.model_copy(update=updates).geolocation(self.get_output_name())
