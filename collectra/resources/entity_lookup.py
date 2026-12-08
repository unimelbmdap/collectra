"""Look up likely entries in a list of known names, or rows of a table, with BM25."""

import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field, PrivateAttr

from collectra.resources.base import Resource

__all__ = ["EntityLookup", "LookupHit", "normalise_column_name", "render_card"]

TABLE_SUFFIXES = {".xlsx", ".xls", ".csv"}


class LookupHit(BaseModel):
    """One candidate from a lookup."""

    entity: str
    id: str | None = None  # the row's id, for a table with an id_column
    score: float  # relative to the best candidate, 0-1
    exact: bool  # the query equals this entry apart from case, accents, punctuation


def _normalise(text: str) -> str:
    """Lower-case, strip accents, and reduce punctuation to single spaces."""
    decomposed = unicodedata.normalize("NFKD", text)
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", " ", plain.casefold()).strip()


class _SafeDict(dict):
    """A dict subclass that returns "" for missing keys when used with format_map."""

    def __missing__(self, key):
        return ""


def normalise_column_name(raw: str) -> str:
    """Normalise a raw spreadsheet column name into a snake_case identifier.

    Rules applied in order:
        1. Strip a single trailing parenthetical ``(...)`` together with surrounding
           whitespace.
        2. Strip a trailing ``:``.
        3. Lowercase.
        4. Replace runs of whitespace and ``/`` with ``_``.
        5. Drop any character not in ``[a-z0-9_]``.
        6. Collapse runs of ``_`` and strip leading/trailing ``_``.
    """
    s = str(raw)

    # 1. Strip a single trailing parenthetical (...) with surrounding whitespace.
    s = re.sub(r"\s*\([^()]*\)\s*$", "", s)

    # 2. Strip a trailing ':'.
    s = re.sub(r":\s*$", "", s)
    s = s.rstrip(":")

    # 3. Lowercase.
    s = s.lower()

    # 4. Replace runs of whitespace AND '/' with '_'.
    s = re.sub(r"[\s/]+", "_", s)

    # 5. Drop any character not in [a-z0-9_].
    s = re.sub(r"[^a-z0-9_]", "", s)

    # 6. Collapse runs of '_' and strip leading/trailing '_'.
    s = re.sub(r"_+", "_", s)
    s = s.strip("_")

    return s


def _is_missing(value) -> bool:
    """Return True if value is None, NaN, or pandas-NA."""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        # A list or other container: a value, even if it holds missing ones.
        return False


def render_card(template: str, row: dict) -> str:
    """Render a card from a template and a row mapping.

    Missing values (None, NaN) are "". Brackets left empty are dropped, and a
    run of separators (``|``, ``,`` or ``;``) that an empty value leaves is
    one separator, the strongest of the run (``|``, then ``;``, then ``,``),
    spaced as usual (``a | b``, ``a, b``).
    Separators at either end are dropped.
    """
    cleaned = {k: ("" if _is_missing(v) else str(v)) for k, v in row.items()}
    rendered = template.format_map(_SafeDict(cleaned))
    rendered = re.sub(r"\(\s*\)|\[\s*\]", "", rendered)

    def _collapse(match: re.Match) -> str:
        run = match.group(0)
        return " | " if "|" in run else "; " if ";" in run else ", "

    rendered = re.sub(r"(\s*[|,;]\s*){2,}", _collapse, rendered)
    rendered = re.sub(r"^(\s*[|,;]\s*)+|(\s*[|,;]\s*)+$", "", rendered)
    return re.sub(r"[ \t]{2,}", " ", rendered).strip()


class EntityLookup(Resource):
    """A list of known entities that can be searched by approximate text.

    Entries are indexed with BM25 over whole words and over character n-grams,
    so a query matches a word of a longer entry (``Axedale`` finds ``Parish of
    Axedale, allot 6``) and still finds an entry despite a misspelling
    (``Didymograpus`` finds ``Didymograptus``). The index is built in memory
    when the lookup is created: there are no index files to keep up to date.

    ``file`` holds one entity per line, or is a table (``.xlsx``, ``.xls`` or
    ``.csv``) with one entity per row. ``id_column``, ``card``, ``filter`` and
    ``sheet`` are only for a table. In a table with an ``id_column``, rows
    without an id, or with an id seen before, are left out.
    """

    example = """\
genera_lookup:
  type: collectra.EntityLookup
  file: genera.txt
  description: Genus names known in the collection. Not every genus is here.
"""

    file: Path = Field(
        description="The known values: a text file with one per line, or a "
        "table (.xlsx, .xls or .csv) with one per row."
    )
    limit: int = Field(
        default=10,
        ge=1,
        description="How many of the closest values a search gives.",
    )
    ngram: int = Field(
        default=3,
        ge=2,
        description="The length of the letter groups matched, so a misspelt "
        "word still finds its value. The default suits most lists.",
    )
    k1: float = Field(
        default=1.5,
        description="How much a word found several times in a value counts "
        "(BM25's k1). The default suits most lists.",
    )
    b: float = Field(
        default=0.75,
        description="How much a long value is held back against a short one "
        "(BM25's b). The default suits most lists.",
    )
    id_column: str | None = Field(
        default=None,
        description="For a table: the column of each row's id (such as an "
        "IRN), by its own name or its normalised one. Each value found then "
        "carries its id, shown before it.",
    )
    card: str | None = Field(
        default=None,
        description="For a table: how a row reads, as a template over the "
        'normalised column names, such as "{genus} {species} '
        '{author_string}". Empty cells are left out. Empty uses every column '
        'but the id, separated by " | ".',
    )
    filter: str | None = Field(
        default=None,
        description="For a table: keep only the rows matching this pandas "
        "query, written with the table's own column names, such as "
        '"Species.isna()".',
    )
    sheet: str | int | None = Field(
        default=None,
        description="For a workbook: the sheet to read, by name or position. "
        "Empty reads the first.",
    )

    _entities: list[str] = PrivateAttr(default_factory=list)
    _ids: list[str] = PrivateAttr(default_factory=list)
    _normalised: list[str] = PrivateAttr(default_factory=list)
    _postings: dict[str, list[tuple[int, int]]] = PrivateAttr(default_factory=dict)
    _lengths: list[int] = PrivateAttr(default_factory=list)
    _idf: dict[str, float] = PrivateAttr(default_factory=dict)
    _average: float = PrivateAttr(default=1.0)

    def model_post_init(self, __context: Any) -> None:
        path = Path(self.file).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"EntityLookup {self.name!r}: entity file not found: {self.file}"
            )
        self.file = path
        if path.suffix.lower() in TABLE_SUFFIXES:
            self._load_table(path)
        else:
            self._load_list(path)
        self._build()

    def _load_list(self, path: Path) -> None:
        for setting in ("id_column", "card", "filter", "sheet"):
            if getattr(self, setting) is not None:
                raise ValueError(
                    f"EntityLookup {self.name!r}: {setting} is only for a table "
                    f"(an {', '.join(sorted(TABLE_SUFFIXES))} file), not {path.name}"
                )
        seen: set[str] = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            entity = line.strip()
            if entity and entity not in seen:
                seen.add(entity)
                self._entities.append(entity)

    def _read_table(self, path: Path) -> pd.DataFrame:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        try:
            return pd.read_excel(path, sheet_name=self.sheet or 0)
        except ValueError as error:
            raise ValueError(f"EntityLookup {self.name!r}: {error}") from error

    def _load_table(self, path: Path) -> None:
        frame = self._read_table(path)
        if self.filter:
            frame = frame.query(self.filter)
        frame = frame.rename(columns=normalise_column_name)
        id_column = None
        if self.id_column is not None:
            id_column = next(
                (
                    c
                    for c in (self.id_column, normalise_column_name(self.id_column))
                    if c in frame.columns
                ),
                None,
            )
            if id_column is None:
                raise ValueError(
                    f"EntityLookup {self.name!r}: id_column {self.id_column!r} is "
                    f"not in {path.name}, whose columns are: {', '.join(frame.columns)}"
                )
        card = self.card or " | ".join(
            f"{{{column}}}" for column in frame.columns if column != id_column
        )
        seen: set[str] = set()
        for row in frame.to_dict("records"):
            entity = " ".join(render_card(card, row).split())
            if not entity:
                continue
            if id_column is None:
                if entity not in seen:
                    seen.add(entity)
                    self._entities.append(entity)
                continue
            value = row[id_column]
            if _is_missing(value):
                continue
            # A column with blank cells is read as floats: 12.0 is id 12.
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            identifier = str(value).strip()
            if identifier and identifier not in seen:
                seen.add(identifier)
                self._entities.append(entity)
                self._ids.append(identifier)

    @property
    def entities(self) -> list[str]:
        return list(self._entities)

    @property
    def ids(self) -> list[str]:
        """The id of each entry, in order, for a table with an id_column."""
        return list(self._ids)

    # --- the index ---------------------------------------------------------------

    def _tokens(self, normalised: str) -> list[str]:
        tokens = []
        for word in normalised.split():
            tokens.append(f"w:{word}")
            padded = f"^{word}$"
            if len(padded) <= self.ngram:
                tokens.append(f"n:{padded}")
            else:
                tokens.extend(
                    f"n:{padded[i : i + self.ngram]}"
                    for i in range(len(padded) - self.ngram + 1)
                )
        return tokens

    def _build(self) -> None:
        self._normalised = [_normalise(entity) for entity in self._entities]
        documents = [self._tokens(text) for text in self._normalised]
        self._lengths = [len(tokens) for tokens in documents]
        self._average = (sum(self._lengths) / len(documents)) if documents else 1.0
        for index, tokens in enumerate(documents):
            for token, frequency in Counter(tokens).items():
                self._postings.setdefault(token, []).append((index, frequency))
        total = len(documents)
        self._idf = {
            token: math.log(1 + (total - len(posts) + 0.5) / (len(posts) + 0.5))
            for token, posts in self._postings.items()
        }

    # --- searching ---------------------------------------------------------------

    def search(self, query: str, limit: int | None = None) -> list[LookupHit]:
        """Candidates for ``query``, an exact match first, then best score first."""
        normalised = _normalise(query)
        if not normalised or not self._entities:
            return []
        scores: dict[int, float] = {}
        for token in set(self._tokens(normalised)):
            for index, frequency in self._postings.get(token, ()):
                length = self._lengths[index] / self._average
                weight = (
                    frequency
                    * (self.k1 + 1)
                    / (frequency + self.k1 * (1 - self.b + self.b * length))
                )
                scores[index] = scores.get(index, 0.0) + self._idf[token] * weight
        if not scores:
            return []
        best = max(scores.values())
        ranked = sorted(scores, key=lambda i: (-scores[i], i))
        exact = [i for i in ranked if self._normalised[i] == normalised]
        order = exact + [i for i in ranked if i not in set(exact)]
        count = limit if limit is not None else self.limit
        return [
            LookupHit(
                entity=self._entities[i],
                id=self._ids[i] if self._ids else None,
                score=1.0 if i in exact else round(scores[i] / best, 3),
                exact=i in exact,
            )
            for i in order[:count]
        ]

    # --- the tool an LLM can call ---------------------------------------------------

    def as_tool(self):
        """This lookup as a tool the model can call with a ``query``."""
        from pydantic_ai import Tool

        def lookup(query: str) -> str:
            if not query.strip():
                return "Give a non-empty query: the text to look up."
            hits = self.search(query)
            if not hits:
                if self._ids:
                    return (
                        f"No candidates for {query!r}. Try fewer words or another "
                        "spelling; if nothing matches, there may be no entry."
                    )
                return (
                    f"No candidates for {query!r}. This list is not exhaustive: "
                    "if you are confident of your reading, keep it."
                )
            lines = [f"Candidates for {query!r} (best first):"]
            for position, hit in enumerate(hits, start=1):
                note = ", exact match" if hit.exact else ""
                label = f"{self.id_column} {hit.id}: " if hit.id else ""
                lines.append(
                    f"{position}. {label}{hit.entity}  [score {hit.score:.2f}{note}]"
                )
            return "\n".join(lines)

        about = self.description.strip().rstrip(".")
        return Tool(
            lookup,
            name=self.name,
            description=(
                f"Look up known entries{f' ({about})' if about else ''}. Pass the "
                "text you read, or a spelling variant of it. Returns up to "
                f"{self.limit} candidates, best first, each with a relative score; "
                "an exact match is marked. The list is not necessarily complete, "
                "so no match does not mean your reading is wrong."
                + (
                    f" Each candidate starts with its {self.id_column}."
                    if self._ids
                    else ""
                )
            ),
        )
