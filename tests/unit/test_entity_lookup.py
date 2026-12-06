"""EntityLookup finds likely entries in a list of known names with BM25."""

import random
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from collectra.resources.base import Resource
from collectra.resources.entity_lookup import EntityLookup, LookupHit

GENERA = [
    "Didymograptus", "Monograptus", "Climacograptus", "Tetragraptus", "Isograptus",
    "Dictyonema", "Pseudoclimacograptus", "Diplograptus", "Pristiograptus", "Orthograptus",
]  # fmt: skip


def lookup(tmp_path, entries=GENERA, **kwargs):
    path = tmp_path / "entities.txt"
    path.write_text("\n".join(entries) + "\n")
    return EntityLookup(
        "genera_lookup", file=path, description="Graptolite genera", **kwargs
    )


def names(hits):
    return [h.entity for h in hits]


# --- the model ----------------------------------------------------------------------


def test_resources_are_pydantic_models_with_a_name_and_description(tmp_path):
    item = lookup(tmp_path)
    assert isinstance(item, Resource) and isinstance(item, BaseModel)
    assert (item.name, item.description) == ("genera_lookup", "Graptolite genera")
    assert EntityLookup.model_fields["limit"].default == 10


def test_the_name_can_be_given_by_position(tmp_path):
    assert EntityLookup("x", file=lookup(tmp_path).file).name == "x"


def test_unknown_options_are_rejected_so_typos_show_up(tmp_path):
    with pytest.raises(ValidationError):
        EntityLookup("x", file=lookup(tmp_path).file, descripton="typo")


@pytest.mark.parametrize("bad", ["has space", "", "a/b", "x" * 65])
def test_the_name_must_be_usable_as_a_tool_name(tmp_path, bad):
    with pytest.raises(ValueError, match="name"):
        EntityLookup(bad, file=lookup(tmp_path).file)


def test_a_missing_file_is_reported_by_name_and_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="genera_lookup.*nowhere.txt"):
        EntityLookup("genera_lookup", file=tmp_path / "nowhere.txt")


def test_a_relative_file_is_read_from_where_the_lookup_was_created(
    tmp_path, monkeypatch
):
    (tmp_path / "list.txt").write_text("Alpha\nBeta\n")
    monkeypatch.chdir(tmp_path)
    item = EntityLookup("x", file="list.txt")
    monkeypatch.chdir("/")
    assert item.search("alpha")[0].entity == "Alpha"


def test_blank_lines_and_repeats_are_ignored(tmp_path):
    item = lookup(tmp_path, ["Alpha", "", "  ", "Alpha", " Beta "])
    assert item.entities == ["Alpha", "Beta"]


# --- searching ----------------------------------------------------------------------


def test_an_exact_entry_comes_first_and_is_marked(tmp_path):
    hits = lookup(tmp_path).search("Climacograptus")
    assert hits[0] == LookupHit(entity="Climacograptus", score=1.0, exact=True)
    assert all(not h.exact for h in hits[1:])


def test_matching_ignores_case_accents_and_punctuation(tmp_path):
    item = lookup(tmp_path, ["Café Münster, Vic.", "Other place"])
    assert item.search("cafe munster vic")[0].exact
    assert item.search("CAFÉ-MÜNSTER (vic)")[0].entity == "Café Münster, Vic."


def test_a_misspelling_still_finds_the_entry(tmp_path):
    item = lookup(tmp_path)
    assert item.search("Didymograpus")[0].entity == "Didymograptus"
    assert item.search("Climacogratus")[0].entity == "Climacograptus"
    assert item.search("Tetragaptus")[0].entity == "Tetragraptus"
    assert not item.search("Didymograpus")[0].exact


def test_a_part_of_a_longer_entry_finds_it(tmp_path):
    item = lookup(
        tmp_path, ["Parish of Axedale, allot 6", "Parish of Walwa", "Mount Wombat"]
    )
    assert item.search("Axedale")[0].entity == "Parish of Axedale, allot 6"
    assert item.search("wombat")[0].entity == "Mount Wombat"


def test_words_that_are_rare_count_for_more(tmp_path):
    item = lookup(
        tmp_path, ["Parish of A", "Parish of B", "Parish of C", "Parish of Axedale"]
    )
    assert item.search("parish axedale")[0].entity == "Parish of Axedale"


def test_scores_are_relative_to_the_best_hit(tmp_path):
    hits = lookup(tmp_path).search("graptus monograptus")
    assert hits[0].score == pytest.approx(1.0)
    assert all(0 < h.score <= 1 for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_the_limit_caps_the_results_and_can_be_overridden(tmp_path):
    item = lookup(tmp_path, limit=3)
    assert len(item.search("graptus")) == 3
    assert len(item.search("graptus", limit=5)) == 5
    assert len(item.search("graptus", limit=100)) <= len(GENERA)


def test_nothing_in_common_gives_no_hits(tmp_path):
    assert lookup(tmp_path).search("zzzzqqq") == []
    assert lookup(tmp_path).search("   ") == []
    assert lookup(tmp_path).search("") == []


def test_results_are_deterministic_with_ties_in_file_order(tmp_path):
    item = lookup(tmp_path, ["Aaa one", "Bbb one", "Ccc one"])
    assert names(item.search("one")) == ["Aaa one", "Bbb one", "Ccc one"]
    assert item.search("one") == item.search("one")


def test_an_empty_list_finds_nothing(tmp_path):
    assert lookup(tmp_path, []).search("anything") == []


def test_one_character_slips_are_found_in_a_realistic_list(tmp_path):
    rng = random.Random(7)
    words = [
        "".join(
            rng.choice("abcdefghilmnoprstu") for _ in range(rng.randint(8, 14))
        ).title()
        for _ in range(300)
    ]
    item = lookup(tmp_path, words)
    misses = 0
    for word in words[:100]:
        i = rng.randrange(len(word))
        slip = rng.choice(["drop", "swap", "sub"])
        if slip == "drop":
            garbled = word[:i] + word[i + 1 :]
        elif slip == "swap" and i + 1 < len(word):
            garbled = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
        else:
            garbled = word[:i] + "x" + word[i + 1 :]
        if word not in names(item.search(garbled, limit=3)):
            misses += 1
    assert misses <= 3


# --- as a tool for the model --------------------------------------------------------


def test_it_becomes_a_tool_named_after_the_resource(tmp_path):
    tool = lookup(tmp_path).as_tool()
    assert tool.name == "genera_lookup"
    assert "Graptolite genera" in tool.description
    assert "not" in tool.description and "complete" in tool.description
    assert list(tool.function_schema.json_schema["properties"]) == ["query"]


def test_the_tool_lists_candidates_with_scores_and_exact_matches(tmp_path):
    text = lookup(tmp_path).as_tool().function(query="Monograptus")
    assert text.splitlines()[0].startswith("Candidates for 'Monograptus'")
    assert "Monograptus" in text and "Monograptus" != text
    assert "Didymograptus" in text or "Pristiograptus" in text
    exact = lookup(tmp_path).as_tool().function(query="monograptus")
    assert "exact match" in exact.splitlines()[1]


def test_the_tool_says_so_when_nothing_matches(tmp_path):
    text = lookup(tmp_path).as_tool().function(query="zzzzqqq")
    assert "No candidates" in text and "not" in text and "exhaustive" in text


def test_the_tool_asks_for_a_query_when_it_is_empty(tmp_path):
    assert "query" in lookup(tmp_path).as_tool().function(query="  ").lower()


# --- tables: a spreadsheet or CSV, with an id for each row --------------------------

import pandas as pd  # noqa: E402

from collectra.resources.entity_lookup import (  # noqa: E402
    normalise_column_name,
    render_card,
)

TAXA = pd.DataFrame(
    {
        "IRN": [19037, 18903, None, 19037, 18788, 90],
        "Genus": ["Adelograptus", "Adelograptus", "Banksia", "Adelograptus", "Adelograptus", None],
        "Species": ["antiquus", "victoriae", "serrata", "antiquus", None, None],
        "Author String": ["(Hall, 1899)", "(Hall, 1899)", None, "(Hall, 1899)", None, None],
        "Notes": ["Original Name = Leptograptus\nantiquus", None, None, None, None, None],
    }
)  # fmt: skip


def table(tmp_path, suffix=".xlsx", frame=TAXA, **kwargs):
    path = tmp_path / f"taxa{suffix}"
    if suffix == ".csv":
        frame.to_csv(path, index=False)
    else:
        frame.to_excel(path, index=False, sheet_name="Taxa")
    kwargs.setdefault("id_column", "IRN")
    return EntityLookup("taxa_lookup", file=path, **kwargs)


@pytest.mark.parametrize("suffix", [".xlsx", ".csv"])
def test_a_table_gives_one_entry_per_row_with_its_id(tmp_path, suffix):
    item = table(tmp_path, suffix, card="{genus} {species} {author_string}")
    assert item.entities == [
        "Adelograptus antiquus (Hall, 1899)",
        "Adelograptus victoriae (Hall, 1899)",
        "Adelograptus",
    ]
    assert item.ids == [
        "19037",
        "18903",
        "18788",
    ]  # no id, repeats and no card left out


def test_a_hit_carries_the_id_of_its_row(tmp_path):
    hit = table(tmp_path, card="{genus} {species}").search("Adelograptus victoriae")[0]
    assert (hit.entity, hit.id) == ("Adelograptus victoriae", "18903")


def test_a_list_of_names_has_no_ids(tmp_path):
    assert lookup(tmp_path).search("Monograptus")[0].id is None
    assert lookup(tmp_path).ids == []


def test_the_card_is_every_column_but_the_id_by_default(tmp_path):
    item = table(tmp_path)
    assert item.entities[0] == (
        "Adelograptus | antiquus | (Hall, 1899) | Original Name = Leptograptus antiquus"
    )


def test_line_breaks_in_a_cell_become_spaces(tmp_path):
    assert "Leptograptus antiquus" in table(tmp_path, card="{notes}").entities[0]


def test_a_filter_keeps_the_rows_it_matches_by_the_sheets_own_column_names(tmp_path):
    item = table(tmp_path, card="{genus}", filter="Species.isna()")
    assert item.ids == ["18788"]


def test_the_sheet_can_be_chosen(tmp_path):
    assert table(tmp_path, card="{genus}", sheet="Taxa").ids[0] == "19037"
    with pytest.raises(ValueError, match="Nope"):
        table(tmp_path, card="{genus}", sheet="Nope")


def test_the_id_column_may_be_given_by_its_normalised_name(tmp_path):
    frame = TAXA.rename(columns={"IRN": "IRN (record)"})
    item = table(tmp_path, frame=frame, id_column="irn", card="{genus}")
    assert item.ids[0] == "19037"


def test_a_missing_id_column_is_reported_with_the_columns_there_are(tmp_path):
    with pytest.raises(ValueError, match="'Number'.*genus"):
        table(tmp_path, id_column="Number")


def test_a_table_may_have_no_id_column(tmp_path):
    item = table(tmp_path, card="{genus} {species}", id_column=None)
    assert item.ids == [] and "Adelograptus victoriae" in item.entities


@pytest.mark.parametrize("setting", ["id_column", "card", "filter", "sheet"])
def test_table_settings_are_refused_for_a_list_of_names(tmp_path, setting):
    with pytest.raises(ValueError, match=f"{setting}.*table"):
        lookup(tmp_path, **{setting: "IRN"})


def test_the_tool_shows_each_candidates_id(tmp_path):
    item = table(tmp_path, card="{genus} {species}")
    text = item.as_tool().function(query="Adelograptus victoriae")
    assert "IRN 18903: Adelograptus victoriae" in text.splitlines()[1]


def test_the_tool_says_it_gives_ids(tmp_path):
    assert "IRN" in table(tmp_path, card="{genus}").as_tool().description


def test_with_ids_no_candidates_may_mean_no_entry(tmp_path):
    text = table(tmp_path, card="{genus}").as_tool().function(query="zzzzqqq")
    assert "no entry" in text


# --- the table helpers --------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Genus Name (current)", "genus_name"),
        ("Species:", "species"),
        ("Locality / Site", "locality_site"),
        ("  Date-Collected  ", "datecollected"),
        ("__A__B__", "a_b"),
        ("Last: (Person Details)", "last"),
        ("Site Code: (Site Details)", "site_code"),
    ],
)
def test_column_names_are_normalised(raw, expected):
    assert normalise_column_name(raw) == expected


def test_cards_leave_out_missing_values_and_spare_separators():
    template = "{genus} | {species}, {author} | {year}"
    row = {"genus": "Acacia", "species": float("nan"), "author": None, "year": 1822}
    assert render_card(template, row) == "Acacia | 1822"
    assert render_card("| {a} |", {"a": "x"}) == "x"
    assert render_card("{a}{missing}", {"a": "x"}) == "x"
    assert render_card("{a}", {"a": pd.NA}) == ""
    assert render_card("{a}", {"a": [1, 2]}) == "[1, 2]"


def test_cards_drop_empty_brackets_and_space_the_separator_kept():
    row = {"genus": "Climacograptus", "subgenus": None, "species": "spiniferus"}
    assert render_card("{genus} ({subgenus}) {species}", row) == (
        "Climacograptus spiniferus"
    )
    assert render_card("{genus} [{subgenus}]", row) == "Climacograptus"
    assert render_card("{genus} ({species})", row) == "Climacograptus (spiniferus)"
    row = {"a": "Bendoc Group", "b": "", "c": "Late", "d": None}
    assert render_card("{a}, {b} | {c}", row) == "Bendoc Group | Late"
    assert render_card("{a}; {b}; {c}; {d}", row) == "Bendoc Group; Late"
    assert render_card("{a},{b},{c}", row) == "Bendoc Group, Late"
    assert render_card("{a} | {b}, {c}", row) == "Bendoc Group | Late"
    assert render_card("{a}, {b}; {c}", row) == "Bendoc Group; Late"
