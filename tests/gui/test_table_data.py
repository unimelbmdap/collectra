from pathlib import Path

import pytest
import yaml

from collectra.types.geolocation import Geolocation
from collectra.types.texts import Text


def make_page(root, name, texts):
    folder = root / f"{name}.collectra"
    folder.mkdir()
    data = {}
    for label, values in texts.items():
        data[label] = [
            {"type": "collectra.Text", "id": f"{label}_{i}", "data": value}
            for i, value in enumerate(values)
        ]
    data["picture"] = [{"type": "collectra.Image", "id": "img", "data": "x.jpg"}]
    (folder / "results.yaml").write_text(yaml.dump(data))
    return {
        "name": folder.name,
        "path": str(folder),
        "yaml_path": str(folder / "results.yaml"),
        "image_path": "",
    }


class TestGetTableData:
    def test_no_folders_loaded(self, backend_with_extension):
        assert backend_with_extension.get_table_data() == {
            "success": True,
            "columns": [],
            "parts": {},
            "rows": [],
        }

    def test_one_row_per_page_with_text_columns_only(
        self, backend_with_extension, tmp_path, monkeypatch
    ):
        backend = backend_with_extension
        backend._collectra_folders = [
            make_page(tmp_path, "a", {"title": ["Alpha"], "notes": ["one", "two"]}),
            make_page(tmp_path, "b", {"title": ["Beta"]}),
        ]
        monkeypatch.setattr(
            backend, "_tabular_artefact_labels", lambda: {"title": Text, "notes": Text}
        )

        result = backend.get_table_data()

        assert result["success"] is True
        assert result["columns"] == ["title", "notes"]  # no image column
        assert result["rows"] == [
            {
                "index": 0,
                "name": "a.collectra",
                "title": "Alpha",
                "notes": "one | two",
                "__editable": ["title"],  # "notes" has two artefacts
                "__locked": {"notes": {"kind": "several", "count": 2}},
                "__problems": {},
            },
            {
                "index": 1,
                "name": "b.collectra",
                "title": "Beta",
                "__editable": ["title"],
                "__locked": {},
                "__problems": {},
            },
        ]

    def test_labels_missing_from_the_pipeline_are_added(
        self, backend_with_extension, tmp_path, monkeypatch
    ):
        backend = backend_with_extension
        backend._collectra_folders = [
            make_page(tmp_path, "a", {"extra": ["hand made"]})
        ]
        monkeypatch.setattr(
            backend, "_tabular_artefact_labels", lambda: {"title": Text}
        )

        assert backend.get_table_data()["columns"] == ["title", "extra"]

    def test_long_text_is_cut(self, backend_with_extension, tmp_path, monkeypatch):
        backend = backend_with_extension
        backend._collectra_folders = [make_page(tmp_path, "a", {"title": ["x" * 50]})]
        monkeypatch.setattr(
            backend, "_tabular_artefact_labels", lambda: {"title": Text}
        )

        cell = backend.get_table_data(max_chars=10)["rows"][0]["title"]

        assert cell == "x" * 10 + "…"

    def test_a_cut_text_is_locked_with_the_reason(
        self, backend_with_extension, tmp_path, monkeypatch
    ):
        backend = backend_with_extension
        backend._collectra_folders = [make_page(tmp_path, "a", {"title": ["x" * 50]})]
        monkeypatch.setattr(
            backend, "_tabular_artefact_labels", lambda: {"title": Text}
        )

        row = backend.get_table_data(max_chars=10)["rows"][0]

        assert row["__editable"] == []
        assert row["__locked"] == {"title": {"kind": "cut"}}

    def test_an_unreadable_page_is_still_a_row(
        self, backend_with_extension, tmp_path, monkeypatch
    ):
        backend = backend_with_extension
        page = make_page(tmp_path, "a", {"title": ["Alpha"]})
        (tmp_path / "a.collectra" / "results.yaml").write_text("{{ not yaml")
        backend._collectra_folders = [
            page,
            make_page(tmp_path, "b", {"title": ["Beta"]}),
        ]
        monkeypatch.setattr(
            backend, "_tabular_artefact_labels", lambda: {"title": Text}
        )

        rows = backend.get_table_data()["rows"]

        assert rows[0] == {
            "index": 0,
            "name": "a.collectra",
            "__editable": [],
            "__locked": {},
            "__problems": {},
        }
        assert rows[1]["title"] == "Beta"

    def test_columns_follow_the_pipeline_text_nodes(self):
        from pathlib import Path

        from collectra.gui.backend import GUIBackend
        from collectra.pipelines.base import Pipeline

        pipeline = Pipeline.from_file(
            Path(__file__).parents[1] / "data" / "collectrapipeline" / "pipeline.yaml"
        )

        labels = GUIBackend(pipeline)._tabular_artefact_labels()

        assert labels["md_example"] is Text
        assert "bar_img" not in labels  # an image
        assert "human" not in labels  # an image crop


class TestTextsThroughTheirType:
    """Texts are read and checked through ``tabular`` and ``from_tabular``, as
    every other type is; only saving goes where the text viewer saves."""

    @pytest.fixture
    def filed(self, backend_with_extension, tmp_path, monkeypatch):
        backend = backend_with_extension
        page = make_page(tmp_path, "a", {})
        folder = Path(page["path"])
        (folder / "transcript.txt").write_text("Long text in a file")
        data = yaml.safe_load((folder / "results.yaml").read_text())
        data["transcript"] = [
            {"type": "collectra.Text", "id": "t", "path": "transcript.txt"}
        ]
        (folder / "results.yaml").write_text(yaml.dump(data))
        backend._collectra_folders = [page]
        monkeypatch.setattr(
            backend, "_tabular_artefact_labels", lambda: {"transcript": Text}
        )
        return backend, folder

    def test_a_text_in_its_own_file_shows_the_file(self, filed):
        backend, _ = filed
        row = backend.get_table_data()["rows"][0]
        assert row["transcript"] == "Long text in a file"
        assert row["__editable"] == ["transcript"]

    def test_a_text_in_its_own_file_is_saved_to_the_file(self, filed):
        backend, folder = filed
        result = backend.set_table_cells(
            [{"index": 0, "label": "transcript", "text": "Corrected"}]
        )
        assert result["saved"] == [{"index": 0, "label": "transcript"}]
        assert (folder / "transcript.txt").read_text() == "Corrected"
        saved = yaml.safe_load((folder / "results.yaml").read_text())
        assert saved["transcript"] == [
            {"type": "collectra.Text", "id": "t", "path": "transcript.txt"}
        ]  # the file holds the text, not results.yaml

    def test_a_text_whose_file_is_missing_has_no_cell(self, filed):
        backend, folder = filed
        (folder / "transcript.txt").unlink()
        row = backend.get_table_data()["rows"][0]
        assert "transcript" not in row
        assert row["__editable"] == []

    def test_the_table_shows_what_the_type_gives(self, filed, monkeypatch):
        backend, _ = filed
        monkeypatch.setattr(Text, "tabular", lambda self: {"": self().upper()})
        row = backend.get_table_data()["rows"][0]
        assert row["transcript"] == "LONG TEXT IN A FILE"

    def test_the_type_checks_a_text_before_it_is_saved(self, filed, monkeypatch):
        backend, folder = filed

        def refuse(self, column, text):
            raise ValueError("No shouting")

        monkeypatch.setattr(Text, "from_tabular", refuse)
        result = backend.set_table_cells(
            [{"index": 0, "label": "transcript", "text": "LOUD"}]
        )
        assert result["saved"] == []
        assert result["skipped"][0]["reason"] == "No shouting"
        assert (folder / "transcript.txt").read_text() == "Long text in a file"

    def test_what_the_type_returns_is_what_is_saved(self, filed, monkeypatch):
        backend, folder = filed
        monkeypatch.setattr(
            Text,
            "from_tabular",
            lambda self, column, text: self.model_copy(update={"data": text.strip()}),
        )
        backend.set_table_cells(
            [{"index": 0, "label": "transcript", "text": "  Tidy  "}]
        )
        assert (folder / "transcript.txt").read_text() == "Tidy"

    def test_a_page_that_cannot_be_read_is_skipped_with_the_reason(self, filed):
        backend, folder = filed
        (folder / "results.yaml").write_text("{{ not yaml")
        result = backend.set_table_cells(
            [{"index": 0, "label": "transcript", "text": "x"}]
        )
        assert result["saved"] == []
        assert result["skipped"][0]["label"] == "transcript"
        assert result["skipped"][0]["reason"]

    def test_a_text_column_has_no_parts(self, filed):
        backend, _ = filed
        assert backend.get_table_data()["parts"] == {}


class TestSetTableCells:
    def pages(self, backend, tmp_path, monkeypatch):
        backend._collectra_folders = [
            make_page(tmp_path, "a", {"title": ["Alpha"], "notes": ["one", "two"]}),
            make_page(tmp_path, "b", {"title": ["Beta"]}),
        ]

    def test_saves_to_every_page_and_skips_what_cannot_be_set(
        self, backend_with_extension, tmp_path, monkeypatch
    ):
        backend = backend_with_extension
        self.pages(backend, tmp_path, monkeypatch)

        result = backend.set_table_cells(
            [
                {"index": 0, "label": "title", "text": "New"},
                {"index": 1, "label": "title", "text": "New"},
                {"index": 0, "label": "notes", "text": "New"},  # two artefacts
                {"index": 1, "label": "notes", "text": "New"},  # none
                {"index": 9, "label": "title", "text": "New"},  # no such page
            ]
        )

        assert [(s["index"], s["label"]) for s in result["saved"]] == [
            (0, "title"),
            (1, "title"),
        ]
        assert sorted((s["index"], s["label"]) for s in result["skipped"]) == [
            (0, "notes"),
            (1, "notes"),
            (9, "title"),
        ]
        rows = backend.get_table_data()["rows"]
        assert [row["title"] for row in rows] == ["New", "New"]
        assert rows[0]["notes"] == "one | two"  # untouched

    def test_saves_to_the_page_that_is_open(
        self, backend_with_extension, tmp_path, monkeypatch
    ):
        backend = backend_with_extension
        self.pages(backend, tmp_path, monkeypatch)
        assert backend.load_yaml(backend._collectra_folders[0]["yaml_path"])["success"]

        result = backend.set_table_cells(
            [{"index": 0, "label": "title", "text": "Open"}]
        )

        assert len(result["saved"]) == 1
        assert backend.get_table_data()["rows"][0]["title"] == "Open"
        # ...and it is on disk, not only in the open page
        assert "Open" in (tmp_path / "a.collectra" / "results.yaml").read_text()


class TestExportTableCsv:
    def test_writes_the_table_to_the_chosen_file(
        self, backend_with_extension, tmp_path, monkeypatch
    ):
        backend = backend_with_extension
        backend._collectra_folders = [
            make_page(
                tmp_path, "a", {"title": ['Alpha, "one"\nline'], "notes": ["x", "y"]}
            ),
            make_page(tmp_path, "b", {"title": ["Beta"]}),
        ]
        monkeypatch.setattr(
            backend, "_tabular_artefact_labels", lambda: {"title": Text, "notes": Text}
        )
        target = tmp_path / "out.csv"
        asked = {}

        class Window:
            def create_file_dialog(self, **kwargs):
                asked.update(kwargs)
                return str(target)

        backend._window = Window()

        result = backend.export_table_csv({"title": "Title"})

        assert result == {"success": True, "path": str(target)}
        assert asked["save_filename"] == "table.csv"
        import csv

        with open(target, encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle))
        assert rows == [
            ["File", "Title", "notes"],
            ["a.collectra", 'Alpha, "one"\nline', "x | y"],
            ["b.collectra", "Beta", ""],
        ]

    def test_writes_into_a_missing_folder(
        self, backend_with_extension, tmp_path, monkeypatch
    ):
        backend = backend_with_extension
        backend._collectra_folders = [make_page(tmp_path, "a", {"title": ["A"]})]
        monkeypatch.setattr(
            backend, "_tabular_artefact_labels", lambda: {"title": Text}
        )
        target = tmp_path / "missing" / "nested" / "out.csv"
        backend._window = type(
            "W", (), {"create_file_dialog": lambda self, **k: str(target)}
        )()

        assert backend.export_table_csv()["success"] is True
        assert target.is_file()

    def test_cancelled_dialog_writes_nothing(
        self, backend_with_extension, tmp_path, monkeypatch
    ):
        backend = backend_with_extension
        backend._collectra_folders = [make_page(tmp_path, "a", {"title": ["A"]})]
        monkeypatch.setattr(
            backend, "_tabular_artefact_labels", lambda: {"title": Text}
        )
        backend._window = type(
            "W", (), {"create_file_dialog": lambda self, **k: None}
        )()

        assert backend.export_table_csv() == {"success": False, "cancelled": True}


def geolocation(id="place", latitude=-37.8, longitude=144.96, **extra):
    return {
        "type": "collectra.Geolocation",
        "id": id,
        "latitude": latitude,
        "longitude": longitude,
        **extra,
    }


def geo_page(root, name, entries):
    folder = root / f"{name}.collectra"
    folder.mkdir()
    (folder / "results.yaml").write_text(yaml.safe_dump(entries, allow_unicode=True))
    return {
        "name": folder.name,
        "path": str(folder),
        "yaml_path": str(folder / "results.yaml"),
        "image_path": "",
    }


class TestGeolocationsInTheTable:
    @pytest.fixture
    def backend(self, backend_with_extension, tmp_path, monkeypatch):
        backend = backend_with_extension
        backend._collectra_folders = [
            geo_page(
                tmp_path,
                "a",
                {
                    "title": {"type": "collectra.Text", "id": "t", "data": "Alpha"},
                    "place": geolocation(method="degrees and minutes"),
                },
            ),
            geo_page(
                tmp_path,
                "b",
                {"place": [geolocation("p1", 1, 2), geolocation("p2", 3, 4)]},
            ),
            geo_page(tmp_path, "c", {"place": geolocation(latitude=137.8)}),
            geo_page(tmp_path, "d", {}),
        ]
        monkeypatch.setattr(
            backend,
            "_tabular_artefact_labels",
            lambda: {"title": Text, "place": Geolocation},
        )
        return backend

    def test_a_geolocation_is_a_latitude_and_a_longitude_column(self, backend):
        found = backend.get_table_data()
        assert found["columns"] == ["title", "place:latitude", "place:longitude"]
        assert found["parts"] == {
            "place:latitude": {
                "label": "place",
                "column": "latitude",
                "numeric": True,
            },
            "place:longitude": {
                "label": "place",
                "column": "longitude",
                "numeric": True,
            },
        }

    def test_each_page_shows_its_numbers(self, backend):
        rows = backend.get_table_data()["rows"]
        assert rows[0]["place:latitude"] == "-37.8"
        assert rows[0]["place:longitude"] == "144.96"
        assert set(rows[0]["__editable"]) == {
            "title",
            "place:latitude",
            "place:longitude",
        }
        assert "place:latitude" not in rows[3]

    def test_several_on_a_page_are_shown_together_and_locked(self, backend):
        row = backend.get_table_data()["rows"][1]
        assert row["place:latitude"] == "1 | 3"
        assert row["__locked"]["place:latitude"] == {"kind": "several", "count": 2}
        assert "place:latitude" not in row["__editable"]

    def test_one_that_is_not_valid_shows_what_is_saved_and_what_is_wrong(self, backend):
        row = backend.get_table_data()["rows"][2]
        assert row["place:latitude"] == "137.8"
        assert row["place:longitude"] == "144.96"
        assert row["__problems"] == {
            "place:latitude": "Latitude must be between −90 and 90",
        }
        assert "place:latitude" in row["__editable"]  # so it can be put right
        assert backend.get_table_data()["rows"][0]["__problems"] == {}

    def test_a_typed_number_is_saved_to_the_page(self, backend, tmp_path):
        result = backend.set_table_cells(
            [{"index": 0, "label": "place:latitude", "text": "-37.81"}]
        )
        assert result["saved"] == [{"index": 0, "label": "place:latitude"}]
        saved = yaml.safe_load((tmp_path / "a.collectra" / "results.yaml").read_text())
        assert saved["place"]["latitude"] == -37.81
        assert saved["place"]["longitude"] == 144.96
        assert saved["place"]["method"] == (
            "degrees and minutes; latitude edited in the table"
        )
        assert saved["title"]["data"] == "Alpha"
        assert backend.get_table_data()["rows"][0]["place:latitude"] == "-37.81"

    def test_the_same_number_again_changes_nothing(self, backend, tmp_path):
        results = tmp_path / "a.collectra" / "results.yaml"
        before = results.read_text()
        result = backend.set_table_cells(
            [{"index": 0, "label": "place:latitude", "text": "-37.8"}]
        )
        assert result["saved"] == [{"index": 0, "label": "place:latitude"}]
        assert results.read_text() == before

    def test_a_number_off_the_earth_is_refused_with_the_reason(self, backend, tmp_path):
        results = tmp_path / "a.collectra" / "results.yaml"
        before = results.read_text()
        result = backend.set_table_cells(
            [{"index": 0, "label": "place:latitude", "text": "137.8"}]
        )
        assert result["saved"] == []
        assert result["skipped"] == [
            {
                "index": 0,
                "label": "place:latitude",
                "reason": "Latitude must be between −90 and 90",
            }
        ]
        assert results.read_text() == before

    def test_cells_that_cannot_be_set_are_skipped(self, backend):
        result = backend.set_table_cells(
            [
                {"index": 1, "label": "place:latitude", "text": "5"},  # two
                {"index": 3, "label": "place:latitude", "text": "5"},  # none
                {"index": 0, "label": "place:datum", "text": "GDA94"},  # no column
            ]
        )
        assert result["saved"] == []
        assert [s["reason"] for s in result["skipped"]] == [
            "Needs exactly one place on the page",
            "Needs exactly one place on the page",
            "Needs exactly one text artefact on the page",
        ]

    def test_an_invalid_one_can_be_put_right_from_the_table(self, backend, tmp_path):
        backend.set_table_cells(
            [{"index": 2, "label": "place:latitude", "text": "37.8"}]
        )
        saved = yaml.safe_load((tmp_path / "c.collectra" / "results.yaml").read_text())
        assert saved["place"]["latitude"] == 37.8
        assert backend.get_table_data()["rows"][2]["__problems"] == {}

    def test_one_number_is_put_right_while_the_other_is_still_wrong(
        self, backend, tmp_path
    ):
        results = tmp_path / "c.collectra" / "results.yaml"
        results.write_text(
            yaml.safe_dump({"place": geolocation(latitude=137.8, longitude=200)})
        )
        result = backend.set_table_cells(
            [{"index": 2, "label": "place:latitude", "text": "37.8"}]
        )
        assert result["saved"] == [{"index": 2, "label": "place:latitude"}]
        problems = backend.get_table_data()["rows"][2]["__problems"]
        assert problems == {"place:longitude": "Longitude must be between −180 and 180"}

    def test_one_with_a_problem_in_no_column_has_it_shown_in_each(
        self, backend, tmp_path
    ):
        results = tmp_path / "c.collectra" / "results.yaml"
        results.write_text(yaml.safe_dump({"place": geolocation(uncertainty_m=-5)}))
        problems = backend.get_table_data()["rows"][2]["__problems"]
        assert set(problems) == {"place:latitude", "place:longitude"}
        assert "greater than or equal to 0" in problems["place:latitude"]

    def test_a_page_being_run_is_not_changed(self, backend, monkeypatch):
        monkeypatch.setattr(
            backend, "_run_guard", lambda folder: {"success": False, "error": "busy"}
        )
        result = backend.set_table_cells(
            [{"index": 0, "label": "place:latitude", "text": "-37.81"}]
        )
        assert result["skipped"][0]["reason"] == "busy"

    def test_a_page_that_cannot_be_saved_is_left_as_it_was(self, backend, monkeypatch):
        from collectra.commons.files import CollectraFile

        def broken(self):
            raise OSError("disk full")

        monkeypatch.setattr(CollectraFile, "save", broken)
        result = backend.set_table_cells(
            [{"index": 0, "label": "place:latitude", "text": "-37.81"}]
        )
        assert result["skipped"][0]["reason"] == "disk full"

    def test_it_is_exported_in_two_columns(self, backend, tmp_path, monkeypatch):
        target = tmp_path / "out" / "table.csv"

        class Window:
            def create_file_dialog(self, **kwargs):
                return str(target)

        backend._window = Window()
        assert backend.export_table_csv(
            {"place:latitude": "Place latitude", "place:longitude": "Place longitude"}
        )["success"]
        lines = target.read_text(encoding="utf-8-sig").splitlines()
        assert lines[0] == "File,title,Place latitude,Place longitude"
        assert lines[1] == "a.collectra,Alpha,-37.8,144.96"

    def test_the_pipelines_geolocations_are_table_columns(self, tmp_path):
        from collectra.gui.backend import GUIBackend
        from collectra.pipelines.base import Pipeline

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
        backend = GUIBackend(pipeline)
        labels = backend._tabular_artefact_labels()
        assert labels["geolocation"] is Text
        assert labels["geolocation_decimal"] is Geolocation

    def test_a_pipeline_that_cannot_connect_has_no_such_columns(
        self, backend_with_extension, monkeypatch
    ):
        def broken():
            raise ValueError("no")

        monkeypatch.setattr(
            backend_with_extension._pipeline, "_ensure_workflow_connected", broken
        )
        assert backend_with_extension._tabular_artefact_labels() == {}


class TestGeolocationsOnUnusualPages:
    def test_a_missing_parent_and_an_unknown_type_are_passed_over(
        self, backend_with_extension, tmp_path, monkeypatch
    ):
        backend = backend_with_extension
        backend._collectra_folders = [
            geo_page(
                tmp_path,
                "a",
                {
                    "place": geolocation(parents="gone"),
                    "odd": {"type": "no.such.Type", "id": "odd", "data": "x"},
                },
            )
        ]
        monkeypatch.setattr(
            backend, "_tabular_artefact_labels", lambda: {"place": Geolocation}
        )
        row = backend.get_table_data()["rows"][0]
        assert row["place:latitude"] == "-37.8"
        assert "odd" not in row

    def test_a_number_is_saved_to_the_page_that_is_open(
        self, backend_with_extension, tmp_path, monkeypatch
    ):
        backend = backend_with_extension
        backend._collectra_folders = [geo_page(tmp_path, "a", {"place": geolocation()})]
        monkeypatch.setattr(
            backend, "_tabular_artefact_labels", lambda: {"place": Geolocation}
        )
        assert backend.load_yaml(backend._collectra_folders[0]["yaml_path"])["success"]
        result = backend.set_table_cells(
            [{"index": 0, "label": "place:longitude", "text": "145"}]
        )
        assert result["saved"] == [{"index": 0, "label": "place:longitude"}]
        assert backend._graph.get_node("place").longitude == 145
        saved = yaml.safe_load((tmp_path / "a.collectra" / "results.yaml").read_text())
        assert saved["place"]["longitude"] == 145
