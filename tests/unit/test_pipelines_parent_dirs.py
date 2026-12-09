"""Writes in collectra.pipelines make the folder they write into if it is missing."""

import sys
import zipfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from collectra.pipelines.base import Pipeline
from collectra.pipelines.definition import PipelineDefinition
from collectra.pipelines.handlers import DirectoryHandler, ZipHandler


@pytest.fixture
def missing(tmp_path):
    return tmp_path / "missing" / "nested"


def model_pipeline(model, old_model="", out_dir=None):
    task = SimpleNamespace(name="detect", model=str(model))
    return SimpleNamespace(
        name="test",
        tasks=[task],
        data={"detect": {"old_model": str(old_model)}},
        out_dir=out_dir,
        get_config=lambda: {"detect": {"model": "best.pt"}},
    )


# --- handlers -----------------------------------------------------------------------


def test_handler_saves_its_config_into_a_missing_folder(missing):
    handler = DirectoryHandler(pipeline=model_pipeline("best.pt"))
    handler._save_config(missing)
    assert (missing / "pipeline.yaml").is_file()


def test_directory_handler_saves_models_into_a_missing_folder(tmp_path, missing):
    model = tmp_path / "best.pt"
    model.write_bytes(b"weights")
    handler = DirectoryHandler(pipeline=model_pipeline(model, old_model=model))
    handler._save_artifacts(missing)
    assert (missing / "best.pt").read_bytes() == b"weights"


def test_zip_handler_saves_models_into_a_missing_folder(tmp_path, missing):
    archive = tmp_path / "saved.zip"
    with zipfile.ZipFile(archive, "w") as zipf:
        zipf.writestr("best.pt", b"old")
    model = tmp_path / "best.pt"
    model.write_bytes(b"weights")
    handler = ZipHandler(pipeline=model_pipeline(model, out_dir=archive))
    handler._save_artifacts(missing)
    (saved,) = missing.iterdir()
    assert saved.read_bytes() == b"weights"


def test_zip_handler_saves_the_archive_into_a_missing_folder(missing):
    pipeline = model_pipeline("best.pt", out_dir=missing / "saved.zip")
    pipeline.tasks = []
    ZipHandler(pipeline=pipeline).save()
    assert zipfile.is_zipfile(missing / "saved.zip")


# --- ensemble -----------------------------------------------------------------------


def test_ensemble_writes_its_linkage_into_a_missing_folder(
    mock_ensemble_processor, missing
):
    with patch.object(
        mock_ensemble_processor, "generate_ensembling_layers", return_value=[]
    ):
        mock_ensemble_processor.ensemble([], missing)
    assert (missing / "linkage.yml").is_file()


def test_ensemble_copies_files_into_a_missing_folder(
    mock_ensemble_processor, tmp_path, missing
):
    source = tmp_path / "source"
    source.mkdir()
    (source / "image.jpg").write_bytes(b"jpg")
    mock_ensemble_processor.copy_artifact_files(source, missing)
    assert (missing / "image.jpg").read_bytes() == b"jpg"


# --- definition ---------------------------------------------------------------------


def test_definition_saves_into_a_missing_folder(missing):
    path = missing / "pipeline.yaml"
    PipelineDefinition(path, "test:\n  type: collectra.Pipeline\n").save()
    assert path.read_text() == "test:\n  type: collectra.Pipeline\n"


def test_definition_is_created_in_a_missing_folder(missing):
    PipelineDefinition.create(missing, "test", "A test", "collectra")
    assert (missing / "pipeline.yaml").is_file()


# --- writes whose folder is made first ----------------------------------------------


@pytest.fixture
def pipeline(tmp_path):
    path = tmp_path / "pipeline.yaml"
    path.write_text(
        "test: {type: collectra.Pipeline, ext: collectra, version: '1.0'}\n"
    )
    return Pipeline.from_file(path)


def test_install_writes_its_launcher_into_a_missing_folder(pipeline, missing):
    pipeline.cli_install("test-pipeline", bin_dir=missing)
    assert (missing / "test-pipeline").is_file()


def test_install_app_writes_its_bundle_into_a_missing_folder(
    pipeline, missing, monkeypatch
):
    monkeypatch.setattr(sys, "platform", "darwin")
    bundle = pipeline.cli_install_app(name="Test", app_dir=missing)
    assert (bundle / "Contents" / "Info.plist").is_file()


def test_an_image_is_copied_into_a_missing_output_folder(pipeline, tmp_path, missing):
    from PIL import Image

    source = tmp_path / "page.png"
    Image.new("RGB", (4, 4)).save(source)
    folder = pipeline._handle_image_file(source, missing)
    assert (folder / "page.png").is_file()
    copied = pipeline._handle_existing_folder(folder, missing / "again")
    assert (copied / "page.png").is_file()
