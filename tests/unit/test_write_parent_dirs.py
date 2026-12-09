"""Writing to a path makes its parent directories first."""

from pathlib import Path

import pytest
from PIL import Image as PilImage

from collectra import utils
from collectra.commons.files import CollectraFile, CollectraResultsMetadata
from collectra.types.images import ImageCrop
from collectra.utils import remove_exif, search, write_yaml


@pytest.fixture
def missing(tmp_path) -> Path:
    return tmp_path / "missing" / "nested"


@pytest.fixture
def jpeg(tmp_path) -> Path:
    path = tmp_path / "photo.jpg"
    PilImage.new("RGB", (8, 4), "red").save(path)
    return path


def test_write_yaml_makes_the_folder(missing):
    write_yaml({"a": 1}, missing / "results.yaml")
    assert (missing / "results.yaml").read_text() == "a: 1\n\n"


def test_remove_exif_makes_the_folder(jpeg, missing):
    remove_exif(jpeg, missing / "clean.jpg")
    assert (missing / "clean.jpg").exists()


def test_remove_exif_makes_the_folder_for_a_tiff(tmp_path, missing):
    tiff = tmp_path / "scan.tif"
    PilImage.new("RGB", (8, 4)).save(tiff)
    remove_exif(tiff, missing / "scan.tif")
    assert (missing / "scan.tif").exists()


def test_search_makes_the_folder_for_its_output(tmp_path, missing, monkeypatch):
    reference = tmp_path / "distances.npz"
    reference.write_bytes(b"")
    monkeypatch.setattr(utils, "farthest_first", lambda *a, **k: ["x"])
    search(str(reference), output=str(missing / "ids.txt"))
    assert (missing / "ids.txt").read_text() == "x"


def test_collectra_file_save_makes_its_folder(jpeg, missing):
    folder = missing / "photo.arb"
    collectra_file = CollectraFile(
        collectra_file_path=folder,
        collectra_results_metadata=CollectraResultsMetadata(),
        data={"image": {"type": "collectra.Image", "data": "photo.jpg"}},
        assets={"photo.jpg": jpeg},
    )
    collectra_file.save()
    assert (folder / "photo.jpg").exists()
    assert (folder / "results.yaml").exists()


def test_image_crop_save_makes_the_folder(jpeg, missing):
    crop = ImageCrop(name="crop", data=jpeg, width_relative=0.5)
    crop.save(missing / "crop.jpg")
    assert (missing / "crop.jpg").exists()


def test_image_crop_extract_makes_the_folder(jpeg, missing):
    crop = ImageCrop(name="crop", data=jpeg, width_relative=0.5)
    crop.extract(missing / "crop")
    assert (missing / "crop.jpg").exists()
