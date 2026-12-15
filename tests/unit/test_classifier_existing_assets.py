"""Classifier training can reuse a dataset that an earlier run exported."""

import pytest

from collectra import ImageClassifierTorchvision


def export(log, split, **counts):
    for name, count in counts.items():
        folder = log / split / name
        folder.mkdir(parents=True)
        for index in range(count):
            (folder / f"{index}.jpg").write_bytes(b"x")


def prepare(log, classes, **options):
    task = ImageClassifierTorchvision("classifier", model="resnet18")
    return task._prepare_assets(classes, log, "validation", "", **options)


def test_an_existing_export_is_reused_as_it_is(tmp_path, caplog):
    export(tmp_path, "train", Algae=2, Fungi=1)
    export(tmp_path, "val", Algae=1, Fungi=0)
    with caplog.at_level("INFO", logger="collectra"):
        found = prepare(tmp_path, ["Algae", "Fungi"], use_existing=True)
    assert found == (tmp_path / "train", tmp_path / "val")
    messages = [record.getMessage() for record in caplog.records]
    assert any("Reusing existing classifier assets" in text for text in messages)


def test_an_existing_export_without_training_images_for_a_class_is_rejected(tmp_path):
    export(tmp_path, "train", Algae=2)
    export(tmp_path, "val", Algae=1)
    with pytest.raises(ValueError, match="existing dataset: Fungi"):
        prepare(tmp_path, ["Algae", "Fungi"], use_existing=True)


def test_an_export_is_not_reused_unless_asked_for(tmp_path):
    export(tmp_path, "train", Algae=1)
    (tmp_path / "val").mkdir()
    with pytest.raises(ValueError, match="not empty"):
        prepare(tmp_path, ["Algae"])


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "a\\b"])
def test_a_class_name_must_be_usable_as_a_folder_name(tmp_path, name):
    with pytest.raises(ValueError, match="directory name"):
        prepare(tmp_path, [name])
