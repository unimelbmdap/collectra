"""Segmentation training writes into directories that may not exist yet."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml
from PIL import Image as PILImage

from collectra import (
    Image,
    ImageSegmentation,
    ImageSegmenterRFDETR,
    ImageSegmenterSam3,
    ImageSegmenterYOLO,
)
from collectra.tasks.image_segmentation import rfdetr, sam3, sam3_training, yolo
from collectra.tasks.image_segmentation.data import SegmentationSample, export_dataset


@pytest.fixture
def sample(tmp_path):
    path = tmp_path / "page.png"
    PILImage.new("RGB", (12, 8), "white").save(path)
    image = Image(name="page", id="page", data=path)
    pixels = np.zeros((8, 12), dtype="uint8")
    pixels[1:6, 2:10] = 1
    mask = tmp_path / "mask.png"
    PILImage.fromarray(pixels).save(mask)
    instance = ImageSegmentation(
        name="text_region", data=path, mask=mask, parents=[image.id]
    )
    return SegmentationSample(image, [instance])


@pytest.fixture
def missing(tmp_path):
    return tmp_path / "missing" / "nested"


def pipeline(path):
    return SimpleNamespace(
        name="mypipeline", path=path, data={"segment": {}}, save=Mock()
    )


def test_yolo_training_copies_its_checkpoint_into_a_missing_pipeline_folder(
    sample, tmp_path, missing, monkeypatch
):
    task = ImageSegmenterYOLO("segment", output="text_region", device="cpu")
    task.pipeline = pipeline(missing)
    output = tmp_path / "output"
    export_dataset([sample], output / "dataset", prompts={"text_region": "text"})

    def run(command, **kwargs):
        (output / "weights").mkdir()
        (output / "weights/best.pt").write_bytes(b"best weights")

    monkeypatch.setattr(yolo.subprocess, "run", run)
    destination = task.train([], output=output, reuse_data=True)
    assert destination.parent == missing
    assert destination.read_bytes() == b"best weights"


def test_rfdetr_training_copies_its_checkpoint_into_a_missing_pipeline_folder(
    sample, tmp_path, missing, monkeypatch
):
    task = ImageSegmenterRFDETR("segment", output="text_region")
    task.pipeline = pipeline(missing)
    monkeypatch.setattr(task, "_samples", Mock(return_value=[sample]))

    def run(command, **kwargs):
        config = json.loads(Path(command[-1]).read_text())
        (Path(config["params"]["output_dir"]) / "best.pt").write_bytes(b"best")

    monkeypatch.setattr(rfdetr.subprocess, "run", run)
    destination = task.train([str(tmp_path)], output=tmp_path / "run")
    assert destination.parent == missing
    assert destination.read_bytes() == b"best"


def test_sam3_training_copies_its_checkpoint_into_a_missing_pipeline_folder(
    sample, tmp_path, missing, monkeypatch
):
    task = ImageSegmenterSam3("segment", model="initial.pt")
    task.pipeline = pipeline(missing)
    output = tmp_path / "run"
    export_dataset([sample], output / "dataset")
    checkpoint = tmp_path / "trained.pt"
    checkpoint.write_bytes(b"sam weights")
    monkeypatch.setattr(task, "_run_trainer", Mock(return_value=checkpoint))
    destination = task.train([], output=output, reuse_data=True)
    assert destination.parent == missing
    assert destination.read_bytes() == b"sam weights"


def test_sam3_trainer_writes_its_configuration_into_a_missing_output(
    tmp_path, missing, monkeypatch
):
    task = ImageSegmenterSam3("segment", model="initial.pt")
    monkeypatch.setattr(task, "_checkpoint", lambda: tmp_path / "initial.pt")
    monkeypatch.setattr(
        sam3_training, "training_config", lambda *args, **kwargs: {"epochs": 1}
    )

    def run(command, **kwargs):
        assert yaml.safe_load(Path(command[-1]).read_text()) == {"epochs": 1}
        checkpoint = missing / "training/checkpoints/best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"weights")

    monkeypatch.setattr(sam3.subprocess, "run", run)
    checkpoint = task._run_trainer(
        tmp_path / "dataset",
        missing,
        masks=True,
        epochs=1,
        batch=1,
        num_gpus=1,
        wandb=False,
        project="project",
        started=0.0,
    )
    assert (missing / "sam3-training.yaml").is_file()
    assert checkpoint.read_bytes() == b"weights"
