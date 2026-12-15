"""Experiment tracking is explicitly enabled per training command."""

import importlib

import pytest

from collectra.cli import invoke


@pytest.mark.parametrize(
    "module_name,class_name",
    [
        ("image_classifier.torchvision", "ImageClassifierTorchvision"),
        ("image_classifier.huggingface", "ImageClassifierHuggingFace"),
        ("object_detection.detr", "ObjectDetectorDETR"),
        ("object_detection.rfdetr", "ObjectDetectorRFDETR"),
    ],
)
def test_training_cli_wandb_is_opt_in(module_name, class_name, monkeypatch):
    module = importlib.import_module(f"collectra.tasks.{module_name}")
    captured = []
    monkeypatch.setattr(
        module,
        "run_training_command",
        lambda *args, **kwargs: captured.append(kwargs["wandb"]),
    )
    task = getattr(module, class_name)("task")
    # Enabling one run must not enable the next one by default.
    for options in ([], ["--wandb"], [], ["--no-wandb"]):
        invoke(task, ["train", "data", *options])
    assert captured == [False, True, False, False]


def test_rfdetr_wandb_backend_defaults_off(tmp_path):
    from collectra import ObjectDetectorRFDETR

    task = ObjectDetectorRFDETR("detector")
    assert task._prepare_params(output_dir=tmp_path)["wandb"] is False
    assert task._prepare_params(output_dir=tmp_path, wandb=True)["wandb"] is True
