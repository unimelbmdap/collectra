"""The YOLO tasks moved to collectra_yolo: their old names still work, and say what to install."""

from importlib.metadata import EntryPoint

import pytest
import yaml

import collectra
from collectra import registry
from collectra.pipelines.base import Pipeline
from collectra.utils import load_class_from_string

OLD_NAMES = {
    "collectra.ObjectDetectorYOLO": "collectra_yolo.ObjectDetectorYOLO",
    "collectra.ObjectDetectionYOLO": "collectra_yolo.ObjectDetectorYOLO",
    "collectra.ImageClassifierYOLO": "collectra_yolo.ImageClassifierYOLO",
    "collectra.ImageSegmenterYOLO": "collectra_yolo.ImageSegmenterYOLO",
    "collectra.ImageSegmentationYOLO": "collectra_yolo.ImageSegmenterYOLO",
}


class StandIn:
    """A stand-in for a class that collectra_yolo provides."""


@pytest.fixture
def installed(monkeypatch):
    """Register collectra_yolo's names, as installing the package does."""
    entries = [
        EntryPoint(new, f"{__name__}:StandIn", registry.TASK_GROUP)
        for new in sorted(set(OLD_NAMES.values()))
    ]
    real = registry._entry_points
    monkeypatch.setattr(
        registry,
        "_entry_points",
        lambda group: entries if group == registry.TASK_GROUP else real(group),
    )
    yield
    for old in OLD_NAMES:
        vars(collectra).pop(old.partition(".")[2], None)


@pytest.fixture
def missing(monkeypatch):
    """No package registers collectra_yolo's names."""
    real = registry._entry_points
    monkeypatch.setattr(
        registry,
        "_entry_points",
        lambda group: [] if group == registry.TASK_GROUP else real(group),
    )


def test_the_old_names_map_to_their_new_names():
    assert registry.MOVED_TASKS == OLD_NAMES


@pytest.mark.parametrize("old", OLD_NAMES)
def test_an_old_name_loads_the_class_from_collectra_yolo(installed, old):
    assert load_class_from_string(old) is StandIn


@pytest.mark.parametrize("old", OLD_NAMES)
def test_an_old_name_resolves_to_its_new_name(installed, old):
    assert registry.resolve_task(old) == OLD_NAMES[old]


@pytest.mark.parametrize("old", OLD_NAMES)
def test_an_old_name_without_collectra_yolo_says_what_to_install(missing, old):
    with pytest.raises(registry.TaskNotInstalled) as raised:
        load_class_from_string(old)
    message = str(raised.value)
    assert old in message and OLD_NAMES[old] in message
    assert "pip install" in message and "collectra_yolo" in message


def test_resolving_an_old_name_without_collectra_yolo_says_what_to_install(missing):
    with pytest.raises(registry.UnknownTask, match="pip install"):
        registry.resolve_task("collectra.ObjectDetectorYOLO")


def test_a_name_in_no_known_package_is_not_called_missing():
    assert registry.not_installed("collectra.NoSuchTask") is None
    assert registry.not_installed("elsewhere.Task") is None


def test_a_new_name_without_collectra_yolo_says_what_to_install():
    message = str(registry.not_installed("collectra_yolo.ObjectDetectorYOLO"))
    assert message.startswith("collectra_yolo.ObjectDetectorYOLO is in the")
    assert "pip install" in message


def pipeline_using(tmp_path, task_type):
    path = tmp_path / "pipeline.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "Test": {"type": "collectra.Pipeline", "ext": "test", "version": "1"},
                "detector": {
                    "type": task_type,
                    "model": "model.pt",
                    "input": "image",
                    "output": ["label"],
                },
            },
            sort_keys=False,
        )
    )
    return Pipeline.from_file(path)


@pytest.mark.parametrize(
    "task_type", ["collectra_yolo.ObjectDetectorYOLO", "collectra.ObjectDetectorYOLO"]
)
def test_a_pipeline_using_yolo_without_collectra_yolo_says_what_to_install(
    tmp_path, missing, task_type
):
    pipeline = pipeline_using(tmp_path, task_type)
    with pytest.raises(registry.TaskNotInstalled, match="pip install"):
        pipeline.connect()


def test_a_missing_module_inside_a_task_is_not_called_a_missing_package(
    tmp_path, monkeypatch
):
    def broken(path):
        if path.startswith("collectra_yolo."):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return load_class_from_string(path)

    monkeypatch.setattr("collectra.pipelines.base.load_class_from_string", broken)
    pipeline = pipeline_using(tmp_path, "collectra_yolo.ObjectDetectorYOLO")
    with pytest.raises(ModuleNotFoundError, match="torch"):
        pipeline.connect()
