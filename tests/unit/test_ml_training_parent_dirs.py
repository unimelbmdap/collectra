"""Training results and class names are written even when their folder is missing."""

from pathlib import Path
from types import SimpleNamespace

import yaml

from collectra.pipelines.base import Pipeline
from collectra.tasks.base import Task
from collectra.tasks.machine_learning.class_names import write_class_names
from collectra.tasks.machine_learning.training import save_training_result


def test_class_names_written_into_missing_folder(tmp_path: Path):
    path = tmp_path / "missing" / "nested" / "classes.yaml"
    write_class_names(path, ["a", "b"])
    assert yaml.safe_load(path.read_text()) == {"classes": ["a", "b"]}


def test_best_model_copied_into_missing_folder(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    weights = tmp_path / "run" / "weights"
    weights.mkdir(parents=True)
    (weights / "best.pt").write_bytes(b"fake-pt")
    name = "missing/nested/detector"
    task = Task(name=name, model="")
    task.pipeline = Pipeline("parents", "scr", "1", **{name: {"model": ""}})
    results = SimpleNamespace(save_dir=tmp_path / "run", results_dict={})

    save_training_result(task, results, log="20260101_120000")

    assert (tmp_path / "missing" / "nested" / "detector-20260101_120000.pt").exists()
