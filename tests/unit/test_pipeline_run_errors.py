"""What went wrong in a pipeline's latest run, by file."""

from PIL import Image as PILImage

from collectra.pipelines.base import Pipeline


def pipeline(tmp_path, task: str) -> Pipeline:
    (tmp_path / "pipeline").mkdir()
    return Pipeline(
        "Measure",
        "measure",
        "1.0",
        path=str(tmp_path / "pipeline"),
        measurer={
            "type": f"tests.unit.builder_plugin.{task}",
            "input": "photo",
            "output": "size",
        },
    )


def sample(tmp_path):
    path = tmp_path / "sheet.jpg"
    PILImage.new("RGB", (40, 30), "white").save(path)
    return str(path)


def test_a_run_without_errors_has_none(tmp_path):
    measure = pipeline(tmp_path, "MeasureImage")
    measure.run("", files=[sample(tmp_path)], output=str(tmp_path / "out"))
    assert measure.run_errors == []


def test_a_task_s_error_is_reported_with_its_file(tmp_path):
    measure = pipeline(tmp_path, "FailToMeasure")
    path = sample(tmp_path)
    measure.run("", files=[path], output=str(tmp_path / "out"))
    assert measure.run_errors == [
        {
            "task": "measurer",
            "file": "sheet.measure",
            "error": "RuntimeError: the ruler is missing",
        }
    ]


def test_a_file_that_fails_is_reported(tmp_path, monkeypatch):
    measure = pipeline(tmp_path, "MeasureImage")

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(measure, "_process_single_file", broken)
    path = sample(tmp_path)
    measure.run("", files=[path], output=str(tmp_path / "out"))
    assert measure.run_errors == [
        {"task": "", "file": path, "error": "OSError: disk full"}
    ]
