"""Running one page's planned tasks, with stop and failure handling."""

import shutil
from pathlib import Path

import pytest
import yaml

from collectra import Pipeline
from collectra.pipelines.run_plan import RunReport, TaskOutcome
from collectra.tasks.base import Task
from collectra.types.images import Image
from collectra.types.texts import Text

THIS = "tests.unit.test_run_page"
RAN: list[str] = []
STALE = "kept previous output, which may be out of date (upstream ocr ran)"


def saved_text(task: Task, data: str) -> Text:
    """A text written to its own file in the results folder, like real tasks do."""
    text = Text(name=task.get_output_name(), data=data)
    text._file_extension = "txt"
    return text


class Detect(Task):
    def run(self, image: Image) -> Text:
        RAN.append("detect")
        return saved_text(self, f"boxes {len(RAN)}")


class Ocr(Task):
    def run(self, image: Image) -> Text:
        RAN.append("ocr")
        return saved_text(self, f"words {len(RAN)}")


class Classify(Task):
    def run(self, text: Text) -> Text:
        RAN.append("classify")
        return saved_text(self, f"label of {text()} {len(RAN)}")


def build(tmp_path):
    return Pipeline(
        "Page",
        "pge",
        "0.1.0",
        path=str(tmp_path),
        detect={"type": f"{THIS}.Detect", "input": ["page"], "output": ["boxes"]},
        ocr={"type": f"{THIS}.Ocr", "input": ["page"], "output": ["words"]},
        classify={
            "type": f"{THIS}.Classify",
            "input": ["words"],
            "output": ["label"],
        },
    )


@pytest.fixture
def folder(tmp_path, raw_img_path):
    """A page that every task has already run on once."""
    RAN.clear()
    source = tmp_path / "input"
    source.mkdir()
    shutil.copy(raw_img_path, source / "a.jpg")
    build(tmp_path).run(files=[str(source / "a.jpg")])
    RAN.clear()
    return source / "a.pge"


def drop(folder: Path, *names: str) -> None:
    """Remove outputs from a page, as if those tasks had never run."""
    path = folder / "results.yaml"
    data = yaml.safe_load(path.read_text())
    for name in names:
        entry = data.pop(name)
        (folder / entry["path"]).unlink()
    path.write_text(yaml.safe_dump(data))


def saved(folder: Path, name: str) -> str:
    data = yaml.safe_load((folder / "results.yaml").read_text())
    return (folder / data[name]["path"]).read_text()


def statuses(report: RunReport) -> dict[str, str]:
    return {outcome.name: outcome.status for outcome in report.outcomes}


def outcome(report: RunReport, name: str) -> TaskOutcome:
    return next(item for item in report.outcomes if item.name == name)


def run_page(tmp_path, folder, should_stop=None):
    pipeline = build(tmp_path)
    plan = pipeline.plan_page_run(folder)
    if should_stop is None:
        return pipeline.run_page(folder, plan)
    return pipeline.run_page(folder, plan, should_stop)


def test_skips_tasks_with_output_and_runs_missing(tmp_path, folder):
    boxes = (folder / "boxes" / "boxes.txt").read_bytes()
    words = (folder / "words" / "words.txt").read_bytes()
    drop(folder, "label")
    report = run_page(tmp_path, folder)
    assert RAN == ["classify"]
    assert (folder / "boxes" / "boxes.txt").read_bytes() == boxes
    assert (folder / "words" / "words.txt").read_bytes() == words
    assert saved(folder, "label").startswith("label of words")
    assert statuses(report) == {
        "detect": "skipped",
        "ocr": "skipped",
        "classify": "ran",
    }
    assert [item.name for item in report.outcomes] == ["detect", "ocr", "classify"]
    assert report.failed == []


def test_downstream_reruns_and_replaces_output(tmp_path, folder):
    old = saved(folder, "label")
    drop(folder, "words")
    report = run_page(tmp_path, folder)
    assert RAN == ["ocr", "classify"]
    assert saved(folder, "label") != old
    assert saved(folder, "label") == "label of words 1 2"
    rerun = outcome(report, "classify")
    assert rerun.status == "re-ran"
    assert "upstream ocr ran" in rerun.detail
    assert "replaced existing output" in rerun.detail
    assert outcome(report, "detect").status == "skipped"


def test_all_missing_runs_everything(tmp_path, folder):
    drop(folder, "boxes", "words", "label")
    report = run_page(tmp_path, folder)
    assert sorted(RAN) == ["classify", "detect", "ocr"]
    assert set(statuses(report).values()) == {"ran"}
    assert saved(folder, "boxes").startswith("boxes")


def test_failed_task_leaves_no_partial_output(tmp_path, folder, monkeypatch):
    drop(folder, "boxes", "words")

    def broken(self, image):
        RAN.append("ocr")
        partial = self.context.file_path / "words"
        partial.mkdir(exist_ok=True)
        (partial / "words.txt").write_text("half")
        raise RuntimeError("model is not installed")

    monkeypatch.setattr(Ocr, "run", broken)
    pipeline = build(tmp_path)
    report = pipeline.run_page(folder, pipeline.plan_page_run(folder))
    failed = outcome(report, "ocr")
    assert failed.status == "failed"
    assert "model is not installed" in failed.detail
    assert report.failed == [failed]
    assert outcome(report, "detect").status == "ran"
    assert outcome(report, "classify").status == "cancelled"
    # Its input was never replaced, so its old output is not out of date.
    assert "out of date" not in outcome(report, "classify").detail
    assert "words" not in yaml.safe_load((folder / "results.yaml").read_text())
    node = pipeline.node_manager.resolve_node("ocr")
    assert not pipeline._has_output(node)

    monkeypatch.undo()
    RAN.clear()
    again = build(tmp_path)
    plan = again.plan_page_run(folder)
    assert [task.name for task in plan.tasks if task.action == "run"] == ["ocr"]
    report = again.run_page(folder, plan)
    assert outcome(report, "ocr").status == "ran"
    assert RAN == ["ocr", "classify"]
    assert saved(folder, "words") == "words 1"


def test_failed_rerun_keeps_the_output_it_was_to_replace(tmp_path, folder, monkeypatch):
    old = saved(folder, "label")
    drop(folder, "words")

    def broken(self, text: Text) -> Text:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(Classify, "run", broken)
    report = run_page(tmp_path, folder)
    failed = outcome(report, "classify")
    assert failed.status == "failed"
    assert "out of memory" in failed.detail
    assert STALE in failed.detail
    assert saved(folder, "label") == old


def test_stopped_rerun_says_its_kept_output_may_be_out_of_date(tmp_path, folder):
    old = saved(folder, "label")
    drop(folder, "words")
    report = run_page(tmp_path, folder, should_stop=lambda: "ocr" in RAN)
    assert RAN == ["ocr"]
    cancelled = outcome(report, "classify")
    assert cancelled.status == "cancelled"
    assert STALE in cancelled.detail
    assert saved(folder, "label") == old


def fail_saving(monkeypatch, node_name):
    real = Pipeline.save_run

    def save_run(self, key, value, artefact_node=None):
        if artefact_node is not None and artefact_node.name == node_name:
            raise OSError("disk full")
        return real(self, key, value, artefact_node)

    monkeypatch.setattr(Pipeline, "save_run", save_run)


def test_a_task_whose_output_cannot_be_saved_failed(tmp_path, folder, monkeypatch):
    drop(folder, "boxes", "words", "label")
    fail_saving(monkeypatch, "words")
    report = run_page(tmp_path, folder)
    failed = outcome(report, "ocr")
    assert failed.status == "failed"
    assert "OSError: disk full" in failed.detail
    assert outcome(report, "classify").status != "ran"
    assert failed in report.failed


def test_a_rerun_whose_output_cannot_be_saved_keeps_the_old_output(
    tmp_path, folder, monkeypatch
):
    old = saved(folder, "label")
    drop(folder, "words")
    fail_saving(monkeypatch, "label")
    report = run_page(tmp_path, folder)
    failed = outcome(report, "classify")
    assert failed.status == "failed"
    assert "disk full" in failed.detail
    assert STALE in failed.detail
    assert saved(folder, "label") == old


def test_a_page_that_cannot_be_set_up_fails_every_task(tmp_path, folder, monkeypatch):
    drop(folder, "label")
    pipeline = build(tmp_path)
    plan = pipeline.plan_page_run(folder)

    def broken(self, *args, **kwargs):
        raise RuntimeError("cannot read the page")

    monkeypatch.setattr(Pipeline, "_setup_file", broken)
    report = pipeline.run_page(folder, plan)
    assert RAN == []
    assert {item.status for item in report.outcomes} == {"failed"}
    assert all("cannot read the page" in item.detail for item in report.outcomes)


def test_a_workflow_error_fails_every_task(tmp_path, folder, monkeypatch):
    pipeline = build(tmp_path)
    plan = pipeline.plan_page_run(folder)

    def broken(self, task_name):
        raise TypeError("no such task")

    monkeypatch.setattr(Pipeline, "_get_starting_nodes", broken)
    report = pipeline.run_page(folder, plan)
    assert {item.status for item in report.outcomes} == {"failed"}
    assert all("no such task" in item.detail for item in report.outcomes)


def test_cli_run_still_logs_and_swallows_a_save_error(
    tmp_path, folder, monkeypatch, caplog
):
    drop(folder, "label")
    fail_saving(monkeypatch, "label")
    with caplog.at_level("ERROR", logger="collectra"):
        build(tmp_path).run(files=[str(folder)])
    assert any("Error processing file" in r.getMessage() for r in caplog.records)


def test_rerun_that_produces_nothing_keeps_existing_output(
    tmp_path, folder, monkeypatch
):
    old = saved(folder, "label")
    drop(folder, "words")

    def nothing(self, text: Text) -> Text:
        return None

    monkeypatch.setattr(Classify, "run", nothing)
    report = run_page(tmp_path, folder)
    rerun = outcome(report, "classify")
    assert rerun.status == "re-ran"
    assert "kept existing output" in rerun.detail
    assert "upstream ocr ran" in rerun.detail
    assert saved(folder, "label") == old


def test_stop_between_tasks(tmp_path, folder):
    drop(folder, "boxes", "words", "label")
    report = run_page(tmp_path, folder, should_stop=lambda: len(RAN) >= 1)
    assert len(RAN) == 1
    first = RAN[0]
    assert outcome(report, first).status == "ran"
    others = [item for item in report.outcomes if item.name != first]
    assert {item.status for item in others} == {"cancelled"}
    assert saved(folder, "boxes" if first == "detect" else "words")


def test_a_missing_image_copy_is_reported(tmp_path, folder):
    pipeline = build(tmp_path)
    plan = pipeline.plan_page_run(folder)
    (folder / "a.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="a.jpg"):
        pipeline.run_page(folder, plan)
    assert RAN == []


def test_cli_run_unchanged(tmp_path, folder, caplog):
    with caplog.at_level("WARNING", logger="collectra"):
        build(tmp_path).run(files=[str(folder)])
    assert RAN == []
    messages = [r.getMessage() for r in caplog.records]
    assert messages == [
        "Kept the existing output of detect, ocr and classify (1 page each). "
        "Use --force to run them again."
    ]


def test_kept_output_is_one_warning_for_the_whole_run(tmp_path, folder, caplog):
    other = folder.parent / "b.pge"
    shutil.copytree(folder, other)
    drop(other, "label")  # classify runs on b, and is kept on a
    with caplog.at_level("WARNING", logger="collectra"):
        build(tmp_path).run(files=[str(folder), str(other)])
    assert RAN == ["classify"]
    messages = [r.getMessage() for r in caplog.records]
    assert messages == [
        "Kept the existing output of detect (2 pages), ocr (2 pages) and "
        "classify (1 page). Use --force to run them again."
    ]


def test_one_kept_task_is_named_alone(tmp_path, folder, caplog):
    drop(folder, "boxes", "label")
    with caplog.at_level("WARNING", logger="collectra"):
        build(tmp_path).run(files=[str(folder)])
    messages = [r.getMessage() for r in caplog.records]
    assert messages == [
        "Kept the existing output of ocr (1 page). Use --force to run it again."
    ]


def test_each_kept_task_is_still_logged_for_debugging(tmp_path, folder, caplog):
    with caplog.at_level("DEBUG", logger="collectra"):
        build(tmp_path).run(files=[str(folder)])
    debug = [r.getMessage() for r in caplog.records if r.levelname == "DEBUG"]
    assert any("Kept the existing output of 'ocr' for a.pge" in m for m in debug)


def test_run_options_default_to_no_rerun_and_no_stop(tmp_path):
    options = build(tmp_path)._extract_run_options({"files": []})
    assert options["rerun"] == set()
    assert options["stop"]() is False
    assert options["task_overrides"] == {}


def test_rerun_and_stop_are_not_task_overrides(tmp_path):
    options = build(tmp_path)._extract_run_options(
        {"rerun": {"ocr"}, "stop": lambda: True, "temperature": 0}
    )
    assert options["rerun"] == {"ocr"}
    assert options["task_overrides"] == {"temperature": 0}


def test_report_lists_only_failures_as_failed():
    report = RunReport(
        [TaskOutcome("a", "ran", ""), TaskOutcome("b", "failed", "Boom: x")]
    )
    assert report.failed == [TaskOutcome("b", "failed", "Boom: x")]


def test_cli_force_with_a_failed_save_behaves_as_it_always_has(
    tmp_path, folder, monkeypatch
):
    """Pinned: ``--force`` drops the old output before saving the new one."""
    old = saved(folder, "label")
    path = yaml.safe_load((folder / "results.yaml").read_text())["label"]["path"]
    fail_saving(monkeypatch, "label")
    RAN.append("earlier")  # so the forced run writes different text
    build(tmp_path).run(files=[str(folder)], force=True)
    data = yaml.safe_load((folder / "results.yaml").read_text())
    assert data["label"]["path"] == path
    assert (folder / path).read_text() != old
    assert (folder / path).read_text().startswith("label of words")


def test_a_page_whose_original_image_is_gone_runs_from_its_copy(tmp_path, folder):
    (folder.parent / "a.jpg").unlink()
    assert (folder / "a.jpg").exists()
    drop(folder, "words", "label")
    pipeline = build(tmp_path)
    plan = pipeline.plan_page_run(folder)
    assert plan.to_run == ["ocr", "classify"]
    report = pipeline.run_page(folder, plan)
    assert statuses(report) == {"detect": "skipped", "ocr": "ran", "classify": "ran"}
    assert RAN == ["ocr", "classify"]
    assert saved(folder, "words") == "words 1"
    # The results still record the image as they did.
    data = yaml.safe_load((folder / "results.yaml").read_text())
    assert data["page"]["data"] == str(folder.parent / "a.jpg")


def test_a_page_image_that_cannot_be_read_fails_its_tasks(tmp_path, folder):
    (folder.parent / "a.jpg").unlink()
    drop(folder, "words")
    pipeline = build(tmp_path)
    plan = pipeline.plan_page_run(folder)
    (folder / "a.jpg").write_bytes(b"not an image")
    report = pipeline.run_page(folder, plan)
    assert RAN == []
    ocr = outcome(report, "ocr")
    assert ocr.status == "failed"
    assert "The page image a.jpg could not be read" in ocr.detail
    assert outcome(report, "classify").status == "failed"


def test_the_cli_does_not_read_the_copy_when_the_original_is_gone(
    tmp_path, folder, caplog
):
    (folder.parent / "a.jpg").unlink()
    drop(folder, "words")
    with caplog.at_level("ERROR", logger="collectra"):
        build(tmp_path).run(files=[str(folder)])
    assert RAN == []
    assert build(tmp_path)._extract_run_options({})["page_copy"] is False


def test_a_page_image_given_only_by_name_that_is_gone_fails_its_tasks(tmp_path, folder):
    (folder.parent / "a.jpg").unlink()
    drop(folder, "words")
    pipeline = build(tmp_path)
    plan = pipeline.plan_page_run(folder)
    path = folder / "results.yaml"
    data = yaml.safe_load(path.read_text())
    data["page"] = "elsewhere.jpg"
    path.write_text(yaml.safe_dump(data))
    report = pipeline.run_page(folder, plan)
    assert RAN == []
    assert "The page image of a.pge could not be read" in outcome(report, "ocr").detail


def test_a_task_with_nothing_to_read_is_not_a_warning(
    tmp_path, raw_img_path, monkeypatch, caplog
):
    # A detector that finds no stamps leaves its reader nothing to read: that is
    # normal, so it is logged for debugging only, not warned about per page.
    RAN.clear()
    monkeypatch.setattr(Ocr, "run", lambda self, image: None)
    source = tmp_path / "input"
    source.mkdir()
    shutil.copy(raw_img_path, source / "a.jpg")
    with caplog.at_level("DEBUG", logger="collectra"):
        build(tmp_path).run(files=[str(source / "a.jpg")])
    assert "classify" not in RAN
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert not [m for m in warnings if "classify" in m]
    debug = [r.getMessage() for r in caplog.records if r.levelname == "DEBUG"]
    assert any("classify" in m and "nothing to read" in m for m in debug)
