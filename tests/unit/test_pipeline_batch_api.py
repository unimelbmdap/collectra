"""``--batch`` sends the LLM tasks' prompts through their providers' batch APIs.

It is a run option: it reaches tasks through their context, and a task that
can use a batch API is given all of a run's files at once.
"""

import pytest

from collectra import Pipeline
from collectra.cli import invoke
from collectra.tasks.base import Task
from tests.unit.test_pipeline_stages import (  # noqa: F401  (files is a fixture)
    EVENTS,
    MODULE,
    Shout,
    saved,
    files,
)

SEEN: list[bool] = []


class BatchShout(Shout):
    """Batchable like ``Shout``, and like an LLM task takes every file in batch mode."""

    def files_per_batch(self, batch_api: bool = False) -> int:
        return 100 if batch_api else self.batch_size

    def prefetch(self, entries):
        SEEN.append(self.context.batch_api)
        super().prefetch(entries)


def build(tmp_path, batch_size=1):
    config = {
        "first": {
            "type": f"{MODULE}.Describe",
            "input": ["page"],
            "output": ["described"],
        },
        "second": {
            "type": f"{__name__}.BatchShout",
            "input": ["described"],
            "output": ["shouted"],
            "batch_size": batch_size,
        },
    }
    return Pipeline("Staged", "stg", "0.1.0", path=str(tmp_path), **config)


def test_files_per_batch_defaults_to_the_batch_size():
    assert Task("t").files_per_batch() == 1
    assert Task("t", batch_size=3).files_per_batch(batch_api=True) == 3


def test_without_batch_a_task_of_batch_size_one_is_not_prefetched(tmp_path, files):
    SEEN.clear()
    build(tmp_path).run(files=files)
    assert not [e for e in EVENTS if e.startswith("prefetch")]
    assert SEEN == []


def test_batch_prefetches_every_file_at_once(tmp_path, files):
    SEEN.clear()
    build(tmp_path).run(files=files, batch=True)
    assert [e for e in EVENTS if e.startswith("prefetch")] == ["prefetch:3"]
    assert SEEN == [True]
    for name in "abc":
        folder = tmp_path / "input" / f"{name}.stg"
        assert saved(folder, "shouted") == [f"PAGE {name.upper()}"]


def test_batch_is_not_left_on_for_the_next_run(tmp_path, files):
    SEEN.clear()
    pipeline = build(tmp_path, batch_size=3)
    pipeline.run(files=files, batch=True)
    pipeline.run(files=files, force=True)
    assert SEEN == [True, False]


def test_batch_is_a_run_option_not_a_task_override(tmp_path, files, monkeypatch):
    seen = []
    monkeypatch.setattr(
        Pipeline,
        "_apply_task_run_overrides",
        lambda self, task, overrides: seen.append(dict(overrides)),
    )
    build(tmp_path).run(files=files, batch=True)
    assert seen and all("batch" not in overrides for overrides in seen)


def test_cli_run_passes_batch_to_the_pipeline(tmp_path, monkeypatch):
    pipeline = build(tmp_path)
    calls = []
    monkeypatch.setattr(pipeline, "run", lambda *args, **kwargs: calls.append(kwargs))
    folder = tmp_path / "x.stg"
    folder.mkdir()
    (folder / "results.yaml").write_text("{}")
    pipeline.cli_run([str(folder)])
    pipeline.cli_run([str(folder)], batch=True)
    assert [call["batch"] for call in calls] == [False, True]


def test_other_tasks_run_commands_have_no_batch_flag(capsys):
    with pytest.raises(SystemExit):
        invoke(Task("t"), ["run", "--help"], name="task")
    assert "--no-batch" not in capsys.readouterr().out


def test_the_pipeline_run_command_has_a_batch_flag(tmp_path, capsys):
    with pytest.raises(SystemExit):
        invoke(build(tmp_path), ["run", "--help"])
    assert "--no-batch" in capsys.readouterr().out


def test_a_task_outside_a_pipeline_cannot_be_run_from_the_command_line():
    with pytest.raises(RuntimeError, match="not attached to a pipeline"):
        Task("t").cli_run(["x.stg"])
