"""Collection runs finish a task across all pages before starting its successors."""

from pathlib import Path

from collectra import Pipeline
from tests.unit.test_pipeline_stages import (  # noqa: F401
    EVENTS,
    Describe,
    build,
    files,
    saved,
)


def test_every_page_finishes_upstream_before_any_downstream_work(tmp_path, files):
    build(tmp_path, batch_size=2, with_tail=True).run(files=files)
    descriptions = [
        i for i, event in enumerate(EVENTS) if event.startswith("describe:")
    ]
    shouts = [i for i, event in enumerate(EVENTS) if event.startswith("shout:")]
    counts = [i for i, event in enumerate(EVENTS) if event.startswith("count:")]
    assert max(descriptions) < min(shouts)
    assert max(shouts) < min(counts)
    assert [e for e in EVENTS if e.startswith("prefetch:")] == [
        "prefetch:2",
        "prefetch:1",
    ]


def test_task_order_is_used_even_without_batching(tmp_path, files):
    build(tmp_path, batch_size=1).run(files=files)
    assert EVENTS == [
        "describe:a",
        "describe:b",
        "describe:c",
        "shout:a",
        "shout:b",
        "shout:c",
    ]


def test_forced_upstream_failure_does_not_feed_old_output_to_downstream(
    tmp_path, files, monkeypatch
):
    p = build(tmp_path, batch_size=2)
    p.run(files=files)
    EVENTS.clear()
    original = Describe.run

    def fail_one(self, image):
        if Path(image.get_path()).stem == "b":
            raise RuntimeError("failed update")
        return original(self, image)

    # Preserve the task's type contract while replacing its implementation.
    fail_one.__annotations__ = original.__annotations__
    monkeypatch.setattr(Describe, "run", fail_one)
    p.run(files=files, force=True)
    assert "shout:b" not in EVENTS
    assert "shout:a" in EVENTS and "shout:c" in EVENTS
    assert saved(tmp_path / "input/b.stg", "shouted") == ["PAGE B"]


def test_intermediate_results_are_saved_before_next_task_starts(
    tmp_path, files, monkeypatch
):
    p = build(tmp_path, batch_size=2)
    original = p._prefetch_stage

    def prefetch(stage, options):
        for name in "abc":
            assert saved(tmp_path / "input" / f"{name}.stg", "described") == [
                f"page {name}"
            ]
        return original(stage, options)

    monkeypatch.setattr(p, "_prefetch_stage", prefetch)
    p.run(files=files)
    assert saved(tmp_path / "input/c.stg", "shouted") == ["PAGE C"]


def test_start_at_task_does_not_rerun_upstream_or_unrelated_branches(tmp_path, files):
    p = build(tmp_path, batch_size=1, with_tail=True)
    p.run(files=files)
    EVENTS.clear()
    p.run("second", files=files, force=True)
    assert EVENTS == ["shout:a", "shout:b", "shout:c", "count:a", "count:b", "count:c"]


def test_independent_branches_finish_before_their_join(tmp_path, files):
    from collectra.tasks.base import Task
    from collectra.types.texts import Text

    class Combine(Task):
        def run(self, first: Text, second: Text) -> Text:
            EVENTS.append("join:" + first().split()[-1])
            return Text(name=self.get_output_name(), data=first() + " / " + second())

    # A local class can be supplied by replacing its module's exported name.
    import sys

    module = sys.modules[__name__]
    module.Combine = Combine
    config = {
        "left": {
            "type": "tests.unit.test_pipeline_stages.Describe",
            "input": "page",
            "output": "left_text",
        },
        "right": {
            "type": "tests.unit.test_pipeline_stages.Describe",
            "input": "page",
            "output": "right_text",
        },
        "join": {
            "type": f"{__name__}.Combine",
            "input": ["left_text", "right_text"],
            "output": "combined",
        },
    }
    p = Pipeline("Branches", "stg", "1", path=tmp_path, **config)
    p.run(files=files)
    assert EVENTS[:6] == ["describe:a", "describe:b", "describe:c"] * 2
    assert EVENTS[6:] == ["join:a", "join:b", "join:c"]
    assert saved(tmp_path / "input/b.stg", "combined") == ["page b / page b"]


def test_stop_does_not_launch_later_batches_or_tasks(tmp_path, files):
    p = build(tmp_path, batch_size=2, with_tail=True)
    p.run(files=files, stop=lambda: "describe:a" in EVENTS)
    assert EVENTS == ["describe:a"]


def test_a_single_task_only_batches_that_task(tmp_path, files):
    p = build(tmp_path, batch_size=2, with_tail=True)
    p.run(files=files)
    EVENTS.clear()
    p.run("second", files=files, single=True, force=True)
    assert [e for e in EVENTS if e.startswith("prefetch")] == [
        "prefetch:2",
        "prefetch:1",
    ]
    assert [e for e in EVENTS if ":" in e and not e.startswith("prefetch")] == [
        "shout:a",
        "shout:b",
        "shout:c",
    ]


def test_unreadable_page_is_reported_done_without_blocking_other_pages(
    tmp_path, files, monkeypatch
):
    p = build(tmp_path)
    p._ensure_workflow_connected()
    original = p._setup_file

    def setup(nodes, path, options):
        if Path(path).stem == "b":
            raise OSError("unreadable input")
        return original(nodes, path, options)

    monkeypatch.setattr(p, "_setup_file", setup)
    done = []
    p.run(files=files, page_done=done.append)
    assert sorted(Path(path).stem for path in done) == ["a", "b", "c"]
    assert saved(tmp_path / "input/a.stg", "shouted") == ["PAGE A"]
    assert saved(tmp_path / "input/c.stg", "shouted") == ["PAGE C"]
