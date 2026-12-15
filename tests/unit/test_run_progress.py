"""Each collection task shows its own file count and active task name."""

from pathlib import Path

import pytest
from rich.text import Text

from tests.unit.test_pipeline_stages import Describe, build, files  # noqa: F401


class FakeProgress:
    """Records what the pipeline asks the progress bar to do."""

    instances: list["FakeProgress"] = []

    def __init__(self, *columns, **kwargs):
        self.columns = columns
        self.descriptions: list[str] = []
        self.total = None
        self.advanced = 0
        self.entered = self.exited = False
        FakeProgress.instances.append(self)

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *exc):
        self.exited = True

    def add_task(self, description, total=None, **fields):
        self.descriptions.append(description)
        self.total = total
        return 0

    def update(self, task_id, **fields):
        if "description" in fields:
            self.descriptions.append(fields["description"])

    def advance(self, task_id, advance=1):
        self.advanced += advance


@pytest.fixture
def progress(monkeypatch):
    FakeProgress.instances = []
    monkeypatch.setattr("collectra.pipelines.base.Progress", FakeProgress)

    def no_inner_bars(*args, **kwargs):
        raise AssertionError("per-task bars must not appear inside the overall bar")

    monkeypatch.setattr("collectra.pipelines.base.track", no_inner_bars)
    return FakeProgress


def test_each_task_bar_counts_every_file(tmp_path, files, progress):
    build(tmp_path, batch_size=1).run(files=files)
    assert len(progress.instances) == 2
    for bar in progress.instances:
        assert bar.total == 3
        assert bar.advanced == 3
        assert bar.entered and bar.exited


def test_it_says_which_file_it_is_up_to(tmp_path, files, progress):
    build(tmp_path, batch_size=1).run(files=files)
    assert len(progress.instances) == 2
    for index, (task, bar) in enumerate(
        zip(("first", "second"), progress.instances), 1
    ):
        shown = [d for d in bar.descriptions if any(n in d for n in ("a.", "b.", "c."))]
        names = [next(n for n in ("a.", "b.", "c.") if n in d) for d in shown]
        assert names == ["a.", "b.", "c."]
        assert all(
            plain(d).startswith(f"Task {index} of 2 · {task}") for d in bar.descriptions
        )


def plain(description: str) -> str:
    return Text.from_markup(description).plain


def test_the_label_names_the_task_being_run(tmp_path, files, progress):
    build(tmp_path, batch_size=1).run("first", single=True, files=files)
    (bar,) = progress.instances
    assert all(plain(d).startswith("first") for d in bar.descriptions)


def test_the_label_is_bold(tmp_path, files, progress):
    build(tmp_path, batch_size=1).run("first", single=True, files=files)
    (bar,) = progress.instances
    spans = Text.from_markup(bar.descriptions[-1]).spans
    assert any(s.style == "bold" and (s.start, s.end) == (0, 5) for s in spans)


def test_a_batch_of_the_task_named_in_the_label_does_not_name_it_again(
    tmp_path, files, progress
):
    from collectra.pipelines.base import RunProgress

    pipeline = build(tmp_path, batch_size=2)
    pipeline._ensure_workflow_connected()
    second = pipeline.node_manager.resolve_node("second")
    bar = progress()
    pipeline._run_progress = RunProgress(bar, "second", 2, ["second"])
    pipeline._announce_batch([(files[0], [second]), (files[1], [second])])
    shown = plain(bar.descriptions[-1])
    assert shown == "second · Running batch of 2 inputs"


def test_a_batch_of_a_later_task_names_it(tmp_path, files, progress):
    build(tmp_path, batch_size=2).run(files=files)
    first, second = progress.instances
    later = [plain(d) for d in second.descriptions if "batch" in d]
    assert later and all(d.startswith("Task 2 of 2 · second ·") for d in later)
    assert all("second" not in d for d in first.descriptions)


def test_brackets_in_file_names_are_shown_as_typed(tmp_path, progress):
    from collectra.pipelines.base import RunProgress

    bar = progress()
    run = RunProgress(bar, "[x] task", 1)
    run.status("[draft] a.jpg")
    assert plain(bar.descriptions[-1]) == "[x] task · [draft] a.jpg"


def test_waiting_on_a_batch_is_visible(tmp_path, files, progress):
    build(tmp_path, batch_size=2).run(files=files)
    bar = progress.instances[-1]
    assert any("batch of 2 inputs" in d for d in bar.descriptions)
    assert any(
        "batch of 1 input" in d and "batch of 1 inputs" not in d
        for d in bar.descriptions
    )


def test_each_stage_counts_a_file_once(tmp_path, files, progress):
    build(tmp_path, batch_size=2, with_tail=True).run(files=files)
    assert len(progress.instances) == 3
    assert all(bar.advanced == 3 for bar in progress.instances)


def test_a_failing_file_still_counts_as_done(tmp_path, files, progress, monkeypatch):
    original = Describe.run

    def flaky(self, image):
        if Path(image.get_path()).stem == "b":
            raise RuntimeError("cannot describe")
        return original(self, image)

    from collectra.types.images import Image
    from collectra.types.texts import Text

    flaky.__annotations__ = {"image": Image, "return": Text}
    monkeypatch.setattr(Describe, "run", flaky)
    build(tmp_path, batch_size=1).run(files=files)
    assert all(bar.advanced == 3 for bar in progress.instances)


def test_a_single_file_keeps_the_plain_task_bar(tmp_path, files, monkeypatch):
    FakeProgress.instances = []
    monkeypatch.setattr("collectra.pipelines.base.Progress", FakeProgress)
    bars = []
    from collectra.pipelines import base

    real = base.track
    monkeypatch.setattr(
        base, "track", lambda *a, **k: bars.append(k["description"]) or real(*a, **k)
    )
    build(tmp_path, batch_size=1).run(files=files[:1])
    assert FakeProgress.instances == []
    assert bars == ["Running first", "Running second"]


def test_the_bar_is_closed_even_when_the_run_fails(
    tmp_path, files, progress, monkeypatch
):
    pipeline = build(tmp_path, batch_size=1)
    monkeypatch.setattr(
        pipeline,
        "_process_single_file",
        lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    pipeline._ensure_workflow_connected()
    with pytest.raises(KeyboardInterrupt):
        pipeline._process_files(
            pipeline._get_root_starting_nodes(),
            {
                "files": files,
                "single": False,
                "rerun": set(),
                "stop": lambda: False,
                "force": False,
                "output": None,
                "task_overrides": {},
                "usage": False,
                "render": False,
            },
        )
    (bar,) = progress.instances
    assert bar.exited


def test_collection_bar_shows_task_position_without_files_suffix(
    tmp_path, files, progress
):
    build(tmp_path, batch_size=2, with_tail=True).run(files=files)
    assert len(progress.instances) == 3
    for index, (name, bar) in enumerate(
        zip(("first", "second", "third"), progress.instances), 1
    ):
        assert all(
            plain(d).startswith(f"Task {index} of 3 · {name}") for d in bar.descriptions
        )
        assert not any("(files)" in d for d in bar.descriptions)
    assert any("batch of 2 inputs" in d for d in progress.instances[1].descriptions)


# --- lining the bars up -------------------------------------------------------


def test_task_numbers_are_right_aligned_when_there_are_ten_or_more(progress):
    from collectra.pipelines.base import RunProgress

    bar = progress()
    RunProgress(bar, "x", 1, task_index=2, task_total=15)
    assert plain(bar.descriptions[-1]) == "Task  2 of 15 · x"


def test_task_names_are_padded_so_the_page_names_line_up(tmp_path, files, progress):
    build(tmp_path, batch_size=1, with_tail=True).run(files=files)
    columns = set()
    for bar in progress.instances:
        for description in bar.descriptions:
            shown = plain(description)
            if "a.stg" in shown:
                columns.add(shown.index("a.stg"))
    assert len(columns) == 1  # "first", "second" and "third" all padded alike


def test_every_bar_starts_in_the_same_column(tmp_path, files, progress):
    from rich.progress import TextColumn

    build(tmp_path, batch_size=1, with_tail=True).run(files=files)
    widths = set()
    for bar in progress.instances:
        (text,) = [c for c in bar.columns if isinstance(c, TextColumn)]
        widths.add(text.get_table_column().min_width)
        longest = max(len(plain(d)) for d in bar.descriptions if "a.stg" in d)
        assert text.get_table_column().min_width >= longest
    assert len(widths) == 1
