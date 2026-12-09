"""Each detector says in one short coloured line what it found in an image."""

import contextlib
import io
from types import SimpleNamespace

from collectra.tasks.object_detection.base import report_detections


def crop(name, confidence=None):
    return SimpleNamespace(name=name, confidence=confidence)


def image(name):
    return SimpleNamespace(get_path=lambda: f"/data/pages/{name}")


def test_it_names_the_file_and_counts_each_class(capsys):
    found = [crop("Palynomorph", 0.41), crop("Spore", 0.8), crop("Palynomorph", 0.93)]
    report_detections(image("slide_01.jpg"), found)
    printed = capsys.readouterr().out
    assert "✓" in printed
    assert "slide_01.jpg" in printed
    assert "2 Palynomorph" in printed and "1 Spore" in printed
    assert "0.41–0.93" in printed
    assert "Found" not in printed
    first, second = printed.splitlines()
    assert first == "✓ slide_01.jpg"
    assert second == "    2 Palynomorph, 1 Spore  · confidence 0.41–0.93"


def test_confidence_is_left_out_when_the_model_gives_none(capsys):
    report_detections(image("a.jpg"), [crop("label")])
    printed = capsys.readouterr().out
    assert "1 label" in printed and "confidence" not in printed


def test_an_image_with_nothing_found_is_flagged(capsys):
    report_detections(image("empty.jpg"), [])
    printed = capsys.readouterr().out
    assert printed.splitlines() == ["! empty.jpg", "    No objects found"]


def test_brackets_in_names_print_as_typed(capsys):
    report_detections(image("[draft] a.jpg"), [crop("[x]", 0.5)])
    printed = capsys.readouterr().out
    assert "[draft] a.jpg" in printed and "1 [x]" in printed


def test_it_is_hidden_when_stdout_is_redirected(capsys):
    hidden = io.StringIO()
    with contextlib.redirect_stdout(hidden):
        report_detections(image("a.jpg"), [crop("label", 0.5)])
    assert capsys.readouterr().out == ""
    assert "a.jpg" in hidden.getvalue()


class LiveProxy(io.StringIO):
    """Stands in for the stdout a live progress bar puts in place: rich's own
    Console would follow ``rich_proxied_file`` past it, under the bar."""

    def __init__(self):
        super().__init__()
        self.rich_proxied_file = io.StringIO()


def test_it_prints_above_a_live_progress_bar(monkeypatch):
    proxy = LiveProxy()
    monkeypatch.setattr("sys.stdout", proxy)
    report_detections(image("a.jpg"), [crop("label", 0.5)])
    assert "a.jpg" in proxy.getvalue()
    assert proxy.rich_proxied_file.getvalue() == ""


def test_it_ends_with_a_newline_above_a_real_bar():
    from rich.console import Console
    from rich.progress import Progress

    terminal = io.StringIO()
    console = Console(file=terminal, force_terminal=True, width=60)
    with Progress(console=console) as bar:
        bar.add_task("detector", total=2)
        report_detections(image("a.jpg"), [crop("label", 0.5)])
    shown = terminal.getvalue()
    assert "a.jpg" in shown
    # The summary is a line of its own, never glued to the end of the bar.
    assert not any(
        "detector" in line and "a.jpg" in line for line in shown.splitlines()
    )
