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
    assert printed.count("\n") == 1


def test_confidence_is_left_out_when_the_model_gives_none(capsys):
    report_detections(image("a.jpg"), [crop("label")])
    printed = capsys.readouterr().out
    assert "1 label" in printed and "confidence" not in printed


def test_an_image_with_nothing_found_is_flagged(capsys):
    report_detections(image("empty.jpg"), [])
    printed = capsys.readouterr().out
    assert "!" in printed and "empty.jpg" in printed and "no objects" in printed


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
