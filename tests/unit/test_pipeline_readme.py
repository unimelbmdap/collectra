from pathlib import Path
import shutil

import pytest

from collectra.cli import invoke
from collectra.pipelines.base import Pipeline


@pytest.fixture
def pipeline(tmp_path):
    (tmp_path / "pipeline.yaml").write_text("""Demo:
  type: collectra.Pipeline
  ext: demo
  version: '1.2'
  description: Read specimen labels.
reader:
  type: collectra.ConcatenateText
  description: Combine the label text.
  input: label
  output: transcription
""")
    return Pipeline.from_file(tmp_path)


def test_readme_command_generates_rst_and_dag(pipeline, tmp_path):
    if not shutil.which("dot"):
        pytest.skip("Graphviz needed")
    dest = tmp_path / "docs" / "README.rst"
    invoke(pipeline, ["readme", str(dest)], name="demo")
    text = dest.read_text()
    assert "Read specimen labels." in text
    assert "Combine the label text." in text
    assert "demo run" in text
    assert "transcription" in text
    assert ".. image:: README-dag.png" in text
    assert dest.with_name("README-dag.png").read_bytes().startswith(b"\x89PNG")
    assert '"label" -> "reader"' in dest.with_name("README-dag.dot").read_text()


def test_regeneration_preserves_manual_sections_and_surrounding_text(
    pipeline, tmp_path
):
    from collectra.pipelines.readme import merge_sections

    existing = """My preface.

.. collectra:manual-begin overview

My custom overview.

.. collectra:manual-end overview

.. collectra:generated-begin tasks

Old tasks.

.. collectra:generated-end tasks

My footer.
"""
    text = merge_sections(
        existing, {"overview": "New overview.", "tasks": "New tasks."}
    )
    assert "My custom overview." in text and "New overview." not in text
    assert "New tasks." in text and "Old tasks." not in text
    assert text.startswith("My preface.") and text.endswith("My footer.\n")
    assert merge_sections(text, {"overview": "Other.", "tasks": "New tasks."}) == text


@pytest.mark.parametrize(
    "text",
    [
        ".. collectra:manual-begin overview\nUnclosed",
        ".. collectra:generated-end tasks\n",
        ".. collectra:manual-begin x\n.. collectra:manual-end y\n",
    ],
)
def test_invalid_tags_are_refused(text):
    from collectra.pipelines.readme import merge_sections

    with pytest.raises(ValueError, match="tag"):
        merge_sections(text, {"overview": "New"})


def test_failed_render_preserves_existing_readme(pipeline, tmp_path, monkeypatch):
    from collectra.pipelines.definition import PipelineDefinition

    def fail(self):
        raise RuntimeError("dot missing")

    monkeypatch.setattr(PipelineDefinition, "draw", fail)
    dest = tmp_path / "README.rst"
    dest.write_text("My existing README.\n")
    with pytest.raises(RuntimeError, match="Graphviz"):
        pipeline.cli_readme(dest)
    assert dest.read_text() == "My existing README.\n"
    assert not dest.with_name("README-dag.png").exists()
