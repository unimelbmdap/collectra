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


def test_readme_command_writes_only_the_readme(pipeline, tmp_path, monkeypatch):
    import graphviz

    monkeypatch.setattr(
        graphviz.Source,
        "pipe",
        lambda *a, **kw: pytest.fail("README must not render a DAG"),
    )
    dest = tmp_path / "guide" / "README.rst"
    invoke(pipeline, ["readme", str(dest)], name="demo")
    text = dest.read_text()
    assert "Read specimen labels." in text
    assert "demo run" in text and "transcription" in text
    assert "technical task reference" not in text
    assert "Pipeline stages" not in text
    assert list(dest.parent.iterdir()) == [dest]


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


def test_regeneration_removes_old_generated_workflow_but_preserves_manual_text(
    pipeline, tmp_path
):
    dest = tmp_path / "README.rst"
    dest.write_text(""".. collectra:generated-begin workflow

.. image:: dag.png

.. collectra:generated-end workflow

.. collectra:generated-begin tasks

Old technical listing.

.. collectra:generated-end tasks

.. collectra:manual-begin notes

My notes.

.. collectra:manual-end notes
""")
    pipeline.cli_readme(dest)
    text = dest.read_text()
    assert "dag.png" not in text and "Old technical listing" not in text
    assert "My notes." in text


def test_documented_outputs_include_consumed_fields_and_policies(pipeline, tmp_path):
    source = tmp_path / "pipeline.yaml"
    source.write_text(
        source.read_text().replace(
            "  description: Read specimen labels.",
            """  description: Read specimen labels.
  readme:
    capabilities: [Read labels accurately.]
    output_groups:
      Specimen record:
        transcription: The verbatim label text.
    policies: [Keep uncertain readings verbatim.]
    example:
      transcription: Example label""",
        )
    )
    pipeline = Pipeline.from_file(tmp_path)
    dest = tmp_path / "README.rst"
    pipeline.cli_readme(dest)
    text = dest.read_text()
    assert "The verbatim label text." in text
    assert "Keep uncertain readings verbatim." in text
    assert "Illustrative" in text
    assert "Read labels accurately." in text


def test_html_has_no_diagram_or_technical_reference(pipeline, tmp_path):
    dest = tmp_path / "README.rst"
    invoke(pipeline, ["readme", str(dest), "--html"], name="demo")
    html = dest.with_suffix(".html").read_text()
    assert "<svg" not in html and "Inputs:" not in html
    assert "Read specimen labels." in html


def test_generic_outputs_include_intermediate_fields_and_class_description(
    pipeline, tmp_path
):
    source = tmp_path / "pipeline.yaml"
    source.write_text(source.read_text() + """tidy:
  type: collectra.ConcatenateText
  input: transcription
  output: final_text
""")
    pipeline = Pipeline.from_file(tmp_path)
    dest = tmp_path / "README.rst"
    pipeline.cli_readme(dest)
    text = dest.read_text()
    outputs = text.split(".. collectra:generated-begin outputs")[1].split(
        ".. collectra:generated-end outputs"
    )[0]
    assert "``transcription``" in outputs and "``final_text``" in outputs
    assert "Inputs:" not in text
    assert "collectra.ConcatenateText" not in text


def test_html_contains_embedded_logo(pipeline, tmp_path):
    from PIL import Image

    source = tmp_path / "pipeline.yaml"
    source.write_text(
        source.read_text().replace(
            "  version: '1.2'", "  version: '1.2'\n  logo: logo.png"
        )
    )
    Image.new("RGB", (10, 10), "white").save(tmp_path / "logo.png")
    pipeline = Pipeline.from_file(tmp_path)
    dest = tmp_path / "README.rst"
    pipeline.cli_readme(dest, html=True)
    html = dest.with_suffix(".html").read_text()
    assert "data:image/png;base64," in html
    assert "Inputs:" not in html
    assert "README-reference.rst" not in html
    assert "<?xml" not in html
