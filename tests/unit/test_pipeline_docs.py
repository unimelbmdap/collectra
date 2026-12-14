"""A real Sphinx build plus isolated CLI/serving lifecycle checks."""

from pathlib import Path
import shutil
import pytest

from collectra.pipelines.base import Pipeline
from collectra.cli import invoke


@pytest.fixture
def pipeline(tmp_path):
    (tmp_path / "pipeline.yaml").write_text("""Demo:
  type: collectra.Pipeline
  ext: demo
  version: '1.0'
reader:
  type: collectra.ConcatenateText
  input: label
  output: transcript
""")
    return Pipeline.from_file(tmp_path)


@pytest.mark.parametrize("theme", ["readthedocs", "alabaster"])
def test_export_builds_reusable_sphinx_project(pipeline, tmp_path, theme):
    pytest.importorskip("sphinx")
    if not shutil.which("dot"):
        pytest.skip("Graphviz needed")
    dest = tmp_path / "docs"
    invoke(
        pipeline,
        ["docs", "--output-sphinx", str(dest), "--no-serve", "--theme", theme],
        name="demo",
    )
    assert (dest / "conf.py").exists()
    assert ".. graphviz::" in (dest / "workflow.rst").read_text()
    tasks = (dest / "tasks/reader.rst").read_text()
    assert "Inputs:" in tasks and "``label``" in tasks
    assert "Outputs:" in tasks and "``transcript``" in tasks
    assert (dest / "_build/html/index.html").exists()
    assert list((dest / "_build/html/_images").glob("*.svg"))
    assert (dest / "_build/html/artefacts.html").exists()
    assert "Tasks" in (dest / "_build/html/tasks.html").read_text()
    assert not list(tmp_path.glob("README*"))


def test_docs_does_not_replace_existing_user_files(pipeline, tmp_path):
    from collectra.pipelines.documentation import write_sphinx

    dest = tmp_path / "docs"
    dest.mkdir()
    conf = dest / "conf.py"
    conf.write_text("My custom Sphinx configuration.\n")
    with pytest.raises(FileExistsError, match="conf.py"):
        write_sphinx(pipeline, dest)
    assert conf.read_text() == "My custom Sphinx configuration.\n"
    assert not (dest / "index.rst").exists()


def test_serving_uses_temporary_docs_until_server_stops(pipeline, monkeypatch):
    import collectra.pipelines.documentation as docs

    observed = []

    def build(source):
        out = source / "_build/html"
        out.mkdir(parents=True)
        (out / "index.html").write_text("Built docs")
        return out

    def serve(root, port, open_browser):
        assert (root / "index.html").exists()
        observed.append(root)
        assert port == 0 and not open_browser

    monkeypatch.setattr(docs, "build_sphinx", build)
    monkeypatch.setattr(docs, "serve_docs", serve)
    pipeline.cli_docs(open_browser=False)
    assert len(observed) == 1
    assert not observed[0].exists()


def test_no_serve_requires_persistent_output(pipeline):
    with pytest.raises(ValueError, match="output-sphinx"):
        pipeline.cli_docs(serve=False)


def test_build_failure_does_not_start_server(pipeline, tmp_path, monkeypatch):
    import collectra.pipelines.documentation as docs

    def fail(source):
        raise RuntimeError("Sphinx build failed")

    monkeypatch.setattr(docs, "build_sphinx", fail)
    monkeypatch.setattr(
        docs, "serve_docs", lambda *a: pytest.fail("Must not serve a failed build")
    )
    with pytest.raises(RuntimeError, match="Sphinx build failed"):
        pipeline.cli_docs(output_sphinx=tmp_path / "docs", open_browser=False)


def test_tasks_and_artefacts_pages_describe_wiring(pipeline, tmp_path):
    from collectra.pipelines.documentation import write_sphinx

    dest = write_sphinx(pipeline, tmp_path / "docs")
    tasks = (dest / "tasks.rst").read_text()
    assert "Tasks\n=====" in tasks and "Task reference\n" not in tasks
    artefacts = (dest / "artefacts.rst").read_text()
    assert "Artefacts\n=========" in artefacts
    assert "``label``" in artefacts and "``transcript``" in artefacts
    assert "collectra.Text" in artefacts
    assert "task-reader" in artefacts
    assert "Produced by:" in artefacts and "Used by:" in artefacts
    assert "External input" in artefacts
    assert "   artefacts\n" in (dest / "index.rst").read_text()


@pytest.mark.parametrize(
    "theme,expected",
    [
        ("readthedocs", "sphinx_rtd_theme"),
        ("sphinx_rtd_theme", "sphinx_rtd_theme"),
        ("alabaster", "alabaster"),
        ("classic", "classic"),
        ("nature", "nature"),
    ],
)
def test_theme_is_exported(pipeline, tmp_path, theme, expected):
    from collectra.pipelines.documentation import write_sphinx

    dest = write_sphinx(pipeline, tmp_path / "docs", theme=theme)
    config = (dest / "conf.py").read_text()
    assert f"html_theme = {expected!r}" in config
    if expected == "sphinx_rtd_theme":
        assert '"sphinx_rtd_theme"' in config


def test_invalid_theme_does_not_write_sources(pipeline, tmp_path):
    from collectra.pipelines.documentation import write_sphinx

    dest = tmp_path / "docs"
    with pytest.raises(ValueError, match="theme"):
        write_sphinx(pipeline, dest, theme="missing-theme")
    assert not dest.exists()


def test_each_task_has_a_page_with_commands_and_configured_defaults(
    pipeline, tmp_path, monkeypatch
):
    from collectra.pipelines.documentation import write_sphinx
    from collectra.tasks.base import Task

    def refuse(*args, **kwargs):
        pytest.fail("Documentation must not instantiate or execute a task")

    monkeypatch.setattr(Task, "__init__", refuse)
    monkeypatch.setattr(Task, "_run_from_cli", refuse)
    source = tmp_path / "pipeline.yaml"
    source.write_text(
        source.read_text().replace("  input: label", "  batch_size: 7\n  input: label")
    )
    pipeline = Pipeline.from_file(tmp_path)
    dest = write_sphinx(pipeline, tmp_path / "docs")
    index = (dest / "tasks.rst").read_text()
    assert "tasks/reader" in index
    text = (dest / "tasks/reader.rst").read_text()
    assert "demo reader run" in text
    assert "results/IMAGE.demo" not in text  # this task takes an external input
    assert "--output" in text and "--force" in text and "--batch-size" in text
    assert "Default: 7" in text
    assert "only this task" in text
    assert "Inputs:" in text and "Outputs:" in text
    assert "artefact-label" in text and "artefact-transcript" in text


def test_downstream_task_instructions_use_saved_results(pipeline, tmp_path):
    from collectra.pipelines.documentation import write_sphinx

    source = tmp_path / "pipeline.yaml"
    source.write_text(source.read_text() + """tidy:
  type: collectra.ConcatenateText
  input: transcript
  output: final_text
""")
    pipeline = Pipeline.from_file(tmp_path)
    dest = write_sphinx(pipeline, tmp_path / "docs")
    text = (dest / "tasks/tidy.rst").read_text()
    assert "demo tidy run results/IMAGE.demo --force" in text
    assert "upstream" in text


from typing import Annotated
from cappa import Arg
from collectra.cli import command
from collectra.tasks.base import Task
from collectra.types.texts import Text


class CommandDocumentationTask(Task):
    def __init__(self, *args, **kwargs):
        raise AssertionError("Documentation must not instantiate tasks")

    def run(self, text: Text) -> Text:
        raise AssertionError("Documentation must not run tasks")

    @command(name="run")
    def cli_run(
        self,
        inputs: list[str],
        contrast: Annotated[float, Arg(help="Contrast multiplier.")] = 1.5,
    ):
        raise AssertionError("Documentation must not run CLI methods")

    @command
    def calibrate(self, iterations: int = 3):
        raise AssertionError("Documentation must not calibrate tasks")


def test_custom_commands_and_options_come_from_actual_cli(pipeline, tmp_path):
    from collectra.pipelines.documentation import write_sphinx

    source = tmp_path / "pipeline.yaml"
    source.write_text(
        source.read_text().replace(
            "collectra.ConcatenateText", __name__ + ".CommandDocumentationTask"
        )
    )
    pipeline = Pipeline.from_file(tmp_path)
    dest = write_sphinx(pipeline, tmp_path / "docs")
    text = (dest / "tasks/reader.rst").read_text()
    assert "demo reader calibrate" in text
    assert "--iterations" in text and "Default: 3" in text
    assert "--contrast" in text and "Contrast multiplier." in text
    assert "Default: 1.5" in text
    assert "--batch-size" not in text


def test_removed_task_pages_are_retired_but_user_files_are_kept(pipeline, tmp_path):
    from collectra.pipelines.documentation import write_sphinx, RST_MARKER

    dest = write_sphinx(pipeline, tmp_path / "docs")
    stale = dest / "tasks/old.rst"
    stale.write_text(RST_MARKER + "Old generated task.\n")
    custom = dest / "tasks/my-notes.txt"
    custom.write_text("My notes.\n")
    write_sphinx(pipeline, dest)
    assert not stale.exists()
    assert custom.read_text() == "My notes.\n"
    assert "--completion" not in (dest / "tasks/reader.rst").read_text()
