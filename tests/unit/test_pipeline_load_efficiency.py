"""Result loading is scoped to one fresh snapshot per page setup."""

from pathlib import Path

import yaml

from collectra import Pipeline
from tests.unit.test_pipeline_failures import RAN
from tests.unit.test_pipeline_stages import files  # noqa: F401


def diamond(tmp_path):
    module = "tests.unit.test_pipeline_failures"
    return Pipeline(
        "Joined",
        "joined",
        "1",
        path=tmp_path,
        left={"type": f"{module}.Describe", "input": "page", "output": "left_text"},
        right={"type": f"{module}.Describe", "input": "page", "output": "right_text"},
        consolidate={
            "type": f"{module}.Join",
            "input": ["left_text", "right_text"],
            "output": "record",
        },
    )


def test_single_page_forced_run_consolidates_once(tmp_path, files):
    p = diamond(tmp_path)
    p.run(files=files[:1])
    RAN.clear()
    p.run(files=files[:1], force=True)
    assert RAN.count("join") == 1
    assert RAN.count("describe:a") == 2


def test_each_page_setup_reads_the_saved_yaml_once_and_sees_external_edits(
    tmp_path, files, monkeypatch
):
    p = diamond(tmp_path)
    p.run(files=files[:1])
    folder = Path(files[0]).with_suffix(".joined")
    result_path = folder / "results.yaml"
    original = yaml.safe_load
    reads = []

    def read(stream, *args, **kwargs):
        if getattr(stream, "name", None) and Path(stream.name).name == "results.yaml":
            reads.append(str(stream.name))
        return original(stream, *args, **kwargs)

    monkeypatch.setattr(yaml, "safe_load", read)
    options = p._extract_run_options({})
    roots = p._get_root_starting_nodes()
    p._setup_file(roots, str(folder), options)
    assert len(reads) == 1
    assert p.node_manager.resolve_node("left_text").items["left_text"].data == "page"
    data = original(result_path.read_text())
    data["left_text"]["data"] = "external correction"
    result_path.write_text(yaml.safe_dump(data))
    p._setup_file(roots, str(folder), options)
    assert len(reads) == 2
    assert (
        p.node_manager.resolve_node("left_text").items["left_text"].data
        == "external correction"
    )
    # Shared parsed dictionaries must not lose types or headers as nodes load.
    assert p.node_manager.resolve_node("right_text").items["right_text"].data == "page"
    assert original(result_path.read_text())["right_text"]["type"] == "collectra.Text"


def test_platform_filtered_task_is_not_run_or_prefetched(tmp_path, files, monkeypatch):
    from tests.unit.test_pipeline_stages import build, EVENTS

    monkeypatch.setattr("collectra.tasks.base.sys.platform", "darwin", raising=False)
    p = build(tmp_path, batch_size=2)
    p.data["second"]["platforms"] = ["linux"]
    p.run(files=files)
    assert not [e for e in EVENTS if e.startswith(("shout:", "prefetch:"))]
    for name in "abc":
        data = yaml.safe_load(
            (Path(files[0]).parent / f"{name}.stg/results.yaml").read_text()
        )
        assert "shouted" not in data  # Linux must still be able to run it later.


def test_platform_skipped_task_can_resume_on_supported_machine(
    tmp_path, files, monkeypatch
):
    from tests.unit.test_pipeline_stages import build, EVENTS, saved

    p = build(tmp_path, batch_size=2)
    p.data["second"]["platforms"] = ["linux"]
    monkeypatch.setattr("collectra.tasks.base.sys.platform", "darwin")
    p.run(files=files)
    EVENTS.clear()
    monkeypatch.setattr("collectra.tasks.base.sys.platform", "linux")
    p.run(files=files)
    assert [e for e in EVENTS if e.startswith("shout:")] == [
        "shout:a",
        "shout:b",
        "shout:c",
    ]
    assert saved(Path(files[0]).with_suffix(".stg"), "shouted") == ["PAGE A"]


def test_named_join_loads_external_saved_input_as_well_as_root_branches(
    tmp_path, files
):
    p = diamond(tmp_path)
    p.run(files=files[:1])
    folder = Path(files[0]).with_suffix(".joined")
    result_path = folder / "results.yaml"
    data = yaml.safe_load(result_path.read_text())
    data["extra"] = {"type": "collectra.Text", "id": "extra", "data": " external"}
    result_path.write_text(yaml.safe_dump(data))
    p.data["consolidate"]["input"] = ["left_text", "extra"]
    # Rebuild because the task declaration has changed, as a new invocation would.
    p = Pipeline("Joined", "joined", "1", path=tmp_path, **p.data)
    RAN.clear()
    p.run("consolidate", files=[str(folder)], force=True)
    assert RAN == ["join"]
    assert yaml.safe_load(result_path.read_text())["record"]["data"] == "page external"
