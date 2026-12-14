"""Generate a pipeline README without running tasks or loading their models."""

from __future__ import annotations

import re
from pathlib import Path

from .definition import PipelineDefinition, _write_atomically

TAG = re.compile(
    r"^\.\. collectra:(generated|manual)-(begin|end) ([\w.-]+)[ \t]*$", re.MULTILINE
)


def _block(name: str, content: str) -> str:
    return (
        f".. collectra:generated-begin {name}\n\n{content.rstrip()}\n\n"
        f".. collectra:generated-end {name}"
    )


def merge_sections(existing: str, sections: dict[str, str]) -> str:
    """Replace generated blocks, retaining manual blocks and all outside text.

    Broken, nested or duplicate tags are refused before any files are written.
    New sections are appended; obsolete blocks are retained for the author.
    """
    seen = set()
    opened = None
    replacements = []
    for match in TAG.finditer(existing):
        mode, edge, name = match.groups()
        if edge == "begin":
            if opened or name in seen:
                raise ValueError(f"Nested or duplicate README tag: {name}")
            opened = match
            seen.add(name)
        else:
            if opened is None or opened.group(1) != mode or opened.group(3) != name:
                raise ValueError(f"Mismatched README tag: {name}")
            if mode == "generated" and name in sections:
                replacements.append(
                    (opened.start(), match.end(), _block(name, sections[name]))
                )
            opened = None
    if opened:
        raise ValueError(f"Unclosed README tag: {opened.group(3)}")
    for start, end, replacement in reversed(replacements):
        existing = existing[:start] + replacement + existing[end:]
    additions = [
        _block(name, content) for name, content in sections.items() if name not in seen
    ]
    if additions:
        existing = (
            existing.rstrip()
            + ("\n\n" if existing.strip() else "")
            + "\n\n".join(additions)
            + "\n"
        )
    return existing


def _heading(title: str, mark: str = "-") -> str:
    return f"{title}\n{mark * len(title)}\n"


def write_readme(pipeline, destination: Path) -> None:
    """Write reStructuredText, a PNG DAG and its editable DOT source."""
    destination = destination.expanduser().resolve()
    if destination.suffix.lower() != ".rst":
        raise ValueError("The README destination must have an .rst extension.")
    definition = PipelineDefinition.load(pipeline.path)
    metadata = definition.entry(definition.name)
    command = pipeline.name.lower()
    diagram = destination.with_name(destination.stem + "-dag.png")
    dot_path = diagram.with_suffix(".dot")
    tasks = definition.tasks()
    produced = {output for task in tasks for output in definition.outputs(task)}
    consumed = {spec.rstrip("+") for task in tasks for spec in definition.inputs(task)}
    sections = {
        "overview": (
            _heading(pipeline.name, "=")
            + "\n"
            + str(metadata.get("description") or pipeline.description)
            + f"\n\nPipeline version: {pipeline.version}.\n"
        ),
        "usage": (
            _heading("Usage") + "\nWith this pipeline installed::\n\n"
            f"    {command} run IMAGE.jpg --output results\n"
            f"    {command} gui\n\n"
            f"Results are saved in ``.{pipeline.ext}`` folders.\n"
        ),
        "workflow": (
            _heading("Workflow") + f"\n.. image:: {diagram.name}\n"
            f"   :alt: {pipeline.name} task and artefact dependency graph\n\n"
            "Boxes are tasks; connecting nodes are their input and output artefacts.\n"
        ),
    }
    lines = [_heading("Tasks")]
    for name in tasks:
        entry = definition.entry(name)
        lines.extend(
            [
                _heading(name, "~"),
                str(entry.get("description") or entry["type"]),
                "",
                f"Type: ``{entry['type']}``.",
                "",
                "Inputs: "
                + ", ".join(f"``{value}``" for value in definition.inputs(name))
                + ".",
                "",
                "Outputs: "
                + ", ".join(f"``{value}``" for value in definition.outputs(name))
                + ".",
                "",
            ]
        )
        if entry.get("platforms"):
            lines.extend(["Platforms: " + ", ".join(entry["platforms"]) + ".", ""])
    sections["tasks"] = "\n".join(lines)
    sections["outputs"] = (
        _heading("Final outputs")
        + "\n"
        + "\n".join(f"* ``{name}``" for name in sorted(produced - consumed))
        + "\n"
    )
    resources = definition.resources()
    if resources:
        sections["resources"] = (
            _heading("Resources")
            + "\n"
            + "\n".join(
                f"* ``{name}``: {definition.entry(name).get('description') or definition.entry(name)['type']}"
                for name in resources
            )
            + "\n"
        )
    sections["editing"] = (
        _heading("Maintaining this README") + "\n"
        f"Regenerate with ``{command} readme {destination.name}``.\n\n"
        "To protect a section, change both of its ``collectra:generated-begin``\n"
        "and ``collectra:generated-end`` comment tags to ``collectra:manual-begin``\n"
        "and ``collectra:manual-end``, retaining the section name. Text outside\n"
        "the tagged sections is also preserved. The DAG files are regenerated.\n"
    )
    previous = destination.read_text(encoding="utf-8") if destination.exists() else ""
    content = merge_sections(previous, sections)
    # Render before writing: missing Graphviz must not destroy an existing README.
    try:
        image = definition.draw()
    except Exception as error:
        raise RuntimeError(
            "Could not render the README DAG. Install Graphviz (the dot executable). "
            f"Details: {error}"
        ) from error
    destination.parent.mkdir(parents=True, exist_ok=True)
    diagram.write_bytes(image)
    _write_atomically(dot_path, definition.dot())
    _write_atomically(destination, content)
