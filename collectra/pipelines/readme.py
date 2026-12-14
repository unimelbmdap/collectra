"""Generate a pipeline README without running tasks or loading their models."""

from __future__ import annotations

import re
from pathlib import Path

from .definition import PipelineDefinition, _write_atomically, load_type

TAG = re.compile(
    r"^\.\. collectra:(generated|manual)-(begin|end) ([\w.-]+)[ \t]*$", re.MULTILINE
)


def _block(name: str, content: str) -> str:
    return (
        f".. collectra:generated-begin {name}\n\n{content.rstrip()}\n\n"
        f".. collectra:generated-end {name}"
    )


def merge_sections(existing: str, sections: dict[str, str | None]) -> str:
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
                    (
                        opened.start(),
                        match.end(),
                        (
                            _block(name, sections[name])
                            if sections[name] is not None
                            else ""
                        ),
                    )
                )
            opened = None
    if opened:
        raise ValueError(f"Unclosed README tag: {opened.group(3)}")
    for start, end, replacement in reversed(replacements):
        existing = existing[:start] + replacement + existing[end:]
    additions = [
        _block(name, content)
        for name, content in sections.items()
        if name not in seen and content is not None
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


def _human(name: str) -> str:
    return name.replace("_", " ").capitalize()


def _task_info(definition):
    """Class metadata only: never instantiate tasks or load model weights."""
    from collectra.cards import task_summary
    from collectra.pipelines.definition import DefinitionError

    info = {}
    for name in definition.tasks():
        entry = definition.entry(name)
        try:
            card = task_summary(load_type(entry["type"]))
        except (DefinitionError, ImportError, AttributeError, ValueError):
            card = None
        info[name] = {
            "description": entry.get("description")
            or (card.summary if card else entry["type"]),
            "category": str(card.category) if card else "other",
            "requires": card.requires if card else [],
        }
    return info


def overview_dot(definition, info, config=None) -> str:
    """Task-only DAG, grouped by task category; artefact wiring is in the reference."""
    import graphviz

    graph = graphviz.Digraph()
    graph.attr(rankdir="LR", bgcolor="white", pad="0.25", nodesep="0.3", ranksep="0.6")
    graph.attr(
        "node",
        shape="box",
        style="rounded,filled",
        fillcolor="#eef5fa",
        color="#44728c",
        fontname="Helvetica",
        fontsize="11",
        margin="0.15",
    )
    graph.attr("edge", color="#8395a7", arrowsize="0.65")
    info = {name: dict(item) for name, item in info.items()}
    for group, names in (config or {}).get("workflow_groups", {}).items():
        for name in names:
            if name not in info:
                raise ValueError(f"Unknown task in README workflow_groups: {name}")
            info[name]["category"] = group
    categories = list(dict.fromkeys(item["category"] for item in info.values()))
    for index, category in enumerate(categories):
        with graph.subgraph(name=f"cluster_{index}") as cluster:
            cluster.attr(
                label=category.capitalize(),
                color="#dce5eb",
                fontname="Helvetica",
                fontsize="12",
                style="rounded",
            )
            for name, item in info.items():
                if item["category"] == category:
                    platforms = definition.entry(name).get("platforms", [])
                    label = _human(name) + (
                        f"\n({', '.join(platforms)} only)" if platforms else ""
                    )
                    cluster.node(name, label)
    producers = {}
    for task in info:
        for output in definition.outputs(task):
            producers.setdefault(output, []).append(task)
    edges = set()
    for task in info:
        for spec in definition.inputs(task):
            for parent in producers.get(spec.rstrip("+"), []):
                edges.add((parent, task))
    for parent, task in sorted(edges):
        graph.edge(parent, task)
    return graph.source


def _field_list(groups) -> str:
    lines = []
    for title, fields in groups.items():
        lines.extend([_heading(title, "~"), ""])
        for name, description in fields.items():
            lines.extend([f"``{name}``", f"    {description}", ""])
    return "\n".join(lines)


def _requirements(definition, info, config, command):
    lines = [_heading("Requirements", "~"), ""]
    seen = set()
    for name, item in info.items():
        entry = definition.entry(name)
        for requirement in item["requires"]:
            text = requirement.label
            if requirement.detail and requirement.detail not in text:
                text += ": " + requirement.detail
            if text not in seen:
                seen.add(text)
                lines.append("* " + text)
        if entry.get("platforms"):
            lines.append(
                f"* {_human(name)} runs on {', '.join(entry['platforms'])} only; it is skipped elsewhere."
            )
    lines.extend("* " + text for text in config.get("requirements", []))
    models = {}
    for name in info:
        model = definition.resolved(name).get("model")
        if isinstance(model, str) and model:
            models.setdefault(model, []).append(name)
    if models:
        lines.extend(
            [
                "",
                _heading("Configured models", "~"),
                "",
                *(
                    f'* ``{model}``: {", ".join(_human(name).lower() for name in names)}'
                    for model, names in models.items()
                ),
                "",
                "Local model files must be available at the paths configured by the pipeline.",
            ]
        )
    if any("API key" in text for text in seen):
        keys = config.get("api_keys") or ["YOUR_PROVIDER_API_KEY"]
        lines.extend(["", "Store API keys outside the pipeline and README::", ""])
        lines.extend(f"    {command} env set {key} --private" for key in keys)
        lines.extend(
            [
                "",
                "Use the key required by your configured provider. Hosted model calls may incur charges.",
                "",
            ]
        )
    return "\n".join(lines)


def _html(
    content: str,
    destination: Path,
) -> str:
    """Render the README with local images embedded and no external stylesheet."""
    import base64
    from docutils import nodes
    from docutils.core import publish_doctree, publish_from_doctree
    from docutils.writers.html5_polyglot import Writer

    document = publish_doctree(
        content,
        source_path=str(destination),
        settings_overrides={
            "raw_enabled": False,
            "file_insertion_enabled": False,
            "halt_level": 2,
        },
    )
    for node in list(document.findall(nodes.image)):
        uri = node["uri"]
        if not re.match(r"\w+://", uri):
            path = destination.parent / uri
            if path.is_file():
                import mimetypes

                mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                node["uri"] = (
                    f"data:{mime};base64,"
                    + base64.b64encode(path.read_bytes()).decode()
                )
    output = publish_from_doctree(
        document,
        writer=Writer(),
        settings_overrides={
            "embed_stylesheet": True,
            "stylesheet_path": "",
        },
    ).decode("utf-8")
    css = """<style>body{font:17px/1.65 system-ui,sans-serif;color:#243746;background:#fff;
max-width:1050px;margin:3rem auto;padding:0 1.5rem}h1,h2,h3{line-height:1.2;color:#173f55}
h2{border-bottom:2px solid #dce9ef;padding-bottom:.4rem;margin-top:2.5rem}
a{color:#176b91}pre{background:#f0f5f8;padding:1rem;overflow:auto;border-radius:8px}
svg,img{max-width:100%;height:auto}dt{font-weight:600;margin-top:.7rem}
.contents{padding:1rem;background:#f4f8fa;border-radius:8px}table{border-collapse:collapse}
td,th{padding:.5rem;border:1px solid #dce9ef}</style>"""
    return output.replace("</head>", css + "</head>")


def readme_sections(pipeline, destination: Path) -> dict[str, str | None]:
    """Reusable user-guide content; diagrams and wiring belong in Sphinx."""
    import yaml

    definition = PipelineDefinition.load(pipeline.path)
    metadata = definition.entry(definition.name)
    config = metadata.get("readme") or {}
    command = pipeline.name.lower()
    info = _task_info(definition)
    tasks = definition.tasks()
    groups = config.get("output_groups") or {
        _human(name): {
            output: "Saved artefact produced by this task."
            for output in definition.outputs(name)
        }
        for name in tasks
        if definition.outputs(name)
    }
    overview = (
        _heading(pipeline.name, "=")
        + "\n"
        + str(metadata.get("description") or pipeline.description)
        + f"\n\n**Version:** {pipeline.version}\n\n"
    )
    logo = metadata.get("logo")
    if logo and (pipeline.path / logo).is_file():
        import os

        logo_uri = (
            config.get("logo_url")
            or Path(
                os.path.relpath(pipeline.path / logo, destination.parent)
            ).as_posix()
        )
        overview += f".. image:: {logo_uri}\n   :alt: {pipeline.name} logo\n   :width: 120px\n\n"
    capabilities = config.get("capabilities") or list(
        dict.fromkeys(item["description"] for item in info.values())
    )
    overview += (
        "**What it does**\n"
        + "\n"
        + "\n".join("* " + str(item) for item in capabilities)
    )
    overview += "\n\n.. contents:: On this page\n   :local:\n   :depth: 2\n"
    usage = (
        _heading("Quick start")
        + "\n"
        + str(
            config.get("installation")
            or "Install Collectra with the dependencies required by the tasks below, and obtain the pipeline files and trained models. "
            "The commands below assume its launcher is installed."
        )
        + "\n\n"
        f"Run a single image::\n\n    {command} run IMAGE.jpg --output results\n\n"
        f"Or several images, then open their results::\n\n    {command} run IMAGE1.jpg IMAGE2.jpg --output results\n"
        f"    {command} gui results\n\n"
        f"Each image gets a ``.<{pipeline.ext}>`` results folder (for example, "
        f"``IMAGE.{pipeline.ext}``) containing ``results.yaml`` and any saved artefacts.\n\n"
        "Repeat the same run command to resume: tasks with saved outputs are skipped. "
        "Use ``--force`` to replace existing outputs.\n\n"
        "Input formats depend on the pipeline's input artefact types; the examples above use image files.\n\n"
    )
    usage = usage.replace(f".<{pipeline.ext}>", f".{pipeline.ext}")
    if config.get("input_formats"):
        usage += (
            "Supported image extensions: "
            + ", ".join(f"``{ext}``" for ext in config["input_formats"])
            + ".\n\n"
        )
    usage += _requirements(definition, info, config, command)
    outputs = _heading("Outputs and interpretation") + "\n" + _field_list(groups)
    if config.get("policies"):
        outputs += (
            "\n"
            + _heading("How to interpret the results", "~")
            + "\n"
            + "\n".join("* " + p for p in config["policies"])
            + "\n"
        )
    if config.get("example"):
        outputs += (
            "\n"
            + _heading("Illustrative record", "~")
            + "\nThis is an example of the output structure, not an inference result::\n\n"
        )
        outputs += (
            "\n".join(
                "    " + line
                for line in yaml.safe_dump(
                    config["example"], sort_keys=False, allow_unicode=True
                ).splitlines()
            )
            + "\n"
        )
    sections = {
        "overview": overview,
        "usage": usage,
        "workflow": None,
        "tasks": None,
        "outputs": outputs,
        "resources": _heading("Supporting resources")
        + "\n"
        + (
            "\n".join(
                f"* ``{name}``: {definition.entry(name).get('description') or definition.entry(name)['type']}"
                for name in definition.resources()
            )
            or "No shared resources are declared."
        )
        + "\n",
        "editing": (
            _heading("Maintaining this README") + "\n"
            f"Regenerate with ``{command} readme {destination.name}``. Add ``--html`` for a self-contained HTML copy.\n\n"
            "Change a section's ``collectra:generated-begin`` and ``collectra:generated-end`` tags to "
            "``collectra:manual-begin`` and ``collectra:manual-end`` to preserve your replacement text. "
            "Keep the section name. Text outside tagged sections is preserved too. "
            f"Generate diagrams and the technical reference with ``{command} docs``.\n"
        ),
    }
    return sections


def write_readme(pipeline, destination: Path, *, html: bool = False) -> None:
    """Write a standalone RST user guide, optionally also rendering HTML."""
    destination = destination.expanduser().resolve()
    if destination.suffix.lower() != ".rst":
        raise ValueError("The README destination must have an .rst extension.")
    sections = readme_sections(pipeline, destination)
    previous = destination.read_text(encoding="utf-8") if destination.exists() else ""
    content = merge_sections(previous, sections)
    html_content = _html(content, destination) if html else None
    destination.parent.mkdir(parents=True, exist_ok=True)
    _write_atomically(destination, content)
    if html_content is not None:
        _write_atomically(destination.with_suffix(".html"), html_content)
