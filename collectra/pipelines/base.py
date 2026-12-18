"""Core pipeline execution and workflow management for Collectra.

This module contains the main ``Pipeline`` class.

It provides the core functionality for defining, excuting and managing
workflows with task dependencies.

The module supports:
    - Workflow definition and configuration management
    - Task dependency graph construction and execution
    - Workflow visualization and rendering
    - Training and inference execution modes

Classes:
    Pipeline: Main workflow management class
"""

from __future__ import annotations

__all__ = ["Pipeline"]

import copy
import datetime
import filecmp
import json
import shlex
import shutil
import stat
import sys
import tempfile
import time
import warnings
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, ClassVar

import graphviz
import networkx as nx
import yaml
from cappa import Arg
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator
from rich.markup import escape
from rich.table import Column
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    track,
)

from collectra.cli import command, group, subcommands
from collectra.utils import change_dir, load_class_from_string, write_yaml
from utils.get_types import get_param_types, get_return_type, unpack_types

from ..commons.base import LenientAttributes, TaskContext
from ..commons.results import Results, pop_header, put_header
from .. import registry
from ..logger import get_logger
from ..resources.base import Resource
from ..tasks.base import (
    MANY,
    Task,
    TaskNode,
    flatten_entry,
    split_input,
)
from ..types.base import (
    Artefact,
    ArtefactNode,
    NodeStatus,
)
from ..types.images import Image, ImageCrop
from ..types.links import Link
from ..types.texts import Text
from ..usage import UsageLedger
from .env import PipelineEnv
from .importing import ImportReport, destination
from .node_graph_manager import NodeGraphManager
from .run_plan import RunPlan, RunReport, TaskOutcome, TaskPlan, plan_tasks

logger = get_logger(__name__)


def _never() -> bool:
    """The default stop check of a run: it never stops."""
    return False


class PreviousOutputs:
    """What a task produced before a forced rerun, kept until the rerun succeeds.

    Output items are emptied and the node's saved files are moved aside so the
    rerun starts clean. If the rerun produces nothing, everything is put back.
    """

    def __init__(self, snapshots: list, moved: list, backup: Path | None):
        self.snapshots = snapshots
        self.moved = moved
        self.backup = backup

    def restore(self) -> None:
        for output, items in self.snapshots:
            output.items.update(items)
        for kept, original in self.moved:
            original.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(kept), str(original))
        self.discard()

    def discard(self) -> None:
        if self.backup is not None:
            shutil.rmtree(self.backup, ignore_errors=True)
            self.backup = None


class RunProgress:
    """A task's progress through its inputs, with its position in the run."""

    def __init__(
        self,
        progress,
        label: str,
        total: int,
        names=(),
        *,
        task_index=None,
        task_total=None,
        label_width: int = 0,
    ):
        self.progress = progress
        self.label = label
        self.names = set(names)  # the tasks the label names
        # The task number is right-aligned and the label padded to
        # ``label_width``, so that each task's bar lines up with the others.
        self.prefix = (
            f"[dim]Task {task_index:>{len(str(task_total))}} of {task_total}[/dim] · "
            if task_index is not None and task_total is not None
            else ""
        )
        self.padding = " " * max(0, label_width - len(label))
        self.task = progress.add_task(
            f"{self.prefix}[bold]{escape(label)}[/bold]", total=total
        )

    @staticmethod
    def width(task_total: int, label_width: int, status_width: int) -> int:
        """How wide a task's description is with the longest label and status,
        so that every task's bar can start in the same column."""
        prefix = len(f"Task {task_total} of {task_total} · ")
        return prefix + label_width + len(" · ") + status_width

    def status(self, text: str) -> None:
        self.progress.update(
            self.task,
            description=f"{self.prefix}[bold]{escape(self.label)}[/bold]"
            f"{self.padding} [dim]·[/dim] {escape(text)}",
        )

    def file_done(self) -> None:
        self.progress.advance(self.task)


class StageGate:
    """Holds files back at batchable tasks so a whole chunk can prefetch together."""

    def __init__(self, batchable: set[str]):
        self.batchable = batchable
        self.current: set[str] = set()
        self.deferred: dict[str, list[TaskNode]] = {}

    def defer(self, node: TaskNode, value) -> bool:
        """Hold ``node`` for the file at ``value``; False if it should run now."""
        if node.name not in self.batchable or node.name in self.current:
            return False
        held = self.deferred.setdefault(str(value), [])
        if node not in held:
            held.append(node)
        return True


class Pipeline(LenientAttributes, BaseModel):
    """Main workflow management class for Collectra pipelines.

    This class orchestrates the execution of complex data processing workflows
    by managing task dependencies, data flow, and execution state.
    """

    model_config = ConfigDict(
        extra="allow", validate_assignment=True, arbitrary_types_allowed=True
    )

    # Constants
    RESULTS_FILE: ClassVar[str] = "results.yaml"
    METADATA_KEY: ClassVar[str] = "collectra_results_metadata"
    PIPELINE_FILE: ClassVar[str] = "pipeline.yaml"
    PIPELINE_METADATA_KEY: ClassVar[str] = "collectra_pipeline_metadata"

    # Graph visualization colors
    COLOR_PROCESSING: ClassVar[str] = "orange"
    COLOR_SUCCESS: ClassVar[str] = "green"
    COLOR_FAILURE: ClassVar[str] = "red"
    COLOR_FONT: ClassVar[str] = "black"

    name: str
    ext: str
    version: str
    # What the pipeline does, shown by --help: its YAML entry's ``description``.
    description: str = ""
    path: Path
    pipeline_metadata: dict = Field(default_factory=dict)
    node_manager: NodeGraphManager = Field(default_factory=NodeGraphManager, repr=False)
    # The pipeline definition: every other keyword is a task or artefact entry.
    data: dict[str, Any] = Field(default_factory=dict, repr=False)
    # Named helpers declared in the definition (lookups and the like); unlike
    # tasks and artefacts they are not nodes of the graph.
    resources: dict[str, Any] = Field(default_factory=dict, repr=False, exclude=True)

    # Runtime state of a run in progress.
    _stage_gate: StageGate | None = None
    _run_progress: RunProgress | None = None
    # (task, file, error) for each task that failed in the current run.
    _failures: list[tuple[str, str, str]] = PrivateAttr(default_factory=list)
    # (status, detail) for each task that ran, was skipped, failed or was
    # stopped in the current run, by page folder and then task name.
    _outcomes: dict[str, dict[str, tuple[str, str]]] = PrivateAttr(
        default_factory=lambda: defaultdict(dict)
    )
    # (page folder, error) for errors that stopped a page, or with no folder
    # the whole run, after being logged.
    _run_errors: list[tuple[str, str]] = PrivateAttr(default_factory=list)
    # True when the file used the deprecated ``collectra_pipeline_metadata``
    # block; saving then keeps that form rather than rewriting the file.
    _legacy_declaration: bool = PrivateAttr(default=False)
    # The environment variables the user stores for this pipeline.
    _env: PipelineEnv | None = PrivateAttr(default=None)
    _usage: UsageLedger = PrivateAttr(default_factory=UsageLedger)
    # Whether the current run sends model prompts through batch APIs.
    _batch_api: bool = PrivateAttr(default=False)

    @field_validator("version", mode="before")
    @classmethod
    def _version_is_text(cls, value):
        # YAML reads ``version: 1`` as a number; a version is always text.
        return str(value) if isinstance(value, (int, float)) else value

    def __init__(
        self,
        name: str,
        ext: str,
        version: str,
        path: str | Path = "",
        pipeline_metadata: dict | None = None,
        **kwargs,
    ):
        """Initialize the Collectra workflow.

        Args:
            name (str): Name of the workflow.
            ext (str): File extension that the workflow accepts.
            version (str): Version of the workflow.
            path (str, optional): Path to the workflow files. Defaults to name.
            **kwargs: The pipeline definition: task and artefact entries.
        """
        super().__init__(
            name=name,
            ext=ext,
            version=version,
            path=Path(path) if path else Path.cwd() / str(name),
            description=(pipeline_metadata or {}).get("description")
            or f"The {name} Collectra Pipeline",
            pipeline_metadata={
                **(pipeline_metadata or {}),
                "name": name,
                "ext": ext,
                "version": str(version),
            },
            data=kwargs,
        )

    # A pipeline is a long-lived object holding its graph: compare by identity.
    def __eq__(self, other: object) -> bool:
        return self is other

    __hash__ = object.__hash__

    def __call__(self, task_name: str, **kwargs):
        """Allow instance to be called directly to run workflow."""
        self.run(task_name, **kwargs)

    @classmethod
    def from_file(cls, pipeline_path: str | Path) -> "Pipeline":
        """Load a pipeline from a directory or a pipeline YAML file.

        The file declares its pipeline as an entry whose ``type`` is
        ``collectra.Pipeline`` (or a subclass of it); the entry's name is the
        pipeline's name and its other keys are the pipeline's attributes.
        The older ``collectra_pipeline_metadata`` block is still read, with a
        warning that it is deprecated.
        """
        path = Path(pipeline_path).expanduser().resolve()
        config_path = path / cls.PIPELINE_FILE if path.is_dir() else path
        with config_path.open() as stream:
            config = yaml.safe_load(stream) or {}
        legacy = cls.PIPELINE_METADATA_KEY in config
        if legacy:
            attributes = config.pop(cls.PIPELINE_METADATA_KEY)
            pipeline_class, name = cls, attributes.get("name")
            warnings.warn(
                f"{config_path} declares its pipeline with "
                f"{cls.PIPELINE_METADATA_KEY!r}, which is deprecated. Replace it "
                f"with an entry named {name!r} that has 'type: collectra.Pipeline' "
                "and the same attributes (ext, version, ...), as the first item.",
                FutureWarning,
                stacklevel=2,
            )
        else:
            name, pipeline_class = cls._find_declaration(config, config_path)
            attributes = {
                key: value for key, value in config.pop(name).items() if key != "type"
            }
        for required in ("ext", "version"):
            if required not in attributes:
                raise ValueError(
                    f"Pipeline {name!r} in {config_path} needs a {required!r}"
                )
        # Before any task is imported: some libraries read the environment then.
        env = PipelineEnv(name)
        env.load()
        pipeline = pipeline_class(
            name,
            attributes["ext"],
            attributes["version"],
            path=config_path.parent,
            pipeline_metadata=attributes,
            **config,
        )
        pipeline._legacy_declaration = legacy
        pipeline._env = env
        return pipeline

    @classmethod
    def _find_declaration(cls, config: dict, config_path: Path) -> tuple[str, type]:
        """The name and class of the entry that declares the pipeline itself."""
        for name, value in config.items():
            if not isinstance(value, dict) or not isinstance(value.get("type"), str):
                continue
            try:
                declared = load_class_from_string(value["type"])
            except (ImportError, AttributeError):
                continue  # a task whose class cannot be loaded is reported on connect
            if isinstance(declared, type) and issubclass(declared, Pipeline):
                return name, declared
        raise ValueError(
            f"{config_path} does not declare a pipeline. Add an entry such as:\n"
            "MyPipeline:\n  type: collectra.Pipeline\n  ext: my\n  version: 1.0"
        )

    @command(name="run")
    def cli_run(
        self,
        inputs: list[str],
        task: str = "",
        output: Path | None = None,
        single: bool = False,
        verbose: bool = False,
        usage: bool = False,
        render: bool = False,
        force: Annotated[
            bool,
            Arg(
                help="Rerun tasks whose outputs already exist, replacing those outputs. By default such tasks are skipped."
            ),
        ] = False,
        batch: Annotated[
            bool,
            Arg(
                help="Send model prompts through the provider's batch API: about half the price, but results can take up to a day."
            ),
        ] = False,
    ) -> None:
        """Run the complete pipeline or start at a named task."""
        from collectra.logger import setup_logging
        from collectra.utils import resolve_files

        setup_logging(verbose=verbose)
        files = resolve_files(inputs, self.file_extensions())
        if not files:
            logger.warning("No supported input files found for: %s", ", ".join(inputs))
            return
        self.run(
            task,
            files=files,
            output=str(output) if output else None,
            single=single,
            usage=usage,
            render=render,
            force=force,
            batch=batch,
        )
        self.usage.print_summary()

    @property
    def run_errors(self) -> list[dict[str, str]]:
        """What went wrong in the latest run, each as the task (empty when a
        whole file failed), the file (empty when the whole run failed) and
        the error."""
        return [
            *(
                {"task": "", "file": file, "error": error}
                for file, error in self._run_errors
            ),
            *(
                {"task": task, "file": file, "error": error}
                for task, file, error in self._failures
            ),
        ]

    @property
    def usage(self) -> UsageLedger:
        """The LLM tokens and cost of the latest run, by task."""
        return self._usage

    @property
    def env(self) -> PipelineEnv:
        """The environment variables the user stores for this pipeline.

        They are kept in the user's config folder, by the pipeline's name, and
        ``from_file`` loads them into the environment.
        """
        if self._env is None:
            self._env = PipelineEnv(self.name)
        return self._env

    @subcommands(name="env")
    def cli_env(self) -> PipelineEnv:
        """Set, show, delete or clear the environment variables stored for this
        pipeline."""
        return self.env

    @command(name="readme")
    def cli_readme(self, destination: Path, html: bool = False) -> None:
        """Generate a user README, preserving manually tagged sections."""
        from collectra.pipelines.readme import write_readme

        write_readme(self, destination, html=html)
        print(f"README written to {destination}")

    @command(name="docs")
    def cli_docs(
        self,
        output_sphinx: Path | None = None,
        serve: bool = True,
        port: int = 0,
        open_browser: bool = True,
        theme: str = "readthedocs",
    ) -> None:
        """Build and serve Sphinx docs; optionally save their sources."""
        from collectra.pipelines.documentation import pipeline_docs

        pipeline_docs(
            self,
            output_sphinx=output_sphinx,
            serve=serve,
            port=port,
            open_browser=open_browser,
            theme=theme,
        )

    @command(name="path")
    def cli_path(self) -> None:
        """Print the folder this pipeline lives in."""
        print(self.path.resolve())

    @command(name="code", available=lambda: shutil.which("code"))
    def cli_code(self) -> None:
        """Open this pipeline's folder in VS Code."""
        import subprocess

        code = shutil.which("code")
        if code is None:
            raise SystemExit("VS Code's `code` command was not found on your PATH")
        result = subprocess.run([code, str(self.path.resolve())])
        if result.returncode:
            raise SystemExit(f"Could not open VS Code (exit code {result.returncode})")

    @command(name="gui")
    def launch_gui(
        self,
        *inputs: Path,
        debug: bool = False,
        max_pixels: Annotated[
            int,
            Arg(
                help="Maximum image and mask preview dimension in pixels (longest edge). Originals remain full resolution."
            ),
        ] = 4096,
    ) -> None:
        """Open the GUI with optional result folders, results.yaml files, or parent directories."""
        from collectra.gui.backend import start

        if max_pixels < 1:
            raise ValueError("--max-pixels must be positive")
        self._ensure_workflow_connected()
        start(pipeline=self, debug=debug, inputs=inputs, max_pixels=max_pixels)

    @command(name="mcp")
    def cli_mcp(self, *folders: Path) -> None:
        """Serve this pipeline to Claude as an MCP server, over stdin and stdout.

        Given folders, only the results inside them can be read or edited.
        Add it to Claude Code with: claude mcp add NAME -- NAME mcp FOLDER
        """
        from collectra.mcp_server import server

        server.build_server(self, roots=list(folders) or None).run("stdio")

    @command(name="partition")
    def cli_partition(
        self,
        inputs: Annotated[
            list[str],
            Arg(help="Result folders, results.yaml files, or parent directories."),
        ],
        train: Annotated[
            str,
            Arg(help="Share of results labelled 'train' (e.g. 80%, 0.8, or 100)."),
        ] = "",
        validation: Annotated[
            str,
            Arg(help="Share of results labelled 'validation' (e.g. 20%, 0.2, or 25)."),
        ] = "",
        val: Annotated[
            str, Arg(help="Share of results labelled 'val' (e.g. 20%, 0.2, or 25).")
        ] = "",
        test: Annotated[
            str, Arg(help="Share of results labelled 'test' (e.g. 10%, 0.1, or 10).")
        ] = "",
        seed: Annotated[
            int, Arg(help="Random seed used to shuffle results before splitting.")
        ] = 42,
        partition: Annotated[
            list[str] | None,
            Arg(
                help="Custom partition as NAME=VALUE (e.g. holdout=5%); may be repeated."
            ),
        ] = None,
        force: Annotated[
            bool,
            Arg(
                help="Override existing partitions instead of refusing to change them."
            ),
        ] = False,
    ) -> None:
        """Assign result partitions using percentages, fractions, or file counts.

        For example: partition results --train 80% --validation 20%.
        Use repeated --partition NAME=VALUE options for custom labels.
        All values must use the same form (percentages, fractions, or counts).
        Fails if any result already has a partition unless --force is given.
        Unassigned results retain their existing partition.
        """
        from collectra.partition import partition_results

        partitions = {
            label: value
            for label, value in (
                ("train", train),
                ("validation", validation),
                ("val", val),
                ("test", test),
            )
            if value != ""
        }
        for specification in partition or []:
            label, separator, value = specification.partition("=")
            if not separator or not label.strip() or not value.strip():
                raise ValueError("Custom partitions must use NAME=VALUE")
            if label in partitions:
                raise ValueError(f"Partition {label!r} was specified more than once")
            partitions[label] = value
        partition_results(inputs, self.ext, partitions, seed, force=force)

    @command(name="install")
    def cli_install(self, name: str, bin_dir: Path | None = None) -> None:
        """Install this pipeline as a standalone command."""
        destination = (bin_dir or Path.home() / ".local" / "bin").expanduser()
        destination.mkdir(parents=True, exist_ok=True)
        launcher = destination / name
        pipeline_path = (self.path / self.PIPELINE_FILE).resolve()
        code = (
            "from pathlib import Path\n"
            "from collectra.main import main\n"
            f"main(pipeline_path=Path({str(pipeline_path)!r}), program_name={name!r})\n"
        )
        # Kernel shebang parsing cannot quote an interpreter path containing
        # spaces. Let the shell invoke the exact interpreter as one argument.
        launcher.write_text(
            "#!/bin/sh\n" f'exec {shlex.join([sys.executable, "-c", code])} "$@"\n',
            encoding="utf-8",
        )
        launcher.chmod(
            launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        )
        print(f"Installed {name!r} at {launcher}")

    @command(name="install-app")
    def cli_install_app(
        self,
        *inputs: Path,
        name: str = "Collectra",
        app_dir: Path | None = None,
        icon: Path | None = None,
        force: bool = False,
    ) -> Path:
        """Create a macOS Applications launcher for this pipeline's GUI.

        Optional inputs are result folders or files opened when the app starts.
        The default destination is ~/Applications; icon accepts an .icns or PNG file. Pipeline metadata supplies the default icon.
        """
        from .app_launcher import install_app

        pipeline_icon = self.pipeline_metadata.get(
            "icon"
        ) or self.pipeline_metadata.get("logo")
        if icon is None and pipeline_icon:
            icon = Path(pipeline_icon).expanduser()
            if not icon.is_absolute():
                icon = self.path / icon
        bundle = install_app(
            self.path / self.PIPELINE_FILE,
            name=name,
            app_dir=app_dir,
            icon=icon,
            inputs=inputs,
            force=force,
        )
        print(f"Installed {name!r} at {bundle}")
        return bundle

    @group(
        name="task",
        top_level=(1, "Tasks"),
        deprecated="give the task's name directly, without `task` in front",
    )
    def cli_tasks(self) -> dict[str, Task]:
        """Operate on one of the tasks in this pipeline."""
        self._ensure_workflow_connected()
        return {
            node.name: node.get_task() for node in self.node_manager.get_task_nodes()
        }

    @group(
        name="artefact",
        top_level=(2, "Artefacts"),
        deprecated="give the artefact's name directly, without `artefact` in front",
    )
    def cli_artefacts(self) -> dict[str, object]:
        """Operate on one of the artefacts in this pipeline."""
        self._ensure_workflow_connected()
        artefacts: dict[str, object] = {}
        for node in self.node_manager.get_artefact_nodes():
            artefact_type = self.artefact_type(node)
            commands = artefact_type.cli_commands(node, self.ext)
            commands.description = artefact_type.description(
                *self.artefact_makers(node)
            )
            artefacts[node.name] = commands
        return artefacts

    @staticmethod
    def artefact_type(node) -> type:
        """The artefact class of a node: the most specific, or Artefact if it has none."""
        artefact_types = [
            type_
            for type_ in node.types
            if isinstance(type_, type) and issubclass(type_, Artefact)
        ]
        if not artefact_types:
            return Artefact
        # IO inference can add a base and a more-specific type to a node.
        # Prefer the most specific class so its CLI capabilities win.
        return max(artefact_types, key=lambda type_: len(type_.mro()))

    def artefact_makers(self, node) -> tuple[list[str], list[str]]:
        """The tasks that make an artefact, and the artefacts they make it from."""
        task_nodes = self.node_manager.get_parents_task(node)
        sources = dict.fromkeys(  # in order, without repeats
            source.name
            for task_node in task_nodes
            for source in self.node_manager.get_parents_artefact(task_node)
        )
        return [task.name for task in task_nodes], list(sources)

    def task(self, task_name: str) -> dict:
        """Get a task from the workflow by name.

        Args:
            task_name (str): Name of the task to retrieve.

        Returns:
            dict | None: Task configuration dictionary or None if not found.
        """
        data = self.data.get(task_name, None)
        if not data:
            raise ValueError(f"Task {task_name} not found in workflow")
        data["name"] = task_name
        return data

    def _check_is_root(self, node_name: str) -> bool:
        """Check if a node is a root node (no parents or only data parents)."""
        node = self.node_manager.resolve_node(node_name)
        parents = self.node_manager.get_parents(node)
        for parent in parents:
            grandparents = self.node_manager.get_parents(parent)
            if len(grandparents) > 0:
                return False
            if isinstance(parent, TaskNode):
                return False
        return True

    def run(self, task_name: str = "", **kwargs):
        """Run the workflow from the specified task or from all root tasks.

        Args:
            task_name: Name of the task to start from. If empty, starts from
                all root tasks in the workflow.
            **kwargs: Run options including:
                - single: Run only the starting task without propagating.
                - files: List of file paths to process.
                - usage: Whether to track usage metrics.
                - render: Whether to render workflow visualization.
                - force: Rerun tasks whose outputs already exist.
                - output: Output directory for results.
                - batch: Send model prompts through providers' batch APIs.
        """
        self._outcomes = defaultdict(dict)
        self._run_errors = []
        self._usage = UsageLedger()
        try:
            self._ensure_workflow_connected()
            starting_nodes = self._get_starting_nodes(task_name)
            run_options = self._extract_run_options(kwargs)
            run_options["usage_ledger"] = self._usage
            self._batch_api = run_options["batch"]
            self._process_files(starting_nodes, run_options)
        except Exception as e:
            logger.error("Workflow run failed: %s", e, exc_info=True)
            self._run_errors.append(("", f"{type(e).__name__}: {e}"))
        finally:
            self._batch_api = False

    def _ensure_workflow_connected(self):
        """Ensure the workflow graph is connected before execution.

        If the workflow graph has no nodes, calls connect() to build
        the graph from the workflow configuration.
        """
        if self.node_manager.is_empty():
            self.connect()

    def _get_starting_nodes(self, task_name: str) -> list[TaskNode]:
        """Get the starting nodes for workflow execution.

        Args:
            task_name: Specific task to start from, or empty for all root tasks.

        Returns:
            List of starting task nodes.
        """
        if task_name:
            return self._get_specific_starting_node(task_name)
        return self._get_root_starting_nodes()

    def _get_specific_starting_node(self, task_name: str) -> list[TaskNode]:
        """Get a specific task node as the starting point."""
        task_node = self.node_manager.resolve_node(task_name)
        if not isinstance(task_node, TaskNode):
            raise TypeError(f"Task {task_name} not found in workflow")
        return [task_node]

    def _get_root_starting_nodes(self) -> list[TaskNode]:
        """Get all root task nodes as starting points."""
        starting_nodes = []
        task_nodes = self.node_manager.get_task_nodes()
        for task_node in task_nodes:
            if self._check_is_root(task_node.name):
                starting_nodes.append(task_node)
        return starting_nodes

    def _extract_run_options(self, kwargs: dict) -> dict:
        """Extract and return run options from kwargs."""
        options = {
            "single": kwargs.pop("single", False),
            "files": kwargs.pop("files", []),
            "usage": kwargs.pop("usage", False)
            or bool(self.pipeline_metadata.get("save_usage", False)),
            "render": kwargs.pop("render", False),
            "force": kwargs.pop("force", False),
            "output": kwargs.pop("output", None),
            "batch": kwargs.pop("batch", False),
            # Tasks to rerun as if forced, and a check made before each task
            # starts that stops the run when it returns True.
            "rerun": set(kwargs.pop("rerun", set())),
            "stop": kwargs.pop("stop", _never),
            # A page run reads a page's image from its copy in the results
            # folder when the image its results refer to cannot be read.
            "page_copy": kwargs.pop("page_copy", False),
            # Called once a file's tasks are done; raising stops the files after it
            "page_done": kwargs.pop("page_done", None),
        }
        options["task_overrides"] = kwargs.copy()
        return options

    def file_extensions(self) -> set[str]:
        """File extensions this pipeline accepts as input.

        Its own results-folder extension, plus those of the artefact types its
        input node reads when it has a single input node.
        """
        extensions = {f".{self.ext}"}
        self._ensure_workflow_connected()
        roots = [
            node
            for node in self.node_manager.get_artefact_nodes()
            if self._check_is_root(node.name)
        ]
        if len(roots) == 1:
            for artefact_type in roots[0].types:
                try:
                    extensions |= artefact_type.file_extensions()
                except NotImplementedError:
                    pass
        return extensions

    def _get_root_input(self) -> str:
        """Get the name of the root input artefact node for the workflow."""
        for artefact_node in self.node_manager.get_artefact_nodes():
            if self._check_is_root(artefact_node.name):
                return artefact_node.name
        raise ValueError("No root input artefact node found in the workflow")

    def _process_files(self, starting_nodes: list[TaskNode], options: dict):
        """Run collections in task order, and individual pages in place.

        Collection runs finish each task across all files before its successors.
        Each task prefetches only its own bounded chunks; a single-task command
        keeps the same per-task batching without traversing downstream tasks.

        Args:
            starting_nodes: List of nodes to start execution from.
            options: Execution options (single, files, usage, render, output).
        """
        files = options["files"]
        self._failures = []
        if not options["single"]:
            self._process_task_files(starting_nodes, options)
            self._report_kept()
            self._report_failures()
            return
        downstream = {} if options["single"] else self._batchable_tasks(starting_nodes)
        batch_size = self._starting_batch_size(starting_nodes)
        batch_size = max(
            [batch_size, *(self._files_per_batch(t) for t in downstream.values())]
        )
        overall = (
            Progress(
                SpinnerColumn(),
                TextColumn("{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
            )
            if len(files) > 1
            else None
        )
        with overall if overall is not None else nullcontext():
            if overall is not None:
                names = [node.name for node in starting_nodes]
                label = ", ".join(names) or self.name
                self._run_progress = RunProgress(overall, label, len(files), names)
            try:
                for start in range(0, len(files), batch_size):
                    chunk = files[start : start + batch_size]
                    self._process_chunk(starting_nodes, chunk, options, downstream)
            finally:
                self._run_progress = None
        self._report_kept()
        self._report_failures()

    def _process_task_files(self, starting_nodes: list[TaskNode], options: dict):
        """Finish each task across the collection before starting its successors.

        Only a bounded chunk is prefetched at once. Saved result folders carry
        intermediate outputs between tasks; no collection of images or model
        responses is retained for the whole run.
        """
        flow = self.node_manager.flow
        reachable = {node.name for node in starting_nodes}
        for node in starting_nodes:
            reachable.update(nx.descendants(flow, node.name))
        tasks = [
            node
            for name in nx.topological_sort(flow)
            if name in reachable
            and isinstance((node := self.node_manager.resolve_node(name)), TaskNode)
        ]
        # Ingest/copy each input only once, then always resume its saved folder.
        pages = []
        refused = []
        sources = {}
        for file_path in options["files"]:
            try:
                _, folder = self._setup_file(starting_nodes, file_path, options)
                pages.append(str(folder))
                sources[str(folder)] = str(file_path)
            except Exception as error:
                logger.error("Error preparing file: %s", error, exc_info=True)
                refused.append(str(file_path))
                self._run_errors.append(
                    (str(file_path), f"{type(error).__name__}: {error}")
                )
        stage_options = {
            **options,
            "output": None,
            "task_stage": True,
            "requested_tasks": {node.name for node in starting_nodes},
        }
        blocked: dict[str, set[str]] = defaultdict(set)
        notified = set()
        stopped = False
        try:
            for index, node in enumerate(tasks):
                if options.get("stop", _never)():
                    break
                task = node.get_task()
                self._apply_task_run_overrides(task, options["task_overrides"])
                size = self._files_per_batch(task)
                label_width = max(len(each.name) for each in tasks)
                text_width = RunProgress.width(
                    len(tasks),
                    label_width,
                    max((len(Path(page).name) for page in pages), default=0),
                )
                progress = (
                    Progress(
                        SpinnerColumn(),
                        TextColumn(
                            "{task.description}",
                            table_column=Column(min_width=text_width, no_wrap=True),
                        ),
                        BarColumn(),
                        MofNCompleteColumn(),
                        TimeElapsedColumn(),
                        TimeRemainingColumn(),
                    )
                    if len(pages) > 1
                    else None
                )
                with progress if progress is not None else nullcontext():
                    self._run_progress = (
                        RunProgress(
                            progress,
                            node.name,
                            len(pages),
                            [node.name],
                            task_index=index + 1,
                            task_total=len(tasks),
                            label_width=label_width,
                        )
                        if progress is not None
                        else None
                    )
                    for start in range(0, len(pages), size):
                        chunk = pages[start : start + size]
                        eligible = [
                            page for page in chunk if node.name not in blocked[page]
                        ]
                        try:
                            if options.get("stop", _never)():
                                stopped = True
                                break
                            if size > 1 and eligible:
                                stage = [(page, [node]) for page in eligible]
                                self._announce_batch(stage)
                                self._prefetch_stage(stage, stage_options)
                            for page in chunk:
                                if options.get("stop", _never)():
                                    stopped = True
                                    break
                                if self._run_progress:
                                    self._run_progress.status(Path(page).name)
                                if node.name not in blocked[page]:
                                    try:
                                        self._process_single_file(
                                            [node], page, stage_options
                                        )
                                    except Exception as error:
                                        logger.error(
                                            "Error processing file: %s",
                                            error,
                                            exc_info=True,
                                        )
                                        self._run_errors.append(
                                            (
                                                sources.get(page, page),
                                                f"{type(error).__name__}: {error}",
                                            )
                                        )
                                        blocked[page].add(node.name)
                                        blocked[page].update(
                                            nx.descendants(flow, node.name)
                                        )
                                    if (
                                        self._outcomes[page].get(node.name, ("", ""))[0]
                                        == "failed"
                                    ):
                                        # Restored old outputs must not feed a successor
                                        # of a failed update in this same run.
                                        blocked[page].update(
                                            nx.descendants(flow, node.name)
                                        )
                                if self._run_progress:
                                    self._run_progress.file_done()
                                if index == len(tasks) - 1 and options.get("page_done"):
                                    options["page_done"](page)
                                    notified.add(page)
                        finally:
                            if size > 1:
                                task.clear_prefetch()
                        if stopped:
                            break
                if stopped:
                    break
        finally:
            self._run_progress = None
        # Failed/blocked/stopped pages still get their own completion report.
        if options.get("page_done"):
            for page in [*pages, *refused]:
                if page not in notified:
                    options["page_done"](page)

    def _report_kept(self) -> None:
        """Say once, at the end of a run, which tasks kept the output they
        already had, and on how many pages, rather than once for every page."""
        kept: dict[str, int] = {}
        for outcomes in self._outcomes.values():
            for name, outcome in outcomes.items():
                if outcome == ("skipped", "kept existing output"):
                    kept[name] = kept.get(name, 0) + 1
        if not kept:
            return

        def pages(count: int) -> str:
            return f"{count} page" + ("" if count == 1 else "s")

        counts = set(kept.values())
        if len(kept) > 1 and len(counts) == 1:
            parts = list(kept)
            each = f" ({pages(counts.pop())} each)"
        else:
            parts = [f"{name} ({pages(count)})" for name, count in kept.items()]
            each = ""
        names = (
            parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        )
        logger.warning(
            "Kept the existing output of %s%s. Use --force to run %s again.",
            names,
            each,
            "it" if len(kept) == 1 else "them",
        )

    def _report_failures(self) -> None:
        """Say at the end of a run which tasks failed, since each was only logged."""
        if not self._failures:
            return
        lines = "\n".join(
            f"  {task} on {file}: {error}" for task, file, error in self._failures
        )
        logger.error("%d task failure(s) in this run:\n%s", len(self._failures), lines)

    def _process_chunk(
        self,
        starting_nodes: list[TaskNode],
        chunk: list,
        options: dict,
        downstream: dict[str, Task],
    ):
        """Run a chunk of files, pausing each at batchable tasks until all arrive.

        Every file runs until it reaches a batchable task further down the DAG
        and is saved there. Once the whole chunk has arrived the task prefetches
        all of its inputs together, and each file resumes from its saved results.
        """
        stage = [(file_path, starting_nodes) for file_path in chunk]
        stage_options = options
        prefetch = self._starting_batch_size(starting_nodes) > 1
        self._stage_gate = StageGate(set(downstream)) if downstream else None
        try:
            while stage:
                if prefetch:
                    self._announce_batch(stage)
                    self._prefetch_stage(stage, stage_options)
                deferred: list[tuple[str, list[TaskNode]]] = []
                for file_path, nodes in stage:
                    if self._run_progress:
                        self._run_progress.status(Path(str(file_path)).name)
                    if self._stage_gate:
                        self._stage_gate.current = {node.name for node in nodes}
                        self._stage_gate.deferred = {}
                    try:
                        self._process_single_file(nodes, file_path, stage_options)
                    except Exception as e:
                        logger.error("Error processing file: %s", e, exc_info=True)
                        error = f"{type(e).__name__}: {e}"
                        self._run_errors.append((str(file_path), error))
                    held = self._stage_gate.deferred if self._stage_gate else {}
                    deferred.extend(held.items())
                    if self._run_progress and not held:
                        self._run_progress.file_done()
                    if options.get("page_done") and not held:
                        options["page_done"](file_path)
                # Later stages resume from each file's saved folder, in place.
                stage = deferred
                stage_options = {**options, "output": None}
                prefetch = True
        finally:
            self._stage_gate = None
            self._clear_prefetch(
                [*starting_nodes, *self._task_nodes_by_name(downstream)]
            )

    def _announce_batch(self, stage: list[tuple[str, list[TaskNode]]]) -> None:
        """Say on the overall bar that a batch is being prepared with the model."""
        if not self._run_progress:
            return
        names = sorted(
            {
                node.name
                for _, nodes in stage
                for node in nodes
                if self._files_per_batch(node.get_task()) > 1
            }
        )
        if names:
            count = len(stage)
            text = f"Running batch of {count} input{'s' if count != 1 else ''}"
            # The bar's label already names the tasks being run.
            others = [name for name in names if name not in self._run_progress.names]
            if others:
                text += f" for {', '.join(others)}"
            self._run_progress.status(text)

    def _task_nodes_by_name(self, tasks: dict[str, Task]) -> list[TaskNode]:
        return [self.node_manager.resolve_node(name) for name in tasks]

    def _files_per_batch(self, task: Task) -> int:
        """Files to gather for one ``prefetch`` of ``task`` in this run."""
        return task.files_per_batch(self._batch_api)

    def _starting_batch_size(self, starting_nodes: list[TaskNode]) -> int:
        """Number of files to run through the starting tasks per batch."""
        sizes = [
            self._files_per_batch(node.get_task())
            for node in starting_nodes
            if isinstance(node, TaskNode)
        ]
        return max([1, *sizes])

    def _batchable_tasks(self, starting_nodes: list[TaskNode]) -> dict[str, Task]:
        """Tasks below ``starting_nodes`` that batch their work via ``prefetch``."""
        start_names = {node.name for node in starting_nodes}
        found: dict[str, Task] = {}
        seen: set[str] = set()
        queue = list(starting_nodes)
        while queue:
            node = queue.pop()
            if node.name in seen:
                continue
            seen.add(node.name)
            queue.extend(self.node_manager.get_children(node))
            if not isinstance(node, TaskNode) or node.name in start_names:
                continue
            task = node.get_task()
            if (
                isinstance(task, Task)
                and self._files_per_batch(task) > 1
                and type(task).prefetch is not Task.prefetch
            ):
                found[node.name] = task
        return found

    def _prefetch_stage(self, stage: list[tuple[str, list[TaskNode]]], options: dict):
        """Let each file's pending tasks batch their model work up front.

        The files are then processed one at a time as usual, with each task
        reusing what it cached, so results are saved after every batch.
        """
        gathered: dict[str, list] = {}
        nodes_by_name: dict[str, TaskNode] = {}
        for file_path, nodes in stage:
            try:
                self._setup_file(nodes, file_path, options)
                for node in nodes:
                    task = node.get_task()
                    if (
                        not isinstance(task, Task)
                        or task.skip_reason()
                        or self._files_per_batch(task) <= 1
                    ):
                        continue
                    if (
                        self._check_task_ready(node, single=options["single"])
                        != NodeStatus.READY
                    ):
                        continue
                    forced = options["force"] or node.name in options["rerun"]
                    if not forced and self._has_output(node):
                        continue
                    self._apply_task_run_overrides(task, options["task_overrides"])
                    parents = self.node_manager.get_parents_artefact(node)
                    nodes_by_name[node.name] = node
                    gathered.setdefault(node.name, []).extend(
                        list(entry) for entry in task.prepare_inputs(parents)
                    )
            except Exception as e:
                logger.warning("Could not prepare %s for batching: %s", file_path, e)
        for name, node in nodes_by_name.items():
            try:
                with change_dir(self.path):
                    node.get_task().prefetch(gathered[name])
            except Exception as e:
                logger.warning(
                    "Batched run of %s failed, running files individually: %s",
                    name,
                    e,
                    exc_info=True,
                )
                node.get_task().clear_prefetch()

    def _clear_prefetch(self, starting_nodes: list[TaskNode]):
        for node in starting_nodes:
            task = node.get_task()
            if isinstance(task, Task):
                task.clear_prefetch()

    def _setup_file(
        self, starting_nodes: list[TaskNode], file_path: str, options: dict
    ) -> tuple[str, str | Path]:
        """Create the collectra file for ``file_path`` and load it into the graph."""
        key = (
            "file"
            if Path(file_path).suffix == f".{self.ext}"
            else self._get_root_input()
        )
        if options.get("page_copy"):
            # Never start results in a folder that is not a page
            self._check_page(Path(file_path))
        key, value = self._create_collectra_file(key, file_path, options["output"])

        # Create task context for this file
        context = TaskContext(
            usage_file=(
                Path.cwd() / str(Path(value) / "usage.yaml")
                if options["usage"]
                else None
            ),
            usage_ledger=options.get("usage_ledger"),
            render=options["render"],
            # Absolute: tasks run inside the pipeline's folder, where a path
            # relative to the caller's folder would point somewhere else.
            file_path=Path(value).resolve(),
            single_run=options["single"],
            batch_api=options.get("batch", False),
        )

        # Set context for all tasks
        self._set_task_contexts(context)

        # A task stage must load the whole saved graph, including sibling
        # branches and link targets that are upstream of the current task.
        load_from = (
            [*self._get_root_starting_nodes(), *starting_nodes]
            if options.get("task_stage")
            else starting_nodes
        )
        self._init_input_data(load_from, **{key: value})
        if options.get("page_copy"):
            self._read_page_copy(Path(value))
        return key, value

    def _process_single_file(
        self, starting_nodes: list[TaskNode], file_path: str, options: dict
    ):
        """Process a single file through the workflow.

        Args:
            starting_nodes: Nodes to start from.
            file_path: Path to file to process.
            options: Execution options.
        """
        key, value = self._setup_file(starting_nodes, file_path, options)
        self.render("workflow_run", file=str(value), render=options["render"])

        self._run_nodes(
            starting_nodes,
            single=options["single"],
            task_stage=options.get("task_stage", False),
            key=key,
            value=value,
            render=options["render"],
            force=options["force"],
            rerun=options["rerun"],
            stop=options["stop"],
            task_overrides=options["task_overrides"],
        )
        requested = options.get("requested_tasks")
        self._warn_unready_starting_tasks(
            [
                node
                for node in starting_nodes
                if requested is None or node.name in requested
            ],
            value,
        )

    def plan_page_run(self, folder: Path, overwrite: bool = False) -> RunPlan:
        """Which tasks running this results folder would run, re-run or skip.

        The folder is loaded the way a run loads it, but no task runs.

        Args:
            folder: The results folder.
            overwrite: Re-run every task that has output, replacing it.

        Raises:
            FileNotFoundError: The folder has no results, or the image copy
                its results refer to is missing.
            ValueError: The results do not match this pipeline's tasks.
        """
        folder = Path(folder)
        differences = self._check_page(folder)
        options = {
            "output": None,
            "usage": False,
            "render": False,
            "single": False,
            "page_copy": True,
        }
        self._setup_file(self._get_root_starting_nodes(), str(folder), options)
        flow = self.node_manager.flow
        tasks = {node.name: node for node in self.node_manager.get_task_nodes()}
        order = [name for name in nx.topological_sort(flow) if name in tasks]
        children = {
            name: {
                grandchild.name
                for output in self._output_nodes(node)
                for grandchild in self.node_manager.get_children(output)
                if isinstance(grandchild, TaskNode)
            }
            for name, node in tasks.items()
        }
        missing = {name for name, node in tasks.items() if not self._has_output(node)}
        if overwrite:
            plan = RunPlan(
                [
                    (
                        TaskPlan(name, "run", "no output yet")
                        if name in missing
                        else TaskPlan(name, "rerun", "overwrite")
                    )
                    for name in order
                ]
            )
        else:
            plan = plan_tasks(missing, children, order)
        return replace(plan, warnings=differences)

    def _check_page(self, folder: Path) -> tuple[str, ...]:
        """Check a results folder holds this pipeline's results and its image.

        Nothing is written: a folder a run would treat as a new input, and so
        start new results in, is refused.

        Returns:
            What differs between this pipeline and the one that made the
            results, said for the log and the preview; it does not stop a run.

        Raises:
            FileNotFoundError: The folder has no results, or the image copy
                its results refer to is missing.
            ValueError: The folder is not named as this pipeline's pages are,
                or the results do not match this pipeline's tasks.
        """
        results_file = folder / self.RESULTS_FILE
        if not results_file.exists():
            raise FileNotFoundError(f"{results_file} does not exist.")
        if not self._is_existing_collectra_folder(folder):
            raise ValueError(
                f"{folder.name} cannot be run with the {self.name} pipeline: "
                f"its pages are folders whose names end in .{self.ext}."
            )
        self._ensure_workflow_connected()
        root = self._get_root_input()
        header, entry = self._page_entry(folder, root)
        if entry is None:
            raise ValueError(
                f"The results in {folder.name} do not match this pipeline: "
                f"there is no '{root}' entry."
            )
        name = self._page_image_name(entry)
        if name and not (folder / name).exists():
            raise FileNotFoundError(
                f"{name} is missing from {folder}; the results refer to it."
            )
        differences = []
        if header.workflow and header.workflow != self.name:
            differences.append(
                f"these results were made by the {header.workflow} pipeline, "
                f"not {self.name}"
            )
        if header.version and self.version and header.version != str(self.version):
            differences.append(
                f"pipeline version {self.version}, results made with {header.version}"
            )
        return tuple(differences)

    def _page_entry(self, folder: Path, root: str) -> tuple[Results, Any]:
        """A page's results header and its root entry (None if it has none)."""
        saved = yaml.safe_load((folder / self.RESULTS_FILE).read_text()) or {}
        header = pop_header(saved, source=folder)
        return header, saved.get(root)

    @staticmethod
    def _page_image_name(entry: Any) -> str | None:
        """The file name of the image a root entry refers to.

        A run can record the copy by bare name or by the path it was fed.
        """
        image = (
            entry.get("data", entry.get("path")) if isinstance(entry, dict) else None
        )
        return Path(str(image)).name if image else None

    def _read_page_copy(self, folder: Path) -> None:
        """Load a page's image from its copy in ``folder`` if it did not load.

        The image the results refer to may have been moved or deleted since
        the page was made; the copy in the folder is the same file. The
        results are left as they are.

        Raises:
            ValueError: Neither the image nor its copy could be read.
        """
        root = self._get_root_input()
        node = self.node_manager.resolve_node(root)
        if node.items:
            return
        _, entry = self._page_entry(folder, root)
        name = self._page_image_name(entry)
        if not name:
            raise ValueError(f"The page image of {folder.name} could not be read.")
        item = dict(entry)
        item.pop("path", None)
        item["name"] = root
        item["data"] = folder / name
        try:
            image = load_class_from_string(item.pop("type"))(**item)
        except Exception as error:
            raise ValueError(
                f"The page image {name} could not be read: {error}"
            ) from error
        image.source_file = folder
        node.add_item(image)
        self._resolve_links()

    def run_page(
        self,
        folder: Path,
        plan: RunPlan,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> RunReport:
        """Run a results folder's planned tasks in place, and say what happened.

        Tasks with output are skipped; the plan's re-run tasks replace their
        output. ``should_stop`` is checked before each task starts; once it
        returns True no further task starts. The page's image is read from
        the copy inside the folder.

        Raises:
            FileNotFoundError: The folder has no results, or the image copy
                its results refer to is missing.
            ValueError: The results do not match this pipeline's tasks.
        """
        folder = Path(folder)
        self._check_page(folder)
        rerun = {task.name for task in plan.tasks if task.action == "rerun"}
        return self.run_pages({folder: plan}, rerun, should_stop)[folder]

    def run_pages(
        self,
        plans: Mapping[Path, RunPlan],
        rerun: set[str],
        should_stop: Callable[[], bool] = lambda: False,
        page_done: Callable[[Path], None] | None = None,
    ) -> dict[Path, RunReport]:
        """Run results folders in place in one pass, and say what happened to each.

        Tasks with output are skipped unless named in ``rerun``, which replace
        their output on every page. ``should_stop`` is checked before each task
        starts; once it returns True no further task starts on any page. One
        page failing does not stop the others.

        Args:
            plans: The plan of each results folder, used for its report.
            rerun: Names of the tasks to run again on every page.
            should_stop: Checked before each task starts.
            page_done: Called with each folder once all its tasks are done.
                It must not raise, or the folders after it do not run.

        Returns:
            The report of each folder, in the order of ``plans``.
        """
        stopped = False

        def stop() -> bool:
            nonlocal stopped
            stopped = stopped or bool(should_stop())
            return stopped

        self.run(
            files=[str(folder) for folder in plans],
            rerun=rerun,
            stop=stop,
            page_copy=True,
            page_done=None if page_done is None else lambda f: page_done(Path(f)),
        )
        return {
            Path(folder): self._page_report(str(Path(folder)), plan, stopped)
            for folder, plan in plans.items()
        }

    def _page_report(self, page: str, plan: RunPlan, stopped: bool) -> RunReport:
        """What happened to each of a page's planned tasks in the last run.

        Args:
            page: The page folder, as the run recorded it.
            plan: The page's plan, which gives the tasks, their order and why
                each re-runs.
            stopped: Whether the run was stopped.

        Returns:
            The outcome of each planned task, in plan order.
        """
        errors = "; ".join(e for file, e in self._run_errors if file in ("", page))
        statuses: dict[str, str] = {}
        outcomes = []
        for task in plan.tasks:
            status, detail = self._outcomes[page].get(task.name, ("", ""))
            if not status and errors:
                status, detail = "failed", f"did not run: {errors}"
            elif not status:
                status = "cancelled"
                detail = (
                    "stopped before it started"
                    if stopped
                    else "did not run: its inputs were not produced"
                )
            if task.action == "rerun" and status != "skipped":
                source = task.reason.removeprefix("upstream ").removesuffix(" runs")
                upstream = (
                    f" (upstream {source} ran)"
                    if task.reason.startswith("upstream ")
                    else ""
                )
                if status == "ran":
                    status = "re-ran"
                    detail = f"{detail or 'replaced existing output'}{upstream}"
                elif not upstream:
                    detail = f"{detail}; kept previous output"
                elif statuses.get(source) in ("ran", "re-ran"):
                    # Its input was replaced, but its output was not.
                    detail = (
                        f"{detail}; kept previous output, which may be out of date"
                        f"{upstream}"
                    )
            elif status == "ran":
                detail = detail or task.reason
            statuses[task.name] = status
            outcomes.append(TaskOutcome(task.name, status, detail))
        return RunReport(outcomes)

    def _warn_unready_starting_tasks(self, starting_nodes: list[TaskNode], value):
        """Explain why a task the user asked for never ran for this file.

        Tasks reached part-way through the DAG may legitimately wait for their
        other inputs, so only the tasks the run started from are reported.
        """
        for node in starting_nodes:
            if (
                node.status == NodeStatus.READY
                or self._outcomes[str(value)].get(node.name, ("", ""))[0] == "skipped"
            ):
                continue
            missing = [
                parent.name
                for parent in self.node_manager.get_parents_artefact(node)
                if parent.status != NodeStatus.READY
            ]
            lines = [
                f"  • [bold red]{escape(name)}[/bold red]" for name in missing[:10]
            ]
            if len(missing) > 10:
                lines.append(f"  … and {len(missing) - 10} more")
            logger.warning(
                "Task '%s' did not run for %s. "
                "A task only runs once all of its inputs exist.\nMissing input data:\n%s",
                node.name,
                Path(str(value)).name,
                "\n".join(lines) or "  • its inputs",
            )

    def _create_collectra_file(
        self, key: str, value: str | Path, output_dir: str | Path | None = None
    ) -> tuple[str, str | Path]:
        """Create or prepare a collectra file structure for processing.

        Handles three cases:
        - Existing collectra folder with results.yaml
        - Single image file (resuming its results folder if it already has one)
        - Directory without results.yaml
        """
        self._validate_file_inputs(key, value)
        savef = Path(value)

        # Case A: Existing collectra folder with results.yaml
        if self._is_existing_collectra_folder(savef):
            return key, self._handle_existing_folder(savef, output_dir)

        # Case B: Single image file
        if self._is_image_file(savef):
            savef = self._handle_image_file(savef, output_dir)
            if (savef / self.RESULTS_FILE).exists():
                # An earlier run made this folder: keep its results, so that
                # rerunning over the images resumes rather than starting again.
                return "file", savef

        # Case C: Directory without results.yaml - create results file
        if savef.is_dir():
            self._create_results_file(savef, key, value)

        return "file", savef

    def _validate_file_inputs(self, key: str, value: str | Path):
        """Validate input parameters for file creation."""
        if not key or not value:
            raise ValueError("Both key and value must be provided for input data.")

        savef = Path(value)
        if not savef.exists():
            raise FileNotFoundError(f"Path {savef} does not exist.")

    def _is_existing_collectra_folder(self, path: Path) -> bool:
        """Check if path is an existing collectra folder with results."""
        return (
            path.is_dir()
            and path.suffix == f".{self.ext}"
            and (path / self.RESULTS_FILE).exists()
        )

    def _is_image_file(self, path: Path) -> bool:
        """Check if path is an image file."""
        return path.is_file() and path.suffix.lower() in Image.file_extensions()

    def _handle_existing_folder(
        self, savef: Path, output_dir: str | Path | None
    ) -> Path:
        """Handle existing collectra folder, optionally copying to output."""
        if output_dir:
            output_path = Path(output_dir) / savef.name
            output_path.mkdir(parents=True, exist_ok=True)
            shutil.copytree(savef, output_path, dirs_exist_ok=True)
            savef = output_path

        return savef

    def _handle_image_file(
        self, file_path: Path, output_dir: str | Path | None
    ) -> Path:
        """Handle single image file by creating collectra folder structure."""
        folder_name = file_path.name.replace(file_path.suffix, f".{self.ext}")
        savef = (
            Path(output_dir) / folder_name
            if output_dir
            else file_path.parent / folder_name
        )
        savef.mkdir(parents=True, exist_ok=True)
        if (savef / self.RESULTS_FILE).exists():
            return savef  # already ingested; its results refer to that copy

        # Keep the file exactly as supplied, EXIF orientation included: every
        # reader in Collectra applies it rather than stripping it.
        shutil.copy2(file_path, savef / file_path.name)
        return savef

    def import_file(self, source: Path) -> Path:
        """Make the results folder for one input file and move the file into it.

        The folder is made next to the file.

        This file's existing page is returned as it is; any other folder of
        that name is left alone and the new one is numbered.

        Args:
            source: The input file.

        Returns:
            The results folder.

        Raises:
            ValueError: The pipeline does not accept this kind of file.
            OSError: The folder could not be written; what this call created
                is removed.
        """
        source = Path(source)
        accepted = self.file_extensions() - {f".{self.ext}"}
        if source.suffix.lower() not in accepted:
            raise ValueError(
                f"{source.name} is not an input the {self.name} pipeline accepts."
            )
        root = self._get_root_input()

        def is_page(folder: Path) -> bool:
            try:
                name = self._page_image_name(self._page_entry(folder, root)[1])
            except (OSError, yaml.YAMLError, AttributeError, TypeError, ValueError):
                return False  # No results, or unreadable ones
            image = folder / source.name
            return (
                name == source.name
                and image.is_file()
                and filecmp.cmp(source, image, shallow=False)
            )

        folder = destination(
            source, self.ext, lambda path: path.exists() and not is_page(path)
        )
        if folder.exists():
            return folder
        folder.mkdir()
        image = folder / source.name
        moved = False
        try:
            shutil.move(source, image)
            moved = True
            self._create_results_file(folder, root, source)
        except BaseException:
            restored = True
            if moved:
                try:
                    shutil.move(image, source)
                except OSError:
                    restored = False  # The folder holds the only copy
            if restored:
                shutil.rmtree(folder, ignore_errors=True)
            raise
        logger.info("Imported %s as %s", source, folder)
        return folder

    def import_inputs(self, inputs: Sequence[Path]) -> ImportReport:
        """Turn the inputs a user opens into results folders.

        An input is an existing results folder (opened, nothing written), a
        ``<x>.<ext>`` folder without results (adopted in place when it holds
        exactly one accepted file), an accepted file (moved into a folder next to itself),
        or any other folder, whose direct children are handled the same way in
        case-insensitive order. Hidden entries are ignored; one input failing
        does not stop the others.

        Args:
            inputs: The files and folders to open.

        Returns:
            What was created, opened, skipped and failed.

        Raises:
            FileNotFoundError: An input does not exist.
        """
        items = [Path(item) for item in inputs]
        for item in items:
            if not item.exists():
                raise FileNotFoundError(f"Path {item} does not exist.")
        report = ImportReport()
        accepted = self.file_extensions() - {f".{self.ext}"}
        known = {}  # Each folder's entries before importing
        for item in items:
            if item.is_dir() and item.suffix != f".{self.ext}":
                children = sorted(item.iterdir(), key=lambda path: path.name.lower())
                known[item] = set(children)
            else:
                children = [item]
                if not item.is_dir() and item.parent not in known:
                    known[item.parent] = set(item.parent.iterdir())
            for child in children:
                if not child.name.startswith("."):
                    try:
                        if child.is_dir():
                            self._open_folder(child, accepted, report)
                        else:
                            self._import_one(
                                child, accepted, known[child.parent], report
                            )
                    except OSError as error:
                        report.failed.append(f"{child.name}: {error}")
        return report

    def _open_folder(self, path: Path, accepted: set[str], report: ImportReport):
        """Open a results folder, or adopt in place one holding a single image."""
        if path.suffix != f".{self.ext}":
            return  # Subfolders are not searched
        if self._is_existing_collectra_folder(path):
            if path not in report.pages:  # Not already opened as a file's page
                report.pages.append(path)
                report.existing += 1
            return
        images = [
            child
            for child in sorted(path.iterdir())
            if child.is_file()
            and not child.name.startswith(".")
            and child.suffix.lower() in accepted
        ]
        if len(images) != 1:
            report.skipped_folders.append(f"{path.name}: {len(images)} images")
            return
        try:
            self._create_results_file(path, self._get_root_input(), images[0])
        except BaseException:
            (path / self.RESULTS_FILE).unlink(missing_ok=True)
            raise
        logger.info("Adopted %s", path)
        report.pages.append(path)
        report.imported += 1

    def _import_one(
        self, path: Path, accepted: set[str], known: set[Path], report: ImportReport
    ):
        """Import a file, or open its page when it was imported before."""
        if path.suffix.lower() not in accepted:
            reason = f"not an input the {self.name} pipeline accepts"
            report.skipped.append(f"{path.name}: {reason}")
            return
        folder = self.import_file(path)
        if folder in report.pages:
            return  # Page already opened by its folder
        report.pages.append(folder)
        if folder in known:
            report.existing += 1
        else:
            report.imported += 1

    def _create_results_file(self, directory: Path, key: str, value: str | Path):
        """Create a new results.yaml file in the given directory."""
        with change_dir(directory):
            results = put_header(
                Results(workflow=self.name, version=self.version),
                {
                    key: {
                        "type": "collectra.Image",
                        "id": f"{key}",
                        "data": value.name if isinstance(value, Path) else str(value),
                    },
                },
            )
            self._write_results_file(results)

    def _populate_active_paths(
        self,
        nodes: list[TaskNode | ArtefactNode] | list[TaskNode] | list[ArtefactNode],
        **kwargs,
    ):
        """Recursively populate active paths in the workflow with input data.

        Traverses the workflow graph from the given nodes, processing artefact nodes
        and propagating values to their children.

        Args:
            nodes: List of nodes to start populating from.
            **kwargs: Key-value pairs of input data to populate into matching nodes.
        """
        visited = kwargs.pop("_visited", set())
        for node in nodes:
            if node.name in visited:
                continue
            visited.add(node.name)
            if isinstance(node, ArtefactNode):
                value = kwargs.get(node.name, None)
                node.process(node.name, value, **kwargs)

            children = self.node_manager.get_children(node)
            self._populate_active_paths(children, _visited=visited, **kwargs)

    def _init_input_data(
        self,
        starting_nodes: (
            list[TaskNode | ArtefactNode] | list[TaskNode] | list[ArtefactNode]
        ),
        **kwargs,
    ):
        """Initialize input data for workflow execution.

        Resets all nodes, reconnects the workflow, and populates parent data
        nodes with the provided input values.

        Args:
            starting_nodes: List of nodes that will begin workflow execution.
            **kwargs: Key-value pairs of input data to initialize.
        """
        self._reset_nodes()
        self.connect()
        kwargs = {**kwargs, "_results_cache": {}}
        loaded = set()
        for node in starting_nodes:
            parents = self.node_manager.get_parents_artefact(node)
            for parent in parents:
                if parent.name not in loaded:
                    value = kwargs.get(parent.name, None)
                    parent.process(parent.name, value, **kwargs)
                    loaded.add(parent.name)
        self._populate_active_paths(starting_nodes, _visited=loaded, **kwargs)
        self._resolve_links()

    def _resolve_links(self) -> None:
        """Bind loaded links to artefacts in the active pipeline graph."""
        artefacts = {
            item.id: item
            for node in self.node_manager.get_artefact_nodes()
            for item in node.items.values()
        }
        for node in self.node_manager.get_artefact_nodes():
            for item in node.items.values():
                if type(item) is Link:
                    item.bind(artefacts)

    def _set_task_contexts(self, context: TaskContext):
        """Set context for all tasks in the workflow.

        Args:
            context: TaskContext to apply to all tasks.
        """
        for task_node in self.node_manager.get_task_nodes():
            task = task_node.get_task()
            if isinstance(task, Task):
                task.context = context

    def _reset_nodes(self):
        """Reset all nodes in the workflow to their initial state.

        Clears items and ensemble items from artefact nodes and sets all node
        statuses to NOT_READY.
        """
        self.node_manager.reset_all_nodes()

    def save_run(
        self, key: str, value: str | Path, artefact_node: ArtefactNode | None = None
    ):
        """Save workflow execution results to file.

        Args:
            key: Key identifier for the data.
            value: Path where results should be saved.
            artefact_node: Specific artefact node to save, or None for all nodes.
        """
        if not self._should_save(key, value, artefact_node):
            return

        savef = Path(value)
        if not savef.is_dir():
            return

        artefact_nodes = self._get_artefact_nodes_to_save(artefact_node)
        self._save_results_to_directory(savef, key, value, artefact_nodes)
        self._log_save_success(savef, artefact_node)

    def _should_save(
        self, key: str, value: str | Path, artefact_node: ArtefactNode | None
    ) -> bool:
        """Check if saving should proceed."""
        if not key or not value:
            logger.info("No save location specified, skipping save.")
            return False

        if artefact_node is not None and artefact_node.status != NodeStatus.READY:
            logger.info("No new data for %s, skipping save.", artefact_node.name)
            return False

        return True

    def _get_artefact_nodes_to_save(
        self, artefact_node: ArtefactNode | None = None
    ) -> list[ArtefactNode]:
        """Get list of artefact nodes to save."""
        if artefact_node is not None:
            return [artefact_node]

        return self.node_manager.get_artefact_nodes()

    def _save_results_to_directory(
        self,
        directory: Path,
        key: str,
        value: str | Path,
        artefact_nodes: list[ArtefactNode],
    ):
        """Save results to directory with proper formatting."""
        with change_dir(directory):
            results = self._load_or_create_results(key, value)
            results = self._collect_node_data(results, artefact_nodes)
            self._write_results_file(results)

    def _load_or_create_results(self, key: str, value: str | Path) -> dict:
        """Load existing results file or create new results dictionary."""
        resultsf = Path(self.RESULTS_FILE)

        if resultsf.exists():
            with open(resultsf, "r") as f:
                results = yaml.safe_load(f)
            # Rewriting the file brings an old-style header up to date, and
            # refreshes its timestamp.
            results = put_header(
                pop_header(results, source=resultsf.resolve()), results
            )
        else:
            results = put_header(
                Results(workflow=self.name, version=self.version),
                {
                    key: {
                        "type": "collectra.Image",
                        "data": value.name if isinstance(value, Path) else str(value),
                    },
                },
            )

        return results

    def _collect_node_data(
        self, results: dict, artefact_nodes: list[ArtefactNode]
    ) -> dict:
        """Collect data from all ready nodes and add to results."""
        for artefact_node in artefact_nodes:
            if artefact_node.status != NodeStatus.READY:
                continue

            name = artefact_node.name
            results[name] = self._serialize_node_items(artefact_node)

        return results

    def _serialize_node_items(self, artefact_node: ArtefactNode) -> dict | list:
        """Serialize all items in an artefact node."""
        serialized_items = [item.serialize() for item in artefact_node.items.values()]
        return serialized_items[0] if len(serialized_items) == 1 else serialized_items

    def _write_results_file(self, results: dict):
        """Write results dictionary to YAML file."""
        write_yaml(results, self.RESULTS_FILE)

    def _log_save_success(self, savef: Path, artefact_node: ArtefactNode | None):
        """Log successful save operation."""
        if artefact_node:
            logger.info("Results saved to %s for %s", savef, artefact_node.name)
        else:
            logger.info("All results saved to %s", savef)

    def _run_nodes(
        self,
        nodes: list[TaskNode | ArtefactNode] | list[TaskNode] | list[ArtefactNode],
        *args,
        **kwargs,
    ):
        """Execute a list of nodes (tasks or artefact nodes) in the workflow.

        This method recursively processes nodes, handling both task execution
        and artefact node updates. It maintains visualization state and manages
        child node execution.
        """
        single_run = kwargs.get("single", False) or kwargs.get("task_stage", False)
        child_tasks = self._run_node_step(nodes, args, kwargs)

        if child_tasks and not single_run:
            self._run_nodes(child_tasks, *args, **kwargs)

    def _run_node_step(
        self,
        nodes: list[TaskNode | ArtefactNode] | list[TaskNode] | list[ArtefactNode],
        args: tuple,
        kwargs: dict,
    ) -> list[TaskNode]:
        """Execute ``nodes`` themselves, returning the child tasks now ready."""
        render = kwargs.get("render", False)
        self._mark_nodes_as_processing(nodes)
        self.render("workflow_run", file=kwargs.get("value", ""), render=render)
        return self._execute_nodes(nodes, args, kwargs, render)

    def _mark_nodes_as_processing(
        self, nodes: list[TaskNode | ArtefactNode] | list[TaskNode] | list[ArtefactNode]
    ):
        """Mark nodes as currently being processed in the graph."""
        for node in nodes:
            self.node_manager.set_node_attr(
                str(node.name), color=self.COLOR_PROCESSING, fontcolor=self.COLOR_FONT
            )

    def _execute_nodes(
        self,
        nodes: list[TaskNode | ArtefactNode] | list[TaskNode] | list[ArtefactNode],
        args: tuple,
        kwargs: dict,
        render: bool,
    ) -> list[TaskNode]:
        """Execute all nodes and collect child tasks.

        Returns:
            List of child tasks that are ready to execute.
        """
        child_tasks_of_artefact_nodes = dict()

        for node in nodes:
            if isinstance(node, TaskNode):
                self._execute_task_node(node, args, kwargs, render)
            elif isinstance(node, ArtefactNode):
                child_tasks = self._execute_artefact_node(node, args, kwargs, render)
                child_tasks_of_artefact_nodes.update(child_tasks)

        return self._check_tasks_ready(list(child_tasks_of_artefact_nodes.values()))

    def _execute_task_node(
        self, node: TaskNode, args: tuple, kwargs: dict, render: bool
    ):
        """Execute a single task node."""
        reason = node.get_task().skip_reason()
        if reason:
            self._outcomes[str(kwargs.get("value", ""))][node.name] = (
                "skipped",
                reason,
            )
            logger.info("Skipping task '%s': %s", node.name, reason)
            return
        ready = self._check_task_ready(node, single=kwargs.get("single", False))
        if ready != NodeStatus.READY:
            logger.info(f"[yellow]Task {node.name} is not ready, skipping.[/yellow]")
            return

        children = self._get_node_children(node)
        outcomes = self._outcomes[str(kwargs.get("value", ""))]
        force = kwargs.get("force") or node.name in kwargs.get("rerun", set())
        if not force and self._has_output(node):
            existing = [
                f"{output.name} ({len(output.items)})"
                for output in self._output_nodes(node)
                if self._holds_output(output)
            ]
            # Said once for the whole run by _report_kept; each page only here.
            logger.debug(
                "Kept the existing output of '%s' for %s: %s.",
                node.name,
                Path(str(kwargs.get("value", ""))).name or "this file",
                ", ".join(existing),
            )
            outcomes[node.name] = ("skipped", "kept existing output")
            self._update_node_status(node, True)
            self._run_nodes(children, **kwargs)
            return

        if self._stage_gate and self._stage_gate.defer(node, kwargs.get("value", "")):
            return

        if kwargs.get("stop", _never)():
            outcomes[node.name] = ("cancelled", "stopped before it started")
            return

        previous = self._take_outputs(node, kwargs.get("value")) if force else None
        try:
            results = self._run_task(node, **kwargs)
        except Exception as error:
            # Only this task's branch stops: with no output, the tasks that need
            # it are never ready, while the rest of the DAG carries on.
            if previous is not None:
                previous.restore()
            self._task_failed(node, kwargs.get("value", ""), error, render)
            return
        except BaseException:
            if previous is not None:
                previous.restore()
            raise
        detail = ""
        if previous is not None and not results:
            # A failed rerun must not destroy the output it was meant to replace.
            previous.restore()
            previous = None
            detail = "produced nothing, kept existing output"
        elif previous is not None and node.name not in kwargs.get("rerun", set()):
            # A forced run (the CLI's --force) drops the old output before the
            # new one is saved, as it always has. Only a page run's re-runs
            # keep it until the new output is saved.
            previous.discard()
            previous = None

        self._update_node_status(node, bool(results))
        self.render("workflow_run", file=kwargs.get("value", ""), render=render)

        try:
            child_tasks = self._run_node_step(children, tuple(results), kwargs)
        except BaseException as error:
            # Nor must new output that could not be saved.
            if previous is not None:
                previous.restore()
            outcomes[node.name] = (
                "failed",
                f"could not save its output: {type(error).__name__}: {error}",
            )
            raise
        if previous is not None:
            previous.discard()
        outcomes[node.name] = ("ran", detail)

        if child_tasks and not (
            kwargs.get("single", False) or kwargs.get("task_stage", False)
        ):
            self._run_nodes(child_tasks, *results, **kwargs)

    def _task_failed(
        self, node: TaskNode, folder, error: Exception, render: bool = False
    ) -> None:
        """Log a task's failure and mark it, leaving the rest of the run to go on."""
        name = Path(str(folder)).name or "this file"
        logger.error(
            "Task '%s' failed for %s: %s", node.name, name, error, exc_info=error
        )
        self._failures.append((node.name, name, f"{type(error).__name__}: {error}"))
        self._outcomes[str(folder)][node.name] = (
            "failed",
            f"{type(error).__name__}: {error}",
        )
        self._update_node_status(node, False)
        self.render("workflow_run", file=folder, render=render)

    def _output_nodes(self, node: TaskNode) -> list[ArtefactNode]:
        return [
            child
            for child in self.node_manager.get_children(node)
            if isinstance(child, ArtefactNode)
        ]

    @staticmethod
    def _holds_output(output: ArtefactNode) -> bool:
        """Whether a node has items, or a saved empty result.

        A task that ran and found nothing saves its output as an empty entry,
        which loads as a ready node with no items. That is a finished result.
        """
        return bool(output.items) or output.status == NodeStatus.READY

    def _has_output(self, node: TaskNode) -> bool:
        """Whether any of a task's output nodes already holds a result."""
        return any(self._holds_output(output) for output in self._output_nodes(node))

    def _take_outputs(self, node: TaskNode, folder) -> PreviousOutputs:
        """Empty a task's output nodes before a forced rerun replaces them.

        Each artefact is dropped from its node. If it keeps its content in a
        file, that exact file, as the artefact records it, is moved aside until
        the rerun succeeds. Nothing is inferred from folder names, so results
        written by hand or by older versions are handled the same way.
        """
        outputs = self._output_nodes(node)
        snapshots = [(output, dict(output.items)) for output in outputs]
        moved: list[tuple[Path, Path]] = []
        backup = None
        root = Path(str(folder)).resolve() if folder else None
        for output in outputs:
            for item in output.items.values():
                for file in item.stored_files(root) if root else []:
                    if not file.resolve().is_relative_to(root):
                        logger.warning(
                            "Not deleting %s: it is outside the results folder %s",
                            file,
                            root,
                        )
                        continue
                    already = any(file == original for _, original in moved)
                    if already or not file.is_file():
                        continue
                    if backup is None:
                        backup = Path(tempfile.mkdtemp(prefix="collectra-previous-"))
                    kept = backup / str(len(moved))
                    shutil.move(str(file), str(kept))
                    moved.append((kept, file))
        for output, _ in snapshots:
            output.items.clear()
        return PreviousOutputs(snapshots, moved, backup)

    def _execute_artefact_node(
        self, node: ArtefactNode, args: tuple, kwargs: dict, render: bool
    ) -> dict:
        """Execute a single artefact node and return child tasks.

        Returns:
            Dictionary of child task names to TaskNode objects.
        """
        # Process incoming data
        for arg in args:
            if (
                isinstance(arg, Artefact)
                and node.name == arg.get_name()
                and node.check_type(type(arg))
            ):
                self._check_existing(node, arg)
        self._name_new_items(node, args)
        folder = kwargs.get("value")
        if folder:
            for item in node.items.values():
                item.finalise(Path(str(folder)), node.name)

        # Mark as READY even if no items matched — parent task has completed
        if node.status == NodeStatus.NOT_READY:
            node.status = NodeStatus.READY

        # Save results
        self.save_run(
            kwargs.get("key", ""), kwargs.get("value", ""), artefact_node=node
        )

        # Update visualization
        self._update_node_status(node, True)
        self.render("workflow_run", file=kwargs.get("value", ""), render=render)

        # Collect child tasks
        children = self._get_node_children(node)
        return {child.name: child for child in children if isinstance(child, TaskNode)}

    def _get_node_children(
        self, node: TaskNode | ArtefactNode
    ) -> list[TaskNode | ArtefactNode]:
        """Get all children of a node."""
        return self.node_manager.get_children(node)

    def _update_node_status(self, node: TaskNode | ArtefactNode, success: bool):
        """Update node visualization status based on execution result."""
        color = self.COLOR_SUCCESS if success else self.COLOR_FAILURE
        self.node_manager.set_node_attr(
            str(node.name), color=color, fontcolor=self.COLOR_FONT
        )

    def _check_task_ready(
        self, task_node: TaskNode, single: bool = False
    ) -> NodeStatus:
        """Check if a task node is ready to execute.

        A task is ready when all its parent artefact nodes have READY status.
        In a ``single`` run (the task alone, on saved results), a many input
        (``name+``) that is not ready does not hold it back: saved results keep
        no node for an output that was empty, so the input is taken as empty.

        Args:
            task_node: The task node to check.
            single: Whether the task runs alone.

        Returns:
            The updated status of the task node.
        """
        parents = self.node_manager.get_parents_artefact(task_node)
        optional = task_node.get_task().many_inputs if single else set()
        if all(
            parent.status == NodeStatus.READY or parent.name in optional
            for parent in parents
        ):
            task_node.status = NodeStatus.READY
        return task_node.status

    def _check_tasks_ready(self, task_nodes: list[TaskNode]) -> list[TaskNode]:
        """Filter task nodes to return only those that are ready to execute.

        Args:
            task_nodes: List of task nodes to check.

        Returns:
            List of task nodes that have READY status.
        """
        ready_tasks: list[TaskNode] = list()
        ready_tasks = [
            task_node
            for task_node in task_nodes
            if self._check_task_ready(task_node) == NodeStatus.READY
        ]
        return ready_tasks

    def _name_new_items(self, node: ArtefactNode, results: tuple) -> None:
        """Give automatically identified items in ``node`` their final ids.

        A lone item takes the node's name; otherwise items are numbered
        ``node-1``, ``node-2``... skipping ids already in use. Ids that were
        loaded or chosen explicitly never change, so existing references hold.
        ``results`` is everything the task produced, so references to a renamed
        item from its siblings are updated too.
        """
        fresh = [
            item for item in node.items.values() if getattr(item, "_auto_id", False)
        ]
        if not fresh:
            return
        fresh_objects = {id(item) for item in fresh}
        taken = {
            item.id for item in node.items.values() if id(item) not in fresh_objects
        }
        renamed: dict[str, str] = {}
        number = 1
        for item in fresh:
            if len(node.items) == 1:
                new_id = node.name
            else:
                while f"{node.name}-{number}" in taken:
                    number += 1
                new_id = f"{node.name}-{number}"
            taken.add(new_id)
            renamed[item.id] = new_id
        for result in results:
            if not isinstance(result, Artefact):
                continue
            if isinstance(result.parents, str):
                result.parents = renamed.get(result.parents, result.parents)
            else:
                result.parents = [
                    renamed.get(parent, parent) for parent in result.parents
                ]
        ordered = list(node.items.values())
        for item in fresh:
            item.id = renamed[item.id]
            item._auto_id = False
        node.items.clear()
        node.items.update({item.id: item for item in ordered})

    def _check_existing(self, node: ArtefactNode, new_item: Artefact) -> None:
        """Check if an identical item already exists in the artefact node.

        If an identical item is found, update the existing item with the new item's ID.
        If no identical item is found, add the new item to the artefact node.

        Args:
            node: The artefact node to check.
            new_item: The new data item to check or add.
        """
        items = node.items
        for existing_id, existing_item in items.items():
            if self._is_identical_item(existing_item, new_item):
                new_item.id = existing_item.id
                # Still provisional if the replaced item had not been named yet.
                new_item._auto_id = getattr(existing_item, "_auto_id", False)
                items[existing_id] = new_item
                return

        # No identical item found, add as new
        node.add_item(new_item)

    def _is_identical_item(self, original_item: Artefact, new_item: Artefact) -> bool:
        """Check if two data items are identical.

        Compares both parent relationships and serialized data attributes.
        """
        if set(new_item.parents) != set(original_item.parents):
            return False

        return self._compare_serialized_data(original_item, new_item)

    def _compare_serialized_data(
        self, original_item: Artefact, new_item: Artefact
    ) -> bool:
        """Compare serialized data of two items, ignoring IDs and parents."""
        temp_original = self._prepare_for_comparison(copy.deepcopy(original_item))
        temp_new = self._prepare_for_comparison(copy.deepcopy(new_item))

        return json.dumps(temp_original, sort_keys=True) == json.dumps(
            temp_new, sort_keys=True
        )

    def _prepare_for_comparison(self, item: Artefact) -> dict:
        """Prepare data item for comparison by normalizing and removing metadata."""
        serialized = item.serialize()
        serialized.pop("parents", None)
        serialized.pop("id", None)

        # Normalize string data for comparison
        if isinstance(serialized.get("data"), str):
            serialized["data"] = serialized["data"].strip().lower()

        return serialized

    def _apply_task_run_overrides(self, task: Task, overrides: dict) -> None:
        """Apply runtime CLI overrides to a task before execution."""
        if not overrides:
            return
        merged_overrides = self._merge_task_params(task.name, dict(overrides))
        for key, value in merged_overrides.items():
            setattr(task, key, value)

    def _run_task(self, task_node: TaskNode, **kwargs) -> list:
        """Execute a task node and return its output results.

        Prepares inputs from parent artefact nodes, runs the task, and collects
        all output data items.

        Args:
            task_node: The task node to execute.
            **kwargs: Additional execution parameters.

        Returns:
            List of Artefact objects produced by the task execution.

        Raises:
            TypeError: If the node does not contain a valid Task.
        """
        task = task_node.get_task()
        if not isinstance(task, Task):
            raise TypeError(f"Node {task_node.name} is not a Task")
        logger.info("Attempting to run task: %s", task.name)
        self._apply_task_run_overrides(task, kwargs.get("task_overrides", {}))
        parents = self.node_manager.get_parents_artefact(task_node)
        entries = task.prepare_inputs(parents)
        results = list()
        if len(entries) == 0:
            # Normal when, say, a detector found no stamps for a stamp reader.
            logger.debug("Skipping %s: it has nothing to read.", task.name)
            return results
        # Inside an overall bar a per-task bar would only add noise.
        listed = (
            entries
            if self._run_progress
            else track(
                entries,
                total=len(entries),
                description=f"Running {task.name}",
            )
        )
        try:
            with change_dir(self.path):
                for entry in listed:
                    if not isinstance(entry, list):
                        entry = list(entry)
                    entry_result = self._execute_entries(entry, task)
                    results.extend(entry_result)
        finally:
            # A task that fails leaves track()'s generator, and its refresh
            # thread, open. Closing it now stops the thread at once; left to
            # the garbage collector it can deadlock with the bar's own lock.
            if listed is not entries:
                listed.close()
        return results

    def _execute_entries(self, entries: list[Artefact], task: Task) -> list[Artefact]:
        """Execute a task with the given input entries.

        Runs the task with the provided data entries, sets parent relationships
        on output items, and handles any execution errors.

        Args:
            entries: List of input Artefact objects for the task.
            task: The task to execute.

        Returns:
            List of Artefact objects produced by the task, with parent relationships set.
        """
        output: Artefact | list[Artefact] | None = task.run(*entries)
        try:
            if output is None:
                return list()
            if not isinstance(output, list):
                output = [output]
            for result in output:
                result.set_parents(flatten_entry(entries))
            return output
        except Exception as e:
            logger.error(
                "Error executing entries for task %s: %s (entries: %s)",
                task.name,
                e,
                entries,
                exc_info=True,
            )
            return list()

    def _merge_task_params(self, task_name: str, kwargs: dict) -> dict:
        """Merge task-specific parameters with provided kwargs."""
        task_params = self.data.get(task_name, dict()).get("params", dict())
        return task_params | kwargs

    def ensemble(self, folder: list[Path], output: str | Path):
        """Create ensembled files from source folders.

        Delegates to EnsembleProcessor for the actual ensemble logic.

        Args:
            folder: List of source folders containing collectra results
            output: Output folder path for ensembled results
        """
        from collectra.pipelines.ensemble import EnsembleProcessor

        self._ensure_workflow_connected()
        processor = EnsembleProcessor(
            node_manager=self.node_manager,
            ext=self.ext,
            name=self.name,
            version=self.version,
        )
        processor.ensemble(folder, Path(output))

    @property
    def metadata(self) -> dict:
        """The pipeline's declaration, as it is written at the top of pipeline.yaml.

        Returns:
            The pipeline entry (``{name: {type, ext, version, ...}}``), or for a
            file that still uses the deprecated form, its metadata block.
        """
        if self._legacy_declaration:
            return {self.PIPELINE_METADATA_KEY: self.pipeline_metadata.copy()}
        extras = {
            key: value
            for key, value in self.pipeline_metadata.items()
            if key not in ("name", "ext", "version")
        }
        cls = type(self)
        declared_type = (
            "collectra.Pipeline"
            if cls is Pipeline
            else f"{cls.__module__}.{cls.__qualname__}"
        )
        return {
            self.name: {
                "type": declared_type,
                "ext": self.ext,
                "version": self.version,
                **extras,
            }
        }

    def gui_graph(self) -> dict:
        """Return the live workflow graph in the shape expected by the GUI."""
        self._ensure_workflow_connected()
        nodes = []
        for name in self.node_manager.get_node_names():
            node = self.node_manager.resolve_node(name)
            inputs = list(self.node_manager.flow.predecessors(name))
            outputs = list(self.node_manager.flow.successors(name))
            params = {}

            if isinstance(node, TaskNode):
                task = node.get_task()
                detail = task.get_class_path()
                params = getattr(task, "params", {})
                node_type = "Task"
                types = []
            else:
                types = sorted(type_.get_class_path() for type_ in node.types)
                detail = ", ".join(types)
                node_type = "Artefact"

            nodes.append(
                {
                    "id": name,
                    "label": name,
                    "nodeType": node_type,
                    "types": types,
                    "detail": detail,
                    "inputs": inputs,
                    "outputs": outputs,
                    "params": params,
                }
            )

        edges = [
            {"source": source, "target": target}
            for source, target in self.node_manager.flow.edges
        ]
        return {"nodes": nodes, "edges": edges, "ext": self.ext}

    def save(self, task_name: str | None = None):
        """Save the workflow configuration to pipeline.yaml."""
        with change_dir(self.path):
            # Pull updated data from file if it exists to ensure we don't overwrite changes
            data_diff: dict | None = None
            if Path(self.PIPELINE_FILE).exists():
                with open(self.PIPELINE_FILE, "r") as f:
                    file_data = yaml.safe_load(f) or dict()
                    file_data.pop(self.PIPELINE_METADATA_KEY, None)
                    if self.name not in self.data:
                        file_data.pop(self.name, None)  # the pipeline's own entry
                # compare diffs between current data and file data, prioritizing file data for any keys that exist in both
                data_diff = dict()
                for key, data in file_data.items():
                    if key != task_name and file_data[key] != self.data.get(key, None):
                        data_diff[key] = data
            data_to_save = (
                self.data | data_diff if data_diff and len(data_diff) > 0 else self.data
            )
            config = self.metadata | data_to_save
            self._write_pipeline_config(config)

    def _write_pipeline_config(self, config: dict):
        """Write pipeline configuration to YAML file."""
        write_yaml(config, self.PIPELINE_FILE)

    def _get_io_list(self, io: list | str) -> list:
        """Convert an IO specification to a list format.

        Args:
            io: Either a single string or a list of IO identifiers.

        Returns:
            List containing the IO identifier(s).
        """
        return [io] if isinstance(io, str) else io

    @staticmethod
    def _input_names(task: Task, specs: list) -> list:
        """The node names of a task's inputs, without the many mark (``name+``).

        Raises a ValueError if the task is given a many input it cannot take.
        """
        names = []
        for spec in specs:
            name, many = split_input(spec)
            if many and not task.accepts_many:
                raise ValueError(
                    f"Task {task.name!r} ({type(task).__name__}) cannot take a list "
                    f"of artefacts for input {spec!r}: remove the {MANY!r} to run "
                    f"it once for each {name}"
                )
            names.append(name)
        return names

    def _check_task_io(self, io_type: str, task: Task, task_config: dict) -> list:
        """Extract IO node information from task configuration.

        Args:
            io_type: Either 'input' or 'output'.
            task: The task object.
            task_config: Configuration dictionary for the task.

        Returns:
            List of tuples containing (node_name, types).
        """
        if io_type not in task_config:
            return list()

        param_types = list(
            unpack_types(
                task.run, get_param_types if io_type == "input" else get_return_type
            ).items()
        )
        io = self._get_io_list(task_config.get(io_type, []))
        if io_type == "input":
            io = self._input_names(task, io)
        nodes: list = list()
        for item in io:
            for _, types in param_types:
                if not isinstance(types, tuple):
                    types = (types,)
                nodes.append((item, types))
        return nodes

    def _check_data_assignment(self, collectra_data: dict, data: dict) -> dict:
        """Check and resolve data references in configuration.

        If a value references another key in collectra_data, replace it with
        the actual value. A key that is a task or resource (it has a ``type``) is
        left as its name: such a value names it, as ``tools`` or ``answer_from``
        does.

        Args:
            collectra_data: The main workflow data dictionary.
            data: The dictionary to check for references.

        Returns:
            Updated data dictionary with resolved references.
        """
        for key, value in data.items():
            if isinstance(value, str) and value in collectra_data:
                target = collectra_data[value]
                if not (isinstance(target, dict) and "type" in target):
                    data[key] = target
        return data

    def connect(self):
        """Initialise the DAG representing the workflow. Preparing it for execution."""
        relations: dict[str, dict] = dict()
        with change_dir(self.path):
            self._build_nodes_and_relations(relations)
            self._create_graph_edges(relations)
            for node in self.node_manager.get_task_nodes():
                node.get_task().validate_resources(self.resources)

    def resource(self, name: str):
        """The resource declared under ``name`` (available once connected)."""
        try:
            return self.resources[name]
        except KeyError:
            raise KeyError(
                f"No resource named {name!r}. Available: "
                f"{', '.join(sorted(self.resources)) or 'none'}"
            ) from None

    def _build_nodes_and_relations(self, relations: dict):
        """Build workflow nodes and track their relationships."""
        for name, value in self.data.items():
            data = copy.deepcopy(value)
            if not isinstance(data, dict) or "type" not in data:
                continue

            cls_ = self._load_type(data.pop("type"))
            data = self._check_data_assignment(self.data, data)
            if issubclass(cls_, Resource):
                # Kept by name, reused across connects, and never a graph node.
                if type(self.resources.get(name)) is not cls_:
                    self.resources[name] = cls_(name, **data)
                continue
            obj = self._create_or_reuse_object(name, cls_, data)

            if isinstance(obj, Task):
                self._process_task_node(obj, data, relations)
            else:
                self.node_manager.add_artefact_node(name, obj=obj)

    @staticmethod
    def _load_type(type_name: str) -> type:
        """The class an entry's ``type`` names, saying what to install when its package is missing."""
        try:
            return load_class_from_string(type_name)
        except ModuleNotFoundError as error:
            missing = registry.not_installed(type_name)
            if missing is None or error.name != type_name.partition(".")[0]:
                raise
            raise missing from error

    def _create_or_reuse_object(self, name: str, cls_: type, data: dict):
        """Create new object or reuse existing task from graph."""
        existing_task = self.node_manager.try_resolve_existing_task(name, cls_)
        if existing_task is not None:
            return existing_task
        return cls_(name, **data)

    def _process_task_node(self, task: Task, data: dict, relations: dict):
        """Process a task node by adding it to the graph and tracking IO."""
        task_key = task.name
        task.pipeline = self
        relations[task_key] = {
            "input": self._input_names(task, self._get_io_list(data.get("input", []))),
            "output": self._get_io_list(data.get("output", [])),
        }
        self.node_manager.add_task_node(task_key, task)

        # Add artefact nodes for task inputs and outputs
        ios = self._extract_task_io_nodes(task, data)
        for io_key, io_types in ios:
            self.node_manager.add_artefact_node(io_key, types=list(io_types))

    def _extract_task_io_nodes(
        self, task: Task, task_config: dict
    ) -> list[tuple[str, tuple]]:
        """Extract input and output node information from task configuration."""
        ios = []
        ios.extend(self._check_task_io("input", task, task_config))
        ios.extend(self._check_task_io("output", task, task_config))
        return ios

    def _create_graph_edges(self, relations: dict):
        """Create edges in the workflow graph based on task relationships."""
        for task_name, io in relations.items():
            inputs = io.get("input", [])
            outputs = io.get("output", [])

            for input_node in inputs:
                if self.node_manager.has_node(input_node):
                    self.node_manager.add_edge(input_node, task_name)

            for output_node in self._get_io_list(outputs):
                if self.node_manager.has_node(output_node):
                    self.node_manager.add_edge(task_name, output_node)

    def render(self, dest: str | Path = "", file="", render=False) -> None:
        """Render the workflow graph as an SVG visualization.

        Args:
            dest: Destination path for the rendered file.
            file: Optional file being processed (shown in title).
            render: Whether to actually render (allows conditional rendering).
        """
        if not render:
            return

        self._ensure_workflow_connected()
        visual_graph = self._prepare_graph_for_visualization()
        dot_str = self._generate_dot_string(visual_graph, file)

        dest_path = Path(dest) if dest else self.path / "workflow"
        graphviz.Source(dot_str).render(filename=dest_path, format="svg", cleanup=True)
        time.sleep(0.1)  # Brief pause for file system

    def _prepare_graph_for_visualization(self) -> nx.DiGraph:
        """Prepare a copy of the graph for visualization.

        Removes internal node objects that shouldn't be visualized.
        """
        visual_graph = self.node_manager.copy_graph()
        for node_id in visual_graph.nodes:
            node_data = visual_graph.nodes[node_id]
            if "node" in node_data:
                del node_data["node"]
        return visual_graph

    def _generate_dot_string(self, graph: nx.DiGraph, file: str = "") -> str:
        """Generate DOT format string from graph.

        Args:
            graph: The networkx graph to convert.
            file: Optional file name to include in graph title.

        Returns:
            DOT format string representation of the graph.
        """
        dot_str = nx.nx_pydot.to_pydot(graph).to_string()

        if file:
            title = f"{self.name} Workflow - Processing: {file}"
            dot_str = dot_str.replace(
                "{", f'{{\nlabel="{title}";\nlabelloc="t";\nfontsize=20;\n\n', 1
            )

        return dot_str


# The class was called ``Collectra`` before it became ``Pipeline``; the old name
# still works so existing scripts keep running.
Collectra = Pipeline
