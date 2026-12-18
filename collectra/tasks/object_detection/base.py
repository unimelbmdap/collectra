"""What every object detector has in common.

The detectors (RF-DETR, DETR, and YOLO in collectra_yolo) share their settings, the way a setting
given for one run beats the task's own, how old option names are still read,
how a device is chosen, and how predictions for many images are made in batches
and kept for ``run``. A backend adds only what is really its own.
"""

from __future__ import annotations

import contextlib
import io
import logging
import platform
import sys
import warnings
from pathlib import Path
from typing import Annotated, Any, ClassVar

from cappa import Arg
from pydantic import Field, PrivateAttr, field_validator, model_validator

from collectra.cli import command
from collectra.types.images import Image, ImageCrop, Orientation
from collectra.utils import threading_locked

from ..base import Task
from ..metadata import Requirement, TaskCategory
from .batching import image_cache_key

# Command-line options the detectors share. Leaving one out keeps the task's
# own setting (from pipeline.yaml, or the default).
RunResolution = Annotated[
    int | None,
    Arg(
        help="Image size in pixels to run at. Omit to use the one chosen for the task, or else the model's own."
    ),
]
TrainResolution = Annotated[
    int | None,
    Arg(help="Image size in pixels to train at. Omit to use the task's setting."),
]


def _relative_to(path: Path, folder: Path) -> str:
    """``path`` from inside ``folder``, if it is there."""
    return str(path.relative_to(folder)) if path.is_relative_to(folder) else str(path)


@contextlib.contextmanager
def _quietly():
    """Hide what a detector prints, and logs below a warning, such as
    Ultralytics' line for each image: its handler writes to the stdout of when
    it was made, so only switching logging off hides it. Warnings still show."""
    kept = logging.root.manager.disable
    logging.disable(max(kept, logging.INFO))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        logging.disable(kept)


RESULT_INDENT = " " * 4  # of the line of results under each file name


def report_detections(image: Image, detections: list[ImageCrop]) -> None:
    """Say what was found in ``image``: its file name on one line, then under
    it each class with its count, and the range of confidences when the model
    gives them."""
    from collections import Counter

    from rich.console import Console
    from rich.text import Text

    line = Text()
    name = Path(str(image.get_path())).name
    if not detections:
        line.append("! ", style="yellow")
        line.append(name, style="bold")
        line.append(f"\n{RESULT_INDENT}No objects found", style="yellow")
    else:
        line.append("✓ ", style="green")
        line.append(name, style="bold")
        line.append(f"\n{RESULT_INDENT}")  # the results go under the file name
        counts = Counter(crop.name for crop in detections)
        for index, (label, count) in enumerate(counts.most_common()):
            if index:
                line.append(", ")
            line.append(str(count), style="bold cyan")
            line.append(f" {label}")
        confidences = [
            crop.confidence for crop in detections if crop.confidence is not None
        ]
        if confidences:
            line.append(
                f"  · confidence {min(confidences):.2f}–{max(confidences):.2f}",
                style="dim",
            )
    # Rendered here, but written to the stdout of the moment: a live progress
    # bar puts a proxy there that prints above the bar (a Console would write
    # past it, under the bar), and ``_quietly`` puts a buffer there.
    console = Console(soft_wrap=True)
    with console.capture() as captured:
        console.print(line)
    sys.stdout.write(captured.get())


Threshold = Annotated[
    float | None,
    Arg(
        help="Minimum confidence for a detection, from 0 to 1. Omit to use the task's setting."
    ),
]
Epochs = Annotated[
    int | None, Arg(help="Number of training epochs. Omit to use the task's setting.")
]
Batch = Annotated[
    int | None,
    Arg(help="Training batch size. Omit to use the task's setting."),
]
LearningRate = Annotated[
    float | None, Arg(help="Learning rate. Omit to use the task's setting.")
]
WeightDecay = Annotated[
    float | None,
    Arg(help="Weight decay used for regularization. Omit to use the task's setting."),
]


class ObjectDetector(Task):
    """Settings and behaviour shared by all object detectors.

    A backend overrides a default where its own library needs another value.
    Names that used to be accepted (``imgsz``) are still read, with a warning.
    """

    resolution: int = Field(
        default=1280,
        gt=0,
        description="The image size, in pixels, the model works at. Training "
        "uses it. Running uses it only when it is set, so a model keeps the "
        "size it was trained at unless asked for another.",
    )
    threshold: float = Field(
        default=0.25,
        ge=0,
        le=1,
        description="How sure the model must be, from 0 to 1, for a region "
        "to be kept.",
    )
    epochs: int = Field(
        default=100,
        ge=1,
        description="How many times training goes through all the training " "images.",
    )
    batch: int = Field(
        default=4,
        ge=1,
        description="How many images training learns from at once. Lower it "
        "if training runs out of memory.",
    )
    learning_rate: float = Field(
        default=1e-4,
        gt=0,
        description="How big a step training takes each time it learns; the "
        "default suits most collections.",
    )
    weight_decay: float = Field(
        default=1e-4,
        ge=0,
        description="How strongly training is kept from fitting the training "
        "images too closely.",
    )
    orient: list[str] = Field(
        default_factory=list,
        description="The outputs whose crops are turned upright by an "
        "orientation model, so text on them reads the right way up. Each must "
        "be one of the task's outputs.",
    )
    orienter_model: str | None = Field(
        default=None,
        description="The orientation model used for orient, as a path from the "
        "pipeline's folder. Empty uses the published one, downloaded when "
        "first needed.",
    )

    # Crops oriented in one pass of the orientation model.
    ORIENT_BATCH: ClassVar[int] = 16
    # The confidence a detector runs at to be evaluated: low, so average
    # precision sees nearly every box it could find, as COCO's does.
    EVALUATION_THRESHOLD: ClassVar[float] = 0.001

    category = TaskCategory.FIND_REGIONS
    requires = (
        Requirement.install("collectra[ml]"),
        Requirement.trained_model(
            "train one in Collectra from images with the regions marked, "
            "using the task's train command"
        ),
        Requirement.gpu("training needs a GPU; running is faster with one"),
    )

    # Old name -> current name. A backend adds its own.
    RENAMED_SETTINGS: ClassVar[dict[str, str]] = {"imgsz": "resolution"}
    # Keys a pipeline entry has besides settings: they say what the task reads
    # and writes, and are not mistakes.
    WIRING: ClassVar[frozenset[str]] = frozenset({"input", "output"})

    _prefetched: dict = PrivateAttr(default_factory=dict)
    _orienter: Any = PrivateAttr(default=None)

    @field_validator("orient", mode="before")
    @classmethod
    def _orient_one_class(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value

    @model_validator(mode="before")
    @classmethod
    def _read_old_setting_names(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for old, new in cls.RENAMED_SETTINGS.items():
            if old not in data:
                continue
            if new in data:
                raise ValueError(
                    f"{cls.__name__} was given both {old!r} and {new!r}; "
                    f"use only {new!r}"
                )
            warnings.warn(
                f"{old!r} is deprecated; use {new!r} instead",
                FutureWarning,
                stacklevel=2,
            )
            data[new] = data.pop(old)
        return data

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        unknown = sorted(set(self.model_extra or {}) - self.WIRING)
        if unknown:
            known = sorted(set(type(self).model_fields) - {"pipeline", "context"})
            warnings.warn(
                f"{type(self).__name__} {self.name!r} ignores unknown "
                f"setting(s): {', '.join(unknown)}. Settings it understands: "
                f"{', '.join(known)}",
                UserWarning,
                stacklevel=2,
            )
        outputs = getattr(self, "output", None)
        outputs = [outputs] if isinstance(outputs, str) else outputs
        missing = [name for name in self.orient if outputs and name not in outputs]
        if missing:
            raise ValueError(
                f"{type(self).__name__} {self.name!r} cannot orient "
                f"{', '.join(missing)}: not among its outputs ({', '.join(outputs)})"
            )

    # --- orienting crops -------------------------------------------------------------

    def _get_orienter(self):
        """The ImageOrienter for ``orient``, made once and loaded when first needed."""
        if self._orienter is None:
            from ..machine_learning.orienters import ImageOrienter

            model = None
            if self.orienter_model:
                model = Path(self.orienter_model).expanduser()
                if not model.is_absolute() and self.pipeline is not None:
                    model = Path(self.pipeline.path) / model
            self._orienter = ImageOrienter(f"{self.name}_orienter", model=model)
        self._orienter._init_model()
        return self._orienter

    def _orient_crops(self, crops: list[ImageCrop]) -> list[ImageCrop]:
        """Orient the crops of the classes in ``orient``, in place; return ``crops``.

        The orienter sees each crop as already turned by the orientation it
        has (its image's), so the predicted turn is added to that one.
        """
        chosen = [crop for crop in crops if crop.name in self.orient]
        if not chosen:
            return crops
        orienter = self._get_orienter()
        for start in range(0, len(chosen), self.ORIENT_BATCH):
            batch = chosen[start : start + self.ORIENT_BATCH]
            for crop, turn in zip(batch, orienter._predict_batch(batch)):
                crop.orientation = Orientation(
                    (crop.orientation.value + turn.value) % 4
                )
        return crops

    # --- settings for one run -------------------------------------------------------

    @property
    def inference_resolution(self) -> int | None:
        """The size to run at, or None to let the model use its own."""
        return self.resolution if "resolution" in self.model_fields_set else None

    def _settings_for_run(self, **given: Any) -> dict[str, Any]:
        """Each value given for this run, else the task's own setting."""
        return {
            name: getattr(self, name) if value is None else value
            for name, value in given.items()
        }

    @staticmethod
    def _current_name(old: str, new: str, old_value: Any, new_value: Any) -> Any:
        """The value of an option that has been renamed, from either name."""
        if old_value is None:
            return new_value
        if new_value is not None:
            raise ValueError(f"Give {new!r}, not both {old!r} and {new!r}")
        warnings.warn(
            f"{old!r} is deprecated; use {new!r} instead", FutureWarning, stacklevel=3
        )
        return old_value

    def _select_device(self) -> str:
        import torch

        return (
            "mps"
            if platform.system() == "Darwin"
            else "cuda" if torch.cuda.is_available() else "cpu"
        )

    # --- evaluating against pages marked by hand ---------------------------------------

    @command
    def evaluate(
        self,
        inputs: Annotated[
            list[str],
            Arg(
                help="Results folders, or folders of them, whose regions were marked by hand."
            ),
        ],
        partition: Annotated[
            str,
            Arg(
                help="Only the pages of this partition, such as validation or test. Omit for all pages."
            ),
        ] = "",
        threshold: Threshold = None,
        model: Annotated[
            str,
            Arg(help="Model checkpoint to evaluate. Omit to use the task's model."),
        ] = "",
        resolution: RunResolution = None,
        output: Annotated[
            Path | None,
            Arg(help="Save the metrics to this CSV file."),
        ] = None,
        boxes: Annotated[
            Path | None,
            Arg(
                help="Save every box to this CSV file, one a row, as a true positive, "
                "a false positive or a false negative, with its page, the marked "
                "box's id, and the class it was confused with, if any."
            ),
        ] = None,
        confusion: Annotated[
            Path | None,
            Arg(
                help="Show the confusion matrix of which class each marked box was "
                "found as, and save it to this CSV file."
            ),
        ] = None,
    ):
        """Score this detector against pages whose regions were marked by hand:
        mAP50, mAP50-95, precision, recall and F1, overall and for each class.

        The detector runs on each page's input image with a very low threshold,
        so that average precision sees every box it could find. Precision and
        recall count only the boxes at the task's threshold (or --threshold),
        as a run keeps them. Every object detector is scored the same way.

        --boxes and --confusion use the same boxes as precision and recall: those
        at the threshold, matched at IoU 0.5. There are no true negatives in
        object detection, as the empty background cannot be counted.
        """
        import sys

        from rich.console import Console
        from rich.markup import escape
        from rich.progress import track

        from collectra.evaluator.detection import (
            Box,
            box_outcomes,
            confusion_matrix,
            detection_metrics,
            save_outcomes_csv,
        )
        from collectra.types.base import ArtefactNode
        from collectra.utils import change_dir

        from ..machine_learning.training import (
            _file_partition,
            _pipeline_for,
            _training_files,
        )

        pipeline = _pipeline_for(self)
        nodes = pipeline.node_manager
        task_node = nodes.resolve_node(self.name)
        sources = nodes.get_parents_artefact(task_node)
        outputs = nodes.get_children_artefact(task_node)
        classes = [node.name for node in outputs]
        files = sorted(
            {
                page.resolve()
                for value in inputs
                for page in (
                    [Path(value)]
                    if Path(value).suffix == f".{pipeline.ext}"
                    else _training_files(self, [value])
                )
                if page.is_dir()
            }
        )
        if partition:
            files = [file for file in files if _file_partition(file) == partition]
        if not files:
            where = f" in partition {partition!r}" if partition else ""
            raise ValueError(f"No pages{where} found in: {', '.join(inputs)}")
        if model:
            self.model = model
        if resolution is not None:
            self.resolution = resolution

        def box(page: Path, crop: ImageCrop) -> Box:
            # In the coordinates of the file, so crops of crops compare too.
            half_width, half_height = crop.width_relative / 2, crop.height_relative / 2
            return Box(
                page=str(page),
                image=_relative_to(Path(crop.data), page),
                id=crop.id,
                label=crop.name,
                x1=crop.x_center - half_width,
                y1=crop.y_center - half_height,
                x2=crop.x_center + half_width,
                y2=crop.y_center + half_height,
                confidence=crop.confidence,
            )

        # Fixed to the real output now: the detectors' own messages are hidden below.
        console = Console(file=sys.stdout)
        gold, found = [], []
        kept_threshold = self.threshold
        self.threshold = self.EVALUATION_THRESHOLD
        self.clear_prefetch()
        missing = []  # pages without the task's input, so nothing to run on
        try:
            # As when running: the model's path is relative to the pipeline's folder.
            with change_dir(pipeline.path):
                self._init_model()
            for file in track(
                files,
                description=f"Evaluating {escape(self.name)}",
                console=console,
                transient=True,
            ):
                images = [
                    image
                    for image in ArtefactNode.batch_process(file, sources)
                    if isinstance(image, Image)
                ]
                if not images:
                    missing.append(file)
                    continue
                gold += [
                    box(file, crop)
                    for crop in ArtefactNode.batch_process(file, outputs)
                    if isinstance(crop, ImageCrop) and crop.name in classes
                ]
                for image in images:
                    # At the low threshold, a detector's count of what it found
                    # on each page is long and alarming: the table says it.
                    with change_dir(pipeline.path), _quietly():
                        crops = self.run(image)
                    found += [box(file, c) for c in crops if c.name in classes]
        finally:
            self.threshold = kept_threshold
        inputs_named = " or ".join(node.name for node in sources)
        if len(missing) == len(files):
            raise ValueError(
                f"None of the {len(files)} pages has {inputs_named}, the input of "
                f"{self.name}, so there is nothing to evaluate it on"
            )
        files = [file for file in files if file not in missing]
        threshold = kept_threshold if threshold is None else threshold
        report = detection_metrics(gold, found, threshold=threshold, classes=classes)
        report.pages = len(files)
        report.title = f"{pipeline.name} · {self.name} on {len(files)} pages" + (
            f" ({partition})" if partition else ""
        )
        if missing:
            console.print(
                f"[yellow]![/yellow] Left out {len(missing)} "
                f"page{'s' if len(missing) > 1 else ''} without "
                f"[bold]{escape(inputs_named)}[/bold], the input of {escape(self.name)}: "
                + ", ".join(escape(file.name) for file in missing[:5])
                + (" …" if len(missing) > 5 else ""),
                soft_wrap=True,
            )
        console.print(report.table())
        console.print(
            f"[green]✓[/green] mAP50 [bold]{report.map50:.3f}[/bold] · "
            f"mAP50-95 [bold]{report.map50_95:.3f}[/bold] · "
            f"precision {report.precision:.3f} · recall {report.recall:.3f} "
            f"at threshold {report.threshold:g}",
            soft_wrap=True,
        )

        def saved(what: str, path: Path) -> None:
            console.print(
                f"[green]✓[/green] Saved {what} to {escape(str(path))}", soft_wrap=True
            )

        if output is not None:
            report.save_csv(output)
            saved("the metrics", output)
        if boxes is not None:
            save_outcomes_csv(
                box_outcomes(gold, found, threshold, classes=classes), boxes
            )
            saved("every box", boxes)
        if confusion is not None:
            matrix = confusion_matrix(gold, found, threshold, classes=classes)
            console.print(matrix.table())
            matrix.save_csv(confusion)
            saved("the confusion matrix", confusion)
        return report

    # --- predicting many images at once ---------------------------------------------

    def _predict_batch(self, images: list[Image]) -> list:
        """Run the model over ``images`` together, one prediction each."""
        raise NotImplementedError

    def _before_prefetch(self) -> None:
        """Called once before a prefetch; a backend can report its settings."""

    def _prefetch_key(self, image: Image) -> tuple:
        return image_cache_key(image, self.inference_resolution)

    @threading_locked()
    def prefetch(self, entries: list[list]) -> None:
        """Run the model over many images in batches, caching results for ``run``.

        A backend that does not predict in batches (it has no ``_predict_batch``)
        does nothing here, and ``run`` predicts each image itself.
        """
        if type(self)._predict_batch is ObjectDetector._predict_batch:
            return
        self._init_model()
        images = [
            entry[0]
            for entry in entries
            if len(entry) == 1 and isinstance(entry[0], Image)
        ]
        self._prefetched = {}
        self._before_prefetch()
        for start in range(0, len(images), self.batch_size):
            batch = images[start : start + self.batch_size]
            for image, predicted in zip(batch, self._predict_batch(batch)):
                self._prefetched[self._prefetch_key(image)] = predicted

    def clear_prefetch(self) -> None:
        self._prefetched = {}

    def _take_prefetched(self, image: Image):
        """The cached prediction for ``image``, if prefetch made one."""
        return self._prefetched.pop(self._prefetch_key(image), None)

    def _init_model(self) -> None:
        raise NotImplementedError


# The former name of ObjectDetector.
ObjectDetectionTask = ObjectDetector
