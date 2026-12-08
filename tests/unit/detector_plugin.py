"""A detector that runs offline, for testing what every object detector shares."""

from pathlib import Path
from typing import ClassVar

from collectra.tasks.object_detection.base import ObjectDetector
from collectra.types.images import Image, ImageCrop


class Scripted(ObjectDetector):
    """Finds the boxes ``FOUND`` gives for each image's file name, as
    ``(label, x_center, y_center, width, height, confidence)``; boxes less sure
    than the threshold are left out, as a real detector does."""

    FOUND: ClassVar[dict[str, list[tuple]]] = {}
    THRESHOLDS: ClassVar[list[float]] = []  # the threshold of each run
    FOLDERS: ClassVar[list[Path]] = []  # the working folder of each model load

    def _init_model(self) -> None:
        type(self).FOLDERS.append(Path.cwd())

    def run(self, image: Image) -> list[ImageCrop]:
        type(self).THRESHOLDS.append(self.threshold)
        return [
            image.make_crop(x, y, w, h, confidence=confidence, name=label)
            for label, x, y, w, h, confidence in self.FOUND.get(
                image.get_path().name, []
            )
            if confidence >= self.threshold
        ]
