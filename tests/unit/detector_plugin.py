"""A detector that runs offline, for testing what every object detector shares."""

import logging
import sys
from pathlib import Path
from typing import ClassVar

from collectra.tasks.object_detection.base import ObjectDetector
from collectra.types.images import Image, ImageCrop

# Like Ultralytics' logger: its handler keeps the stdout of when it was made.
LOGGER = logging.getLogger("scripted-detector")
LOGGER.addHandler(logging.StreamHandler(sys.stdout))
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False


class Scripted(ObjectDetector):
    """Finds the boxes ``FOUND`` gives for each image's file name, as
    ``(label, x_center, y_center, width, height, confidence)``; boxes less sure
    than the threshold are left out, as a real detector does."""

    FOUND: ClassVar[dict[str, list[tuple]]] = {}
    THRESHOLDS: ClassVar[list[float]] = []  # the threshold of each run
    FOLDERS: ClassVar[list[Path]] = []  # the working folder of each model load
    RESOLUTIONS: ClassVar[list[int | None]] = []  # the image size of each run

    def _init_model(self) -> None:
        type(self).FOLDERS.append(Path.cwd())

    def run(self, image: Image) -> list[ImageCrop]:
        type(self).THRESHOLDS.append(self.threshold)
        type(self).RESOLUTIONS.append(self.inference_resolution)
        print("Found some objects in the image.")  # as the real detectors do
        LOGGER.info("0: 640x512 137 tables, 21.5ms")  # as Ultralytics does
        return [
            image.make_crop(x, y, w, h, confidence=confidence, name=label)
            for label, x, y, w, h, confidence in self.FOUND.get(
                image.get_path().name, []
            )
            if confidence >= self.threshold
        ]
