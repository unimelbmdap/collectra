"""A task that runs offline and quickly, for trying a pipeline in the builder tests."""

from collectra.tasks.base import Task
from collectra.types.images import Image
from collectra.types.texts import Text


class MeasureImage(Task):
    """Give an image's size, as width x height."""

    def run(self, image: Image) -> Text:
        width, height = image.pil().size
        return Text(name=self.get_output_name(), data=f"{width} x {height}")


class FailToMeasure(Task):
    """Always fails, to show how a run reports a task's error."""

    def run(self, image: Image) -> Text:
        raise RuntimeError("the ruler is missing")
