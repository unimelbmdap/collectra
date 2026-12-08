__all__ = ["OCRSuraya", "LineDetectorSurya"]

from dotenv import load_dotenv
from pydantic import Field, field_validator

from collectra.tasks.base import Task
from collectra.tasks.metadata import Requirement, TaskCategory
from collectra.tasks.text_output import TextOutputTask
from collectra.types.images import Image, ImageCrop
from collectra.types.texts import Text

load_dotenv()


class OCRSuraya(TextOutputTask):
    """Read the printed text in each image with Surya OCR.

    Each image gives one Text of the output, its lines joined with new lines.
    Surya runs on this computer, with no API key and no charge, but reads
    handwriting poorly; a language model (``LLM``) reads it better.
    """

    category = TaskCategory.READ_TEXT
    requires = (
        Requirement.install("surya-ocr"),
        Requirement.gpu("much faster with a GPU or Apple silicon"),
    )
    example = """\
label_ocr:
  type: collectra.OCRSuraya
  input: label
  output: label_text
"""

    def __init__(self, name: str, **kwargs) -> None:
        """Initialize the task without loading Surya model weights."""
        super().__init__(name, **kwargs)
        self.detection_predictor = None
        self.recognition_predictor = None

    def _init_predictors(self) -> None:
        """Load Surya predictors on first use."""
        if self.detection_predictor is not None and self.recognition_predictor is not None:
            return
        from surya.detection import DetectionPredictor
        from surya.foundation import FoundationPredictor
        from surya.recognition import RecognitionPredictor

        self.detection_predictor = DetectionPredictor()
        foundation_predictor = FoundationPredictor()
        self.recognition_predictor = RecognitionPredictor(foundation_predictor)

    def input_type(self) -> type | tuple:
        """Define the expected input types for this LLM task.

        Returns:
            type | tuple: Tuple of str and Path types for text and file inputs.
        """
        return Image

    def output_type(self) -> type | tuple:
        """Define the expected output types for this LLM task.

        Returns:
            type | tuple: String type for generated text outputs.
        """
        return Text

    def run(self, *images: Image) -> list[Text]:
        """Recognize text in each image and return Text artefacts."""
        self._init_predictors()
        results: list[Text] = []
        for image in images:
            if not isinstance(image, Image):
                raise TypeError(f"image must be Image, got {type(image)}")
            predictions = self.recognition_predictor(
                [image.pil()], det_predictor=self.detection_predictor
            )
            text = "\n".join(line.text for line in predictions[0].text_lines)
            results.append(self.text_output(text))
        return results


class LineDetectorSurya(Task):
    """Find each line of text in an image with Surya's text detector.

    Each line becomes an ImageCrop of the output, so each can be read on its
    own, top to bottom.
    """

    category = TaskCategory.FIND_REGIONS
    requires = (
        Requirement.install("surya-ocr"),
        Requirement.gpu("much faster with a GPU or Apple silicon"),
    )
    example = """\
line_finder:
  type: collectra.LineDetectorSurya
  input: page
  output: line
  merge_horizontal: true
"""

    merge_horizontal: bool = Field(
        default=False,
        description="Join boxes that overlap in height into one full-width line.",
    )
    min_height: int = Field(
        default=0,
        description="An image no taller than this many pixels is kept whole, "
        "as one line. 0 never does this.",
    )

    def __init__(self, name: str, **kwargs) -> None:
        """Initialize the task without loading Surya model weights."""
        super().__init__(name, **kwargs)
        self.detection_predictor = None

    @field_validator("min_height", mode="before")
    @classmethod
    def _no_min_height_is_zero(cls, value):
        return value or 0

    def _init_predictor(self) -> None:
        """Load the Surya detection predictor on first use."""
        if self.detection_predictor is not None:
            return
        from surya.detection import DetectionPredictor

        self.detection_predictor = DetectionPredictor()

    def input_type(self) -> type | tuple:
        """Define the expected input types for this LLM task.

        Returns:
            type | tuple: Tuple of str and Path types for text and file inputs.
        """
        return Image

    def output_type(self) -> type | tuple:
        """Define the expected output types for this LLM task.

        Returns:
            type | tuple: String type for generated text outputs.
        """
        return ImageCrop

    def run(self, *images: Image) -> list[ImageCrop]:
        """Detect text lines and return their image crops."""
        self._init_predictor()
        results: list[ImageCrop] = []
        for image in images:
            if not isinstance(image, Image):
                raise TypeError(f"image must be Image, got {type(image)}")
            pil_image = image.pil()
            predictions = self.detection_predictor([pil_image])

            # Sort bounding boxes vertically
            bounding_boxes = sorted(
                [polygon_box.bbox for polygon_box in predictions[0].bboxes],
                key=lambda bbox: bbox[1],
            )

            if len(bounding_boxes) == 0 or (
                self.min_height and image.height <= self.min_height
            ):
                crop = image.make_crop(0.5, 0.5, 1.0, 1.0)
                results.append(crop)
            elif self.merge_horizontal:
                bbox = bounding_boxes[0]
                top = bbox[1]
                bottom = bbox[3]

                for bbox in bounding_boxes:
                    if bbox[1] >= bottom:
                        crop = image.make_crop_bounding_box(
                            0, top, image.width, bottom, min_height=self.min_height
                        )
                        results.append(crop)
                        top = bbox[1]
                        bottom = bbox[3]
                    else:
                        top = min(top, bbox[1])
                        bottom = max(bottom, bbox[3])

                crop = image.make_crop_bounding_box(0, top, image.width, bottom)
                results.append(crop)
            else:
                for bbox in bounding_boxes:
                    crop = image.make_crop_bounding_box(
                        *bbox, min_height=self.min_height
                    )
                    results.append(crop)

        return results
