"""Decode barcode payloads without a trained detector or OCR model."""

from pydantic import Field

from collectra.tasks.metadata import TaskCategory
from collectra.tasks.text_output import TextOutputTask
from collectra.types.images import Image
from collectra.types.texts import Text

__all__ = ["BarcodeReader"]


class BarcodeReader(TextOutputTask):
    """Find and decode barcodes in an image or crop, returning one Text per code.

    Reads at the input's full resolution on the CPU, with no model or API key.
    Values remain strings, retaining prefixes and leading zeros. A failed
    decode returns no artefacts, rather than a guessed or empty identifier.
    Each result records its barcode format, rotation and four corner points
    in pixels of the oriented input image (top-left, top-right, bottom-right,
    bottom-left), and links to that input through its parents.
    """

    category = TaskCategory.READ_TEXT
    example = """\
barcode_reader:
  type: collectra.BarcodeReader
  input: specimen_sheet
  output: barcode_value
"""

    try_rotate: bool = Field(
        default=True,
        description="Search for rotated barcodes, including sideways codes.",
    )
    try_invert: bool = Field(
        default=True,
        description="Also try light barcodes on dark backgrounds.",
    )

    def run(self, *images: Image) -> list[Text]:
        """Decode all supported barcode formats in each image or crop."""
        if any(not isinstance(image, Image) for image in images):
            raise TypeError("BarcodeReader inputs must be Image or ImageCrop")
        try:
            import zxingcpp
        except ImportError as error:
            raise ImportError(
                "BarcodeReader requires zxing-cpp; install it with "
                "`pip install zxing-cpp`."
            ) from error

        results = []
        for image in images:
            for barcode in zxingcpp.read_barcodes(
                image.pil(), try_rotate=self.try_rotate, try_invert=self.try_invert
            ):
                text = self.text_output(barcode.text)
                text.set_parents([image])
                text.barcode_format = str(barcode.format)
                # rotation replaced orientation in newer zxing-cpp releases.
                text.barcode_rotation = (
                    barcode.rotation
                    if hasattr(barcode, "rotation")
                    else barcode.orientation
                )
                text.barcode_position = [
                    [point.x, point.y]
                    for point in (
                        barcode.position.top_left,
                        barcode.position.top_right,
                        barcode.position.bottom_right,
                        barcode.position.bottom_left,
                    )
                ]
                results.append(text)
        return results
