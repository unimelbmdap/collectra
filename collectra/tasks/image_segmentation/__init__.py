"""Image segmentation tasks; model backends are imported only on execution."""

from .rfdetr import ImageSegmentationRFDETR, ImageSegmenterRFDETR
from .sam3 import ImageSegmentationSam3, ImageSegmenterSam3

__all__ = [
    "ImageSegmenterSam3",
    "ImageSegmenterRFDETR",
    # The former names.
    "ImageSegmentationSam3",
    "ImageSegmentationRFDETR",
]
