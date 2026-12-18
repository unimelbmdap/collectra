"""Image-classification task implementations."""

from .huggingface import ImageClassifierHuggingFace
from .torchvision import ImageClassifierTorchvision

__all__ = [
    "ImageClassifierTorchvision",
    "ImageClassifierHuggingFace",
]
