"""What a task says about itself, beyond its settings, so it can be chosen well.

Each task class sets ``category``, ``requires`` and ``example``; with its
docstring, its settings and the types of its ``run`` method they make the
task's card (see ``collectra.cards``).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, WithJsonSchema

__all__ = ["ModelSetting", "Requirement", "RequirementKind", "TaskCategory"]

# A model setting: a pipeline file gives it as text (a file, or a model's
# name), and the task puts the loaded model in its place as it runs.
ModelSetting = Annotated[Any, WithJsonSchema({"type": "string"})]


class TaskCategory(StrEnum):
    """The kind of job a task does, in the words a curator would use."""

    FIND_REGIONS = "find regions"
    CLASSIFY = "classify"
    PREPARE_IMAGES = "prepare images"
    READ_TEXT = "read text"
    EXTRACT_FIELDS = "extract fields"
    TIDY_TEXT = "tidy text"
    OTHER = "other"


class RequirementKind(StrEnum):
    """Something a task needs before it can run, or that comes with running it."""

    TRAINED_MODEL = "trained model"
    API_KEY = "API key"
    COSTS_MONEY = "costs money"
    GPU = "GPU"
    INSTALL = "install"


class Requirement(BaseModel):
    """One thing a task needs, with a plain-language detail.

    Attributes:
        kind: What sort of thing it is.
        detail: What exactly, in plain words: the package to install, or
            how a model is trained, or what running it costs.
    """

    model_config = ConfigDict(frozen=True)

    kind: RequirementKind
    detail: str = ""

    @property
    def label(self) -> str:
        """A few words for a listing, such as ``install collectra[ml]``."""
        if self.kind == RequirementKind.INSTALL:
            return f"install {self.detail}"
        return self.kind.value

    @classmethod
    def install(cls, package: str) -> Requirement:
        """A package (or extra) that must be installed, as given to pip."""
        return cls(kind=RequirementKind.INSTALL, detail=package)

    @classmethod
    def trained_model(cls, detail: str) -> Requirement:
        """A model trained for the collection; ``detail`` says how to get one."""
        return cls(kind=RequirementKind.TRAINED_MODEL, detail=detail)

    @classmethod
    def api_key(cls, detail: str) -> Requirement:
        """A key for a hosted service; ``detail`` says which."""
        return cls(kind=RequirementKind.API_KEY, detail=detail)

    @classmethod
    def costs_money(cls, detail: str) -> Requirement:
        """Running it is charged for; ``detail`` says how."""
        return cls(kind=RequirementKind.COSTS_MONEY, detail=detail)

    @classmethod
    def gpu(cls, detail: str) -> Requirement:
        """A graphics card is needed or much faster; ``detail`` says which."""
        return cls(kind=RequirementKind.GPU, detail=detail)
