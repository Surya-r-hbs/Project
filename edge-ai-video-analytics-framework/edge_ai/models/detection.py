from __future__ import annotations

from dataclasses import dataclass

from .bounding_box import BoundingBox

@dataclass(slots=True, frozen=True)
class Detection:
    """
    SDK Representations of a detector output.

    A detection represents one object detected in a frame.
    """

    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox