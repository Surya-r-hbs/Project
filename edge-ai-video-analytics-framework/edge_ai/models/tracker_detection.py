from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .bounding_box import BoundingBox


@dataclass(slots=True, frozen=True)
class TrackerDetection:
    """
    Represents a tracker output converted into SDK format.

    This model acts as an intermediate representation between tracker implementations.
    """

    track_id: int

    bbox: BoundingBox

    confidence: float

    age: int = 0

    lost_frames: int = 0

    metadata: Mapping[str, Any] = field(
        default_factory=dict
    )