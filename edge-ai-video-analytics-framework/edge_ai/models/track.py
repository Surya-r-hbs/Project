from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Mapping

from .detection import Detection
from .bounding_box import BoundingBox

@dataclass(slots=True, frozen=True)
class Track:
    """
    SDK representation of a tracked object.

    A Track combines a persistent tracker ID with the
    detector output associated with the current frame.
    """

    track_id: int

    detection: Detection

    age: int = 0

    lost_frames: int = 0

    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def bbox(self) -> BoundingBox:
        """
        Return the current Bouding Box.
        """
        return self.detection.bbox

    @property
    def class_id(self) -> int:
        """
        Return the detected class ID.
        """
        return self.detection.class_id
    
    @property
    def class_name(self) -> str:
        """
        Return the detected class name.
        """
        return self.detection.class_name
    
    @property
    def confidence(self):
        """
        Return the detector confidence.
        """
        return self.detection.confidence
    
    @classmethod
    def from_detection(cls, track_id: int, detection: Detection) -> "Track":
        """
        Create a Track from a tracker ID and detector Output.
        """
        return cls(
            track_id=track_id,
            detection=detection,
        )