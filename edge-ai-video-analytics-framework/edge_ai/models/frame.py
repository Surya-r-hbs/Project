from __future__ import annotations

from dataclasses import dataclass

import numpy as np

@dataclass(slots=True, frozen=True)
class Frame:
    """
    Immutable video frame representation.

    Contains the image together with the camera source,
    sequential frame identifier, and capture timestamp.
    """

    camera_id: str
    frame_id: int
    timestamp: float
    image: np.ndarray

    @property
    def width(self) -> int:
        """
        Return frame width in pixels.
        """
        return int(self.image.shape[1])
    
    @property
    def height(self) -> int:
        """
        Return frame height in pixels.
        """
        return int(self.image.shape[0])
