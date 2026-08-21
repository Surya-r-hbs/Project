from __future__ import annotations

from dataclasses import dataclass

from ..models.frame import Frame
from ..models.track import Track


@dataclass(slots=True, frozen=True)
class AnalyticsContext:
    """
    Immutable context passed to analytics modules.

    Contains the current video frame and the tracks produced by the tracking stage.
    """

    frame: Frame
    tracks: tuple[Track, ...]