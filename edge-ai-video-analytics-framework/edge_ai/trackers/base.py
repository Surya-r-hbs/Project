from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from ..models.detection import Detection
from ..models.track import Track


class TrackerBase(ABC):
    """
    Base interface for all object trackers.

    A tracker associates detections across frames and returns
    persistent SDK Track objects.
    """

    @abstractmethod
    def track(
        self,
        detections: Sequence[Detection],
    ) -> tuple[Track, ...]:
        """
        Associate detections with existing tracks.

        Parameters
        ----------
        detections:
            Detections produced by the detector for the
            current frame.

        Returns
        -------
        tuple[Track, ...]
            Active tracks for the current frame.
        """
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        """
        Reset all internal tracking state.
        """
        raise NotImplementedError