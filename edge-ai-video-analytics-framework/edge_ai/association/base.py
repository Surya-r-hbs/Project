from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from ..models.detection import Detection
from ..models.matched_detection import MatchedDetection
from ..models.tracker_detection import TrackerDetection


class AssociationBase(ABC):
    """
    Base interface for detection-to-track association strategies.

    An association strategy matches tracker outputs with the original detections and produces MatchedDetection objects.
    """

    @abstractmethod
    def associate(
        self,
        tracker_tracks: Sequence[TrackerDetection],
        detections: Sequence[Detection],
    ) -> tuple[MatchedDetection, ...]:
        """
        Associate tracker outputs with detector outputs.

        Parameters

        tracker_tracks:
            Tracker outputs converted into the SDK's TrackerDetection representation.

        detections:
            Original detector outputs for the current frame.

        Returns

                tuple[MatchedDetection, ...]
            Successfully associated tracker/detection pairs.
        """
        raise NotImplementedError