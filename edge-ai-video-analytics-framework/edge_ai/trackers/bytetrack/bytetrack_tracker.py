from __future__ import annotations

from collections.abc import Sequence

from .byte_tracker import BYTETracker

from ...association.base import AssociationBase
from ...models.detection import Detection
from ...models.track import Track
from ..base import TrackerBase
from .converter import (
    bytetrack_to_tracker_detections,
    detections_to_bytetrack,
)


class ByteTrackTracker(TrackerBase):
    """
    SDK wrapper around the ByteTrack implementation.

    ByteTrack-specific data conversion is isolated in the
    converter module.

    Detection-to-track association is delegated to the
    configured AssociationBase implementation.
    """

    def __init__(
        self,
        tracker: BYTETracker,
        association: AssociationBase,
    ) -> None:
        self._tracker = tracker
        self._association = association

    def track(
        self,
        detections: Sequence[Detection],
    ) -> tuple[Track, ...]:
        """
        Update ByteTrack with the current frame detections.
        """

        bt_detections = detections_to_bytetrack(
            detections
        )

        active_tracks = self._tracker.update(
            bt_detections
        )

        tracker_detections = (
            bytetrack_to_tracker_detections(
                active_tracks
            )
        )

        matched = self._association.associate(
            tracker_detections,
            detections,
        )

        return tuple(
            Track.from_detection(
                track_id=match.tracker.track_id,
                detection=match.detection,
            )
            for match in matched
        )

    def reset(self) -> None:
        """
        Reset all internal ByteTrack state.
        """

        self._tracker.reset()