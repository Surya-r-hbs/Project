from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from ...models.bounding_box import BoundingBox
from ...models.detection import Detection
from ...models.tracker_detection import TrackerDetection


if TYPE_CHECKING:
    from yolox.tracker.byte_tracker import STrack


BYTETRACK_DETECTION_SIZE = 6


def detections_to_bytetrack(
    detections: Sequence[Detection],
) -> np.ndarray:
    """
    Convert SDK Detection objects into the NumPy format expected
    by the ByteTrack implementation.

    Returns
    -------
    np.ndarray
        Shape: (N, 6)

        Columns:
        [x1, y1, x2, y2, confidence, class_id]
    """

    if not detections:
        return np.empty(
            (0, BYTETRACK_DETECTION_SIZE),
            dtype=np.float32,
        )

    return np.asarray(
        [
            [
                detection.bbox.x1,
                detection.bbox.y1,
                detection.bbox.x2,
                detection.bbox.y2,
                detection.confidence,
                detection.class_id,
            ]
            for detection in detections
        ],
        dtype=np.float32,
    )


def bytetrack_to_tracker_detections(
    tracks: Sequence["STrack"],
) -> tuple[TrackerDetection, ...]:
    """
    Convert ByteTrack STrack objects into SDK
    TrackerDetection objects.
    """

    tracker_detections: list[TrackerDetection] = []

    for track in tracks:
        x1, y1, x2, y2 = track.tlbr

        tracker_detections.append(
            TrackerDetection(
                track_id=int(track.track_id),
                bbox=BoundingBox(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                ),
                confidence=float(track.score),
                age=int(
                    getattr(
                        track,
                        "tracklet_len",
                        0,
                    )
                ),
                lost_frames=0,
            )
        )

    return tuple(tracker_detections)