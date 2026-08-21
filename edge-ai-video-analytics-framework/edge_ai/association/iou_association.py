from __future__ import annotations

from collections.abc import Sequence

from edge_ai.association.base import AssociationBase
from edge_ai.models.detection import Detection
from edge_ai.models.matched_detection import MatchedDetection
from edge_ai.models.tracker_detection import TrackerDetection

class IoUAssociation(AssociationBase):
    """
    Association tracker outputs with detections using greedy IoU matching.
    
    The association process:

        TrackerDetection
              ↓
        Compare IoU with
        available detections
              ↓
        Select best detection
              ↓
        Check IoU threshold
              ↓
        MatchedDetection
    
    """


    def __init__(
        self,
        iou_threshold: float = 0.5,
    ) -> None:
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError(
                "iou_threshold must be between 0.0 and 1.0"
            )

        self._iou_threshold = iou_threshold

    @property
    def iou_threshold(self) -> float:
        """
        Return the configured IoU threshold.
        """
        return self._iou_threshold

    def associate(
        self,
        tracker_detections: Sequence[TrackerDetection],
        detections: Sequence[Detection],
    ) -> tuple[MatchedDetection, ...]:
        """
        Associate tracker detections with detector detections using greedy IoU matching.

        Each detector result can be assigned to at most one tracker.
        """

        if not tracker_detections or not detections:
            return ()

        matched: list[MatchedDetection] = []

        used_detections: set[int] = set()

        for tracker in tracker_detections:
            best_detection: Detection | None = None
            best_index = -1
            best_score = 0.0

            for index, detection in enumerate(detections):

                if index in used_detections:
                    continue

                score = tracker.bbox.iou(
                    detection.bbox
                )

                if score > best_score:
                    best_score = score
                    best_detection = detection
                    best_index = index

            if (
                best_detection is None
                or best_score < self._iou_threshold
            ):
                continue

            used_detections.add(best_index)

            matched.append(
                MatchedDetection(
                    tracker=tracker,
                    detection=best_detection,
                    score=best_score,
                )
            )

        return tuple(matched)