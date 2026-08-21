from __future__ import annotations

from dataclasses import dataclass

from .detection import Detection
from .tracker_detection import TrackerDetection


@dataclass(slots=True, frozen=True)
class MatchedDetection:
    """
    Represents the result of associating a tracker output with its corresponding detector output.

    Association strategies such as IoU, Re-ID, and Hybrid produce this object.

    The tracker implementation converts the matched result into the final SDK Track model.
    """

    tracker: TrackerDetection

    detection: Detection

    score: float