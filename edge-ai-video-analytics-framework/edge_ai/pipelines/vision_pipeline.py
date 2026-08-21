from __future__ import annotations

from ..analytics.context import AnalyticsContext
from ..detectors.base import DetectorBase
from ..sources.base import SourceBase
from ..trackers.base import TrackerBase
from .pipeline_base import PipelineBase

class VisionPipeline(PipelineBase):
    """
    Default perception pipeline.

    Flow:

        Source
            ↓
        Frame
            ↓
        Detector
            ↓
        Detection[]
            ↓
        Tracker
            ↓
        Track[]
            ↓
        AnalyticsContext
    """

    def __init__(
        self,
        source: SourceBase,
        detector: DetectorBase,
        tracker: TrackerBase,
    ) -> None:

        self._source = source
        self._detector = detector
        self._tracker = tracker

        self._opened = False

    def open(self) -> None:
        """
        Open the source and initialize the detector/tracker.
        """

        if self._opened:
            return
        
        self._source.open()

        try:
            self._detector.warmup()
        except Exception:
            self._soruce.close()
            raise

        self._opened = True

    def process_next(self) -> AnalyticsContext | None:
        """
        Process one frame.
        
        Returns None when the source reaches the end.
        """

        if not self._opened:
            raise RuntimeError(
                "VisionPipeline is not opened."
            )

        frame = self._source.read()

        if frame is None:
            return None

        detections = self._detector.detect(
            frame
        )

        tracks = self._tracker.track(
            detections
        )

        return AnalyticsContext(
            frame=frame,
            tracks=tracks,
        )

    def close(self) -> None:
        """
        Release all pipeline resources.
        """

        if not self._opened:
            return

        try:
            self._detector.close()

        finally:
            try:
                self._tracker.reset()
            finally:
                self._source.close()

        self._opened = False