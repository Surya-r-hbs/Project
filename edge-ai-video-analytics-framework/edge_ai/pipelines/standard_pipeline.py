from __future__ import annotations

from ..analytics.context import AnalyticsContext
from ..detectors.base import DetectorBase
from ..pipelines.pipeline_base import PipelineBase
from ..sources.base import SourceBase
from ..trackers.base import TrackerBase

class StandardPipeline(PipelineBase):
    """
    Standard frame-processing pipeline.

    Processing flow:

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
        Open the source and initialize the detector.
        """

        if self._opened:
            return

        try:
            self._source.open()
            self._detector.warmup()

            self._opened = True

        except Exception:
            self.close()
            raise

    def process_next(self) -> AnalyticsContext | None:
        """
        Process the next frame through the standard pipeline.

        Returns None when the source reaches end-of-stream.
        """

        if not self._opened:
            raise RuntimeError(
                "StandardPipeline is not open. "
                "Call open() before process_next()."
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

        Cleanup is attempted for every component even if one component raises an exception.
        """

        errors: list[Exception] = []

        try:
            self._detector.close()

        except Exception as exc:
            errors.append(exc)

        try:
            self._tracker.reset()

        except Exception as exc:
            errors.append(exc)

        try:
            self._source.close()

        except Exception as exc:
            errors.append(exc)

        self._opened = False

        if errors:
            raise RuntimeError(
                "One or more pipeline components failed "
                "during cleanup."
            ) from errors[0]