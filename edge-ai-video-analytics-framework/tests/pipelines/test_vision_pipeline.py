from __future__ import annotations

import numpy as np
import pytest

from edge_ai.analytics.context import AnalyticsContext
from edge_ai.models.detection import Detection
from edge_ai.models.frame import Frame
from edge_ai.models.track import Track
from edge_ai.pipelines.vision_pipeline import VisionPipeline


class FakeSource:
    def __init__(
        self,
        frames: list[Frame],
    ) -> None:
        self.frames = list(frames)

        self.open_called = False
        self.close_called = False

    def open(self) -> None:
        self.open_called = True

    def read(self) -> Frame | None:
        if not self.frames:
            return None

        return self.frames.pop(0)

    def close(self) -> None:
        self.close_called = True


class FakeDetector:
    def __init__(
        self,
        detections: tuple[Detection, ...],
    ) -> None:
        self.detections = detections

        self.warmup_called = False
        self.close_called = False
        self.frames: list[Frame] = []

    def warmup(self) -> None:
        self.warmup_called = True

    def detect(
        self,
        frame: Frame,
    ) -> tuple[Detection, ...]:

        self.frames.append(frame)

        return self.detections

    def close(self) -> None:
        self.close_called = True


class FakeTracker:
    def __init__(
        self,
        tracks: tuple[Track, ...],
    ) -> None:
        self.tracks = tracks

        self.detections: list[
            tuple[Detection, ...]
        ] = []

        self.reset_called = False

    def track(
        self,
        detections: tuple[Detection, ...],
    ) -> tuple[Track, ...]:

        self.detections.append(
            tuple(detections)
        )

        return self.tracks

    def reset(self) -> None:
        self.reset_called = True


def create_frame(
    frame_id: int,
) -> Frame:
    return Frame(
        camera_id="camera-1",
        frame_id=frame_id,
        timestamp=float(frame_id),
        image=np.zeros(
            (480, 640, 3),
            dtype=np.uint8,
        ),
    )


def create_detection() -> Detection:
    from edge_ai.models.bounding_box import BoundingBox

    return Detection(
        class_id=0,
        class_name="person",
        confidence=0.9,
        bbox=BoundingBox(
            x1=100,
            y1=100,
            x2=200,
            y2=300,
        ),
    )


def create_track(
    detection: Detection,
) -> Track:
    return Track(
        track_id=1,
        detection=detection,
    )


def test_pipeline_open() -> None:
    source = FakeSource(
        frames=[]
    )

    detector = FakeDetector(
        detections=()
    )

    tracker = FakeTracker(
        tracks=()
    )

    pipeline = VisionPipeline(
        source=source,
        detector=detector,
        tracker=tracker,
    )

    pipeline.open()

    assert source.open_called
    assert detector.warmup_called


def test_pipeline_processes_frame() -> None:
    frame = create_frame(1)

    detection = create_detection()

    track = create_track(
        detection
    )

    source = FakeSource(
        frames=[frame]
    )

    detector = FakeDetector(
        detections=(detection,)
    )

    tracker = FakeTracker(
        tracks=(track,)
    )

    pipeline = VisionPipeline(
        source=source,
        detector=detector,
        tracker=tracker,
    )

    pipeline.open()

    context = pipeline.process_next()

    assert context is not None

    assert isinstance(
        context,
        AnalyticsContext,
    )

    assert context.frame is frame

    assert context.tracks == (track,)

    assert detector.frames == [
        frame
    ]

    assert tracker.detections == [
        (detection,)
    ]


def test_pipeline_returns_none_at_end() -> None:
    source = FakeSource(
        frames=[]
    )

    detector = FakeDetector(
        detections=()
    )

    tracker = FakeTracker(
        tracks=()
    )

    pipeline = VisionPipeline(
        source=source,
        detector=detector,
        tracker=tracker,
    )

    pipeline.open()

    context = pipeline.process_next()

    assert context is None


def test_pipeline_close() -> None:
    source = FakeSource(
        frames=[]
    )

    detector = FakeDetector(
        detections=()
    )

    tracker = FakeTracker(
        tracks=()
    )

    pipeline = VisionPipeline(
        source=source,
        detector=detector,
        tracker=tracker,
    )

    pipeline.open()
    pipeline.close()

    assert source.close_called
    assert detector.close_called
    assert tracker.reset_called


def test_pipeline_cannot_process_before_open() -> None:
    source = FakeSource(
        frames=[]
    )

    detector = FakeDetector(
        detections=()
    )

    tracker = FakeTracker(
        tracks=()
    )

    pipeline = VisionPipeline(
        source=source,
        detector=detector,
        tracker=tracker,
    )

    with pytest.raises(
        RuntimeError,
        match="not open",
    ):
        pipeline.process_next()


def test_pipeline_processes_multiple_frames() -> None:
    frame_1 = create_frame(1)
    frame_2 = create_frame(2)

    detection = create_detection()

    track = create_track(
        detection
    )

    source = FakeSource(
        frames=[
            frame_1,
            frame_2,
        ]
    )

    detector = FakeDetector(
        detections=(detection,)
    )

    tracker = FakeTracker(
        tracks=(track,)
    )

    pipeline = VisionPipeline(
        source=source,
        detector=detector,
        tracker=tracker,
    )

    pipeline.open()

    context_1 = pipeline.process_next()
    context_2 = pipeline.process_next()
    context_3 = pipeline.process_next()

    assert context_1 is not None
    assert context_2 is not None
    assert context_3 is None

    assert context_1.frame is frame_1
    assert context_2.frame is frame_2

    assert detector.frames == [
        frame_1,
        frame_2,
    ]

    assert tracker.detections == [
        (detection,),
        (detection,),
    ]


def test_pipeline_open_is_idempotent() -> None:
    source = FakeSource(
        frames=[]
    )

    detector = FakeDetector(
        detections=()
    )

    tracker = FakeTracker(
        tracks=()
    )

    pipeline = VisionPipeline(
        source=source,
        detector=detector,
        tracker=tracker,
    )

    pipeline.open()
    pipeline.open()

    assert source.open_called
    assert detector.warmup_called