from __future__ import annotations

from edge_ai.association.iou_association import IoUAssociation
from edge_ai.models.bounding_box import BoundingBox
from edge_ai.models.detection import Detection
from edge_ai.trackers.bytetrack.byte_tracker import BYTETracker
from edge_ai.trackers.bytetrack.bytetrack_tracker import ByteTrackTracker


def create_detection(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    confidence: float = 0.9,
) -> Detection:
    return Detection(
        class_id=0,
        class_name="person",
        confidence=confidence,
        bbox=BoundingBox(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
        ),
    )


def create_tracker() -> ByteTrackTracker:
    byte_tracker = BYTETracker(
        track_high_thresh=0.5,
        track_low_thresh=0.1,
        new_track_thresh=0.6,
        track_buffer=30,
        match_thresh=0.8,
    )

    association = IoUAssociation(
        iou_threshold=0.5,
    )

    return ByteTrackTracker(
        tracker=byte_tracker,
        association=association,
    )


def test_wrapper_returns_sdk_tracks() -> None:
    tracker = create_tracker()

    detections = [
        create_detection(
            100,
            100,
            200,
            300,
        )
    ]

    tracks = tracker.track(
        detections
    )

    assert len(tracks) == 1

    track = tracks[0]

    assert track.track_id == 1
    assert track.class_id == 0
    assert track.class_name == "person"
    assert track.confidence == 0.9

    assert track.bbox.x1 == 100
    assert track.bbox.y1 == 100
    assert track.bbox.x2 == 200
    assert track.bbox.y2 == 300


def test_wrapper_preserves_track_id() -> None:
    tracker = create_tracker()

    detections_1 = [
        create_detection(
            100,
            100,
            200,
            300,
        )
    ]

    tracks_1 = tracker.track(
        detections_1
    )

    assert len(tracks_1) == 1

    track_id = tracks_1[0].track_id

    detections_2 = [
        create_detection(
            105,
            102,
            205,
            302,
        )
    ]

    tracks_2 = tracker.track(
        detections_2
    )

    assert len(tracks_2) == 1

    assert (
        tracks_2[0].track_id
        == track_id
    )


def test_wrapper_handles_multiple_objects() -> None:
    tracker = create_tracker()

    detections_1 = [
        create_detection(
            100,
            100,
            200,
            300,
        ),
        create_detection(
            400,
            100,
            500,
            300,
        ),
    ]

    tracks_1 = tracker.track(
        detections_1
    )

    assert len(tracks_1) == 2

    ids_1 = {
        track.track_id
        for track in tracks_1
    }

    assert len(ids_1) == 2

    detections_2 = [
        create_detection(
            105,
            102,
            205,
            302,
        ),
        create_detection(
            395,
            102,
            495,
            302,
        ),
    ]

    tracks_2 = tracker.track(
        detections_2
    )

    assert len(tracks_2) == 2

    ids_2 = {
        track.track_id
        for track in tracks_2
    }

    assert ids_1 == ids_2


def test_wrapper_handles_empty_detections() -> None:
    tracker = create_tracker()

    detections = [
        create_detection(
            100,
            100,
            200,
            300,
        )
    ]

    tracks = tracker.track(
        detections
    )

    assert len(tracks) == 1

    empty_tracks = tracker.track(
        []
    )

    assert isinstance(
        empty_tracks,
        tuple,
    )

    assert len(empty_tracks) == 0

def test_wrapper_reset() -> None:
    tracker = create_tracker()

    tracker.reset()

    detections = [
        create_detection(
            100,
            100,
            200,
            300,
        )
    ]

    tracks_1 = tracker.track(
        detections
    )

    assert len(tracks_1) == 1

    tracker.reset()

    tracks_2 = tracker.track(
        detections
    )

    assert len(tracks_2) == 1
    assert tracks_2[0].track_id == 1