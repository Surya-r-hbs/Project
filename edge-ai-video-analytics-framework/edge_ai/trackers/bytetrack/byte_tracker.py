from __future__ import annotations

from enum import Enum, auto
from typing import ClassVar

import numpy as np

from .utils import (
    iou_distance,
    linear_assignment,
    tlbr_to_tlwh,
    tlwh_to_tlbr,
    tlwh_to_xyah,
    xyah_to_tlwh,
)


class TrackState(Enum):
    """
    Lifecycle state of a track.
    """

    NEW = auto()
    TRACKED = auto()
    LOST = auto()
    REMOVED = auto()


class KalmanFilter:
    """
    Kalman filter used for object motion prediction.

    State representation:

        [x, y, aspect_ratio, height,
         vx, vy, velocity_aspect_ratio, velocity_height]
    """

    ndim: ClassVar[int] = 4
    dt: ClassVar[float] = 1.0

    def __init__(self) -> None:
        self._motion_mat = np.eye(
            2 * self.ndim,
            dtype=np.float32,
        )

        for i in range(self.ndim):
            self._motion_mat[
                i,
                self.ndim + i,
            ] = self.dt

        self._update_mat = np.eye(
            self.ndim,
            2 * self.ndim,
            dtype=np.float32,
        )

        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

    def initiate(
        self,
        measurement: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Initialize a new track.
        """

        mean = np.zeros(
            2 * self.ndim,
            dtype=np.float32,
        )

        mean[: self.ndim] = measurement

        height = max(
            1.0,
            float(measurement[3]),
        )

        std = np.asarray(
            [
                2.0
                * self._std_weight_position
                * height,
                2.0
                * self._std_weight_position
                * height,
                1e-2,
                2.0
                * self._std_weight_position
                * height,
                10.0
                * self._std_weight_velocity
                * height,
                10.0
                * self._std_weight_velocity
                * height,
                1e-5,
                10.0
                * self._std_weight_velocity
                * height,
            ],
            dtype=np.float32,
        )

        covariance = np.diag(
            np.square(std)
        )

        return mean, covariance

    def predict(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Predict the next state.
        """

        height = max(
            1.0,
            float(mean[3]),
        )

        std_pos = (
            self._std_weight_position
            * height
        )

        std_vel = (
            self._std_weight_velocity
            * height
        )

        motion_cov = np.diag(
            np.square(
                np.asarray(
                    [
                        std_pos,
                        std_pos,
                        1e-2,
                        std_pos,
                        std_vel,
                        std_vel,
                        1e-5,
                        std_vel,
                    ],
                    dtype=np.float32,
                )
            )
        )

        mean = (
            self._motion_mat @ mean
        )

        covariance = (
            self._motion_mat
            @ covariance
            @ self._motion_mat.T
            + motion_cov
        )

        return (
            mean.astype(np.float32),
            covariance.astype(np.float32),
        )

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Correct the predicted state using a measurement.
        """

        projected_mean = (
            self._update_mat @ mean
        )

        projected_covariance = (
            self._update_mat
            @ covariance
            @ self._update_mat.T
        )

        height = max(
            1.0,
            float(mean[3]),
        )

        std = np.asarray(
            [
                self._std_weight_position
                * height,
                self._std_weight_position
                * height,
                1e-1,
                self._std_weight_position
                * height,
            ],
            dtype=np.float32,
        )

        projected_covariance += np.diag(
            np.square(std)
        )

        kalman_gain = (
            covariance
            @ self._update_mat.T
            @ np.linalg.inv(
                projected_covariance
            )
        )

        innovation = (
            measurement
            - projected_mean
        )

        new_mean = (
            mean
            + kalman_gain @ innovation
        )

        new_covariance = (
            covariance
            - kalman_gain
            @ projected_covariance
            @ kalman_gain.T
        )

        return (
            new_mean.astype(np.float32),
            new_covariance.astype(np.float32),
        )

    def multi_predict(
        self,
        tracks: list["STrack"],
    ) -> None:
        """
        Predict all supplied tracks.
        """

        for track in tracks:

            if track.state != TrackState.TRACKED:
                continue

            if (
                track.mean is None
                or track.covariance is None
            ):
                continue

            (
                track.mean,
                track.covariance,
            ) = self.predict(
                track.mean,
                track.covariance,
            )


class STrack:
    """
    Internal ByteTrack track representation.
    """

    _next_id: ClassVar[int] = 0

    def __init__(
        self,
        tlwh: np.ndarray,
        score: float,
        class_id: int,
    ) -> None:

        self._tlwh = np.asarray(
            tlwh,
            dtype=np.float32,
        )

        self.score = float(score)

        self.cls = int(class_id)

        self.track_id = 0

        self.state = TrackState.NEW

        self.is_activated = False

        self.mean: np.ndarray | None = None
        self.covariance: np.ndarray | None = None

        self.frame_id = 0
        self.start_frame = 0
        self.end_frame = 0

        self.tracklet_len = 0

    @property
    def tlwh(self) -> np.ndarray:
        """
        Return the bounding box in TLWH format.
        """

        if (
            self.mean is not None
            and self.covariance is not None
        ):
            return xyah_to_tlwh(
                self.mean[:4]
            )

        return self._tlwh.copy()

    @property
    def tlbr(self) -> np.ndarray:
        """
        Return the bounding box in TLBR format.
        """

        return tlwh_to_tlbr(
            self.tlwh
        )

    @classmethod
    def next_id(cls) -> int:
        """
        Generate the next track ID.
        """

        cls._next_id += 1

        return cls._next_id

    @classmethod
    def reset_id(cls) -> None:
        """
        Reset global track ID generation.
        """

        cls._next_id = 0

    def activate(
        self,
        kalman_filter: KalmanFilter,
        frame_id: int,
    ) -> None:
        """
        Activate a new track.
        """

        self.track_id = self.next_id()

        self.mean, self.covariance = (
            kalman_filter.initiate(
                tlwh_to_xyah(
                    self._tlwh
                )
            )
        )

        self.frame_id = frame_id
        self.start_frame = frame_id
        self.tracklet_len = 0

        self.state = TrackState.TRACKED
        self.is_activated = True

    def update(
        self,
        new_track: "STrack",
        kalman_filter: KalmanFilter,
        frame_id: int,
    ) -> None:
        """
        Update an existing tracked object.
        """

        measurement = tlwh_to_xyah(
            new_track.tlwh
        )

        if (
            self.mean is None
            or self.covariance is None
        ):
            (
                self.mean,
                self.covariance,
            ) = kalman_filter.initiate(
                measurement
            )
        else:
            (
                self.mean,
                self.covariance,
            ) = kalman_filter.update(
                self.mean,
                self.covariance,
                measurement,
            )

        self._tlwh = new_track.tlwh.copy()

        self.score = new_track.score
        self.cls = new_track.cls

        self.frame_id = frame_id
        self.tracklet_len += 1

        self.state = TrackState.TRACKED
        self.is_activated = True

    def re_activate(
        self,
        new_track: "STrack",
        kalman_filter: KalmanFilter,
        frame_id: int,
    ) -> None:
        """
        Reactivate a lost track.
        """

        measurement = tlwh_to_xyah(
            new_track.tlwh
        )

        if (
            self.mean is None
            or self.covariance is None
        ):
            (
                self.mean,
                self.covariance,
            ) = kalman_filter.initiate(
                measurement
            )
        else:
            (
                self.mean,
                self.covariance,
            ) = kalman_filter.update(
                self.mean,
                self.covariance,
                measurement,
            )

        self._tlwh = new_track.tlwh.copy()

        self.score = new_track.score
        self.cls = new_track.cls

        self.frame_id = frame_id
        self.tracklet_len += 1

        self.state = TrackState.TRACKED
        self.is_activated = True

    def mark_lost(
        self,
        frame_id: int,
    ) -> None:
        """
        Mark the track as temporarily lost.
        """

        self.state = TrackState.LOST
        self.end_frame = frame_id

    def mark_removed(self) -> None:
        """
        Permanently remove the track.
        """

        self.state = TrackState.REMOVED
        self.is_activated = False


class BYTETracker:
    """
    ByteTrack-style multi-object tracker.

    Detection format:

        [x1, y1, x2, y2, confidence, class_id]

    The tracker performs:

        1. High-confidence association
        2. Low-confidence association
        3. New track activation
        4. Lost-track management
        5. Track removal
    """

    def __init__(
        self,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        frame_rate: float = 30.0,
    ) -> None:

        if not (
            0.0
            <= track_low_thresh
            <= 1.0
        ):
            raise ValueError(
                "track_low_thresh must be between 0 and 1."
            )

        if not (
            0.0
            <= track_high_thresh
            <= 1.0
        ):
            raise ValueError(
                "track_high_thresh must be between 0 and 1."
            )

        if not (
            0.0
            <= new_track_thresh
            <= 1.0
        ):
            raise ValueError(
                "new_track_thresh must be between 0 and 1."
            )

        if (
            track_low_thresh
            > track_high_thresh
        ):
            raise ValueError(
                "track_low_thresh cannot be greater than "
                "track_high_thresh."
            )

        if track_buffer <= 0:
            raise ValueError(
                "track_buffer must be greater than zero."
            )

        if not (
            0.0
            <= match_thresh
            <= 1.0
        ):
            raise ValueError(
                "match_thresh must be between 0 and 1."
            )

        if frame_rate <= 0:
            raise ValueError(
                "frame_rate must be greater than zero."
            )

        self.track_high_thresh = (
            track_high_thresh
        )

        self.track_low_thresh = (
            track_low_thresh
        )

        self.new_track_thresh = (
            new_track_thresh
        )

        self.track_buffer = track_buffer

        self.match_thresh = match_thresh

        self.frame_rate = frame_rate

        self.frame_id = 0

        self.kalman_filter = KalmanFilter()

        self.tracked_stracks: list[STrack] = []

        self.lost_stracks: list[STrack] = []

        self.removed_stracks: list[STrack] = []

    def update(
        self,
        detections: np.ndarray,
    ) -> tuple[STrack, ...]:
        """
        Update tracker using current-frame detections.
        """

        self.frame_id += 1

        detections = self._validate_detections(
            detections
        )

        (
            high_detections,
            low_detections,
        ) = self._split_detections(
            detections
        )

        high_tracks = self._create_tracks(
            high_detections
        )

        low_tracks = self._create_tracks(
            low_detections
        )

        # --------------------------------------------------------------
        # Predict currently tracked objects.
        # --------------------------------------------------------------

        self.kalman_filter.multi_predict(
            self.tracked_stracks
        )

        # --------------------------------------------------------------
        # Create the first association pool.
        #
        # Both currently tracked and lost tracks participate in
        # high-confidence association.
        # --------------------------------------------------------------

        strack_pool = self._joint_tracks(
            self.tracked_stracks,
            self.lost_stracks,
        )

        matches, unmatched_tracks, unmatched_detections = (
            self._associate(
                strack_pool,
                high_tracks,
            )
        )

        activated_tracks: list[STrack] = []

        refound_tracks: list[STrack] = []

        # --------------------------------------------------------------
        # First association results.
        # --------------------------------------------------------------

        for (
            track_index,
            detection_index,
        ) in matches:

            track = strack_pool[
                track_index
            ]

            detection = high_tracks[
                detection_index
            ]

            if track.state == TrackState.LOST:

                track.re_activate(
                    detection,
                    self.kalman_filter,
                    self.frame_id,
                )

                refound_tracks.append(
                    track
                )

            else:

                track.update(
                    detection,
                    self.kalman_filter,
                    self.frame_id,
                )

                activated_tracks.append(
                    track
                )

        # --------------------------------------------------------------
        # Second association.
        #
        # IMPORTANT:
        # Only tracks that were actively TRACKED before this
        # association participate here.
        #
        # This is the low-confidence ByteTrack stage.
        # --------------------------------------------------------------

        remaining_active_tracks = [
            strack_pool[index]
            for index in unmatched_tracks
            if (
                strack_pool[index].state
                == TrackState.TRACKED
            )
        ]

        (
            second_matches,
            second_unmatched_tracks,
            _,
        ) = self._associate(
            remaining_active_tracks,
            low_tracks,
        )

        for (
            track_index,
            detection_index,
        ) in second_matches:

            track = remaining_active_tracks[
                track_index
            ]

            detection = low_tracks[
                detection_index
            ]

            track.update(
                detection,
                self.kalman_filter,
                self.frame_id,
            )

            activated_tracks.append(
                track
            )

        # --------------------------------------------------------------
        # Tracks that failed both associations become LOST.
        # --------------------------------------------------------------

        for track_index in second_unmatched_tracks:

            track = remaining_active_tracks[
                track_index
            ]

            track.mark_lost(
                self.frame_id
            )

        # --------------------------------------------------------------
        # Tracks from the first association that were already LOST
        # and still unmatched remain LOST.
        # --------------------------------------------------------------

        for track_index in unmatched_tracks:

            track = strack_pool[
                track_index
            ]

            if track.state == TrackState.LOST:
                continue

            if track.state == TrackState.TRACKED:
                # This track may have participated in the second
                # association. If it is still TRACKED, it was matched
                # and should remain active.
                continue

        # --------------------------------------------------------------
        # Create new tracks from unmatched high-confidence detections.
        # --------------------------------------------------------------

        for detection_index in unmatched_detections:

            detection = high_tracks[
                detection_index
            ]

            if (
                detection.score
                < self.new_track_thresh
            ):
                continue

            detection.activate(
                self.kalman_filter,
                self.frame_id,
            )

            activated_tracks.append(
                detection
            )

        # --------------------------------------------------------------
        # Remove tracks that have been lost for too long.
        # --------------------------------------------------------------

        max_lost_frames = int(
            self.frame_rate
            / 30.0
            * self.track_buffer
        )

        max_lost_frames = max(
            1,
            max_lost_frames,
        )

        for track in self.lost_stracks:

            if (
                self.frame_id
                - track.end_frame
                > max_lost_frames
            ):
                track.mark_removed()

        # --------------------------------------------------------------
        # Rebuild the tracked list.
        # --------------------------------------------------------------

        tracked_candidates = (
            strack_pool
            + activated_tracks
            + refound_tracks
        )

        new_tracked: list[STrack] = []

        seen_ids: set[int] = set()

        for track in tracked_candidates:

            if track.state != TrackState.TRACKED:
                continue

            if track.track_id in seen_ids:
                continue

            new_tracked.append(
                track
            )

            seen_ids.add(
                track.track_id
            )

        self.tracked_stracks = (
            new_tracked
        )

        # --------------------------------------------------------------
        # Rebuild lost list.
        # --------------------------------------------------------------

        new_lost: list[STrack] = []

        for track in strack_pool:

            if track.state != TrackState.LOST:
                continue

            if track.track_id in seen_ids:
                continue

            if track.track_id in {
                item.track_id
                for item in new_lost
            }:
                continue

            new_lost.append(
                track
            )

        self.lost_stracks = new_lost

        # --------------------------------------------------------------
        # Collect removed tracks.
        # --------------------------------------------------------------

        removed_ids = {
            track.track_id
            for track in self.removed_stracks
        }

        for track in strack_pool:

            if track.state != TrackState.REMOVED:
                continue

            if track.track_id in removed_ids:
                continue

            self.removed_stracks.append(
                track
            )

        # --------------------------------------------------------------
        # Return active tracks.
        # --------------------------------------------------------------

        return tuple(
            track
            for track in self.tracked_stracks
            if (
                track.is_activated
                and track.state
                == TrackState.TRACKED
            )
        )

    def reset(self) -> None:
        """
        Reset all tracker state.
        """

        self.frame_id = 0

        self.tracked_stracks.clear()

        self.lost_stracks.clear()

        self.removed_stracks.clear()

        STrack.reset_id()

    @staticmethod
    def _validate_detections(
        detections: np.ndarray,
    ) -> np.ndarray:
        """
        Validate detection input.
        """

        detections = np.asarray(
            detections,
            dtype=np.float32,
        )

        if detections.size == 0:
            return np.empty(
                (0, 6),
                dtype=np.float32,
            )

        if detections.ndim != 2:
            raise ValueError(
                "Detections must be a 2D array."
            )

        if detections.shape[1] != 6:
            raise ValueError(
                "Detections must have shape (N, 6)."
            )

        return detections

    def _split_detections(
        self,
        detections: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
    ]:
        """
        Split detections into high- and low-confidence groups.
        """

        if detections.size == 0:
            return (
                np.empty(
                    (0, 6),
                    dtype=np.float32,
                ),
                np.empty(
                    (0, 6),
                    dtype=np.float32,
                ),
            )

        high_mask = (
            detections[:, 4]
            >= self.track_high_thresh
        )

        low_mask = (
            (detections[:, 4]
             >= self.track_low_thresh)
            & ~high_mask
        )

        return (
            detections[high_mask],
            detections[low_mask],
        )

    @staticmethod
    def _create_tracks(
        detections: np.ndarray,
    ) -> list[STrack]:
        """
        Convert numerical detections into internal tracks.
        """

        return [
            STrack(
                tlwh=tlbr_to_tlwh(
                    detection[:4]
                ),
                score=float(
                    detection[4]
                ),
                class_id=int(
                    detection[5]
                ),
            )
            for detection in detections
        ]

    def _associate(
        self,
        tracks: list[STrack],
        detections: list[STrack],
    ) -> tuple[
        list[tuple[int, int]],
        list[int],
        list[int],
    ]:
        """
        Associate tracks with detections using IoU distance.
        """

        if not tracks:

            return (
                [],
                [],
                list(
                    range(
                        len(detections)
                    )
                ),
            )

        if not detections:

            return (
                [],
                list(
                    range(
                        len(tracks)
                    )
                ),
                [],
            )

        cost_matrix = iou_distance(
            tracks,
            detections,
        )

        matches, unmatched_tracks, unmatched_detections = (
            linear_assignment(
                cost_matrix,
                threshold=(
                    1.0
                    - self.match_thresh
                ),
            )
        )

        return (
            [
                (
                    int(row),
                    int(column),
                )
                for row, column in matches
            ],
            [
                int(index)
                for index in unmatched_tracks
            ],
            [
                int(index)
                for index in unmatched_detections
            ],
        )

    @staticmethod
    def _joint_tracks(
        first: list[STrack],
        second: list[STrack],
    ) -> list[STrack]:
        """
        Combine two track lists without duplicate IDs.
        """

        result: list[STrack] = []

        seen_ids: set[int] = set()

        for track in first + second:

            if track.track_id in seen_ids:
                continue

            result.append(
                track
            )

            seen_ids.add(
                track.track_id
            )

        return result