from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def tlbr_to_tlwh(
    bbox: Sequence[float],
) -> np.ndarray:
    """
    Convert TLBR bounding-box format to TLWH.

    Parameters
    ----------
    bbox:
        Bounding box in:

            [x1, y1, x2, y2]

    Returns
    -------
    np.ndarray
        Bounding box in:

            [x, y, width, height]
    """

    x1, y1, x2, y2 = map(float, bbox)

    return np.asarray(
        [
            x1,
            y1,
            x2 - x1,
            y2 - y1,
        ],
        dtype=np.float32,
    )


def tlwh_to_tlbr(
    bbox: Sequence[float],
) -> np.ndarray:
    """
    Convert TLWH bounding-box format to TLBR.

    Parameters
    ----------
    bbox:
        Bounding box in:

            [x, y, width, height]

    Returns
    -------
    np.ndarray
        Bounding box in:

            [x1, y1, x2, y2]
    """

    x, y, width, height = map(float, bbox)

    return np.asarray(
        [
            x,
            y,
            x + width,
            y + height,
        ],
        dtype=np.float32,
    )


def tlwh_to_xyah(
    bbox: Sequence[float],
) -> np.ndarray:
    """
    Convert TLWH bounding box to XYAH representation.

    XYAH:

        x     = center x
        y     = center y
        a     = aspect ratio (width / height)
        h     = height
    """

    x, y, width, height = map(float, bbox)

    if height <= 0.0:
        raise ValueError(
            "Bounding-box height must be greater than zero."
        )

    return np.asarray(
        [
            x + width / 2.0,
            y + height / 2.0,
            width / height,
            height,
        ],
        dtype=np.float32,
    )


def xyah_to_tlwh(
    bbox: Sequence[float],
) -> np.ndarray:
    """
    Convert XYAH representation to TLWH.

    XYAH:

        x     = center x
        y     = center y
        a     = aspect ratio
        h     = height
    """

    center_x, center_y, aspect_ratio, height = map(
        float,
        bbox,
    )

    if height <= 0.0:
        raise ValueError(
            "Bounding-box height must be greater than zero."
        )

    width = aspect_ratio * height

    return np.asarray(
        [
            center_x - width / 2.0,
            center_y - height / 2.0,
            width,
            height,
        ],
        dtype=np.float32,
    )


def iou(
    bbox: Sequence[float],
    candidates: np.ndarray,
) -> np.ndarray:
    """
    Calculate IoU between one bounding box and multiple
    candidate bounding boxes.

    Parameters
    ----------
    bbox:
        Bounding box in TLBR format:

            [x1, y1, x2, y2]

    candidates:
        Candidate bounding boxes in TLBR format.

        Shape:

            (N, 4)

    Returns
    -------
    np.ndarray
        IoU values with shape:

            (N,)
    """

    bbox_array = np.asarray(
        bbox,
        dtype=np.float32,
    )

    candidate_array = np.asarray(
        candidates,
        dtype=np.float32,
    )

    if bbox_array.shape != (4,):
        raise ValueError(
            "bbox must have shape (4,)."
        )

    if candidate_array.size == 0:
        return np.empty(
            (0,),
            dtype=np.float32,
        )

    if candidate_array.ndim != 2 or candidate_array.shape[1] != 4:
        raise ValueError(
            "candidates must have shape (N, 4)."
        )

    x1 = np.maximum(
        bbox_array[0],
        candidate_array[:, 0],
    )

    y1 = np.maximum(
        bbox_array[1],
        candidate_array[:, 1],
    )

    x2 = np.minimum(
        bbox_array[2],
        candidate_array[:, 2],
    )

    y2 = np.minimum(
        bbox_array[3],
        candidate_array[:, 3],
    )

    intersection_width = np.maximum(
        0.0,
        x2 - x1,
    )

    intersection_height = np.maximum(
        0.0,
        y2 - y1,
    )

    intersection_area = (
        intersection_width
        * intersection_height
    )

    bbox_area = (
        max(
            0.0,
            bbox_array[2] - bbox_array[0],
        )
        * max(
            0.0,
            bbox_array[3] - bbox_array[1],
        )
    )

    candidate_width = np.maximum(
        0.0,
        candidate_array[:, 2]
        - candidate_array[:, 0],
    )

    candidate_height = np.maximum(
        0.0,
        candidate_array[:, 3]
        - candidate_array[:, 1],
    )

    candidate_area = (
        candidate_width
        * candidate_height
    )

    union_area = (
        bbox_area
        + candidate_area
        - intersection_area
    )

    result = np.zeros_like(
        union_area,
        dtype=np.float32,
    )

    valid = union_area > 0.0

    result[valid] = (
        intersection_area[valid]
        / union_area[valid]
    )

    return result


def iou_distance(
    tracks: Sequence[object],
    detections: Sequence[object],
) -> np.ndarray:
    """
    Calculate IoU distance between tracker objects
    and detection objects.

    Distance is defined as:

        1 - IoU

    The objects are expected to expose a ``tlbr`` attribute
    containing:

        [x1, y1, x2, y2]

    Returns
    -------
    np.ndarray
        Cost matrix with shape:

            (num_tracks, num_detections)
    """

    if not tracks or not detections:
        return np.empty(
            (
                len(tracks),
                len(detections),
            ),
            dtype=np.float32,
        )

    track_boxes = np.asarray(
        [
            track.tlbr
            for track in tracks
        ],
        dtype=np.float32,
    )

    detection_boxes = np.asarray(
        [
            detection.tlbr
            for detection in detections
        ],
        dtype=np.float32,
    )

    distance_matrix = np.zeros(
        (
            len(tracks),
            len(detections),
        ),
        dtype=np.float32,
    )

    for index, track_box in enumerate(track_boxes):
        distance_matrix[index] = (
            1.0
            - iou(
                track_box,
                detection_boxes,
            )
        )

    return distance_matrix


def linear_assignment(
    cost_matrix: np.ndarray,
    threshold: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Perform linear assignment using the Hungarian algorithm.

    The function returns:

        matches
        unmatched_rows
        unmatched_columns

    Parameters
    ----------
    cost_matrix:
        Association cost matrix.

    threshold:
        Maximum allowed assignment cost.

    Notes
    -----
    SciPy is used for the Hungarian assignment algorithm.
    """

    if cost_matrix.ndim != 2:
        raise ValueError(
            "cost_matrix must be a 2D array."
        )

    num_rows, num_columns = cost_matrix.shape

    if num_rows == 0 or num_columns == 0:
        return (
            np.empty(
                (0, 2),
                dtype=np.int32,
            ),
            np.arange(
                num_rows,
                dtype=np.int32,
            ),
            np.arange(
                num_columns,
                dtype=np.int32,
            ),
        )

    try:
        from scipy.optimize import linear_sum_assignment

    except ImportError as exc:
        raise ImportError(
            "SciPy is required for ByteTrack linear assignment."
        ) from exc

    rows, columns = linear_sum_assignment(
        cost_matrix
    )

    matches: list[tuple[int, int]] = []

    unmatched_rows = set(
        range(num_rows)
    )

    unmatched_columns = set(
        range(num_columns)
    )

    for row, column in zip(
        rows,
        columns,
    ):
        if cost_matrix[row, column] > threshold:
            continue

        matches.append(
            (
                int(row),
                int(column),
            )
        )

        unmatched_rows.discard(
            int(row)
        )

        unmatched_columns.discard(
            int(column)
        )

    return (
        np.asarray(
            matches,
            dtype=np.int32,
        ).reshape(-1, 2),
        np.asarray(
            sorted(unmatched_rows),
            dtype=np.int32,
        ),
        np.asarray(
            sorted(unmatched_columns),
            dtype=np.int32,
        ),
    )