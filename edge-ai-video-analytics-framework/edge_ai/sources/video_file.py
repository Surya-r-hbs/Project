from __future__ import annotations

import time
from pathlib import Path

import cv2

from ..models.frame import Frame
from .base import SourceBase


class VideoFileSource(SourceBase):
    """
    Video file implementation of SourceBase.

    Reads frames from a local video file using OpenCV.
    """

    def __init__(
        self,
        path: str | Path,
        camera_id: str = "video_file",
    ) -> None:
        self._path = Path(path)
        self._camera_id = camera_id

        self._capture: cv2.VideoCapture | None = None
        self._frame_id = 0

    def open(self) -> None:
        """
        Open the video file.
        """

        if self._capture is not None:
            return

        if not self._path.exists():
            raise FileNotFoundError(
                f"Video file does not exist: {self._path}"
            )

        capture = cv2.VideoCapture(
            str(self._path)
        )

        if not capture.isOpened():
            capture.release()

            raise RuntimeError(
                f"Failed to open video file: {self._path}"
            )

        self._capture = capture
        self._frame_id = 0

    def read(self) -> Frame | None:
        """
        Read the next frame.

        Returns None when the video reaches the end.
        """

        if self._capture is None:
            raise RuntimeError(
                "VideoFileSource is not open. "
                "Call open() before read()."
            )

        success, image = self._capture.read()

        if not success:
            return None

        frame_id = self._frame_id
        self._frame_id += 1

        timestamp = time.time()

        return Frame(
            camera_id=self._camera_id,
            frame_id=frame_id,
            timestamp=timestamp,
            image=image,
        )

    def close(self) -> None:
        """
        Release the video capture resource.
        """

        if self._capture is not None:
            self._capture.release()
            self._capture = None