from __future__ import annotations

import time

import cv2

from ..models.frame import Frame
from .base import SourceBase

class RTSPSource(SourceBase):
    """
    RTSP video source using OpenCV.

    This implementation is intended for the standard pipeline.
    NVIDIA DeepStream-specific RTSP handling belongs in the
    DeepStream pipeline.
    """

    def __init__(
        self,
        url: str,
        camera_id: str,
        reconnect: bool = True,
    ) -> None:
        
        self._url = url
        self._camera_id = camera_id
        self._reconnect = reconnect

        self._capture: cv2.VideoCapture | None = None
        self._frame_id = 0

    def open(self) -> None:
        """
        Open the RTSP stream.
        """

        if self._capture is not None:
            return

        capture = cv2.VideoCapture(
            self._url
        )

        if not capture.isOpened():
            capture.release()

            raise RuntimeError(
                "Failed to open the RTSP stream: %s",
                self._url
            )

        self._capture = capture
        self._frame_id = 0

    def read(self) -> Frame | None:
        """
        Read the next frame from the RTSP Stream.

        Returns None when a frame cannot be read.
        """

        if self._capture is None:
            raise RuntimeError(
                "RTSP Source is not open."
                "Call open() before read()."
            )

        success, image = self._capture.read()

        if not success:
            if self._reconnect:
                self._reconnect_stream()

            return None

        frame_id = self._frame_id
        self._frame_id += 1

        return Frame(
            camera_id = self._camera_id,
            frame_id = self._frame_id,
            timestamp = time.time(),
            image = image,
        )

    def close(self) -> None:
        """
        Release the RTSP Stream.
        """

        self._release_capture()

    def _reconnect_stream(self) -> None:
        """
        Attempt to reconnect to the RTSP Stream.
        """

        self._release_capture()

        capture = cv2.VideoCapture(
            self._url
        )

        if capture.isOpened():
            self._capture = capture

    def _release_capture(self) -> None:
        """
        Release the current VideoCapture Instance.
        """

        if self._capture is not None:
            self._capture.release()
            self._capture = None
            
