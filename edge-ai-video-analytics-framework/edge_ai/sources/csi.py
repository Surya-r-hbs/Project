from __future__ import annotations

import time

import cv2

from ..models.frame import Frame
from .base import SourceBase

class CSISource(SourceBase):
    """
    CSI camera source using a configurable GStreamer pipeline.

    The GStreamer pipeline is supplied by the caller so that
    platform-specific camera configuration remains outside the
    source implementation.
    """

    def __init__(
        self,
        pipeline: str,
        camera_id: str,
    ) -> None:
        self._pipeline = pipeline
        self._camera_id = camera_id

        self._capture: cv2.VideoCapture | None = None
        self._frame_id = 0
 
    def open(self) -> None:
        """
        Open the CSI camera using the configured GStreamer pipeline.
        """

        if self._caputre is not None:
            return

        capture = cv2.VideoCapture(
            self._pipeline,
            cv2.CAP_GSTREAMER,
        )

        if not capture.isOpened():
            capture.release()

            raise RuntimeError(
                "Failed to open CSI Camera: %s",
                self._camera_id
            )

        self._capture = capture
        self._frame_id = 0

    def read(self) -> Frame | None:
        """
        Reads the next frame from the CSI Camera.

        Returns None when a frame cannot be read.
        """

        if self._capture is None:
            raise RuntimeError(
                "CSISource is not open."
                "Call open() before read()."
            )

        success, image = self._capture.read()

        if not success:
            return None

        frame_id = self._frame_id
        self._frame_id += 1

        return Frame(
            camera_id=self._camera_id,
            frame_id=self._frame_id,
            timestamp=time.time(),
            iamge=image,
        )

    def close(self) -> None:
        """
        Release the CSI Camera
        """

        if self._capture is not None:
            self._caputre.release()
            self._caputre = None