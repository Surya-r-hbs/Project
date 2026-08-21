from __future__ import annotations

import time

import cv2

from ..models.frame import Frame
from .base import SourceBase

class CameraSource(SourceBase):
    """
    OpenCV camera Source.

    Reads frames from a local camera device. (USB WebCam).
    """

    def __init__(
        self,
        device: int = 0,
        camera_id: str = "camera_0",
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
    ) -> None:
        self._device = device
        self._camera_id = camera_id

        self._width = width
        self._height = height
        self._fps = fps

        self._capture: cv2.VideoCapture | None = None
        self._frame_id = 0

    def open(self) -> None:
        """
        Open the camera device
        """

        if self._capture is not None:
            return

        capture = cv2.VideoCapture(
            self._device
        )

        if not capture.isOpened():
            capture.release()

            raise RuntimeError(
                "Failed to open camera device: %s",
                self._device
            )

        if self._width is not None:
            capture.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                self._width,
            )

        if self._height is not None:
            capture.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                self._height,
            )

        if self._fps is not None:
            capture.set(
                cv2.CAP_PROP_FPS,
                self._fps,
            )

        self._capture = capture
        self._frame_id = 0

    def read(self) -> Frame | None:
        """
        Read the next frame from the camera.

        Returns None when a frame cannot be read.
        """

        if self._capture is None:
            raise RuntimeError(
                "CameraSource is not open.",
                "Call open() before read()."
            )

        success, image = self._capture.read()

        if not success:
            return None

        frame_id= self._frame_id 
        self._frame_id += 1

        return Frame(
            camera_id = self._camera_id,
            frame_id = self._frame_id,
            timestamp = time.time(),
            image = image,
        )

    def close(self) -> None:
        """
        Release the camera device.
        """

        if self._capture is not None:
            self._capture.release()
            self._capture = None