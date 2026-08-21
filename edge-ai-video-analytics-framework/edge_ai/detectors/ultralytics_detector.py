from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from ultralytics import YOLO

from ..models.bounding_box import BoundingBox
from ..models.detection import Detection
from ..models.frame import Frame
from .base import DetectorBase


class UltralyticsDetector(DetectorBase):
    """
    Ultralytics YOLO detector implementation.

    Converts Ultralytics detection results into SDK Detection
    objects so the rest of the framework remains independent
    of the Ultralytics API.
    """

    def __init__(
        self,
        model_path: str,
        confidence: float = 0.5,
        input_size: tuple[int, int] = (640, 640),
    ) -> None:
        self._model = YOLO(model_path)

        self._confidence = confidence
        self._input_size = input_size

        self._class_names: dict[int, str] = {
            int(index): str(name)
            for index, name in self._model.names.items()
        }

    @property
    def class_names(self) -> Mapping[int, str]:
        """
        Return the detector's class mapping.
        """
        return self._class_names.copy()

    def detect(
        self,
        frame: Frame,
    ) -> tuple[Detection, ...]:
        """
        Run YOLO inference on a framework Frame.
        """

        results = self._model(
            source=frame.image,
            conf=self._confidence,
            verbose=False,
        )

        if not results:
            return ()

        result = results[0]

        if result.boxes is None:
            return ()

        detections: list[Detection] = []

        for box in result.boxes:
            x1, y1, x2, y2 = (
                map(float, box.xyxy[0].tolist())
            )

            class_id = int(
                box.cls[0].item()
            )

            confidence = float(
                box.conf[0].item()
            )

            class_name = self._class_names.get(
                class_id,
                "unknown",
            )

            detections.append(
                Detection(
                    bbox=BoundingBox(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                    ),
                    confidence=confidence,
                    class_id=class_id,
                    class_name=class_name,
                )
            )

        return tuple(detections)

    def warmup(self) -> None:
        """
        Run a dummy inference to initialize the model.
        """

        height, width = self._input_size

        dummy = np.zeros(
            (height, width, 3),
            dtype=np.uint8,
        )

        self._model(
            source=dummy,
            verbose=False,
        )

    def close(self) -> None:
        """
        Release detector resources.

        Ultralytics does not currently require explicit
        cleanup for the model itself.
        """