from __future__ import annotations

from abc import ABC, abstractmethod

from ..models.detection import Detection
from ..models.frame import Frame


class DetectorBase(ABC):
    """
    Base interface for all object detectors.

    A detector performs inference on a frame and returns
    SDK Detection objects.

    Implementations may include:

    - Ultralytics YOLO
    - TensorRT
    - ONNX Runtime
    - OpenVINO
    - Future inference backends
    """

    @abstractmethod
    def detect(
        self,
        frame: Frame,
    ) -> tuple[Detection, ...]:
        """
        Run inference on a frame.

        Parameters
        ----------
        frame:
            Input frame.

        Returns
        -------
        tuple[Detection, ...]
            Immutable collection of detections.
        """
        raise NotImplementedError

    @abstractmethod
    def warmup(self) -> None:
        """
        Warm up the detector.

        Implementations may perform one or more dummy
        inference passes to reduce first-frame latency.
        """
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """
        Release any allocated resources.
        """
        raise NotImplementedError