from __future__ import annotations

from abc import ABC, abstractmethod

from ..analytics.context import AnalyticsContext

class PipelineBase(ABC):
    """
    Base interface for all processing pipelines.

    A pipeline manages the flow from a frame source through detection and tracking and produces an AnalyticsContext.
    """
    @abstractmethod
    def open(self) -> None:
        """
        Initialize and open all resources required by the pipeline.
        """
        raise NotImplementedError
    
    @abstractmethod
    def process_next(self) -> AnalyticsContext | None:
        """
        Process the next frame.

        Returns
        -------
        AnalyticsContext | None
            The processing context for the next frame.

            Returns None when the source reaches the end of
            the stream.
        """
        raise NotImplementedError

    def close(self) -> None:
        """
        Release all resources owned by the pipeline.
        """
        raise NotImplementedError