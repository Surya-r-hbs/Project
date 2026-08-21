from __future__ import annotations
from abc import ABC, abstractmethod
from ..models.frame import Frame

class SourceBase(ABC):
    """
    Base Interface for all video and image sources.

    Source is responsible for acquiring frames and converting them into the framework's Frame model.
    """
    @abstractmethod
    def open(self) -> None:
        """
        Open the source and allocate required resources.
        """
        raise NotImplementedError

    @abstractmethod
    def read(self) -> Frame | None:
        """
        Read the next frame from the source.

        Returns:

        Frame | None
        
            The next frame, or None when the source reaches the end of the stream.
        """
        raise NotImplementedError
    
    @abstractmethod
    def close(self) -> None:
        """
        Release all resources owned by the source. 
        """
        raise NotImplementedError