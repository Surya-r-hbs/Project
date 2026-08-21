from __future__ import annotations
from dataclasses import dataclass

@dataclass(slots=True, frozen=True)
class Point:
    """
    Immutable 2D point.

    Coordinates are expressed in the same coordinates system as the associated image or bouding box.
    """
    
    x: float
    y: float