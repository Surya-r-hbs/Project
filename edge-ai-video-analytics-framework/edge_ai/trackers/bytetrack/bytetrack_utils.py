from __future__ import annotations

from edge_ai.models.bounding_box import BoundingBox

def bbox_to_xyxy(bbox: BoundingBox) -> tuple[float, float, float, float]:
    """
    Convert a BoundingBox into (x1, y1), (x2, y2)
    """
    return(
        bbox.x1,
        bbox.y1,
        bbox.x2,
        bbox.y2
    )

def bbox_to_tlwh(bbox: BoundingBox) -> tuple[float, float, float, float]:
    """
    Convert a BoundingBox to (top-left-x, top-left-y, width, height).
    """
    return(
        bbox.x1,
        bbox.y1,
        bbox.width,
        bbox.height,
    )

def tlwh_to_bbox(
        x: float,
        y: float,
        width: float,
        height: float
) -> BoundingBox:
    """
    Convert (top-left-x, top-left-y, width, height) into a BoundingBox
    """
    return BoundingBox.from_xywh(
        x=x,
        y=y,
        width=width,
        height=height,
    )