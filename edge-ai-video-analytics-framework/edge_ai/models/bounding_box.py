from __future__ import annotations

from dataclasses import dataclass

from .point import Point


@dataclass(slots=True, frozen=True)
class BoundingBox:
    """
    Immutable axis-aligned bounding box.

    Coordinate system:

        (x1, y1) --------
            |            |
            |            |
            -------- (x2, y2)

    Coordinates follow the standard XYXY representation.
    """

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        """
        Validate bounding-box coordinates.
        """

        if self.x2 <= self.x1:
            raise ValueError(
                f"x2 ({self.x2}) must be greater than "
                f"x1 ({self.x1})"
            )

        if self.y2 <= self.y1:
            raise ValueError(
                f"y2 ({self.y2}) must be greater than "
                f"y1 ({self.y1})"
            )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def width(self) -> float:
        """Return the bounding-box width."""
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """Return the bounding-box height."""
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        """Return the bounding-box area."""
        return self.width * self.height

    @property
    def center(self) -> Point:
        """Return the center point of the bounding box."""
        return Point(
            x=(self.x1 + self.x2) / 2,
            y=(self.y1 + self.y2) / 2,
        )

    @property
    def aspect_ratio(self) -> float:
        """
        Return the aspect ratio.

        Aspect ratio = width / height.
        """
        return self.width / self.height

    @property
    def size(self) -> tuple[float, float]:
        """
        Return:

            (width, height)
        """
        return self.width, self.height

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        """
        Return:

            (x1, y1, x2, y2)
        """
        return (
            self.x1,
            self.y1,
            self.x2,
            self.y2,
        )

    @property
    def xywh(self) -> tuple[float, float, float, float]:
        """
        Return:

            (x1, y1, width, height)
        """
        return (
            self.x1,
            self.y1,
            self.width,
            self.height
        )

    # ------------------------------------------------------------------
    # Factory Methods
    # ------------------------------------------------------------------

    @classmethod
    def from_xywh(
        cls,
        x: float,
        y: float,
        width: float,
        height: float
    ) -> BoundingBox:
        """
        Create a BoundingBox from top-left coordinates and dimensions.
        """

        return cls(
            x1=x,
            y1=y,
            x2=x + width,
            y2=y + height
        )

    @classmethod
    def from_cxcywh(
        cls,
        cx: float,
        cy: float,
        width: float,
        height: float,
    ) -> BoundingBox:
        """
        Create a BoundingBox from center coordinates
        and dimensions.
        """

        half_width = width / 2
        half_height = height / 2

        return cls(
            x1=cx - half_width,
            y1=cy - half_height,
            x2=cx + half_width,
            y2=cy + half_height
        )

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def intersection(
        self,
        other: BoundingBox
    ) -> float:
        """
        Compute the intersection area with another bounding box.
        """

        x1 = max(
            self.x1,
            other.x1
        )

        y1 = max(
            self.y1,
            other.y1
        )

        x2 = min(
            self.x2,
            other.x2
        )

        y2 = min(
            self.y2,
            other.y2
        )

        width = max(
            0.0,
            x2 - x1
        )

        height = max(
            0.0,
            y2 - y1
        )

        return width * height

    def union(
        self,
        other: BoundingBox
    ) -> float:
        """
        Compute the union area with another bounding box.
        """

        return self.area + other.area - self.intersection(other)

    def iou(
        self,
        other: BoundingBox
    ) -> float:
        """
        Compute Intersection over Union (IoU).

        Returns
        -------
        float
            Value between 0.0 and 1.0.
        """

        union_area = self.union(other)

        if union_area <= 0.0:
            return 0.0

        return self.intersection(other) / union_area

    def contains(
        self,
        point: Point
    ) -> bool:
        """
        Check whether a point lies inside the bounding box.
        """

        return (
            self.x1 <= point.x <= self.x2
            and self.y1 <= point.y <= self.y2
        )

    def contains_box(
        self,
        other: BoundingBox
    ) -> bool:
        """
        Check whether another bounding box is completely contained inside this bounding box.
        """

        return (
            self.x1 <= other.x1
            and self.y1 <= other.y1
            and self.x2 >= other.x2
            and self.y2 >= other.y2
        )

    def clip_to_image(
        self,
        image_width: float,
        image_height: float
    ) -> BoundingBox:
        """
        Clip the bounding box to image boundaries.

        Parameters
        ----------
        image_width:
            Width of the image.

        image_height:
            Height of the image.

        Returns
        -------
        BoundingBox
            Clipped bounding box.
        """

        x1 = max(
            0.0,
            min(self.x1, image_width),
        )

        y1 = max(
            0.0,
            min(self.y1, image_height),
        )

        x2 = max(
            0.0,
            min(self.x2, image_width),
        )

        y2 = max(
            0.0,
            min(self.y2, image_height),
        )

        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                "Bounding box becomes invalid after "
                "clipping to image boundaries."
            )

        return BoundingBox(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2
        )