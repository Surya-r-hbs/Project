from __future__ import annotations

from dataclasses import dataclass

from ..models.event import Event


@dataclass(slots=True, frozen=True)
class AnalyticsResult:
    """
    Result produced by an analytics module.

    Contains the events generated while processing the current analytics context.
    """

    events: tuple[Event, ...]