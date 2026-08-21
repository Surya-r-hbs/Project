from __future__ import annotations

import logging
from collections.abc import Sequence

from .base import AnalyticsBase
from .context import AnalyticsContext
from .result import AnalyticsResult

logger = logging.getLogger(__name__)

class AnalyticsManager:
    """
    Manages the lifecycle and execution of analytics modules.

    Responsibilities
    ----------------
    - Initialize analytics modules.
    - Execute analytics modules for each context.
    - Collect their results.
    - Shut down analytics modules.

    The manager does not dispatch events. Event dispatching
    is handled by the EventDispatcher.
    """

    def __init__(
        self,
        analytics: Sequence[AnalyticsBase],
    ) -> None:
        self._analytics = analytics

    def initialize(self) -> None:
        """
        Initialize all registered analytics module.
        """

        for analytics in self._analytics:
            try:
                analytics.initialize()

            except Exception:
                logger.exception(
                    "Failed to initialize the analytics module %s",
                    analytics.__class__.__name__,
                )
                raise

    def process(
        self,
        context: AnalyticsContext,
    ) -> tuple[AnalyticsResult, ...]:
        """
        Process the current context through all analytics modules.

        Parameters
        ----------
        context:
            Current frame and tracking information.

        Returns
        -------
        tuple[AnalyticsResult, ...]
            Results produced by the analytics modules.
        """

        results: list[AnalyticsResult] = []

        for analytics in self._analytics:
            try:
                result = analytics.process(context)
                results.append(result)
            
            except Exception:
                logger.exception(
                    "Failed to shut down analytics module %s",
                    analytics.__class__.__name__,
                )
        