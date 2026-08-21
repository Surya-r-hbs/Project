from __future__ import annotations

import logging

from collections.abc import Sequence

from ..analytics.base import AnalyticsBase
from ..events.dispatcher import EventDispatcher
from ..pipelines.pipeline_base import PipelineBase


logger = logging.getLogger(__name__)

class VisionEngine:

    """
    Main orchestration engine for the Vision Analytics SDK.
    Responsibilities:
        - Manage pipeline lifecycle
        - Execute the processing loop
        - Run analytics modules
        - Dispatch generated events
    """

    def __init__(
        self,
        pipeline: PipelineBase,
        analytics: Sequence[AnalyticsBase],
        dispatcher: EventDispatcher
    ) -> None:
        
        self._pipeline = pipeline
        self._analytics = tuple(analytics)
        self._dispatcher = dispatcher

        self._running = False

    def run(self) -> None:
        """
        Start the analytics pipeline.

        The engine continues processing until:

        - The pipeline returns None.
        - stop() is called.
        - An unrecoverable exception occurs.
        """

        pipeline_opened = False
        initialized_analytics: list[AnalyticsBase] = []
        
        try:
            # Pipeline Initialization

            self._pipeline.open()
            pipeline_opened = True

            # Analytics Initialization

            for analytics in self._analytics:
                analytics.initialize()
                initialized_analytics.append(analytics)

            self._running = True

            # Processing Loop

            while self._running:
                context = self._pipeline.process_next()

                if context is None:
                    break

                for analytics in self._analytics:
                    try:
                        result = self._analytics.process(
                            context

                        )

                        if result.events:
                            self._dispatcher.dispatch(
                                result.events
                            )

                    except Exception:
                        logger.exception(
                            "Analytics module %s failed.", 
                            analytics.__class__.__name__
                        )
                        raise

        finally:

            # Stop Processing

            self._running = False

            # Analytics Shutdown
            
            for analytics in reversed(initialized_analytics):

                try:
                    analytics.shutdown()

                except Exception:
                    logger.exception(
                        "Failed to shut down analytics module %s",
                        analytics.__class__.__name__
                    )

            # Pipeline Shutdown

            if pipeline_opened:
                try:
                    self._pipeline.close()

                except Exception:
                    logger.exception(
                        "Failed to close the vision pipeline."
                    )
            
    @property
    def running(self) -> bool:
        """
        Return whether the engine is currently running.
        """
        return self._running

    def stop(self) -> None:
        """
        Request the processing loop to stop.

        The current iteration is allowed to finish before
        the engine exits.
        """
        self._running = False