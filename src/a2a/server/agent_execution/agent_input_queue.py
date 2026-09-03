"""Input queue for AgentExecutor to receive successive user messages."""

from __future__ import annotations

import uuid

from typing import TYPE_CHECKING, cast

from a2a.server.events.event_queue_v2 import QueueShutDown


if TYPE_CHECKING:
    from a2a.server.agent_execution.active_task import EventQueueSource
    from a2a.server.agent_execution.context import RequestContext
    from a2a.server.events.event_queue_v2 import AsyncQueue, Event


__all__ = ['AgentInputQueue', 'QueueShutDown']


class AgentInputQueue:
    """Delivers successive user messages to a running AgentExecutor.

    Each call to ``get()`` blocks until the next user message arrives and
    returns a ``RequestContext`` populated with that message.  Raises
    ``QueueShutDown`` when the task is cancelled or closed — callers should
    catch this to exit ``execute()`` cleanly.

    Internally the queue emits paired ``_RequestStarted`` / ``_RequestCompleted``
    events on the agent event queue so the consumer can persist each message to
    task history and so subscribers know when each request turn is finished.

    Args:
        queue: The underlying async queue of ``(RequestContext, UUID)`` pairs.
        event_queue: Optional ``EventQueueSource`` used to emit per-message
                     lifecycle events.  When ``None`` (e.g. the legacy handler)
                     these notifications are skipped.
    """

    def __init__(
        self,
        queue: AsyncQueue[tuple[RequestContext, uuid.UUID]],
        event_queue: EventQueueSource | None = None,
    ) -> None:
        self._queue = queue
        self._event_queue = event_queue
        self._current_request_id: uuid.UUID | None = None
        self._last_request_context: RequestContext | None = None

    async def get(self) -> RequestContext:
        """Block until the next user message arrives.

        Emits ``_RequestCompleted`` for the previous message (if any) and
        ``_RequestStarted`` for the new one when an ``event_queue`` was
        provided.

        Raises:
            QueueShutDown: When the task is cancelled or the queue is closed.
        """
        if self._event_queue is not None and self._current_request_id is not None:
            from a2a.server.agent_execution.active_task import _RequestCompleted  # noqa: PLC0415

            await self._event_queue.enqueue_event(
                cast('Event', _RequestCompleted(self._current_request_id))
            )

        request_context, request_id = await self._queue.get()
        self._queue.task_done()
        self._current_request_id = request_id
        self._last_request_context = request_context

        if self._event_queue is not None:
            from a2a.server.agent_execution.active_task import _RequestStarted  # noqa: PLC0415

            await self._event_queue.enqueue_event(
                cast('Event', _RequestStarted(request_id, request_context))
            )
        return request_context

    async def _complete_last(self) -> None:
        """Emit ``_RequestCompleted`` for the last dequeued message.

        Called by ``_run_producer`` after ``execute()`` returns (or on error /
        cancellation) so active subscribers know the request turn is finished.
        Also drains any remaining items from the underlying queue so subscribers
        for those requests are not left hanging.

        Silently swallows exceptions — this is best-effort cleanup and must not
        mask the original error.
        """
        if self._event_queue is None:
            return

        try:
            from a2a.server.agent_execution.active_task import (  # noqa: PLC0415
                _RequestCompleted,
                _RequestStarted,
            )

            if self._current_request_id is not None:
                await self._event_queue.enqueue_event(
                    cast('Event', _RequestCompleted(self._current_request_id))
                )
                self._current_request_id = None

            # Drain any requests that were enqueued but never consumed by the agent.
            while True:
                try:
                    request_context, request_id = self._queue.get_nowait()
                    self._queue.task_done()
                    await self._event_queue.enqueue_event(
                        cast('Event', _RequestStarted(request_id, request_context))
                    )
                    await self._event_queue.enqueue_event(
                        cast('Event', _RequestCompleted(request_id))
                    )
                except Exception:  # noqa: BLE001
                    break
        except Exception:  # noqa: BLE001
            pass
