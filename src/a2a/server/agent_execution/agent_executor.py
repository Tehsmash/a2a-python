from abc import ABC, abstractmethod

from a2a.server.agent_execution.agent_input_queue import AgentInputQueue
from a2a.server.agent_execution.context import RequestContext
from a2a.server.events.event_queue_v2 import EventQueue


class AgentExecutor(ABC):
    """Agent Executor interface.

    Implementations of this interface contain the core logic of the agent,
    executing tasks based on requests and publishing updates to an event queue.
    """

    @abstractmethod
    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
        input_queue: AgentInputQueue,
    ) -> None:
        """Execute the agent's logic for the lifetime of a task.

        ``context`` carries call-level metadata (task_id, context_id, auth,
        configuration) but does **not** carry a message.  Every user message —
        including the very first one — is received by awaiting
        ``input_queue.get()``, which returns a ``RequestContext`` whose
        ``message`` property contains the user's ``Message``.

        The method should run for the full lifetime of the task, calling
        ``input_queue.get()`` each time it needs the next user message.
        ``input_queue.get()`` raises ``QueueShutDown`` when the task is
        cancelled or the framework closes the queue; catch this to exit cleanly.

        Request Lifecycle & AgentExecutor Responsibilities:
        - **Concurrency**: The framework guarantees that ``execute()`` is called
          exactly once per task, and never concurrently.
        - **Exception Handling**: Unhandled exceptions raised by ``execute()``
          will be caught by the framework and result in the task transitioning to
          ``TaskState.TASK_STATE_FAILED``.
        - **Post-Completion**: Once ``execute()`` returns or raises, the executor
          must not access ``context``, ``event_queue``, or ``input_queue``.
        - **Terminal States**: Before returning normally, the executor SHOULD
          publish a ``TaskStatusUpdateEvent`` to transition the task to a
          terminal state (e.g., ``TASK_STATE_COMPLETED``).
        - **Multi-turn Workflows**: To pause and wait for the next user message,
          publish a ``TaskStatusUpdateEvent`` with ``TASK_STATE_INPUT_REQUIRED``
          or ``TASK_STATE_AUTH_REQUIRED``, then call ``await input_queue.get()``
          to receive the follow-up.  The ``execute()`` method stays alive across
          turns; it does **not** return between them.
        - **Cancellation Workflow**: When a cancellation request is received, the
          async task running ``execute()`` is cancelled (raising
          ``asyncio.CancelledError``), and ``cancel()`` is explicitly called by
          the framework.

        Allowed Workflows:
        - Immediate response: Enqueue a SINGLE ``Message`` object.
        - Asynchronous/Long-running: Enqueue a ``Task`` object, perform work,
          and emit multiple ``TaskStatusUpdateEvent`` /
          ``TaskArtifactUpdateEvent`` objects over time.
        - Multi-turn: Pause with an interrupted state, await ``input_queue.get()``
          for the user's reply, then continue.

        Note that the framework waits with response to the send_message request
        with ``return_immediately=True`` parameter until the first event (Message
        or Task) is enqueued by AgentExecutor.

        Args:
            context: Call-level metadata (task_id, context_id, auth, config).
                     Does not carry a message; use ``input_queue.get()`` for that.
            event_queue: The queue to publish events to.
            input_queue: Delivers user messages.  Call ``await input_queue.get()``
                         to receive each turn's ``RequestContext``.
        """

    @abstractmethod
    async def cancel(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        """Request the agent to cancel an ongoing task.

        The agent should attempt to stop the task identified by the task_id
        in the context and publish a `TaskStatusUpdateEvent` with state
        `TaskState.TASK_STATE_CANCELED` to the `event_queue`.

        Args:
            context: The request context containing the task ID to cancel.
            event_queue: The queue to publish the cancellation status update to.
        """
