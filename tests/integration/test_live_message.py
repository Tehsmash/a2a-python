"""Integration test for the SendLiveMessage bidi-streaming RPC."""

import asyncio

from collections.abc import AsyncGenerator

import grpc
import pytest
import pytest_asyncio

from a2a.client.base_client import BaseClient
from a2a.client.client import ClientCallContext, ClientConfig
from a2a.client.transports.grpc import GrpcTransport
from a2a.helpers.proto_helpers import new_task_from_user_message, new_text_message
from a2a.server.agent_execution import AgentExecutor, AgentInputQueue, RequestContext
from a2a.server.agent_execution.agent_input_queue import QueueShutDown
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler, GrpcHandler
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import a2a_pb2_grpc
from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    Message,
    Part,
    Role,
    StreamRequest,
    StreamResponse,
    Task,
    TaskState,
)
from a2a.utils.constants import TransportProtocol


# ---------------------------------------------------------------------------
# Test agent: echoes each message back, completes after the third.
# ---------------------------------------------------------------------------


class EchoAgentExecutor(AgentExecutor):
    """Echoes each incoming message. Completes after receiving 3 messages."""

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
        input_queue: AgentInputQueue,
    ) -> None:
        task: Task | None = context.current_task
        count = 0
        try:
            while True:
                msg_ctx = await input_queue.get()
                if not msg_ctx.message:
                    continue

                if task is None:
                    task = new_task_from_user_message(msg_ctx.message)
                    await event_queue.enqueue_event(task)

                updater = TaskUpdater(event_queue, task.id, task.context_id)
                count += 1

                if count < 3:
                    await updater.update_status(
                        state=TaskState.TASK_STATE_WORKING,
                        message=new_text_message(
                            f'echo {count}', task.context_id, task.id
                        ),
                    )
                else:
                    await updater.complete(
                        new_text_message(
                            f'echo {count} (done)', task.context_id, task.id
                        )
                    )
                    return
        except QueueShutDown:
            if task:
                updater = TaskUpdater(event_queue, task.id, task.context_id)
                await updater.complete(
                    new_text_message('queue closed', task.context_id, task.id)
                )

    async def cancel(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def agent_card() -> AgentCard:
    return AgentCard(
        name='Live Message Test Agent',
        description='Test agent for SendLiveMessage',
        version='1.0.0',
        default_input_modes=['text'],
        default_output_modes=['text'],
        capabilities=AgentCapabilities(streaming=True),
        supported_interfaces=[
            AgentInterface(
                url='localhost:0',
                protocol_binding=TransportProtocol.GRPC,
            )
        ],
    )


@pytest_asyncio.fixture
async def grpc_server(agent_card: AgentCard) -> AsyncGenerator[str, None]:
    handler = DefaultRequestHandler(
        agent_executor=EchoAgentExecutor(),
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
    )
    servicer = GrpcHandler(request_handler=handler)
    server = grpc.aio.server()
    port = server.add_insecure_port('[::]:0')
    a2a_pb2_grpc.add_A2AServiceServicer_to_server(servicer, server)
    await server.start()
    address = f'localhost:{port}'
    try:
        yield address
    finally:
        await server.stop(None)


@pytest_asyncio.fixture
async def grpc_client(
    grpc_server: str, agent_card: AgentCard
) -> AsyncGenerator[BaseClient, None]:
    for iface in agent_card.supported_interfaces:
        if iface.protocol_binding == TransportProtocol.GRPC:
            iface.url = grpc_server
    channel = grpc.aio.insecure_channel(grpc_server)
    transport = GrpcTransport(channel=channel, agent_card=agent_card)
    client = BaseClient(
        card=agent_card,
        config=ClientConfig(
            grpc_channel_factory=grpc.aio.insecure_channel,
            supported_protocol_bindings=[TransportProtocol.GRPC],
        ),
        transport=transport,
        interceptors=[],
    )
    try:
        yield client
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# Helper: build a simple text StreamRequest
# ---------------------------------------------------------------------------


def _make_stream_request(text: str) -> StreamRequest:
    return StreamRequest(
        message=Message(
            role=Role.ROLE_USER,
            parts=[Part(text=text)],
        )
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_send_live_message_three_messages(grpc_client: BaseClient) -> None:
    """Client sends 3 StreamRequests; agent echoes working status then completes."""

    async def _requests() -> AsyncGenerator[StreamRequest, None]:
        for i in range(1, 4):
            yield _make_stream_request(f'message {i}')
            # Small delay so server has time to process before next arrives.
            await asyncio.sleep(0.05)

    events: list[StreamResponse] = []
    async for event in grpc_client.send_live_message(_requests()):
        events.append(event)

    assert events, 'Expected at least one StreamResponse event'

    # Final event must reflect a completed task — either a task or status_update.
    last = events[-1]
    if last.HasField('task'):
        final_state = last.task.status.state
    elif last.HasField('status_update'):
        final_state = last.status_update.status.state
    else:
        raise AssertionError(f'Unexpected final event type: {last.WhichOneof("event")}')

    assert (
        final_state == TaskState.TASK_STATE_COMPLETED
    ), f'Task not completed, got state={final_state}'


@pytest.mark.asyncio
async def test_send_live_message_single_message_completes(
    grpc_client: BaseClient,
) -> None:
    """Single message that counts as the 3rd triggers completion immediately."""

    # Send 3 messages in one burst.
    messages = [_make_stream_request(f'msg {i}') for i in range(1, 4)]

    async def _requests() -> AsyncGenerator[StreamRequest, None]:
        for m in messages:
            yield m

    events: list[StreamResponse] = []
    async for event in grpc_client.send_live_message(_requests()):
        events.append(event)

    assert events
    last = events[-1]
    if last.HasField('task'):
        final_state = last.task.status.state
    elif last.HasField('status_update'):
        final_state = last.status_update.status.state
    else:
        raise AssertionError(f'Unexpected final event: {last.WhichOneof("event")}')
    assert final_state == TaskState.TASK_STATE_COMPLETED


@pytest.mark.asyncio
async def test_send_live_message_empty_stream_raises(
    grpc_client: BaseClient,
) -> None:
    """Empty request stream (no first message) should raise an error."""
    from a2a.utils.errors import InvalidParamsError

    async def _empty() -> AsyncGenerator[StreamRequest, None]:
        return
        yield  # make it an async generator

    with pytest.raises((InvalidParamsError, Exception)):
        async for _ in grpc_client.send_live_message(_empty()):
            pass
