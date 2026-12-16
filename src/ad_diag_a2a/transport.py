"""A2A 1.0 JSON-RPC services, deliberately restricted to IPv4 loopback."""

from __future__ import annotations

import asyncio
import logging
import socket
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from typing import Any
from uuid import uuid4

import httpx
import uvicorn
from a2a import types as a2a
from a2a.client import A2ACardResolver, Client, ClientConfig, ClientFactory
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from google.protobuf.json_format import MessageToDict, ParseDict
from google.protobuf.struct_pb2 import Value
from starlette.applications import Starlette

from ad_diag.agents.runtime import supported_causes
from ad_diag_a2a.diagnostics import (
    COORDINATOR,
    SCOPES,
    FrozenResponses,
    Observation,
    reconcile,
    specialist,
)

JSON = "application/json"
Handler = Callable[[Observation], Awaitable[dict[str, Any]]]
LOG = logging.getLogger(__name__)


def data_part(payload: dict[str, Any]) -> a2a.Part:
    return a2a.Part(data=ParseDict(payload, Value()), media_type=JSON)


def unpack(parts: Any) -> dict[str, Any]:
    if len(parts) != 1 or not parts[0].HasField("data") or parts[0].media_type != JSON:
        raise ValueError("expected one JSON DataPart")
    data = MessageToDict(parts[0].data)
    if not isinstance(data, dict):
        raise TypeError("expected a JSON object")
    return data


class DiagnosisExecutor(AgentExecutor):
    def __init__(self, role: str, handler: Handler) -> None:
        self.role, self.handler = role, handler

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await event_queue.enqueue_event(
            a2a.Task(
                id=context.task_id,
                context_id=context.context_id,
                status=a2a.TaskStatus(state=a2a.TaskState.TASK_STATE_SUBMITTED),
                history=[context.message] if context.message else [],
            )
        )
        try:
            if not context.message or context.message.role != a2a.Role.ROLE_USER:
                raise ValueError("expected a user request")
            obs = Observation.model_validate(unpack(context.message.parts))
            obs.check(self.role)
        except (TypeError, ValueError):
            await updater.reject(updater.new_agent_message([a2a.Part(text="Invalid observation")]))
            return
        await updater.start_work()
        try:
            answer = await self.handler(obs)
        except Exception as error:
            # A missing cache entry, timeout or malformed child result must
            # never silently become an empty diagnosis or a fallback result.
            LOG.warning(
                "AD-DIAG %s failed for %s (%s, cause=%s)",
                self.role,
                obs.incident_id,
                type(error).__name__,
                type(error.__cause__).__name__ if error.__cause__ else "none",
            )
            await updater.failed(updater.new_agent_message([a2a.Part(text="Diagnosis failed")]))
            return
        await updater.add_artifact([data_part(answer)], name=self.role)
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def application(url: str, role: str, handler: Handler) -> Starlette:
    description = (
        "Delegate supported observations and reconcile AD-DIAG root causes and actions."
        if role == COORDINATOR
        else f"Return evidence-supported causes for the {role} scope."
    )
    card = a2a.AgentCard(
        name=f"AD-DIAG {role}",
        description=description,
        version="1.0.0",
        supported_interfaces=[
            a2a.AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version="1.0")
        ],
        capabilities=a2a.AgentCapabilities(streaming=False, push_notifications=False),
        default_input_modes=[JSON],
        default_output_modes=[JSON],
        skills=[
            a2a.AgentSkill(id=role, name=role, description=description, tags=["diagnostics", role])
        ],
    )
    requests = DefaultRequestHandler(
        agent_executor=DiagnosisExecutor(role, handler),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    return Starlette(
        routes=[*create_agent_card_routes(card), *create_jsonrpc_routes(requests, rpc_url="/")]
    )


async def discover(http: httpx.AsyncClient, url: str, role: str) -> Client:
    card = await A2ACardResolver(http, url).get_agent_card()
    if len(card.supported_interfaces) != 1 or [s.id for s in card.skills] != [role]:
        raise RuntimeError("unexpected AD-DIAG Agent Card")
    api = card.supported_interfaces[0]
    if (api.url, api.protocol_binding, api.protocol_version) != (url, "JSONRPC", "1.0"):
        raise RuntimeError("unexpected A2A endpoint or binding")
    config = ClientConfig(streaming=False, httpx_client=http, accepted_output_modes=[JSON])
    return ClientFactory(config).create(card)


def message(payload: dict[str, Any]) -> a2a.SendMessageRequest:
    return a2a.SendMessageRequest(
        message=a2a.Message(
            message_id=uuid4().hex, role=a2a.Role.ROLE_USER, parts=[data_part(payload)]
        )
    )


async def delegate(client: Client, role: str, obs: Observation) -> tuple[str, dict[str, Any]]:
    events = [e async for e in client.send_message(message(obs.model_dump()))]
    if len(events) != 1 or not events[0].HasField("task"):
        raise RuntimeError("expected a single A2A task")
    task = events[0].task
    if (
        task.status.state != a2a.TaskState.TASK_STATE_COMPLETED
        or not task.id
        or not task.context_id
    ):
        raise RuntimeError(f"{role} task did not complete: {a2a.TaskState.Name(task.status.state)}")
    saved = await client.get_task(a2a.GetTaskRequest(id=task.id))
    if (
        saved.id != task.id
        or saved.context_id != task.context_id
        or saved.status.state != task.status.state
        or len(saved.artifacts) != 1
        or saved.artifacts != task.artifacts
        or saved.artifacts[0].name != role
    ):
        raise RuntimeError("inconsistent task read-back")
    result = unpack(saved.artifacts[0].parts)
    if result.get("incident_id") != obs.incident_id:
        raise RuntimeError("mismatched incident")
    return task.id, result


def orchestrator(clients: dict[str, Client], cache: FrozenResponses | None) -> Handler:
    async def invoke(obs: Observation) -> dict[str, Any]:
        work = [(role, obs.scoped(role)) for role in SCOPES]
        requests = [
            delegate(clients[role], role, part)
            for role, part in work
            if supported_causes(part.features)
        ]
        results = await asyncio.gather(*requests)
        replies = [reply for _, reply in results]
        # Mounted research archives can be slow. Keep socket handling responsive.
        answer = (
            await asyncio.to_thread(reconcile, obs, replies, cache)
            if cache
            else reconcile(obs, replies, None)
        )
        answer["child_task_ids"] = [task_id for task_id, _ in results]
        return answer

    return invoke


def specialist_handler(role: str, cache: FrozenResponses | None) -> Handler:
    async def invoke(obs: Observation) -> dict[str, Any]:
        if cache:
            return await asyncio.to_thread(specialist, role, obs, cache)
        return specialist(role, obs, None)

    return invoke


class _EmbeddedServer(uvicorn.Server):
    # The enclosing asyncio runner owns signals for all five endpoints.
    def capture_signals(self) -> nullcontext[None]:
        return nullcontext()


@asynccontextmanager
async def serve(role: str, handler: Handler, port: int = 0) -> AsyncIterator[str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/"
        config = uvicorn.Config(
            application(url, role, handler),
            log_level="error",
            access_log=False,
            ws="none",
            lifespan="off",
            timeout_graceful_shutdown=3,
            # Keep idle connections longer than the client pool's five seconds.
            timeout_keep_alive=30,
            proxy_headers=False,
        )
        server = _EmbeddedServer(config)
        running = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            for _ in range(500):
                if running.done():
                    await running
                    raise RuntimeError("A2A service stopped before startup")
                if server.started:
                    break
                await asyncio.sleep(0.01)
            else:
                raise TimeoutError("A2A startup timed out")
            yield url
        finally:
            server.should_exit = True
            await running


@asynccontextmanager
async def cluster(
    cache: FrozenResponses | None = None, port: int = 0
) -> AsyncIterator[tuple[dict[str, str], dict[str, Client]]]:
    """Five independent loopback HTTP endpoints, one event loop, ephemeral stores."""
    async with AsyncExitStack() as stack:
        clients: dict[str, Client] = {}
        urls: dict[str, str] = {}
        for role in (*SCOPES, COORDINATOR):
            handler = (
                orchestrator(clients, cache)
                if role == COORDINATOR
                else specialist_handler(role, cache)
            )
            url = await stack.enter_async_context(
                serve(role, handler, port if role == COORDINATOR else 0)
            )
            urls[role] = url
            http = await stack.enter_async_context(httpx.AsyncClient(timeout=15, trust_env=False))
            clients[role] = await discover(http, url, role)
        yield urls, clients
