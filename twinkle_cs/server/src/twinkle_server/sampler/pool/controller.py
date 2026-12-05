# Copyright (c) ModelScope Contributors. All rights reserved.
"""Sampling pool decisions; generation ownership outlives HTTP and future timeouts."""

from __future__ import annotations
import asyncio
import logging
import math
import time
import uuid
from contextlib import AsyncExitStack
from contextvars import Context
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Literal

import json
from starlette.datastructures import Headers

if TYPE_CHECKING:
    from twinkle_server.lifecycle.proxy import ForwardedReply, ForwardedRequest

from twinkle.protocol.headers import H_CLIENT_ID, H_REQUEST_ID, H_SAMPLE_IDEMPOTENCY_SUPPORTED, H_SESSION_ID
from twinkle_server.checkpoint.checkpoint_manager import await_checkpoint_io
from twinkle_server.checkpoint.versions import CheckpointPin
from twinkle_server.config.application_spec import SamplerArgs
from twinkle_server.config.resource_options import ResourceOptions
from twinkle_server.exceptions import RequestRejectedError, ResourceExhaustedError
from twinkle_server.identity import sampler_controller_name, sampling_pool_id
from twinkle_server.resources.allocation import CapacityUnavailableError
from twinkle_server.resources.instances import InstanceLifecycle
from twinkle_server.sampler.concurrency import SamplerConcurrency
from twinkle_server.sampler.submission import SampleSubmission, existing_sample
from twinkle_server.sampler.weights import hold_sampling_checkpoint, is_full_checkpoint
from twinkle_server.state import get_server_state
from twinkle_server.state.models import FutureFailureRecord
from twinkle_server.task_errors import task_error_payload
from twinkle_server.telemetry.tracing import extract_context, traced_operation

logger = logging.getLogger(__name__.replace('twinkle_server', 'twinkle.server', 1))
_CONTROL_ENDPOINTS = frozenset(
    {"twinkle/set_template", "twinkle/add_adapter_to_sampler", "twinkle/apply_patch", "twinkle/unload_adapter_paths"}
)
_SAMPLING_ENDPOINTS = frozenset(
    {"twinkle/sample", "twinkle/sample_stream", "twinkle/sample_to_data_plane", "twinkle/encode", "tinker/asample"}
)


@dataclass
class SamplingInstance:
    identity: str
    epoch: str
    state: Literal["STARTING", "READY", "DRAINING", "QUARANTINED", "STOPPED"] = "STARTING"
    application: str | None = None
    devices: list[str] = field(default_factory=list)
    requests: set[str] = field(default_factory=set)
    last_finished: float = 0
    failure: str | None = None


class SamplerController:
    def __init__(self, args: SamplerArgs, driver, budgets: dict, *, clock=time.monotonic):
        self.args, self.driver, self.clock = args, driver, clock
        self.budgets = ResourceOptions.model_validate(budgets)
        self.epoch = uuid.uuid4().hex
        self.instances = {}
        self.lifecycle = InstanceLifecycle("Sampling")
        self._actions = []
        self._base_path = None
        self._replay_checkpoints: dict[str, CheckpointPin] = {}
        self._lock = asyncio.Lock()
        self._config_lock = asyncio.Lock()
        self._guard = SamplerConcurrency()
        self._ready = False
        self._stopping = False
        self._initialization = None
        self._monitor_task = None
        self._sample_replies: dict[str, tuple[str, asyncio.Future]] = {}

    def _owned_count(self):
        return self.lifecycle.owned_count(self.instances.values())

    def _ready_instances(self):
        return [instance for instance in self.instances.values() if instance.state == "READY"]

    def _new_instance(self):
        if not self.lifecycle.headroom(self.instances.values(), self.args.max_replicas):
            raise ResourceExhaustedError("Sampling replica limit reached")
        instance = SamplingInstance("sampler_" + uuid.uuid4().hex, self.epoch, last_finished=self.clock())
        self.instances[instance.identity] = instance
        self.lifecycle.start(instance.identity, lambda: self._start(instance))
        return instance

    async def initialize(self):
        if self._initialization is None:
            self._initialization = asyncio.create_task(self._initialize(), context=Context())
        await asyncio.shield(self._initialization)

    async def _initialize(self):
        await self.driver.recover_orphans()
        try:
            for _ in range(self.args.min_replicas):
                instance = self._new_instance()
                await asyncio.shield(self.lifecycle.startups[instance.identity])
            self._ready = True
        except Exception:
            self._stopping = True
            await asyncio.gather(*(self._close(instance) for instance in list(self.instances.values())))
            raise

    async def _start(self, instance):
        async def startup():
            await self.driver.start(instance)
            async with self._config_lock:
                if self._stopping or instance.state != "STARTING":
                    raise ResourceExhaustedError("Sampling startup no longer owns this instance")
                for action in self._actions:
                    if "base_path" in action:
                        await self.driver.load_weights(instance, action["base_path"])
                    else:
                        reply = await self._invoke_finished(instance, action)
                        if reply["status"] >= 400:
                            raise RuntimeError("Sampler control replay failed")
                instance.state = "READY"
                instance.last_finished = self.clock()

        try:
            # Replaying control state is part of readiness, inside the same budget.
            await asyncio.wait_for(startup(), self.budgets.startup_timeout_s)
        except BaseException:
            await self._close(instance)
            raise

    async def _select(self):
        while True:
            async with self._lock:
                if self._stopping or not self._ready:
                    raise ResourceExhaustedError("Sampling pool is not ready")
                ready = self._ready_instances()
                active = sum(len(instance.requests) for instance in self.instances.values())
                desired = min(
                    self.args.max_replicas,
                    max(self.args.min_replicas, math.ceil((active + 1) / self.args.target_ongoing_requests)),
                )
                if self._owned_count() < desired:
                    self._new_instance()
                if ready:
                    instance = min(ready, key=lambda item: (len(item.requests), item.identity))
                    ticket = uuid.uuid4().hex
                    instance.requests.add(ticket)
                    return instance, ticket
                pending = [task for task in self.lifecycle.startups.values() if not task.done()]
                if not pending:
                    raise ResourceExhaustedError("No available sampler instance; device allocation was not confirmed")
            await asyncio.wait_for(asyncio.shield(pending[0]), self.budgets.startup_timeout_s)

    async def _invoke_finished(self, instance, payload):
        ticket = uuid.uuid4().hex
        reply = await self.driver.invoke(instance, ticket, payload)
        await self.driver.wait_operation(instance, ticket)
        return reply

    @staticmethod
    def _action_key(action):
        if "base_path" in action:
            return ("base_path",)
        endpoint = action["endpoint"]
        if endpoint == "twinkle/set_template":
            return (endpoint,)
        if endpoint == "twinkle/add_adapter_to_sampler":
            # Match the session scope used by resolve_twinkle_adapter_name.
            headers = {key.lower(): value for key, value in action["headers"]}
            owner = headers.get(b"twinkle-authorization") or headers.get(b"authorization")
            scope = (headers.get(H_SESSION_ID.lower().encode()) or headers.get(H_CLIENT_ID.lower().encode())
                     or headers.get(H_REQUEST_ID.encode()))
            return endpoint, owner, scope, json.loads(action["body"])["adapter_name"]
        return None

    def _remember(self, action):
        """Compact overwritten state only within the segment after the last opaque patch."""
        key = self._action_key(action)
        if key is not None:
            for index in range(len(self._actions) - 1, -1, -1):
                previous = self._actions[index]
                if previous.get("endpoint") == "twinkle/apply_patch":
                    break
                if self._action_key(previous) == key:
                    del self._actions[index]
        if ("base_path" in action and action["base_path"] is None
                and not any(previous.get("endpoint") == "twinkle/apply_patch" for previous in self._actions)):
            # Fresh replicas already start with the original weights.
            return
        self._actions.append(deepcopy(action))

    async def _release_replay_checkpoint(self, checkpoint):
        pending = asyncio.get_running_loop().run_in_executor(None, checkpoint.close)
        try:
            await await_checkpoint_io(pending)
        except OSError:
            logger.warning("Could not reclaim released checkpoint %s", checkpoint.path, exc_info=True)

    async def _release_superseded_checkpoints(self):
        referenced = {action.get("base_path") for action in self._actions}
        for path in self._replay_checkpoints.keys() - referenced:
            await self._release_replay_checkpoint(self._replay_checkpoints.pop(path))

    async def _release(self, instance, ticket):
        async with self._lock:
            # Unknown completion retains ownership until shutdown is confirmed.
            if instance.state not in ("DRAINING", "QUARANTINED"):
                instance.requests.discard(ticket)
                instance.last_finished = self.clock()

    async def _fence(self, replicas):
        async with self._lock:
            for replica in replicas:
                if replica.state != "STOPPED":
                    replica.state = "DRAINING"
        await asyncio.gather(*(self._close(replica) for replica in replicas))

    async def _mutate(self, payload=None, full_path=None, *, managed_checkpoint=False):
        # Lock order: config -> state. Never wait for startup while holding config,
        # because startup also replays the committed configuration under that lock.
        seed, seed_ticket = await self._select()
        replicas = []
        ticket = uuid.uuid4().hex
        new_checkpoint = None
        try:
            async with self._config_lock:
                async with self._lock:
                    if self._stopping:
                        raise ResourceExhaustedError("Sampling pool is stopping")
                    replicas = self._ready_instances()
                    if not replicas:
                        raise ResourceExhaustedError("No ready sampler for control update")
                    for replica in replicas:
                        replica.requests.add(ticket)

                replay_checkpoint = self._replay_checkpoints.get(full_path)
                if managed_checkpoint and full_path and replay_checkpoint is None:
                    new_checkpoint = replay_checkpoint = CheckpointPin(full_path)
                    pending = asyncio.get_running_loop().run_in_executor(None, replay_checkpoint.acquire)
                    await await_checkpoint_io(pending)

                async def broadcast():
                    response = None
                    applied = False
                    for replica in replicas:
                        if payload is None:
                            await self.driver.load_weights(replica, full_path)
                        else:
                            response = await self._invoke_finished(replica, payload)
                            if response["status"] >= 400:
                                return response, applied
                        applied = True
                    return response, applied

                try:
                    response, applied = await asyncio.wait_for(
                        broadcast(), self.args.queue_config.effective_execution_timeout)
                    if response is not None and response["status"] >= 400:
                        # A 4xx is a Decision_Boundary-left rejection (see RequestRejectedError):
                        # the replica validated the request and changed nothing. While no replica
                        # has applied the op, the pool is still homogeneous -- return the rejection
                        # to the caller WITHOUT fencing healthy replicas. Fence only when a
                        # server-side failure left replica state unknown (>=500) or an earlier
                        # replica in the sequential broadcast already applied (state diverged).
                        if response["status"] >= 500 or applied:
                            await self._fence(replicas)
                        return response
                    # A health probe or shutdown can invalidate a participant while
                    # its RPC is pending. Such an ACK must not commit pool state.
                    if any(replica.state != "READY" for replica in replicas):
                        raise ResourceExhaustedError("Sampler changed state during control update")
                    if payload is None:
                        self._base_path = full_path
                        replay_path = str(replay_checkpoint.path) if replay_checkpoint is not None else full_path
                        self._remember({"base_path": replay_path})
                        if new_checkpoint is not None:
                            self._replay_checkpoints[replay_path] = new_checkpoint
                            new_checkpoint = None
                        await self._release_superseded_checkpoints()
                    elif payload["endpoint"] != "twinkle/unload_adapter_paths":
                        self._remember(payload)
                    return response
                except BaseException:
                    await self._fence(replicas)
                    raise
        finally:
            if new_checkpoint is not None:
                await self._release_replay_checkpoint(new_checkpoint)
            for replica in replicas:
                await self._release(replica, ticket)
            await self._release(seed, seed_ticket)

    async def request(self, payload: ForwardedRequest, stream_queue=None, *,
                      submission: SampleSubmission | None = None, owner_token: str | None = None,
                      checkpoint: tuple[str, str] | None = None) -> ForwardedReply:
        await self.initialize()
        endpoint = payload["endpoint"]
        if endpoint == "twinkle/create":
            return {
                "status": 200,
                "headers": [
                    (b"content-type", b"application/json"),
                    (H_SAMPLE_IDEMPOTENCY_SUPPORTED.lower().encode(), b"1"),
                ],
                "body": b'{"status":"ok"}',
            }
        control = endpoint in _CONTROL_ENDPOINTS
        selects_weights = endpoint in _SAMPLING_ENDPOINTS
        full_path = None
        managed_checkpoint = False
        if submission is not None and submission.request_id in self._sample_replies:
            fingerprint, reply_ready = self._sample_replies[submission.request_id]
            if fingerprint != submission.fingerprint:
                raise RequestRejectedError("Sample idempotency key was already used for a different submission")
            return await asyncio.shield(reply_ready)

        reply_ready = asyncio.get_running_loop().create_future()
        if submission is not None:
            self._sample_replies[submission.request_id] = (submission.fingerprint, reply_ready)

            def clear_submission(reply):
                self._sample_replies.pop(submission.request_id, None)
                # The disconnected original caller might never collect an exception.
                if not reply.cancelled():
                    reply.exception()

            reply_ready.add_done_callback(clear_submission)

        tracked_tinker = endpoint == "tinker/asample" and submission is not None

        def json_reply(status, body):
            return {"status": status, "headers": [(b"content-type", b"application/json")],
                    "body": json.dumps(body).encode()}

        def receipt():
            return json_reply(200, {"request_id": submission.request_id, "model_id": None})

        async def operation():
            instance = None
            ticket = None
            try:
                if control:
                    reply_ready.set_result(await self._mutate(payload=payload))
                    return
                if selects_weights and full_path != self._base_path:
                    # A missing checkpoint selects the sampler's original base weights.
                    await self._mutate(full_path=full_path, managed_checkpoint=managed_checkpoint)
                # This background operation survives cancellation of the forwarding RPC.
                parent = extract_context(Headers(raw=payload["headers"]))
                with traced_operation("sampler.wait_for_replica", parent_context=parent):
                    instance, ticket = await self._select()
                response = await self.driver.invoke(instance, ticket, payload, stream_queue)
                if not reply_ready.done():
                    reply_ready.set_result(response)
                # A pending future reply is not evidence that the generation stopped.
                await asyncio.wait_for(
                    self.driver.wait_operation(instance, ticket), self.args.queue_config.absolute_future_ttl(1)
                )
            except BaseException as error:
                if instance is None and endpoint == "tinker/asample" and isinstance(error, CapacityUnavailableError):
                    # No replica accepted this request, so a capacity failure can settle its receipt.
                    message = f"Sampler {self.driver.base_model or self.args.model_id}: {error}"
                    if tracked_tinker:
                        await get_server_state().futures.reject_submission(
                            submission.request_id, submission.fingerprint, owner_token,
                            FutureFailureRecord(reason_code="capacity_unavailable", attribution="user",
                                                message=message),
                        )
                        reply_ready.set_result(receipt())
                    else:
                        request_id = Headers(raw=payload["headers"]).get(H_REQUEST_ID) or uuid.uuid4().hex
                        reply_ready.set_result(json_reply(409, task_error_payload(
                            message, request_id=request_id, error_code=409, category="user")))
                    return
                if not reply_ready.done():
                    reply_ready.set_exception(error)
                if instance is not None:
                    await self._close(instance)
                raise
            finally:
                if instance is not None and ticket is not None:
                    await self._release(instance, ticket)

        async def read_if_weights_match():
            # Check the weights while holding the same guard that all writers use.
            if selects_weights and full_path != self._base_path:
                return False
            await operation()
            return True

        async def dispatch(timeout):
            if control or full_path is not None:
                await self._guard.run(operation, exclusive=True, queue_timeout=timeout)
            else:
                deadline = asyncio.get_running_loop().time() + timeout
                if not await self._guard.run(read_if_weights_match, queue_timeout=timeout):
                    remaining = max(0.0, deadline - asyncio.get_running_loop().time())
                    await self._guard.run(operation, exclusive=True, queue_timeout=remaining)

        async def guarded():
            nonlocal full_path, managed_checkpoint
            try:
                # A concurrent retry may have missed a receipt at ingress while this pool was cold.
                if (tracked_tinker and not self._ready_instances()
                        and await existing_sample(get_server_state(), submission, owner_token)):
                    reply_ready.set_result(receipt())
                    return
                timeout = self.args.queue_config.queue_timeout
                if checkpoint is None:
                    await dispatch(timeout)
                    return
                token, uri = checkpoint
                loop = asyncio.get_running_loop()
                deadline = loop.time() + timeout
                async with AsyncExitStack() as stack:
                    try:
                        async with asyncio.timeout_at(deadline):
                            path, managed_checkpoint = await stack.enter_async_context(
                                hold_sampling_checkpoint(token, uri)
                            )
                            payload["checkpoint_path"] = path
                            full_path = path if await asyncio.to_thread(is_full_checkpoint, path) else None
                    except TimeoutError as error:
                        raise ResourceExhaustedError("Timed out waiting for sampler checkpoint access") from error
                    await dispatch(max(0.0, deadline - loop.time()))
            except BaseException as error:
                if not reply_ready.done():
                    reply_ready.set_exception(error)
                raise

        # Ray Serve cancels downstream calls carrying the HTTP request context,
        # even if the asyncio waiter is shielded. This job owns GPU resources
        # beyond that request. Its trace parent comes from the forwarded headers.
        Context().run(self.lifecycle.spawn, guarded())
        return await asyncio.shield(reply_ready)

    async def _close(self, instance):
        if instance.state == "STOPPED":
            return
        instance.state = "DRAINING"

        async def quarantined(error):
            instance.state = "QUARANTINED"
            instance.failure = str(error)

        async def stopped():
            instance.state = "STOPPED"
            instance.requests.clear()

        await self.lifecycle.close(
            instance.identity,
            lambda: self.driver.shutdown(instance),
            self.budgets.shutdown_timeout_s,
            stopped,
            quarantined,
        )

    async def sweep(self):
        async with self._lock:
            ready = sorted(self._ready_instances(), key=lambda instance: instance.last_finished)
            removable = max(0, len(ready) - self.args.min_replicas)
            victims = [
                instance
                for instance in ready
                if not instance.requests and self.clock() - instance.last_finished >= self.args.idle_timeout_s
            ][:removable]
            for instance in victims:
                instance.state = "DRAINING"
            missing = self.lifecycle.missing(
                self.instances.values(),
                self.args.min_replicas,
                self.args.max_replicas,
                lambda instance: instance.state in ("READY", "STARTING"),
            )
            if not self._stopping:
                for _ in range(missing):
                    self._new_instance()
        for instance in list(self.instances.values()):
            if instance.state in ("DRAINING", "QUARANTINED"):
                self.lifecycle.spawn(self._close(instance))
            elif instance.state == "STOPPED" and not instance.requests:
                self.instances.pop(instance.identity, None)
                self.lifecycle.startups.pop(instance.identity, None)

    async def _monitor(self):
        async def health(instance):
            healthy = await self.lifecycle.health(instance.identity, lambda: self.driver.health(instance))
            if healthy is False:
                await self._close(instance)

        while not self._stopping:
            try:
                for instance in self._ready_instances():
                    self.lifecycle.spawn_once(("health", instance.identity), lambda item=instance: health(item))
                await self.sweep()
            except Exception:
                logger.exception("Sampler monitor failed; ownership remains reserved")
            await asyncio.sleep(self.budgets.sweep_interval_s)

    async def diagnostics(self):
        await self.initialize()
        return {
            "ready": self._ready and not self._stopping and len(self._ready_instances()) >= self.args.min_replicas,
            "epoch": self.epoch,
            "instances": [
                {**asdict(instance), "requests": len(instance.requests)} for instance in self.instances.values()
            ],
        }

    async def shutdown(self):
        self._stopping = True
        self._ready = False
        if self._monitor_task is not None:
            self._monitor_task.cancel()
            await asyncio.gather(self._monitor_task, return_exceptions=True)
        for task in list(self.lifecycle.startups.values()):
            if not task.done():
                task.cancel()
        await asyncio.gather(*tuple(self.lifecycle.startups.values()), return_exceptions=True)
        await asyncio.gather(*(self._close(instance) for instance in list(self.instances.values())))
        self._guard.close()
        await self.lifecycle.join()
        self.lifecycle.require_released(self.instances.values())
        self._actions.clear()
        await self._release_superseded_checkpoints()
