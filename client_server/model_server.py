"""WebSocket policy server."""

from __future__ import annotations

import asyncio
import hmac
import inspect
import logging
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from client_server.protocol.codec import decode_envelope, decode_frame, encode_frame
from client_server.protocol.exceptions import ErrorCode, WsError
from client_server.protocol.keepalive import normalize_ws_ping
from client_server.protocol.messages import MessageType
from client_server.protocol.schemas import Frame
from moravec_policy.utils.process_data import decode_obs_images

logger = logging.getLogger(__name__)

# Bound on cached responses kept for duplicate-request replay. The client
# retries a request at most once and immediately, so the replay window is a
# handful of in-flight requests; keep the cap small because each entry holds
# a full response frame (potentially a whole action-chunk result).
_RESPONSE_CACHE_SIZE = 256

# Bound on concurrently processed frames per connection. The bundled client
# is synchronous (one outstanding request), so this only protects against
# misbehaving peers flooding frames faster than the model can answer.
_MAX_INFLIGHT_RESPONSES = 128

# How long shutdown paths wait for still-running model calls before giving
# up. A hung model must not be able to block stop() (or a disconnecting
# client's connection handler) forever.
_SHUTDOWN_DRAIN_TIMEOUT_S = 30.0


def _ok_payload(result: Any = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": True}
    if result is not None:
        payload["result"] = result
    return payload


@dataclass
class PolicyServerConfig:
    host: str = "0.0.0.0"
    port: int = 19000
    # No keepalive by default: the evaluator checks liveness with its own request timeouts, and
    # a simulator that blocks for longer than ping_interval + ping_timeout must not lose a
    # healthy connection (INTEGRATION.md, Configuration).
    ws_ping_interval_s: float | None = None
    ws_ping_timeout_s: float | None = None
    policy_name: str | None = None
    # When set, a client must open the connection with `Authorization: Bearer <token>`.
    token: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.ws_ping_interval_s = normalize_ws_ping(
            self.ws_ping_interval_s, field_name="ws_ping_interval_s"
        )
        self.ws_ping_timeout_s = normalize_ws_ping(
            self.ws_ping_timeout_s, field_name="ws_ping_timeout_s"
        )


@dataclass
class PolicyServer:
    model: Any
    config: PolicyServerConfig = field(default_factory=PolicyServerConfig)
    _server: Server | None = field(default=None, init=False)
    _model_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock,
        init=False,
        repr=False,
    )
    # One stateful model per process. A session can resume on a replacement
    # socket, but no other session may interleave observations and actions.
    _owner: ServerConnection | None = field(default=None, init=False, repr=False)
    _session: tuple[str, str] | None = field(default=None, init=False)
    _needs_reset: bool = field(default=False, init=False)
    # Identifies this server process in HELLO_ACK; the client pins it and
    # refuses to continue if a reconnect lands on a different process (a
    # restarted server lost the model state and this cache).
    _instance_id: str = field(default_factory=lambda: uuid4().hex, init=False)
    # request_id -> (request type, response frame), for exactly-once semantics
    # across client reconnect retries (the client reuses the request_id when
    # retrying). The request type is kept to detect id reuse across types.
    _response_cache: OrderedDict[str, tuple[MessageType, Frame]] = field(
        default_factory=OrderedDict, init=False, repr=False
    )
    # request_id -> (request type, running execution). A retry can arrive while
    # the original attempt is STILL executing (e.g. long inference on the old
    # connection); the duplicate awaits the same task instead of running twice.
    _inflight: dict[str, tuple[MessageType, asyncio.Task[Frame | None]]] = field(
        default_factory=dict, init=False, repr=False
    )

    async def start(self) -> None:
        if self._server is not None:
            return
        self._server = await serve(
            self._handle_connection,
            self.config.host,
            self.config.port,
            max_size=None,
            # An observation frame is multi-MB of camera pixels (or already
            # JPEG-compressed buffers). Deflating that on every step costs
            # real CPU on the event loop thread for almost no size win, and
            # the stall delays the keepalive pongs.
            compression=None,
            ping_interval=self.config.ws_ping_interval_s,
            ping_timeout=self.config.ws_ping_timeout_s,
            process_request=self._authorize if self.config.token else None,
        )
        logger.info("websocket policy server listening on %s", self.url)

    def _authorize(self, connection: ServerConnection, request: Any) -> Any:
        given = request.headers.get("Authorization", "")
        if not hmac.compare_digest(given.encode(), f"Bearer {self.config.token}".encode()):
            return connection.respond(401, "Send Authorization: Bearer <token>.\n")
        return None

    async def stop(self) -> None:
        if self._server is None:
            return
        self._server.close()
        await self._server.wait_closed()
        self._server = None
        # Executions are shielded from their waiters' cancellation, so closing
        # the server can leave them running; drain them instead of letting the
        # loop tear down pending tasks. Bounded: a model call that hangs must
        # not turn stop() into a hang too.
        inflight = [task for _type, task in self._inflight.values()]
        if inflight:
            _done, still_running = await asyncio.wait(
                inflight, timeout=_SHUTDOWN_DRAIN_TIMEOUT_S
            )
            if still_running:
                logger.warning(
                    "%d model call(s) still running %ss after stop(); abandoning them",
                    len(still_running),
                    _SHUTDOWN_DRAIN_TIMEOUT_S,
                )

    async def serve_forever(self) -> None:
        await self.start()
        assert self._server is not None
        try:
            await self._server.serve_forever()
        finally:
            # Runs on cancellation too (e.g. Ctrl-C under asyncio.run), so
            # shielded model calls get their bounded drain instead of being
            # torn down mid-execution by loop shutdown.
            await self.stop()

    @property
    def url(self) -> str:
        port = self.config.port
        if self._server is not None and self._server.sockets:
            port = self._server.sockets[0].getsockname()[1]
        return f"ws://{self.config.host}:{port}"

    def _claim_model(self, socket: ServerConnection, frame: Frame, session_id: str) -> str | None:
        """Claim before looking up replay entries or scheduling any model work."""
        session = (frame.evaluation_id, session_id)
        if self._owner is not None and self._owner is not socket:
            if self._session != session or self._owner.close_code is None:
                return "Another client owns this policy. Use one server per active evaluation."
        if self._session != session:
            if self._owner is socket or self._inflight:
                return "A different evaluation is still active."
            if self._session is not None and frame.message_type not in (MessageType.RESET, MessageType.PREPARE_CASE):
                return "Start a new evaluation with reset before calling the policy."
            self._needs_reset = self._session is not None
            self._response_cache.clear()
            self._session = session
        self._owner = socket
        return None

    async def _handle_connection(self, websocket: ServerConnection) -> None:
        send_lock = asyncio.Lock()
        session_id = ""  # Older clients identify reconnects by evaluation_id alone.
        pending: set[asyncio.Task[None]] = set()

        async def respond(frame: Frame) -> None:
            try:
                if frame.message_type in (MessageType.HELLO, MessageType.CLOSE):
                    response = await self._dispatch_frame(frame)
                elif error := self._claim_model(websocket, frame, session_id):
                    response = self._error_reply(frame, ErrorCode.INVALID_FRAME, error)
                else:
                    response = await self.process_frame(frame)
                if response is None:
                    await websocket.close()
                    return
                try:
                    data = encode_frame(response)
                except Exception as exc:
                    # A result the codec cannot serialize (e.g. a torch tensor
                    # returned by the model) must fail loudly: without a reply
                    # the client would stall for its full request timeout. The
                    # unencodable response was already cached, so overwrite it
                    # too, or retries would replay the same poisoned entry.
                    logger.exception("policy server response is not serializable")
                    response = self._error_reply(
                        frame,
                        ErrorCode.INTERNAL,
                        f"response is not msgpack-serializable: {exc}",
                    )
                    self._cache_response(
                        frame.request_id, frame.message_type, response
                    )
                    data = encode_frame(response)
                async with send_lock:
                    await websocket.send(data)
            except asyncio.CancelledError:
                raise
            except ConnectionClosed as exc:
                # Expected when the original attempt's connection died
                # mid-request; the response is cached for the client's retry.
                logger.warning("response undeliverable, client gone: %s", exc)
            except Exception:
                logger.exception("failed to send policy server response")

        try:
            async for raw in websocket:
                if not isinstance(raw, (bytes, bytearray)):
                    continue
                try:
                    frame = decode_envelope(bytes(raw))
                except WsError as exc:
                    logger.error("invalid request frame: %s", exc)
                    # Best-effort ERROR reply: without one the client stalls
                    # for its full request timeout instead of failing fast.
                    await self._reject_invalid_frame(
                        websocket, send_lock, bytes(raw), exc
                    )
                    continue
                if frame.message_type == MessageType.HELLO:
                    session_id = str(frame.payload.get("session_id", ""))
                if len(pending) >= _MAX_INFLIGHT_RESPONSES:
                    # Backpressure: process inline instead of queuing yet
                    # another task for an overwhelmed connection.
                    await respond(frame)
                    continue
                task = asyncio.create_task(respond(frame))
                pending.add(task)
                task.add_done_callback(pending.discard)
        except ConnectionClosed:
            # Routine for dropped/restarted clients; not a handler failure.
            logger.debug("policy client disconnected")
        finally:
            if pending:
                # Let responses finish so their results land in the replay
                # cache for the client's retry — but bounded, so a hung model
                # cannot pin this connection handler forever.
                _done, still_running = await asyncio.wait(
                    pending, timeout=_SHUTDOWN_DRAIN_TIMEOUT_S
                )
                for task in still_running:
                    # Cancelling a respond task only detaches the waiter; the
                    # shielded execution keeps running and its result is still
                    # cached for a retry. stop() drains (or abandons) it.
                    task.cancel()
            if self._owner is websocket:
                self._owner = None

    async def _reject_invalid_frame(
        self,
        websocket: ServerConnection,
        send_lock: asyncio.Lock,
        raw: bytes,
        exc: WsError,
    ) -> None:
        """Answer an undecodable request with an ERROR frame when possible.

        The envelope failed validation, but the raw msgpack map often still
        carries a usable message_id (e.g. unknown message_type, missing
        evaluation_id). Without a reply the client waits out its full
        request timeout; a truly unparseable blob is silently dropped.
        """
        try:
            wire = decode_frame(raw)
            message_id = wire.get("message_id")
            if message_id is None:
                return
            error = Frame(
                message_type=MessageType.ERROR,
                request_id=str(message_id),
                evaluation_id=str(wire.get("evaluation_id") or ""),
                payload={
                    "code": exc.code.value,
                    "message": exc.message,
                    "details": exc.details,
                },
            )
            data = encode_frame(error)
        except Exception:
            return
        try:
            async with send_lock:
                await websocket.send(data)
        except Exception:
            logger.debug("failed to send invalid-frame error reply", exc_info=True)

    def _cache_response(
        self, request_id: str, msg_type: MessageType, response: Frame
    ) -> None:
        cache = self._response_cache
        cache[request_id] = (msg_type, response)
        cache.move_to_end(request_id)
        while len(cache) > _RESPONSE_CACHE_SIZE:
            cache.popitem(last=False)

    def _reused_id_error(self, frame: Frame, original: MessageType) -> Frame:
        logger.error(
            "request_id %s reused for %s after %s; refusing to answer",
            frame.request_id,
            frame.message_type.value,
            original.value,
        )
        return self._error_reply(
            frame,
            ErrorCode.INVALID_FRAME,
            f"request_id already used for a {original.value} request; "
            f"request ids must be unique per request",
        )

    async def process_frame(self, frame: Frame) -> Frame | None:
        # Exactly-once replay: a client that lost the response to a request
        # (connection dropped mid-flight) retries with the SAME request_id;
        # answer from the cache instead of executing the call a second time.
        cached = self._response_cache.get(frame.request_id)
        if cached is not None:
            original_type, response = cached
            if original_type != frame.message_type:
                # Replaying a mismatched response would be worse than failing.
                return self._reused_id_error(frame, original_type)
            self._response_cache.move_to_end(frame.request_id)
            logger.info(
                "duplicate request %s (%s); replaying cached response",
                frame.request_id,
                frame.message_type.value,
            )
            return response
        return await self._execute_once(frame)

    async def _execute_once(self, frame: Frame) -> Frame | None:
        entry = self._inflight.get(frame.request_id)
        if entry is not None:
            original_type, task = entry
            if original_type != frame.message_type:
                return self._reused_id_error(frame, original_type)
            logger.info(
                "request %s (%s) already in flight; awaiting its result",
                frame.request_id,
                frame.message_type.value,
            )
        else:
            task = asyncio.create_task(self._execute_frame(frame))
            self._inflight[frame.request_id] = (frame.message_type, task)
            task.add_done_callback(
                lambda _t, rid=frame.request_id: self._inflight.pop(rid, None)
            )
        # Shield: a cancellation of THIS waiter (e.g. its connection died)
        # must not kill the shared execution for the other waiter.
        return await asyncio.shield(task)

    async def _execute_frame(self, frame: Frame) -> Frame | None:
        try:
            async with self._model_lock:
                if self._needs_reset and frame.message_type == MessageType.PREPARE_CASE:
                    await self._handle_reset(frame)
                if self._needs_reset and frame.message_type != MessageType.RESET:
                    raise WsError(ErrorCode.RESET_FAILED, "Reset the model before continuing.")
                response = await self._dispatch_frame(frame)
        except WsError as exc:
            # The client only receives str(exc), so a model failure wrapped in
            # CALL_FAILED/RESET_FAILED would otherwise leave no
            # traceback anywhere. Protocol rejections carry no cause and stay
            # a one-liner.
            logger.error(
                "policy server %s request failed: %s",
                frame.message_type.value,
                exc.message,
                exc_info=exc.__cause__ is not None,
            )
            response = self._error_reply(frame, exc.code, exc.message, exc.details)
        except Exception as exc:
            logger.exception("policy server request failed")
            response = self._error_reply(frame, ErrorCode.INTERNAL, str(exc))
        if response is not None:
            self._cache_response(frame.request_id, frame.message_type, response)
        return response

    def _reply(
        self,
        frame: Frame,
        message_type: MessageType,
        payload: dict[str, Any] | None = None,
    ) -> Frame:
        return Frame(
            message_type=message_type,
            request_id=frame.request_id,
            evaluation_id=frame.evaluation_id,
            action_case_id=frame.action_case_id,
            trial_id=frame.trial_id,
            repeat_index=frame.repeat_index,
            step=frame.step,
            payload=payload or {},
        )

    def _error_reply(
        self,
        frame: Frame,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> Frame:
        return self._reply(
            frame,
            MessageType.ERROR,
            {
                "code": code.value,
                "message": message,
                "details": details or {},
            },
        )

    async def _invoke_method(self, method, *args: Any) -> Any:
        if inspect.iscoroutinefunction(method):
            return await method(*args)
        result = await asyncio.to_thread(method, *args)
        if inspect.isawaitable(result):
            return await result
        return result

    async def _dispatch_frame(self, frame: Frame) -> Frame | None:
        if frame.message_type == MessageType.HELLO:
            return self._reply(
                frame,
                MessageType.HELLO_ACK,
                {
                    "ok": True,
                    "server": "moravec_policy_server",
                    "server_instance_id": self._instance_id,
                    "policy_name": self.config.policy_name,
                },
            )
        if frame.message_type == MessageType.PREPARE_CASE:
            return await self._handle_prepare_case(frame)
        if frame.message_type == MessageType.RESET:
            return await self._handle_reset(frame)
        if frame.message_type == MessageType.CALL:
            return await self._handle_call(frame)
        if frame.message_type == MessageType.TRIAL_END:
            return await self._handle_trial_end(frame)
        if frame.message_type == MessageType.CLOSE:
            return None
        raise WsError(
            ErrorCode.UNKNOWN_MESSAGE_TYPE,
            f"unsupported request type: {frame.message_type.value}",
        )

    async def _handle_prepare_case(self, frame: Frame) -> Frame:
        case_meta = dict(frame.payload)
        if frame.action_case_id is not None:
            case_meta.setdefault("action_case_id", frame.action_case_id)

        hook = getattr(self.model, "prepare_case", None)
        hook_result = (
            await self._invoke_method(hook, case_meta) if callable(hook) else None
        )
        return self._reply(
            frame, MessageType.PREPARE_CASE_ACK, _ok_payload(hook_result)
        )

    async def _handle_reset(self, frame: Frame) -> Frame:
        self._needs_reset = True
        method = getattr(self.model, "reset", None)
        if not callable(method):
            raise WsError(ErrorCode.RESET_FAILED, "model.reset is not callable")
        # Reset episode state before supplying a new observation.
        try:
            result = await self._invoke_method(method)
        except Exception as exc:
            raise WsError(ErrorCode.RESET_FAILED, str(exc)) from exc
        self._needs_reset = False
        return self._reply(frame, MessageType.RESET_RESULT, _ok_payload(result))

    async def _handle_call(self, frame: Frame) -> Frame:
        # Dispatch public model methods:
        # call method(obs) when obs is provided, method() otherwise.
        func_name = frame.payload.get("func_name")
        if not isinstance(func_name, str) or not func_name or func_name.startswith("_"):
            raise WsError(
                ErrorCode.INVALID_FRAME,
                f"call payload has invalid func_name: {func_name!r}",
            )
        method = getattr(self.model, func_name, None)
        if not callable(method):
            raise WsError(
                ErrorCode.INVALID_FRAME, f"no model method named {func_name!r}"
            )

        obs = frame.payload.get("obs")
        if func_name in {"update_obs", "update_obs_batch"} and obs is None:
            raise WsError(ErrorCode.INVALID_FRAME, f"{func_name} payload missing obs")

        if obs is not None:
            try:
                # Decode for EVERY payload-carrying call, not just the standard
                # method names: adapters are forbidden from decoding themselves,
                # and a policy may expose custom RPCs that ship camera frames
                # (Mem_0's begin_episode/step). decode_obs_images only touches
                # dicts with a `vision` field and returns already-decoded values
                # untouched, so payloads that are not observations — notably
                # get_action_batch's env_idx_list — pass straight through.
                #
                # JPEG decode is CPU-bound (a batched obs can be N envs x M
                # cameras); run it off the event loop for the same reason
                # compression is disabled — a blocked loop delays keepalive
                # pongs and every other connection.
                obs = await asyncio.to_thread(decode_obs_images, obs)
            except ValueError as exc:
                raise WsError(ErrorCode.INVALID_FRAME, str(exc)) from exc

        start = time.perf_counter()
        try:
            if obs is None:
                result = await self._invoke_method(method)
            else:
                result = await self._invoke_method(method, obs)
        except Exception as exc:
            raise WsError(ErrorCode.CALL_FAILED, str(exc)) from exc

        payload = _ok_payload(result)
        payload["latency_ms"] = (time.perf_counter() - start) * 1000.0
        return self._reply(frame, MessageType.CALL_RESULT, payload)

    async def _handle_trial_end(self, frame: Frame) -> Frame:
        hook = getattr(self.model, "on_trial_end", None)
        hook_result = (
            await self._invoke_method(hook, dict(frame.payload))
            if callable(hook)
            else None
        )
        return self._reply(frame, MessageType.TRIAL_END_ACK, _ok_payload(hook_result))


def serve_model(model: Any, *, host: str = "127.0.0.1", port: int = 6000, **config: Any) -> None:
    """Serve any object with reset(), update_obs(obs) and get_action() until interrupted.

    Clients need the token in MORAVEC_POLICY_TOKEN when that is set.
    """
    settings = PolicyServerConfig(host=host, port=port, token=os.environ.get("MORAVEC_POLICY_TOKEN") or None, **config)
    try:
        asyncio.run(PolicyServer(model, settings).serve_forever())
    except KeyboardInterrupt:
        print("\nShutting down the policy server...")
