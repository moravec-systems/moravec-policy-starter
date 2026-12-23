"""A policy client that accepts only what a Moravec station accepts.

`moravec-validate` and the simulator use it, so a reply a station would refuse fails here first:
one binary frame per request, at most 1 MiB, with bool, integer, float or complex numpy values.
"""
from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from typing import Any

import msgpack
import numpy as np
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from client_server.protocol.codec import encode_frame

MAX_REPLY_BYTES = 1024 * 1024
_REPLIES = {"hello": "hello_ack", "reset": "reset_result", "call": "call_result", "trial_end": "trial_end_ack"}
_DTYPES = {np.dtype(order + code).str: np.dtype(order + code)
           for code in ("b1", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f2", "f4", "f8", "c8", "c16")
           for order in "<>"}


class ReplyRefused(Exception):
    """The server sent something a station does not accept."""


class PolicyFailed(Exception):
    """The policy answered with an error, or stopped answering."""


class Unauthorized(PolicyFailed):
    """The server refused the token."""


def _numpy(obj: dict) -> Any:
    """Rebuild numpy values without ever unpickling."""
    if b"nd" not in obj:
        return obj
    dtype = _DTYPES.get(obj.get(b"type")) if isinstance(obj.get(b"type"), str) else None
    if dtype is None or obj.get(b"kind", b"") != b"":
        raise ReplyRefused(f"numpy dtype {str(obj.get(b'type'))[:60]!r}; send bool, integer or float arrays")
    shape = obj.get(b"shape", []) if obj[b"nd"] else []
    data = obj.get(b"data")
    if not isinstance(data, bytes) or len(data) != math.prod(shape) * dtype.itemsize:
        raise ReplyRefused("a numpy array whose data does not match its shape")
    array = np.frombuffer(data, dtype=dtype).reshape(shape)
    return array if obj[b"nd"] else array[()]


def decode_reply(raw: str | bytes) -> dict:
    if isinstance(raw, str):
        raise ReplyRefused("a text frame; send MessagePack in binary frames")
    if len(raw) > MAX_REPLY_BYTES:
        raise ReplyRefused(f"a reply of {len(raw)} bytes; the limit is {MAX_REPLY_BYTES}")
    try:
        frame = msgpack.unpackb(raw, raw=False, strict_map_key=False, object_hook=_numpy, max_ext_len=0,
                                max_array_len=64 * 1024, max_map_len=1024)
    except ReplyRefused:
        raise
    except Exception as error:
        raise ReplyRefused(f"a frame that is not valid MessagePack: {error}") from error
    if not isinstance(frame, dict) or not isinstance(frame.get("payload"), dict) \
            or not all(isinstance(frame.get(key), str) for key in ("message_type", "message_id")):
        raise ReplyRefused("a frame without message_type, message_id and payload")
    return frame


class StationClient:
    """`token` is sent as `Authorization: Bearer <token>` when the connection opens."""

    def __init__(self, url: str, *, token: str | None = None, timeout_s: float = 120.0) -> None:
        self.timeout_s, self.trial_id, self.step = timeout_s, None, 0
        if token and not url.startswith("wss://") and not any(host in url for host in ("//127.0.0.1", "//localhost")):
            raise ValueError("refusing to send a token over an unencrypted connection; use wss://")
        headers = {"Authorization": f"Bearer {token}"} if token else None
        try:
            self._ws = connect(url, additional_headers=headers, max_size=MAX_REPLY_BYTES, compression=None,
                               ping_interval=None, proxy=None, open_timeout=30).__enter__()  # closed in close()
        except InvalidStatus as error:
            if error.response.status_code in (401, 403):
                raise Unauthorized(f"the server refused the token (HTTP {error.response.status_code})") from error
            raise
        self.policy_name = self._request("hello", {})["payload"].get("policy_name")

    def __enter__(self) -> StationClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._ws.close()

    def reset(self, trial_id: str) -> None:
        self.trial_id, self.step = trial_id, 0
        self._request("reset", {"trial_id": trial_id})

    def trial_end(self, **result) -> None:
        self._request("trial_end", {**result, "trial_id": self.trial_id})

    def call(self, func_name: str, obs: Any = None) -> Any:
        payload = {"func_name": func_name} if obs is None else {"func_name": func_name, "obs": obs}
        result = self._request("call", payload)["payload"].get("result")
        self.step += func_name.startswith("get_action")
        return result

    def expect_silence(self, seconds: float = 0) -> None:
        """A station drops a server that sends anything it was not asked for."""
        try:
            raw = self._ws.recv(timeout=seconds)
        except TimeoutError:
            return
        except ConnectionClosed as error:
            raise PolicyFailed(f"the server closed the connection: {error}") from error
        raise ReplyRefused(f"an extra frame of {len(raw)} bytes that answers no request")

    def _request(self, kind: str, payload: dict) -> dict:
        self.expect_silence()
        message_id = uuid.uuid4().hex
        frame = {"message_type": kind, "message_id": message_id, "evaluation_id": "local", "action_case_id": None,
                 "trial_id": self.trial_id, "repeat_index": None, "step": self.step,
                 "sent_at": datetime.now(timezone.utc).isoformat(), "payload": payload}
        try:
            self._ws.send(encode_frame(frame))
            reply = decode_reply(self._ws.recv(timeout=self.timeout_s))
        except TimeoutError as error:
            raise PolicyFailed(f"no answer to {kind} within {self.timeout_s:g} s") from error
        except ConnectionClosed as error:
            sent = error.sent
            if sent is not None and sent.code == 1009:
                raise ReplyRefused(f"a reply over the limit of {MAX_REPLY_BYTES} bytes") from error
            raise PolicyFailed(f"the server closed the connection during {kind}: {error}") from error
        if reply["message_id"] != message_id:
            raise ReplyRefused("a frame that answers no request")
        if reply["message_type"] == "error":
            raise PolicyFailed(f"{reply['payload'].get('code')}: {str(reply['payload'].get('message'))[:1000]}")
        if reply["message_type"] != _REPLIES[kind]:
            raise ReplyRefused(f"{reply['message_type']!r} in answer to {kind}")
        return reply
