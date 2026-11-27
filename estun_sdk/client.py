"""Synchronous Codroid requests over a persistent WebSocket."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import math
import time
from typing import Any

import websocket


class CodroidError(RuntimeError):
    """A controller rejection, malformed reply, or connection failure."""

    def __init__(self, message: str, reply: Reply | None = None):
        super().__init__(message)
        self.reply = reply


@dataclass(frozen=True)
class Timestamp:
    unix_ns: int
    monotonic_ns: int
    local_iso: str

    @classmethod
    def now(cls) -> Timestamp:
        return cls(time.time_ns(), time.perf_counter_ns(),
                   datetime.now().astimezone().isoformat(timespec="microseconds"))


@dataclass(frozen=True)
class Reply:
    request: dict[str, Any]
    raw_response: str
    sent: Timestamp
    received: Timestamp
    envelope: dict[str, Any]

    @property
    def data(self) -> Any:
        return self.envelope["data"]["data"]

    @property
    def controller_time(self) -> Any:
        return self.envelope.get("time", self.envelope.get("timestamp"))

    @property
    def rtt_ms(self) -> float:
        return (self.received.monotonic_ns - self.sent.monotonic_ns) / 1e6

    def position(self, keys: tuple[str, ...]) -> tuple[float, ...]:
        try:
            values = tuple(float(self.data[key]) for key in keys)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise CodroidError("Invalid position fields", self) from exc
        if not all(math.isfinite(value) for value in values):
            raise CodroidError("Nonfinite position fields", self)
        return values


class CodroidClient:
    """Use one client per polling worker. Requests are synchronous and never retried."""

    JOINT_KEYS = tuple(f"jntpos{i}" for i in range(1, 7))
    TCP_KEYS = tuple("xyzabc")

    def __init__(self, host: str, port: int = 9000, *, timeout: float = 3.0):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive number of seconds")
        authority = f"[{host}]" if ":" in host else host
        self.url = f"ws://{authority}:{port}"
        self.host = host
        self.timeout = timeout
        self._socket = None
        self._request_id = 0

    def connect(self) -> CodroidClient:
        if self._socket is None:
            try:
                self._socket = websocket.create_connection(
                    self.url, timeout=self.timeout, http_no_proxy=[self.host]
                )
            except (OSError, websocket.WebSocketException) as exc:
                raise CodroidError(f"Cannot connect to {self.url}: {exc}") from exc
        return self

    def close(self) -> None:
        if self._socket is not None:
            sock, self._socket = self._socket, None
            sock.close(timeout=min(self.timeout, 1.0))

    def __enter__(self) -> CodroidClient:
        return self.connect()

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def request(self, action: str, data: Any, *, request_type: str = "common") -> Reply:
        """Send a documented Codroid action and validate the two response codes."""
        sock = self._socket
        if sock is None:
            raise CodroidError("Connect the client before sending a request")

        self._request_id += 1
        request = {"id": self._request_id, "type": request_type, "action": action, "data": data}
        payload = json.dumps(request, allow_nan=False)
        try:
            sock.settimeout(self.timeout)
            sent = Timestamp.now()
            deadline_ns = sent.monotonic_ns + int(self.timeout * 1e9)
            sock.send(payload)
            while True:
                remaining = (deadline_ns - time.perf_counter_ns()) / 1e9
                if remaining <= 0:
                    raise TimeoutError("response deadline exceeded")
                sock.settimeout(remaining)
                raw = sock.recv()
                received = Timestamp.now()
                if not raw:
                    raise ConnectionError("controller closed the connection")
                envelope = json.loads(raw)
                if isinstance(envelope, dict) and envelope.get("id") == request["id"]:
                    break
        except (OSError, ValueError, websocket.WebSocketException) as exc:
            self.close()
            raise CodroidError(f"{action}: {exc}") from exc

        reply = Reply(request, raw, sent, received, envelope)
        body = envelope.get("data")
        if envelope.get("code") != 200 or not isinstance(body, dict) or body.get("code") != 0:
            raise CodroidError(f"{action}: controller returned an error", reply)
        return reply

    def read_joints(self) -> Reply:
        """Read the current six joint positions in controller units."""
        return self.request("getCurAPos", [])

    def read_tcp(self) -> Reply:
        """Read the current TCP in the controller's active reference frame."""
        return self.request("getCurCPos", [])

    def joint_position(self) -> tuple[float, ...]:
        return self.read_joints().position(self.JOINT_KEYS)

    def tcp_pose(self) -> tuple[float, ...]:
        return self.read_tcp().position(self.TCP_KEYS)
