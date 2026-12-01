"""Minimal JSON-over-HTTP RPC client for the LIBERO env service.

Reimplements only the wire envelope the running service already speaks
(``POST /call`` with ``{"method","args","kwargs","session_id"}`` and numpy
arrays tagged as ``{"__ndarray__": b64, "dtype", "shape"}``), so this backend
does not import RPent or the engine package.  The envelope is verified against
the live server by ``scripts/preflight_pi05.py`` (health/identity reads only).

Nothing here decides policy, geometry or success.  It moves bytes.
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from typing import Any

import numpy as np

DEFAULT_TIMEOUT_S = 60.0
_DIRECT_HOSTS = frozenset({"127.0.0.1", "localhost"})


class RpcError(RuntimeError):
    """The transport failed or the server answered ``ok=false``."""

    def __init__(self, method: str, message: str):
        super().__init__(f"{method}: {message}")
        self.method = method
        self.message = message


def encode(value: Any) -> Any:
    """Tag numpy arrays/scalars so the server decodes them as arrays, not lists."""
    if isinstance(value, np.ndarray):
        return {
            "__ndarray__": base64.b64encode(np.ascontiguousarray(value).tobytes()).decode("ascii"),
            "dtype": str(value.dtype),
            "shape": list(value.shape),
        }
    if isinstance(value, np.generic):
        return {"__npscalar__": value.item(), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {str(key): encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    return value


def decode(value: Any) -> Any:
    if isinstance(value, dict):
        if "__ndarray__" in value and set(value) <= {"__ndarray__", "dtype", "shape"}:
            raw = base64.b64decode(value["__ndarray__"])
            return np.frombuffer(raw, dtype=value["dtype"]).reshape(value.get("shape", (-1,))).copy()
        if "__npscalar__" in value and set(value) <= {"__npscalar__", "dtype"}:
            return np.dtype(value["dtype"]).type(value["__npscalar__"])
        return {key: decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode(item) for item in value]
    return value


def _is_direct(url: str) -> bool:
    from urllib.parse import urlsplit

    host = urlsplit(url).hostname
    return host is not None and host.lower() in _DIRECT_HOSTS


class HttpRpc:
    """One env service connection.  ``base_url`` is e.g. ``http://127.0.0.1:14592``."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self._opener = (urllib.request.build_opener(urllib.request.ProxyHandler({}))
                        if _is_direct(self.base_url) else None)

    def call(self, method: str, args: tuple = (), kwargs: dict | None = None,
             *, timeout_s: float | None = None) -> Any:
        payload = json.dumps({"method": method, "args": list(args),
                              "kwargs": kwargs or {}, "session_id": None},
                             default=encode).encode("utf-8")
        request = urllib.request.Request(f"{self.base_url}/call", data=payload,
                                         headers={"Content-Type": "application/json"},
                                         method="POST")
        opener = self._opener.open if self._opener else urllib.request.urlopen
        try:
            with opener(request, timeout=timeout_s or DEFAULT_TIMEOUT_S) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:  # the server always sends a JSON body
            raw = exc.read()
        except OSError as exc:
            raise RpcError(method, f"HTTP request failed: {exc}") from exc
        try:
            response = decode(json.loads(raw))
        except json.JSONDecodeError as exc:
            raise RpcError(method, f"invalid JSON response: {raw[:200]!r}") from exc
        if not isinstance(response, dict) or "ok" not in response:
            raise RpcError(method, f"malformed envelope: {str(response)[:200]}")
        if not response["ok"]:
            raise RpcError(method, str(response.get("error") or response.get("reason") or "unknown error"))
        return response.get("result")

    def health(self, *, timeout_s: float = 5.0) -> dict:
        """Read-only reachability probe: one identity call, no reset, no step."""
        try:
            identity = self.call("env.identity", timeout_s=timeout_s)
            meta = self.call("env.get_env_meta", timeout_s=timeout_s)
            return {"reachable": True, "identity": identity, "meta": meta}
        except Exception as exc:  # noqa: BLE001 - a probe reports, never raises
            return {"reachable": False, "error": f"{type(exc).__name__}: {exc}"}


__all__ = ["DEFAULT_TIMEOUT_S", "HttpRpc", "RpcError", "decode", "encode"]
