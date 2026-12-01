"""Pi05PolicyClient — encode, call, decode, and own the action chunk.

Two transports, both already validated on this host:

``inference_service``
    The engine's inference front (:14621 role).  It mints a per-episode token
    on ``POST /reset`` and refuses requests without it.  A client that does not
    own the service must not call ``/reset`` (it invalidates anyone else's
    token), so ``own_token`` is explicit and recorded; without it, ``start()``
    refuses instead of quietly borrowing another episode.

``gen_server``
    The Pi0.5 generation server itself (``pi05_gen_server.py``).  One
    ``POST /infer`` with an explicit initial-noise array, no token, no state.

Chunk semantics (identical for both transports, and the same as the archived
deployment): a chunk of 10 is generated from one observation, the first 5 are
executed open-loop, then the queue is empty and a *new* observation is taken
before the next generation.  No action crosses a generation.

Skill switch: ``reset_cache`` empties the queue and forgets the prompt.  A
generation is only reused for the prompt that produced it, so an action
generated for "open the drawer" can never be executed after the switch to
"put the bowl inside".

Production has no fake fallback: if the service is unreachable, ``health``
reports it and ``act`` raises ``PolicyUnavailable``.  Only the CPU test double
in ``fake.py`` implements the same protocol in-process.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import zlib
from collections import deque
from typing import Any

import numpy as np

from . import observe


class PolicyUnavailable(RuntimeError):
    """The policy service cannot be used.  Never masked by a fallback."""


class PolicyContractError(RuntimeError):
    """The service answered with something outside the declared contract."""


def _opener(base_url: str):
    from urllib.parse import urlsplit

    host = (urlsplit(base_url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def legacy_noise(prompt: str, index: int, *, horizon: int = observe.GENERATE_HORIZON,
                 dim: int = 32) -> np.ndarray:
    """The deployment's legacy per-(prompt, index) noise, reproduced exactly."""
    seed = (zlib.crc32(str(prompt).encode("utf-8")) ^ (0x9E3779B1 * (int(index) + 1))) & 0xFFFFFFFF
    return observe.noise_for(seed, horizon=horizon, dim=dim)


class Pi05PolicyClient:
    """One policy endpoint, one local chunk, explicit bookkeeping."""

    def __init__(self, *, transport: str, base_url: str, execute_horizon: int = observe.EXECUTE_HORIZON,
                 generate_horizon: int = observe.GENERATE_HORIZON, timeout_s: float = 180.0,
                 policy_seed: int | None = None, own_token: bool = False,
                 token_reason: str = "handoff_arch_lab pi05 chain"):
        if transport not in ("inference_service", "gen_server"):
            raise ValueError(f"unknown transport {transport!r}")
        self.transport = transport
        self.base_url = base_url.rstrip("/")
        self.execute_horizon = max(1, min(int(execute_horizon), int(generate_horizon)))
        self.generate_horizon = int(generate_horizon)
        self.timeout_s = float(timeout_s)
        self.policy_seed = policy_seed
        self.own_token = bool(own_token)
        self.token_reason = token_reason
        self.token: str | None = None
        self.identity: dict | None = None
        self._opener = _opener(self.base_url)
        self._queue: deque[np.ndarray] = deque()
        self._chunk_prompt: str | None = None
        self._generation_index = 0
        self.counters = {
            "generations": 0,
            "generated_actions": 0,
            "executed_actions": 0,
            "discarded_prompt_switch": 0,
            "discarded_at_reset": 0,
            "contract_failures": 0,
            "action_values": 0,
            "clipped_values": 0,
        }
        self.generation_rows: list[dict] = []
        self.cache_events: list[dict] = []

    # ---- lifecycle -----------------------------------------------------
    def health(self) -> dict:
        try:
            with self._opener.open(f"{self.base_url}/health", timeout=10) as response:
                row = json.loads(response.read().decode())
            row["reachable"] = row.get("status") in ("ok", "degraded")
            return row
        except Exception as exc:  # noqa: BLE001 - a probe reports, never raises
            return {"reachable": False, "error": f"{type(exc).__name__}: {exc}"}

    def start(self) -> dict:
        """Take ownership of the endpoint for this chain.

        ``inference_service`` needs a token; taking one invalidates other
        clients, so it requires ``own_token=True`` explicitly.
        """
        if self.transport == "inference_service":
            if not self.own_token:
                raise PolicyUnavailable(
                    "inference_service transport needs a per-episode token; pass own_token=True "
                    "only when this chain owns the service (it supersedes any other client's token)")
            out = self._post("/reset", {"reason": self.token_reason}, timeout_s=30)
            self.token = str(out.get("token") or "")
            if not self.token:
                raise PolicyUnavailable(f"/reset returned no token: {out}")
        health = self.health()
        if not health.get("reachable"):
            raise PolicyUnavailable(f"policy endpoint unreachable at {self.base_url}: {health}")
        self.identity = health
        return {"transport": self.transport, "base_url": self.base_url,
                "own_token": self.own_token, "identity": health}

    def reset_cache(self, reason: str) -> dict:
        """Empty the queue and forget the prompt.  Called at every skill switch."""
        dropped = len(self._queue)
        self.counters["discarded_at_reset"] += dropped
        self._queue.clear()
        previous, self._chunk_prompt = self._chunk_prompt, None
        event = {"reason": reason, "dropped_actions": dropped,
                 "previous_prompt": previous, "at_generation": self._generation_index}
        self.cache_events.append(event)
        return event

    # ---- transport -----------------------------------------------------
    def _post(self, path: str, body: dict, *, timeout_s: float | None = None) -> dict:
        data = json.dumps(body).encode()
        request = urllib.request.Request(f"{self.base_url}{path}", data=data,
                                         headers={"Content-Type": "application/json"},
                                         method="POST")
        try:
            with self._opener.open(request, timeout=timeout_s or self.timeout_s) as response:
                return json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:600]
            raise PolicyUnavailable(f"policy endpoint HTTP {exc.code}: {detail}") from exc
        except OSError as exc:
            raise PolicyUnavailable(f"policy endpoint unreachable: {exc}") from exc

    def _infer(self, raw_obs: dict, prompt: str, *, sim_action_count: int | None,
               step_ref: str | None) -> dict:
        try:
            obs = observe.build_obs(raw_obs)
            shapes = observe.validate(obs)
        except observe.ContractError as exc:
            # A policy-side contract failure, not an environment one: the caller
            # classifies it as policy_error and stops, it never steps the env.
            self.counters["contract_failures"] += 1
            raise PolicyContractError(f"observation contract: {exc}") from exc
        index = self._generation_index
        if self.policy_seed is not None and sim_action_count is not None:
            seed = observe.derive_seed(int(self.policy_seed), step_ref=step_ref,
                                       sim_action_count=int(sim_action_count))
            noise_source = "policy_seed"
        else:
            seed = None
            noise_source = "legacy_prompt_index"
        started = time.perf_counter()
        noise = None
        if self.transport == "gen_server":
            noise = (observe.noise_for(seed) if seed is not None
                     else legacy_noise(prompt, index))
            body = {
                "image_b64": _b64(obs["main_images"]),
                "wrist_b64": _b64(obs["wrist_images"]),
                "state": np.asarray(obs["states"], dtype=np.float32).reshape(-1).tolist(),
                "prompt": str(prompt or ""),
                "noise": noise.tolist(),
            }
            out = self._post("/infer", body)
            if out.get("status") not in (None, "ok"):
                raise PolicyUnavailable(f"gen server refused: {out.get('status')} {out.get('error')}")
            actions = out.get("actions")
        else:
            request = {
                "token": self.token,
                "episode_id": f"handoff-arch-{int(time.time())}",
                "scene_epoch": None,
                "skill": "stage",
                "step_id": index,
                "step_ref": step_ref,
                "prompt": str(prompt or ""),
                "created_at": time.time(),
            }
            if seed is not None:
                request["noise_seed"] = int(seed)
            out = self._post("/infer", {"request": request, "obs": observe_json(obs)})
            if out.get("status") != "ok":
                raise PolicyUnavailable(
                    f"inference service refused ({out.get('status')}): "
                    f"{out.get('error') or out.get('reason')}")
            actions = decode_actions(out.get("actions"))
        elapsed = time.perf_counter() - started
        array = np.asarray(actions, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] < observe.ACTION_DIM:
            raise PolicyContractError(f"actions shape {array.shape}, expected [n,>=7]")
        self._generation_index += 1
        self.counters["generations"] += 1
        self.counters["generated_actions"] += int(array.shape[0])
        # Clipping happens once, in observe.action7, when an action is executed.
        # The counters here are the raw chunk's own saturation, so a reader can
        # see how much of what the model emitted the controller could take.
        window = np.asarray(array[:, :observe.ACTION_DIM], dtype=np.float64)
        clipped = int(np.sum(np.abs(window) >= 1.0))
        self.counters["action_values"] += int(window.size)
        self.counters["clipped_values"] += clipped
        echo_raw = out.get("noise_used")
        echo_prefix = ([float(v) for v in echo_raw]
                       if isinstance(echo_raw, (list, np.ndarray)) else None)
        sent_prefix = None
        prefix_match = None
        if echo_prefix and noise is not None:
            first = np.asarray(noise, dtype=np.float32)[0][:len(echo_prefix)]
            sent_prefix = [float(v) for v in first]
            prefix_match = bool(np.allclose(np.asarray(echo_prefix, dtype=np.float32),
                                            first, rtol=0.0, atol=1e-6))
        row = {
            "generation": int(self._generation_index),
            "prompt": str(prompt),
            "at_sim_action_count": sim_action_count,
            "obs_shapes": shapes,
            "noise_source": noise_source,
            "noise_seed": None if seed is None else int(seed),
            "noise_index": index,
            # Two different hashes on purpose: the full array the client sent is
            # not returned by the server (it echoes only 4 numbers), so the sent
            # digest and the echo digest are kept apart instead of pretending
            # the echo identifies the whole noise.  Because the echo *is* the
            # first four values of the first row, they are also compared
            # directly: that comparison is the checkable part, the digest pair
            # is not.
            "noise_sha256_sent": observe.digest(noise),
            "noise_echo_sha256": observe.digest(out.get("noise_used")) if isinstance(
                out.get("noise_used"), (list, np.ndarray)) else None,
            "noise_echo_prefix": echo_prefix,
            "noise_prefix_sent": sent_prefix,
            "noise_prefix_match": prefix_match,
            "generated_actions": int(array.shape[0]),
            "returned_shape": [int(v) for v in array.shape],
            "actions_full_shape": out.get("actions_full_shape"),
            "raw_chunk": [[round(float(x), 6) for x in row] for row in array],
            "clipped_values_in_chunk": clipped,
            "clip_fraction_in_chunk": round(clipped / max(1, int(window.size)), 6),
            "approved_execute_count": self.execute_horizon,
            "unqueued_count": int(array.shape[0]) - self.execute_horizon,
            "executed_window": self.execute_horizon,
            "server_latency_ms": out.get("latency_ms") or out.get("server_latency_ms"),
            "mode": out.get("mode"),
            "precision": out.get("precision"),
            "action_space": out.get("action_space"),
            "wall_s": round(elapsed, 4),
            "transport": self.transport,
        }
        self.generation_rows.append(row)
        return {"actions": array, "row": row}

    # ---- action access -------------------------------------------------
    def act(self, raw_obs: dict, prompt: str, *, sim_action_count: int | None = None,
            step_ref: str | None = None) -> dict:
        """Next 7-D action.  Generates a chunk only when the queue is empty."""
        if self._queue and self._chunk_prompt != prompt:
            dropped = len(self._queue)
            self.counters["discarded_prompt_switch"] += dropped
            self._queue.clear()
            self.cache_events.append({"reason": "prompt_changed", "dropped_actions": dropped,
                                      "previous_prompt": self._chunk_prompt,
                                      "prompt": prompt,
                                      "at_generation": self._generation_index})
        if not self._queue:
            out = self._infer(raw_obs, prompt, sim_action_count=sim_action_count,
                              step_ref=step_ref)
            actions = out["actions"][: self.execute_horizon]
            if actions.shape[0] < 1:
                raise PolicyContractError("policy returned an empty chunk")
            self._queue.extend(np.asarray(row, dtype=np.float32) for row in actions[1:])
            self._chunk_prompt = prompt
            action, source = actions[0], "fresh"
            chunk_row = out["row"]
        else:
            action, source = self._queue.popleft(), "chunk_buffer"
            chunk_row = self.generation_rows[-1] if self.generation_rows else {}
        raw_action = [round(float(x), 6) for x in np.asarray(action, dtype=np.float64).reshape(-1)[:observe.ACTION_DIM]]
        try:
            value = observe.action7(action)
        except observe.ContractError as exc:
            # Popped and refused: never executed, and not counted as executed.
            # The caller stops, so nothing further is taken from this chunk.
            self.counters["contract_failures"] += 1
            raise PolicyContractError(f"action contract: {exc}") from exc
        self.counters["executed_actions"] += 1
        return {"action": value, "raw_action": raw_action, "source": source,
                "chunk": chunk_row, "pending_after": len(self._queue)}

    def pending(self) -> int:
        return len(self._queue)

    def summary(self) -> dict:
        return {
            "transport": self.transport,
            "base_url": self.base_url,
            "own_token": self.own_token,
            "policy_seed": self.policy_seed,
            "execute_horizon": self.execute_horizon,
            "generate_horizon": self.generate_horizon,
            "counters": dict(self.counters),
            "pending_at_end": len(self._queue),
            "cache_events": list(self.cache_events),
            "generations": list(self.generation_rows),
        }


def _b64(image) -> str:
    import base64

    arr = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
    return base64.b64encode(arr.tobytes()).decode("ascii")


def observe_json(obs: dict) -> dict:
    """Tag arrays for the inference service's numpy-in-JSON boundary."""
    from .rpc import encode

    return encode({"main_images": obs["main_images"],
                   "wrist_images": obs["wrist_images"],
                   "states": obs["states"]})


def decode_actions(value: Any) -> Any:
    from .rpc import decode

    return decode(value) if isinstance(value, dict) else value


__all__ = ["Pi05PolicyClient", "PolicyContractError", "PolicyUnavailable", "legacy_noise"]
