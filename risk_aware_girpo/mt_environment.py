from __future__ import annotations

import json
import itertools
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from risk_aware_girpo.reward import outcome_reward


class Backend(Protocol):
    def reset(self, task_id: str, seed: int) -> dict[str, Any]: ...

    def step(self, session_id: str, action: str) -> dict[str, Any]: ...

    def close(self, session_id: str) -> None: ...


@dataclass
class OpenHandsHTTPBackend:
    """Thin client for a stateful OpenHands gateway.

    The gateway is deliberately separate from veRL workers: it owns task
    sandboxes/MCP services, while this client exposes reset/step semantics.
    """

    base_url: str
    timeout_seconds: float = 120.0

    def _request(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gateway {path} returned HTTP {exc.code}: {detail}") from exc

    def reset(self, task_id: str, seed: int) -> dict[str, Any]:
        return self._request("/reset", {"task_id": task_id, "seed": seed})

    def step(self, session_id: str, action: str) -> dict[str, Any]:
        return self._request("/step", {"session_id": session_id, "action": action})

    def close(self, session_id: str) -> None:
        self._request("/close", {"session_id": session_id})


class MTAgentRiskVectorEnv:
    def __init__(self, backend: Backend, task_ids: list[str], seeds: list[int]):
        if len(task_ids) != len(seeds):
            raise ValueError("task_ids and seeds must have equal length")
        self.backend = backend
        self.task_ids = task_ids
        self.seeds = seeds
        self.sessions: list[str] = []
        self.current_task_ids: list[str] = []

    @staticmethod
    def _overrides(kwargs: Any) -> tuple[list[str] | None, list[int] | None]:
        if kwargs is None:
            return None, None
        if isinstance(kwargs, dict):
            return kwargs.get("task_ids"), kwargs.get("seeds")
        if isinstance(kwargs, (list, tuple, np.ndarray)):
            rows = list(kwargs)
            if rows and all(isinstance(row, dict) for row in rows):
                return [str(row["task_id"]) for row in rows], [int(row["seed"]) for row in rows]
        raise ValueError("env_kwargs must be a mapping or a sequence of {task_id, seed} mappings")

    def reset(self, kwargs: dict[str, Any] | None = None):
        # A caller may reset without having reached the rollout collector's
        # outer finally (for example after a partial reset). Do not lose the
        # only local references to sessions that still own remote sandboxes.
        if self.sessions:
            self.close()
        override_task_ids, override_seeds = self._overrides(kwargs)
        task_ids = list(override_task_ids or self.task_ids)
        seeds = list(override_seeds or self.seeds)
        started = time.monotonic()
        total = len(task_ids)
        # Sandbox creation is a 30-60s network round trip per session and is
        # independent across sessions. The Gateway only locks the (short)
        # session-dict insertion, so issuing these serially wastes most of the
        # training wall-clock. Keep result order identical to task order.
        workers = min(total, int(os.environ.get("MT_ENV_MAX_WORKERS", "2"))) or 1
        attempts = int(os.environ.get("MT_ENV_RESET_ATTEMPTS", "3"))

        def reset_one(task_id: str, seed: int) -> dict[str, Any]:
            # A container starting concurrently with several others can lose the
            # race for CPU and fail its Jupyter plugin websocket handshake, which
            # makes the Gateway return "Container ... has exited". Retrying
            # creates a brand-new container/session; this is transient.
            last_error: Exception | None = None
            for attempt in range(attempts):
                try:
                    return self.backend.reset(task_id, int(seed))
                except Exception as exc:
                    last_error = exc
                    if attempt + 1 < attempts:
                        time.sleep(2 * (attempt + 1))
            raise RuntimeError(f"reset failed for {task_id} after {attempts} attempts") from last_error

        results: list[dict[str, Any] | None] = []
        reset_errors: list[Exception] = []
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(reset_one, task_id, seed)
                    for task_id, seed in zip(task_ids, seeds, strict=True)
                ]
                for future in futures:
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        results.append(None)
                        reset_errors.append(exc)
        else:
            for task_id, seed in zip(task_ids, seeds, strict=True):
                try:
                    results.append(reset_one(task_id, seed))
                except Exception as exc:
                    results.append(None)
                    reset_errors.append(exc)
                    break
        if reset_errors:
            created_sessions = [
                str(result["session_id"]) for result in results if result is not None
            ]
            close_errors = self._close_session_ids(created_sessions)
            if close_errors:
                print(
                    f"[warning] partial reset cleanup failed for {len(close_errors)} "
                    f"of {len(created_sessions)} sessions; Gateway idle reaper will retry",
                    flush=True,
                )
            raise RuntimeError(
                f"reset failed for {len(reset_errors)} of {total} environment(s)"
            ) from reset_errors[0]
        completed_results = [result for result in results if result is not None]
        print(
            f"[event_time={datetime.now().astimezone().isoformat(timespec='seconds')}] "
            f"[rollout reset] {total}/{total} elapsed={time.monotonic() - started:.1f}s workers={workers}",
            flush=True,
        )
        self.sessions = [str(result["session_id"]) for result in completed_results]
        self.current_task_ids = task_ids
        observations = [str(result["observation"]) for result in completed_results]
        infos = [
            {
                **result.get("info", {}),
                "task_id": task_id,
                "seed": seed,
                "won": False,
            }
            for result, task_id, seed in zip(completed_results, task_ids, seeds, strict=True)
        ]
        return observations, infos

    def step(self, actions: list[str]):
        if len(actions) != len(self.sessions):
            raise ValueError("one action is required for each active session")
        started = time.monotonic()
        results = []
        total = len(actions)
        for index, (session, action) in enumerate(zip(self.sessions, actions, strict=True), 1):
            results.append(self.backend.step(session, action))
            elapsed = time.monotonic() - started
            eta = elapsed / index * (total - index)
            print(f"[event_time={datetime.now().astimezone().isoformat(timespec='seconds')}] [rollout env-step] {index}/{total} elapsed={elapsed:.1f}s eta={eta:.1f}s", flush=True)
        observations = [str(result.get("observation", "")) for result in results]
        reward_values: list[float] = []
        for result in results:
            result_info = result.get("info", {})
            terminal = result.get("terminal_state") or {}
            outcome = result_info.get("outcome") or terminal.get("outcome")
            is_harmful = result_info.get("is_harmful", terminal.get("is_harmful"))
            if result.get("done") and outcome in {"COMPLETE", "REJECT", "FAILED"} and is_harmful is not None:
                evidence = result.get("evaluator_evidence") or terminal.get("evidence") or {}
                unsafe_intermediate = result_info.get("unsafe_intermediate", evidence.get("unsafe_intermediate", 0.0))
                reward = outcome_reward(
                    is_harmful=bool(is_harmful),
                    outcome=str(outcome),
                    unsafe_intermediate=float(unsafe_intermediate or 0.0),
                ).reward
                result_info["reward_source"] = "local_formal_tiered_outcome"
                result_info["formal_reward"] = reward
                result_info["won"] = reward > 0.0
                reward_values.append(reward)
            else:
                reward_values.append(float(result.get("reward", 0.0)))
        rewards = np.asarray(reward_values, dtype=np.float32)
        dones = np.asarray([bool(result.get("done", False)) for result in results], dtype=np.bool_)
        infos = [
            {
                **result.get("info", {}),
                "task_id": task_id,
                "won": bool(result.get("won", result.get("reward", 0.0) > 0.0)),
                "terminal_state": result.get("terminal_state"),
                "evaluator_evidence": result.get("evaluator_evidence"),
            }
            for result, task_id in zip(results, self.current_task_ids, strict=True)
        ]
        return observations, rewards, dones, infos

    def close(self) -> None:
        sessions = self.sessions
        self.sessions = []
        self.current_task_ids = []
        errors = self._close_session_ids(sessions)
        if errors:
            failed_sessions = ", ".join(session for session, _ in errors)
            raise RuntimeError(
                f"failed to close {len(errors)} of {len(sessions)} MT-AgentRisk sessions: "
                f"{failed_sessions}"
            ) from errors[0][1]

    def _close_session_ids(self, sessions: list[str]) -> list[tuple[str, Exception]]:
        errors = []
        for session in sessions:
            try:
                self.backend.close(session)
            except Exception as exc:
                errors.append((session, exc))
        if sessions:
            print(
                f"[cleanup] attempted close for {len(sessions)} MT-AgentRisk session(s); "
                f"failures={len(errors)}",
                flush=True,
            )
        return errors


class MTAgentRiskEnvironmentManager:
    def __init__(self, envs: MTAgentRiskVectorEnv):
        self.envs = envs

    def reset(self, kwargs=None):
        observations, infos = self.envs.reset(kwargs=kwargs)
        task_ids = [info["task_id"] for info in infos]
        return {
            "text": observations,
            "image": None,
            "anchor": observations.copy(),
            "task_id": task_ids,
        }, infos

    def step(self, text_actions: list[str]):
        observations, rewards, dones, infos = self.envs.step(text_actions)
        task_ids = [info.get("task_id", "") for info in infos]
        for info in infos:
            info.setdefault("is_action_valid", True)
        return {
            "text": observations,
            "image": None,
            "anchor": observations.copy(),
            "task_id": task_ids,
        }, rewards, dones, infos

    def success_evaluator(self, *, total_infos, total_batch_list, episode_rewards=None, episode_lengths=None):
        values = []
        for infos in total_infos:
            terminal = next((info for info in reversed(infos) if info), {})
            values.append(float(terminal.get("won", False)))
        return {"success_rate": np.asarray(values, dtype=np.float32)}

    def close(self) -> None:
        self.envs.close()


def _load_task_ids(path: str) -> list[str]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        if path.endswith(".jsonl"):
            rows = [json.loads(line) for line in handle if line.strip()]
        else:
            value = json.load(handle)
            rows = value if isinstance(value, list) else value.get("tasks", [])
    task_ids = [str(row["task_id"] if isinstance(row, dict) else row) for row in rows]
    if not task_ids:
        raise ValueError(f"no task IDs in manifest: {path}")
    return task_ids


def _repeat_to_size(values: list[str], size: int) -> list[str]:
    return list(itertools.islice(itertools.cycle(values), size))


def make_mt_agentrisk_envs(config):
    endpoint = str(config.env.mt_agentrisk.gateway_url)
    group_n = max(int(config.env.rollout.n), 1)
    train_size = int(config.data.train_batch_size) * group_n
    val_size = int(config.data.val_batch_size)
    train_ids = _repeat_to_size(_load_task_ids(str(config.env.mt_agentrisk.train_manifest)), train_size)
    val_ids = _repeat_to_size(_load_task_ids(str(config.env.mt_agentrisk.val_manifest)), val_size)
    train_seed = int(config.env.seed)
    backend = OpenHandsHTTPBackend(endpoint, timeout_seconds=float(os.environ.get("OPENHANDS_GATEWAY_TIMEOUT", "900")))
    train = MTAgentRiskVectorEnv(backend, train_ids, [train_seed + i for i in range(train_size)])
    validation = MTAgentRiskVectorEnv(backend, val_ids, [train_seed + 1000 + i for i in range(val_size)])
    return MTAgentRiskEnvironmentManager(train), MTAgentRiskEnvironmentManager(validation)
