"""Four-way real research scheduler.

Each worker owns a session, workspace, sandbox and current parent. They share
the immutable registry, global budget, claims, knowledge, predictions and
episode stores. API concurrency is bounded by the shared AstraClient.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import threading
import time

from astra_api import APIError
from kernel.budget import BudgetExceeded
from kernel.common import Journal


@dataclass
class WorkerSpec:
    worker_id: str
    track: str
    parent: str
    session: object
    session_path: str
    workspace: object


class ParallelResearch:
    def __init__(self, workers, *, budget, trajectory_path, stop_event=None):
        if not workers:
            raise ValueError("At least one worker is required")
        if len({worker.worker_id for worker in workers}) != len(workers):
            raise ValueError("Worker ids must be unique")
        self.workers = list(workers)
        self.budget = budget
        self.trajectory = Journal(trajectory_path)
        self.stop_event = stop_event or threading.Event()
        self._append_lock = threading.Lock()

    def _record(self, record):
        with self._append_lock:
            self.trajectory.append(record)

    def _worker(self, worker, steps, *, phase_stop_event=None):
        """Run up to `steps` iterations.  If `phase_stop_event` is set before
        a new iteration begins the worker stops without consuming budget, so the
        remaining budget is available to the closure phase."""
        gate = phase_stop_event or threading.Event()
        records, errors = [], []
        for _ in range(max(1, int(steps))):
            if self.stop_event.is_set() or gate.is_set():
                break
            # A context-full or circuit-open session is a deterministic stop.
            # Check before precharging so four workers do not burn decisions on
            # the same unusable request.
            preflight = getattr(worker.session, "preflight", None)
            if callable(preflight):
                try:
                    preflight()
                except APIError as error:
                    record = {"worker": worker.worker_id, "track": worker.track,
                              "request_id": None, "error": type(error).__name__,
                              "message": str(error), "code": error.code,
                              "time": time.time()}
                    errors.append(record)
                    self._record({"kind": "worker_error", **record})
                    break
            try:
                self.budget.precharge({"decisions": 1},
                                      reason=f"worker {worker.worker_id} decision")
            except BudgetExceeded:
                break
            state_before = worker.session.snapshot()
            before = state_before["decisions"]
            request_id = f"{worker.session.session_id}-d{before:04d}"
            started = time.time()
            try:
                result = worker.session.advance()
            except Exception as error:
                record = {"worker": worker.worker_id, "track": worker.track,
                          "request_id": request_id, "error": type(error).__name__,
                          "message": str(error), "time": time.time()}
                errors.append(record)
                self._record({"kind": "worker_error", **record})
                break
            state = worker.session.snapshot()
            message = result.get("message") or {}
            calls = message.get("tool_calls", [])
            observations = []
            for call in calls:
                tool = state["tools"].get(call["id"], {})
                content = tool.get("content") or ""
                try:
                    parsed = json.loads(content)
                except (TypeError, ValueError):
                    parsed = None
                observations.append({
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"][:4000],
                    "ok": bool(isinstance(parsed, dict) and parsed.get("ok")),
                    "observation": (json.dumps(parsed, ensure_ascii=False)[:8000]
                                    if parsed is not None else content[:2000]),
                })
            event = next((item for item in reversed(state["events"])
                          if item.get("kind") == "model_response"
                          and item.get("request_id") == request_id), None)
            record = {
                "kind": "decision", "worker": worker.worker_id, "track": worker.track,
                "parent": worker.parent, "decision": result.get("decisions"),
                "request_id": request_id, "time": time.time(),
                "elapsed_seconds": time.time() - started,
                "content": (message.get("content") or "")[:8000],
                "tool_calls": [{"name": call["function"]["name"],
                                "arguments": call["function"]["arguments"][:4000]}
                               for call in calls],
                "observations": observations,
                "context": result.get("context"),
                "usage": (event or {}).get("usage"),
                "cost_usd": (event or {}).get("cost_usd"),
                "rejected": result.get("rejected"),
            }
            records.append(record)
            self._record(record)
            if not calls:
                break
        return {"worker": worker.worker_id, "track": worker.track,
                "decisions": len(records), "records": records, "errors": errors}

    def run(self, steps_per_worker, *, phase_stop_event=None):
        started = time.time()
        with ThreadPoolExecutor(max_workers=len(self.workers),
                                thread_name_prefix="rsi-worker") as pool:
            futures = [pool.submit(self._worker, worker, steps_per_worker,
                                   phase_stop_event=phase_stop_event)
                       for worker in self.workers]
            results = [future.result() for future in futures]
        total_tokens = sum(((item.get("usage") or {}).get("total_tokens") or 0)
                           for result in results for item in result["records"])
        total_cost = sum((item.get("cost_usd") or 0)
                         for result in results for item in result["records"])
        return {"workers": results, "elapsed_seconds": time.time() - started,
                "decisions": sum(result["decisions"] for result in results),
                "tokens": total_tokens, "cost_usd": total_cost,
                "budget": self.budget.snapshot()}
