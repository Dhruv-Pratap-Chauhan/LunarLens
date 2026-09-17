"""
Registration jobs.

A run takes 2-25 s, so the API starts a job and streams its progress rather
than holding a request open. There is one worker thread: the pipeline shares a
single model instance on one GPU, and running two registrations on it at once
is slower than running them in turn and risks running out of memory.
"""

from __future__ import annotations

import itertools
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable


class Job:
    def __init__(self, kind: str, label: str):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.label = label
        self.created = time.time()
        self.events: list[dict] = []
        self.state = "queued"          # queued | running | done | failed
        self._cond = threading.Condition()

    def emit(self, event: str, **data: Any) -> None:
        with self._cond:
            self.events.append({"event": event, "data": data})
            if event in ("done", "failed"):
                self.state = event
            self._cond.notify_all()

    def wait(self, after: int, timeout: float) -> list[dict]:
        """Events after index `after`, blocking up to `timeout` for new ones."""
        with self._cond:
            if len(self.events) <= after and self.state not in ("done", "failed"):
                self._cond.wait(timeout)
            return self.events[after:]

    @property
    def finished(self) -> bool:
        return self.state in ("done", "failed")


class JobManager:
    def __init__(self, keep: int = 50):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="registration")
        self._jobs: "OrderedDict[str, Job]" = OrderedDict()
        self._keep = keep
        self._lock = threading.Lock()

    def submit(self, kind: str, label: str, fn: Callable[[Job], None],
               hint: str) -> Job:
        job = Job(kind, label)
        with self._lock:
            self._jobs[job.id] = job
            while len(self._jobs) > self._keep:
                self._jobs.popitem(last=False)

        def run():
            job.state = "running"
            try:
                fn(job)
                if not job.finished:
                    job.emit("failed", message="The run ended without a result.", hint=hint)
            except Exception as e:  # noqa: BLE001 — every failure becomes a readable event
                traceback.print_exc()
                job.emit("failed", message=f"Pipeline error: {type(e).__name__}: {e}.", hint=hint)

        job.emit("queued", position=sum(1 for j in self._jobs.values() if not j.finished) - 1)
        self._pool.submit(run)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)


class Store:
    """Bounded id -> value store; oldest entries are dropped first."""

    def __init__(self, keep: int):
        self._items: "OrderedDict[str, Any]" = OrderedDict()
        self._keep = keep
        self._lock = threading.Lock()
        self._counter = itertools.count(1)

    def put(self, value: Any, prefix: str) -> str:
        key = f"{prefix}{next(self._counter)}-{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._items[key] = value
            while len(self._items) > self._keep:
                self._items.popitem(last=False)
        return key

    def get(self, key: str) -> Any:
        return self._items.get(key)
