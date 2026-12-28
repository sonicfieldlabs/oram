from __future__ import annotations

import subprocess
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event, Lock
from typing import Any, Callable

from oram_sa3_server.config import Settings
from oram_sa3_server.storage import StorageManager


def terminate_process(proc: subprocess.Popen[Any], *, grace_seconds: float = 1.0) -> None:
    """Terminate a running subprocess, escalating to kill after a short grace period."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=1.0)
        except (subprocess.TimeoutExpired, OSError):
            pass


class JobRunner:
    def __init__(self, settings: Settings, storage: StorageManager) -> None:
        self.storage = storage
        self.executor = ThreadPoolExecutor(
            max_workers=settings.job_workers,
            thread_name_prefix="germinator-job",
        )
        self._lock = Lock()
        self._futures: dict[str, Future[Any]] = {}

    def submit(self, runner_job_id: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        self.storage.create_cancel_event(runner_job_id)
        with self._lock:
            if len(self._futures) >= 32:
                self.storage.clear_job_cancel(runner_job_id)
                raise RuntimeError("render queue is full")
            future = self.executor.submit(fn, *args, **kwargs)
            self._futures[runner_job_id] = future
        future.add_done_callback(lambda _future: self._forget(runner_job_id))

    def cancel_event(self, job_id: str) -> Event | None:
        return self.storage.cancel_event(job_id)

    def is_cancelled(self, job_id: str) -> bool:
        return self.storage.is_job_cancelled(job_id)

    def register_cancel_hook(
        self,
        job_id: str,
        callback: Callable[[], None],
    ) -> Callable[[], None]:
        return self.storage.register_cancel_hook(job_id, callback)

    def cancel(self, job_id: str) -> dict[str, str | bool]:
        with self._lock:
            future = self._futures.get(job_id)
        if future is None:
            job = self.storage.get_job(job_id)
            if job is None:
                return {"cancelled": False, "status": "missing"}
            if job.status in {"queued", "running"}:
                self.storage.trigger_job_cancel(job_id)
                self.storage.update_job(
                    job_id,
                    status="cancelled",
                    error="job cancelled",
                )
                return {"cancelled": True, "status": "cancelled"}
            return {"cancelled": False, "status": job.status}
        if future.cancel():
            self.storage.trigger_job_cancel(job_id)
            self.storage.update_job(
                job_id,
                status="cancelled",
                error="job cancelled before execution",
            )
            self._forget(job_id)
            return {"cancelled": True, "status": "cancelled"}
        # Running job: signal cancel event + invoke cancel hooks (e.g. terminate subprocess).
        self.storage.trigger_job_cancel(job_id)
        self.storage.update_job(
            job_id,
            status="cancelled",
            error="job cancelled",
        )
        return {"cancelled": True, "status": "cancelled"}

    def _forget(self, job_id: str) -> None:
        with self._lock:
            self._futures.pop(job_id, None)
        self.storage.clear_job_cancel(job_id)
