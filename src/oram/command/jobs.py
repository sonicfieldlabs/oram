"""Bounded generation jobs shared by commands, API clients and Auto Listen."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import threading
import time
import uuid
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, field

from oram.command.result import ActionResult, Outcome
from oram_security import redact_text

logger = logging.getLogger(__name__)
# A request key is scoped to a runtime. Independent submissions of the same
# prompt remain possible (e.g. a musician asking for another variation).
request_key = ContextVar("generation_request_key", default="")


@dataclass
class Job:
    description: str
    epoch: int
    session_id: str
    rate: int
    provider: str
    source: int | None
    targets: list
    key: str
    fingerprint: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: str = "queued"
    message: str = "queued"
    submitted: float = field(default_factory=time.monotonic)
    started: float | None = None
    ended: float | None = None
    worker_done: bool = False
    detached: bool = False
    done: threading.Event = field(default_factory=threading.Event)
    result: dict = field(default_factory=dict)
    dispatch_provider: str = ""
    provider_job: str = ""
    provider_state: str = ""
    model: str = ""
    timer: threading.Timer | None = None
    cancel_at: float | None = None
    released: float | None = None
    target: int | None = None

    def snapshot(self, *, full=True):
        data = {
            "job_id": self.id, "state": self.state, "description": self.description,
            "provider": self.provider, "model": self.model, "source": self.source, "target": self.target,
            "layer": self.result.get("layer"), "message": self.message,
            "provider_job": self.provider_job, "provider_state": self.provider_state,
            "terminal": self.done.is_set(), "worker_active": not self.worker_done, "detached": self.detached,
            "saved": len(self.result.get("sounds", [])),
        }
        if full:
            now = time.monotonic()
            data.update(self.result)
            data["queue_ms"] = round(((self.started or self.ended or now) - self.submitted) * 1000)
            data["execution_ms"] = round(((self.released or now) - self.started) * 1000) if self.started else 0
            if self.cancel_at:
                data["cancel_ms"] = round(((self.released or now) - self.cancel_at) * 1000)
        return data


class GenerationJobs:
    """All reservation changes and final placement use the same control lock.

    Logical cancellation releases the destination immediately. A provider
    still consuming resources keeps its execution slot until the worker exits.
    """

    MAX_RETAINED = 128
    PROVIDER_LIMIT = 2
    TIMEOUT = 1860.0

    def __init__(self, router):
        self.router = router
        self.lock = router.layers.edit_lock
        self.jobs = OrderedDict()
        self.owners = {}
        self.revision = 0

    def _busy(self):
        return ActionResult.reject("busy: generation capacity is in use", "busy")

    def available(self, provider, exclude=None):
        if provider in ("", "auto", "mock"):
            return True
        return sum(j is not exclude and (j.dispatch_provider or j.provider) == provider and not j.worker_done
                   for j in self.jobs.values()) < self.PROVIDER_LIMIT

    def bind(self, job, provider, model):
        """Automatic routing resolves the actual provider just before dispatch."""
        with self.lock:
            if job.detached:
                self.finish(job, "cancelled", "session changed before dispatch")
            if job.done.is_set():
                raise RuntimeError("job no longer active")
            if not self.available(provider, job):
                raise BlockingIOError("provider busy")
            job.dispatch_provider = provider
            job.provider, job.model = provider, model

    def admit(self, *, description, provider, target, source=None, required=True, payload=None, key=""):
        key = key or request_key.get()
        fingerprint = hashlib.sha256(json.dumps(payload, default=str, sort_keys=True).encode()).hexdigest() if key else ""
        with self.lock:
            if key:
                if len(key) > 128:
                    return ActionResult.reject("request key too long", "invalid_key")
                for previous in self.jobs.values():
                    if previous.key == key:
                        if previous.fingerprint != fingerprint:
                            return ActionResult.reject("request key already used for different input", "conflict")
                        return self.ack(previous)
            try:
                targets = self.router.generation_targets(target, source) if target not in (None, "none") else []
            except ValueError as exc:
                return ActionResult.reject(str(exc), "invalid_target")
            free = [(layer, version) for layer, version in targets if layer.slot not in self.owners]
            if targets and not free:
                return self._busy()
            if target not in (None, "none") and not free:
                if target not in ("first_empty", "generated_bed"):
                    return ActionResult.reject("destination is recording", "busy")
                if required:
                    return ActionResult.reject("no empty layer slots available", "no_empty_layer")
            if not self.available(provider) or not self.router._reserve_background():
                return self._busy()
            job = Job(redact_text(description)[:160], self.router.audio_kill_epoch, self.router.session.id,
                      self.router.session.sample_rate, provider, source.slot + 1 if source else None,
                      free, key, fingerprint)
            if free:
                job.target = free[0][0].slot + 1
                self.owners[job.target - 1] = job.id
            self.jobs[job.id] = job
            for old in list(self.jobs.values()):
                if len(self.jobs) <= self.MAX_RETAINED:
                    break
                if old.worker_done:
                    del self.jobs[old.id]
            return job

    @staticmethod
    def ack(job):
        outcome = Outcome.QUEUED
        if job.done.is_set():
            outcome = {"error": Outcome.REJECTED, "cancelled": Outcome.CANCELLED}.get(
                job.result["status"], Outcome.COMMITTED)
        return ActionResult(job.message, outcome, job_id=job.id, target=job.target,
                            source=job.source, state=job.state, description=job.description,
                            error=job.result.get("error", ""))

    def start(self, job, worker, *, message, wait=False, notice=None, prepare=None):
        if isinstance(job, ActionResult):
            if not wait or not job.job_id:
                return job
            with self.lock:
                job = self.jobs.get(job.job_id)
                if job is None:
                    return ActionResult.reject("job expired", "expired")
        else:
            with self.lock:
                if not job.done.is_set():
                    job.message = message
                ack = self.ack(job)
            owns_slot = True
            try:
                if notice:
                    self.router._on_status(notice)
                job.timer = threading.Timer(self.TIMEOUT, self.cancel, args=(job.id,), kwargs={"timeout": True})
                job.timer.daemon = True
                job.timer.start()
                if prepare and not job.done.is_set():
                    try:
                        prepare(job)
                    except (ValueError, OSError, RuntimeError) as exc:
                        self.finish(job, "failed", redact_text(f"invalid source audio: {exc}"), error="invalid_request")
                if job.done.is_set():
                    owns_slot = False
                    self.router._background_slots.release()
                    self._release(job)
                    with self.lock:
                        return job.snapshot() if wait else self.ack(job)
                owns_slot = False  # _run_reserved handles thread startup failure
                self.router._run_reserved(self._run, job, worker)
            except Exception:
                if owns_slot:
                    self.router._background_slots.release()
                self._release(job)
                raise
            if not wait:
                return ack
        job.done.wait()
        with self.lock:
            return job.snapshot()

    def _run(self, job, worker):
        try:
            with self.lock:
                if job.done.is_set():
                    return
                job.started = time.monotonic()
                job.state = "listening" if job.source else "rendering"
            worker(job)
        except Exception as exc:
            if job.done.is_set():
                return
            httpx_mod = sys.modules.get("httpx")
            timeout_types: tuple[type[BaseException], ...] = (TimeoutError,)
            if httpx_mod is not None and hasattr(httpx_mod, "TimeoutException"):
                timeout_types = (TimeoutError, httpx_mod.TimeoutException)
            cause = exc
            visited = set()
            while cause is not None and id(cause) not in visited:
                visited.add(id(cause))
                if isinstance(cause, timeout_types):
                    self.finish(job, "timed_out", "generation timed out, provider may still finish", error="timeout")
                    return
                cause = cause.__cause__
            logger.warning("generation failed", exc_info=True)
            error = "busy" if isinstance(exc, BlockingIOError) else "generation_failed"
            self.finish(job, "failed", redact_text(f"generation failed: {exc}"), error=error)
        finally:
            self._release(job)

    def _release(self, job):
        with self.lock:
            job.worker_done = True
            job.released = time.monotonic()
            job.targets = []
            if job.detached:
                self.finish(job, "cancelled", "session changed before dispatch")
            else:
                self.finish(job, "failed", "generation failed", error="generation_failed")
            if job.timer:
                job.timer.cancel()
                job.timer = None

    def finish(self, job, state, message, **fields):
        with self.lock:
            if job.done.is_set():
                return
            job.state, job.message = state, message
            job.ended = time.monotonic()
            if job.timer:
                job.timer.cancel()
            if job.target and self.owners.get(job.target - 1) == job.id:
                del self.owners[job.target - 1]
            status = "error" if state in {"failed", "timed_out"} else (
                "cancelled" if state in {"cancelled", "discarded"} else "ok")
            job.result.update({"status": status, **fields})
            job.done.set()
            self.revision += 1
            origin = f"L{job.source}" if job.source else job.description[:38]
            self.router._on_status(f"{origin} · {message}")

    def cancel(self, job_id, *, timeout=False):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            if not job.done.is_set():
                job.cancel_at = job.cancel_at or time.monotonic()
                if job.state == "saving":
                    job.detached = True
                    if job.target and self.owners.get(job.target - 1) == job.id:
                        del self.owners[job.target - 1]
                    job.message = "already saving to library, placement cancelled"
                    if timeout:
                        self.finish(job, "timed_out", "library save still pending, placement cancelled", error="timeout")
                elif timeout:
                    self.finish(job, "timed_out", "generation timed out, provider may still finish", error="timeout")
                elif job.started:
                    self.finish(job, "discarded", "result discarded, provider may still finish")
                else:
                    self.finish(job, "cancelled", "cancelled before dispatch")
            return job.snapshot()

    def detach(self):
        """Session changes stop publication to layers. Retain rendered assets."""
        with self.lock:
            for job in self.jobs.values():
                if not job.done.is_set():
                    job.detached = True
                    if job.target and self.owners.get(job.target - 1) == job.id:
                        del self.owners[job.target - 1]
                    if not job.started:
                        self.cancel(job.id)

    def progress(self, job, provider_job, state):
        with self.lock:
            job.provider_job = provider_job
            job.provider_state = state

    def lookup(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            return job.snapshot() if job else None

    def summary(self):
        with self.lock:
            active = [j for j in self.jobs.values() if not j.worker_done]
            recent = sorted((j for j in self.jobs.values() if j.worker_done), key=lambda j: j.ended)[-8:]
            return {"jobs": [j.snapshot(full=False) for j in active + recent],
                    "generation_busy": bool(active), "generation_revision": self.revision}
