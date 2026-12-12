"""The same generation status and cancellation API on both HTTP surfaces."""

import asyncio

from fastapi import APIRouter, HTTPException

from oram.command.jobs import request_key


class GenerationKey:
    """Propagate an optional caller key through asyncio.to_thread into admission."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        key = dict(scope["headers"]).get(b"idempotency-key", b"").decode("latin1")
        token = request_key.set(key)
        try:
            await self.app(scope, receive, send)
        finally:
            request_key.reset(token)


def install_jobs(app, runtime, prefix=""):
    routes = APIRouter(prefix=prefix)
    app.add_middleware(GenerationKey)

    def service():
        current = runtime()
        if current is None:
            raise HTTPException(503, "runtime unavailable")
        return current

    @routes.get("/jobs")
    async def jobs():
        return await asyncio.to_thread(service().router.jobs.summary)

    @routes.get("/jobs/{job_id}")
    async def status(job_id: str):
        result = await asyncio.to_thread(service().router.jobs.lookup, job_id)
        if result is None:
            raise HTTPException(404, "unknown or expired generation job")
        return result

    @routes.post("/jobs/{job_id}/cancel")
    async def cancel(job_id: str):
        result = await asyncio.to_thread(service().router.jobs.cancel, job_id)
        if result is None:
            raise HTTPException(404, "unknown or expired generation job")
        return result

    app.include_router(routes)
