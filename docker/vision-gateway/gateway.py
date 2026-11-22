"""Admission gateway for the shared vision model."""
from __future__ import annotations

import asyncio
import logging
import os
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

LOG = logging.getLogger("vision_gateway")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

UPSTREAM_URL = os.environ.get("VISION_UPSTREAM_URL", "http://219.146.211.42:29568/v1").rstrip("/")
UPSTREAM_TIMEOUT_S = float(os.environ.get("VISION_UPSTREAM_TIMEOUT_S", "300"))
RETRY_AFTER_S = int(float(os.environ.get("VISION_RETRY_AFTER_S", "15")))
MAX_CONCURRENCY = max(1, int(os.environ.get("VISION_MAX_CONCURRENCY", "3")))

app = FastAPI(title="vision-gateway", version="0.2.0")
_gate = asyncio.Lock()
_in_flight = 0


def _busy_response() -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={"error": {"message": "busy", "type": "busy", "code": 429}},
        headers={"Retry-After": str(RETRY_AFTER_S)},
    )


@app.get("/healthz")
async def healthz():
    return {"capacity": MAX_CONCURRENCY, "in_flight": _in_flight,
            "upstream": UPSTREAM_URL}


@app.get("/v1/models")
async def models():
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(f"{UPSTREAM_URL}/models")
        return Response(content=resp.content, status_code=resp.status_code,
                        media_type=resp.headers.get("content-type", "application/json"))


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    global _in_flight
    async with _gate:
        if _in_flight >= MAX_CONCURRENCY:
            return _busy_response()
        _in_flight += 1
    started = time.monotonic()
    try:
        body = await request.body()
        headers = {"Content-Type": request.headers.get("content-type", "application/json")}
        api_key = request.headers.get("authorization")
        if api_key:
            headers["Authorization"] = api_key
        async with httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT_S) as client:
            resp = await client.post(f"{UPSTREAM_URL}/chat/completions",
                                     content=body, headers=headers)
        LOG.info("chat %dB -> %d in %.1fs (in_flight %d/%d)", len(body),
                 resp.status_code, time.monotonic() - started,
                 _in_flight, MAX_CONCURRENCY)
        return Response(content=resp.content, status_code=resp.status_code,
                        media_type=resp.headers.get("content-type", "application/json"))
    except httpx.TimeoutException:
        return JSONResponse(status_code=504, content={
            "error": {"message": "upstream timeout", "code": 504}})
    except Exception as exc:
        return JSONResponse(status_code=502, content={
            "error": {"message": f"upstream: {type(exc).__name__}", "code": 502}})
    finally:
        async with _gate:
            _in_flight -= 1
