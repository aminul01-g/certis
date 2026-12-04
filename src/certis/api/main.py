"""FastAPI service for CERTIS.

Observability is not an afterthought here:

* every request gets a ``request_id`` that is echoed in the response and bound
  into every structured log line emitted while handling it;
* ``/metrics`` exposes Prometheus counters and histograms (requests, abstentions,
  latency, in-flight) so a deployment can alert on shifts in the abstention rate;
* inference is serialised behind a semaphore, because two CPU readers racing for
  the same cores is slower than one queue, and a queue with a bound is what
  protects the p99.
"""

from __future__ import annotations

import json
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from threading import BoundedSemaphore, Lock
from typing import Any

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.responses import Response

from certis import __version__
from certis.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    CurveResponse,
    ErrorBody,
    ErrorResponse,
    Evidence,
    HealthResponse,
    RiskBudget,
)
from certis.config import settings
from certis.logging import configure_logging, get_logger
from certis.pipeline import CertisPipeline

log = get_logger("certis.api")

REQUESTS = Counter("certis_requests_total", "Answer requests", ["status"])
ABSTENTIONS = Counter("certis_abstentions_total", "Abstentions", ["reason"])
LATENCY = Histogram(
    "certis_answering_seconds",
    "End-to-end answering latency",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
)
IN_FLIGHT = Gauge("certis_in_flight", "Requests currently being answered")
CONFIDENCE = Histogram(
    "certis_confidence",
    "Confidence of committed answers",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class AnswerCache:
    """Small LRU cache keyed on (question, alpha) with a lock."""

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._store: OrderedDict[tuple[str, float], dict[str, Any]] = OrderedDict()
        self._lock = Lock()
        self._hits = 0
        self._misses = 0

    def get(self, key: tuple[str, float]) -> dict[str, Any] | None:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._hits += 1
                return self._store[key]
            self._misses += 1
            return None

    def put(self, key: tuple[str, float], value: dict[str, Any]) -> None:
        with self._lock:
            self._store[key] = value
            self._store.move_to_end(key)
            while len(self._store) > self._capacity:
                self._store.popitem(last=False)

    @property
    def stats(self) -> dict[str, int]:
        return {"hits": self._hits, "misses": self._misses, "size": len(self._store)}


class RateLimiter:
    """Fixed-window per-client limiter. In-process and deliberately simple."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._windows: dict[str, tuple[float, int]] = {}
        self._lock = Lock()

    def allow(self, client: str, now: float | None = None) -> tuple[bool, float]:
        now = now if now is not None else time.time()
        window = int(now // 60)
        with self._lock:
            recorded_window, count = self._windows.get(client, (window, 0))
            if recorded_window != window:
                count = 0
            count += 1
            self._windows[client] = (window, count)
            if len(self._windows) > 10_000:  # bound memory under a spray
                self._windows = {k: v for k, v in self._windows.items() if v[0] == window}
        allowed = count <= self.per_minute
        retry_after = 60 - (now % 60) if not allowed else 0.0
        return allowed, retry_after


def create_app(pipeline: CertisPipeline | None = None) -> FastAPI:
    configure_logging()
    state: dict[str, Any] = {"pipeline": pipeline, "loaded": pipeline is not None}
    semaphore = BoundedSemaphore(max(1, min(4, len(__import__("os").sched_getaffinity(0)))))
    cache = AnswerCache(settings.cache_size)
    limiter = RateLimiter(settings.rate_limit_per_minute)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if state["pipeline"] is None:
            started = time.perf_counter()
            log.info("api.loading_pipeline")
            pipeline = CertisPipeline.load()
            state["pipeline"] = pipeline
            if settings.warmup:
                pipeline.warmup()
            state["loaded"] = True
            log.info("api.pipeline_ready", seconds=round(time.perf_counter() - started, 1))
        app.state.pipeline = state["pipeline"]
        yield

    app = FastAPI(
        title="CERTIS",
        version=__version__,
        description=(
            "Retrieval question answering with a finite-sample bound on the error "
            "rate of committed answers."
        ),
        lifespan=lifespan,
    )
    app.state.pipeline = state["pipeline"]
    app.state.cache = cache
    app.state.limiter = limiter

    # ---- middleware: request id, timing, rate limit -----------------------
    @app.middleware("http")
    async def observability(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        structlog.contextvars.bind_contextvars(request_id=request_id)
        client = request.client.host if request.client else "unknown"
        path = request.url.path
        if path.startswith("/v1/answer"):
            allowed, retry_after = limiter.allow(client)
            if not allowed:
                REQUESTS.labels(status="rate_limited").inc()
                body = ErrorResponse(
                    error=ErrorBody(
                        code="rate_limited", message="Too many requests", request_id=request_id
                    )
                ).model_dump()
                return JSONResponse(
                    body, status_code=429, headers={"Retry-After": str(int(retry_after))}
                )
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("api.unhandled_error", path=path)
            REQUESTS.labels(status="error").inc()
            body = ErrorResponse(
                error=ErrorBody(
                    code="internal_error", message="Internal server error", request_id=request_id
                )
            ).model_dump()
            return JSONResponse(body, status_code=500, headers={"x-request-id": request_id})
        duration_ms = (time.perf_counter() - started) * 1000
        response.headers["x-request-id"] = request_id
        response.headers["server-timing"] = f"app;dur={duration_ms:.1f}"
        structlog.contextvars.clear_contextvars()
        return response

    # ---- routes -----------------------------------------------------------
    @app.get("/healthz", response_model=HealthResponse)
    async def healthz() -> HealthResponse:
        pipeline = state["pipeline"]
        return HealthResponse(
            status="ok" if pipeline is not None else "loading",
            version=__version__,
            reader_model=settings.reader_model,
            index_size=len(pipeline.index) if pipeline is not None else 0,
        )

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        ready = state["pipeline"] is not None
        return JSONResponse({"ready": ready}, status_code=200 if ready else 503)

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/answer", response_model=AnswerResponse)
    async def answer(payload: AnswerRequest, request: Request) -> AnswerResponse:
        pipeline: CertisPipeline | None = state["pipeline"]
        if pipeline is None:
            raise RuntimeError("pipeline not loaded")
        request_id = structlog.contextvars.get_contextvars().get("request_id", "")
        alpha = float(payload.alpha if payload.alpha is not None else settings.default_alpha)
        cache_key = (payload.question, alpha)
        cached = cache.get(cache_key)
        if cached is not None:
            REQUESTS.labels(status="hit").inc()
            cached["request_id"] = request_id
            return AnswerResponse(**cached)

        IN_FLIGHT.inc()
        started = time.perf_counter()
        try:
            with semaphore:
                decision = pipeline.answer(payload.question, alpha=alpha)
        finally:
            IN_FLIGHT.dec()
        elapsed = time.perf_counter() - started
        LATENCY.observe(elapsed)

        prediction = decision.prediction
        evidence = None
        if prediction.evidence_pid and prediction.evidence_text is not None:
            evidence = Evidence(
                pid=prediction.evidence_pid,
                title=prediction.evidence_title or "",
                text=prediction.evidence_text[:1200],
                rank=next(
                    (h.rank for h in prediction.retrieved if h.pid == prediction.evidence_pid), 0
                ),
            )
        response = AnswerResponse(
            request_id=request_id,
            question=payload.question,
            answer=prediction.answer,
            committed=decision.committed,
            reason=decision.reason,
            confidence=prediction.confidence,
            threshold=decision.threshold,
            alpha=decision.alpha,
            latency_ms=elapsed * 1000,
            evidence=evidence,
            retrieved=[
                {
                    "pid": h.pid,
                    "score": h.score,
                    "rank": h.rank,
                    "source": h.source,
                    "title": pipeline.index.passage(h.pid).title,
                }
                for h in prediction.retrieved
            ],
        )
        REQUESTS.labels(status="committed" if decision.committed else "abstained").inc()
        if not decision.committed:
            ABSTENTIONS.labels(reason=decision.reason).inc()
        else:
            CONFIDENCE.observe(prediction.confidence)
        cache.put(cache_key, response.model_dump())
        return response

    @app.get("/v1/risk-budgets", response_model=list[RiskBudget])
    async def risk_budgets() -> list[RiskBudget]:
        pipeline: CertisPipeline | None = state["pipeline"]
        if pipeline is None:
            return []
        return [
            RiskBudget(
                alpha=alpha,
                threshold=c.threshold,
                calib_coverage=c.calib_coverage,
                calib_bound=c.upper_bound,
                n_calib=c.n_calib,
            )
            for alpha, c in pipeline.controllers.items()
        ]

    @app.get("/v1/curve", response_model=CurveResponse)
    async def curve() -> CurveResponse:
        results = settings.results_dir / "metrics.json"
        payload = json.loads(results.read_text(encoding="utf-8")) if results.exists() else {}
        pipeline: CertisPipeline | None = state["pipeline"]
        budgets = [
            RiskBudget(
                alpha=a,
                threshold=c.threshold,
                calib_coverage=c.calib_coverage,
                calib_bound=c.upper_bound,
                n_calib=c.n_calib,
            )
            for a, c in (pipeline.controllers.items() if pipeline else [])
        ]
        return CurveResponse(
            alpha_grid=budgets,
            risk_curve=payload.get("risk_curve", {}),
            reader=payload.get("test_reader", {}),
            operating_points=payload.get("risk_control", []),
            latency=payload.get("latency", {}),
        )

    @app.get("/v1/stats")
    async def stats() -> dict[str, Any]:
        results = settings.results_dir / "metrics.json"
        if not results.exists():
            return {"available": False}
        payload = json.loads(results.read_text(encoding="utf-8"))
        return {
            "available": True,
            "config": payload.get("config", {}),
            "reader": payload.get("test_reader", {}),
            "guarantee": payload.get("guarantee", {}),
            "latency": payload.get("latency", {}),
            "operating_points": payload.get("risk_control", []),
        }

    @app.get("/stats", include_in_schema=False)
    async def stats_alias() -> dict[str, Any]:
        return await stats()

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> HTMLResponse:
        page = WEB_DIR / "index.html"
        return HTMLResponse(page.read_text(encoding="utf-8"))

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        request_id = structlog.contextvars.get_contextvars().get("request_id", "")
        log.exception("api.error", path=request.url.path, error=str(exc))
        body = ErrorResponse(
            error=ErrorBody(
                code="internal_error", message="Internal server error", request_id=request_id
            )
        ).model_dump()
        return JSONResponse(body, status_code=500)

    return app


app = create_app()
