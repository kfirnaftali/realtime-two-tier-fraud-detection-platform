"""FastAPI REST & Real-Time Fraud Command Center ASGI application."""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from itertools import islice
from pathlib import Path
from typing import Any, Optional, Union

from fastapi import Body, FastAPI, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.diffusion_gemma_engine import (
    DEFAULT_DIFFUSION_MODEL_ID,
    DIFFUSION_MAX_STEPS,
    DiffusionGemmaBackend,
    DiffusionGemmaEngine,
    LocalDeterministicDiffusionBackend,
    VertexAIPSCvLLMBackend,
)
from backend.gcp_data_service import GCPDataService, LocalGcpDataService
from backend.kpi_tracker import KpiTracker
from fraud_platform.schemas import (
    InlineAction,
    RawBehaviorEvent,
    RiskSeverityTier,
    ScoredDecisionEvent,
    StorageRouting,
)
from load_generator import (
    SCENARIO_METADATA,
    BehavioralStreamGenerator,
    build_scenario_events,
)

logger = logging.getLogger(__name__)

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DIST_INDEX_HTML: Path = REPO_ROOT / "frontend" / "dist" / "index.html"
SRC_STYLES_CSS: Path = REPO_ROOT / "frontend" / "src" / "styles.css"
SRC_APP_JS: Path = REPO_ROOT / "frontend" / "src" / "app.js"
MONITORING_STATIC_DIR: Path = REPO_ROOT / "monitoring_app" / "static"

_FS_PATH_RE = re.compile(r"/(?:usr|home|google|tmp|var|etc|opt|app|root)[^\s\"',;)}\]]*")
_MAX_EPS: float = 200.0


def _sanitize_error_text(msg: Any) -> str:
    text = str(msg or "Invalid request")
    text = text.replace("Traceback", "Error")
    text = _FS_PATH_RE.sub("[path]", text)
    if len(text) > 500:
        text = text[:497] + "..."
    return text


def _normalize_optional_enum_str(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        return stripped.upper()
    return value


def _ensure_finite_raw_event(raw: RawBehaviorEvent) -> None:
    if not math.isfinite(raw.transaction.amount_usd):
        raise ValueError("transaction.amount_usd must be a finite number")
    bio = raw.cold_start_telemetry.behavioral_biometrics
    if not math.isfinite(bio.typing_cadence_wpm):
        raise ValueError(
            "cold_start_telemetry.behavioral_biometrics.typing_cadence_wpm must be a finite number"
        )
    if not math.isfinite(bio.mouse_movement_entropy):
        raise ValueError(
            "cold_start_telemetry.behavioral_biometrics.mouse_movement_entropy must be a finite number"
        )


class StreamStartRequest(BaseModel):
    """Request body for starting the synthetic behavioral event stream."""

    model_config = ConfigDict(extra="ignore")

    eps: float = 20.0


class PolicyCreateRequest(BaseModel):
    """Request body for inline Zero-Day NL policy injection."""

    model_config = ConfigDict(extra="ignore")

    rule_text: str
    action: Optional[InlineAction] = None
    author: str = "analyst"
    severity: Optional[RiskSeverityTier] = None
    storage_routing: Optional[StorageRouting] = None

    @field_validator("action", mode="before")
    @classmethod
    def _clean_action(cls, value: Any) -> Any:
        return _normalize_optional_enum_str(value)

    @field_validator("severity", mode="before")
    @classmethod
    def _clean_severity(cls, value: Any) -> Any:
        return _normalize_optional_enum_str(value)

    @field_validator("storage_routing", mode="before")
    @classmethod
    def _clean_storage(cls, value: Any) -> Any:
        return _normalize_optional_enum_str(value)


class StreamManager:
    """Thread-safe background synthetic stream worker."""

    def __init__(self, service: PlatformService) -> None:
        self._service = service
        self._ctrl_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._eps = 20.0
        self._events_emitted = 0

    def start(self, eps: float = 20.0) -> dict[str, Any]:
        eps_val = float(eps)
        if not math.isfinite(eps_val) or eps_val <= 0.0:
            raise HTTPException(
                status_code=422,
                detail="eps must be a finite positive number",
            )
        clamped_eps = min(eps_val, _MAX_EPS)

        with self._ctrl_lock:
            self._eps = clamped_eps
            if self._running and self._thread is not None and self._thread.is_alive():
                return self._status_unlocked()

            self._stop_event.clear()
            self._running = True
            self._thread = threading.Thread(
                target=self._run_loop,
                name="fraud-stream-worker",
                daemon=True,
            )
            self._thread.start()
            return self._status_unlocked()

    def stop(self) -> dict[str, Any]:
        thread_to_join: Optional[threading.Thread] = None
        with self._ctrl_lock:
            self._running = False
            self._stop_event.set()
            thread_to_join = self._thread
            self._thread = None

        if (
            thread_to_join is not None
            and thread_to_join.is_alive()
            and thread_to_join is not threading.current_thread()
        ):
            thread_to_join.join(timeout=1.5)

        with self._ctrl_lock:
            return self._status_unlocked()

    def reset_counter(self) -> None:
        with self._ctrl_lock:
            self._events_emitted = 0

    def status(self) -> dict[str, Any]:
        with self._ctrl_lock:
            return self._status_unlocked()

    def _status_unlocked(self) -> dict[str, Any]:
        alive = self._running and self._thread is not None and self._thread.is_alive()
        return {
            "running": bool(alive or self._running),
            "eps": round(self._eps, 2),
            "events_emitted": self._events_emitted,
        }

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                raw_dict = self._service.next_stream_event_dict()
                raw_event = RawBehaviorEvent.model_validate(raw_dict)
                self._service.ingest_single(raw_event)
                with self._ctrl_lock:
                    self._events_emitted += 1
                    current_eps = self._eps
            except Exception as exc:
                logger.warning("Stream worker iteration error (continuing): %s", exc)
                with self._ctrl_lock:
                    current_eps = self._eps

            interval = 1.0 / max(1.0, current_eps)
            if self._stop_event.wait(timeout=interval):
                break


class PlatformService:
    """Coordinated Fraud Detection Platform runtime state & services."""

    def __init__(
        self,
        *,
        data_service: Optional[LocalGcpDataService] = None,
        engine: Optional[DiffusionGemmaEngine] = None,
        kpi_tracker: Optional[KpiTracker] = None,
        diffusion_backend: Optional[DiffusionGemmaBackend] = None,
        recent_capacity: int = 500,
    ) -> None:
        self._engine_lock = threading.RLock()
        self._stream_gen_lock = threading.Lock()
        self.data_service: LocalGcpDataService = data_service or GCPDataService()
        self._custom_backend = diffusion_backend is not None
        self._local_fallback_backend = LocalDeterministicDiffusionBackend()
        self._last_endpoint_env: str = os.environ.get("DIFFUSION_GEMMA_ENDPOINT", "").strip()

        initial_backend: DiffusionGemmaBackend
        if diffusion_backend is not None:
            initial_backend = diffusion_backend
        elif self._last_endpoint_env:
            initial_backend = VertexAIPSCvLLMBackend(
                endpoint_url=self._last_endpoint_env,
                fallback_backend=self._local_fallback_backend,
            )
        else:
            initial_backend = self._local_fallback_backend

        # Use a lambda wrapper so class-level monkeypatching on LocalGcpDataService.write_cold_archive
        # (e.g. T2-F09-03) resolves dynamically at call time.
        self.engine: DiffusionGemmaEngine = engine or DiffusionGemmaEngine(
            diffusion_backend=initial_backend,
            cold_archive_sink=lambda dec: self.data_service.write_cold_archive(dec),
        )
        self.kpi_tracker: KpiTracker = kpi_tracker or KpiTracker()
        self.stream_generator = BehavioralStreamGenerator(seed=42, stream_tag="live")
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=max(1, int(recent_capacity)))
        self.stream_manager = StreamManager(self)

    def _sync_diffusion_backend_from_env(self) -> None:
        if self._custom_backend:
            return
        env_endpoint = os.environ.get("DIFFUSION_GEMMA_ENDPOINT", "").strip()
        if env_endpoint == self._last_endpoint_env:
            return
        self._last_endpoint_env = env_endpoint
        if env_endpoint:
            self.engine.diffusion_backend = VertexAIPSCvLLMBackend(
                endpoint_url=env_endpoint,
                fallback_backend=self._local_fallback_backend,
            )
        else:
            self.engine.diffusion_backend = self._local_fallback_backend

    def next_stream_event_dict(self) -> dict[str, Any]:
        with self._stream_gen_lock:
            return self.stream_generator.next_event()

    def _record_decision_unlocked(
        self,
        raw: RawBehaviorEvent,
        scored: ScoredDecisionEvent,
    ) -> dict[str, Any]:
        self.kpi_tracker.record(raw, scored)
        q3 = scored.decision_slots.q3
        try:
            if q3 == StorageRouting.HOT_GRAPH_QUARANTINE:
                self.data_service.write_hot_quarantine(
                    {
                        "entity_key": f"device:{scored.device_id}",
                        "entity_id": scored.device_id,
                        "device_id": scored.device_id,
                        "entity_type": "device",
                        "status": q3.value,
                        "reason": scored.reasoning_summary,
                        "taxonomy": scored.decision_slots.q2.value,
                        "event_id": scored.event_id,
                        "updated_at_epoch_ms": scored.timestamp_epoch_ms,
                    }
                )
            elif q3 == StorageRouting.HOT_GRAPH_WATCH:
                self.data_service.write_hot_watch(
                    {
                        "entity_key": f"device:{scored.device_id}",
                        "entity_id": scored.device_id,
                        "device_id": scored.device_id,
                        "entity_type": "device",
                        "status": q3.value,
                        "reason": scored.reasoning_summary,
                        "taxonomy": scored.decision_slots.q2.value,
                        "event_id": scored.event_id,
                        "updated_at_epoch_ms": scored.timestamp_epoch_ms,
                    }
                )
        except Exception as exc:
            logger.warning("Data service mirror write failed (non-fatal): %s", exc)

        wire_dict = scored.model_dump(mode="json", by_alias=True)
        self._recent_events.appendleft(wire_dict)
        return wire_dict

    def ingest_single(self, raw: RawBehaviorEvent) -> dict[str, Any]:
        _ensure_finite_raw_event(raw)
        with self._engine_lock:
            self._sync_diffusion_backend_from_env()
            scored = self.engine.score_event(raw)
            return self._record_decision_unlocked(raw, scored)

    def ingest_batch(self, events: list[RawBehaviorEvent]) -> list[dict[str, Any]]:
        for raw in events:
            _ensure_finite_raw_event(raw)
        results: list[dict[str, Any]] = []
        with self._engine_lock:
            self._sync_diffusion_backend_from_env()
            for raw in events:
                scored = self.engine.score_event(raw)
                results.append(self._record_decision_unlocked(raw, scored))
        return results

    def trigger_scenario(
        self,
        scenario_id: int,
        *,
        followup: bool = False,
    ) -> dict[str, Any]:
        if scenario_id not in SCENARIO_METADATA:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown scenario_id={scenario_id}; expected 1..5",
            )

        decisions: list[dict[str, Any]] = []
        with self._engine_lock:
            self._sync_diffusion_backend_from_env()
            if scenario_id == 1 and followup:
                already_quarantined = any(
                    e.entity_id == "dev_99482_x" and e.entity_type == "device"
                    for e in self.engine.quarantine_store.list_entries(
                        status=StorageRouting.HOT_GRAPH_QUARANTINE
                    )
                )
                raw_dicts = build_scenario_events(
                    1,
                    include_followup=not already_quarantined,
                    followup_only=already_quarantined,
                )
            else:
                raw_dicts = build_scenario_events(scenario_id)

            for raw_dict in raw_dicts:
                raw_ev = RawBehaviorEvent.model_validate(raw_dict)
                scored = self.engine.score_event(raw_ev)
                decisions.append(self._record_decision_unlocked(raw_ev, scored))

        return {
            "scenario_id": scenario_id,
            "events_processed": len(decisions),
            "decisions": decisions,
            "summary": SCENARIO_METADATA[scenario_id]["summary"],
        }

    def recent_telemetry(self, limit: int = 50) -> dict[str, Any]:
        with self._engine_lock:
            items = list(islice(self._recent_events, max(0, int(limit))))
        return {"items": items, "count": len(items)}

    def get_kpis(self) -> dict[str, Any]:
        snap = self.kpi_tracker.snapshot()
        return snap.model_dump(mode="json")

    def list_policies(self) -> dict[str, Any]:
        policies = [p.model_dump(mode="json") for p in self.engine.policy_engine.list_policies()]
        return {
            "policies": policies,
            "version": self.engine.policy_engine.version,
            "count": len(policies),
        }

    def add_policy(self, req: PolicyCreateRequest) -> dict[str, Any]:
        policy = self.engine.policy_engine.add_policy(
            req.rule_text,
            action=req.action,
            author=req.author,
            severity=req.severity,
            storage_routing=req.storage_routing,
        )
        self.kpi_tracker.record_policy_ttl(policy.propagation_ttl_ms)
        return {
            "policy": policy.model_dump(mode="json"),
            "propagation_ttl_ms": policy.propagation_ttl_ms,
            "version": policy.version,
        }

    def delete_policy(self, policy_id: str) -> dict[str, Any]:
        removed = self.engine.policy_engine.remove_policy(policy_id)
        if not removed:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Policy '{policy_id}' not found",
            )
        return {
            "deleted": True,
            "policy_id": policy_id,
            "version": self.engine.policy_engine.version,
        }

    def list_quarantine(self) -> dict[str, Any]:
        entries = self.engine.quarantine_store.list_entries(
            status=StorageRouting.HOT_GRAPH_QUARANTINE
        )
        serialized: list[dict[str, Any]] = []
        for entry in entries:
            d = entry.model_dump(mode="json")
            if entry.entity_type == "device":
                d["device_id"] = entry.entity_id
            serialized.append(d)
        return {"entries": serialized, "count": len(serialized)}

    def reset(self) -> dict[str, Any]:
        self.stream_manager.stop()
        with self._engine_lock:
            self.engine.session_window.clear()
            self.engine.quarantine_store.clear()
            self.engine.policy_engine.clear_policies(reset_version=True)
            self.kpi_tracker.reset()
            self._recent_events.clear()
            self.data_service.reset()
            with self._stream_gen_lock:
                self.stream_generator.reset(42)
            self.stream_manager.reset_counter()
        return {
            "status": "reset",
            "total_events": 0,
            "policy_version": self.engine.policy_engine.version,
        }

    def health(self) -> dict[str, Any]:
        # Intentionally lock-free on _engine_lock so /health stays < 1ms under heavy stream load.
        stream_info = self.stream_manager.status()
        env_endpoint = os.environ.get("DIFFUSION_GEMMA_ENDPOINT", "").strip()
        mode = "vertex_ai_psc" if env_endpoint else "local_zero_cost"
        return {
            "status": "ok",
            "mode": mode,
            "lgbm_loaded": self.engine.lgbm_scorer is not None,
            "policy_version": self.engine.policy_engine.version,
            "model_id": DEFAULT_DIFFUSION_MODEL_ID,
            "diffusion_max_steps": DIFFUSION_MAX_STEPS,
            "stream_running": stream_info["running"],
        }


def create_app(service: Optional[PlatformService] = None) -> FastAPI:
    """Create and configure the FastAPI Command Center & Inference application."""
    runtime_service = service or PlatformService()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            runtime_service.stream_manager.stop()

    fastapi_app = FastAPI(
        title="Real-Time Behavioral Fraud Detection Platform",
        version="1.0.0",
        lifespan=lifespan,
    )
    fastapi_app.state.service = runtime_service

    @fastapi_app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": _sanitize_error_text(err.get("msg", "Validation error")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={"detail": sanitized_errors},
        )

    @fastapi_app.exception_handler(ValueError)
    async def _value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": _sanitize_error_text(exc)},
        )

    @fastapi_app.exception_handler(StarletteHTTPException)
    async def _http_exception_handler(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": _sanitize_error_text(exc.detail)},
        )

    @fastapi_app.exception_handler(Exception)
    async def _generic_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error in Fraud Detection API: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )

    # ------------------------------------------------------------------
    # Static / Command Center SPA Routes (registered before /static mount)
    # ------------------------------------------------------------------

    @fastapi_app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        return FileResponse(
            DIST_INDEX_HTML,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    @fastapi_app.get("/static/styles.css", include_in_schema=False)
    async def serve_styles_css() -> FileResponse:
        return FileResponse(SRC_STYLES_CSS, media_type="text/css; charset=utf-8")

    @fastapi_app.get("/static/app.js", include_in_schema=False)
    async def serve_static_app_js() -> FileResponse:
        return FileResponse(SRC_APP_JS, media_type="application/javascript; charset=utf-8")

    @fastapi_app.get("/assets/app.js", include_in_schema=False)
    async def serve_assets_app_js() -> FileResponse:
        return FileResponse(SRC_APP_JS, media_type="application/javascript; charset=utf-8")

    fastapi_app.mount(
        "/static",
        StaticFiles(directory=str(MONITORING_STATIC_DIR), check_dir=False),
        name="static",
    )

    # ------------------------------------------------------------------
    # 13 REST API Endpoints
    # ------------------------------------------------------------------

    @fastapi_app.get("/health")
    async def get_health() -> dict[str, Any]:
        return runtime_service.health()

    @fastapi_app.post("/api/events/ingest")
    def ingest_events(
        payload: Union[RawBehaviorEvent, list[RawBehaviorEvent]],
    ) -> Union[dict[str, Any], list[dict[str, Any]]]:
        if isinstance(payload, list):
            return runtime_service.ingest_batch(payload)
        return runtime_service.ingest_single(payload)

    @fastapi_app.post("/api/scenarios/{scenario_id}/trigger")
    def trigger_scenario(
        scenario_id: int,
        followup: bool = Query(default=False),
    ) -> dict[str, Any]:
        return runtime_service.trigger_scenario(scenario_id, followup=followup)

    @fastapi_app.post("/api/stream/start")
    def start_stream(
        req: Optional[StreamStartRequest] = Body(default=None),
    ) -> dict[str, Any]:
        eps = req.eps if req is not None else 20.0
        return runtime_service.stream_manager.start(eps=eps)

    @fastapi_app.post("/api/stream/stop")
    def stop_stream() -> dict[str, Any]:
        return runtime_service.stream_manager.stop()

    @fastapi_app.get("/api/stream/status")
    def stream_status() -> dict[str, Any]:
        return runtime_service.stream_manager.status()

    @fastapi_app.get("/api/telemetry/recent")
    def recent_telemetry(
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        return runtime_service.recent_telemetry(limit=limit)

    @fastapi_app.get("/api/kpis")
    def get_kpis() -> dict[str, Any]:
        return runtime_service.get_kpis()

    @fastapi_app.get("/api/policies")
    def get_policies() -> dict[str, Any]:
        return runtime_service.list_policies()

    @fastapi_app.post("/api/policies", status_code=status.HTTP_201_CREATED)
    def create_policy(req: PolicyCreateRequest) -> dict[str, Any]:
        return runtime_service.add_policy(req)

    @fastapi_app.delete("/api/policies/{policy_id}")
    def remove_policy(policy_id: str) -> dict[str, Any]:
        return runtime_service.delete_policy(policy_id)

    @fastapi_app.get("/api/quarantine")
    def get_quarantine() -> dict[str, Any]:
        return runtime_service.list_quarantine()

    @fastapi_app.post("/api/reset")
    def reset_platform() -> dict[str, Any]:
        return runtime_service.reset()

    return fastapi_app


app: FastAPI = create_app()


def get_service() -> PlatformService:
    """Return the active PlatformService attached to the module-level FastAPI app."""
    return app.state.service


__all__ = [
    "PlatformService",
    "PolicyCreateRequest",
    "StreamManager",
    "StreamStartRequest",
    "app",
    "create_app",
    "get_service",
]
