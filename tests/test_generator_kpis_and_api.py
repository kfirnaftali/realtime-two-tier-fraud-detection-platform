"""Comprehensive unit, CLI, and FastAPI integration tests for Milestone M3."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from backend.diffusion_gemma_engine import DiffusionGemmaEngine
from backend.gcp_data_service import GCPDataService, LocalGcpDataService
from backend.kpi_tracker import KPI_CATALOG, KpiTracker
from backend.main import app as backend_app, create_app, get_service
from fraud_platform.schemas import (
    CanonicalFraudPayload,
    DecisionSlots,
    EventType,
    GroundTruthLabel,
    InlineAction,
    LGBMTriage,
    LatencyBreakdownMs,
    PipelinePath,
    RawBehaviorEvent,
    RiskSeverityTier,
    ScoredDecisionEvent,
    StorageRouting,
    TaxonomyCode,
    WindowPermutations,
)
from load_generator import (
    BehavioralStreamGenerator,
    SCENARIO_METADATA,
    build_scenario_events,
    generate_stream_batch,
)
from monitoring_app import app as pkg_app
from monitoring_app.app import (
    app as mon_app,
    create_app as mon_create_app,
    get_service as mon_get_service,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_raw_dict(
    *,
    event_id: str = "evt_test_1",
    device_id: str = "dev_test_1",
    user_id: str = "user_test_1",
    ts_ms: int = 1_762_848_000_000,
    amount_usd: float = 95.0,
    category: str = "RETAIL",
    ip_type: str = "RESIDENTIAL_ISP",
    isp_name: str = "Comcast Residential",
    fp_consistency: str = "CONSISTENT",
    webgl: str = "Apple GPU",
    os_browser: str = "iOS 18.1 / Safari Mobile",
    resolution: str = "1179x2556",
    form_fill_ms: int = 8000,
    entropy: float = 0.82,
    scroll_count: int = 5,
    wpm: float = 45.0,
    vpn_dc: bool = False,
    rtt_contra: bool = False,
    paste_cc: bool = False,
    active_call: bool = False,
    is_vip: bool = False,
    account_age_days: int = 120,
    is_fraud: bool = False,
    is_vip_burst: bool = False,
) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "timestamp_epoch_ms": ts_ms,
        "device_id": device_id,
        "event_type": "CHECKOUT",
        "user_context": {
            "user_id": user_id,
            "account_age_days": account_age_days,
            "is_vip": is_vip,
        },
        "transaction": {
            "amount_usd": amount_usd,
            "category": category,
            "card_bin": "414720",
            "cvv_match": True,
        },
        "cold_start_telemetry": {
            "device_fingerprint": {
                "claimed_os_browser": os_browser,
                "webgl_gpu_renderer": webgl,
                "screen_resolution": resolution,
                "system_lang": "en-US",
                "timezone": "America/New_York",
                "fingerprint_consistency": fp_consistency,
            },
            "network_pipe": {
                "ip_type": ip_type,
                "isp_name": isp_name,
                "asn": "AS7922",
                "vpn_or_datacenter_asn": vpn_dc,
                "tcp_rtt_contradiction": rtt_contra,
                "city": "Boston",
            },
            "behavioral_biometrics": {
                "form_fill_duration_ms": form_fill_ms,
                "mouse_movement_entropy": entropy,
                "scroll_count": scroll_count,
                "typing_cadence_wpm": wpm,
                "cc_field_input_method": "COPY_PASTE_DETECTED" if paste_cc else "TYPED_NATURAL",
                "paste_detected_on_cc": paste_cc,
                "active_call_detected": active_call,
            },
        },
        "ground_truth_label": {
            "is_fraud": is_fraud,
            "is_vip_burst": is_vip_burst,
        },
    }


def _make_scored_event(
    raw: RawBehaviorEvent,
    *,
    path_taken: PipelinePath = PipelinePath.DIFFUSION_GEMMA_SMART_PATH,
    q0: RiskSeverityTier = RiskSeverityTier.LOW,
    q1: InlineAction = InlineAction.APPROVE,
    q2: TaxonomyCode = TaxonomyCode.CLEAN_FIRST_TIMER,
    q3: StorageRouting = StorageRouting.COLD_DISPUTE_ARCHIVE,
    p_fraud: float = 0.25,
    total_ms: float = 5.0,
    is_first_time: bool = True,
) -> ScoredDecisionEvent:
    cpu_offloaded = path_taken != PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    quarantine_hit = path_taken == PipelinePath.QUARANTINE_CPU_BLOCK
    payload = CanonicalFraudPayload(
        event_id=raw.event_id,
        timestamp_epoch_ms=raw.timestamp_epoch_ms,
        device_id=raw.device_id,
        is_first_time_device=is_first_time,
        device_seen_count=1 if is_first_time else 2,
        user_context=raw.user_context,
        transaction=raw.transaction,
        dataflow_5m_window_permutations=WindowPermutations(),
        cold_start_telemetry=raw.cold_start_telemetry,
        in_worker_lgbm_triage=LGBMTriage(p_fraud_score=p_fraud, routing_reason="UNIT_TEST"),
    )
    return ScoredDecisionEvent(
        event_id=raw.event_id,
        timestamp_epoch_ms=raw.timestamp_epoch_ms,
        device_id=raw.device_id,
        path_taken=path_taken,
        cpu_offloaded=cpu_offloaded,
        quarantine_hit=quarantine_hit,
        decision_slots=DecisionSlots(q0=q0, q1=q1, q2=q2, q3=q3),
        latency_breakdown_ms=LatencyBreakdownMs(
            window_read_ms=0.1,
            quarantine_lookup_ms=0.05,
            lgbm_cpu_ms=0.2 if not quarantine_hit else 0.0,
            psc_hop_ms=0.0,
            diffusion_unmask_ms=max(0.0, total_ms - 0.35) if not cpu_offloaded else 0.0,
            total_ms=total_ms,
        ),
        canonical_payload=payload,
    )


@pytest.fixture
def isolated_client() -> Any:
    app = create_app()
    with TestClient(app) as client:
        client.post("/api/stream/stop")
        client.post("/api/reset")
        try:
            yield client
        finally:
            client.post("/api/stream/stop")
            client.post("/api/reset")


# ---------------------------------------------------------------------------
# 1. Load Generator & Scenario Tests
# ---------------------------------------------------------------------------


def test_stream_generator_determinism_boundaries_and_schema() -> None:
    assert generate_stream_batch(count=0, seed=42) == []
    with pytest.raises(ValueError):
        generate_stream_batch(count=-1, seed=42)

    b1 = generate_stream_batch(count=40, seed=123)
    b2 = generate_stream_batch(count=40, seed=123)
    assert b1 == b2
    for ev in b1:
        parsed = RawBehaviorEvent.model_validate(ev)
        assert parsed.cold_start_telemetry.device_fingerprint.webgl_gpu_renderer
        assert parsed.cold_start_telemetry.network_pipe.isp_name

    gen = BehavioralStreamGenerator(seed=7)
    first_ten = gen.generate_batch(10)
    gen.reset(7)
    assert gen.generate_batch(10) == first_ten


def test_stream_500_calibration_hits_kpi9_and_kpi11_targets() -> None:
    engine = DiffusionGemmaEngine()
    tracker = KpiTracker()
    batch = generate_stream_batch(count=500, seed=42)
    assert len(batch) == 500
    for ev in batch:
        raw = RawBehaviorEvent.model_validate(ev)
        scored = engine.score_event(raw)
        tracker.record(raw, scored)

    snap = tracker.snapshot()
    assert snap.total_events == 500
    k9 = snap.kpis["cpu_offload_ratio_pct"]
    k11 = snap.kpis["hot_graph_memory_efficiency_pct"]
    assert k9.value is not None and 80.0 <= k9.value <= 85.0
    assert k11.value is not None and 88.0 <= k11.value <= 92.0
    assert snap.kpis["fraud_detection_rate_pct"].value >= 96.5
    assert snap.kpis["false_positive_rate_pct"].value <= 0.40


def test_build_scenario_events_covers_all_5_plus_followup_and_rejects_invalid() -> None:
    assert set(SCENARIO_METADATA.keys()) == {1, 2, 3, 4, 5}
    for sid in range(1, 6):
        evs = build_scenario_events(sid)
        assert len(evs) >= 1
        for ev in evs:
            RawBehaviorEvent.model_validate(ev)

    s1_full = build_scenario_events(1, include_followup=True)
    s1_only = build_scenario_events(1, followup_only=True)
    assert len(s1_full) == 6
    assert len(s1_only) == 1
    assert s1_only[0]["device_id"] == "dev_99482_x"

    s4 = build_scenario_events(4)
    assert len(s4) == 4
    assert sum(e["transaction"]["amount_usd"] for e in s4) == 640.0
    assert all(e["ground_truth_label"]["is_vip_burst"] is True for e in s4)

    with pytest.raises(ValueError):
        build_scenario_events(99)


def test_load_generator_cli_dry_run_to_file_and_stdout(tmp_path: Path) -> None:
    out_file = tmp_path / "cli_25.ndjson"
    proc_file = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "load_generator.py"),
            "--count",
            "25",
            "--seed",
            "42",
            "--dry-run",
            "--output_file",
            str(out_file),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_file.returncode == 0, proc_file.stderr
    lines = [ln for ln in out_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 25
    for ln in lines:
        RawBehaviorEvent.model_validate_json(ln)

    proc_stdout = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "load_generator.py"),
            "--scenario",
            "4",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_stdout.returncode == 0, proc_stdout.stderr
    s4_lines = [ln for ln in proc_stdout.stdout.splitlines() if ln.strip()]
    assert len(s4_lines) == 4
    assert json.loads(s4_lines[0])["device_id"] == "dev_vip_flash_01"


# ---------------------------------------------------------------------------
# 2. GCP Data Service Tests
# ---------------------------------------------------------------------------


def test_local_and_gcp_data_service_inheritance_and_local_buffers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert GCPDataService.write_cold_archive is LocalGcpDataService.write_cold_archive

    # Even with GCP_PROJECT_ID set (as in deploy.sh), default mode remains local_memory
    monkeypatch.setenv("GCP_PROJECT_ID", "demo-proj")
    monkeypatch.delenv("GCP_DATA_MODE", raising=False)
    monkeypatch.delenv("ENABLE_GCP_CLIENTS", raising=False)

    jsonl_path = tmp_path / "cold_archive.jsonl"
    svc = GCPDataService(cold_archive_jsonl_path=jsonl_path)
    assert svc.gcp_enabled is False
    assert svc.get_status()["mode"] == "local_memory"

    raw = RawBehaviorEvent.model_validate(_make_raw_dict())
    scored = _make_scored_event(raw)
    archived = svc.write_cold_archive(scored)
    assert "device_id#user_id_distinct_count" in archived["canonical_payload"]["dataflow_5m_window_permutations"]
    assert svc.cold_archive_count() == 1
    assert len(svc.list_cold_archive(limit=1)) == 1
    assert jsonl_path.is_file()

    svc.write_hot_quarantine({"device_id": "dev_q", "status": "HOT_GRAPH_QUARANTINE"})
    svc.write_hot_watch({"device_id": "dev_w", "status": "HOT_GRAPH_WATCH"})
    assert len(svc.list_hot_quarantine()) == 1
    assert len(svc.list_hot_watch()) == 1

    msg_id = svc.publish_event(raw)
    assert msg_id.startswith("local_")
    pulled = svc.pull_events(max_messages=10)
    assert len(pulled) == 1 and pulled[0]["event_id"] == raw.event_id

    svc.reset()
    assert svc.cold_archive_count() == 0
    assert svc.list_hot_quarantine() == []
    assert svc.list_hot_watch() == []
    assert svc.pull_events() == []


def test_gcp_data_service_injected_clients_and_non_fatal_cloud_errors() -> None:
    bq = MagicMock()
    bq.insert_rows_json.side_effect = RuntimeError("BQ unavailable")
    gcs = MagicMock()
    bt = MagicMock()
    pub = MagicMock()
    pub.topic_path.return_value = "projects/p/topics/t"
    pub.publish.return_value.result.return_value = "msg-123"

    svc = GCPDataService(
        project_id="p",
        bigquery_dataset="ds",
        bigquery_table="tbl",
        gcs_bucket="bkt",
        pubsub_topic="t",
        bigquery_client=bq,
        gcs_client=gcs,
        bigtable_table=bt,
        pubsub_publisher=pub,
        enable_gcp=True,
    )
    raw = RawBehaviorEvent.model_validate(_make_raw_dict())
    scored = _make_scored_event(raw)

    # BigQuery error is logged & swallowed when raise_on_cloud_error=False
    svc.write_cold_archive(scored)
    assert svc.cold_archive_count() == 1
    bq.insert_rows_json.assert_called_once()
    gcs.bucket.assert_called_once_with("bkt")

    svc.write_hot_quarantine({"device_id": "dev_q", "entity_type": "device", "entity_id": "dev_q"})
    bt.direct_row.assert_called_once()

    assert svc.publish_event(raw) == "msg-123"


# ---------------------------------------------------------------------------
# 3. KPI Tracker Tests
# ---------------------------------------------------------------------------


def test_kpi_tracker_cold_start_and_dual_signature_math() -> None:
    tracker = KpiTracker()
    cold = tracker.snapshot()
    assert cold.total_events == 0
    assert set(cold.kpis.keys()) == {spec.key for spec in KPI_CATALOG}
    assert cold.kpis["zero_day_policy_ttl"].unit == "ms"
    for metric in cold.kpis.values():
        assert metric.value is None
        assert metric.passing is None
        assert metric.sample_count == 0
    assert cold.finops.gpu_cost_saved_usd == 0.0
    assert cold.finops.vip_revenue_rescued_usd == 0.0

    # Dual-signature: 2-arg positional (raw, scored) for value-weighted recall ($900 vs $100)
    r_900 = RawBehaviorEvent.model_validate(
        _make_raw_dict(event_id="e900", device_id="d900", amount_usd=900.0, is_fraud=True)
    )
    s_900 = _make_scored_event(
        r_900,
        q0=RiskSeverityTier.CRITICAL,
        q1=InlineAction.BLOCK_AND_LOCK,
        q2=TaxonomyCode.FIRST_TIMER_STEALTH_BOT,
        q3=StorageRouting.HOT_GRAPH_QUARANTINE,
        total_ms=8.0,
    )
    r_100 = RawBehaviorEvent.model_validate(
        _make_raw_dict(event_id="e100", device_id="d100", amount_usd=100.0, is_fraud=True)
    )
    s_100 = _make_scored_event(r_100, q1=InlineAction.APPROVE, total_ms=7.0)
    tracker.record(r_900, s_900)
    tracker.record(r_100, s_100)
    assert math.isclose(
        tracker.snapshot().kpis["fraud_detection_rate_pct"].value or 0.0,
        90.0,
        abs_tol=0.01,
    )

    # Single-arg signature with explicit ground_truth keyword for VIP rescue & repeat quarantine
    r_vip = RawBehaviorEvent.model_validate(
        _make_raw_dict(
            event_id="evip",
            device_id="dvip",
            amount_usd=160.0,
            is_vip=True,
            is_fraud=False,
            is_vip_burst=True,
        )
    )
    s_vip = _make_scored_event(
        r_vip,
        q0=RiskSeverityTier.LOW,
        q1=InlineAction.APPROVE,
        q2=TaxonomyCode.CLEAN_VIP_BURST,
        q3=StorageRouting.COLD_DISPUTE_ARCHIVE,
        p_fraud=0.78,
        total_ms=6.0,
        is_first_time=False,
    )
    tracker.record(s_vip, ground_truth=GroundTruthLabel(is_fraud=False, is_vip_burst=True))

    # Repeat attempt on d900 shielded via Stage 0 CPU
    s_900_rep = _make_scored_event(
        r_900,
        path_taken=PipelinePath.QUARANTINE_CPU_BLOCK,
        q0=RiskSeverityTier.CRITICAL,
        q1=InlineAction.BLOCK_AND_LOCK,
        q2=TaxonomyCode.FIRST_TIMER_STEALTH_BOT,
        q3=StorageRouting.HOT_GRAPH_QUARANTINE,
        total_ms=0.2,
        is_first_time=False,
    )
    tracker.record(s_900_rep, ground_truth=GroundTruthLabel(is_fraud=True))

    tracker.record_policy_ttl(1.25)

    snap = tracker.snapshot()
    assert snap.total_events == 4
    assert snap.cpu_events == 1
    assert snap.gpu_events == 3
    assert snap.quarantine_hits == 1
    assert math.isclose(
        snap.kpis["fraud_detection_rate_pct"].value or 0.0,
        (1800.0 / 1900.0) * 100.0,
        abs_tol=0.01,
    )
    assert snap.kpis["false_positive_rate_pct"].value == 0.0
    assert snap.kpis["vip_rescue_rate_pct"].value == 100.0
    assert snap.kpis["repeat_quarantine_shielding_pct"].value == 100.0
    assert snap.kpis["zero_day_policy_ttl"].value == 1.25
    assert snap.kpis["zero_day_policy_ttl"].passing is True
    assert snap.finops.vip_revenue_rescued_usd == 160.0
    assert snap.finops.fraud_blocked_usd == 1800.0

    tracker.reset()
    assert tracker.snapshot().total_events == 0


# ---------------------------------------------------------------------------
# 4. FastAPI & Monitoring App Integration Tests
# ---------------------------------------------------------------------------


def test_monitoring_app_reexports_and_zero_socket_import() -> None:
    assert mon_app is backend_app
    assert pkg_app is backend_app
    assert callable(mon_create_app)
    assert callable(mon_get_service)
    assert get_service() is backend_app.state.service

    script = (
        "import socket\n"
        "def _deny(*a, **kw):\n"
        "    raise RuntimeError('Socket called during import')\n"
        "socket.create_connection = _deny\n"
        "socket.socket.connect = _deny\n"
        "import backend.main, monitoring_app.app\n"
        "print('ZERO_SOCKET_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ZERO_SOCKET_OK" in proc.stdout


def test_api_routes_static_serving_scenarios_policies_and_error_sanitization(
    isolated_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Static & SPA routes
    r_idx = isolated_client.get("/")
    assert r_idx.status_code == 200
    assert r_idx.headers.get("cache-control") == "no-store"
    assert isolated_client.get("/static/styles.css").status_code == 200
    r_js1 = isolated_client.get("/static/app.js")
    r_js2 = isolated_client.get("/assets/app.js")
    assert r_js1.status_code == 200 and r_js2.status_code == 200
    assert r_js1.text == r_js2.text

    # Health check
    health = isolated_client.get("/health").json()
    assert health["status"] == "ok"
    assert health["lgbm_loaded"] is True
    assert health["diffusion_max_steps"] == 1

    # Single & batch ingest with #-delimited aliases
    r_single = isolated_client.post("/api/events/ingest", json=_make_raw_dict())
    assert r_single.status_code == 200
    dec = r_single.json()
    perms = dec["canonical_payload"]["dataflow_5m_window_permutations"]
    assert "device_id#user_id_distinct_count" in perms
    assert "geo_asn#device_id_hops" in perms

    # Telemetry newest-first
    r_second = isolated_client.post(
        "/api/events/ingest",
        json=_make_raw_dict(event_id="evt_newest", device_id="dev_newest"),
    )
    assert r_second.status_code == 200
    recent = isolated_client.get("/api/telemetry/recent?limit=1").json()
    assert len(recent["items"]) == 1
    assert recent["items"][0]["event_id"] == "evt_newest"

    # Policy lifecycle + KPI #4 update
    p_resp = isolated_client.post(
        "/api/policies",
        json={"rule_text": "Block DIGITAL_GIFT_CARD over $100", "action": ""},
    )
    assert p_resp.status_code == 201
    p_body = p_resp.json()
    pid = p_body["policy"]["policy_id"]
    assert p_body["propagation_ttl_ms"] < 5000.0
    kpis = isolated_client.get("/api/kpis").json()
    assert kpis["kpis"]["zero_day_policy_ttl"]["value"] == p_body["propagation_ttl_ms"]

    assert isolated_client.get("/api/policies").json()["count"] == 1
    assert isolated_client.delete(f"/api/policies/{pid}").status_code == 200
    assert isolated_client.delete("/api/policies/nonexistent_pol").status_code == 404

    # Scenarios 1..5 + Attempt #6 + Quarantine device_id exposure
    isolated_client.post("/api/reset")
    s1 = isolated_client.post("/api/scenarios/1/trigger")
    assert s1.status_code == 200 and s1.json()["events_processed"] == 5
    q_entries = isolated_client.get("/api/quarantine").json()["entries"]
    assert any(e.get("device_id") == "dev_99482_x" for e in q_entries)

    s1_f = isolated_client.post("/api/scenarios/1/trigger?followup=true")
    assert s1_f.status_code == 200
    assert s1_f.json()["events_processed"] == 1
    assert s1_f.json()["decisions"][-1]["quarantine_hit"] is True

    assert isolated_client.post("/api/scenarios/99/trigger").status_code == 404

    # Error sanitization (no tracebacks or FS paths)
    bad_json = isolated_client.post(
        "/api/events/ingest",
        content="{not_json",
        headers={"Content-Type": "application/json"},
    )
    assert bad_json.status_code == 422
    assert "Traceback" not in bad_json.text
    assert "/usr/local/" not in bad_json.text

    blank_pol = isolated_client.post("/api/policies", json={"rule_text": "   "})
    assert blank_pol.status_code == 422
    assert "Traceback" not in blank_pol.text

    # Unreachable DiffusionGemma endpoint triggers safe fallback (HTTP 200)
    monkeypatch.setenv("DIFFUSION_GEMMA_ENDPOINT", "http://127.0.0.1:1/unreachable")
    r_fb = isolated_client.post(
        "/api/events/ingest",
        json=_make_raw_dict(event_id="evt_fb", device_id="dev_fb"),
    )
    assert r_fb.status_code == 200

    # Cold sink outage does not crash checkout
    def _boom(*_a: Any, **_kw: Any) -> None:
        raise IOError("Simulated archive failure")

    monkeypatch.setattr(LocalGcpDataService, "write_cold_archive", _boom)
    r_sink = isolated_client.post(
        "/api/events/ingest",
        json=_make_raw_dict(event_id="evt_sink_err", device_id="dev_sink_err"),
    )
    assert r_sink.status_code == 200


def test_stream_lifecycle_idempotency_validation_and_reset(isolated_client: TestClient) -> None:
    assert isolated_client.post("/api/stream/start", json={"eps": 0}).status_code == 422
    assert isolated_client.post("/api/stream/start", json={"eps": -5}).status_code == 422

    # High eps is clamped safely and start/stop are idempotent
    r1 = isolated_client.post("/api/stream/start", json={"eps": 100_000})
    assert r1.status_code == 200 and r1.json()["eps"] == 200.0
    r2 = isolated_client.post("/api/stream/start", json={"eps": 25.0})
    assert r2.status_code == 200 and r2.json()["running"] is True

    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline:
        if isolated_client.get("/api/kpis").json()["total_events"] > 0:
            break
        time.sleep(0.03)
    assert isolated_client.get("/api/kpis").json()["total_events"] > 0

    # /health stays fast under active stream
    t0 = time.perf_counter()
    assert isolated_client.get("/health").status_code == 200
    assert (time.perf_counter() - t0) * 1000.0 < 500.0

    assert isolated_client.post("/api/stream/stop").status_code == 200
    assert isolated_client.post("/api/stream/stop").status_code == 200
    assert isolated_client.get("/api/stream/status").json()["running"] is False

    reset_resp = isolated_client.post("/api/reset")
    assert reset_resp.status_code == 200
    assert isolated_client.get("/api/kpis").json()["total_events"] == 0
    assert isolated_client.get("/api/telemetry/recent").json()["items"] == []


# ---------------------------------------------------------------------------
# 5. M3 Iteration 2 Regression Tests
# ---------------------------------------------------------------------------


def test_stream_monotonicity_checkout_sequences_and_warmups() -> None:
    for seed in (1, 7, 42, 99, 1337):
        batch = generate_stream_batch(count=500, seed=seed)
        timestamps = [ev["timestamp_epoch_ms"] for ev in batch]
        assert all(timestamps[i] >= timestamps[i - 1] for i in range(1, len(timestamps)))

        last_ts_by_dev: dict[str, int] = {}
        for ev in batch:
            dev = ev["device_id"]
            ts = ev["timestamp_epoch_ms"]
            if dev in last_ts_by_dev:
                assert ts >= last_ts_by_dev[dev]
            last_ts_by_dev[dev] = ts

    engine = DiffusionGemmaEngine()
    batch_42 = generate_stream_batch(count=500, seed=42)
    records_by_ret_dev: dict[str, list[tuple[int, dict[str, Any], ScoredDecisionEvent]]] = {}

    for idx, raw_dict in enumerate(batch_42):
        raw = RawBehaviorEvent.model_validate(raw_dict)
        dec = engine.score_event(raw)
        if raw.event_type == EventType.CHECKOUT:
            amt = raw.transaction.amount_usd
            amt_str = f"{int(round(amt))}" if abs(amt - round(amt)) < 1e-6 else f"{amt:.2f}"
            tok = f"CHECKOUT(${amt_str})"
            seq = dec.canonical_payload.dataflow_5m_window_permutations.session_event_sequence
            assert tok in seq, f"{raw.event_id} missing {tok} in {seq!r}"
        dev = raw.device_id
        if dev.startswith("dev_stream_42_ret_"):
            records_by_ret_dev.setdefault(dev, []).append((idx, raw_dict, dec))

    for slot in range(20):
        dev = f"dev_stream_42_ret_{slot:03d}"
        records = records_by_ret_dev.get(dev, [])
        assert len(records) >= 2
        first_idx, first_raw, first_dec = records[0]
        assert "_ft_warm_" in first_raw["event_id"]
        assert first_raw["ground_truth_label"]["expected_taxonomy"] == TaxonomyCode.CLEAN_FIRST_TIMER.value
        assert first_dec.canonical_payload.is_first_time_device is True
        assert first_dec.cpu_offloaded is False
        for rec_idx, rec_raw, rec_dec in records[1:]:
            assert rec_idx > first_idx
            if "_ret_clean_" in rec_raw["event_id"]:
                assert rec_raw["timestamp_epoch_ms"] > first_raw["timestamp_epoch_ms"]
                assert rec_dec.canonical_payload.is_first_time_device is False
                assert rec_dec.cpu_offloaded is True


@pytest.mark.parametrize("seed", [1, 7, 42, 99, 1337])
def test_stream_multi_seed_11_kpi_calibration(seed: int) -> None:
    engine = DiffusionGemmaEngine()
    tracker = KpiTracker()

    pol = engine.policy_engine.add_policy("Block TOR_EXIT on DIGITAL_GIFT_CARD over $500")
    tracker.record_policy_ttl(pol.propagation_ttl_ms)

    events: list[dict[str, Any]] = list(generate_stream_batch(count=500, seed=seed))
    for sid in (1, 2, 3, 4, 5):
        events.extend(build_scenario_events(sid))
    events.extend(build_scenario_events(1, followup_only=True))

    for raw_dict in events:
        raw = RawBehaviorEvent.model_validate(raw_dict)
        scored = engine.score_event(raw)
        tracker.record(raw, scored)

    snap = tracker.snapshot()
    assert snap.total_events == 516
    json.dumps(snap.model_dump(mode="json"), allow_nan=False)

    assert all(metric.passing is True for metric in snap.kpis.values())
    cpu_offload = snap.kpis["cpu_offload_ratio_pct"].value
    hot_mem = snap.kpis["hot_graph_memory_efficiency_pct"].value
    fdr = snap.kpis["fraud_detection_rate_pct"].value
    fpr = snap.kpis["false_positive_rate_pct"].value
    ft_prec = snap.kpis["first_timer_precision_pct"].value
    assert cpu_offload is not None and 80.0 <= cpu_offload <= 85.0
    assert hot_mem is not None and 88.0 <= hot_mem <= 92.0
    assert fdr is not None and fdr >= 96.5
    assert fpr is not None and fpr <= 0.40
    assert snap.kpis["vip_rescue_rate_pct"].value == 100.0
    assert ft_prec is not None and ft_prec >= 94.0
    assert snap.kpis["repeat_quarantine_shielding_pct"].value == 100.0


def test_kpi_tracker_nonfinite_amount_repeat_shielding_and_api_ingest_guard(
    isolated_client: TestClient,
) -> None:
    # Part A: KpiTracker JSON-safety on non-finite amount_usd and gpu_cost_per_event_usd
    tracker = KpiTracker(gpu_cost_per_event_usd=float("inf"))
    engine = DiffusionGemmaEngine()

    raw_fraud = RawBehaviorEvent.model_validate(
        _make_raw_dict(event_id="evt_inf_fraud", device_id="dev_inf_fraud", amount_usd=100.0, is_fraud=True)
    )
    dec_fraud = engine.score_event(raw_fraud)
    tx_inf = dec_fraud.canonical_payload.transaction.model_copy(update={"amount_usd": float("inf")})
    dec_fraud_inf = dec_fraud.model_copy(
        update={"canonical_payload": dec_fraud.canonical_payload.model_copy(update={"transaction": tx_inf})}
    )
    tracker.record(dec_fraud_inf, ground_truth=GroundTruthLabel(is_fraud=True))

    dec_fraud_finite = _make_scored_event(
        raw_fraud,
        q0=RiskSeverityTier.CRITICAL,
        q1=InlineAction.BLOCK_AND_LOCK,
        q2=TaxonomyCode.FIRST_TIMER_STEALTH_BOT,
        q3=StorageRouting.HOT_GRAPH_QUARANTINE,
    )
    tracker.record(dec_fraud_finite, ground_truth=GroundTruthLabel(is_fraud=True))

    raw_vip = RawBehaviorEvent.model_validate(
        _make_raw_dict(
            event_id="evt_inf_vip",
            device_id="dev_inf_vip",
            amount_usd=160.0,
            is_vip=True,
            is_fraud=False,
            is_vip_burst=True,
        )
    )
    dec_vip = _make_scored_event(
        raw_vip,
        q0=RiskSeverityTier.LOW,
        q1=InlineAction.APPROVE,
        q2=TaxonomyCode.CLEAN_VIP_BURST,
        q3=StorageRouting.COLD_DISPUTE_ARCHIVE,
        p_fraud=0.78,
        is_first_time=False,
    )
    tx_vip_inf = dec_vip.canonical_payload.transaction.model_copy(update={"amount_usd": float("inf")})
    dec_vip_inf = dec_vip.model_copy(
        update={"canonical_payload": dec_vip.canonical_payload.model_copy(update={"transaction": tx_vip_inf})}
    )
    tracker.record(dec_vip_inf, ground_truth=GroundTruthLabel(is_fraud=False, is_vip_burst=True))

    snap = tracker.snapshot()
    json.dumps(snap.model_dump(), allow_nan=False)
    json.dumps(snap.model_dump(mode="json"), allow_nan=False)
    k5 = snap.kpis["fraud_detection_rate_pct"].value
    assert k5 is not None and math.isfinite(k5)
    assert math.isfinite(snap.finops.fraud_blocked_usd)
    assert math.isfinite(snap.finops.vip_revenue_rescued_usd)
    assert snap.finops.gpu_cost_saved_usd == 0.0

    # Part B: Exact _repeat_cpu_shielded == _repeat_quarantine_attempts check
    t = KpiTracker()
    r_q = RawBehaviorEvent.model_validate(
        _make_raw_dict(event_id="evt_q0", device_id="dev_q", amount_usd=250.0, is_fraud=True)
    )
    s_q_init = _make_scored_event(
        r_q,
        q0=RiskSeverityTier.CRITICAL,
        q1=InlineAction.BLOCK_AND_LOCK,
        q2=TaxonomyCode.ATO_PROXY_KILL_CHAIN,
        q3=StorageRouting.HOT_GRAPH_QUARANTINE,
    )
    t.record(r_q, s_q_init)
    s_q_rep = _make_scored_event(
        r_q,
        path_taken=PipelinePath.QUARANTINE_CPU_BLOCK,
        q0=RiskSeverityTier.CRITICAL,
        q1=InlineAction.BLOCK_AND_LOCK,
        q2=TaxonomyCode.ATO_PROXY_KILL_CHAIN,
        q3=StorageRouting.HOT_GRAPH_QUARANTINE,
        is_first_time=False,
    )
    for _ in range(3):
        t.record(r_q, s_q_rep)
    assert t._repeat_quarantine_attempts == 3
    assert t._repeat_cpu_shielded == 3
    assert t.snapshot().kpis["repeat_quarantine_shielding_pct"].value == 100.0
    assert t.snapshot().kpis["repeat_quarantine_shielding_pct"].passing is True

    s_q_unshielded = _make_scored_event(
        r_q,
        path_taken=PipelinePath.DIFFUSION_GEMMA_SMART_PATH,
        q0=RiskSeverityTier.LOW,
        q1=InlineAction.APPROVE,
        q2=TaxonomyCode.CLEAN_RETURNING,
        q3=StorageRouting.COLD_DISPUTE_ARCHIVE,
        is_first_time=False,
    )
    t.record(r_q, s_q_unshielded)
    assert t._repeat_quarantine_attempts == 4
    assert t._repeat_cpu_shielded == 3
    assert t.snapshot().kpis["repeat_quarantine_shielding_pct"].value == 75.0
    assert t.snapshot().kpis["repeat_quarantine_shielding_pct"].passing is False

    # Rounding edge case at 1,000,000 attempts with 1 miss (rounds to 99.9999)
    t._repeat_quarantine_attempts = 1_000_000
    t._repeat_cpu_shielded = 999_999
    edge_snap = t.snapshot()
    assert edge_snap.kpis["repeat_quarantine_shielding_pct"].value == 99.9999
    assert edge_snap.kpis["repeat_quarantine_shielding_pct"].passing is False
    t._repeat_cpu_shielded = 1_000_000
    assert t.snapshot().kpis["repeat_quarantine_shielding_pct"].passing is True

    # Part C: POST /api/events/ingest rejects non-finite floats atomically with 422
    valid_payload = _make_raw_dict(event_id="evt_valid_pre", device_id="dev_valid_pre")
    inf_amount_json = json.dumps(_make_raw_dict(event_id="evt_inf", device_id="dev_inf")).replace(
        '"amount_usd": 95.0', '"amount_usd": Infinity'
    )
    nan_amount_json = json.dumps(_make_raw_dict(event_id="evt_nan", device_id="dev_nan")).replace(
        '"amount_usd": 95.0', '"amount_usd": NaN'
    )
    inf_wpm_json = json.dumps(_make_raw_dict(event_id="evt_wpm", device_id="dev_wpm")).replace(
        '"typing_cadence_wpm": 45.0', '"typing_cadence_wpm": Infinity'
    )
    atomic_batch_json = f"[{json.dumps(valid_payload)}, {inf_amount_json}]"

    for body in (inf_amount_json, nan_amount_json, inf_wpm_json, atomic_batch_json):
        resp = isolated_client.post(
            "/api/events/ingest",
            content=body,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422
        assert "Traceback" not in resp.text and "/usr/local/" not in resp.text

    kpi_resp = isolated_client.get("/api/kpis")
    assert kpi_resp.status_code == 200
    kpi_json = kpi_resp.json()
    assert kpi_json["total_events"] == 0
    json.dumps(kpi_json, allow_nan=False)


def test_gcp_data_service_concurrent_lazy_client_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_calls = 0
    upload_calls = 0
    state_lock = threading.Lock()

    class FakeBlob:
        def upload_from_string(self, data: str, content_type: str = "") -> None:
            nonlocal upload_calls
            with state_lock:
                upload_calls += 1

    class FakeBucket:
        def blob(self, _name: str) -> FakeBlob:
            return FakeBlob()

    class FakeStorageClient:
        def __init__(self, project: str | None = None) -> None:
            nonlocal init_calls
            time.sleep(0.02)
            with state_lock:
                init_calls += 1
            self.project = project

        def bucket(self, _name: str) -> FakeBucket:
            return FakeBucket()

    fake_storage_mod = types.ModuleType("google.cloud.storage")
    fake_storage_mod.Client = FakeStorageClient  # type: ignore[attr-defined]

    google_mod = sys.modules.get("google") or types.ModuleType("google")
    cloud_mod = sys.modules.get("google.cloud") or types.ModuleType("google.cloud")
    monkeypatch.setitem(sys.modules, "google", google_mod)
    monkeypatch.setitem(sys.modules, "google.cloud", cloud_mod)
    monkeypatch.setitem(sys.modules, "google.cloud.storage", fake_storage_mod)
    monkeypatch.setattr(google_mod, "cloud", cloud_mod, raising=False)
    monkeypatch.setattr(cloud_mod, "storage", fake_storage_mod, raising=False)

    svc = GCPDataService(
        project_id="demo-proj",
        gcs_bucket="demo-bucket",
        enable_gcp=True,
    )

    num_threads = 8
    barrier = threading.Barrier(num_threads)
    errors: list[BaseException] = []
    seen_clients: list[Any] = []

    def _worker(idx: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            svc._emit_cloud_cold_archive(
                {"event_id": f"evt_conc_{idx}", "timestamp_epoch_ms": 1_762_848_000_000 + idx}
            )
            with state_lock:
                seen_clients.append(svc._gcs_client)
        except BaseException as exc:  # pragma: no cover
            with state_lock:
                errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert not errors
    assert init_calls == 1
    assert upload_calls == num_threads
    assert len(seen_clients) == num_threads
    assert all(client is svc._gcs_client and client is not None for client in seen_clients)

