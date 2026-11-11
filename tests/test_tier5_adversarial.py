"""Tier 5 White-Box Adversarial Coverage & Bug-Regression Suite (M6 Phase 2)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import apache_beam as beam
import httpx
import numpy as np
import pytest
from apache_beam.options.pipeline_options import StandardOptions
from apache_beam.testing import test_stream
from apache_beam.utils.timestamp import Timestamp as BeamTimestamp
from fastapi.testclient import TestClient
from pydantic import ValidationError

import cart_promo_pipeline as cpp
from backend.diffusion_gemma_engine import (
    DiffusionGemmaEngine,
    LocalDeterministicDiffusionBackend,
    VertexAIPSCvLLMBackend,
    analyze_fingerprint,
    analyze_network,
    apply_pre_checkout_watch_guard,
)
from backend.gcp_data_service import GCPDataService, LocalGcpDataService
from backend.kpi_tracker import KpiTracker
from backend.main import create_app
from backend.policy_engine import ZeroDayPolicyEngine, compile_nl_rule
from backend.quarantine_store import HotGraphQuarantineStore
from backend.session_window import (
    SessionWindowAggregator,
    WindowEventRecord,
    format_geo_hop_label,
    format_sequence_token,
)
from fraud_platform.schemas import (
    BehavioralBiometrics,
    CanonicalFraudPayload,
    ColdStartTelemetry,
    DecisionSlots,
    DeviceFingerprint,
    EventType,
    FinOpsSummary,
    FingerprintConsistency,
    GroundTruthLabel,
    InlineAction,
    IpType,
    KpiMetric,
    LGBMTriage,
    LatencyBreakdownMs,
    NetworkPipe,
    PipelinePath,
    RawBehaviorEvent,
    RiskSeverityTier,
    ScoredDecisionEvent,
    StorageRouting,
    TaxonomyCode,
    TransactionContext,
    UserContext,
    WindowPermutations,
    ZeroDayPolicy,
)
from load_generator import (
    BehavioralStreamGenerator,
    build_scenario_events,
    main as load_gen_main,
)
from models.lgbm_trainer import LGBMTriageScorer, train_lgbm_model
from models.synthetic_ieee_cis import (
    extract_feature_vector,
    generate_synthetic_dataset,
    to_ieee_cis_row,
)
from tests.test_deployment_configs import (
    CLEANUP_SH,
    DEPLOY_SH,
    METADATA_JSON,
    _create_stub_bin_dir,
    _run_script,
)
from tests.test_generator_kpis_and_api import _make_raw_dict, _make_scored_event
from tests.test_ui_smoke import DIST_HTML, SRC_JS, _StructureParser


def _ev(
    *,
    event_id: str = "evt_t5",
    ts_ms: int = 1_762_848_000_000,
    device_id: str = "dev_t5",
    event_type: EventType = EventType.CHECKOUT,
    user_id: str = "u_t5",
    account_age_days: int = 400,
    amount_usd: float = 80.0,
    category: str = "RETAIL",
    card_bin: str = "414720",
    cvv_match: bool = True,
    claimed_os_browser: str = "macOS 15 / Safari 18",
    webgl_gpu_renderer: str = "Apple GPU",
    screen_resolution: str = "1920x1080",
    fp_consistency: FingerprintConsistency = FingerprintConsistency.CONSISTENT,
    ip_type: IpType = IpType.RESIDENTIAL_ISP,
    isp_name: str = "Comcast Residential",
    asn: str = "AS7922",
    vpn_or_datacenter_asn: bool = False,
    city: str | None = "Chicago",
    form_fill_duration_ms: int = 6000,
    mouse_movement_entropy: float = 0.75,
    scroll_count: int = 4,
    typing_cadence_wpm: float = 50.0,
    paste_detected_on_cc: bool = False,
    active_call_detected: bool = False,
) -> RawBehaviorEvent:
    return RawBehaviorEvent(
        event_id=event_id,
        timestamp_epoch_ms=ts_ms,
        device_id=device_id,
        event_type=event_type,
        user_context=UserContext(user_id=user_id, account_age_days=account_age_days, is_vip=False),
        transaction=TransactionContext(
            amount_usd=amount_usd,
            category=category,
            card_bin=card_bin,
            cvv_match=cvv_match,
        ),
        cold_start_telemetry=ColdStartTelemetry(
            device_fingerprint=DeviceFingerprint(
                claimed_os_browser=claimed_os_browser,
                webgl_gpu_renderer=webgl_gpu_renderer,
                screen_resolution=screen_resolution,
                fingerprint_consistency=fp_consistency,
            ),
            network_pipe=NetworkPipe(
                ip_type=ip_type,
                isp_name=isp_name,
                asn=asn,
                vpn_or_datacenter_asn=vpn_or_datacenter_asn,
                city=city,
            ),
            behavioral_biometrics=BehavioralBiometrics(
                form_fill_duration_ms=form_fill_duration_ms,
                mouse_movement_entropy=mouse_movement_entropy,
                scroll_count=scroll_count,
                typing_cadence_wpm=typing_cadence_wpm,
                paste_detected_on_cc=paste_detected_on_cc,
                active_call_detected=active_call_detected,
            ),
        ),
    )


def _payload(
    *,
    is_first: bool = False,
    seen: int = 5,
    p_fraud: float = 0.02,
    amount_usd: float = 80.0,
    category: str = "RETAIL",
    is_vip: bool = False,
    ip_type: IpType = IpType.RESIDENTIAL_ISP,
    isp_name: str = "Comcast Residential",
    fp_consistency: FingerprintConsistency = FingerprintConsistency.CONSISTENT,
    form_fill_ms: int = 6000,
    entropy: float = 0.75,
    scroll_count: int = 4,
    wpm: float = 50.0,
    paste: bool = False,
    active_call: bool = False,
) -> CanonicalFraudPayload:
    return CanonicalFraudPayload(
        event_id="evt_p_t5",
        timestamp_epoch_ms=1_762_848_000_000,
        device_id="dev_p_t5",
        is_first_time_device=is_first,
        device_seen_count=seen,
        user_context=UserContext(user_id="u_p_t5", account_age_days=400, is_vip=is_vip),
        transaction=TransactionContext(
            amount_usd=amount_usd,
            category=category,
            card_bin="414720",
            cvv_match=True,
        ),
        dataflow_5m_window_permutations=WindowPermutations(),
        cold_start_telemetry=ColdStartTelemetry(
            device_fingerprint=DeviceFingerprint(
                claimed_os_browser="macOS 15",
                webgl_gpu_renderer="Apple GPU",
                screen_resolution="1920x1080",
                fingerprint_consistency=fp_consistency,
            ),
            network_pipe=NetworkPipe(ip_type=ip_type, isp_name=isp_name, asn="AS7922"),
            behavioral_biometrics=BehavioralBiometrics(
                form_fill_duration_ms=form_fill_ms,
                mouse_movement_entropy=entropy,
                scroll_count=scroll_count,
                typing_cadence_wpm=wpm,
                paste_detected_on_cc=paste,
                active_call_detected=active_call,
            ),
        ),
        in_worker_lgbm_triage=LGBMTriage(p_fraud_score=p_fraud, routing_reason="T5"),
    )


@pytest.fixture
def t5_client() -> Any:
    app = create_app()
    with TestClient(app) as client:
        client.post("/api/stream/stop")
        client.post("/api/reset")
        try:
            yield client
        finally:
            client.post("/api/stream/stop")
            client.post("/api/reset")


# ===========================================================================
# Part A: Core Engine, Pipeline, Schemas, Models & Policy Adversarial Suite
# ===========================================================================


def test_adv_schemas_validators_edge_cases() -> None:
    p_ft = CanonicalFraudPayload(
        event_id="e1",
        timestamp_epoch_ms=1,
        device_id="d1",
        is_first_time_device=True,
        user_context=UserContext(user_id="u1"),
        transaction=TransactionContext(amount_usd=10.0, card_bin="414720"),
        dataflow_5m_window_permutations=WindowPermutations(),
        cold_start_telemetry=ColdStartTelemetry(
            device_fingerprint=DeviceFingerprint(
                claimed_os_browser="macOS", webgl_gpu_renderer="Apple GPU", screen_resolution="1920x1080"
            ),
            network_pipe=NetworkPipe(ip_type=IpType.RESIDENTIAL_ISP, isp_name="Comcast"),
            behavioral_biometrics=BehavioralBiometrics(form_fill_duration_ms=5000, mouse_movement_entropy=0.6),
        ),
        in_worker_lgbm_triage=LGBMTriage(p_fraud_score=0.1, routing_reason="TEST"),
    )
    assert p_ft.device_seen_count == 1

    with pytest.raises(ValidationError):
        CanonicalFraudPayload(
            event_id="e2",
            timestamp_epoch_ms=1,
            device_id="d2",
            is_first_time_device=False,
            device_seen_count=1,
            user_context=UserContext(user_id="u1"),
            transaction=TransactionContext(amount_usd=10.0, card_bin="414720"),
            dataflow_5m_window_permutations=WindowPermutations(),
            cold_start_telemetry=p_ft.cold_start_telemetry,
            in_worker_lgbm_triage=p_ft.in_worker_lgbm_triage,
        )

    slots = DecisionSlots(
        q0=RiskSeverityTier.LOW,
        q1=InlineAction.APPROVE,
        q2=TaxonomyCode.CLEAN_RETURNING,
        q3=StorageRouting.COLD_DISPUTE_ARCHIVE,
    )
    for path, cpu_off, q_hit in (
        (PipelinePath.QUARANTINE_CPU_BLOCK, True, False),
        (PipelinePath.LGBM_CPU_CLEAN, True, True),
        (PipelinePath.LGBM_CPU_CLEAN, False, False),
    ):
        with pytest.raises(ValidationError):
            ScoredDecisionEvent(
                event_id="e",
                timestamp_epoch_ms=1,
                device_id="d",
                path_taken=path,
                cpu_offloaded=cpu_off,
                quarantine_hit=q_hit,
                decision_slots=slots,
                latency_breakdown_ms=LatencyBreakdownMs(),
                canonical_payload=p_ft,
            )

    with pytest.raises(ValidationError):
        ZeroDayPolicy(policy_id="p1", rule_text="ab   ", created_at_epoch_ms=1, updated_at_epoch_ms=1)


def test_adv_models_trainer_and_dict_feature_extraction(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        generate_synthetic_dataset(n_samples=7)

    meta = train_lgbm_model(
        n_samples=2000,
        seed=17,
        num_boost_round=15,
        artifact_path=tmp_path / "m.txt",
        metadata_path=tmp_path / "m.meta.json",
    )
    assert meta["artifact_bytes"] < 50 * 1024 * 1024
    assert meta["val_roc_auc"] > 0.80
    assert (tmp_path / "m.meta.json").is_file()

    wire_dict = _payload(is_first=False, seen=4).to_wire_dict()
    wire_dict.pop("device_seen_count", None)
    wire_dict["dataflow_5m_window_permutations"].pop("cvv_failure_rate_5m", None)
    wire_dict["dataflow_5m_window_permutations"]["txns_count_5m"] = 4
    wire_dict["dataflow_5m_window_permutations"]["prior_cvv_failures_5m"] = 2
    wrong_buf = np.empty((20,), dtype=np.float64)
    vec = extract_feature_vector(wire_dict, out=wrong_buf)
    assert vec.shape == (1, 20) and vec.dtype == np.float32
    assert vec[0, 15] == pytest.approx(0.5)

    ieee_row = to_ieee_cis_row(wire_dict, is_fraud=None)
    assert "isFraud" not in ieee_row

    scorer = LGBMTriageScorer(tmp_path / "m.txt", warmup_calls=0)
    assert scorer.score_payload(wire_dict) == pytest.approx(
        scorer.predict_proba_vector(np.asarray(vec, dtype=np.float64))
    )
    for bad_arr in (np.zeros((20,), dtype=np.float32), np.zeros((2, 20), dtype=np.float32), np.zeros((1, 19), dtype=np.float32)):
        with pytest.raises(ValueError):
            scorer.predict_proba_vector(bad_arr)
    with pytest.raises(ValueError):
        scorer.predict_proba_batch(np.zeros((2, 19), dtype=np.float32))


def test_adv_session_window_helpers_peek_and_concurrency() -> None:
    with pytest.raises(ValueError):
        SessionWindowAggregator(window_ms=0)
    agg = SessionWindowAggregator()
    with pytest.raises(ValueError):
        agg.seed_device_history("d1", -1)

    agg.seed_device_history("d1", 5)
    agg.seed_device_history("d1", 2)
    assert agg.get_device_seen_count("d1") == 5
    assert agg.get_window_snapshot("d1") is None

    perms, prior = agg.peek_permutations(_ev(device_id="d_unseen"))
    assert prior == 0 and perms.txns_count_5m == 1
    assert agg.get_device_seen_count("d_unseen") == 0

    agg.ingest_and_build_permutations(_ev(device_id="d1", ts_ms=1000))
    assert agg.get_device_seen_count("d1") == 6
    assert agg.get_window_snapshot("d1") is not None
    _, prior_seen = agg.peek_permutations(_ev(device_id="d1", ts_ms=2000))
    assert prior_seen == 6 and agg.get_device_seen_count("d1") == 6

    assert format_geo_hop_label(NetworkPipe(ip_type=IpType.RESIDENTIAL_ISP, isp_name="A B", asn="AS1", city=None)) == "AS1/A_B"
    assert format_geo_hop_label(NetworkPipe(ip_type=IpType.RESIDENTIAL_ISP, isp_name="A B", asn="", city=None)) == "Unknown/A_B"
    assert format_sequence_token(WindowEventRecord(1000, "e", "EMAIL_CHANGE", "u", "414720", True, 0.0, "A/B"), None) == "EMAIL_CHANGE(u)"
    assert format_sequence_token(WindowEventRecord(1500, "e", "EMAIL_CHANGE", "u", "414720", True, 0.0, "A/B"), 1000) == "EMAIL_CHANGE(u)"

    errors: list[Exception] = []

    def worker(tid: int) -> None:
        try:
            for i in range(40):
                ev = _ev(event_id=f"e_{tid}_{i}", device_id="d_race", user_id=f"u_{tid}", ts_ms=10_000 + i * 100)
                if i % 3 == 0:
                    agg.peek_permutations(ev)
                else:
                    agg.ingest_and_build_permutations(ev)
        except Exception as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for f in [pool.submit(worker, t) for t in range(8)]:
            f.result()
    assert not errors
    agg.clear()
    assert agg.get_device_seen_count("d1") == 0


def test_adv_quarantine_store_ttl_propagation_and_concurrency() -> None:
    store = HotGraphQuarantineStore()
    with pytest.raises(ValueError):
        store.quarantine("   ")
    with pytest.raises(ValueError):
        store.watch("")
    assert store.is_watched("  ") is None

    store.record_link("dev_ring", "u_r1")
    store.record_link("dev_ring", "u_r2")
    store.quarantine("dev_ring", reason="ring", propagate_known_links=True, ttl_seconds=0.05)
    assert store.is_quarantined("dev_x", user_id="u_r1") is not None
    assert store.is_quarantined("dev_x", user_id="u_r2") is not None
    assert len(store.list_entries(status=StorageRouting.HOT_GRAPH_QUARANTINE)) == 3

    time.sleep(0.08)
    assert len(store.list_entries(include_expired=True)) == 3
    assert store.is_quarantined("dev_ring") is None
    assert store.list_entries(include_expired=False) == []

    store.watch("dev_w_ttl", ttl_seconds=0.05)
    assert store.is_watched("dev_w_ttl") is not None
    time.sleep(0.08)
    assert store.is_watched("dev_w_ttl") is None

    errors: list[Exception] = []

    def q_worker(tid: int) -> None:
        try:
            for i in range(30):
                did = f"dev_c_{i % 5}"
                if tid % 2 == 0:
                    store.quarantine(did, linked_user_ids=[f"u_{i % 3}"], ttl_seconds=0.5)
                else:
                    store.watch(did)
                    store.is_quarantined(did, user_id=f"u_{i % 3}")
                    store.list_entries()
        except Exception as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for f in [pool.submit(q_worker, t) for t in range(8)]:
            f.result()
    assert not errors


def test_adv_policy_engine_listeners_tiebreakers_limits_and_corrupt_sync(tmp_path: Path) -> None:
    sync = tmp_path / "sync.json"
    observed: list[int] = []
    pe = ZeroDayPolicyEngine(
        policy_sync_path=sync,
        on_policy_change=lambda s: (_ for _ in ()).throw(RuntimeError("listener boom")),
    )
    pe.register_listener(lambda s: observed.append(s["version"]))

    pe.add_policy("Block DIGITAL_GIFT_CARD over $100", policy_id="pol_a", severity=RiskSeverityTier.HIGH)
    p2 = pe.add_policy("Block DIGITAL_GIFT_CARD over $100", policy_id="pol_b", severity=RiskSeverityTier.CRITICAL)
    assert observed == [1, 2]
    res = pe.evaluate(_payload(category="DIGITAL_GIFT_CARD", amount_usd=150.0))
    assert res is not None and res.winning_policy.policy_id == p2.policy_id

    pe.add_policy("Block DIGITAL_GIFT_CARD over $500", policy_id="pol_a")
    assert len(pe.list_policies()) == 2
    assert pe.clear_policies(reset_version=False) == 2
    assert pe.version == 4

    assert pe.apply_remote_snapshot({"version": 2, "policies": []}) is False
    sync.write_text("{corrupt_json", encoding="utf-8")
    assert pe.maybe_refresh(force=True) is False

    assert pe.add_policy("Block between $100 and $200") is not None
    assert pe.add_policy("Block (amount_usd > 100) (category == RETAIL)") is not None
    for bad in (
        "Block " + "(" * 35 + "is_vip" + ")" * 35,
        "Block " + " AND ".join(["is_vip"] * 130),
        "Block when amount_usd in []",
        "Block when geo_asn#device_id_hops contains ''",
        "Block when is_vip == maybe",
        "Block when amount_usd > 100)",
    ):
        with pytest.raises(ValueError):
            compile_nl_rule(bad)


def test_adv_diffusion_engine_branches_watch_guard_and_vertex_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    assert analyze_fingerprint(DeviceFingerprint(claimed_os_browser="iOS 18", webgl_gpu_renderer="NVIDIA RTX", screen_resolution="1179x2556")) == (True, False)
    assert analyze_fingerprint(DeviceFingerprint(claimed_os_browser="Windows 11", webgl_gpu_renderer="Apple GPU", screen_resolution="1920x1080")) == (True, False)
    assert analyze_fingerprint(DeviceFingerprint(claimed_os_browser="Android 14", webgl_gpu_renderer="Mali", screen_resolution="640x480")) == (True, False)
    assert analyze_fingerprint(DeviceFingerprint(claimed_os_browser="macOS 15", webgl_gpu_renderer="llvmpipe", screen_resolution="1920x1080")) == (True, False)
    assert analyze_fingerprint(DeviceFingerprint(claimed_os_browser="macOS 15", webgl_gpu_renderer="Apple GPU", screen_resolution="1920x1080", fingerprint_consistency=FingerprintConsistency.INCONSISTENT)) == (False, True)
    assert analyze_network(NetworkPipe(ip_type=IpType.RESIDENTIAL_ISP, isp_name="AWS Cloud"))["is_datacenter"] is True

    backend = LocalDeterministicDiffusionBackend()
    r_tor = backend.unmask(_payload(is_first=True, seen=1, ip_type=IpType.TOR_EXIT), [])
    assert r_tor.slots.q1 == InlineAction.MANUAL_REVIEW and r_tor.slots.q3 == StorageRouting.HOT_GRAPH_WATCH

    r_tor_paste = backend.unmask(_payload(is_first=True, seen=1, ip_type=IpType.TOR_EXIT, paste=True), [])
    assert r_tor_paste.slots.q1 == InlineAction.BLOCK_AND_LOCK and r_tor_paste.slots.q3 == StorageRouting.HOT_GRAPH_QUARANTINE

    r_paste_gc = backend.unmask(_payload(seen=5, category="DIGITAL_GIFT_CARD", amount_usd=300.0, paste=True, form_fill_ms=1000, entropy=0.2, scroll_count=0, wpm=0.0), [])
    assert r_paste_gc.slots.q1 == InlineAction.MANUAL_REVIEW

    r_vpn_low = backend.unmask(_payload(seen=5, ip_type=IpType.VPN_TUNNEL, entropy=0.2), [])
    assert r_vpn_low.slots.q1 == InlineAction.STEP_UP_3DS_BIO

    r_vpn_ok = backend.unmask(_payload(seen=5, ip_type=IpType.VPN_TUNNEL, entropy=0.75), [])
    assert r_vpn_ok.slots.q1 == InlineAction.APPROVE and r_vpn_ok.slots.q2 == TaxonomyCode.CLEAN_RETURNING

    r_call_low = backend.unmask(_payload(seen=5, active_call=True, amount_usd=50.0, paste=False), [])
    assert r_call_low.slots.q0 == RiskSeverityTier.MEDIUM and r_call_low.slots.q2 == TaxonomyCode.COERCED_APP_SCAM

    base_pl = _payload(is_first=True, seen=1)
    q_slots = DecisionSlots(q0=RiskSeverityTier.CRITICAL, q1=InlineAction.BLOCK_AND_LOCK, q2=TaxonomyCode.ATO_PROXY_KILL_CHAIN, q3=StorageRouting.HOT_GRAPH_QUARANTINE)
    s_no_pol = ScoredDecisionEvent(event_id="e", timestamp_epoch_ms=1, device_id="d", path_taken=PipelinePath.DIFFUSION_GEMMA_SMART_PATH, cpu_offloaded=False, quarantine_hit=False, decision_slots=q_slots, latency_breakdown_ms=LatencyBreakdownMs(), canonical_payload=base_pl)
    assert apply_pre_checkout_watch_guard(s_no_pol, EventType.LOGIN_FAIL).decision_slots.q3 == StorageRouting.HOT_GRAPH_WATCH
    s_with_pol = s_no_pol.model_copy(update={"matched_policy_ids": ["pol_1"]})
    assert apply_pre_checkout_watch_guard(s_with_pol, EventType.LOGIN_FAIL).decision_slots.q3 == StorageRouting.HOT_GRAPH_QUARANTINE

    monkeypatch.setenv("VERTEX_PSC_BASE_URL", "https://10.0.0.5:8443")
    monkeypatch.setenv("VERTEX_AI_ACCESS_TOKEN", "tok_test_123")
    vb = VertexAIPSCvLLMBackend("projects/p/locations/us-central1/endpoints/e1")
    assert vb.endpoint_url == "https://10.0.0.5:8443/v1/projects/p/locations/us-central1/endpoints/e1:predict"
    assert vb._resolve_auth_headers()["Authorization"] == "Bearer tok_test_123"
    with pytest.raises(ValueError):
        VertexAIPSCvLLMBackend("")
    with pytest.raises(ValueError):
        VertexAIPSCvLLMBackend("projects/p/locations/us-central1/endpoints/e1", psc_base_url="ftp://bad")

    for handler in (
        lambda r: httpx.Response(503, text="err"),
        lambda r: httpx.Response(200, content=b"{bad"),
        lambda r: httpx.Response(200, json={"slots": {"q0": "NOPE", "q1": "A", "q2": "A", "q3": "A"}}),
    ):
        vb._client = httpx.Client(transport=httpx.MockTransport(handler))
        res = vb.unmask(base_pl, [])
        assert res.fallback_used is True


def test_adv_beam_pipeline_edge_cases(tmp_path: Path) -> None:
    assert cpp.normalize_beam_cli_args(["--use_public_ips", "false"]) == ["--no_use_public_ips"]
    assert cpp.normalize_beam_cli_args(["--use_public_ips", "true"]) == ["--use_public_ips"]
    assert cpp.normalize_beam_cli_args(["--use_public_ips=maybe"]) == ["--use_public_ips=maybe"]

    with pytest.raises(ValueError):
        cpp.run_pipeline(["--runner=DirectRunner"])

    dofn = cpp.ParseRawEventDoFn()
    assert list(dofn.process("   \n")) == []
    gt_ev = _ev(event_id="gt1")
    gt_ev.ground_truth_label = GroundTruthLabel(is_fraud=True)
    parsed = list(dofn.process(gt_ev.model_dump_json()))
    assert len(parsed) == 1 and "ground_truth_label" not in parsed[0].value[1]
    bad_schema_out = list(dofn.process('{"event_id": "x", "timestamp_epoch_ms": -1}'))
    assert len(bad_schema_out) == 1 and bad_schema_out[0].tag == cpp.ParseRawEventDoFn.DEAD_LETTER_TAG

    mh = cpp.LGBMModelHandler()
    assert list(mh.run_inference([], mh.load_model())) == []

    empty_rules = tmp_path / "empty_rules.json"
    empty_rules.write_text("   \n", encoding="utf-8")
    eng_r = ZeroDayPolicyEngine()
    cpp._load_rules_from_file(eng_r, str(empty_rules))
    assert eng_r.version == 0

    snap_rules = tmp_path / "snap_rules.json"
    pol_dict = ZeroDayPolicy(policy_id="p_snap", rule_text="Block DIGITAL_GIFT_CARD over $50", created_at_epoch_ms=1, updated_at_epoch_ms=1).model_dump(mode="json")
    snap_rules.write_text(json.dumps({"version": 0, "policies": [{"policy": pol_dict, "storage_routing": "HOT_GRAPH_QUARANTINE"}]}), encoding="utf-8")
    cpp._load_rules_from_file(eng_r, str(snap_rules))
    assert eng_r.version >= 1 and len(eng_r.list_policies()) == 1

    t0_sec = 1_762_848_000
    t0_ms = t0_sec * 1000
    e1 = _ev(event_id="gc_1", ts_ms=t0_ms, device_id="dev_gc").model_dump_json()
    e2 = _ev(event_id="gc_2", ts_ms=t0_ms + 350_000, device_id="dev_gc").model_dump_json()
    args, opts = cpp.build_pipeline_options(["--runner=DirectRunner", "--streaming_trigger_frequency=30", "--use_public_ips=false"])
    opts.view_as(StandardOptions).streaming = True
    rk = f"t5_gc_{time.time_ns()}"
    with cpp._RUNTIME_REGISTRY_LOCK:
        cpp._RUNTIME_QUARANTINE_STORES[rk] = HotGraphQuarantineStore()
        cpp._RUNTIME_POLICY_ENGINES[rk] = ZeroDayPolicyEngine()
    try:
        stream = (
            test_stream.TestStream()
            .add_elements([e1], event_timestamp=BeamTimestamp(seconds=t0_sec))
            .advance_watermark_to(BeamTimestamp(seconds=t0_sec + 305))
            .add_elements([e2], event_timestamp=BeamTimestamp(seconds=t0_sec + 350))
            .advance_watermark_to_infinity()
        )
        with beam.Pipeline(options=opts) as p:
            cpp._build_fraud_pipeline(
                p, raw_lines=(p | stream), args=args, run_key=rk, is_streaming=True,
                out_prefix=lambda n: str(tmp_path / n),
            )
    finally:
        with cpp._RUNTIME_REGISTRY_LOCK:
            cpp._RUNTIME_QUARANTINE_STORES.pop(rk, None)
            cpp._RUNTIME_POLICY_ENGINES.pop(rk, None)
    rows = {r["event_id"]: r for f in sorted(tmp_path.glob("decisions-*.jsonl")) for r in [json.loads(ln) for ln in f.read_text().splitlines() if ln.strip()]}
    assert rows["gc_2"]["canonical_payload"]["device_seen_count"] == 2
    assert rows["gc_2"]["canonical_payload"]["dataflow_5m_window_permutations"]["txns_count_5m"] == 1


def test_adv_bug1_beam_single_batch_same_device_quarantine_feedback(tmp_path: Path) -> None:
    t0 = 1_762_848_000_000
    bot = _ev(
        event_id="b1_bot", ts_ms=t0, device_id="dev_same_batch",
        amount_usd=120.0, category="ELECTRONICS",
        claimed_os_browser="iOS 18.1 / Safari Mobile",
        webgl_gpu_renderer="Google SwiftShader (Linux Server)",
        screen_resolution="800x600",
        fp_consistency=FingerprintConsistency.CONTRADICTION,
        ip_type=IpType.DATACENTER_ASN, isp_name="DigitalOcean", vpn_or_datacenter_asn=True,
        form_fill_duration_ms=110, mouse_movement_entropy=0.0,
    )
    clean_followup = _ev(event_id="b2_clean", ts_ms=t0 + 5000, device_id="dev_same_batch", amount_usd=45.0)
    inp = tmp_path / "same_batch.jsonl"
    inp.write_text(bot.model_dump_json() + "\n" + clean_followup.model_dump_json() + "\n", encoding="utf-8")
    out = tmp_path / "out_same_batch"
    cpp.run_pipeline(["--runner=DirectRunner", f"--input_file={inp}", f"--output_dir={out}"])
    rows = {r["event_id"]: r for r in [json.loads(ln) for ln in (out / "decisions.jsonl").read_text().splitlines() if ln.strip()]}
    assert rows["b1_bot"]["quarantine_hit"] is False
    assert rows["b1_bot"]["decision_slots"]["q3"] == StorageRouting.HOT_GRAPH_QUARANTINE.value
    assert rows["b2_clean"]["quarantine_hit"] is True
    assert rows["b2_clean"]["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value
    assert ScoredDecisionEvent.model_validate(rows["b2_clean"]).quarantine_hit is True


def test_adv_bug2_policy_engine_storage_keyword_with_conjunction() -> None:
    pe = ZeroDayPolicyEngine()
    pol1 = pe.add_policy("Block DIGITAL_GIFT_CARD over $100 and quarantine")
    assert pol1.action == InlineAction.BLOCK_AND_LOCK
    pol2 = pe.add_policy("Block and quarantine DIGITAL_GIFT_CARD over $100")
    assert pol2.action == InlineAction.BLOCK_AND_LOCK
    pol3 = pe.add_policy("Review RETAIL over $500 and watch")
    assert pol3.action == InlineAction.MANUAL_REVIEW
    assert pe.evaluate(_payload(category="DIGITAL_GIFT_CARD", amount_usd=150.0)) is not None
    assert pe.evaluate(_payload(category="RETAIL", amount_usd=600.0)) is not None


def test_adv_bug3_policy_engine_bool_in_operator() -> None:
    pe = ZeroDayPolicyEngine()
    pe.add_policy("Block when is_vip in [true]")
    assert pe.evaluate(_payload(is_vip=True)) is not None
    assert pe.evaluate(_payload(is_vip=False)) is None
    pe.clear_policies()
    pe.add_policy("Block when is_vip not in [true]")
    assert pe.evaluate(_payload(is_vip=False)) is not None
    assert pe.evaluate(_payload(is_vip=True)) is None


def test_adv_bug4_weak_zero_day_policy_must_not_downgrade_stealth_bot() -> None:
    eng = DiffusionGemmaEngine()
    eng.policy_engine.add_policy("Step up RETAIL over $50", action=InlineAction.STEP_UP_3DS_BIO)
    stealth = _ev(
        event_id="s_dg", device_id="dev_s_dg", amount_usd=120.0, category="RETAIL",
        claimed_os_browser="iOS 18.1 / Safari Mobile",
        webgl_gpu_renderer="Google SwiftShader (Linux Server)",
        screen_resolution="800x600",
        fp_consistency=FingerprintConsistency.CONTRADICTION,
        ip_type=IpType.DATACENTER_ASN, isp_name="DigitalOcean", vpn_or_datacenter_asn=True,
        form_fill_duration_ms=110, mouse_movement_entropy=0.0,
    )
    dec = eng.score_event(stealth)
    assert dec.decision_slots.q1 == InlineAction.BLOCK_AND_LOCK
    assert dec.decision_slots.q3 == StorageRouting.HOT_GRAPH_QUARANTINE

    # Explicit APPROVE override still rescues when configured intentionally
    eng2 = DiffusionGemmaEngine()
    eng2.policy_engine.add_policy("Approve RETAIL over $50", action=InlineAction.APPROVE)
    dec2 = eng2.score_event(stealth)
    assert dec2.decision_slots.q1 == InlineAction.APPROVE


def test_adv_bug5_vertex_http200_must_enforce_matched_zero_day_policy() -> None:
    vb = VertexAIPSCvLLMBackend("https://example.invalid/predict")
    vb._client = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"slots": {"q0": "A", "q1": "A", "q2": "C", "q3": "A"}})
        )
    )
    pe = ZeroDayPolicyEngine()
    pe.add_policy("Block DIGITAL_GIFT_CARD over $100", action=InlineAction.BLOCK_AND_LOCK)
    pl = _payload(is_first=True, seen=1, category="DIGITAL_GIFT_CARD", amount_usd=200.0)
    pm = pe.evaluate(pl)
    res = vb.unmask(pl, pe.list_policies(), pm)
    assert res.slots.q1 == InlineAction.BLOCK_AND_LOCK
    assert res.slots.q3 == StorageRouting.HOT_GRAPH_QUARANTINE


def test_adv_bug6_quarantine_store_returned_entry_must_not_mutate_internal_state() -> None:
    qs = HotGraphQuarantineStore()
    qs.quarantine("dev_immut", reason="bot")
    entry = qs.is_quarantined("dev_immut")
    assert entry is not None
    entry.status = StorageRouting.COLD_DISPUTE_ARCHIVE
    assert qs.is_quarantined("dev_immut") is not None

    qs.watch("dev_immut_w", reason="watch")
    w_entry = qs.is_watched("dev_immut_w")
    assert w_entry is not None
    w_entry.status = StorageRouting.COLD_DISPUTE_ARCHIVE
    assert qs.is_watched("dev_immut_w") is not None


def test_adv_bug7_schemas_reject_non_finite_inf_amount_and_roundtrip_json() -> None:
    with pytest.raises(ValidationError):
        _ev(amount_usd=float("inf"))
    with pytest.raises(ValidationError):
        _ev(amount_usd=float("nan"))


def test_adv_bug8_policy_clear_reset_version_desyncs_peer_engine(tmp_path: Path) -> None:
    sync = tmp_path / "sync_reset.json"
    e1 = ZeroDayPolicyEngine(policy_sync_path=sync)
    e2 = ZeroDayPolicyEngine(policy_sync_path=sync)
    e1.add_policy("Block DIGITAL_GIFT_CARD over $100")
    e2.maybe_refresh(force=True)
    assert len(e2.list_policies()) == 1
    e1.clear_policies(reset_version=True)
    e2.maybe_refresh(force=True)
    assert e2.list_policies() == []
    assert e2.version == 0


def test_adv_bug6b_quarantine_and_watch_return_deep_copies() -> None:
    qs = HotGraphQuarantineStore()
    q_ret = qs.quarantine("dev_mut_q", reason="bot", linked_user_ids=["u_link_1"])
    q_ret.status = StorageRouting.COLD_DISPUTE_ARCHIVE
    q_ret.linked_entities.append("attacker_tamper")
    stored_q = qs.is_quarantined("dev_mut_q")
    assert stored_q is not None
    assert stored_q.status == StorageRouting.HOT_GRAPH_QUARANTINE
    assert "attacker_tamper" not in stored_q.linked_entities

    w_ret = qs.watch("dev_mut_w", reason="watch", linked_entities=["ent_w"])
    w_ret.status = StorageRouting.HOT_GRAPH_QUARANTINE
    w_ret.linked_entities.append("attacker_tamper_w")
    assert qs.is_quarantined("dev_mut_w") is None
    stored_w = qs.is_watched("dev_mut_w")
    assert stored_w is not None
    assert stored_w.status == StorageRouting.HOT_GRAPH_WATCH
    assert "attacker_tamper_w" not in stored_w.linked_entities


def test_adv_bug2b_policy_engine_modifier_before_action_and_trailing_period() -> None:
    pe = ZeroDayPolicyEngine()
    p1 = pe.add_policy("Quarantine and block DIGITAL_GIFT_CARD over $100")
    p2 = pe.add_policy("Mark as critical and block DIGITAL_GIFT_CARD over $100")
    p3 = pe.add_policy("Block DIGITAL_GIFT_CARD over $100 and quarantine.")
    p4 = pe.add_policy("Block when isp_name contains quarantine")
    p5 = pe.add_policy("Block when isp_name contains quarantine.")

    assert p1.action == InlineAction.BLOCK_AND_LOCK and p1.severity == RiskSeverityTier.CRITICAL
    assert p2.action == InlineAction.BLOCK_AND_LOCK and p2.severity == RiskSeverityTier.CRITICAL
    assert p3.action == InlineAction.BLOCK_AND_LOCK and p3.severity == RiskSeverityTier.CRITICAL

    gift_pl = _payload(category="DIGITAL_GIFT_CARD", amount_usd=150.0)
    res = pe.evaluate(gift_pl)
    assert res is not None
    assert {p.policy_id for p in res.matched_policies} >= {p1.policy_id, p2.policy_id, p3.policy_id}

    pe.clear_policies()
    pe.add_policy("Block when isp_name contains quarantine")
    pe.add_policy("Block when isp_name contains quarantine.")
    assert pe.evaluate(_payload(isp_name="quarantine-isp")) is not None
    assert pe.evaluate(_payload(isp_name="Comcast")) is None


def test_adv_bug7b_remaining_schema_models_reject_inf_and_nan() -> None:
    for field_name in (
        "window_read_ms",
        "quarantine_lookup_ms",
        "lgbm_cpu_ms",
        "psc_hop_ms",
        "diffusion_unmask_ms",
        "total_ms",
    ):
        for bad_val in (float("inf"), float("-inf"), float("nan")):
            with pytest.raises(ValidationError):
                LatencyBreakdownMs(**{field_name: bad_val})

    for bad_val in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValidationError):
            ZeroDayPolicy(
                policy_id="pol_inf",
                rule_text="Block DIGITAL_GIFT_CARD over $100",
                created_at_epoch_ms=1,
                updated_at_epoch_ms=1,
                propagation_ttl_ms=bad_val,
            )
        with pytest.raises(ValidationError):
            KpiMetric(
                kpi_id=1,
                key="cpu_fast_path_latency_ms",
                name="CPU Latency",
                pillar="Latency",
                target_description="p99 <= 2.5ms",
                value=bad_val,
            )
        with pytest.raises(ValidationError):
            KpiMetric(
                kpi_id=1,
                key="cpu_fast_path_latency_ms",
                name="CPU Latency",
                pillar="Latency",
                target_description="p99 <= 2.5ms",
                secondary_value=bad_val,
            )
        for fin_field in (
            "gpu_cost_saved_usd",
            "gpu_saved_pct",
            "vip_revenue_rescued_usd",
            "fraud_blocked_usd",
            "cold_routed_pct",
        ):
            with pytest.raises(ValidationError):
                FinOpsSummary(**{fin_field: bad_val})


def test_adv_beam_bounded_batch_out_of_order_bot_chronological_sort(tmp_path: Path) -> None:
    t0 = 1_762_848_000_000
    bot_events = [
        _ev(
            event_id=f"beam_bot_{idx}",
            ts_ms=t0 + 10_000 + idx * 1000,
            device_id="dev_beam_bot_ooo",
            event_type=EventType.CVV_FAIL if idx < 7 else EventType.CHECKOUT,
            user_id=f"u_bot_{idx % 3}",
            account_age_days=2,
            amount_usd=210.0,
            category="DIGITAL_GIFT_CARD",
            card_bin=f"{4 + (idx % 3)}14720",
            cvv_match=False,
            ip_type=IpType.DATACENTER_ASN,
            isp_name="DigitalOcean",
            vpn_or_datacenter_asn=True,
            city=f"City{idx % 3}",
        )
        for idx in range(8)
    ]
    # Write reversed order (beam_bot_7 first, beam_bot_0 last) in input JSONL
    inp = tmp_path / "reversed_bot.jsonl"
    inp.write_text("\n".join(ev.model_dump_json() for ev in reversed(bot_events)) + "\n", encoding="utf-8")
    out = tmp_path / "out_reversed_bot"
    summary = cpp.run_pipeline(
        ["--runner=DirectRunner", f"--input_file={inp}", f"--output_dir={out}"]
    )
    assert summary["decisions_count"] == 8
    rows = {
        r["event_id"]: ScoredDecisionEvent.model_validate(r)
        for r in (json.loads(ln) for ln in (out / "decisions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    assert rows["beam_bot_7"].canonical_payload.device_seen_count == 8
    assert rows["beam_bot_7"].path_taken == PipelinePath.LGBM_CPU_BOT
    assert rows["beam_bot_7"].cpu_offloaded is True
    assert rows["beam_bot_7"].decision_slots.q1 == InlineAction.BLOCK_AND_LOCK


# ===========================================================================
# Part B: Generator, GCP Data Service, KPIs, API, UI & Deployment Suite
# ===========================================================================


def test_adv_ui_reset_clears_policies_and_version_when_post_reset_refresh_fails(
    tmp_path: Path,
) -> None:
    node = shutil.which("node")
    assert node is not None

    parser = _StructureParser()
    parser.feed(DIST_HTML.read_text(encoding="utf-8"))
    html_ids_path = tmp_path / "html_ids.json"
    html_ids_path.write_text(json.dumps(sorted(parser.ids)), encoding="utf-8")

    probe_js = tmp_path / "adv_reset_policies.js"
    probe_js.write_text(
        r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const appCode = fs.readFileSync(process.argv[2], "utf8");
const htmlIds = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));

class MockElement {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this._id = "";
    this.className = "";
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.style = {};
    this.attributes = {};
    this.children = [];
    this.listeners = {};
    this._textContent = "";
    this._ownerDoc = null;
  }
  set id(v) { this._id = String(v); if (this._ownerDoc && this._id) this._ownerDoc.byId.set(this._id, this); }
  get id() { return this._id; }
  set innerHTML(_v) { throw new Error("SECURITY VIOLATION: innerHTML"); }
  set outerHTML(_v) { throw new Error("SECURITY VIOLATION: outerHTML"); }
  insertAdjacentHTML() { throw new Error("SECURITY VIOLATION: insertAdjacentHTML"); }
  set textContent(v) { this._textContent = v == null ? "" : String(v); this.children = []; }
  get textContent() { return this.children.length ? this._textContent + this.children.map((c) => c.textContent).join("") : this._textContent; }
  setAttribute(k, v) { this.attributes[k] = String(v); if (k === "id" && this._ownerDoc) this.id = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attributes, k) ? this.attributes[k] : null; }
  appendChild(n) { this.children.push(n); return n; }
  replaceChildren(...nodes) { this._textContent = ""; this.children = []; nodes.forEach((n) => this.appendChild(n)); }
  addEventListener(t, fn) { (this.listeners[t] = this.listeners[t] || []).push(fn); }
}

class MockDocument {
  constructor(ids) {
    this.readyState = "complete";
    this.byId = new Map();
    for (const id of ids) { const el = this.createElement("div"); el.id = id; }
  }
  createElement(t) { const el = new MockElement(t); el._ownerDoc = this; return el; }
  createTextNode(txt) { const el = new MockElement("#text"); el._textContent = String(txt); return el; }
  getElementById(id) { return this.byId.get(id) || null; }
  addEventListener() {}
}

function jsonResp(payload, status = 200) {
  return { ok: status >= 200 && status < 300, status, text: async () => JSON.stringify(payload) };
}

const doc = new MockDocument(htmlIds);
let failPoliciesGet = false;
const sandbox = {
  window: { location: { protocol: "http:" } },
  document: doc,
  setTimeout: () => 1,
  clearTimeout: () => {},
  Number, String, Boolean, Array, Object, Set, Map, Math, Date, JSON, Error, encodeURIComponent,
  fetch: async (url, opts = {}) => {
    if (url.endsWith("/api/reset") && opts.method === "POST") return jsonResp({ status: "reset" });
    if (url.endsWith("/api/policies")) {
      return failPoliciesGet
        ? jsonResp({ detail: "Policy store error" }, 500)
        : jsonResp({ policies: [], version: 0 });
    }
    if (url.endsWith("/health")) return jsonResp({ status: "ok", mode: "local", model_id: "DiffusionGemma", policy_version: 0 });
    if (url.endsWith("/api/stream/status")) return jsonResp({ running: false, eps: 20 });
    if (url.includes("/api/telemetry/recent")) return jsonResp({ items: [] });
    if (url.endsWith("/api/kpis")) return jsonResp({ kpis: {}, finops: {}, total_events: 0, cpu_events: 0, gpu_events: 0, quarantine_hits: 0 });
    if (url.endsWith("/api/quarantine")) return jsonResp({ entries: [] });
    return jsonResp({});
  },
};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(appCode, sandbox);

(async () => {
  const cc = sandbox.window.__fraudCommandCenter;
  cc.state.policies = [{ policy_id: "pol_stale", rule_text: "Block stale", action: "BLOCK_AND_LOCK", severity: "HIGH", propagation_ttl_ms: 0.5, version: 3 }];
  cc.state.policyVersion = 3;
  cc.renderAll();

  failPoliciesGet = true;
  await cc.resetAll();

  assert.strictEqual(cc.state.policies.length, 0);
  assert.strictEqual(JSON.stringify(cc.state.policies), "[]");
  assert.strictEqual(cc.state.policyVersion, 0);
  assert.strictEqual(doc.getElementById("policy-version-badge").textContent, "v0");
  assert.ok(!doc.getElementById("active-policies-list").textContent.includes("pol_stale"));
  console.log("RESET_POLICIES_OK");
})().catch((e) => { console.error(e); process.exit(1); });
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [node, str(probe_js), str(SRC_JS), str(html_ids_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_adv_gcp_data_service_bigquery_row_errors_raise_when_strict() -> None:
    bq = MagicMock()
    bq.insert_rows_json.return_value = [{"index": 0, "errors": [{"reason": "invalid"}]}]
    svc = GCPDataService(
        project_id="p",
        bigquery_dataset="ds",
        bigquery_table="tbl",
        bigquery_client=bq,
        raise_on_cloud_error=True,
    )
    raw = RawBehaviorEvent.model_validate(_make_raw_dict())
    with pytest.raises(RuntimeError, match="BigQuery"):
        svc.write_cold_archive(_make_scored_event(raw))


def test_adv_load_gen_multi_block_monotonicity_and_custom_tag() -> None:
    gen = BehavioralStreamGenerator(seed=42, stream_tag="custom")
    events = [gen.next_event() for _ in range(1000)]
    assert len(events) == 1000
    assert events[0]["event_id"].startswith("evt_custom_42_")
    timestamps = [e["timestamp_epoch_ms"] for e in events]
    assert all(timestamps[i] >= timestamps[i - 1] for i in range(1, len(timestamps)))

    engine = DiffusionGemmaEngine()
    tracker = KpiTracker()
    for ev in events:
        raw = RawBehaviorEvent.model_validate(ev)
        tracker.record(raw, engine.score_event(raw))
    snap = tracker.snapshot()
    assert 80.0 <= (snap.kpis["cpu_offload_ratio_pct"].value or 0.0) <= 85.0
    assert 88.0 <= (snap.kpis["hot_graph_memory_efficiency_pct"].value or 0.0) <= 92.0


def test_adv_load_gen_boundaries_and_scenario_flags() -> None:
    gen = BehavioralStreamGenerator(seed=9)
    assert gen.generate_batch(0) == []
    with pytest.raises(ValueError):
        gen.generate_batch(-5)

    evs = build_scenario_events(1, include_followup=True, followup_only=True, base_ts_ms=5_000_000)
    assert len(evs) == 1
    assert evs[0]["timestamp_epoch_ms"] == 5_000_000 + 178_000

    s4 = build_scenario_events(4, base_ts_ms=2_000_000)
    assert s4[0]["timestamp_epoch_ms"] == 2_000_000


def test_adv_load_gen_cli_http_endpoint_batch_and_paced(
    t5_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    posted: list[Any] = []

    class _SyncClientWrapper:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _SyncClientWrapper:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        def post(self, url: str, json: Any = None) -> Any:
            posted.append((url, json))
            path = "/" + url.split("://", 1)[1].split("/", 1)[1]
            return t5_client.post(path, json=json)

    monkeypatch.setattr(httpx, "Client", _SyncClientWrapper)

    assert load_gen_main(["--count", "4", "--seed", "7", "--endpoint", "http://local/api/events/ingest", "--eps", "0"]) == 0
    assert len(posted) == 1 and isinstance(posted[0][1], list) and len(posted[0][1]) == 4

    posted.clear()
    assert load_gen_main(["--scenario", "1", "--followup", "--endpoint", "http://local/api/events/ingest", "--eps", "200"]) == 0
    assert len(posted) == 6 and all(isinstance(p[1], dict) for p in posted)
    assert t5_client.get("/api/kpis").json()["total_events"] == 10


def test_adv_gcp_service_pubsub_pull_ack_and_error_fallback() -> None:
    sub = MagicMock()
    sub.subscription_path.return_value = "projects/p/subscriptions/s"
    raw1 = _make_raw_dict(event_id="evt_ps_1")
    msg1 = types.SimpleNamespace(ack_id="ack-1", message=types.SimpleNamespace(data=json.dumps(raw1).encode("utf-8")))
    sub.pull.return_value = types.SimpleNamespace(received_messages=[msg1])

    svc = GCPDataService(project_id="p", pubsub_subscription="s", pubsub_subscriber=sub, enable_gcp=True)
    pulled = svc.pull_events(max_messages=5)
    assert len(pulled) == 1 and pulled[0]["event_id"] == "evt_ps_1"
    sub.acknowledge.assert_called_once_with(request={"subscription": "projects/p/subscriptions/s", "ack_ids": ["ack-1"]})

    svc.publish_event(RawBehaviorEvent.model_validate(_make_raw_dict(event_id="evt_local_fb")))
    sub.pull.side_effect = RuntimeError("Pub/Sub unreachable")
    fb_pulled = svc.pull_events(max_messages=5)
    assert len(fb_pulled) == 1 and fb_pulled[0]["event_id"] == "evt_local_fb"

    svc_strict = GCPDataService(
        project_id="p", pubsub_subscription="s", pubsub_subscriber=sub, enable_gcp=True, raise_on_cloud_error=True
    )
    with pytest.raises(RuntimeError, match="Pub/Sub unreachable"):
        svc_strict.pull_events(max_messages=5)


def test_adv_gcp_service_raise_on_cloud_error_sinks_and_limits(tmp_path: Path) -> None:
    raw = RawBehaviorEvent.model_validate(_make_raw_dict())
    scored = _make_scored_event(raw)

    bt = MagicMock()
    bt.direct_row.return_value.commit.side_effect = RuntimeError("BT fail")
    with pytest.raises(RuntimeError, match="BT fail"):
        GCPDataService(bigtable_table=bt, raise_on_cloud_error=True).write_hot_quarantine({"device_id": "d1"})

    gcs = MagicMock()
    gcs.bucket.return_value.blob.return_value.upload_from_string.side_effect = RuntimeError("GCS fail")
    with pytest.raises(RuntimeError, match="GCS fail"):
        GCPDataService(gcs_bucket="bkt", gcs_client=gcs, raise_on_cloud_error=True).write_cold_archive(scored)

    pub = MagicMock()
    pub.topic_path.return_value = "projects/p/topics/t"
    pub.publish.side_effect = RuntimeError("Pub fail")
    with pytest.raises(RuntimeError, match="Pub fail"):
        GCPDataService(project_id="p", pubsub_topic="t", pubsub_publisher=pub, raise_on_cloud_error=True).publish_event(raw)

    bad_dir = tmp_path / "is_a_dir"
    bad_dir.mkdir()
    with pytest.raises(OSError):
        LocalGcpDataService(cold_archive_jsonl_path=bad_dir, raise_on_cloud_error=True).write_cold_archive(scored)

    svc_buf = LocalGcpDataService(max_cold_archive_records=2, max_pubsub_queue_size=2)
    for i in range(4):
        r = RawBehaviorEvent.model_validate(_make_raw_dict(event_id=f"e_{i}"))
        svc_buf.write_cold_archive(_make_scored_event(r))
        svc_buf.publish_event(r)
    assert svc_buf.cold_archive_count() == 2
    assert [x["event_id"] for x in svc_buf.list_cold_archive()] == ["e_2", "e_3"]
    assert svc_buf.list_cold_archive(limit=0) == []
    assert svc_buf.list_cold_archive(limit=-1) == []
    assert svc_buf.pull_events(max_messages=0) == []
    assert svc_buf.pull_events(max_messages=-5) == []
    assert [x["event_id"] for x in svc_buf.pull_events(max_messages=10)] == ["e_2", "e_3"]
    svc_buf.clear()
    with pytest.raises(TypeError):
        svc_buf.write_cold_archive("invalid_type")  # type: ignore[arg-type]


def test_adv_gcp_service_env_flag_activation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GCP_DATA_MODE", "gcp")
    svc1 = GCPDataService()
    assert svc1.gcp_enabled is True and svc1.get_status()["mode"] == "gcp"

    monkeypatch.delenv("GCP_DATA_MODE", raising=False)
    monkeypatch.setenv("ENABLE_GCP_CLIENTS", "true")
    assert GCPDataService().gcp_enabled is True


def test_adv_kpi_tracker_boundaries_and_concurrency() -> None:
    tracker = KpiTracker(max_latency_samples=5)
    with pytest.raises(TypeError):
        tracker.record(RawBehaviorEvent.model_validate(_make_raw_dict()))  # type: ignore[arg-type]

    tracker.record_policy_ttl(-1.0)
    tracker.record_policy_ttl(float("nan"))
    assert tracker.snapshot().kpis["zero_day_policy_ttl"].value is None

    tracker.record_policy_ttl(5000.0)
    assert tracker.snapshot().kpis["zero_day_policy_ttl"].passing is False
    tracker.record_policy_ttl(4999.9)
    assert tracker.snapshot().kpis["zero_day_policy_ttl"].passing is True

    r_zero = RawBehaviorEvent.model_validate(_make_raw_dict(event_id="e0", device_id="d0", amount_usd=0.0, is_fraud=True))
    s_zero = _make_scored_event(r_zero, q1=InlineAction.BLOCK_AND_LOCK, q2=TaxonomyCode.ATO_PROXY_KILL_CHAIN, q3=StorageRouting.HOT_GRAPH_QUARANTINE, total_ms=5.0)
    s_zero = s_zero.model_copy(update={"latency_breakdown_ms": s_zero.latency_breakdown_ms.model_copy(update={"total_ms": float("nan")})})
    tracker.record(r_zero, s_zero)
    assert tracker.snapshot().kpis["fraud_detection_rate_pct"].value == 100.0

    r_vip = RawBehaviorEvent.model_validate(_make_raw_dict(event_id="ev_vip_nogt", device_id="dv_nogt", amount_usd=200.0))
    s_vip = _make_scored_event(r_vip, q1=InlineAction.APPROVE, q2=TaxonomyCode.CLEAN_VIP_BURST, p_fraud=0.80, total_ms=8.0, is_first_time=False)
    tracker.record(s_vip)
    assert tracker.snapshot().finops.vip_revenue_rescued_usd == 200.0
    assert tracker.snapshot().kpis["vip_rescue_rate_pct"].value == 100.0

    for i in range(15):
        r = RawBehaviorEvent.model_validate(_make_raw_dict(event_id=f"ew_{i}", device_id=f"dw_{i}"))
        tracker.record(r, _make_scored_event(r, path_taken=PipelinePath.LGBM_CPU_CLEAN, total_ms=0.5))
    snap = tracker.snapshot()
    assert snap.total_events == 17
    assert snap.kpis["blended_pipeline_sla_ms"].sample_count == 5

    errors: list[BaseException] = []

    def _worker(tid: int) -> None:
        try:
            for j in range(30):
                r = RawBehaviorEvent.model_validate(_make_raw_dict(event_id=f"ec_{tid}_{j}", device_id=f"dc_{tid}_{j}"))
                tracker.record(r, _make_scored_event(r, path_taken=PipelinePath.LGBM_CPU_CLEAN, total_ms=0.4))
                if j % 5 == 0:
                    json.dumps(tracker.snapshot().model_dump(mode="json"), allow_nan=False)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert not errors


def test_adv_api_edges_validation_and_health_toggle(
    t5_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    r_empty = t5_client.post("/api/events/ingest", json=[])
    assert r_empty.status_code == 200 and r_empty.json() == []
    assert t5_client.get("/api/kpis").json()["total_events"] == 0

    assert t5_client.get("/api/telemetry/recent?limit=0").status_code == 422
    assert t5_client.get("/api/telemetry/recent?limit=501").status_code == 422
    assert t5_client.get("/api/telemetry/recent?limit=500").status_code == 200

    assert t5_client.post("/api/stream/start").json()["eps"] == 20.0
    t5_client.post("/api/stream/stop")
    for bad_body in ('{"eps": Infinity}', '{"eps": NaN}', '{"eps": null}'):
        assert t5_client.post("/api/stream/start", content=bad_body, headers={"Content-Type": "application/json"}).status_code == 422

    nan_ent = json.dumps(_make_raw_dict()).replace('"mouse_movement_entropy": 0.82', '"mouse_movement_entropy": NaN')
    assert t5_client.post("/api/events/ingest", content=nan_ent, headers={"Content-Type": "application/json"}).status_code == 422

    assert t5_client.post("/api/policies", json={"rule_text": "  ab  "}).status_code == 422
    assert t5_client.post("/api/policies", json={"rule_text": "Block " + ("x" * 2005)}).status_code == 422

    r_norm = t5_client.post(
        "/api/policies",
        json={"rule_text": "Block amount_usd > 999", "action": "  step_up_3ds_bio ", "severity": " critical ", "storage_routing": " hot_graph_watch "},
    )
    assert r_norm.status_code == 201
    assert r_norm.json()["policy"]["action"] == "STEP_UP_3DS_BIO"
    assert r_norm.json()["policy"]["severity"] == "CRITICAL"

    monkeypatch.setenv("DIFFUSION_GEMMA_ENDPOINT", "https://10.0.0.5:8443/predict")
    assert t5_client.get("/health").json()["mode"] == "vertex_ai_psc"
    monkeypatch.delenv("DIFFUSION_GEMMA_ENDPOINT", raising=False)
    assert t5_client.get("/health").json()["mode"] == "local_zero_cost"

    monkeypatch.setattr(LocalGcpDataService, "write_hot_quarantine", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Mirror down")))
    assert t5_client.post("/api/scenarios/2/trigger").status_code == 200


def test_adv_api_all_4_ui_policy_presets_enforced(t5_client: TestClient) -> None:
    presets = [
        (
            "Block all DIGITAL_GIFT_CARD transactions over $150 from DATACENTER_ASN or RESIDENTIAL_ISP_ROTATING_PROXY",
            "",
            _make_raw_dict(event_id="evt_p1_m", device_id="dev_p1_m", category="DIGITAL_GIFT_CARD", amount_usd=200.0, ip_type="DATACENTER_ASN"),
            "BLOCK_AND_LOCK",
        ),
        (
            "Step up transactions with active_call_detected and paste_detected_on_cc",
            "STEP_UP_3DS_BIO",
            _make_raw_dict(event_id="evt_p2_m", device_id="dev_p2_m", paste_cc=True, active_call=True),
            "STEP_UP_3DS_BIO",
        ),
        (
            "Block first-time devices with form_fill_duration_ms < 250 and mouse_movement_entropy == 0",
            "BLOCK_AND_LOCK",
            _make_raw_dict(event_id="evt_p3_m", device_id="dev_p3_m", form_fill_ms=150, entropy=0.0),
            "BLOCK_AND_LOCK",
        ),
        (
            "Manual review ELECTRONICS over $500 from TOR_EXIT or VPN_TUNNEL",
            "MANUAL_REVIEW",
            _make_raw_dict(event_id="evt_p4_m", device_id="dev_p4_m", category="ELECTRONICS", amount_usd=650.0, ip_type="TOR_EXIT"),
            "MANUAL_REVIEW",
        ),
    ]
    for rule_text, action, ev, expected_q1 in presets:
        t5_client.post("/api/reset")
        p_resp = t5_client.post("/api/policies", json={"rule_text": rule_text, "action": action})
        assert p_resp.status_code == 201
        pid = p_resp.json()["policy"]["policy_id"]
        dec = t5_client.post("/api/events/ingest", json=ev).json()
        assert pid in dec["matched_policy_ids"]
        assert dec["decision_slots"]["q1"] == expected_q1


def test_adv_api_scenario1_followup_cold_vs_warm_and_stream_dynamic_eps(t5_client: TestClient) -> None:
    r_cold = t5_client.post("/api/scenarios/1/trigger?followup=true")
    assert r_cold.status_code == 200 and r_cold.json()["events_processed"] == 6
    assert r_cold.json()["decisions"][-1]["quarantine_hit"] is True

    r_warm = t5_client.post("/api/scenarios/1/trigger?followup=true")
    assert r_warm.status_code == 200 and r_warm.json()["events_processed"] == 1
    assert r_warm.json()["decisions"][0]["quarantine_hit"] is True

    assert t5_client.post("/api/stream/start", json={"eps": 10.0}).json()["eps"] == 10.0
    assert t5_client.post("/api/stream/start", json={"eps": 40.0}).json()["eps"] == 40.0
    t5_client.post("/api/stream/stop")


def test_adv_api_unhandled_500_sanitization_and_stream_worker_exception_resilience(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as client:
        client.post("/api/stream/stop")
        client.post("/api/reset")
        monkeypatch.setattr(
            app.state.service,
            "get_kpis",
            lambda: (_ for _ in ()).throw(RuntimeError("Traceback /usr/local/secret/boom")),
        )
        r_500 = client.get("/api/kpis")
        assert r_500.status_code == 500
        assert r_500.json() == {"detail": "Internal server error"}
        assert "/usr/local/" not in r_500.text and "Traceback" not in r_500.text

    app2 = create_app()
    with TestClient(app2) as client2:
        svc2 = app2.state.service
        orig_next = svc2.next_stream_event_dict
        calls = 0

        def _flaky_next() -> dict[str, Any]:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("Transient stream generator hiccup")
            return orig_next()

        monkeypatch.setattr(svc2, "next_stream_event_dict", _flaky_next)
        client2.post("/api/stream/start", json={"eps": 50.0})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if client2.get("/api/kpis").json()["total_events"] >= 2:
                break
            time.sleep(0.03)
        assert client2.get("/api/stream/status").json()["running"] is True
        assert client2.get("/api/kpis").json()["total_events"] >= 2
        client2.post("/api/stream/stop")


def test_adv_ui_comparison_branches_aliases_warn_and_clamping(tmp_path: Path) -> None:
    node = shutil.which("node")
    assert node is not None

    parser = _StructureParser()
    parser.feed(DIST_HTML.read_text(encoding="utf-8"))
    html_ids_path = tmp_path / "html_ids.json"
    html_ids_path.write_text(json.dumps(sorted(parser.ids)), encoding="utf-8")

    probe_js = tmp_path / "adv_ui_branches.js"
    probe_js.write_text(
        r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const appCode = fs.readFileSync(process.argv[2], "utf8");
const htmlIds = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));

class MockElement {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this._id = "";
    this.className = "";
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.style = {};
    this.attributes = {};
    this.children = [];
    this.listeners = {};
    this._textContent = "";
    this._ownerDoc = null;
  }
  set id(v) { this._id = String(v); if (this._ownerDoc && this._id) this._ownerDoc.byId.set(this._id, this); }
  get id() { return this._id; }
  set innerHTML(_v) { throw new Error("SECURITY VIOLATION: innerHTML"); }
  set outerHTML(_v) { throw new Error("SECURITY VIOLATION: outerHTML"); }
  insertAdjacentHTML() { throw new Error("SECURITY VIOLATION: insertAdjacentHTML"); }
  set textContent(v) { this._textContent = v == null ? "" : String(v); this.children = []; }
  get textContent() { return this.children.length ? this._textContent + this.children.map((c) => c.textContent).join("") : this._textContent; }
  setAttribute(k, v) { this.attributes[k] = String(v); if (k === "id" && this._ownerDoc) this.id = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attributes, k) ? this.attributes[k] : null; }
  appendChild(n) { this.children.push(n); return n; }
  replaceChildren(...nodes) { this._textContent = ""; this.children = []; nodes.forEach((n) => this.appendChild(n)); }
  addEventListener(t, fn) { (this.listeners[t] = this.listeners[t] || []).push(fn); }
  async dispatch(t, evt = { preventDefault() {} }) { for (const fn of this.listeners[t] || []) await fn(evt); }
}

class MockDocument {
  constructor(ids) {
    this.readyState = "complete";
    this.byId = new Map();
    for (const id of ids) { const el = this.createElement("div"); el.id = id; }
  }
  createElement(t) { const el = new MockElement(t); el._ownerDoc = this; return el; }
  createTextNode(txt) { const el = new MockElement("#text"); el._textContent = String(txt); return el; }
  getElementById(id) { return this.byId.get(id) || null; }
  addEventListener() {}
}

function jsonResp(payload, status = 200) {
  return { ok: status >= 200 && status < 300, status, text: async () => JSON.stringify(payload) };
}

const doc = new MockDocument(htmlIds);
let customFetchHandler = null;
let fetchCalls = [];
let mockEps = 20;
let mockRunning = false;
const sandbox = {
  window: { location: { protocol: "http:" } },
  document: doc,
  setTimeout: () => 1,
  clearTimeout: () => {},
  Number, String, Boolean, Array, Object, Set, Map, Math, Date, JSON, Error, encodeURIComponent,
  fetch: async (url, opts = {}) => {
    fetchCalls.push({ url, method: opts.method || "GET", body: opts.body });
    if (customFetchHandler) {
      const r = await customFetchHandler(url, opts, jsonResp);
      if (r !== undefined) return r;
    }
    if (url.endsWith("/api/stream/start")) {
      mockEps = (opts.body ? JSON.parse(opts.body).eps : 20) ?? 20;
      mockRunning = true;
      return jsonResp({ running: mockRunning, eps: mockEps });
    }
    if (url.endsWith("/api/stream/status")) return jsonResp({ running: mockRunning, eps: mockEps });
    if (url.endsWith("/health")) return jsonResp({ status: "ok", mode: "local", model_id: "DiffusionGemma", policy_version: 0 });
    if (url.includes("/api/telemetry/recent")) return jsonResp({ items: [] });
    if (url.endsWith("/api/kpis")) return jsonResp({ kpis: {}, finops: {}, total_events: 0, cpu_events: 0, gpu_events: 0, quarantine_hits: 0 });
    if (url.endsWith("/api/policies")) return jsonResp({ policies: [], version: 0 });
    if (url.endsWith("/api/quarantine")) return jsonResp({ entries: [] });
    return jsonResp({});
  },
};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(appCode, sandbox);

(async () => {
  const cc = sandbox.window.__fraudCommandCenter;

  assert.ok(cc.classifyComparisonOutcome({
    cpu_offloaded: true, quarantine_hit: false,
    decision_slots: { q1: "APPROVE" },
    canonical_payload: { in_worker_lgbm_triage: { p_fraud_score: 0.02 } }
  }).naiveActionText.includes("Routine Returning Clean"));

  assert.ok(cc.classifyComparisonOutcome({
    cpu_offloaded: true, quarantine_hit: false,
    decision_slots: { q1: "BLOCK_AND_LOCK" },
    canonical_payload: { in_worker_lgbm_triage: { p_fraud_score: 0.98 } }
  }).naiveActionText.includes("Obvious Bot"));

  assert.ok(cc.classifyComparisonOutcome({
    cpu_offloaded: false, quarantine_hit: false,
    decision_slots: { q1: "APPROVE" },
    canonical_payload: { in_worker_lgbm_triage: { p_fraud_score: 0.35 } }
  }).badgeText.includes("Frictionless Smart-Path APPROVE"));

  assert.ok(cc.classifyComparisonOutcome({
    cpu_offloaded: false, quarantine_hit: false,
    decision_slots: { q1: "BLOCK_AND_LOCK" },
    canonical_payload: { in_worker_lgbm_triage: { p_fraud_score: 0.80 } }
  }).badgeText.includes("Smart-Path Escalation"));

  cc.state.recentEvents = [{
    event_id: "evt_alias_1",
    device_id: "dev_alias_1",
    path_taken: "DIFFUSION_GEMMA_SMART_PATH",
    cpu_offloaded: false,
    quarantine_hit: false,
    decision_slots: { q0: "HIGH", q1: "STEP_UP_3DS_BIO", q2: "COERCED_APP_SCAM", q3: "HOT_GRAPH_WATCH" },
    latency_breakdown_ms: { window_read_ms: 1.0, quarantine_lookup_ms: 0.5, lgbm_cpu_ms: 0.5, psc_hop_ms: 2.0, diffusion_unmask_ms: 19.0, total_ms: 23.0 },
    canonical_payload: {
      is_first_time_device: true,
      device_seen_count: 1,
      user_context: { user_id: "u1", account_age_days: 10, is_vip: false },
      transaction: { amount_usd: 500, category: "DIGITAL_GIFT_CARD", card_bin: "414720", cvv_match: true },
      dataflow_5m_window_permutations: {
        device_id_user_id_distinct_count: 2,
        card_bin_device_id_distinct_count: 3,
        txns_count_5m: 3,
        prior_cvv_failures_5m: 2,
        cvv_failure_rate_5m: 0.6667,
        geo_asn_device_id_hops: ["Miami/Comcast", "Dallas/ATT"],
        session_kill_chain_sequence: "LOGIN_FAIL -> EMAIL_CHANGE -> CHECKOUT($500)"
      },
      cold_start_telemetry: {
        device_fingerprint: { claimed_os_browser: "Mac", webgl_gpu_renderer: "M3", screen_resolution: "2560x1600", fingerprint_consistency: "INCONSISTENT" },
        network_pipe: { ip_type: "VPN_TUNNEL", isp_name: "Mullvad", asn: "AS9009", vpn_or_datacenter_asn: true, tcp_rtt_contradiction: true, city: "Zurich" },
        behavioral_biometrics: { form_fill_duration_ms: 8000, mouse_movement_entropy: 0.5, scroll_count: 3, typing_cadence_wpm: 40, cc_input_method: "COPY_PASTE_DETECTED", paste_detected_on_cc: true, active_voice_call: true }
      },
      in_worker_lgbm_triage: { p_fraud_score: 0.41, routing_reason: "COERCION" }
    }
  }];
  cc.state.selectedEventId = "evt_alias_1";
  cc.renderAll();
  const permTxt = doc.getElementById("inspector-permutations-pane").textContent;
  assert.ok(permTxt.includes("MULTI-HOP PROXY"));
  assert.ok(permTxt.includes("COPY_PASTE_DETECTED"));
  assert.ok(permTxt.includes("ACTIVE CALL"));
  assert.ok(permTxt.includes("EMAIL_CHANGE"));
  assert.ok(doc.getElementById("comparison-latency-split").textContent.includes("SLA BREACH"));

  assert.strictEqual(cc.computeKpiStatus({ value: 1.3, secondary_value: 1.8, passing: true, sample_count: 10 }, cc.KPI_CATALOG[0]).label, "WARN");
  assert.strictEqual(cc.computeKpiStatus({ value: 4.0, unit: "s", passing: true, sample_count: 1 }, cc.KPI_CATALOG[3]).label, "WARN");
  assert.strictEqual(cc.formatKpi4Value({ value: 4.0, unit: "s", sample_count: 1 }), "4.000 s");

  const callsBefore = fetchCalls.length;
  doc.getElementById("policy-rule-input").value = "x".repeat(2001);
  await cc.handlePolicySubmit({ preventDefault() {} });
  assert.strictEqual(fetchCalls.length, callsBefore);
  assert.ok(doc.getElementById("policy-error-banner").textContent.includes("2000"));

  const chips = doc.getElementById("policy-presets").children;
  assert.strictEqual(chips.length, 4);
  await chips[1].dispatch("click");
  assert.strictEqual(doc.getElementById("policy-action-select").value, "STEP_UP_3DS_BIO");

  cc.state.connectionError = null;
  customFetchHandler = async (url, opts) => {
    if (url.endsWith("/api/policies") && opts.method === "POST") {
      return jsonResp({ detail: [{ loc: ["body", "rule_text"], msg: "invalid syntax" }] }, 422);
    }
    return undefined;
  };
  doc.getElementById("policy-rule-input").value = "Block bad stuff";
  await cc.handlePolicySubmit({ preventDefault() {} });
  assert.strictEqual(cc.state.connectionError, null);
  assert.ok(doc.getElementById("policy-error-banner").textContent.includes("body.rule_text: invalid syntax"));
  customFetchHandler = null;

  doc.getElementById("stream-eps-input").value = "999";
  await cc.startStream();
  assert.strictEqual(cc.state.streamEps, 100);
  doc.getElementById("stream-eps-input").value = "0";
  await cc.startStream();
  assert.strictEqual(cc.state.streamEps, 1);
  doc.getElementById("stream-eps-input").value = "notanumber";
  await cc.startStream();
  assert.strictEqual(cc.state.streamEps, 20);
  console.log("UI_BRANCHES_OK");
})().catch((e) => { console.error(e); process.exit(1); });
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [node, str(probe_js), str(SRC_JS), str(html_ids_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_adv_infra_metadata_and_cleanup_multi_flags(tmp_path: Path) -> None:
    meta = json.loads(METADATA_JSON.read_text(encoding="utf-8"))
    params = {p["name"]: p for p in meta["parameters"]}

    sub_rx = re.compile(params["subnetwork"]["regexes"][0])
    assert sub_rx.fullmatch("regions/us-central1/subnetworks/my-subnet")
    assert sub_rx.fullmatch("https://www.googleapis.com/compute/v1/projects/my-proj/regions/us-central1/subnetworks/my-sub")
    assert sub_rx.fullmatch("regions/europe-west1/subnetworks/my-subnet") is None

    ps_rx = re.compile(params["input_subscription"]["regexes"][0])
    assert ps_rx.fullmatch("projects/my-proj-1/subscriptions/fraud-sub")
    assert ps_rx.fullmatch("projects/BAD_PROJ/subscriptions/fraud-sub") is None
    assert ps_rx.fullmatch("fraud-sub") is None

    lgbm_rx = re.compile(params["lgbm_model_path"]["regexes"][0])
    assert lgbm_rx.fullmatch("/template/models/artifacts/lgbm_fraud_triage.txt")
    assert lgbm_rx.fullmatch("gs://bucket/lgbm.txt")
    assert lgbm_rx.fullmatch("/etc/passwd") is None

    stub_dir, calls_log = _create_stub_bin_dir(
        tmp_path,
        mock_job_ids=["2026-11-11_01_00_00-111", "2026-11-11_01_00_00-222"],
        mock_endpoint_ids=["ep-1"],
    )
    gcloud_path = stub_dir / "gcloud"
    gcloud_path.write_text(
        gcloud_path.read_text(encoding="utf-8").replace('echo "dm_001"', 'echo "dm_001;dm_002"'),
        encoding="utf-8",
    )
    proc = _run_script(
        CLEANUP_SH,
        stub_dir,
        env_overrides={"PROJECT_ID": "test-fraud-proj", "DRY_RUN": "false"},
        args=[
            "--cleanup-gpu-endpoint",
            "--cleanup-psc-apis",
            "--delete-bucket",
            "--keep-bigtable-instance",
            "--keep-bq-dataset",
            "--job-prefix=custom-job",
            "--service-name=custom-svc",
        ],
    )
    assert proc.returncode == 0, proc.stderr
    calls = calls_log.read_text(encoding="utf-8")
    assert "dataflow jobs cancel 2026-11-11_01_00_00-111" in calls
    assert "dataflow jobs cancel 2026-11-11_01_00_00-222" in calls
    assert "run services delete custom-svc" in calls
    assert "ai endpoints undeploy-model ep-1 --deployed-model-id=dm_001" in calls
    assert "ai endpoints undeploy-model ep-1 --deployed-model-id=dm_002" in calls
    assert "compute forwarding-rules delete frauddetectpscapisfr" in calls
    assert "storage buckets delete gs://test-fraud-proj-fraud-detection-us-central1" in calls
    assert "bigtable instances delete" not in calls
    assert "bq rm -r -f -d" not in calls


def test_adv_deploy_sh_cloudbuild_trap_and_missing_vertex_model_id(tmp_path: Path) -> None:
    stub_dir, _ = _create_stub_bin_dir(tmp_path)
    gcloud_path = stub_dir / "gcloud"
    gcloud_path.write_text(
        gcloud_path.read_text(encoding="utf-8").replace(
            "exit 0\n",
            'if [[ "$1 $2" == "builds submit" ]]; then echo "build failed" >&2; exit 1; fi\nexit 0\n',
        ),
        encoding="utf-8",
    )

    before_yaml = set(Path("/tmp").glob("cloudbuild-flex-*.yaml"))
    proc_fail = _run_script(
        DEPLOY_SH,
        stub_dir,
        env_overrides={"PROJECT_ID": "test-fraud-proj", "DRY_RUN": "false", "BUILD_MODE": "cloudbuild"},
    )
    after_yaml = set(Path("/tmp").glob("cloudbuild-flex-*.yaml"))
    assert proc_fail.returncode != 0
    assert before_yaml == after_yaml

    proc_missing_model = _run_script(
        DEPLOY_SH,
        stub_dir,
        env_overrides={
            "PROJECT_ID": "test-fraud-proj",
            "DRY_RUN": "false",
            "VERTEX_ENDPOINT_ID": "projects/p/locations/us-central1/endpoints/999",
            "VERTEX_MODEL_ID": "",
        },
        args=["--deploy-gpu-endpoint"],
    )
    assert proc_missing_model.returncode != 0
    assert "VERTEX_MODEL_ID" in proc_missing_model.stderr
