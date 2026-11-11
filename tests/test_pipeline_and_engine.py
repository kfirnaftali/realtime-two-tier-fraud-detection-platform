"""Unit and Beam integration tests for Milestone M2:
SessionWindowAggregator, HotGraphQuarantineStore, ZeroDayPolicyEngine,
DiffusionGemmaEngine, and cart_promo_pipeline.py.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.diffusion_gemma_engine import (
    DEFAULT_DIFFUSION_MODEL_ID,
    DIFFUSION_MAX_STEPS,
    DiffusionGemmaEngine,
    LocalDeterministicDiffusionBackend,
    VertexAIPSCvLLMBackend,
    classify_triage_route,
)
from backend.policy_engine import ZeroDayPolicyEngine
from backend.quarantine_store import HotGraphQuarantineStore
from backend.session_window import (
    WINDOW_DURATION_MS,
    SessionWindowAggregator,
    WindowEventRecord,
    compute_window_permutations,
)
from cart_promo_pipeline import (
    build_pipeline_options,
    normalize_beam_cli_args,
    run_pipeline,
)
from fraud_platform.schemas import (
    BehavioralBiometrics,
    CanonicalFraudPayload,
    ColdStartTelemetry,
    DecisionSlots,
    DeviceFingerprint,
    EventType,
    FingerprintConsistency,
    InlineAction,
    IpType,
    LGBMTriage,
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
)


def _raw_event(
    *,
    event_id: str = "evt_m2_001",
    ts_ms: int = 1_762_848_000_000,
    device_id: str = "dev_m2_001",
    event_type: EventType = EventType.CHECKOUT,
    user_id: str = "user_m2_001",
    account_age_days: int = 500,
    is_vip: bool = False,
    amount_usd: float = 75.0,
    category: str = "RETAIL",
    card_bin: str = "414720",
    cvv_match: bool = True,
    claimed_os_browser: str = "macOS 15 / Safari 18",
    webgl_gpu_renderer: str = "ANGLE (Apple M3)",
    screen_resolution: str = "1920x1080",
    fingerprint_consistency: FingerprintConsistency = FingerprintConsistency.CONSISTENT,
    ip_type: IpType = IpType.RESIDENTIAL_ISP,
    isp_name: str = "Comcast Residential",
    asn: str = "AS7922",
    vpn_or_datacenter_asn: bool = False,
    tcp_rtt_contradiction: bool = False,
    city: str | None = "Chicago",
    form_fill_duration_ms: int = 7500,
    mouse_movement_entropy: float = 0.78,
    scroll_count: int = 5,
    typing_cadence_wpm: float = 55.0,
    cc_field_input_method: str = "TYPED_NATURAL",
    paste_detected_on_cc: bool = False,
    active_call_detected: bool = False,
) -> RawBehaviorEvent:
    return RawBehaviorEvent(
        event_id=event_id,
        timestamp_epoch_ms=ts_ms,
        device_id=device_id,
        event_type=event_type,
        user_context=UserContext(
            user_id=user_id,
            account_age_days=account_age_days,
            is_vip=is_vip,
        ),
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
                fingerprint_consistency=fingerprint_consistency,
            ),
            network_pipe=NetworkPipe(
                ip_type=ip_type,
                isp_name=isp_name,
                asn=asn,
                vpn_or_datacenter_asn=vpn_or_datacenter_asn,
                tcp_rtt_contradiction=tcp_rtt_contradiction,
                city=city,
            ),
            behavioral_biometrics=BehavioralBiometrics(
                form_fill_duration_ms=form_fill_duration_ms,
                mouse_movement_entropy=mouse_movement_entropy,
                scroll_count=scroll_count,
                typing_cadence_wpm=typing_cadence_wpm,
                cc_field_input_method=cc_field_input_method,
                paste_detected_on_cc=paste_detected_on_cc,
                active_call_detected=active_call_detected,
            ),
        ),
    )


def _canonical_payload(
    *,
    device_seen_count: int = 5,
    p_fraud_score: float = 0.02,
    txns_count_5m: int = 1,
    distinct_users: int = 1,
    distinct_bins: int = 1,
    prior_cvv_failures_5m: int = 0,
    geo_hops: list[str] | None = None,
    fp_consistency: FingerprintConsistency = FingerprintConsistency.CONSISTENT,
    webgl: str = "ANGLE (Apple M3)",
    ip_type: IpType = IpType.RESIDENTIAL_ISP,
    tcp_rtt_contradiction: bool = False,
    form_fill_ms: int = 7500,
    entropy: float = 0.78,
    paste: bool = False,
    active_call: bool = False,
    amount_usd: float = 80.0,
    category: str = "RETAIL",
    is_vip: bool = False,
) -> CanonicalFraudPayload:
    return CanonicalFraudPayload(
        event_id="evt_canon_001",
        timestamp_epoch_ms=1_762_848_000_000,
        device_id="dev_canon_001",
        is_first_time_device=(device_seen_count == 1),
        device_seen_count=device_seen_count,
        user_context=UserContext(user_id="u_canon", account_age_days=400, is_vip=is_vip),
        transaction=TransactionContext(
            amount_usd=amount_usd,
            category=category,
            card_bin="414720",
            cvv_match=True,
        ),
        dataflow_5m_window_permutations=WindowPermutations(
            txns_count_5m=txns_count_5m,
            device_id_user_id_distinct_count=distinct_users,
            card_bin_device_id_distinct_count=distinct_bins,
            prior_cvv_failures_5m=prior_cvv_failures_5m,
            cvv_failure_rate_5m=min(1.0, prior_cvv_failures_5m / max(1, txns_count_5m)),
            geo_asn_device_id_hops=geo_hops or ["Chicago/Comcast_Residential"],
            session_event_sequence="LOGIN_OK(u_canon) -> CHECKOUT($80)",
        ),
        cold_start_telemetry=ColdStartTelemetry(
            device_fingerprint=DeviceFingerprint(
                claimed_os_browser="macOS 15 / Safari 18",
                webgl_gpu_renderer=webgl,
                screen_resolution="1920x1080",
                fingerprint_consistency=fp_consistency,
            ),
            network_pipe=NetworkPipe(
                ip_type=ip_type,
                isp_name="Comcast Residential",
                asn="AS7922",
                vpn_or_datacenter_asn=(ip_type == IpType.DATACENTER_ASN),
                tcp_rtt_contradiction=tcp_rtt_contradiction,
                city="Chicago",
            ),
            behavioral_biometrics=BehavioralBiometrics(
                form_fill_duration_ms=form_fill_ms,
                mouse_movement_entropy=entropy,
                scroll_count=4,
                typing_cadence_wpm=50.0,
                cc_field_input_method="COPY_PASTE_DETECTED" if paste else "TYPED_NATURAL",
                paste_detected_on_cc=paste,
                active_call_detected=active_call,
            ),
        ),
        in_worker_lgbm_triage=LGBMTriage(
            p_fraud_score=p_fraud_score,
            routing_reason="PROBE",
        ),
    )


# ---------------------------------------------------------------------------
# 1. 5-Minute Session Window Tests
# ---------------------------------------------------------------------------


def test_session_window_300s_eviction_and_lifetime_seen_separation() -> None:
    agg = SessionWindowAggregator()
    t0 = 1_762_848_000_000

    p1, seen1, read_ms1 = agg.ingest_and_build_permutations(_raw_event(event_id="e1", ts_ms=t0))
    assert p1.txns_count_5m == 1
    assert seen1 == 1
    assert read_ms1 > 0.0

    # Exactly 300,000 ms later -> inclusive 5m boundary, e1 remains in window
    p2, seen2, _ = agg.ingest_and_build_permutations(
        _raw_event(event_id="e2", ts_ms=t0 + WINDOW_DURATION_MS)
    )
    assert p2.txns_count_5m == 2
    assert seen2 == 2

    # 300,001 ms after t0 -> e1 (> 300,000 ms) is evicted, e2 stays
    p3, seen3, _ = agg.ingest_and_build_permutations(
        _raw_event(event_id="e3", ts_ms=t0 + WINDOW_DURATION_MS + 1)
    )
    assert p3.txns_count_5m == 2
    assert seen3 == 3

    # Far later (700,000 ms after last event) -> all prior evicted, lifetime seen_count == 4
    p4, seen4, _ = agg.ingest_and_build_permutations(
        _raw_event(event_id="e4", ts_ms=t0 + 1_000_000)
    )
    assert p4.txns_count_5m == 1
    assert seen4 == 4


def test_session_window_permutations_out_of_order_and_cvv_rate() -> None:
    agg = SessionWindowAggregator()
    t0 = 1_762_848_000_000

    # Out-of-order ingestion: t0 + 10s arrives before t0 + 5s
    agg.ingest_and_build_permutations(
        _raw_event(
            event_id="c1",
            ts_ms=t0,
            event_type=EventType.CVV_FAIL,
            card_bin="414720",
            cvv_match=False,
            city="Miami",
            isp_name="Comcast Residential",
        )
    )
    agg.ingest_and_build_permutations(
        _raw_event(
            event_id="c3",
            ts_ms=t0 + 10_000,
            event_type=EventType.CVV_FAIL,
            card_bin="453201",
            cvv_match=False,
            city="Miami",
            isp_name="Comcast Residential",
        )
    )
    agg.ingest_and_build_permutations(
        _raw_event(
            event_id="c2",
            ts_ms=t0 + 5_000,
            event_type=EventType.CVV_FAIL,
            card_bin="414720",
            cvv_match=False,
            city="Miami",
            isp_name="Comcast Residential",
        )
    )
    perms, seen, _ = agg.ingest_and_build_permutations(
        _raw_event(
            event_id="c4",
            ts_ms=t0 + 15_000,
            event_type=EventType.CHECKOUT,
            card_bin="453201",
            cvv_match=True,
            amount_usd=1.50,
            city="Miami",
            isp_name="Comcast Residential",
        )
    )

    assert seen == 4
    assert perms.txns_count_5m == 4
    assert perms.card_bin_device_id_distinct_count == 2
    assert perms.prior_cvv_failures_5m == 3
    assert perms.cvv_failure_rate_5m == pytest.approx(0.75)
    # Consecutive identical city/ISP deduplicated to 1 hop
    assert perms.geo_asn_device_id_hops == ["Miami/Comcast_Residential"]
    assert "CVV_FAIL(" in perms.session_event_sequence
    assert perms.session_event_sequence.endswith("CHECKOUT($1.50)")

    # Parity check with pure compute_window_permutations
    records = [
        WindowEventRecord(t0, "c1", "CVV_FAIL", "user_m2_001", "414720", False, 75.0, "Miami/Comcast_Residential", 1),
        WindowEventRecord(t0 + 10_000, "c3", "CVV_FAIL", "user_m2_001", "453201", False, 75.0, "Miami/Comcast_Residential", 2),
        WindowEventRecord(t0 + 5_000, "c2", "CVV_FAIL", "user_m2_001", "414720", False, 75.0, "Miami/Comcast_Residential", 3),
        WindowEventRecord(t0 + 15_000, "c4", "CHECKOUT", "user_m2_001", "453201", True, 1.50, "Miami/Comcast_Residential", 4),
    ]
    _, pure_perms = compute_window_permutations(records, anchor_ts_ms=t0 + 15_000)
    assert pure_perms == perms


# ---------------------------------------------------------------------------
# 2. Hot-Graph Quarantine Store Tests
# ---------------------------------------------------------------------------


def test_quarantine_store_watch_vs_quarantine_and_shared_bin_safety() -> None:
    store = HotGraphQuarantineStore()

    assert store.is_quarantined("") is None
    assert store.is_quarantined("unknown_dev") is None

    # Watch must NOT trigger hard Stage 0 quarantine block
    store.watch("dev_watch_1", reason="App scam watch", taxonomy=TaxonomyCode.COERCED_APP_SCAM)
    assert store.is_quarantined("dev_watch_1") is None
    assert store.is_watched("dev_watch_1") is not None

    # Quarantine device + linked user_id
    store.quarantine(
        "dev_bad_1",
        reason="ATO ring",
        taxonomy=TaxonomyCode.ATO_PROXY_KILL_CHAIN,
        linked_user_ids=["u_bad_1"],
        linked_entities=["acct_bad_9"],
    )
    assert store.is_quarantined("dev_bad_1") is not None
    assert store.is_quarantined("dev_other", user_id="u_bad_1") is not None
    assert store.is_quarantined("dev_other", linked_entities=["acct_bad_9"]) is not None

    # Shared 6-digit card_bin 414720 is NEVER globally quarantined automatically
    assert store.is_quarantined("dev_clean_1", card_bin="414720") is None

    # Deduplication on repeated quarantine writes
    store.quarantine("dev_bad_1", reason="ATO ring repeat")
    dev_entries = [e for e in store.list_entries() if e.entity_id == "dev_bad_1"]
    assert len(dev_entries) == 1

    # Watch must not downgrade active quarantine
    store.watch("dev_bad_1", reason="Downgrade attempt")
    assert store.is_quarantined("dev_bad_1") is not None

    store.clear()
    assert store.list_entries() == []


def test_quarantine_store_lookup_latency_under_0_8ms() -> None:
    store = HotGraphQuarantineStore()
    for i in range(10_000):
        store.quarantine(f"dev_bulk_{i:05d}", reason="bulk")

    lat_ms = np.empty(5000, dtype=np.float64)
    for i in range(5000):
        dev = f"dev_bulk_{i % 10000:05d}" if i % 5 == 0 else f"dev_clean_{i:05d}"
        t0 = time.perf_counter_ns()
        _ = store.is_quarantined(dev, user_id="u_probe")
        lat_ms[i] = (time.perf_counter_ns() - t0) / 1_000_000.0

    p99 = float(np.percentile(lat_ms, 99))
    assert p99 < 0.8, f"Quarantine lookup p99={p99:.4f} ms >= 0.8 ms"


# ---------------------------------------------------------------------------
# 3. Zero-Day NL Policy Engine Tests
# ---------------------------------------------------------------------------


def test_policy_engine_no_eval_exec_and_validation_safety() -> None:
    import ast

    src = Path("backend/policy_engine.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_calls = {"eval", "exec", "compile", "__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in forbidden_calls, f"Forbidden call: {node.func.id}"

    engine = ZeroDayPolicyEngine()
    p0 = engine.add_policy(
        "Block all DIGITAL_GIFT_CARD transactions over $150 from datacenter or rotating proxy IPs"
    )
    assert engine.version == 1

    # Invalid / gibberish / oversized rules must raise ValueError and leave state intact
    for bad in (
        "",
        "   ",
        "hello world",
        "unknown_field == 1",
        "amount_usd >",
        "(amount_usd > 10",
        "x" * 2001,
    ):
        with pytest.raises(ValueError):
            engine.add_policy(bad)

    assert engine.version == 1
    assert len(engine.list_policies()) == 1
    assert engine.list_policies()[0].policy_id == p0.policy_id
    assert engine.remove_policy("missing_policy_id") is False
    assert engine.version == 1


def test_policy_engine_nl_patterns_precedence_and_ttl(tmp_path: Path) -> None:
    sync_file = tmp_path / "policies_sync.json"
    writer_engine = ZeroDayPolicyEngine(policy_sync_path=sync_file)
    reader_engine = ZeroDayPolicyEngine(policy_sync_path=sync_file, poll_interval_s=0.05)

    # 1. Gift card + $150 + datacenter or rotating proxy
    pol1 = writer_engine.add_policy(
        "Block all DIGITAL_GIFT_CARD transactions over $150 from datacenter or rotating proxy IPs"
    )
    assert pol1.propagation_ttl_ms < 5000.0

    # Sync propagation to second engine instance < 5.0s
    assert reader_engine.maybe_refresh(force=True) is True
    assert reader_engine.version == writer_engine.version

    match_payload = _canonical_payload(
        amount_usd=200.0,
        category="DIGITAL_GIFT_CARD",
        ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY,
    )
    non_match_payload = _canonical_payload(
        amount_usd=200.0,
        category="RETAIL",
        ip_type=IpType.RESIDENTIAL_ISP,
    )
    res = reader_engine.evaluate(match_payload)
    assert res is not None and res.action == InlineAction.BLOCK_AND_LOCK
    assert reader_engine.evaluate(non_match_payload) is None

    # 2. Explicit action override + overlapping rule determinism (BLOCK_AND_LOCK > STEP_UP_3DS_BIO)
    pol_stepup = writer_engine.add_policy(
        "Block all DIGITAL_GIFT_CARD transactions over $100",
        action=InlineAction.STEP_UP_3DS_BIO,
    )
    assert pol_stepup.action == InlineAction.STEP_UP_3DS_BIO

    res_overlap = writer_engine.evaluate(match_payload)
    assert res_overlap is not None
    assert res_overlap.action == InlineAction.BLOCK_AND_LOCK
    assert len(res_overlap.matched_policy_ids) == 2

    # 3. Additional NL / explicit patterns: SwiftShader, AS14061, BIN, ms, %, #-keys, active_call, paste
    writer_engine.clear_policies()
    writer_engine.add_policy("Step up when active_call_detected == true")
    assert writer_engine.evaluate(_canonical_payload(active_call=True)).action == InlineAction.STEP_UP_3DS_BIO  # type: ignore[union-attr]

    writer_engine.clear_policies()
    writer_engine.add_policy("Manual review when paste_detected_on_cc and amount_usd >= $100")
    assert writer_engine.evaluate(_canonical_payload(paste=True, amount_usd=120.0)).action == InlineAction.MANUAL_REVIEW  # type: ignore[union-attr]

    writer_engine.clear_policies()
    writer_engine.add_policy("Block transactions from AS7922 and SwiftShader")
    assert writer_engine.evaluate(_canonical_payload(webgl="Google SwiftShader (Linux)")) is not None

    writer_engine.clear_policies()
    writer_engine.add_policy("Block BIN 414720 when cvv_failure_rate_5m > 50% and form_fill_duration_ms < 10s")
    assert writer_engine.evaluate(
        _canonical_payload(txns_count_5m=4, prior_cvv_failures_5m=3, form_fill_ms=2000)
    ) is not None

    writer_engine.clear_policies()
    writer_engine.add_policy("Block when device_id#user_id_distinct_count >= 2 and (category == RETAIL or category == ELECTRONICS)")
    assert writer_engine.evaluate(_canonical_payload(distinct_users=2, category="RETAIL")) is not None

    # Concurrent reader/writer thread safety
    writer_engine.clear_policies()
    writer_engine.add_policy("Block DIGITAL_GIFT_CARD over $150")
    errors: list[Exception] = []

    def reader_worker() -> None:
        try:
            for _ in range(100):
                _ = writer_engine.evaluate(match_payload)
        except Exception as exc:
            errors.append(exc)

    def writer_worker() -> None:
        try:
            for idx in range(10):
                p = writer_engine.add_policy(f"Hold RETAIL over ${500 + idx}")
                writer_engine.remove_policy(p.policy_id)
        except Exception as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(reader_worker) for _ in range(4)] + [
            pool.submit(writer_worker) for _ in range(2)
        ]
        for fut in futures:
            fut.result()
    assert not errors


# ---------------------------------------------------------------------------
# 4. Cascaded DiffusionGemmaEngine & Showcase Scenarios Tests
# ---------------------------------------------------------------------------


def test_engine_model_config_and_showcase_scenarios_1_to_5_plus_attempt_6() -> None:
    engine = DiffusionGemmaEngine()
    cfg = engine.get_model_config()
    assert cfg["model_id"] == DEFAULT_DIFFUSION_MODEL_ID
    assert cfg["diffusion_max_steps"] == DIFFUSION_MAX_STEPS == 1

    t0 = 1_762_848_000_000

    # --- Scenario 1: Low-and-Slow Residential-Proxy ATO Kill-Chain + Attempt #6 ---
    engine.session_window.seed_device_history("dev_99482_x", 10)
    s1_events = [
        _raw_event(
            event_id="s1_e1", ts_ms=t0, device_id="dev_99482_x",
            event_type=EventType.LOGIN_FAIL, user_id="user_104",
            ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY, city="Miami", isp_name="Comcast Residential",
        ),
        _raw_event(
            event_id="s1_e2", ts_ms=t0 + 40_000, device_id="dev_99482_x",
            event_type=EventType.LOGIN_OK, user_id="user_289",
            ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY, city="Dallas", isp_name="ATT Residential",
        ),
        _raw_event(
            event_id="s1_e3", ts_ms=t0 + 90_000, device_id="dev_99482_x",
            event_type=EventType.CVV_FAIL, user_id="user_289", card_bin="453201", cvv_match=False,
            ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY, city="Dallas", isp_name="ATT Residential",
        ),
        _raw_event(
            event_id="s1_e4", ts_ms=t0 + 150_000, device_id="dev_99482_x",
            event_type=EventType.EMAIL_CHANGE, user_id="user_771", account_age_days=1460, is_vip=True,
            ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY, city="Chicago", isp_name="Verizon Residential",
        ),
        _raw_event(
            event_id="s1_e5", ts_ms=t0 + 168_000, device_id="dev_99482_x",
            event_type=EventType.CHECKOUT, user_id="user_771", account_age_days=1460, is_vip=True,
            amount_usd=185.0, category="DIGITAL_GIFT_CARD", card_bin="414720",
            ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY, city="Chicago", isp_name="Verizon Residential",
            form_fill_duration_ms=1850, mouse_movement_entropy=0.21,
            cc_field_input_method="COPY_PASTE_DETECTED", paste_detected_on_cc=True,
        ),
    ]
    for ev in s1_events[:-1]:
        _ = engine.score_event(ev)
    d1 = engine.score_event(s1_events[-1])
    assert d1.path_taken == PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    assert d1.cpu_offloaded is False
    assert d1.decision_slots.q0 == RiskSeverityTier.CRITICAL
    assert d1.decision_slots.q1 == InlineAction.BLOCK_AND_LOCK
    assert d1.decision_slots.q2 == TaxonomyCode.ATO_PROXY_KILL_CHAIN
    assert d1.decision_slots.q3 == StorageRouting.HOT_GRAPH_QUARANTINE

    # Attempt #6 (10s later) blocked at Stage 0 on CPU with $0 GPU
    d1_attempt6 = engine.score_event(
        _raw_event(
            event_id="s1_e6", ts_ms=t0 + 178_000, device_id="dev_99482_x",
            user_id="user_771", amount_usd=12.0, category="RETAIL",
        )
    )
    assert d1_attempt6.quarantine_hit is True
    assert d1_attempt6.cpu_offloaded is True
    assert d1_attempt6.path_taken == PipelinePath.QUARANTINE_CPU_BLOCK
    assert d1_attempt6.decision_slots.q1 == InlineAction.BLOCK_AND_LOCK
    assert d1_attempt6.latency_breakdown_ms.lgbm_cpu_ms == 0.0
    assert d1_attempt6.latency_breakdown_ms.diffusion_unmask_ms == 0.0

    # --- Scenario 2: First-Timer Single-Shot Stealth Bot (velocity == 1) ---
    d2 = engine.score_event(
        _raw_event(
            event_id="s2_e1", ts_ms=t0, device_id="dev_new_8812a",
            user_id="user_new_bot", account_age_days=1,
            amount_usd=120.0, category="ELECTRONICS",
            claimed_os_browser="iOS 18.1 / Safari Mobile",
            webgl_gpu_renderer="Google SwiftShader (Linux Server)",
            screen_resolution="800x600",
            fingerprint_consistency=FingerprintConsistency.CONTRADICTION,
            ip_type=IpType.DATACENTER_ASN,
            isp_name="DigitalOcean",
            asn="AS14061",
            vpn_or_datacenter_asn=True,
            form_fill_duration_ms=110,
            mouse_movement_entropy=0.0,
            scroll_count=0,
            typing_cadence_wpm=0.0,
        )
    )
    assert d2.canonical_payload.is_first_time_device is True
    assert d2.path_taken == PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    assert d2.decision_slots.q0 == RiskSeverityTier.CRITICAL
    assert d2.decision_slots.q1 == InlineAction.BLOCK_AND_LOCK
    assert d2.decision_slots.q2 == TaxonomyCode.FIRST_TIMER_STEALTH_BOT
    assert d2.decision_slots.q3 == StorageRouting.HOT_GRAPH_QUARANTINE

    # --- Scenario 3: Card-Testing & BIN Enumeration Ring ---
    engine.session_window.seed_device_history("dev_bin_ring", 5)
    for i in range(3):
        engine.score_event(
            _raw_event(
                event_id=f"s3_e{i}", ts_ms=t0 + i * 5000, device_id="dev_bin_ring",
                event_type=EventType.CVV_FAIL, user_id="u_bin",
                amount_usd=1.25, category="MICRO_AUTH", card_bin="414720", cvv_match=False,
                paste_detected_on_cc=True, cc_field_input_method="COPY_PASTE_DETECTED",
            )
        )
    d3 = engine.score_event(
        _raw_event(
            event_id="s3_e3", ts_ms=t0 + 15_000, device_id="dev_bin_ring",
            event_type=EventType.CHECKOUT, user_id="u_bin",
            amount_usd=1.50, category="MICRO_AUTH", card_bin="414720", cvv_match=True,
            paste_detected_on_cc=True, cc_field_input_method="COPY_PASTE_DETECTED",
        )
    )
    assert d3.decision_slots.q0 == RiskSeverityTier.CRITICAL
    assert d3.decision_slots.q1 == InlineAction.BLOCK_AND_LOCK
    assert d3.decision_slots.q2 == TaxonomyCode.BIN_TESTING_RING
    assert d3.decision_slots.q3 == StorageRouting.HOT_GRAPH_QUARANTINE

    # --- Scenario 4: VIP Flash-Sale Shopper Rescue (shared BIN 414720 NOT poisoned!) ---
    engine.session_window.seed_device_history("dev_vip_01", 12)
    for i in range(3):
        engine.score_event(
            _raw_event(
                event_id=f"s4_e{i}", ts_ms=t0 + i * 25_000, device_id="dev_vip_01",
                user_id="user_vip_01", account_age_days=980, is_vip=True,
                amount_usd=160.0, category="RETAIL", card_bin="414720",
            )
        )
    d4 = engine.score_event(
        _raw_event(
            event_id="s4_e3", ts_ms=t0 + 90_000, device_id="dev_vip_01",
            user_id="user_vip_01", account_age_days=980, is_vip=True,
            amount_usd=160.0, category="RETAIL", card_bin="414720",
        )
    )
    assert d4.canonical_payload.in_worker_lgbm_triage.p_fraud_score > 0.65
    assert d4.path_taken == PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    assert d4.decision_slots.q0 == RiskSeverityTier.LOW
    assert d4.decision_slots.q1 == InlineAction.APPROVE
    assert d4.decision_slots.q2 == TaxonomyCode.CLEAN_VIP_BURST
    assert d4.decision_slots.q3 == StorageRouting.COLD_DISPUTE_ARCHIVE

    # --- Scenario 5: Legitimate First-Time Customer ---
    d5 = engine.score_event(
        _raw_event(
            event_id="s5_e1", ts_ms=t0, device_id="dev_clean_first_1",
            user_id="user_guest_1", account_age_days=0, is_vip=False,
            amount_usd=95.0, category="RETAIL", card_bin="414720",
            claimed_os_browser="iOS 18.1 / Safari Mobile",
            webgl_gpu_renderer="Apple GPU",
            screen_resolution="1179x2556",
            ip_type=IpType.MOBILE_5G,
            isp_name="Verizon 5G",
            form_fill_duration_ms=9400,
            mouse_movement_entropy=0.84,
        )
    )
    assert d5.canonical_payload.is_first_time_device is True
    assert d5.path_taken == PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    assert d5.decision_slots.q0 == RiskSeverityTier.LOW
    assert d5.decision_slots.q1 == InlineAction.APPROVE
    assert d5.decision_slots.q2 == TaxonomyCode.CLEAN_FIRST_TIMER
    assert d5.decision_slots.q3 == StorageRouting.COLD_DISPUTE_ARCHIVE


def test_engine_coerced_app_scam_enum_coverage_and_aliases() -> None:
    engine = DiffusionGemmaEngine()
    engine.session_window.seed_device_history("dev_elder_1", 15)

    # Returning RETAIL event scores < 0.05 on LightGBM, yet active_call_detected MUST escalate!
    coerced = _raw_event(
        event_id="app_scam_1",
        device_id="dev_elder_1",
        amount_usd=150.0,
        category="RETAIL",
        paste_detected_on_cc=True,
        cc_field_input_method="COPY_PASTE_DETECTED",
        active_call_detected=True,
        form_fill_duration_ms=45000,
        mouse_movement_entropy=0.35,
    )
    d_scam = engine.score_event(coerced)
    assert d_scam.canonical_payload.in_worker_lgbm_triage.p_fraud_score < 0.05
    assert d_scam.path_taken == PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    assert d_scam.decision_slots.q2 == TaxonomyCode.COERCED_APP_SCAM
    assert d_scam.decision_slots.q1 in {
        InlineAction.STEP_UP_3DS_BIO,
        InlineAction.MANUAL_REVIEW,
    }
    assert d_scam.decision_slots.q3 == StorageRouting.HOT_GRAPH_WATCH

    # Subsequent normal checkout (no active call, no paste) is NOT Stage-0 quarantined
    d_followup = engine.score_event(
        _raw_event(
            event_id="app_scam_followup",
            ts_ms=coerced.timestamp_epoch_ms + 30_000,
            device_id="dev_elder_1",
            amount_usd=45.0,
            category="RETAIL",
        )
    )
    assert d_followup.quarantine_hit is False
    assert d_followup.decision_slots.q1 == InlineAction.APPROVE
    assert d_followup.decision_slots.q2 == TaxonomyCode.CLEAN_RETURNING

    # Verify alias equivalence (active_voice_call, cc_input_method)
    alias_raw = RawBehaviorEvent.model_validate(
        {
            "event_id": "app_alias_1",
            "timestamp_epoch_ms": 1762848000000,
            "device_id": "dev_elder_alias",
            "user_context": {"user_id": "u_alias", "account_age_days": 500, "is_vip": False},
            "transaction": {"amount_usd": 400.0, "category": "RETAIL", "card_bin": "414720"},
            "cold_start_telemetry": {
                "device_fingerprint": {
                    "claimed_os_browser": "macOS 15",
                    "webgl_gpu_renderer": "ANGLE (Apple M3)",
                    "screen_resolution": "1920x1080",
                },
                "network_pipe": {"ip_type": "RESIDENTIAL_ISP", "isp_name": "Comcast"},
                "behavioral_biometrics": {
                    "form_fill_duration_ms": 45000,
                    "mouse_movement_entropy": 0.35,
                    "scroll_count": 3,
                    "typing_cadence_wpm": 35.0,
                    "cc_input_method": "COPY_PASTE_DETECTED",
                    "paste_detected_on_cc": True,
                    "active_voice_call": True,
                },
            },
        }
    )
    d_alias = engine.score_event(alias_raw)
    assert d_alias.decision_slots.q2 == TaxonomyCode.COERCED_APP_SCAM
    assert d_alias.decision_slots.q1 == InlineAction.MANUAL_REVIEW


def test_stage3_triage_precedence_and_exact_boundaries() -> None:
    pol_engine = ZeroDayPolicyEngine()
    pol_engine.add_policy("Block DIGITAL_GIFT_CARD over $500")

    # 1. Policy match beats routine clean (p=0.01)
    pm = pol_engine.evaluate(_canonical_payload(amount_usd=600.0, category="DIGITAL_GIFT_CARD", p_fraud_score=0.01))
    path, _ = classify_triage_route(_canonical_payload(amount_usd=600.0, category="DIGITAL_GIFT_CARD", p_fraud_score=0.01), pm)
    assert path == PipelinePath.DIFFUSION_GEMMA_SMART_PATH

    # 2. First-timer beats p_fraud < 0.05 AND p_fraud > 0.95
    assert classify_triage_route(_canonical_payload(device_seen_count=1, p_fraud_score=0.01))[0] == PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    assert classify_triage_route(_canonical_payload(device_seen_count=1, p_fraud_score=0.99))[0] == PipelinePath.DIFFUSION_GEMMA_SMART_PATH

    # 3. Obvious returning bot (seen > 1 and p > 0.95) beats velocity/BIN spike
    path_bot, _ = classify_triage_route(
        _canonical_payload(device_seen_count=4, p_fraud_score=0.9501, txns_count_5m=10, distinct_bins=4)
    )
    assert path_bot == PipelinePath.LGBM_CPU_BOT

    # Exact upper boundary: 0.95 -> Smart-Path, 0.9501 -> CPU Bot
    assert classify_triage_route(_canonical_payload(device_seen_count=4, p_fraud_score=0.95))[0] == PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    assert classify_triage_route(_canonical_payload(device_seen_count=4, p_fraud_score=0.9501))[0] == PipelinePath.LGBM_CPU_BOT

    # Exact lower boundary: 0.0499 -> CPU Clean, 0.05 -> Smart-Path
    assert classify_triage_route(_canonical_payload(device_seen_count=4, p_fraud_score=0.0499))[0] == PipelinePath.LGBM_CPU_CLEAN
    assert classify_triage_route(_canonical_payload(device_seen_count=4, p_fraud_score=0.05))[0] == PipelinePath.DIFFUSION_GEMMA_SMART_PATH

    # 4. Spike triggers (txns_count_5m == 3 vs 2, distinct_users == 2, prior_cvv == 2 vs 1, hops == 2)
    assert classify_triage_route(_canonical_payload(p_fraud_score=0.01, txns_count_5m=3))[0] == PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    assert classify_triage_route(_canonical_payload(p_fraud_score=0.01, distinct_users=2))[0] == PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    assert classify_triage_route(_canonical_payload(p_fraud_score=0.01, prior_cvv_failures_5m=2))[0] == PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    assert classify_triage_route(_canonical_payload(p_fraud_score=0.01, geo_hops=["A/B", "C/D"]))[0] == PipelinePath.DIFFUSION_GEMMA_SMART_PATH

    # Below-spike counts stay on CPU Clean
    assert classify_triage_route(
        _canonical_payload(p_fraud_score=0.01, txns_count_5m=2, distinct_users=1, distinct_bins=1, prior_cvv_failures_5m=1, geo_hops=["A/B"])
    )[0] == PipelinePath.LGBM_CPU_CLEAN

    # 5. Telemetry anomaly escalation (p < 0.05 with contradiction / paste / active_call / TOR / RTT)
    assert classify_triage_route(_canonical_payload(p_fraud_score=0.01, fp_consistency=FingerprintConsistency.CONTRADICTION))[0] == PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    assert classify_triage_route(_canonical_payload(p_fraud_score=0.01, paste=True))[0] == PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    assert classify_triage_route(_canonical_payload(p_fraud_score=0.01, active_call=True))[0] == PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    assert classify_triage_route(_canonical_payload(p_fraud_score=0.01, ip_type=IpType.TOR_EXIT))[0] == PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    assert classify_triage_route(_canonical_payload(p_fraud_score=0.01, tcp_rtt_contradiction=True))[0] == PipelinePath.DIFFUSION_GEMMA_SMART_PATH


def test_vertex_psc_unreachable_fallback_and_zero_day_policy_end_to_end() -> None:
    psc_backend = VertexAIPSCvLLMBackend(
        endpoint_url="http://127.0.0.1:1/unreachable",
        timeout_ms=10.0,
        fallback_backend=LocalDeterministicDiffusionBackend(),
    )
    engine = DiffusionGemmaEngine(diffusion_backend=psc_backend)
    engine.session_window.seed_device_history("dev_zd_1", 10)

    clean_gift = _raw_event(
        event_id="zd_clean_gift",
        device_id="dev_zd_1",
        amount_usd=200.0,
        category="DIGITAL_GIFT_CARD",
        ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY,
        city="Dallas",
    )
    # Without policy: proxy gift card still caught or baseline check on residential IP
    clean_retail = _raw_event(
        event_id="zd_clean_retail",
        device_id="dev_zd_2",
        amount_usd=180.0,
        category="DIGITAL_GIFT_CARD",
        ip_type=IpType.RESIDENTIAL_ISP,
    )
    engine.session_window.seed_device_history("dev_zd_2", 10)
    base_res = engine.score_event(clean_retail)
    assert base_res.decision_slots.q1 == InlineAction.APPROVE

    # Add zero-day policy targeting DIGITAL_GIFT_CARD > $150 -> immediately blocks via Smart-Path (with PSC fallback)
    pol = engine.policy_engine.add_policy("Block all DIGITAL_GIFT_CARD transactions over $150")
    assert pol.propagation_ttl_ms < 5000.0

    blocked_res = engine.score_event(
        _raw_event(
            event_id="zd_clean_retail_2",
            ts_ms=clean_retail.timestamp_epoch_ms + 5000,
            device_id="dev_zd_2",
            amount_usd=180.0,
            category="DIGITAL_GIFT_CARD",
            ip_type=IpType.RESIDENTIAL_ISP,
        )
    )
    assert blocked_res.path_taken == PipelinePath.DIFFUSION_GEMMA_SMART_PATH
    assert blocked_res.decision_slots.q1 == InlineAction.BLOCK_AND_LOCK
    assert blocked_res.decision_slots.q3 == StorageRouting.HOT_GRAPH_QUARANTINE
    assert pol.policy_id in blocked_res.matched_policy_ids

    # Delete policy -> Stage 0 quarantine STILL shields subsequent attempt from dev_zd_2!
    assert engine.policy_engine.remove_policy(pol.policy_id) is True
    repeat_res = engine.score_event(
        _raw_event(
            event_id="zd_clean_retail_3",
            ts_ms=clean_retail.timestamp_epoch_ms + 10_000,
            device_id="dev_zd_2",
            amount_usd=25.0,
            category="RETAIL",
        )
    )
    assert repeat_res.quarantine_hit is True
    assert repeat_res.decision_slots.q1 == InlineAction.BLOCK_AND_LOCK

    # Direct fallback check on unreachable PSC endpoint
    unmask = psc_backend.unmask(
        _canonical_payload(device_seen_count=1, p_fraud_score=0.35),
        [],
    )
    assert unmask.fallback_used is True
    assert unmask.slots.q1 in set(InlineAction)


def test_engine_latency_kpis_1000_events_and_sink_resilience() -> None:
    def failing_sink(_: ScoredDecisionEvent) -> None:
        raise RuntimeError("Simulated GCS cold archive transient error")

    engine = DiffusionGemmaEngine(cold_archive_sink=failing_sink)

    cpu_latencies: list[float] = []
    smart_latencies: list[float] = []
    blended_latencies: list[float] = []

    base_ts = 1_762_848_000_000
    for i in range(1000):
        dev_id = f"dev_kpi_{i:04d}"
        if i % 5 == 0:
            # Smart-path first-timer (clean or stealth)
            ev = _raw_event(
                event_id=f"kpi_{i}",
                ts_ms=base_ts + i * 100,
                device_id=dev_id,
                amount_usd=95.0,
                ip_type=IpType.MOBILE_5G,
                form_fill_duration_ms=9400,
                mouse_movement_entropy=0.82,
            )
        else:
            # Returning routine clean on CPU (~80% offload)
            engine.session_window.seed_device_history(dev_id, 8)
            ev = _raw_event(
                event_id=f"kpi_{i}",
                ts_ms=base_ts + i * 100,
                device_id=dev_id,
                amount_usd=65.0,
                category="RETAIL",
            )

        res = engine.score_event(ev)
        total = res.latency_breakdown_ms.total_ms
        blended_latencies.append(total)
        if res.cpu_offloaded:
            cpu_latencies.append(total)
        else:
            smart_ms = res.latency_breakdown_ms.psc_hop_ms + res.latency_breakdown_ms.diffusion_unmask_ms
            assert 0.0 < smart_ms <= 18.5
            smart_latencies.append(total)

    cpu_p50 = float(np.percentile(cpu_latencies, 50))
    cpu_p99 = float(np.percentile(cpu_latencies, 99))
    smart_p50 = float(np.percentile(smart_latencies, 50))
    smart_p99 = float(np.percentile(smart_latencies, 99))
    blend_p95 = float(np.percentile(blended_latencies, 95))
    blend_p99 = float(np.percentile(blended_latencies, 99))

    assert cpu_p50 <= 1.5, f"KPI #1 CPU p50={cpu_p50:.4f}ms > 1.5ms"
    assert cpu_p99 <= 2.5, f"KPI #1 CPU p99={cpu_p99:.4f}ms > 2.5ms"
    assert smart_p50 <= 13.0, f"KPI #2 Smart p50={smart_p50:.4f}ms > 13.0ms"
    assert smart_p99 <= 18.5, f"KPI #2 Smart p99={smart_p99:.4f}ms > 18.5ms"
    assert blend_p95 <= 6.0, f"KPI #3 Blended p95={blend_p95:.4f}ms > 6.0ms"
    assert blend_p99 < 20.0, f"KPI #3 Blended p99={blend_p99:.4f}ms >= 20.0ms"


# ---------------------------------------------------------------------------
# 5. Apache Beam Pipeline Tests (cart_promo_pipeline.py)
# ---------------------------------------------------------------------------


def test_beam_cli_arg_normalization_and_options() -> None:
    norm = normalize_beam_cli_args(
        [
            "--runner=DataflowRunner",
            "--region=us-central1",
            "--use_public_ips=false",
            "--subnetwork=regions/us-central1/subnetworks/default",
        ]
    )
    assert "--no_use_public_ips" in norm
    assert "--use_public_ips=false" not in norm

    args, opts = build_pipeline_options(
        [
            "--runner=DirectRunner",
            "--region=us-central1",
            "--use_public_ips=false",
            "--input_file=in.jsonl",
            "--output_dir=out",
        ]
    )
    assert args.region == "us-central1"
    assert args.use_public_ips is False


def test_beam_direct_runner_end_to_end_and_empty_file(tmp_path: Path) -> None:
    t0 = 1_762_848_000_000
    events = [
        # Scenario 2: First-timer stealth bot -> Smart-Path -> HOT_GRAPH_QUARANTINE
        _raw_event(
            event_id="beam_s2",
            ts_ms=t0,
            device_id="dev_beam_stealth",
            user_id="u_beam_bot",
            account_age_days=1,
            amount_usd=120.0,
            category="ELECTRONICS",
            claimed_os_browser="iOS 18.1 / Safari Mobile",
            webgl_gpu_renderer="Google SwiftShader (Linux Server)",
            screen_resolution="800x600",
            fingerprint_consistency=FingerprintConsistency.CONTRADICTION,
            ip_type=IpType.DATACENTER_ASN,
            isp_name="DigitalOcean",
            asn="AS14061",
            vpn_or_datacenter_asn=True,
            form_fill_duration_ms=110,
            mouse_movement_entropy=0.0,
            scroll_count=0,
            typing_cadence_wpm=0.0,
        ),
        # Scenario 5: Clean first-timer -> Smart-Path -> COLD_DISPUTE_ARCHIVE
        _raw_event(
            event_id="beam_s5",
            ts_ms=t0 + 1000,
            device_id="dev_beam_clean_first",
            user_id="u_beam_guest",
            account_age_days=0,
            amount_usd=95.0,
            category="RETAIL",
            claimed_os_browser="iOS 18.1 / Safari Mobile",
            webgl_gpu_renderer="Apple GPU",
            screen_resolution="1179x2556",
            ip_type=IpType.MOBILE_5G,
            isp_name="Verizon 5G",
            form_fill_duration_ms=9400,
            mouse_movement_entropy=0.84,
        ),
        # Returning clean (2 events on same device -> 2nd resolves on CPU fast-path)
        _raw_event(
            event_id="beam_ret_1",
            ts_ms=t0 + 2000,
            device_id="dev_beam_ret",
            user_id="u_beam_ret",
            amount_usd=50.0,
            category="RETAIL",
        ),
        _raw_event(
            event_id="beam_ret_2",
            ts_ms=t0 + 5000,
            device_id="dev_beam_ret",
            user_id="u_beam_ret",
            amount_usd=52.0,
            category="RETAIL",
        ),
        # Coerced APP scam -> Smart-Path -> HOT_GRAPH_WATCH sink
        _raw_event(
            event_id="beam_watch_1",
            ts_ms=t0 + 6000,
            device_id="dev_beam_watch",
            user_id="u_beam_watch",
            amount_usd=250.0,
            category="RETAIL",
            active_call_detected=True,
            paste_detected_on_cc=True,
            cc_field_input_method="COPY_PASTE_DETECTED",
            form_fill_duration_ms=18000,
            mouse_movement_entropy=0.35,
        ),
        # Returning obvious bot (8 rapid CVV_FAIL + datacenter + multi-BIN -> partition 1 LGBM_CPU_BOT)
        *[
            _raw_event(
                event_id=f"beam_bot_{idx}",
                ts_ms=t0 + 10_000 + idx * 1000,
                device_id="dev_beam_bot_ring",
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
        ],
    ]

    input_file = tmp_path / "events.jsonl"
    lines = [ev.model_dump_json() for ev in events]
    lines.append("{corrupted json line")
    input_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_beam"
    q_store = HotGraphQuarantineStore()
    summary = run_pipeline(
        [
            "--runner=DirectRunner",
            f"--input_file={input_file}",
            f"--output_dir={out_dir}",
            "--region=us-central1",
            "--use_public_ips=false",
        ],
        quarantine_store=q_store,
    )

    assert summary["decisions_count"] == 13
    assert summary["sinks_dir"] is None
    out_files = sorted(p.name for p in out_dir.rglob("*") if p.is_file())
    assert out_files == ["decisions.jsonl"]

    decisions_file = out_dir / "decisions.jsonl"
    raw_lines = [ln for ln in decisions_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(raw_lines) == 13
    for ln in raw_lines:
        raw_obj = json.loads(ln)
        perms_obj = raw_obj["canonical_payload"]["dataflow_5m_window_permutations"]
        assert "device_id#user_id_distinct_count" in perms_obj
        assert "card_bin#device_id_distinct_count" in perms_obj
        assert "geo_asn#device_id_hops" in perms_obj

    parsed_decisions = [ScoredDecisionEvent.model_validate_json(line) for line in raw_lines]
    by_id = {d.event_id: d for d in parsed_decisions}

    assert by_id["beam_s2"].decision_slots.q2 == TaxonomyCode.FIRST_TIMER_STEALTH_BOT
    assert by_id["beam_s2"].decision_slots.q3 == StorageRouting.HOT_GRAPH_QUARANTINE
    assert by_id["beam_s5"].decision_slots.q2 == TaxonomyCode.CLEAN_FIRST_TIMER
    assert by_id["beam_s5"].decision_slots.q3 == StorageRouting.COLD_DISPUTE_ARCHIVE
    assert by_id["beam_ret_2"].path_taken == PipelinePath.LGBM_CPU_CLEAN
    assert by_id["beam_ret_2"].cpu_offloaded is True
    assert by_id["beam_watch_1"].decision_slots.q2 == TaxonomyCode.COERCED_APP_SCAM
    assert by_id["beam_watch_1"].decision_slots.q3 == StorageRouting.HOT_GRAPH_WATCH
    assert by_id["beam_bot_7"].path_taken == PipelinePath.LGBM_CPU_BOT
    assert by_id["beam_bot_7"].cpu_offloaded is True
    assert by_id["beam_bot_7"].decision_slots.q1 == InlineAction.BLOCK_AND_LOCK

    # Store feedback updates even without --sinks_dir
    assert q_store.is_quarantined("dev_beam_stealth") is not None
    assert q_store.is_quarantined("dev_beam_bot_ring") is not None
    assert q_store.is_watched("dev_beam_watch") is not None

    # Dual-dir run with explicit --sinks_dir writes sinks outside --output_dir
    out_dir_dual = tmp_path / "out_beam_dual"
    sinks_dir = tmp_path / "sinks_beam_dual"
    q_store_dual = HotGraphQuarantineStore()
    summary_dual = run_pipeline(
        [
            "--runner=DirectRunner",
            f"--input_file={input_file}",
            f"--output_dir={out_dir_dual}",
            f"--sinks_dir={sinks_dir}",
            "--region=us-central1",
            "--use_public_ips=false",
        ],
        quarantine_store=q_store_dual,
    )
    assert summary_dual["decisions_count"] == 13
    assert summary_dual["sinks_dir"] == str(sinks_dir)
    assert sorted(p.name for p in out_dir_dual.rglob("*") if p.is_file()) == ["decisions.jsonl"]

    hq_file = sinks_dir / "hot_graph_quarantine.jsonl"
    hw_file = sinks_dir / "hot_graph_watch.jsonl"
    ca_file = sinks_dir / "cold_dispute_archive.jsonl"
    dl_file = sinks_dir / "dead_letter.jsonl"
    assert hq_file.exists() and hw_file.exists() and ca_file.exists() and dl_file.exists()
    dl_lines = [ln for ln in dl_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(dl_lines) == 1
    sink_total = sum(
        len([ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()])
        for f in (hq_file, hw_file, ca_file)
    )
    assert sink_total == 13

    # Empty 0-byte NDJSON file should exit cleanly with 0 decisions
    empty_in = tmp_path / "empty.jsonl"
    empty_in.write_text("", encoding="utf-8")
    empty_out = tmp_path / "out_empty"
    empty_summary = run_pipeline(
        [
            "--runner=DirectRunner",
            f"--input_file={empty_in}",
            f"--output_dir={empty_out}",
            "--region=us-central1",
            "--use_public_ips=false",
        ]
    )
    assert empty_summary["decisions_count"] == 0


def test_quarantine_entry_device_id_computed_field_and_dedup() -> None:
    store = HotGraphQuarantineStore()
    store.quarantine("dev_dup_1", reason="first", linked_user_ids=["u_linked_1"])
    store.quarantine("dev_dup_1", reason="second")

    entries = store.list_entries()
    matching_dev = [e for e in entries if getattr(e, "device_id", None) == "dev_dup_1"]
    assert len(matching_dev) == 1
    assert matching_dev[0].model_dump(mode="json")["device_id"] == "dev_dup_1"
    user_entries = [e for e in entries if e.entity_type == "user"]
    assert len(user_entries) == 1
    assert user_entries[0].device_id is None


def test_linked_user_quarantine_t1_f05_04_and_ato_victim_protection() -> None:
    # 1. Stealth bot quarantines linked user_id across devices (T1-F05-04)
    eng = DiffusionGemmaEngine()
    d1 = eng.score_event(
        _raw_event(
            event_id="f05_04_a",
            device_id="dev_f05_04_a",
            user_id="user_f05_04_ring",
            account_age_days=1,
            amount_usd=120.0,
            category="ELECTRONICS",
            claimed_os_browser="iOS 18.1 / Safari Mobile",
            webgl_gpu_renderer="Google SwiftShader (Linux Server)",
            screen_resolution="800x600",
            fingerprint_consistency=FingerprintConsistency.CONTRADICTION,
            ip_type=IpType.DATACENTER_ASN,
            isp_name="DigitalOcean",
            asn="AS14061",
            vpn_or_datacenter_asn=True,
            form_fill_duration_ms=110,
            mouse_movement_entropy=0.0,
            scroll_count=0,
            typing_cadence_wpm=0.0,
        )
    )
    assert d1.decision_slots.q2 == TaxonomyCode.FIRST_TIMER_STEALTH_BOT
    assert d1.decision_slots.q3 == StorageRouting.HOT_GRAPH_QUARANTINE

    d2 = eng.score_event(
        _raw_event(
            event_id="f05_04_b",
            ts_ms=d1.timestamp_epoch_ms + 15_000,
            device_id="dev_f05_04_b",
            user_id="user_f05_04_ring",
            amount_usd=45.0,
            category="RETAIL",
        )
    )
    assert d2.quarantine_hit is True
    assert d2.cpu_offloaded is True
    assert d2.decision_slots.q1 == InlineAction.BLOCK_AND_LOCK

    # 2. ATO kill-chain blocks compromised device (Attempt #6) without locking out victim user_771
    eng_s1 = DiffusionGemmaEngine()
    eng_s1.session_window.seed_device_history("dev_99482_x", 10)
    t0 = 1_762_848_000_000
    s1_events = [
        _raw_event(
            event_id="s1_v1", ts_ms=t0, device_id="dev_99482_x",
            event_type=EventType.LOGIN_FAIL, user_id="user_104",
            ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY, city="Miami", isp_name="Comcast Residential",
        ),
        _raw_event(
            event_id="s1_v2", ts_ms=t0 + 40_000, device_id="dev_99482_x",
            event_type=EventType.LOGIN_OK, user_id="user_289",
            ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY, city="Dallas", isp_name="ATT Residential",
        ),
        _raw_event(
            event_id="s1_v3", ts_ms=t0 + 90_000, device_id="dev_99482_x",
            event_type=EventType.CVV_FAIL, user_id="user_289", card_bin="453201", cvv_match=False,
            ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY, city="Dallas", isp_name="ATT Residential",
        ),
        _raw_event(
            event_id="s1_v4", ts_ms=t0 + 150_000, device_id="dev_99482_x",
            event_type=EventType.EMAIL_CHANGE, user_id="user_771", account_age_days=1460, is_vip=True,
            ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY, city="Chicago", isp_name="Verizon Residential",
        ),
        _raw_event(
            event_id="s1_v5", ts_ms=t0 + 168_000, device_id="dev_99482_x",
            event_type=EventType.CHECKOUT, user_id="user_771", account_age_days=1460, is_vip=True,
            amount_usd=185.0, category="DIGITAL_GIFT_CARD", card_bin="414720",
            ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY, city="Chicago", isp_name="Verizon Residential",
            form_fill_duration_ms=1850, mouse_movement_entropy=0.21,
            cc_field_input_method="COPY_PASTE_DETECTED", paste_detected_on_cc=True,
        ),
    ]
    for ev in s1_events:
        eng_s1.score_event(ev)

    d_attempt6 = eng_s1.score_event(
        _raw_event(
            event_id="s1_v6", ts_ms=t0 + 178_000, device_id="dev_99482_x",
            user_id="user_771", amount_usd=20.0, category="RETAIL",
        )
    )
    assert d_attempt6.quarantine_hit is True
    assert d_attempt6.decision_slots.q1 == InlineAction.BLOCK_AND_LOCK

    eng_s1.session_window.seed_device_history("dev_victim_home_771", 20)
    d_victim_home = eng_s1.score_event(
        _raw_event(
            event_id="s1_home_771", ts_ms=t0 + 200_000, device_id="dev_victim_home_771",
            user_id="user_771", account_age_days=1460, is_vip=True, amount_usd=45.0, category="RETAIL",
        )
    )
    assert d_victim_home.quarantine_hit is False
    assert d_victim_home.decision_slots.q1 == InlineAction.APPROVE


def test_policy_engine_whitelist_str_list_precedence_and_sync_rollback(tmp_path: Path) -> None:
    pe = ZeroDayPolicyEngine()

    # Valid NL directives, plurals, units, and word-boundary safety ("Block form fill...")
    p_purch = pe.add_policy("Block all DIGITAL_GIFT_CARD purchases over $100")
    assert p_purch.action == InlineAction.BLOCK_AND_LOCK
    assert pe.evaluate(_canonical_payload(category="DIGITAL_GIFT_CARD", amount_usd=120.0)) is not None

    p_flag = pe.add_policy("Flag DIGITAL_GIFT_CARD over $500")
    assert p_flag.action == InlineAction.MANUAL_REVIEW

    pe.clear_policies()
    p_ff = pe.add_policy("Block form fill under 250 milliseconds")
    assert p_ff.action == InlineAction.BLOCK_AND_LOCK
    assert pe.evaluate(_canonical_payload(form_fill_ms=150)) is not None
    assert pe.evaluate(_canonical_payload(form_fill_ms=500)) is None

    # Unknown identifiers & stray syntax MUST be rejected (zero silent widening)
    for bad in (
        "Block DIGITAL_GIFT_CARD over $50 from Nigeria",
        "Block cryptocurrency purchases over $50",
        "Block DIGITAL_GIFT_CARD; drop table users",
        "Block DIGITAL_GIFT_CARD eval",
        "Block when velocity is over 3",
    ):
        with pytest.raises(ValueError):
            pe.add_policy(bad)

    # str_list icontains & startswith
    pe.clear_policies()
    pe.add_policy("Block when geo_asn#device_id_hops icontains AS14061")
    assert pe.evaluate(_canonical_payload(geo_hops=["Dallas/AS14061"])) is not None
    assert pe.evaluate(_canonical_payload(geo_hops=["Chicago/Comcast"])) is None

    pe.clear_policies()
    pe.add_policy("Block when geo_asn#device_id_hops starts with Dallas")
    assert pe.evaluate(_canonical_payload(geo_hops=["Dallas/AS14061"])) is not None
    assert pe.evaluate(_canonical_payload(geo_hops=["Chicago/Dallas"])) is None

    # Explicit AND > OR precedence even when OR operands share a field
    pe.clear_policies()
    pe.add_policy("Block amount_usd < 10 OR amount_usd > 500 AND category == ELECTRONICS")
    assert pe.evaluate(_canonical_payload(amount_usd=5.0, category="RETAIL")) is not None
    assert pe.evaluate(_canonical_payload(amount_usd=600.0, category="RETAIL")) is None
    assert pe.evaluate(_canonical_payload(amount_usd=600.0, category="ELECTRONICS")) is not None

    pe.clear_policies()
    pe.add_policy("Block NOT amount_usd < 10 OR amount_usd > 500")
    assert pe.evaluate(_canonical_payload(amount_usd=5.0)) is None
    assert pe.evaluate(_canonical_payload(amount_usd=50.0)) is not None

    # Sync rollback on OSError, immutable disk/RAM TTL match, and cross-instance version monotonicity
    sync_path = tmp_path / "sync_policies.json"
    eng_a = ZeroDayPolicyEngine(policy_sync_path=sync_path)
    eng_b = ZeroDayPolicyEngine(policy_sync_path=sync_path)
    pol_a = eng_a.add_policy("Block DIGITAL_GIFT_CARD over $100")
    disk_data = json.loads(sync_path.read_text(encoding="utf-8"))
    assert disk_data["policies"][0]["policy"]["propagation_ttl_ms"] == pol_a.propagation_ttl_ms

    # eng_b has not polled yet, but add_policy refreshes first so version advances cleanly to 2
    pol_b = eng_b.add_policy("Flag RETAIL over $900")
    assert pol_b.version == 2
    assert eng_a.maybe_refresh(force=True) is True
    assert eng_a.version == 2
    assert len(eng_a.list_policies()) == 2

    # Force OSError on sync write -> clean rollback in memory
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    eng_a._sync_path = blocker / "nested.json"
    prev_version = eng_a.version
    with pytest.raises(OSError):
        eng_a.add_policy("Block RETAIL over $999")
    assert eng_a.version == prev_version
    assert len(eng_a.list_policies()) == 2


def test_beam_policy_rules_file_and_pre_checkout_watch_parity(tmp_path: Path) -> None:
    t0 = 1_762_848_000_000
    rules_file = tmp_path / "rules.json"
    rules_file.write_text(
        json.dumps([{"rule_text": "Block all DIGITAL_GIFT_CARD purchases over $50", "action": "BLOCK_AND_LOCK"}]),
        encoding="utf-8",
    )

    events = [
        _raw_event(
            event_id="pol_gift_1",
            ts_ms=t0,
            device_id="dev_beam_pol",
            amount_usd=120.0,
            category="DIGITAL_GIFT_CARD",
        ),
        _raw_event(
            event_id="pol_gift_2",
            ts_ms=t0 + 1000,
            device_id="dev_beam_pol",
            amount_usd=130.0,
            category="DIGITAL_GIFT_CARD",
        ),
        # Pre-checkout Scenario 1 sequence -> LOGIN_FAIL..EMAIL_CHANGE must stay HOT_GRAPH_WATCH
        _raw_event(
            event_id="s1_p1", ts_ms=t0, device_id="dev_beam_s1",
            event_type=EventType.LOGIN_FAIL, user_id="user_104",
            ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY, city="Miami", isp_name="Comcast Residential",
        ),
        _raw_event(
            event_id="s1_p2", ts_ms=t0 + 40_000, device_id="dev_beam_s1",
            event_type=EventType.LOGIN_OK, user_id="user_289",
            ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY, city="Dallas", isp_name="ATT Residential",
        ),
        _raw_event(
            event_id="s1_p3", ts_ms=t0 + 90_000, device_id="dev_beam_s1",
            event_type=EventType.CVV_FAIL, user_id="user_289", card_bin="453201", cvv_match=False,
            ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY, city="Dallas", isp_name="ATT Residential",
        ),
        _raw_event(
            event_id="s1_p4", ts_ms=t0 + 150_000, device_id="dev_beam_s1",
            event_type=EventType.EMAIL_CHANGE, user_id="user_771", account_age_days=1460, is_vip=True,
            ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY, city="Chicago", isp_name="Verizon Residential",
        ),
        _raw_event(
            event_id="s1_p5", ts_ms=t0 + 168_000, device_id="dev_beam_s1",
            event_type=EventType.CHECKOUT, user_id="user_771", account_age_days=1460, is_vip=True,
            amount_usd=185.0, category="RETAIL", card_bin="414720",
            ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY, city="Chicago", isp_name="Verizon Residential",
            form_fill_duration_ms=1850, mouse_movement_entropy=0.21,
            cc_field_input_method="COPY_PASTE_DETECTED", paste_detected_on_cc=True,
        ),
    ]
    inp = tmp_path / "beam_pol_s1.jsonl"
    inp.write_text("\n".join(e.model_dump_json() for e in events) + "\n", encoding="utf-8")
    out = tmp_path / "out_pol"
    q_store = HotGraphQuarantineStore()

    summary = run_pipeline(
        [
            "--runner=DirectRunner",
            f"--input_file={inp}",
            f"--output_dir={out}",
            f"--policy_rules_file={rules_file}",
            "--region=us-central1",
            "--use_public_ips=false",
        ],
        quarantine_store=q_store,
    )
    assert summary["decisions_count"] == 7
    rows = [json.loads(ln) for ln in (out / "decisions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_id = {r["event_id"]: r for r in rows}

    assert all(r["policy_version_applied"] >= 1 for r in rows)
    assert by_id["pol_gift_1"]["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value
    assert by_id["pol_gift_1"]["matched_policy_ids"]

    for eid in ("s1_p1", "s1_p2", "s1_p3", "s1_p4"):
        assert by_id[eid]["decision_slots"]["q3"] == StorageRouting.HOT_GRAPH_WATCH.value
        assert by_id[eid]["decision_slots"]["q1"] in {
            InlineAction.MANUAL_REVIEW.value,
            InlineAction.STEP_UP_3DS_BIO.value,
        }
    assert by_id["s1_p5"]["decision_slots"]["q3"] == StorageRouting.HOT_GRAPH_QUARANTINE.value
    assert by_id["s1_p5"]["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value

    # ATO victim user_771 is NOT quarantined across devices, while dev_beam_s1 IS quarantined
    assert q_store.is_quarantined("dev_beam_s1") is not None
    assert q_store.is_quarantined("dev_clean_home_771", user_id="user_771") is None

    # Follow-up run on quarantined device verifies Stage 0 QuarantinePreCheckDoFn reads live policy version & by_alias=True
    followup_in = tmp_path / "followup.jsonl"
    followup_in.write_text(
        _raw_event(
            event_id="s1_followup",
            ts_ms=t0 + 200_000,
            device_id="dev_beam_s1",
            user_id="user_771",
            amount_usd=15.0,
            category="RETAIL",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    followup_out = tmp_path / "out_followup"
    run_pipeline(
        [
            "--runner=DirectRunner",
            f"--input_file={followup_in}",
            f"--output_dir={followup_out}",
            f"--policy_rules_file={rules_file}",
            "--region=us-central1",
            "--use_public_ips=false",
        ],
        quarantine_store=q_store,
    )
    f_rows = [json.loads(ln) for ln in (followup_out / "decisions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(f_rows) == 1
    assert f_rows[0]["quarantine_hit"] is True
    assert f_rows[0]["policy_version_applied"] >= 1
    assert "device_id#user_id_distinct_count" in f_rows[0]["canonical_payload"]["dataflow_5m_window_permutations"]


def _mp_policy_sync_worker(sync_str: str, idx: int) -> None:
    """Top-level spawnable worker for cross-process symlink policy_sync_path test."""
    eng = ZeroDayPolicyEngine(policy_sync_path=sync_str)
    for j in range(5):
        eng.add_policy(f"Block RETAIL over ${100 + idx * 100 + j}")
        _ = eng.list_policies()


def test_policy_engine_rejects_non_finite_literals_and_session_window_inf_guard() -> None:
    from backend.session_window import format_sequence_token

    pe = ZeroDayPolicyEngine()
    non_finite_rules = [
        "Block when amount_usd > NaN",
        "Block when amount_usd > nan",
        "Block when amount_usd > inf",
        "Block when amount_usd < inf",
        "Block when amount_usd > -inf",
        "Block when p_fraud_score >= NaN",
        "Block when p_fraud_score <= Infinity",
        "Block when mouse_movement_entropy > nan",
        "Block when amount_usd in [NaN, 100]",
        "Block when amount_usd not in [inf, -inf]",
        "Block when form_fill_duration_ms < inf",
        "Block when form_fill_duration_ms in [100, inf]",
        "Block when geo_asn#device_id_hops > inf",
        "Block when geo_asn#device_id_hops in [NaN, 2]",
        "Block when amount_usd > 'inf'",
        "Block when amount_usd > '+inf'",
        "Block when amount_usd > '-Infinity'",
        "Block when amount_usd > 'NaN%'",
        "Block when amount_usd > 'infms'",
        "Block when amount_usd > 'infs'",
        "Block when amount_usd > '1e307s'",
        "Block when form_fill_duration_ms < '1e307s'",
        "Block when amount_usd < " + "9" * 400,
        "Block when form_fill_duration_ms < " + "9" * 400,
        "Block orders under $" + "9" * 400,
        "Block orders over $" + "9" * 400,
        "Block between $10 and $" + "9" * 400,
        "Block form fill under " + "9" * 400 + " ms",
        "Block form fill under " + "9" * 307 + " s",
    ]
    for bad in non_finite_rules:
        with pytest.raises(ValueError):
            pe.add_policy(bad)
    assert pe.version == 0
    assert pe.list_policies() == []

    # Finite str_list `in` coerces to int lengths matching ConditionLeaf.matches
    pe.add_policy("Block when geo_asn#device_id_hops in [1, 2]")
    assert pe.evaluate(_canonical_payload(geo_hops=["Miami/Comcast", "Dallas/ATT"])) is not None
    assert pe.evaluate(_canonical_payload(geo_hops=["A/1", "B/2", "C/3"])) is None

    # session_window non-finite guard prevents OverflowError / ValueError
    rec_nan = WindowEventRecord(1_762_848_000_000, "e_nan", "CHECKOUT", "u", "414720", True, float("nan"), "A/B", 1)
    assert format_sequence_token(rec_nan, None) == "CHECKOUT($nan)"

    ev_inf_base = _raw_event(event_id="evt_inf_amt", device_id="dev_inf_amt", amount_usd=100.0)
    ev_inf = ev_inf_base.model_copy(
        update={"transaction": ev_inf_base.transaction.model_copy(update={"amount_usd": float("inf")})}
    )
    scored = DiffusionGemmaEngine().score_event(ev_inf)
    assert "CHECKOUT($inf)" in scored.canonical_payload.dataflow_5m_window_permutations.session_event_sequence


def test_policy_engine_multi_instance_barrier_and_multiprocess_symlink_sync(tmp_path: Path) -> None:
    import multiprocessing as mp

    # 50-trial concurrent two-engine barrier stress test
    for trial in range(50):
        sync = tmp_path / f"trial_{trial}" / "race_sync.json"
        eng_a = ZeroDayPolicyEngine(policy_sync_path=sync)
        eng_b = ZeroDayPolicyEngine(policy_sync_path=sync)
        barrier = threading.Barrier(2)
        t1 = threading.Thread(
            target=lambda: (barrier.wait(), eng_a.add_policy("Block DIGITAL_GIFT_CARD over $100"))
        )
        t2 = threading.Thread(
            target=lambda: (barrier.wait(), eng_b.add_policy("Flag RETAIL over $200"))
        )
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
        assert not t1.is_alive() and not t2.is_alive()
        eng_a.maybe_refresh(force=True)
        eng_b.maybe_refresh(force=True)
        ids_a = {p.policy_id for p in eng_a.list_policies()}
        ids_b = {p.policy_id for p in eng_b.list_policies()}
        assert ids_a == ids_b and len(ids_a) == 2
        assert eng_a.version == eng_b.version == 2

    # Cross-process + symlink target resolution test
    mp_dir = tmp_path / "mp_sync"
    mp_dir.mkdir()
    real_sync = mp_dir / "real_sync.json"
    link_sync = mp_dir / "link_sync.json"
    link_sync.symlink_to(real_sync)

    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(
            target=_mp_policy_sync_worker,
            args=(str(real_sync if i % 2 == 0 else link_sync), i),
        )
        for i in range(4)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0

    observer = ZeroDayPolicyEngine(policy_sync_path=real_sync)
    assert observer.version == 20
    assert len(observer.list_policies()) == 20
    assert link_sync.is_symlink()


def test_beam_streaming_test_stream_write_to_text_and_missing_policy_fail_loud(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import apache_beam as beam
    from apache_beam.io.filesystems import FileSystems
    from apache_beam.options.pipeline_options import StandardOptions
    from apache_beam.testing.test_stream import TestStream
    from apache_beam.utils.timestamp import Timestamp as BeamTimestamp
    import cart_promo_pipeline as cpp

    # 1. Fail loudly on missing local or gs:// --policy_rules_file and invalid --streaming_trigger_frequency
    inp_file = tmp_path / "one.jsonl"
    inp_file.write_text(_raw_event(event_id="e_one").model_dump_json() + "\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        run_pipeline(
            [
                "--runner=DirectRunner",
                f"--input_file={inp_file}",
                f"--output_dir={tmp_path / 'out_missing_local'}",
                f"--policy_rules_file={tmp_path / 'does_not_exist.json'}",
            ]
        )

    with pytest.raises(ValueError):
        build_pipeline_options(["--streaming_trigger_frequency=0"])

    gs_rules_uri = "gs://mock-fraud-bucket/rules.json"
    gs_missing_uri = "gs://mock-fraud-bucket/missing_rules.json"
    orig_exists = FileSystems.exists
    orig_open = FileSystems.open

    def fake_exists(path: str) -> bool:
        if path == gs_rules_uri:
            return True
        if path == gs_missing_uri:
            return False
        return orig_exists(path)

    def fake_open(path: str, *args: Any, **kwargs: Any) -> Any:
        if path == gs_rules_uri:
            return io.BytesIO(
                json.dumps([{"rule_text": "Block DIGITAL_GIFT_CARD over $50"}]).encode("utf-8")
            )
        return orig_open(path, *args, **kwargs)

    monkeypatch.setattr(FileSystems, "exists", staticmethod(fake_exists))
    monkeypatch.setattr(FileSystems, "open", staticmethod(fake_open))

    with pytest.raises(FileNotFoundError):
        run_pipeline(
            [
                "--runner=DirectRunner",
                f"--input_file={inp_file}",
                f"--output_dir={tmp_path / 'out_missing_gs'}",
                f"--policy_rules_file={gs_missing_uri}",
            ]
        )

    gs_out = tmp_path / "out_valid_gs"
    gs_summary = run_pipeline(
        [
            "--runner=DirectRunner",
            f"--input_file={inp_file}",
            f"--output_dir={gs_out}",
            f"--policy_rules_file={gs_rules_uri}",
        ]
    )
    assert gs_summary["decisions_count"] == 1
    gs_row = json.loads((gs_out / "decisions.jsonl").read_text(encoding="utf-8").strip())
    assert gs_row["policy_version_applied"] >= 1

    # 2. Streaming TestStream through _build_fraud_pipeline with FixedWindows(30) & WriteToText
    t0_sec = 1_762_848_000
    t0_ms = t0_sec * 1000

    ev_stealth = _raw_event(
        event_id="stream_stealth",
        ts_ms=t0_ms,
        device_id="dev_stream_stealth",
        user_id="user_stream_stealth",
        card_bin="541234",
        amount_usd=120.0,
        category="ELECTRONICS",
        ip_type=IpType.DATACENTER_ASN,
        vpn_or_datacenter_asn=True,
        fingerprint_consistency=FingerprintConsistency.CONTRADICTION,
        webgl_gpu_renderer="Google SwiftShader (Linux Server)",
        screen_resolution="800x600",
        form_fill_duration_ms=110,
        mouse_movement_entropy=0.0,
        scroll_count=0,
    ).model_dump_json()

    ev_ret_1 = _raw_event(
        event_id="stream_ret_1",
        ts_ms=t0_ms + 1_000,
        device_id="dev_stream_ret",
        user_id="user_stream_ret",
        card_bin="414720",
        amount_usd=45.0,
        category="RETAIL",
        ip_type=IpType.RESIDENTIAL_ISP,
    ).model_dump_json()

    ev_ret_2 = _raw_event(
        event_id="stream_ret_2",
        ts_ms=t0_ms + 40_000,
        device_id="dev_stream_ret",
        user_id="user_stream_ret",
        card_bin="414720",
        amount_usd=48.0,
        category="RETAIL",
        ip_type=IpType.RESIDENTIAL_ISP,
    ).model_dump_json()

    args, opts = build_pipeline_options(
        [
            "--runner=DirectRunner",
            "--streaming_trigger_frequency=30",
            "--region=us-central1",
            "--use_public_ips=false",
        ]
    )
    opts.view_as(StandardOptions).streaming = True

    stream_out = tmp_path / "stream_out"
    stream_sinks = tmp_path / "stream_sinks"
    stream_out.mkdir(parents=True, exist_ok=True)
    stream_sinks.mkdir(parents=True, exist_ok=True)

    run_key = f"test_stream_{time.time_ns()}"
    with cpp._RUNTIME_REGISTRY_LOCK:
        cpp._RUNTIME_QUARANTINE_STORES[run_key] = HotGraphQuarantineStore()
        cpp._RUNTIME_POLICY_ENGINES[run_key] = ZeroDayPolicyEngine()

    try:
        stream = (
            TestStream()
            .add_elements([ev_stealth, ev_ret_1, "{corrupted_json"], event_timestamp=BeamTimestamp(seconds=t0_sec))
            .advance_watermark_to(BeamTimestamp(seconds=t0_sec + 35))
            .add_elements([ev_ret_2], event_timestamp=BeamTimestamp(seconds=t0_sec + 40))
            .advance_watermark_to_infinity()
        )
        with beam.Pipeline(options=opts) as p:
            raw_lines = p | "TestStream" >> stream
            cpp._build_fraud_pipeline(
                p,
                raw_lines=raw_lines,
                args=args,
                run_key=run_key,
                is_streaming=True,
                out_prefix=lambda name: str(stream_out / name),
                sinks_prefix=lambda name: str(stream_sinks / name),
            )
    finally:
        with cpp._RUNTIME_REGISTRY_LOCK:
            cpp._RUNTIME_QUARANTINE_STORES.pop(run_key, None)
            cpp._RUNTIME_POLICY_ENGINES.pop(run_key, None)

    decision_files = sorted(stream_out.glob("decisions-*.jsonl"))
    assert len(decision_files) >= 2
    all_rows = [
        json.loads(ln)
        for f in decision_files
        for ln in f.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    by_id = {r["event_id"]: r for r in all_rows}
    assert set(by_id.keys()) == {"stream_stealth", "stream_ret_1", "stream_ret_2"}
    assert by_id["stream_ret_2"]["canonical_payload"]["device_seen_count"] == 2
    assert by_id["stream_ret_2"]["path_taken"] == PipelinePath.LGBM_CPU_CLEAN.value

    quarantine_lines = [
        ln
        for f in sorted(stream_sinks.glob("hot_graph_quarantine-*.jsonl"))
        for ln in f.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(quarantine_lines) == 1
    assert json.loads(quarantine_lines[0])["event_id"] == "stream_stealth"

    dead_letter_lines = [
        ln
        for f in sorted(stream_sinks.glob("dead_letter-*.jsonl"))
        for ln in f.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(dead_letter_lines) == 1
    assert json.loads(dead_letter_lines[0])["raw_line"] == "{corrupted_json"


def test_vertex_psc_resource_path_resolution_and_predictions_unwrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    monkeypatch.delenv("VERTEX_PSC_BASE_URL", raising=False)
    resource = "projects/my-proj/locations/us-central1/endpoints/123456789"
    backend = VertexAIPSCvLLMBackend(resource)
    assert backend.raw_endpoint == resource
    assert (
        backend.endpoint_url
        == "https://us-central1-aiplatform.googleapis.com/v1/projects/my-proj/locations/us-central1/endpoints/123456789:predict"
    )
    assert backend.get_model_config()["raw_endpoint"] == resource

    backend_predict = VertexAIPSCvLLMBackend(f"{resource}:predict")
    assert backend_predict.endpoint_url == backend.endpoint_url

    backend_psc = VertexAIPSCvLLMBackend(resource, psc_base_url="https://10.28.0.15:8443/")
    assert (
        backend_psc.endpoint_url
        == "https://10.28.0.15:8443/v1/projects/my-proj/locations/us-central1/endpoints/123456789:predict"
    )

    with pytest.raises(ValueError):
        VertexAIPSCvLLMBackend("invalid-endpoint-string")

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == backend.endpoint_url
        return httpx.Response(
            200,
            json={
                "predictions": [
                    {
                        "slots": {
                            "q0": "D",
                            "q1": "D",
                            "q2": "ATO_PROXY_KILL_CHAIN",
                            "q3": "HOT_GRAPH_QUARANTINE",
                        },
                        "slot_confidences": {"q0": 0.99, "q1": 0.98, "q2": 0.97, "q3": 0.99},
                        "slot_entropies": {"q0": 0.01, "q1": 0.02, "q2": 0.03, "q3": 0.01},
                        "reasoning_summary": "Vertex predictions[0] unwrapped",
                        "diffusion_unmask_ms": 4.2,
                    }
                ]
            },
        )

    backend._client = httpx.Client(transport=httpx.MockTransport(handler))
    res = backend.unmask(_canonical_payload(), [])
    assert res.fallback_used is False
    assert res.backend_name == "VertexAIPSCvLLMBackend"
    assert res.slots == DecisionSlots(
        q0=RiskSeverityTier.CRITICAL,
        q1=InlineAction.BLOCK_AND_LOCK,
        q2=TaxonomyCode.ATO_PROXY_KILL_CHAIN,
        q3=StorageRouting.HOT_GRAPH_QUARANTINE,
    )
    assert res.diffusion_unmask_ms == 4.2
    assert res.reasoning_summary == "Vertex predictions[0] unwrapped"
