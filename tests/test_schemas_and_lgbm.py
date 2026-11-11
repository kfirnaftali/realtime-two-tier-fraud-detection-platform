"""Unit tests for M1: frozen schemas, synthetic IEEE-CIS dataset, and LightGBM CPU triage."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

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
    KpiSnapshot,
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
from models.lgbm_trainer import DEFAULT_ARTIFACT_PATH, LGBMTriageScorer
from models.synthetic_ieee_cis import (
    COHORT_SPECS,
    FEATURE_NAMES,
    extract_feature_vector,
    generate_synthetic_dataset,
    generate_synthetic_payloads,
    to_ieee_cis_row,
)


def _make_payload(
    *,
    event_id: str = "evt_test_001",
    device_id: str = "dev_test_001",
    is_first_time_device: bool = False,
    device_seen_count: int = 10,
    account_age_days: int = 365,
    is_vip: bool = False,
    amount_usd: float = 75.0,
    category: str = "RETAIL",
    card_bin: str = "414720",
    cvv_match: bool = True,
    txns_count_5m: int = 1,
    distinct_users_5m: int = 1,
    distinct_bins_5m: int = 1,
    prior_cvv_failures_5m: int = 0,
    cvv_failure_rate_5m: float = 0.0,
    geo_hops: list[str] | None = None,
    ip_type: IpType = IpType.RESIDENTIAL_ISP,
    vpn_or_datacenter_asn: bool = False,
    fingerprint_consistency: FingerprintConsistency = FingerprintConsistency.CONSISTENT,
    webgl_gpu_renderer: str = "ANGLE (Apple M3)",
    screen_resolution: str = "1920x1080",
    form_fill_duration_ms: int = 6200,
    mouse_movement_entropy: float = 0.78,
    paste_detected_on_cc: bool = False,
) -> CanonicalFraudPayload:
    return CanonicalFraudPayload(
        event_id=event_id,
        timestamp_epoch_ms=1_762_848_000_120,
        device_id=device_id,
        is_first_time_device=is_first_time_device,
        device_seen_count=device_seen_count,
        user_context=UserContext(
            user_id="user_test_001",
            account_age_days=account_age_days,
            is_vip=is_vip,
        ),
        transaction=TransactionContext(
            amount_usd=amount_usd,
            category=category,
            card_bin=card_bin,
            cvv_match=cvv_match,
        ),
        dataflow_5m_window_permutations=WindowPermutations(
            txns_count_5m=txns_count_5m,
            device_id_user_id_distinct_count=distinct_users_5m,
            card_bin_device_id_distinct_count=distinct_bins_5m,
            prior_cvv_failures_5m=prior_cvv_failures_5m,
            cvv_failure_rate_5m=cvv_failure_rate_5m,
            geo_asn_device_id_hops=geo_hops or ["Chicago/Comcast_Residential"],
            session_event_sequence="LOGIN_OK -> CHECKOUT",
        ),
        cold_start_telemetry=ColdStartTelemetry(
            device_fingerprint=DeviceFingerprint(
                claimed_os_browser="macOS 15 / Safari 18",
                webgl_gpu_renderer=webgl_gpu_renderer,
                screen_resolution=screen_resolution,
                fingerprint_consistency=fingerprint_consistency,
            ),
            network_pipe=NetworkPipe(
                ip_type=ip_type,
                isp_name="Comcast Residential",
                vpn_or_datacenter_asn=vpn_or_datacenter_asn,
            ),
            behavioral_biometrics=BehavioralBiometrics(
                form_fill_duration_ms=form_fill_duration_ms,
                mouse_movement_entropy=mouse_movement_entropy,
                scroll_count=5,
                typing_cadence_wpm=54.0,
                paste_detected_on_cc=paste_detected_on_cc,
            ),
        ),
        in_worker_lgbm_triage=LGBMTriage(
            p_fraud_score=0.0,
            routing_reason="TEST_PROBE",
        ),
    )


# ---------------------------------------------------------------------------
# 1. Enum & Schema Contract Tests
# ---------------------------------------------------------------------------


def test_all_eight_enums_exact_values() -> None:
    assert {e.value for e in RiskSeverityTier} == {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert {e.value for e in InlineAction} == {
        "APPROVE",
        "STEP_UP_3DS_BIO",
        "MANUAL_REVIEW",
        "BLOCK_AND_LOCK",
    }
    assert {e.value for e in TaxonomyCode} == {
        "CLEAN_RETURNING",
        "CLEAN_VIP_BURST",
        "CLEAN_FIRST_TIMER",
        "ATO_PROXY_KILL_CHAIN",
        "BIN_TESTING_RING",
        "FIRST_TIMER_STEALTH_BOT",
        "COERCED_APP_SCAM",
    }
    assert {e.value for e in StorageRouting} == {
        "COLD_DISPUTE_ARCHIVE",
        "HOT_GRAPH_WATCH",
        "HOT_GRAPH_QUARANTINE",
    }
    assert {e.value for e in FingerprintConsistency} == {
        "CONSISTENT",
        "INCONSISTENT",
        "CONTRADICTION",
    }
    assert {e.value for e in IpType} == {
        "RESIDENTIAL_ISP",
        "MOBILE_5G",
        "RESIDENTIAL_ISP_ROTATING_PROXY",
        "DATACENTER_ASN",
        "TOR_EXIT",
        "VPN_TUNNEL",
    }
    assert {e.value for e in EventType} == {
        "LOGIN_FAIL",
        "LOGIN_OK",
        "EMAIL_CHANGE",
        "CVV_FAIL",
        "CHECKOUT",
    }
    assert {e.value for e in PipelinePath} == {
        "QUARANTINE_CPU_BLOCK",
        "LGBM_CPU_CLEAN",
        "LGBM_CPU_BOT",
        "DIFFUSION_GEMMA_SMART_PATH",
    }


def test_alias_choices_and_wire_serialization() -> None:
    master_plan_json = {
        "event_id": "evt_994012",
        "timestamp_epoch_ms": 1762848000120,
        "device_id": "dev_99482_x",
        "is_first_time_device": False,
        "user_context": {
            "user_id": "user_771",
            "account_age_days": 1460,
            "is_vip": True,
        },
        "transaction": {
            "amount_usd": 185.00,
            "category": "DIGITAL_GIFT_CARD",
            "card_bin": "414720",
            "cvv_match": True,
        },
        "dataflow_5m_window_permutations": {
            "txns_count_5m": 5,
            "device_id#user_id_distinct_count": 3,
            "card_bin#device_id_distinct_count": 2,
            "prior_cvv_failures_5m": 1,
            "geo_asn#device_id_hops": [
                "Miami/Comcast_Residential",
                "Dallas/ATT_Residential",
                "Chicago/Verizon_Residential",
            ],
            "session_kill_chain_sequence": "LOGIN_FAIL(u104) -> CHECKOUT($185)",
        },
        "cold_start_telemetry": {
            "device_fingerprint": {
                "claimed_os_browser": "Windows 11 / Chrome 131",
                "webgl_gpu_renderer": "ANGLE (NVIDIA GeForce RTX 3060)",
                "screen_resolution": "1920x1080",
                "system_lang": "en-US",
                "timezone": "America/Chicago",
                "fingerprint_consistency": "CONTRADICTORY",
            },
            "network_pipe": {
                "ip_type": "RESIDENTIAL_ISP_ROTATING_PROXY",
                "isp_name": "Verizon Fios",
                "vpn_or_datacenter_asn": False,
            },
            "behavioral_biometrics": {
                "form_fill_duration_ms": 1850,
                "mouse_movement_entropy": 0.21,
                "cc_input_method": "COPY_PASTE_DETECTED",
                "active_voice_call": True,
            },
        },
        "in_worker_lgbm_triage": {
            "p_fraud_score": 0.52,
            "routing_reason": "GRAY_ZONE_AND_MULTI_USER_PERMUTATION",
        },
        "ground_truth_label": {"is_fraud": True},
    }

    payload = CanonicalFraudPayload.model_validate(master_plan_json)
    assert payload.device_seen_count == 2
    assert payload.dataflow_5m_window_permutations.device_id_user_id_distinct_count == 3
    assert payload.dataflow_5m_window_permutations.card_bin_device_id_distinct_count == 2
    assert len(payload.dataflow_5m_window_permutations.geo_asn_device_id_hops) == 3
    assert (
        payload.dataflow_5m_window_permutations.session_event_sequence
        == "LOGIN_FAIL(u104) -> CHECKOUT($185)"
    )
    assert (
        payload.cold_start_telemetry.device_fingerprint.fingerprint_consistency
        == FingerprintConsistency.CONTRADICTION
    )
    assert (
        payload.cold_start_telemetry.behavioral_biometrics.cc_field_input_method
        == "COPY_PASTE_DETECTED"
    )
    assert payload.cold_start_telemetry.behavioral_biometrics.active_call_detected is True

    wire = payload.to_wire_dict()
    assert "device_id#user_id_distinct_count" in wire["dataflow_5m_window_permutations"]
    assert "card_bin#device_id_distinct_count" in wire["dataflow_5m_window_permutations"]
    assert "geo_asn#device_id_hops" in wire["dataflow_5m_window_permutations"]
    assert "session_event_sequence" in wire["dataflow_5m_window_permutations"]
    assert "cc_field_input_method" in wire["cold_start_telemetry"]["behavioral_biometrics"]
    assert "active_call_detected" in wire["cold_start_telemetry"]["behavioral_biometrics"]
    assert "ground_truth_label" not in wire

    py_dump = payload.model_dump(by_alias=False)
    assert "device_id_user_id_distinct_count" in py_dump["dataflow_5m_window_permutations"]


def test_ground_truth_isolation_and_validators() -> None:
    raw = RawBehaviorEvent(
        event_id="evt_raw_1",
        timestamp_epoch_ms=1762848000000,
        device_id="dev_raw_1",
        user_context=UserContext(user_id="u1", account_age_days=10, is_vip=False),
        transaction=TransactionContext(amount_usd=50.0, card_bin="414720"),
        cold_start_telemetry=ColdStartTelemetry(
            device_fingerprint=DeviceFingerprint(
                claimed_os_browser="Chrome",
                webgl_gpu_renderer="ANGLE",
                screen_resolution="1920x1080",
            ),
            network_pipe=NetworkPipe(ip_type=IpType.RESIDENTIAL_ISP, isp_name="Comcast"),
            behavioral_biometrics=BehavioralBiometrics(
                form_fill_duration_ms=5000,
                mouse_movement_entropy=0.7,
            ),
        ),
        ground_truth_label=GroundTruthLabel(
            is_fraud=True,
            is_vip_burst=False,
            expected_taxonomy=TaxonomyCode.ATO_PROXY_KILL_CHAIN,
            scenario_id=1,
        ),
    )
    inf_dict = raw.to_inference_dict()
    assert "ground_truth_label" not in inf_dict

    with pytest.raises(ValidationError):
        _make_payload(is_first_time_device=True, device_seen_count=2)

    with pytest.raises(ValidationError):
        DecisionSlots(
            q0=RiskSeverityTier.LOW,
            q1=InlineAction.APPROVE,
            q2=TaxonomyCode.CLEAN_RETURNING,
            q3=StorageRouting.COLD_DISPUTE_ARCHIVE,
            extra_field="forbidden",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        ZeroDayPolicy(
            policy_id="pol_1",
            rule_text="   ",
            created_at_epoch_ms=1,
            updated_at_epoch_ms=1,
        )

    valid_policy = ZeroDayPolicy(
        policy_id="pol_1",
        rule_text="  Block gift cards from TOR exits  ",
        created_at_epoch_ms=100,
        updated_at_epoch_ms=100,
    )
    assert valid_policy.rule_text == "Block gift cards from TOR exits"

    payload = _make_payload()
    with pytest.raises(ValidationError):
        ScoredDecisionEvent(
            event_id=payload.event_id,
            timestamp_epoch_ms=payload.timestamp_epoch_ms,
            device_id=payload.device_id,
            path_taken=PipelinePath.DIFFUSION_GEMMA_SMART_PATH,
            cpu_offloaded=True,  # Invalid for smart path
            quarantine_hit=False,
            decision_slots=DecisionSlots(
                q0=RiskSeverityTier.LOW,
                q1=InlineAction.APPROVE,
                q2=TaxonomyCode.CLEAN_VIP_BURST,
                q3=StorageRouting.COLD_DISPUTE_ARCHIVE,
            ),
            latency_breakdown_ms=LatencyBreakdownMs(total_ms=12.5),
            canonical_payload=payload,
        )

    snap = KpiSnapshot(
        kpis={
            "cpu_fast_path_latency": KpiMetric(
                kpi_id=1,
                key="cpu_fast_path_latency",
                name="CPU Fast-Path Latency",
                pillar="Latency & SLA",
                unit="ms",
                target_description="p50 <= 1.5ms, p99 <= 2.5ms",
            )
        },
        finops=FinOpsSummary(),
    )
    assert snap.finops.gpu_saved_pct == 0.0


# ---------------------------------------------------------------------------
# 2. Synthetic Dataset & Feature Extractor Tests
# ---------------------------------------------------------------------------


def test_synthetic_dataset_and_feature_extractor() -> None:
    X, y, cohorts = generate_synthetic_dataset(n_samples=50_000, seed=42)
    assert X.shape == (50_000, 20)
    assert X.dtype == np.float32
    assert X.flags["C_CONTIGUOUS"]
    assert y.shape == (50_000,)
    assert set(cohorts) == {spec.name for spec in COHORT_SPECS}
    assert len(FEATURE_NAMES) == 20

    payloads = generate_synthetic_payloads(n_samples=32, seed=42)
    assert len(payloads) == 32
    vec = extract_feature_vector(payloads[0])
    assert vec.shape == (1, 20)
    assert vec.dtype == np.float32
    assert vec.flags["C_CONTIGUOUS"]

    # Ensure biometrics & fingerprint contradiction do not alter 20 tabular features
    p_clean_fp = _make_payload(
        is_first_time_device=True,
        device_seen_count=1,
        fingerprint_consistency=FingerprintConsistency.CONSISTENT,
        form_fill_duration_ms=9400,
        mouse_movement_entropy=0.82,
    )
    p_bot_fp = _make_payload(
        is_first_time_device=True,
        device_seen_count=1,
        fingerprint_consistency=FingerprintConsistency.CONTRADICTION,
        webgl_gpu_renderer="Google SwiftShader (Linux Server)",
        screen_resolution="800x600",
        form_fill_duration_ms=110,
        mouse_movement_entropy=0.0,
    )
    assert np.array_equal(extract_feature_vector(p_clean_fp), extract_feature_vector(p_bot_fp))

    ieee_row = to_ieee_cis_row(p_clean_fp, is_fraud=0)
    assert {"TransactionAmt", "ProductCD", "card1", "C1", "C2", "C5", "D1", "isFraud"} <= set(
        ieee_row.keys()
    )


# ---------------------------------------------------------------------------
# 3. LightGBM Artifact Size, 7 Calibration Probes & CPU Latency Tests
# ---------------------------------------------------------------------------


def test_lgbm_artifact_size_under_50mb() -> None:
    artifact = Path(DEFAULT_ARTIFACT_PATH)
    assert artifact.exists(), f"Missing trained LightGBM artifact: {artifact}"
    size_bytes = artifact.stat().st_size
    assert 10_000 < size_bytes < 50 * 1024 * 1024


def test_lgbm_seven_calibration_bands() -> None:
    scorer = LGBMTriageScorer(DEFAULT_ARTIFACT_PATH, warmup_calls=50)

    # 1. Routine clean returning customer
    routine_clean = _make_payload(
        is_first_time_device=False,
        device_seen_count=12,
        account_age_days=520,
        is_vip=False,
        amount_usd=82.50,
        category="RETAIL",
        txns_count_5m=1,
        distinct_users_5m=1,
        distinct_bins_5m=1,
        prior_cvv_failures_5m=0,
        cvv_failure_rate_5m=0.0,
        vpn_or_datacenter_asn=False,
    )
    p_routine = scorer.predict_proba(routine_clean)
    assert p_routine < 0.05, f"Expected routine clean < 0.05, got {p_routine:.4f}"

    # 2. Obvious returning bot
    obvious_bot = _make_payload(
        is_first_time_device=False,
        device_seen_count=8,
        account_age_days=4,
        is_vip=False,
        amount_usd=210.0,
        category="DIGITAL_GIFT_CARD",
        cvv_match=False,
        txns_count_5m=14,
        distinct_users_5m=3,
        distinct_bins_5m=5,
        prior_cvv_failures_5m=9,
        cvv_failure_rate_5m=0.64,
        geo_hops=["Miami/DO", "Frankfurt/DO", "Tokyo/DO"],
        ip_type=IpType.DATACENTER_ASN,
        vpn_or_datacenter_asn=True,
    )
    p_bot = scorer.predict_proba(obvious_bot)
    assert p_bot > 0.95, f"Expected obvious returning bot > 0.95, got {p_bot:.4f}"

    # 3. Scenario 1: Low-and-slow residential proxy ATO (~0.52)
    scenario_1_ato = _make_payload(
        is_first_time_device=False,
        device_seen_count=5,
        account_age_days=1460,
        is_vip=True,
        amount_usd=185.0,
        category="DIGITAL_GIFT_CARD",
        txns_count_5m=5,
        distinct_users_5m=3,
        distinct_bins_5m=2,
        prior_cvv_failures_5m=1,
        cvv_failure_rate_5m=0.20,
        geo_hops=[
            "Miami/Comcast_Residential",
            "Dallas/ATT_Residential",
            "Chicago/Verizon_Residential",
        ],
        ip_type=IpType.RESIDENTIAL_ISP_ROTATING_PROXY,
        vpn_or_datacenter_asn=False,
    )
    p_s1 = scorer.predict_proba(scenario_1_ato)
    assert 0.40 <= p_s1 <= 0.65, f"Expected Scenario 1 in [0.40, 0.65], got {p_s1:.4f}"

    # 4. Scenario 2: First-Timer Stealth Bot (velocity == 1, ~0.35)
    scenario_2_stealth = _make_payload(
        is_first_time_device=True,
        device_seen_count=1,
        account_age_days=2,
        is_vip=False,
        amount_usd=120.0,
        category="ELECTRONICS",
        txns_count_5m=1,
        distinct_users_5m=1,
        distinct_bins_5m=1,
        prior_cvv_failures_5m=0,
        cvv_failure_rate_5m=0.0,
        ip_type=IpType.DATACENTER_ASN,
        vpn_or_datacenter_asn=True,
        fingerprint_consistency=FingerprintConsistency.CONTRADICTION,
        webgl_gpu_renderer="Google SwiftShader (Linux Server)",
        screen_resolution="800x600",
        form_fill_duration_ms=110,
        mouse_movement_entropy=0.0,
    )
    p_s2 = scorer.predict_proba(scenario_2_stealth)
    assert 0.25 <= p_s2 <= 0.45, f"Expected Scenario 2 in [0.25, 0.45], got {p_s2:.4f}"

    # 5. Scenario 3: BIN Testing Ring (~0.88 inside Smart-Path gray zone)
    scenario_3_bin = _make_payload(
        is_first_time_device=False,
        device_seen_count=6,
        account_age_days=45,
        is_vip=False,
        amount_usd=1.50,
        category="MICRO_AUTH",
        cvv_match=False,
        txns_count_5m=6,
        distinct_users_5m=1,
        distinct_bins_5m=2,
        prior_cvv_failures_5m=4,
        cvv_failure_rate_5m=0.75,
        ip_type=IpType.RESIDENTIAL_ISP,
        vpn_or_datacenter_asn=False,
        paste_detected_on_cc=True,
    )
    p_s3 = scorer.predict_proba(scenario_3_bin)
    assert 0.75 <= p_s3 <= 0.94, f"Expected Scenario 3 in [0.75, 0.94], got {p_s3:.4f}"

    # 6. Scenario 4: VIP Flash-Sale Burst (4 txns $640 in 2 min, ~0.78, > 0.65)
    scenario_4_vip = _make_payload(
        is_first_time_device=False,
        device_seen_count=14,
        account_age_days=980,
        is_vip=True,
        amount_usd=160.0,
        category="RETAIL",
        txns_count_5m=4,
        distinct_users_5m=1,
        distinct_bins_5m=1,
        prior_cvv_failures_5m=0,
        cvv_failure_rate_5m=0.0,
        ip_type=IpType.RESIDENTIAL_ISP,
        vpn_or_datacenter_asn=False,
    )
    p_s4 = scorer.predict_proba(scenario_4_vip)
    assert 0.70 <= p_s4 <= 0.85, f"Expected Scenario 4 in [0.70, 0.85], got {p_s4:.4f}"
    assert p_s4 > 0.65

    # 7. Scenario 5: Clean First-Timer (velocity == 1, $95, 5G, ~0.18)
    scenario_5_clean = _make_payload(
        is_first_time_device=True,
        device_seen_count=1,
        account_age_days=0,
        is_vip=False,
        amount_usd=95.0,
        category="RETAIL",
        txns_count_5m=1,
        distinct_users_5m=1,
        distinct_bins_5m=1,
        prior_cvv_failures_5m=0,
        cvv_failure_rate_5m=0.0,
        ip_type=IpType.MOBILE_5G,
        vpn_or_datacenter_asn=False,
        form_fill_duration_ms=9400,
        mouse_movement_entropy=0.84,
    )
    p_s5 = scorer.predict_proba(scenario_5_clean)
    assert 0.05 <= p_s5 <= 0.45, f"Expected Scenario 5 in [0.05, 0.45], got {p_s5:.4f}"


def test_lgbm_single_row_cpu_latency_1000_calls() -> None:
    scorer = LGBMTriageScorer(DEFAULT_ARTIFACT_PATH, warmup_calls=100)
    probe = _make_payload(amount_usd=88.0, device_seen_count=10)
    vec = extract_feature_vector(probe)

    raw_latencies_ms = np.empty(1000, dtype=np.float64)
    for i in range(1000):
        t0 = time.perf_counter_ns()
        _ = scorer.predict_proba_vector(vec)
        raw_latencies_ms[i] = (time.perf_counter_ns() - t0) / 1_000_000.0

    raw_p50 = float(np.percentile(raw_latencies_ms, 50))
    raw_p99 = float(np.percentile(raw_latencies_ms, 99))
    assert raw_p50 < 0.5, f"Raw predict_proba_vector p50={raw_p50:.4f}ms >= 0.5ms"
    assert raw_p99 <= 2.5, f"Raw predict_proba_vector p99={raw_p99:.4f}ms > 2.5ms"

    e2e_latencies_ms = np.empty(1000, dtype=np.float64)
    for i in range(1000):
        t0 = time.perf_counter_ns()
        _ = scorer.predict_proba(probe)
        e2e_latencies_ms[i] = (time.perf_counter_ns() - t0) / 1_000_000.0

    e2e_p50 = float(np.percentile(e2e_latencies_ms, 50))
    e2e_p99 = float(np.percentile(e2e_latencies_ms, 99))
    assert e2e_p50 <= 1.5, f"End-to-end predict_proba p50={e2e_p50:.4f}ms > 1.5ms"
    assert e2e_p99 <= 2.5, f"End-to-end predict_proba p99={e2e_p99:.4f}ms > 2.5ms"


def test_lgbm_scorer_gs_uri_mocked_filesystems_parity_and_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    from apache_beam.io.filesystems import FileSystems

    model_bytes = Path(DEFAULT_ARTIFACT_PATH).read_bytes()
    valid_uri = "gs://mock-fraud-bucket/models/lgbm_fraud_triage.txt"
    empty_uri = "gs://mock-fraud-bucket/models/empty.txt"
    missing_uri = "gs://mock-fraud-bucket/models/missing.txt"

    def fake_exists(path: str) -> bool:
        return path in {valid_uri, empty_uri}

    def fake_open(path: str) -> io.BytesIO:
        if path == valid_uri:
            return io.BytesIO(model_bytes)
        if path == empty_uri:
            return io.BytesIO(b"   \n")
        raise FileNotFoundError(path)

    monkeypatch.setattr(FileSystems, "exists", staticmethod(fake_exists))
    monkeypatch.setattr(FileSystems, "open", staticmethod(fake_open))

    local_scorer = LGBMTriageScorer(DEFAULT_ARTIFACT_PATH, warmup_calls=5)
    gs_scorer = LGBMTriageScorer(valid_uri, warmup_calls=5)
    assert gs_scorer.model_path == valid_uri

    probes = [
        _make_payload(amount_usd=82.5, device_seen_count=12),
        _make_payload(
            amount_usd=210.0,
            category="DIGITAL_GIFT_CARD",
            cvv_match=False,
            txns_count_5m=10,
            prior_cvv_failures_5m=6,
            cvv_failure_rate_5m=0.6,
            ip_type=IpType.DATACENTER_ASN,
            vpn_or_datacenter_asn=True,
        ),
        _make_payload(
            is_first_time_device=True,
            device_seen_count=1,
            amount_usd=95.0,
            ip_type=IpType.MOBILE_5G,
        ),
    ]
    for probe in probes:
        assert np.isclose(
            gs_scorer.predict_proba(probe),
            local_scorer.predict_proba(probe),
            atol=1e-12,
        )

    with pytest.raises(FileNotFoundError):
        LGBMTriageScorer(missing_uri, warmup_calls=0)
    with pytest.raises(ValueError):
        LGBMTriageScorer(empty_uri, warmup_calls=0)
    with pytest.raises(ValueError):
        LGBMTriageScorer("   ", warmup_calls=0)
