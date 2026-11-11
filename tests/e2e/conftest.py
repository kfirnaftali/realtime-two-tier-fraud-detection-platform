"""Shared fixtures, opaque-box event factories, and KPI/decision oracles for E2E tests."""

from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path
from typing import Any, Callable, Generator

import pytest

from fraud_platform.schemas import (
    InlineAction,
    PipelinePath,
    RawBehaviorEvent,
    RiskSeverityTier,
    StorageRouting,
    TaxonomyCode,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
BASE_EPOCH_MS: int = 1_762_848_000_000

VALID_Q0 = {e.value for e in RiskSeverityTier}
VALID_Q1 = {e.value for e in InlineAction}
VALID_Q2 = {e.value for e in TaxonomyCode}
VALID_Q3 = {e.value for e in StorageRouting}


def is_gpu_invoked(decision: dict[str, Any]) -> bool:
    """Determine whether GPU Smart-Path was invoked from ScoredDecisionEvent JSON."""
    path_taken = decision.get("path_taken")
    cpu_offloaded = bool(decision.get("cpu_offloaded"))
    if path_taken is not None:
        expected_cpu = path_taken != PipelinePath.DIFFUSION_GEMMA_SMART_PATH.value
        assert cpu_offloaded == expected_cpu, (
            f"cpu_offloaded={cpu_offloaded} contradicts path_taken={path_taken}"
        )
    if "gpu_invoked" in decision:
        assert bool(decision["gpu_invoked"]) == (not cpu_offloaded)
        return bool(decision["gpu_invoked"])
    return not cpu_offloaded


def get_perm(payload_or_decision: dict[str, Any], key: str) -> Any:
    """Read a 5m window permutation field supporting both # wire aliases and snake_case."""
    container = payload_or_decision
    if "canonical_payload" in container:
        container = container["canonical_payload"]
    if "dataflow_5m_window_permutations" in container:
        perms = container["dataflow_5m_window_permutations"]
    else:
        perms = container

    alias_map = {
        "device_id_user_id_distinct_count": "device_id#user_id_distinct_count",
        "device_id#user_id_distinct_count": "device_id_user_id_distinct_count",
        "card_bin_device_id_distinct_count": "card_bin#device_id_distinct_count",
        "card_bin#device_id_distinct_count": "card_bin_device_id_distinct_count",
        "geo_asn_device_id_hops": "geo_asn#device_id_hops",
        "geo_asn#device_id_hops": "geo_asn_device_id_hops",
        "session_event_sequence": "session_kill_chain_sequence",
        "session_kill_chain_sequence": "session_event_sequence",
    }
    if key in perms:
        return perms[key]
    alt = alias_map.get(key)
    if alt and alt in perms:
        return perms[alt]
    raise KeyError(f"Permutation key {key!r} not found in {list(perms.keys())}")


def get_smart_path_ms(latency: dict[str, Any]) -> float:
    """Compute Smart-Path latency (PSC hop + DiffusionGemma 1-step unmasking)."""
    if "smart_path_ms" in latency:
        return float(latency["smart_path_ms"])
    return float(latency.get("psc_hop_ms", 0.0)) + float(
        latency.get("diffusion_unmask_ms", 0.0)
    )


def build_raw_event(
    profile: str = "clean_returning",
    *,
    use_aliases: bool = False,
    **overrides: Any,
) -> dict[str, Any]:
    """Opaque-box factory producing canonical RawBehaviorEvent dicts for 9 risk profiles."""
    uid_suffix = uuid.uuid4().hex[:8]
    presets: dict[str, dict[str, Any]] = {
        "clean_returning": {
            "event_type": "CHECKOUT",
            "device_id": f"dev_clean_{uid_suffix}",
            "user_id": f"user_clean_{uid_suffix}",
            "account_age_days": 540,
            "is_vip": False,
            "amount_usd": 78.50,
            "category": "RETAIL",
            "card_bin": "414720",
            "cvv_match": True,
            "claimed_os_browser": "macOS 15 / Safari 18",
            "webgl_gpu_renderer": "ANGLE (Apple M3)",
            "screen_resolution": "1920x1080",
            "system_lang": "en-US",
            "timezone": "America/Chicago",
            "fingerprint_consistency": "CONSISTENT",
            "ip_type": "RESIDENTIAL_ISP",
            "isp_name": "Comcast Residential",
            "asn": "AS7922",
            "vpn_or_datacenter_asn": False,
            "tcp_rtt_contradiction": False,
            "city": "Chicago",
            "form_fill_duration_ms": 6800,
            "mouse_movement_entropy": 0.81,
            "scroll_count": 5,
            "typing_cadence_wpm": 54.0,
            "cc_field_input_method": "TYPED_NATURAL",
            "paste_detected_on_cc": False,
            "active_call_detected": False,
            "ground_truth_label": {"is_fraud": False, "is_vip_burst": False},
        },
        "obvious_bot": {
            "event_type": "CHECKOUT",
            "device_id": f"dev_bot_{uid_suffix}",
            "user_id": f"user_bot_{uid_suffix}",
            "account_age_days": 2,
            "is_vip": False,
            "amount_usd": 210.00,
            "category": "DIGITAL_GIFT_CARD",
            "card_bin": "542418",
            "cvv_match": False,
            "claimed_os_browser": "Windows 10 / Chrome 90",
            "webgl_gpu_renderer": "Google SwiftShader (Linux Server)",
            "screen_resolution": "800x600",
            "system_lang": "en-US",
            "timezone": "UTC",
            "fingerprint_consistency": "CONTRADICTION",
            "ip_type": "DATACENTER_ASN",
            "isp_name": "AS14061 DigitalOcean",
            "asn": "AS14061",
            "vpn_or_datacenter_asn": True,
            "tcp_rtt_contradiction": True,
            "city": "Frankfurt",
            "form_fill_duration_ms": 95,
            "mouse_movement_entropy": 0.0,
            "scroll_count": 0,
            "typing_cadence_wpm": 0.0,
            "cc_field_input_method": "PROGRAMMATIC_AUTOFILL",
            "paste_detected_on_cc": True,
            "active_call_detected": False,
            "ground_truth_label": {"is_fraud": True, "is_vip_burst": False},
        },
        "gray_zone": {
            "event_type": "CHECKOUT",
            "device_id": f"dev_gray_{uid_suffix}",
            "user_id": f"user_gray_{uid_suffix}",
            "account_age_days": 240,
            "is_vip": False,
            "amount_usd": 620.00,
            "category": "DIGITAL_GIFT_CARD",
            "card_bin": "414720",
            "cvv_match": True,
            "claimed_os_browser": "Windows 11 / Chrome 131",
            "webgl_gpu_renderer": "ANGLE (NVIDIA GeForce RTX 3060)",
            "screen_resolution": "1920x1080",
            "system_lang": "en-US",
            "timezone": "America/New_York",
            "fingerprint_consistency": "CONSISTENT",
            "ip_type": "RESIDENTIAL_ISP",
            "isp_name": "Verizon Fios",
            "asn": "AS701",
            "vpn_or_datacenter_asn": False,
            "tcp_rtt_contradiction": False,
            "city": "New York",
            "form_fill_duration_ms": 5200,
            "mouse_movement_entropy": 0.55,
            "scroll_count": 3,
            "typing_cadence_wpm": 48.0,
            "cc_field_input_method": "TYPED_NATURAL",
            "paste_detected_on_cc": False,
            "active_call_detected": False,
            "ground_truth_label": {"is_fraud": False, "is_vip_burst": False},
        },
        "ato_kill_chain": {
            "event_type": "CHECKOUT",
            "device_id": "dev_99482_x",
            "user_id": "user_771",
            "account_age_days": 1460,
            "is_vip": True,
            "amount_usd": 185.00,
            "category": "DIGITAL_GIFT_CARD",
            "card_bin": "414720",
            "cvv_match": True,
            "claimed_os_browser": "Windows 11 / Chrome 131",
            "webgl_gpu_renderer": "ANGLE (NVIDIA GeForce RTX 3060)",
            "screen_resolution": "1920x1080",
            "system_lang": "en-US",
            "timezone": "America/Chicago",
            "fingerprint_consistency": "CONSISTENT",
            "ip_type": "RESIDENTIAL_ISP_ROTATING_PROXY",
            "isp_name": "Verizon_Residential",
            "asn": "AS701",
            "vpn_or_datacenter_asn": False,
            "tcp_rtt_contradiction": False,
            "city": "Chicago",
            "form_fill_duration_ms": 1850,
            "mouse_movement_entropy": 0.21,
            "scroll_count": 1,
            "typing_cadence_wpm": 18.0,
            "cc_field_input_method": "COPY_PASTE_DETECTED",
            "paste_detected_on_cc": True,
            "active_call_detected": False,
            "ground_truth_label": {
                "is_fraud": True,
                "is_vip_burst": False,
                "expected_taxonomy": "ATO_PROXY_KILL_CHAIN",
                "scenario_id": 1,
            },
        },
        "first_timer_stealth_bot": {
            "event_type": "CHECKOUT",
            "device_id": f"dev_new_stealth_{uid_suffix}",
            "user_id": f"user_new_bot_{uid_suffix}",
            "account_age_days": 1,
            "is_vip": False,
            "amount_usd": 120.00,
            "category": "ELECTRONICS",
            "card_bin": "414720",
            "cvv_match": True,
            "claimed_os_browser": "iOS 18.1 / Safari Mobile",
            "webgl_gpu_renderer": "Google SwiftShader (Linux Server)",
            "screen_resolution": "800x600",
            "system_lang": "en-US",
            "timezone": "UTC",
            "fingerprint_consistency": "CONTRADICTION",
            "ip_type": "DATACENTER_ASN",
            "isp_name": "AS14061 DigitalOcean",
            "asn": "AS14061",
            "vpn_or_datacenter_asn": True,
            "tcp_rtt_contradiction": True,
            "city": "Ashburn",
            "form_fill_duration_ms": 110,
            "mouse_movement_entropy": 0.0,
            "scroll_count": 0,
            "typing_cadence_wpm": 0.0,
            "cc_field_input_method": "PROGRAMMATIC_AUTOFILL",
            "paste_detected_on_cc": False,
            "active_call_detected": False,
            "ground_truth_label": {
                "is_fraud": True,
                "is_vip_burst": False,
                "expected_taxonomy": "FIRST_TIMER_STEALTH_BOT",
                "scenario_id": 2,
            },
        },
        "bin_testing_ring": {
            "event_type": "CVV_FAIL",
            "device_id": f"dev_bin_{uid_suffix}",
            "user_id": f"user_bin_{uid_suffix}",
            "account_age_days": 30,
            "is_vip": False,
            "amount_usd": 1.50,
            "category": "MICRO_AUTH",
            "card_bin": "414720",
            "cvv_match": False,
            "claimed_os_browser": "Windows 11 / Chrome 131",
            "webgl_gpu_renderer": "ANGLE (Intel Iris Xe)",
            "screen_resolution": "1920x1080",
            "system_lang": "en-US",
            "timezone": "America/New_York",
            "fingerprint_consistency": "CONSISTENT",
            "ip_type": "RESIDENTIAL_ISP",
            "isp_name": "Comcast Residential",
            "asn": "AS7922",
            "vpn_or_datacenter_asn": False,
            "tcp_rtt_contradiction": False,
            "city": "Miami",
            "form_fill_duration_ms": 950,
            "mouse_movement_entropy": 0.14,
            "scroll_count": 0,
            "typing_cadence_wpm": 15.0,
            "cc_field_input_method": "COPY_PASTE_DETECTED",
            "paste_detected_on_cc": True,
            "active_call_detected": False,
            "ground_truth_label": {
                "is_fraud": True,
                "is_vip_burst": False,
                "expected_taxonomy": "BIN_TESTING_RING",
                "scenario_id": 3,
            },
        },
        "vip_burst": {
            "event_type": "CHECKOUT",
            "device_id": f"dev_vip_{uid_suffix}",
            "user_id": f"user_vip_{uid_suffix}",
            "account_age_days": 980,
            "is_vip": True,
            "amount_usd": 160.00,
            "category": "RETAIL",
            "card_bin": "414720",
            "cvv_match": True,
            "claimed_os_browser": "macOS 15 / Safari 18",
            "webgl_gpu_renderer": "ANGLE (Apple M3)",
            "screen_resolution": "2560x1600",
            "system_lang": "en-US",
            "timezone": "Asia/Jerusalem",
            "fingerprint_consistency": "CONSISTENT",
            "ip_type": "RESIDENTIAL_ISP",
            "isp_name": "Bezeq",
            "asn": "AS8551",
            "vpn_or_datacenter_asn": False,
            "tcp_rtt_contradiction": False,
            "city": "Tel Aviv",
            "form_fill_duration_ms": 5800,
            "mouse_movement_entropy": 0.84,
            "scroll_count": 6,
            "typing_cadence_wpm": 62.0,
            "cc_field_input_method": "TYPED_NATURAL",
            "paste_detected_on_cc": False,
            "active_call_detected": False,
            "ground_truth_label": {
                "is_fraud": False,
                "is_vip_burst": True,
                "expected_taxonomy": "CLEAN_VIP_BURST",
                "scenario_id": 4,
            },
        },
        "clean_first_timer": {
            "event_type": "CHECKOUT",
            "device_id": f"dev_first_clean_{uid_suffix}",
            "user_id": f"user_first_clean_{uid_suffix}",
            "account_age_days": 0,
            "is_vip": False,
            "amount_usd": 95.00,
            "category": "RETAIL",
            "card_bin": "414720",
            "cvv_match": True,
            "claimed_os_browser": "iOS 18.1 / Safari Mobile",
            "webgl_gpu_renderer": "Apple GPU",
            "screen_resolution": "1179x2556",
            "system_lang": "en-US",
            "timezone": "Asia/Jerusalem",
            "fingerprint_consistency": "CONSISTENT",
            "ip_type": "MOBILE_5G",
            "isp_name": "Cellcom 5G",
            "asn": "AS1680",
            "vpn_or_datacenter_asn": False,
            "tcp_rtt_contradiction": False,
            "city": "Tel Aviv",
            "form_fill_duration_ms": 9400,
            "mouse_movement_entropy": 0.86,
            "scroll_count": 7,
            "typing_cadence_wpm": 44.0,
            "cc_field_input_method": "TYPED_NATURAL",
            "paste_detected_on_cc": False,
            "active_call_detected": False,
            "ground_truth_label": {
                "is_fraud": False,
                "is_vip_burst": False,
                "expected_taxonomy": "CLEAN_FIRST_TIMER",
                "scenario_id": 5,
            },
        },
        "coerced_app_scam": {
            "event_type": "CHECKOUT",
            "device_id": f"dev_scam_{uid_suffix}",
            "user_id": f"user_scam_{uid_suffix}",
            "account_age_days": 720,
            "is_vip": False,
            "amount_usd": 750.00,
            "category": "DIGITAL_GIFT_CARD",
            "card_bin": "414720",
            "cvv_match": True,
            "claimed_os_browser": "Windows 11 / Chrome 131",
            "webgl_gpu_renderer": "ANGLE (Intel UHD Graphics)",
            "screen_resolution": "1920x1080",
            "system_lang": "en-US",
            "timezone": "America/New_York",
            "fingerprint_consistency": "CONSISTENT",
            "ip_type": "RESIDENTIAL_ISP",
            "isp_name": "Comcast Residential",
            "asn": "AS7922",
            "vpn_or_datacenter_asn": False,
            "tcp_rtt_contradiction": False,
            "city": "Boston",
            "form_fill_duration_ms": 45000,
            "mouse_movement_entropy": 0.32,
            "scroll_count": 4,
            "typing_cadence_wpm": 16.0,
            "cc_field_input_method": "COPY_PASTE_DETECTED",
            "paste_detected_on_cc": True,
            "active_call_detected": True,
            "ground_truth_label": {
                "is_fraud": True,
                "is_vip_burst": False,
                "expected_taxonomy": "COERCED_APP_SCAM",
            },
        },
    }
    if profile not in presets:
        raise ValueError(f"Unknown event profile {profile!r}")

    cfg = dict(presets[profile])
    cfg.update(overrides)

    biometrics: dict[str, Any] = {
        "form_fill_duration_ms": cfg["form_fill_duration_ms"],
        "mouse_movement_entropy": cfg["mouse_movement_entropy"],
        "scroll_count": cfg["scroll_count"],
        "typing_cadence_wpm": cfg["typing_cadence_wpm"],
        "paste_detected_on_cc": cfg["paste_detected_on_cc"],
    }
    if use_aliases:
        biometrics["cc_input_method"] = cfg["cc_field_input_method"]
        biometrics["active_voice_call"] = cfg["active_call_detected"]
    else:
        biometrics["cc_field_input_method"] = cfg["cc_field_input_method"]
        biometrics["active_call_detected"] = cfg["active_call_detected"]

    event = {
        "event_id": cfg.get("event_id", f"evt_{profile}_{uid_suffix}"),
        "timestamp_epoch_ms": cfg.get("timestamp_epoch_ms", BASE_EPOCH_MS),
        "device_id": cfg["device_id"],
        "event_type": cfg["event_type"],
        "user_context": {
            "user_id": cfg["user_id"],
            "account_age_days": cfg["account_age_days"],
            "is_vip": cfg["is_vip"],
        },
        "transaction": {
            "amount_usd": cfg["amount_usd"],
            "category": cfg["category"],
            "card_bin": cfg["card_bin"],
            "cvv_match": cfg["cvv_match"],
        },
        "cold_start_telemetry": {
            "device_fingerprint": {
                "claimed_os_browser": cfg["claimed_os_browser"],
                "webgl_gpu_renderer": cfg["webgl_gpu_renderer"],
                "screen_resolution": cfg["screen_resolution"],
                "system_lang": cfg["system_lang"],
                "timezone": cfg["timezone"],
                "fingerprint_consistency": cfg["fingerprint_consistency"],
            },
            "network_pipe": {
                "ip_type": cfg["ip_type"],
                "isp_name": cfg["isp_name"],
                "asn": cfg["asn"],
                "vpn_or_datacenter_asn": cfg["vpn_or_datacenter_asn"],
                "tcp_rtt_contradiction": cfg["tcp_rtt_contradiction"],
                "city": cfg["city"],
            },
            "behavioral_biometrics": biometrics,
        },
    }
    if "ground_truth_label" in cfg and cfg["ground_truth_label"] is not None:
        event["ground_truth_label"] = cfg["ground_truth_label"]
    return event


def check_valid_decision_slots(decision: dict[str, Any]) -> None:
    """Assert q0-q3 belong to exact frozen enum sets."""
    slots = decision["decision_slots"] if "decision_slots" in decision else decision
    assert set(slots.keys()) == {"q0", "q1", "q2", "q3"}
    assert isinstance(slots["q0"], str) and slots["q0"] in VALID_Q0
    assert isinstance(slots["q1"], str) and slots["q1"] in VALID_Q1
    assert isinstance(slots["q2"], str) and slots["q2"] in VALID_Q2
    assert isinstance(slots["q3"], str) and slots["q3"] in VALID_Q3


def check_all_11_kpis_within_threshold(kpi_payload: dict[str, Any]) -> None:
    """Authoritative oracle verifying all 11 KPI thresholds and FinOps structure."""
    assert kpi_payload["total_events"] > 0
    finops = kpi_payload["finops"]
    for key in (
        "gpu_cost_saved_usd",
        "gpu_saved_pct",
        "vip_revenue_rescued_usd",
        "fraud_blocked_usd",
        "cold_routed_pct",
    ):
        assert key in finops and finops[key] is not None

    raw_kpis = kpi_payload["kpis"]
    assert len(raw_kpis) == 11, f"Expected 11 KPIs, got {len(raw_kpis)}"
    by_id: dict[int, dict[str, Any]] = {
        int(metric["kpi_id"]): metric for metric in raw_kpis.values()
    }
    assert set(by_id.keys()) == set(range(1, 12))

    # 1. CPU Fast-Path Latency: p50 <= 1.5 ms, p99 <= 2.5 ms
    k1 = by_id[1]
    assert k1["value"] is not None and k1["value"] <= 1.5, f"KPI #1 p50={k1['value']}"
    assert k1["secondary_value"] is not None and k1["secondary_value"] <= 2.5, (
        f"KPI #1 p99={k1['secondary_value']}"
    )

    # 2. GPU Smart-Path Latency: p50 <= 13.0 ms, p99 <= 18.5 ms
    k2 = by_id[2]
    assert k2["value"] is not None and k2["value"] <= 13.0, f"KPI #2 p50={k2['value']}"
    assert k2["secondary_value"] is not None and k2["secondary_value"] <= 18.5, (
        f"KPI #2 p99={k2['secondary_value']}"
    )

    # 3. Blended End-to-End Pipeline SLA: p95 <= 6.0 ms, p99 < 20.0 ms
    k3 = by_id[3]
    assert k3["value"] is not None and k3["value"] <= 6.0, f"KPI #3 p95={k3['value']}"
    assert k3["secondary_value"] is not None and k3["secondary_value"] < 20.0, (
        f"KPI #3 p99={k3['secondary_value']}"
    )

    # 4. Zero-Day Policy Deployment TTL: < 5.0 seconds
    k4 = by_id[4]
    assert k4["value"] is not None
    ttl_limit = 5000.0 if "ms" in str(k4.get("unit", "")).lower() else 5.0
    assert 0.0 <= k4["value"] < ttl_limit, f"KPI #4 ttl={k4['value']} ({k4.get('unit')})"

    # 5. Fraud Detection Rate (Value-Weighted Recall): >= 96.5%
    k5 = by_id[5]
    assert k5["value"] is not None and k5["value"] >= 96.5, f"KPI #5={k5['value']}"

    # 6. False Positive Rate (Customer Insult Rate): <= 0.40%
    k6 = by_id[6]
    assert k6["value"] is not None and k6["value"] <= 0.40, f"KPI #6={k6['value']}"

    # 7. VIP High-Velocity Rescue Rate: 100% across demo scenarios (>= 95.0% benchmark)
    k7 = by_id[7]
    assert k7["value"] is not None and k7["value"] == 100.0, f"KPI #7={k7['value']}"

    # 8. First-Timer Cold-Start Precision: >= 94.0%
    k8 = by_id[8]
    assert k8["value"] is not None and k8["value"] >= 94.0, f"KPI #8={k8['value']}"

    # 9. CPU Fast-Path Offload Ratio (GPU Saved): 80.0% - 85.0%
    k9 = by_id[9]
    assert k9["value"] is not None and 80.0 <= k9["value"] <= 85.0, (
        f"KPI #9={k9['value']}"
    )

    # 10. Repeat-Attack Quarantine Shielding: 100% after Txn #1
    k10 = by_id[10]
    assert k10["value"] is not None and k10["value"] == 100.0, f"KPI #10={k10['value']}"

    # 11. Hot-Graph Memory Efficiency: 88.0% - 92.0% Cold Routed
    k11 = by_id[11]
    assert k11["value"] is not None and 88.0 <= k11["value"] <= 92.0, (
        f"KPI #11={k11['value']}"
    )


def prime_returning_device(
    target: Any,
    device_id: str,
    *,
    user_id: str = "user_prime_1",
    base_ts: int = BASE_EPOCH_MS,
    count: int = 1,
) -> list[dict[str, Any]]:
    """Ingest prior clean events so device_seen_count > 1 without triggering velocity spike."""
    results: list[dict[str, Any]] = []
    is_http = hasattr(target, "post")
    for idx in range(count):
        ev = build_raw_event(
            "clean_returning",
            event_id=f"evt_prime_{device_id}_{idx}",
            device_id=device_id,
            user_id=user_id,
            timestamp_epoch_ms=base_ts + idx * 1000,
        )
        if is_http:
            resp = target.post("/api/events/ingest", json=ev)
            assert resp.status_code == 200
            results.append(resp.json())
        else:
            scored = target.score_event(RawBehaviorEvent.model_validate(ev))
            results.append(scored.model_dump(mode="json", by_alias=True))
    return results


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Resolve target repository root."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def venv_python(repo_root: Path) -> Path:
    """Resolve virtual environment Python executable."""
    return repo_root / ".venv" / "bin" / "python"


@pytest.fixture
def api_client() -> Generator[Any, None, None]:
    """Provide an isolated FastAPI TestClient with automatic pre/post reset."""
    from fastapi.testclient import TestClient

    from backend.main import app
    from monitoring_app.app import app as monitoring_app

    assert monitoring_app is not None

    with TestClient(app) as client:
        client.post("/api/stream/stop")
        client.post("/api/reset")
        try:
            yield client
        finally:
            client.post("/api/stream/stop")
            client.post("/api/reset")


@pytest.fixture
def isolated_engine() -> Any:
    """Provide a fresh isolated DiffusionGemmaEngine instance per test."""
    from backend.diffusion_gemma_engine import DiffusionGemmaEngine

    return DiffusionGemmaEngine()


@pytest.fixture
def make_raw_event() -> Callable[..., dict[str, Any]]:
    """Return the opaque-box RawBehaviorEvent JSON dict factory."""
    return build_raw_event


@pytest.fixture
def assert_valid_decision_slots() -> Callable[[dict[str, Any]], None]:
    """Return validator asserting q0-q3 belong to frozen enums."""
    return check_valid_decision_slots


@pytest.fixture
def assert_all_11_kpis_within_threshold() -> Callable[[dict[str, Any]], None]:
    """Return oracle verifying all 11 KPI thresholds in PROJECT.md."""
    return check_all_11_kpis_within_threshold


@pytest.fixture
def run_shell_dry_run(
    repo_root: Path, tmp_path: Path
) -> Callable[..., subprocess.CompletedProcess[str]]:
    """Run bash -n and DRY_RUN=true invocation with mocked cloud CLIs on PATH."""

    def _runner(
        script_name: str,
        env_overrides: dict[str, str] | None = None,
        extra_args: list[str] | None = None,
        mock_gcloud_fail: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        script_path = repo_root / script_name
        syntax = subprocess.run(
            ["bash", "-n", str(script_path)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax.returncode == 0, f"bash -n failed for {script_name}: {syntax.stderr}"

        stub_dir = tmp_path / f"stubs_{script_name}_{uuid.uuid4().hex[:6]}"
        stub_dir.mkdir(parents=True, exist_ok=True)
        gcloud_body = (
            "#!/usr/bin/env bash\n"
            "echo \"[mock-gcloud] $*\"\n"
            + (
                'if [[ "$*" == *"delete"* || "$*" == *"cancel"* || "$*" == *"drain"* ]]; then exit 1; fi\n'
                if mock_gcloud_fail
                else ""
            )
            + "exit 0\n"
        )
        for tool in ("gcloud", "docker", "bq", "gsutil", "cbt"):
            tool_path = stub_dir / tool
            tool_path.write_text(
                gcloud_body if tool == "gcloud" else f"#!/usr/bin/env bash\necho \"[mock-{tool}] $*\"\nexit 0\n",
                encoding="utf-8",
            )
            tool_path.chmod(0o755)

        env = os.environ.copy()
        env["PATH"] = f"{stub_dir}:{env.get('PATH', '')}"
        env["DRY_RUN"] = "true"
        env["GOOGLE_APPLICATION_CREDENTIALS"] = ""
        if env_overrides:
            for k, v in env_overrides.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v

        cmd = ["bash", str(script_path)]
        if extra_args:
            cmd.extend(extra_args)

        return subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    return _runner
