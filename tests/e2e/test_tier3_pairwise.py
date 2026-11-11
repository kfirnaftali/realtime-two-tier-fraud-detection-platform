"""Tier 3 E2E Tests: Cross-Feature Pairwise & Integration Combinations (24 cases: T3-PW-01 .. T3-PW-24)."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fraud_platform.schemas import (
    CanonicalFraudPayload,
    InlineAction,
    RawBehaviorEvent,
    RiskSeverityTier,
    StorageRouting,
    TaxonomyCode,
)
from models.lgbm_trainer import LGBMTriageScorer
from tests.e2e.conftest import (
    BASE_EPOCH_MS,
    get_perm,
    is_gpu_invoked,
    prime_returning_device,
)


def test_t3_pw_01_window_multi_user_spike_overrides_low_lgbm_cpu_approve(
    make_raw_event: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T3-PW-01 (F04 x F07): Returning device with p_fraud < 0.05 AND distinct_users==3 forks to Smart-Path."""
    from backend.diffusion_gemma_engine import DiffusionGemmaEngine

    monkeypatch.setattr(LGBMTriageScorer, "predict_proba", lambda self, p: 0.02)
    monkeypatch.setattr(LGBMTriageScorer, "predict_proba_vector", lambda self, v: 0.02)
    monkeypatch.setattr(LGBMTriageScorer, "score_payload", lambda self, p: 0.02)

    engine = DiffusionGemmaEngine()
    dev_id = "dev_pw_01"
    for idx, uid in enumerate(["u1", "u2", "u3", "u1"]):
        ev = RawBehaviorEvent.model_validate(
            make_raw_event(
                "clean_returning",
                device_id=dev_id,
                user_id=uid,
                event_type="LOGIN_OK" if idx < 3 else "CHECKOUT",
                timestamp_epoch_ms=BASE_EPOCH_MS + idx * 4_000,
            )
        )
        dec = engine.score_event(ev).model_dump(mode="json", by_alias=True)
    assert dec["canonical_payload"]["device_seen_count"] == 4
    assert get_perm(dec, "device_id#user_id_distinct_count") == 3
    assert is_gpu_invoked(dec) is True


def test_t3_pw_02_bin_velocity_cvv_failures_fork_to_bin_testing_ring(
    isolated_engine: Any, make_raw_event: Any
) -> None:
    """T3-PW-02 (F04 x F07 x F08): Rapid $1-$2 events across 2 BINs + 75% CVV fail + paste -> BIN_TESTING_RING."""
    dev_id = "dev_pw_02"
    seq = [
        ("414720", False, "CVV_FAIL", 1.00),
        ("414720", False, "CVV_FAIL", 1.50),
        ("453201", False, "CVV_FAIL", 1.25),
        ("453201", True, "CHECKOUT", 2.00),
    ]
    last = None
    for idx, (card_bin, cvv_ok, etype, amt) in enumerate(seq):
        isolated_engine.quarantine_store.clear()
        ev = RawBehaviorEvent.model_validate(
            make_raw_event(
                "bin_testing_ring",
                device_id=dev_id,
                user_id="u_pw_02",
                card_bin=card_bin,
                cvv_match=cvv_ok,
                event_type=etype,
                amount_usd=amt,
                paste_detected_on_cc=True,
                timestamp_epoch_ms=BASE_EPOCH_MS + idx * 3_000,
            )
        )
        last = isolated_engine.score_event(ev).model_dump(mode="json", by_alias=True)
    assert last is not None
    assert last["decision_slots"]["q2"] == TaxonomyCode.BIN_TESTING_RING.value
    assert last["decision_slots"]["q3"] == StorageRouting.HOT_GRAPH_QUARANTINE.value


def test_t3_pw_03_quarantine_within_same_5m_window_blocks_attempt_6_before_ml(
    api_client: Any,
) -> None:
    """T3-PW-03 (F05 x F04): Device quarantined on event #5 blocks #6 in same 5m window before ML."""
    s1 = api_client.post("/api/scenarios/1/trigger").json()
    assert any(
        d["decision_slots"]["q3"] == StorageRouting.HOT_GRAPH_QUARANTINE.value
        for d in s1["decisions"]
    )
    follow = api_client.post("/api/scenarios/1/trigger?followup=true").json()
    d6 = follow["decisions"][-1]
    assert d6["quarantine_hit"] is True
    assert d6["cpu_offloaded"] is True
    assert is_gpu_invoked(d6) is False
    assert d6["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value


def test_t3_pw_04_20_repeat_quarantine_hits_cpu_latency_and_offload(
    api_client: Any, make_raw_event: Any
) -> None:
    """T3-PW-04 (F05 x F02 x F14): 20 repeat attempts from quarantined device -> 100% CPU block & fast SLA."""
    dev_id = "dev_pw_04"
    api_client.post(
        "/api/events/ingest",
        json=make_raw_event("first_timer_stealth_bot", device_id=dev_id),
    )
    latencies: list[float] = []
    for i in range(20):
        dec = api_client.post(
            "/api/events/ingest",
            json=make_raw_event(
                "clean_returning",
                device_id=dev_id,
                timestamp_epoch_ms=BASE_EPOCH_MS + (i + 1) * 1_000,
            ),
        ).json()
        assert dec["quarantine_hit"] is True
        assert is_gpu_invoked(dec) is False
        latencies.append(float(dec["latency_breakdown_ms"]["total_ms"]))

    assert float(np.percentile(latencies, 50)) <= 1.5
    assert float(np.percentile(latencies, 99)) <= 2.5


def test_t3_pw_05_first_timer_extreme_high_score_still_routes_to_smart_path(
    make_raw_event: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T3-PW-05 (F06 x F07 x F08): First-timer with p_fraud > 0.95 still forks to Smart-Path."""
    from backend.diffusion_gemma_engine import DiffusionGemmaEngine

    monkeypatch.setattr(LGBMTriageScorer, "predict_proba", lambda self, p: 0.98)
    monkeypatch.setattr(LGBMTriageScorer, "predict_proba_vector", lambda self, v: 0.98)
    monkeypatch.setattr(LGBMTriageScorer, "score_payload", lambda self, p: 0.98)

    engine = DiffusionGemmaEngine()
    dec = engine.score_event(
        RawBehaviorEvent.model_validate(make_raw_event("clean_first_timer"))
    ).model_dump(mode="json", by_alias=True)
    assert dec["canonical_payload"]["is_first_time_device"] is True
    assert is_gpu_invoked(dec) is True
    assert dec["decision_slots"]["q1"] == InlineAction.APPROVE.value


def test_t3_pw_06_vip_high_velocity_overrides_lgbm_false_positive(
    api_client: Any, make_raw_event: Any
) -> None:
    """T3-PW-06 (F06 x F08): 4 rapid VIP txns (p_fraud > 0.65) + clean 3-pillars -> CLEAN_VIP_BURST APPROVE."""
    dev_id = "dev_pw_06"
    last = None
    for i in range(4):
        last = api_client.post(
            "/api/events/ingest",
            json=make_raw_event(
                "vip_burst",
                device_id=dev_id,
                user_id="user_vip_pw06",
                amount_usd=160.0,
                timestamp_epoch_ms=BASE_EPOCH_MS + i * 20_000,
            ),
        ).json()
    assert last is not None
    assert last["canonical_payload"]["in_worker_lgbm_triage"]["p_fraud_score"] > 0.65
    assert last["decision_slots"] == {
        "q0": RiskSeverityTier.LOW.value,
        "q1": InlineAction.APPROVE.value,
        "q2": TaxonomyCode.CLEAN_VIP_BURST.value,
        "q3": StorageRouting.COLD_DISPUTE_ARCHIVE.value,
    }


def test_t3_pw_07_q3_sinks_quarantine_vs_watch_vs_cold_behavior(
    api_client: Any, make_raw_event: Any
) -> None:
    """T3-PW-07 (F08 x F09): Compare q3 sinks: QUARANTINE blocks next, WATCH allows, COLD keeps unquarantined."""
    # 1. Quarantine
    d_q = "dev_pw07_quarantine"
    api_client.post(
        "/api/events/ingest",
        json=make_raw_event("first_timer_stealth_bot", device_id=d_q),
    )
    next_q = api_client.post(
        "/api/events/ingest",
        json=make_raw_event("clean_returning", device_id=d_q, timestamp_epoch_ms=BASE_EPOCH_MS + 5_000),
    ).json()
    assert next_q["quarantine_hit"] is True

    # 2. Watch
    d_w = "dev_pw07_watch"
    prime_returning_device(api_client, d_w, user_id="u_pw07_w", count=1)
    r_w = api_client.post(
        "/api/events/ingest",
        json=make_raw_event("coerced_app_scam", device_id=d_w, user_id="u_pw07_w", timestamp_epoch_ms=BASE_EPOCH_MS + 5_000),
    ).json()
    assert r_w["decision_slots"]["q3"] == StorageRouting.HOT_GRAPH_WATCH.value
    next_w = api_client.post(
        "/api/events/ingest",
        json=make_raw_event("clean_returning", device_id=d_w, user_id="u_pw07_w", timestamp_epoch_ms=BASE_EPOCH_MS + 10_000),
    ).json()
    assert next_w["quarantine_hit"] is False

    # 3. Cold archive
    d_c = "dev_pw07_cold"
    r_c = api_client.post(
        "/api/events/ingest", json=make_raw_event("clean_first_timer", device_id=d_c)
    ).json()
    assert r_c["decision_slots"]["q3"] == StorageRouting.COLD_DISPUTE_ARCHIVE.value
    assert d_c not in json.dumps(api_client.get("/api/quarantine").json())


def test_t3_pw_08_zero_day_policy_intercepts_low_score_gift_card(
    api_client: Any, make_raw_event: Any
) -> None:
    """T3-PW-08 (F10 x F07): Zero-Day NL rule on DIGITAL_GIFT_CARD > $100 intercepts p_fraud < 0.05."""
    dev_id = "dev_pw_08"
    prime_returning_device(api_client, dev_id, user_id="u_pw08", count=1)
    api_client.post(
        "/api/policies",
        json={"rule_text": "Block DIGITAL_GIFT_CARD over $100", "action": "BLOCK_AND_LOCK"},
    )
    dec = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning",
            device_id=dev_id,
            user_id="u_pw08",
            category="DIGITAL_GIFT_CARD",
            amount_usd=145.0,
            timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
        ),
    ).json()
    assert dec["canonical_payload"]["in_worker_lgbm_triage"]["p_fraud_score"] < 0.05
    assert dec["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value


def test_t3_pw_09_zero_day_quarantine_persists_after_policy_deleted(
    api_client: Any, make_raw_event: Any
) -> None:
    """T3-PW-09 (F10 x F05): Event quarantined by Zero-Day rule stays blocked at Stage 0 after policy delete."""
    pol = api_client.post(
        "/api/policies",
        json={"rule_text": "Block DIGITAL_GIFT_CARD over $100", "action": "BLOCK_AND_LOCK"},
    ).json()["policy"]
    dev_id = "dev_pw_09"
    d1 = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_first_timer",
            device_id=dev_id,
            category="DIGITAL_GIFT_CARD",
            amount_usd=180.0,
        ),
    ).json()
    assert d1["decision_slots"]["q3"] == StorageRouting.HOT_GRAPH_QUARANTINE.value

    api_client.delete(f"/api/policies/{pol['policy_id']}")
    d2 = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning",
            device_id=dev_id,
            category="RETAIL",
            amount_usd=25.0,
            timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
        ),
    ).json()
    assert d2["quarantine_hit"] is True
    assert d2["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value


def test_t3_pw_10_policy_post_updates_response_ttl_and_kpi_4(api_client: Any) -> None:
    """T3-PW-10 (F10 x F14): POST /api/policies updates both response propagation_ttl_ms and KPI #4."""
    p_resp = api_client.post(
        "/api/policies",
        json={"rule_text": "Block amount_usd > 900"},
    ).json()
    assert 0.0 <= p_resp["propagation_ttl_ms"] < 5000.0
    by_id = {int(m["kpi_id"]): m for m in api_client.get("/api/kpis").json()["kpis"].values()}
    k4 = by_id[4]
    assert k4["value"] is not None
    ttl_limit = 5000.0 if "ms" in str(k4.get("unit", "")).lower() else 5.0
    assert 0.0 <= k4["value"] < ttl_limit


def test_t3_pw_11_master_plan_aliases_match_canonical_coerced_scam(
    api_client: Any, make_raw_event: Any
) -> None:
    """T3-PW-11 (F11 x F04): MASTER_PLAN §8 aliases yield identical COERCED_APP_SCAM verdict."""
    # Also verify WindowPermutations accepts session_kill_chain_sequence
    payload_with_alias = CanonicalFraudPayload.model_validate(
        {
            "event_id": "evt_alias_pw11",
            "timestamp_epoch_ms": BASE_EPOCH_MS,
            "device_id": "dev_alias_pw11",
            "is_first_time_device": False,
            "user_context": {"user_id": "u_alias", "account_age_days": 500, "is_vip": False},
            "transaction": {"amount_usd": 500.0, "category": "DIGITAL_GIFT_CARD", "card_bin": "414720", "cvv_match": True},
            "dataflow_5m_window_permutations": {
                "txns_count_5m": 1,
                "device_id#user_id_distinct_count": 1,
                "card_bin#device_id_distinct_count": 1,
                "prior_cvv_failures_5m": 0,
                "geo_asn#device_id_hops": ["Boston/Comcast"],
                "session_kill_chain_sequence": "LOGIN_OK -> CHECKOUT",
            },
            "cold_start_telemetry": make_raw_event("coerced_app_scam", use_aliases=True)["cold_start_telemetry"],
            "in_worker_lgbm_triage": {"p_fraud_score": 0.25, "routing_reason": "TEST"},
        }
    )
    assert payload_with_alias.dataflow_5m_window_permutations.session_event_sequence == "LOGIN_OK -> CHECKOUT"

    d_can = api_client.post(
        "/api/events/ingest",
        json=make_raw_event("coerced_app_scam", device_id="dev_pw11_c", use_aliases=False),
    ).json()
    d_ali = api_client.post(
        "/api/events/ingest",
        json=make_raw_event("coerced_app_scam", device_id="dev_pw11_a", use_aliases=True),
    ).json()
    assert d_can["decision_slots"] == d_ali["decision_slots"]
    assert d_ali["decision_slots"]["q2"] == TaxonomyCode.COERCED_APP_SCAM.value


def test_t3_pw_12_500_event_stream_hits_kpi9_and_kpi11_ranges(api_client: Any) -> None:
    """T3-PW-12 (F12 x F14 x F02): 500-event synthetic stream achieves KPI #9 (80-85%) and KPI #11 (88-92%)."""
    from load_generator import generate_stream_batch

    events = generate_stream_batch(count=500, seed=42)
    resp = api_client.post("/api/events/ingest", json=events)
    assert resp.status_code == 200
    by_id = {int(m["kpi_id"]): m for m in api_client.get("/api/kpis").json()["kpis"].values()}
    assert 80.0 <= by_id[9]["value"] <= 85.0
    assert 88.0 <= by_id[11]["value"] <= 92.0


def test_t3_pw_13_scenario1_plus_attempt6_yields_100_pct_quarantine_shielding(
    api_client: Any,
) -> None:
    """T3-PW-13 (F13 x F05 x F14): Scenario 1 + Attempt #6 yields KPI #10 == 100.0%."""
    api_client.post("/api/scenarios/1/trigger")
    api_client.post("/api/scenarios/1/trigger?followup=true")
    by_id = {int(m["kpi_id"]): m for m in api_client.get("/api/kpis").json()["kpis"].values()}
    assert by_id[10]["value"] == 100.0


def test_t3_pw_14_scenario4_updates_kpi7_and_640_vip_revenue(api_client: Any) -> None:
    """T3-PW-14 (F13 x F14): Scenario 4 sets KPI #7 == 100.0% and credits $640.00 rescued."""
    api_client.post("/api/scenarios/4/trigger")
    kpis = api_client.get("/api/kpis").json()
    by_id = {int(m["kpi_id"]): m for m in kpis["kpis"].values()}
    assert by_id[7]["value"] == 100.0
    assert kpis["finops"]["vip_revenue_rescued_usd"] >= 640.0


def test_t3_pw_15_scenarios_1_2_3_yield_high_recall_and_fraud_blocked_usd(
    api_client: Any,
) -> None:
    """T3-PW-15 (F13 x F14): Scenarios 1 + 2 + 3 yield KPI #5 >= 96.5% and fraud_blocked_usd > 0."""
    for sid in (1, 2, 3):
        api_client.post(f"/api/scenarios/{sid}/trigger")
    kpis = api_client.get("/api/kpis").json()
    by_id = {int(m["kpi_id"]): m for m in kpis["kpis"].values()}
    assert by_id[5]["value"] >= 96.5
    assert kpis["finops"]["fraud_blocked_usd"] > 0.0


def test_t3_pw_16_scenarios_2_and_5_yield_zero_fpr_and_100_first_timer_precision(
    api_client: Any,
) -> None:
    """T3-PW-16 (F13 x F14): Scenarios 2 + 5 yield KPI #6 == 0.0% and KPI #8 == 100.0%."""
    api_client.post("/api/scenarios/2/trigger")
    api_client.post("/api/scenarios/5/trigger")
    by_id = {int(m["kpi_id"]): m for m in api_client.get("/api/kpis").json()["kpis"].values()}
    assert by_id[6]["value"] == 0.0 <= 0.40
    assert by_id[8]["value"] == 100.0 >= 94.0


def test_t3_pw_17_beam_direct_runner_processes_scenarios_and_clean_events(
    repo_root: Path, venv_python: Path, tmp_path: Path, make_raw_event: Any
) -> None:
    """T3-PW-17 (F04 x F06 x F08 x F09): DirectRunner processes mixed scenarios -> valid q0-q3 JSONL."""
    inp = tmp_path / "pw17.ndjson"
    out = tmp_path / "pw17_out"
    events = [
        make_raw_event("clean_first_timer", device_id="dev_pw17_c"),
        make_raw_event("first_timer_stealth_bot", device_id="dev_pw17_b"),
        make_raw_event("coerced_app_scam", device_id="dev_pw17_s"),
    ]
    inp.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            str(venv_python),
            str(repo_root / "cart_promo_pipeline.py"),
            "--runner=DirectRunner",
            f"--input_file={inp}",
            f"--output_dir={out}",
            "--region=us-central1",
            "--use_public_ips=false",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    rows = [
        json.loads(line)
        for p in out.rglob("*")
        if p.is_file()
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 3
    taxonomies = {r["decision_slots"]["q2"] for r in rows}
    assert TaxonomyCode.CLEAN_FIRST_TIMER.value in taxonomies
    assert TaxonomyCode.FIRST_TIMER_STEALTH_BOT.value in taxonomies


def test_t3_pw_18_scenario1_and_4_populate_inspector_and_comparison_telemetry(
    api_client: Any,
) -> None:
    """T3-PW-18 (F15 x F16 x F13): Scenarios 1 & 4 populate recent telemetry for Inspector & Comparison Card."""
    api_client.post("/api/scenarios/1/trigger")
    api_client.post("/api/scenarios/4/trigger")
    items = api_client.get("/api/telemetry/recent?limit=25").json()["items"]
    taxonomies = {it["decision_slots"]["q2"] for it in items}
    assert TaxonomyCode.ATO_PROXY_KILL_CHAIN.value in taxonomies
    assert TaxonomyCode.CLEAN_VIP_BURST.value in taxonomies
    for it in items:
        assert "p_fraud_score" in it["canonical_payload"]["in_worker_lgbm_triage"]
        assert "cold_start_telemetry" in it["canonical_payload"]
        assert "dataflow_5m_window_permutations" in it["canonical_payload"]


def test_t3_pw_19_stream_start_kpis_stop_reset_lifecycle(api_client: Any) -> None:
    """T3-PW-19 (F17 x F14 x F18): stream/start -> kpis > 0 -> stream/stop -> reset -> total_events == 0."""
    api_client.post("/api/stream/start", json={"eps": 30.0})
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if api_client.get("/api/kpis").json()["total_events"] > 0:
            break
        time.sleep(0.05)
    assert api_client.get("/api/kpis").json()["total_events"] > 0
    api_client.post("/api/stream/stop")
    api_client.post("/api/reset")
    assert api_client.get("/api/kpis").json()["total_events"] == 0


def test_t3_pw_20_zero_day_policy_override_emits_match_metadata_in_telemetry(
    api_client: Any, make_raw_event: Any
) -> None:
    """T3-PW-20 (F18 x F16): Zero-Day policy match emits matched_policy_ids & reasoning in telemetry."""
    pol = api_client.post(
        "/api/policies",
        json={"rule_text": "Block DIGITAL_GIFT_CARD over $80", "action": "BLOCK_AND_LOCK"},
    ).json()["policy"]
    api_client.post(
        "/api/events/ingest",
        json=make_raw_event("clean_first_timer", category="DIGITAL_GIFT_CARD", amount_usd=120.0),
    )
    latest = api_client.get("/api/telemetry/recent?limit=1").json()["items"][0]
    assert pol["policy_id"] in latest["matched_policy_ids"]
    assert latest["policy_version_applied"] >= 1
    assert latest["reasoning_summary"]


def test_t3_pw_21_deploy_and_cleanup_scripts_share_region_and_hygiene(
    repo_root: Path, run_shell_dry_run: Any
) -> None:
    """T3-PW-21 (F19 x F03 x F20): deploy.sh & cleanup_solution.sh share us-central1, syntax & zero secrets."""
    for s in ("deploy.sh", "cleanup_solution.sh"):
        txt = (repo_root / s).read_text(encoding="utf-8")
        assert "us-central1" in txt
        assert not re.search(r"(AIza|ghp_|xoxb-|PRIVATE KEY|AKIA)", txt)
        proc = run_shell_dry_run(s, env_overrides={"PROJECT_ID": "e2e-proj"})
        assert proc.returncode == 0, proc.stderr


def test_t3_pw_22_deploy_flags_align_with_pipeline_cli_and_metadata(repo_root: Path) -> None:
    """T3-PW-22 (F19 x F04): deploy.sh Flex flags align with cart_promo_pipeline.py and metadata.json."""
    deploy_txt = (repo_root / "deploy.sh").read_text(encoding="utf-8")
    pipe_txt = (repo_root / "cart_promo_pipeline.py").read_text(encoding="utf-8")
    meta = json.loads((repo_root / "metadata.json").read_text(encoding="utf-8"))
    meta_names = {p["name"] for p in meta["parameters"]}

    assert "--region" in deploy_txt and "--region" in pipe_txt
    assert "--use_public_ips=false" in deploy_txt and "use_public_ips" in pipe_txt
    assert "--subnetwork" in deploy_txt and "--subnetwork" in pipe_txt
    assert {"input_file", "output_dir"} & meta_names or len(meta_names) >= 3


def test_t3_pw_23_multi_user_spike_expires_after_5m_returning_to_cpu_approve(
    isolated_engine: Any, make_raw_event: Any
) -> None:
    """T3-PW-23 (F04 x F07): After >300,000 ms expiry, clean single-user txn returns to CPU Approve."""
    dev_id = "dev_pw_23"
    # 2 different users within 5m -> spike on event #2
    isolated_engine.score_event(
        RawBehaviorEvent.model_validate(
            make_raw_event(
                "clean_returning",
                device_id=dev_id,
                user_id="u_pw23_a",
                timestamp_epoch_ms=BASE_EPOCH_MS,
            )
        )
    )
    d_spike = isolated_engine.score_event(
        RawBehaviorEvent.model_validate(
            make_raw_event(
                "clean_returning",
                device_id=dev_id,
                user_id="u_pw23_b",
                timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
            )
        )
    ).model_dump(mode="json", by_alias=True)
    assert is_gpu_invoked(d_spike) is True

    # Ensure device isn't quarantined by multi-user spike before clean return
    isolated_engine.quarantine_store.clear()

    # Wait > 300,000 ms after both events -> window expires, txns_count_5m == 1, device_seen_count == 3
    d_after = isolated_engine.score_event(
        RawBehaviorEvent.model_validate(
            make_raw_event(
                "clean_returning",
                device_id=dev_id,
                user_id="u_pw23_a",
                timestamp_epoch_ms=BASE_EPOCH_MS + 320_000,
            )
        )
    ).model_dump(mode="json", by_alias=True)
    assert get_perm(d_after, "txns_count_5m") == 1
    assert d_after["canonical_payload"]["device_seen_count"] == 3
    assert d_after["cpu_offloaded"] is True
    assert d_after["decision_slots"]["q1"] == InlineAction.APPROVE.value


def test_t3_pw_24_scenario_4_under_active_background_stream_isolated_accuracy(
    api_client: Any,
) -> None:
    """T3-PW-24 (F12 x F13): Triggering Scenario 4 during active eps=20 stream keeps VIP rescue intact."""
    api_client.post("/api/stream/start", json={"eps": 20.0})
    time.sleep(0.2)
    trig = api_client.post("/api/scenarios/4/trigger")
    api_client.post("/api/stream/stop")
    assert trig.status_code == 200
    last = trig.json()["decisions"][-1]
    assert last["decision_slots"] == {
        "q0": RiskSeverityTier.LOW.value,
        "q1": InlineAction.APPROVE.value,
        "q2": TaxonomyCode.CLEAN_VIP_BURST.value,
        "q3": StorageRouting.COLD_DISPUTE_ARCHIVE.value,
    }
