"""Tier 4 E2E Tests: Real-World Application Scenarios & All 11 KPIs (14 cases: T4-SC-01 .. T4-SC-14)."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from fraud_platform.schemas import (
    InlineAction,
    RawBehaviorEvent,
    RiskSeverityTier,
    StorageRouting,
    TaxonomyCode,
)
from tests.e2e.conftest import (
    BASE_EPOCH_MS,
    get_perm,
    is_gpu_invoked,
    prime_returning_device,
)


def test_t4_sc_01_showcase_scenario_1_proxy_ato_kill_chain_and_attempt6_shield(
    api_client: Any, assert_valid_decision_slots: Any
) -> None:
    """T4-SC-01: Showcase Scenario 1 — Residential-Proxy ATO Kill-Chain + Attempt #6 CPU Shield."""
    r1 = api_client.post("/api/scenarios/1/trigger")
    assert r1.status_code == 200
    body = r1.json()
    assert body["events_processed"] >= 5
    for d in body["decisions"]:
        assert_valid_decision_slots(d)

    checkout = next(
        d
        for d in body["decisions"]
        if d["decision_slots"]["q2"] == TaxonomyCode.ATO_PROXY_KILL_CHAIN.value
    )
    assert checkout["decision_slots"] == {
        "q0": RiskSeverityTier.CRITICAL.value,
        "q1": InlineAction.BLOCK_AND_LOCK.value,
        "q2": TaxonomyCode.ATO_PROXY_KILL_CHAIN.value,
        "q3": StorageRouting.HOT_GRAPH_QUARANTINE.value,
    }
    assert checkout["device_id"] == "dev_99482_x"
    assert get_perm(checkout, "device_id#user_id_distinct_count") == 3
    assert len(get_perm(checkout, "geo_asn#device_id_hops")) == 3

    # Attempt #6 follow-up blocked on CPU Stage 0 in <= 1.5 ms
    r6 = api_client.post("/api/scenarios/1/trigger?followup=true")
    assert r6.status_code == 200
    d6 = r6.json()["decisions"][-1]
    assert d6["quarantine_hit"] is True
    assert is_gpu_invoked(d6) is False
    assert d6["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value
    assert d6["latency_breakdown_ms"]["total_ms"] <= 1.5


def test_t4_sc_02_showcase_scenario_2_first_timer_stealth_bot_and_repeat_shield(
    api_client: Any, make_raw_event: Any
) -> None:
    """T4-SC-02: Showcase Scenario 2 — First-Timer Stealth Bot (velocity==1) + repeat CPU block."""
    r2 = api_client.post("/api/scenarios/2/trigger")
    assert r2.status_code == 200
    dec = r2.json()["decisions"][-1]
    assert dec["canonical_payload"]["is_first_time_device"] is True
    assert get_perm(dec, "txns_count_5m") == 1
    assert is_gpu_invoked(dec) is True
    assert dec["decision_slots"] == {
        "q0": RiskSeverityTier.CRITICAL.value,
        "q1": InlineAction.BLOCK_AND_LOCK.value,
        "q2": TaxonomyCode.FIRST_TIMER_STEALTH_BOT.value,
        "q3": StorageRouting.HOT_GRAPH_QUARANTINE.value,
    }

    repeat = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning",
            device_id=dec["device_id"],
            timestamp_epoch_ms=dec["timestamp_epoch_ms"] + 5_000,
        ),
    ).json()
    assert repeat["quarantine_hit"] is True
    assert is_gpu_invoked(repeat) is False


def test_t4_sc_03_showcase_scenario_3_bin_testing_ring(api_client: Any) -> None:
    """T4-SC-03: Showcase Scenario 3 — Automated Card-Testing & BIN Enumeration Ring."""
    r3 = api_client.post("/api/scenarios/3/trigger")
    assert r3.status_code == 200
    decisions = r3.json()["decisions"]
    caught = [
        d
        for d in decisions
        if d["decision_slots"]["q2"] == TaxonomyCode.BIN_TESTING_RING.value
    ]
    assert caught
    final_d = caught[-1]
    assert final_d["decision_slots"] == {
        "q0": RiskSeverityTier.CRITICAL.value,
        "q1": InlineAction.BLOCK_AND_LOCK.value,
        "q2": TaxonomyCode.BIN_TESTING_RING.value,
        "q3": StorageRouting.HOT_GRAPH_QUARANTINE.value,
    }


def test_t4_sc_04_showcase_scenario_4_vip_flash_sale_rescue(api_client: Any) -> None:
    """T4-SC-04: Showcase Scenario 4 — Legitimate VIP Flash-Sale Shopper Rescue ($640 rescued)."""
    r4 = api_client.post("/api/scenarios/4/trigger")
    assert r4.status_code == 200
    decisions = r4.json()["decisions"]
    assert len(decisions) >= 4
    last = decisions[-1]
    assert last["canonical_payload"]["in_worker_lgbm_triage"]["p_fraud_score"] > 0.65
    assert last["decision_slots"] == {
        "q0": RiskSeverityTier.LOW.value,
        "q1": InlineAction.APPROVE.value,
        "q2": TaxonomyCode.CLEAN_VIP_BURST.value,
        "q3": StorageRouting.COLD_DISPUTE_ARCHIVE.value,
    }
    finops = api_client.get("/api/kpis").json()["finops"]
    assert finops["vip_revenue_rescued_usd"] >= 640.0


def test_t4_sc_05_showcase_scenario_5_legitimate_first_time_customer(
    api_client: Any,
) -> None:
    """T4-SC-05: Showcase Scenario 5 — Legitimate First-Time Customer Onboarding."""
    r5 = api_client.post("/api/scenarios/5/trigger")
    assert r5.status_code == 200
    dec = r5.json()["decisions"][-1]
    assert dec["canonical_payload"]["is_first_time_device"] is True
    assert get_perm(dec, "txns_count_5m") == 1
    assert dec["decision_slots"] == {
        "q0": RiskSeverityTier.LOW.value,
        "q1": InlineAction.APPROVE.value,
        "q2": TaxonomyCode.CLEAN_FIRST_TIMER.value,
        "q3": StorageRouting.COLD_DISPUTE_ARCHIVE.value,
    }


def test_t4_sc_06_full_11_kpi_acceptance_gate_steady_state_load(
    api_client: Any, assert_all_11_kpis_within_threshold: Any
) -> None:
    """T4-SC-06: Steady-state 500-event stream + Scenarios 1-5 + Attempt #6 + policy passes all 11 KPIs."""
    from load_generator import generate_stream_batch

    # 1. Inject live Zero-Day Policy (KPI #4 < 5.0s)
    pol = api_client.post(
        "/api/policies",
        json={"rule_text": "Block TOR_EXIT on DIGITAL_GIFT_CARD over $500"},
    )
    assert pol.status_code in {200, 201}

    # 2. Steady-state synthetic stream (500 events: ~82% CPU / ~18% GPU)
    batch = generate_stream_batch(count=500, seed=42)
    resp = api_client.post("/api/events/ingest", json=batch)
    assert resp.status_code == 200

    # 3. All 5 Showcase Scenarios + Scenario 1 Attempt #6
    for sid in (1, 2, 3, 4, 5):
        assert api_client.post(f"/api/scenarios/{sid}/trigger").status_code == 200
    assert api_client.post("/api/scenarios/1/trigger?followup=true").status_code == 200

    kpi_payload = api_client.get("/api/kpis").json()
    assert_all_11_kpis_within_threshold(kpi_payload)


def test_t4_sc_07_live_zero_day_policy_lifecycle_under_5s_ttl(
    api_client: Any, make_raw_event: Any
) -> None:
    """T4-SC-07: Baseline -> POST policy (<5.0s) -> enforced -> DELETE policy -> baseline restored."""
    dev_id = "dev_t4_sc_07"
    prime_returning_device(api_client, dev_id, user_id="u_sc07", count=1)

    ev_params = dict(
        device_id=dev_id,
        user_id="u_sc07",
        category="DIGITAL_GIFT_CARD",
        amount_usd=180.0,
    )
    d_before = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning", **ev_params, timestamp_epoch_ms=BASE_EPOCH_MS + 5_000
        ),
    ).json()
    assert d_before["decision_slots"]["q1"] == InlineAction.APPROVE.value

    t0 = time.perf_counter()
    pol_resp = api_client.post(
        "/api/policies",
        json={"rule_text": "Block DIGITAL_GIFT_CARD over $100", "action": "BLOCK_AND_LOCK"},
    )
    assert pol_resp.status_code in {200, 201}
    pol_data = pol_resp.json()
    pid = pol_data["policy"]["policy_id"]
    assert pol_data["propagation_ttl_ms"] < 5000.0

    d_during = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning", **ev_params, timestamp_epoch_ms=BASE_EPOCH_MS + 10_000
        ),
    ).json()
    assert (time.perf_counter() - t0) < 5.0
    assert d_during["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value

    # Delete policy and verify baseline restored on a fresh unquarantined device
    assert api_client.delete(f"/api/policies/{pid}").status_code == 200
    dev_after = "dev_t4_sc_07_after"
    prime_returning_device(api_client, dev_after, user_id="u_sc07_after", count=1)
    d_after = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning",
            device_id=dev_after,
            user_id="u_sc07_after",
            category="DIGITAL_GIFT_CARD",
            amount_usd=180.0,
            timestamp_epoch_ms=BASE_EPOCH_MS + 15_000,
        ),
    ).json()
    assert d_after["decision_slots"]["q1"] == InlineAction.APPROVE.value


def test_t4_sc_08_coerced_app_scam_e2e_workflow(
    api_client: Any, make_raw_event: Any
) -> None:
    """T4-SC-08: Coerced APP scam -> COERCED_APP_SCAM + HOT_GRAPH_WATCH; next normal txn not quarantined."""
    dev_id = "dev_t4_sc_08"
    prime_returning_device(api_client, dev_id, user_id="u_sc08", count=1)
    d_scam = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "coerced_app_scam",
            device_id=dev_id,
            user_id="u_sc08",
            timestamp_epoch_ms=BASE_EPOCH_MS + 5_000,
        ),
    ).json()
    assert d_scam["decision_slots"]["q2"] == TaxonomyCode.COERCED_APP_SCAM.value
    assert d_scam["decision_slots"]["q1"] in {
        InlineAction.STEP_UP_3DS_BIO.value,
        InlineAction.MANUAL_REVIEW.value,
    }
    assert d_scam["decision_slots"]["q3"] == StorageRouting.HOT_GRAPH_WATCH.value

    d_normal = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning",
            device_id=dev_id,
            user_id="u_sc08",
            timestamp_epoch_ms=BASE_EPOCH_MS + 20_000,
        ),
    ).json()
    assert d_normal["quarantine_hit"] is False
    assert d_normal["decision_slots"]["q1"] != InlineAction.BLOCK_AND_LOCK.value


def test_t4_sc_09_e2e_apache_beam_direct_runner_pipeline(
    repo_root: Path, venv_python: Path, tmp_path: Path, make_raw_event: Any
) -> None:
    """T4-SC-09: Full cart_promo_pipeline.py DirectRunner execution across mixed scenarios."""
    inp = tmp_path / "sc09_in.ndjson"
    out = tmp_path / "sc09_out"
    events = [
        make_raw_event("clean_first_timer", device_id="dev_sc09_ft"),
        make_raw_event("first_timer_stealth_bot", device_id="dev_sc09_bot"),
        make_raw_event("coerced_app_scam", device_id="dev_sc09_scam"),
        make_raw_event("clean_returning", device_id="dev_sc09_ret", timestamp_epoch_ms=BASE_EPOCH_MS),
        make_raw_event("clean_returning", device_id="dev_sc09_ret", timestamp_epoch_ms=BASE_EPOCH_MS + 5_000),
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
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    records = [
        json.loads(ln)
        for p in out.rglob("*")
        if p.is_file()
        for ln in p.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(records) == len(events)
    for rec in records:
        assert rec["decision_slots"]["q0"] in {e.value for e in RiskSeverityTier}
        assert rec["decision_slots"]["q1"] in {e.value for e in InlineAction}
        assert rec["decision_slots"]["q2"] in {e.value for e in TaxonomyCode}
        assert rec["decision_slots"]["q3"] in {e.value for e in StorageRouting}


def test_t4_sc_10_command_center_ui_and_api_smoke_workflow(
    api_client: Any, repo_root: Path
) -> None:
    """T4-SC-10: Command Center SPA HTML/JS includes all 5 panels and syncs with live API transitions."""
    html = api_client.get("/").text
    app_js = (repo_root / "frontend" / "src" / "app.js").read_text(encoding="utf-8")
    combined = (html + "\n" + app_js).lower()

    for marker in (
        "inspector",
        "isolated",
        "lightgbm",
        "diffusiongemma",
        "kpi",
        "finops",
        "policy",
        "scenario",
    ):
        assert marker in combined, f"Missing UI panel marker: {marker}"

    # Drive API-backed state transitions that the UI polls
    api_client.post("/api/scenarios/1/trigger")
    api_client.post("/api/scenarios/4/trigger")
    api_client.post("/api/policies", json={"rule_text": "Block DIGITAL_GIFT_CARD over $300"})
    kpis = api_client.get("/api/kpis").json()
    recent = api_client.get("/api/telemetry/recent?limit=20").json()
    assert kpis["total_events"] > 0
    assert len(recent["items"]) > 0


def test_t4_sc_11_deployment_and_cleanup_scripts_e2e_verification(
    repo_root: Path, run_shell_dry_run: Any
) -> None:
    """T4-SC-11: End-to-end verification of deploy.sh, cleanup_solution.sh, Dockerfile.flex, metadata.json."""
    d_proc = run_shell_dry_run(
        "deploy.sh",
        env_overrides={"PROJECT_ID": "e2e-demo", "REGION": "us-central1"},
    )
    assert d_proc.returncode == 0, d_proc.stderr
    assert "us-central1" in d_proc.stdout
    assert "use_public_ips=false" in d_proc.stdout

    c_proc = run_shell_dry_run(
        "cleanup_solution.sh",
        env_overrides={"PROJECT_ID": "e2e-demo", "REGION": "us-central1"},
    )
    assert c_proc.returncode == 0, c_proc.stderr

    meta = json.loads((repo_root / "metadata.json").read_text(encoding="utf-8"))
    assert "parameters" in meta
    df = (repo_root / "Dockerfile.flex").read_text(encoding="utf-8")
    assert "cart_promo_pipeline.py" in df
    for fname in ("deploy.sh", "cleanup_solution.sh", "Dockerfile.flex"):
        txt = (repo_root / fname).read_text(encoding="utf-8")
        assert not re.search(r"(AIza|ghp_|xoxb-|PRIVATE KEY|AKIA)", txt)


def test_t4_sc_12_full_session_lifecycle_isolation_reset_and_replay(
    api_client: Any,
) -> None:
    """T4-SC-12: stream -> scenarios -> policy -> reset -> deterministic replay."""
    api_client.post("/api/stream/start", json={"eps": 20.0})
    time.sleep(0.2)
    api_client.post("/api/stream/stop")
    s1_first = api_client.post("/api/scenarios/1/trigger").json()
    api_client.post("/api/policies", json={"rule_text": "Block amount_usd > 800"})

    assert api_client.post("/api/reset").status_code == 200
    assert api_client.get("/api/kpis").json()["total_events"] == 0
    assert api_client.get("/api/telemetry/recent").json()["items"] == []

    # Replay Scenario 1 cleanly
    s1_replay = api_client.post("/api/scenarios/1/trigger").json()
    assert [d["decision_slots"] for d in s1_replay["decisions"]] == [
        d["decision_slots"] for d in s1_first["decisions"]
    ]


def test_t4_sc_13_multi_tenant_concurrent_devices_and_5m_window_expiry(
    isolated_engine: Any, make_raw_event: Any
) -> None:
    """T4-SC-13: Interleave 10 devices across simulated 6-minute span with zero cross-device leakage."""
    # Devices 0..7 are clean returning; 8 is stealth bot; 9 is VIP burst
    for d in range(8):
        prime_returning_device(isolated_engine, f"dev_mt_{d}", user_id=f"u_mt_{d}", count=1)

    # Interleave events at t0+10s .. t0+120s
    for d in range(8):
        dec = isolated_engine.score_event(
            RawBehaviorEvent.model_validate(
                make_raw_event(
                    "clean_returning",
                    device_id=f"dev_mt_{d}",
                    user_id=f"u_mt_{d}",
                    timestamp_epoch_ms=BASE_EPOCH_MS + 10_000 + d * 1_000,
                )
            )
        )
        assert dec.decision_slots.q1 == InlineAction.APPROVE
        assert dec.canonical_payload.dataflow_5m_window_permutations.device_id_user_id_distinct_count == 1

    bot_dec = isolated_engine.score_event(
        RawBehaviorEvent.model_validate(
            make_raw_event(
                "first_timer_stealth_bot",
                device_id="dev_mt_8",
                user_id="u_mt_8",
                timestamp_epoch_ms=BASE_EPOCH_MS + 30_000,
            )
        )
    )
    assert bot_dec.decision_slots.q3 == StorageRouting.HOT_GRAPH_QUARANTINE

    # Advance > 300,000 ms (6 minutes later) -> clean devices remain unquarantined & expire old txns
    for d in range(8):
        dec_late = isolated_engine.score_event(
            RawBehaviorEvent.model_validate(
                make_raw_event(
                    "clean_returning",
                    device_id=f"dev_mt_{d}",
                    user_id=f"u_mt_{d}",
                    timestamp_epoch_ms=BASE_EPOCH_MS + 370_000 + d * 1_000,
                )
            )
        )
        assert dec_late.quarantine_hit is False
        assert dec_late.canonical_payload.dataflow_5m_window_permutations.txns_count_5m == 1
        assert dec_late.decision_slots.q1 == InlineAction.APPROVE


def test_t4_sc_14_resilience_malformed_events_and_endpoint_fallback(
    api_client: Any, make_raw_event: Any, assert_valid_decision_slots: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T4-SC-14: Interleaved 422 malformed inputs and unreachable endpoint fallback keep /health == 200."""
    monkeypatch.setenv("DIFFUSION_GEMMA_ENDPOINT", "http://127.0.0.1:1/unreachable")

    r_bad = api_client.post(
        "/api/events/ingest",
        content="{bad_json",
        headers={"Content-Type": "application/json"},
    )
    assert r_bad.status_code == 422

    r_ok1 = api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))
    assert r_ok1.status_code == 200
    assert_valid_decision_slots(r_ok1.json())

    r_invalid_schema = api_client.post(
        "/api/events/ingest",
        json=make_raw_event("clean_first_timer", amount_usd=-99.0),
    )
    assert r_invalid_schema.status_code == 422

    r_ok2 = api_client.post("/api/events/ingest", json=make_raw_event("gray_zone"))
    assert r_ok2.status_code == 200
    assert_valid_decision_slots(r_ok2.json())

    assert api_client.get("/health").status_code == 200
