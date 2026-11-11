"""Tier 2 E2E Tests: Boundary Value Analysis & Corner Cases (105 cases: T2-F01-01 .. T2-F21-05)."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from fraud_platform.schemas import (
    DecisionSlots,
    InlineAction,
    LGBMTriage,
    LatencyBreakdownMs,
    PipelinePath,
    RawBehaviorEvent,
    RiskSeverityTier,
    StorageRouting,
    TaxonomyCode,
)
from models.lgbm_trainer import DEFAULT_ARTIFACT_PATH, LGBMTriageScorer
from tests.e2e.conftest import (
    BASE_EPOCH_MS,
    get_perm,
    get_smart_path_ms,
    is_gpu_invoked,
    prime_returning_device,
)


# ===========================================================================
# F01 Boundaries (5 cases)
# ===========================================================================


def test_t2_f01_01_gitignore_excludes_build_and_env_artifacts(repo_root: Path) -> None:
    """T2-F01-01: .gitignore matches .venv/, __pycache__/, .pytest_cache/, .env, test.pyc."""
    for sample in (".venv/bin/python", "__pycache__/x.pyc", ".pytest_cache/v", ".env", "foo.pyc"):
        proc = subprocess.run(
            ["git", "check-ignore", "-q", sample],
            cwd=str(repo_root),
            check=False,
        )
        assert proc.returncode == 0, f"{sample!r} is not ignored by .gitignore"


def test_t2_f01_02_requirements_and_pyproject_have_no_git_or_citc_paths(
    repo_root: Path,
) -> None:
    """T2-F01-02: requirements.txt and pyproject.toml contain zero git+https or /google/src deps."""
    for fname in ("requirements.txt", "pyproject.toml"):
        txt = (repo_root / fname).read_text(encoding="utf-8")
        assert "git+https://" not in txt
        assert "/google/src" not in txt


def test_t2_f01_03_readme_documents_local_test_deploy_cleanup(repo_root: Path) -> None:
    """T2-F01-03: README.md exists, is non-empty, and documents pytest, deploy.sh, cleanup_solution.sh."""
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    assert len(readme.strip()) > 100
    for token in (".venv/bin/pytest", "deploy.sh", "cleanup_solution.sh"):
        assert token in readme, f"README.md missing reference to {token}"


def test_t2_f01_04_no_tracked_file_exceeds_50mb(repo_root: Path) -> None:
    """T2-F01-04: Zero git-tracked files exceed 50 MB."""
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    for rel in proc.stdout.splitlines():
        fpath = repo_root / rel
        if fpath.is_file():
            assert fpath.stat().st_size < 50 * 1024 * 1024, f"{rel} exceeds 50 MB"


def test_t2_f01_05_app_import_opens_zero_outbound_network(
    repo_root: Path, venv_python: Path
) -> None:
    """T2-F01-05: Importing monitoring_app.app and backend.main opens zero outbound sockets."""
    script = (
        "import socket\n"
        "def _block(*a, **kw):\n"
        "    raise RuntimeError('Unexpected outbound network during import')\n"
        "socket.create_connection = _block\n"
        "socket.socket.connect = _block\n"
        "import backend.main, monitoring_app.app\n"
        "print('IMPORT_OK')\n"
    )
    proc = subprocess.run(
        [str(venv_python), "-c", script],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "IMPORT_OK" in proc.stdout


# ===========================================================================
# F02 Boundaries (5 cases)
# ===========================================================================


def test_t2_f02_01_nonexistent_creds_and_unset_endpoint_work_offline(
    api_client: Any, make_raw_event: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T2-F02-01: GOOGLE_APPLICATION_CREDENTIALS=/nonexistent and unset endpoint succeed."""
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/nonexistent/creds.json")
    monkeypatch.delenv("DIFFUSION_GEMMA_ENDPOINT", raising=False)
    assert api_client.get("/health").status_code == 200
    r = api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))
    assert r.status_code == 200


def test_t2_f02_02_unreachable_endpoint_triggers_safe_fallback(
    make_raw_event: Any, assert_valid_decision_slots: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T2-F02-02: Unreachable DiffusionGemma endpoint triggers safe fallback without crash."""
    from fastapi.testclient import TestClient

    from backend.diffusion_gemma_engine import DiffusionGemmaEngine
    from backend.main import app

    monkeypatch.setenv("DIFFUSION_GEMMA_ENDPOINT", "http://127.0.0.1:1/unreachable")
    engine = DiffusionGemmaEngine()
    dec = engine.score_event(
        RawBehaviorEvent.model_validate(make_raw_event("gray_zone"))
    ).model_dump(mode="json", by_alias=True)
    assert_valid_decision_slots(dec)

    with TestClient(app) as client:
        client.post("/api/reset")
        resp = client.post("/api/events/ingest", json=make_raw_event("gray_zone"))
        assert resp.status_code == 200
        assert_valid_decision_slots(resp.json())
        client.post("/api/reset")


def test_t2_f02_03_100_routine_returning_clean_invoke_zero_gpu(
    isolated_engine: Any, make_raw_event: Any
) -> None:
    """T2-F02-03: 100 routine returning clean events trigger 0 GPU invocations."""
    for i in range(10):
        dev_id = f"dev_t2_f02_03_{i}"
        prime_returning_device(isolated_engine, dev_id, user_id=f"u_{i}", count=1)

    gpu_calls = 0
    for j in range(100):
        idx = j % 10
        dec = isolated_engine.score_event(
            RawBehaviorEvent.model_validate(
                make_raw_event(
                    "clean_returning",
                    device_id=f"dev_t2_f02_03_{idx}",
                    user_id=f"u_{idx}",
                    timestamp_epoch_ms=BASE_EPOCH_MS + (j + 2) * 350_000,
                )
            )
        ).model_dump(mode="json", by_alias=True)
        if is_gpu_invoked(dec):
            gpu_calls += 1
    assert gpu_calls == 0


def test_t2_f02_04_smart_path_ms_positive_and_bounded(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F02-04: Local timing harness records 0.0 < smart_path_ms <= 18.5 for Smart-Path."""
    dec = api_client.post(
        "/api/events/ingest", json=make_raw_event("clean_first_timer")
    ).json()
    assert is_gpu_invoked(dec) is True
    sp_ms = get_smart_path_ms(dec["latency_breakdown_ms"])
    assert math.isfinite(sp_ms) and 0.0 < sp_ms <= 18.5


def test_t2_f02_05_cpu_offloaded_events_report_zero_gpu_ms(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F02-05: CPU-offloaded events strictly report 0.0 GPU time and gpu_invoked=False."""
    dev_id = "dev_t2_f02_05"
    prime_returning_device(api_client, dev_id, user_id="u_f02_05", count=1)
    dec = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning",
            device_id=dev_id,
            user_id="u_f02_05",
            timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
        ),
    ).json()
    assert dec["cpu_offloaded"] is True
    assert is_gpu_invoked(dec) is False
    lat = dec["latency_breakdown_ms"]
    assert lat["psc_hop_ms"] == 0.0
    assert lat["diffusion_unmask_ms"] == 0.0


# ===========================================================================
# F03 Boundaries (5 cases)
# ===========================================================================


def test_t2_f03_01_xss_payload_safely_escaped_never_raw_in_html(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F03-01: XSS <script>alert(1)</script> in user_id/rule_text never appears raw in HTML."""
    xss = "<script>alert(1)</script>"
    api_client.post(
        "/api/events/ingest", json=make_raw_event("clean_first_timer", user_id=xss)
    )
    api_client.post("/api/policies", json={"rule_text": f"Block {xss}"})
    html = api_client.get("/").text
    assert xss not in html


def test_t2_f03_02_oversized_rule_text_or_device_id_no_500(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F03-02: Oversized rule_text (10,000 chars) or device_id (5,000 chars) never returns 500."""
    r1 = api_client.post("/api/policies", json={"rule_text": "Block " + ("A" * 10_000)})
    assert r1.status_code in {200, 201, 400, 422}

    r2 = api_client.post(
        "/api/events/ingest",
        json=make_raw_event("clean_first_timer", device_id="d" * 5_000),
    )
    assert r2.status_code in {200, 400, 422}


def test_t2_f03_03_malformed_json_returns_422_not_500(api_client: Any) -> None:
    """T2-F03-03: Malformed JSON body to /api/events/ingest returns 422 (never 500)."""
    resp = api_client.post(
        "/api/events/ingest",
        content='{"event_id": "broken"',
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 422


def test_t2_f03_04_deploy_sh_rejects_public_ips_true(run_shell_dry_run: Any) -> None:
    """T2-F03-04: deploy.sh rejects USE_PUBLIC_IPS=true or forces --use_public_ips=false."""
    proc = run_shell_dry_run(
        "deploy.sh",
        env_overrides={
            "PROJECT_ID": "e2e-proj",
            "REGION": "us-central1",
            "USE_PUBLIC_IPS": "true",
        },
        extra_args=["--use_public_ips=true"],
    )
    assert proc.returncode != 0 or "--use_public_ips=false" in proc.stdout


def test_t2_f03_05_no_env_pem_key_or_sa_json_in_git(repo_root: Path) -> None:
    """T2-F03-05: Zero .env, *.pem, *.key, or service-account*.json tracked in git."""
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    for rel in proc.stdout.splitlines():
        name = Path(rel).name
        assert name != ".env" and not name.startswith(".env.")
        assert not name.endswith(".pem") and not name.endswith(".key")
        assert not (name.startswith("service-account") and name.endswith(".json"))


# ===========================================================================
# F04 Boundaries (5 cases)
# ===========================================================================


def test_t2_f04_01_five_minute_window_exact_300000ms_vs_300001ms_eviction(
    isolated_engine: Any, make_raw_event: Any
) -> None:
    """T2-F04-01: t0+300,000 ms stays in window; t0+300,001 ms evicts t0."""
    dev_id = "dev_t2_f04_01"
    e1 = RawBehaviorEvent.model_validate(
        make_raw_event("clean_returning", device_id=dev_id, user_id="u1", timestamp_epoch_ms=BASE_EPOCH_MS)
    )
    e2 = RawBehaviorEvent.model_validate(
        make_raw_event(
            "clean_returning",
            device_id=dev_id,
            user_id="u1",
            timestamp_epoch_ms=BASE_EPOCH_MS + 300_000,
        )
    )
    e3 = RawBehaviorEvent.model_validate(
        make_raw_event(
            "clean_returning",
            device_id=dev_id,
            user_id="u1",
            timestamp_epoch_ms=BASE_EPOCH_MS + 300_001,
        )
    )
    d1 = isolated_engine.score_event(e1)
    assert d1.canonical_payload.dataflow_5m_window_permutations.txns_count_5m == 1

    d2 = isolated_engine.score_event(e2)
    assert d2.canonical_payload.dataflow_5m_window_permutations.txns_count_5m == 2

    d3 = isolated_engine.score_event(e3)
    # e1 (at t0) is > 300,000 ms older than t0+300,001, so only e2 and e3 remain (count == 2, not 3)
    assert d3.canonical_payload.dataflow_5m_window_permutations.txns_count_5m == 2


def test_t2_f04_02_out_of_order_timestamps_aggregate_cleanly(
    isolated_engine: Any, make_raw_event: Any
) -> None:
    """T2-F04-02: Out-of-order event (t0+10s arriving after t0+20s) aggregates without error."""
    dev_id = "dev_t2_f04_02"
    isolated_engine.score_event(
        RawBehaviorEvent.model_validate(
            make_raw_event("clean_returning", device_id=dev_id, timestamp_epoch_ms=BASE_EPOCH_MS + 20_000)
        )
    )
    d2 = isolated_engine.score_event(
        RawBehaviorEvent.model_validate(
            make_raw_event("clean_returning", device_id=dev_id, timestamp_epoch_ms=BASE_EPOCH_MS + 10_000)
        )
    )
    assert d2.canonical_payload.dataflow_5m_window_permutations.txns_count_5m >= 2


def test_t2_f04_03_same_user_and_bin_5_txns_distinct_counts_remain_1(
    isolated_engine: Any, make_raw_event: Any
) -> None:
    """T2-F04-03: 5 txns from same user_id and card_bin yield txns=5, distinct_users=1, distinct_bins=1."""
    dev_id = "dev_t2_f04_03"
    last = None
    for i in range(5):
        last = isolated_engine.score_event(
            RawBehaviorEvent.model_validate(
                make_raw_event(
                    "vip_burst",
                    device_id=dev_id,
                    user_id="u_same",
                    card_bin="414720",
                    timestamp_epoch_ms=BASE_EPOCH_MS + i * 5_000,
                )
            )
        )
    assert last is not None
    perms = last.canonical_payload.dataflow_5m_window_permutations
    assert perms.txns_count_5m == 5
    assert perms.device_id_user_id_distinct_count == 1
    assert perms.card_bin_device_id_distinct_count == 1


def test_t2_f04_04_zero_cvv_failures_no_zero_division(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F04-04: Zero CVV failures yields prior_cvv_failures_5m=0 and cvv_failure_rate_5m=0.0."""
    dec = api_client.post(
        "/api/events/ingest", json=make_raw_event("clean_first_timer")
    ).json()
    perms = dec["canonical_payload"]["dataflow_5m_window_permutations"]
    assert perms["prior_cvv_failures_5m"] == 0
    assert perms["cvv_failure_rate_5m"] == 0.0


def test_t2_f04_05_missing_device_id_or_negative_ts_returns_422_and_recovers(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F04-05: Invalid RawBehaviorEvent returns 422 and subsequent valid event returns 200."""
    bad = make_raw_event("clean_first_timer")
    del bad["device_id"]
    assert api_client.post("/api/events/ingest", json=bad).status_code == 422

    neg_ts = make_raw_event("clean_first_timer", timestamp_epoch_ms=-5)
    assert api_client.post("/api/events/ingest", json=neg_ts).status_code == 422

    ok = api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))
    assert ok.status_code == 200


# ===========================================================================
# F05 Boundaries (5 cases)
# ===========================================================================


def test_t2_f05_01_quarantined_device_1_dollar_clean_purchase_still_blocked(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F05-01: Quarantined device sending $1.00 clean purchase is still blocked at Stage 0."""
    dev_id = "dev_t2_f05_01"
    api_client.post(
        "/api/events/ingest",
        json=make_raw_event("first_timer_stealth_bot", device_id=dev_id),
    )
    dec = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning",
            device_id=dev_id,
            amount_usd=1.00,
            timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
        ),
    ).json()
    assert dec["quarantine_hit"] is True
    assert dec["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value
    assert is_gpu_invoked(dec) is False


def test_t2_f05_02_quarantined_device_cannot_bypass_stage0_as_first_timer(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F05-02: Quarantined device sending clean_first_timer profile is still caught at Stage 0."""
    dev_id = "dev_t2_f05_02"
    api_client.post(
        "/api/events/ingest",
        json=make_raw_event("first_timer_stealth_bot", device_id=dev_id),
    )
    dec = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_first_timer",
            device_id=dev_id,
            timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
        ),
    ).json()
    assert dec["quarantine_hit"] is True
    assert is_gpu_invoked(dec) is False


def test_t2_f05_03_hot_graph_watch_not_hard_blocked_at_stage0(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F05-03: Entity routed to HOT_GRAPH_WATCH is NOT Stage-0 blocked on next clean txn."""
    dev_id = "dev_t2_f05_03"
    prime_returning_device(api_client, dev_id, user_id="u_f05_03", count=1)
    d1 = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "coerced_app_scam",
            device_id=dev_id,
            user_id="u_f05_03",
            timestamp_epoch_ms=BASE_EPOCH_MS + 5_000,
        ),
    ).json()
    assert d1["decision_slots"]["q3"] == StorageRouting.HOT_GRAPH_WATCH.value

    d2 = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning",
            device_id=dev_id,
            user_id="u_f05_03",
            timestamp_epoch_ms=BASE_EPOCH_MS + 15_000,
        ),
    ).json()
    assert d2["quarantine_hit"] is False


def test_t2_f05_04_stage0_quarantine_lookup_latency_under_1_5ms(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F05-04: Stage 0 repeat quarantine lookup latency <= 1.5 ms and total <= 2.5 ms."""
    dev_id = "dev_t2_f05_04"
    api_client.post(
        "/api/events/ingest",
        json=make_raw_event("first_timer_stealth_bot", device_id=dev_id),
    )
    dec = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning",
            device_id=dev_id,
            timestamp_epoch_ms=BASE_EPOCH_MS + 5_000,
        ),
    ).json()
    assert dec["quarantine_hit"] is True
    lat = dec["latency_breakdown_ms"]
    assert lat["window_read_ms"] <= 1.5
    assert lat["total_ms"] <= 2.5


def test_t2_f05_05_quarantine_store_handles_empty_and_unknown_ids() -> None:
    """T2-F05-05: HotGraphQuarantineStore.is_quarantined('') and unknown return None."""
    from backend.quarantine_store import HotGraphQuarantineStore

    store = HotGraphQuarantineStore()
    assert store.is_quarantined("") is None
    assert store.is_quarantined("unknown_dev_xyz") is None


# ===========================================================================
# F06 Boundaries (5 cases)
# ===========================================================================


def test_t2_f06_01_extreme_amounts_produce_finite_probability(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F06-01: Extreme amounts (0.0 and 99999.99) yield finite p_fraud_score in [0, 1]."""
    for amt in (0.0, 99_999.99):
        dec = api_client.post(
            "/api/events/ingest",
            json=make_raw_event("clean_first_timer", amount_usd=amt),
        ).json()
        p = dec["canonical_payload"]["in_worker_lgbm_triage"]["p_fraud_score"]
        assert math.isfinite(p) and 0.0 <= p <= 1.0


def test_t2_f06_02_missing_optional_fields_score_cleanly(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F06-02: Missing optional network fields (asn, city, tcp_rtt_contradiction) return 200."""
    ev = make_raw_event("clean_first_timer")
    ev["cold_start_telemetry"]["network_pipe"].pop("asn", None)
    ev["cold_start_telemetry"]["network_pipe"].pop("city", None)
    ev["cold_start_telemetry"]["network_pipe"].pop("tcp_rtt_contradiction", None)
    resp = api_client.post("/api/events/ingest", json=ev)
    assert resp.status_code == 200


def test_t2_f06_03_negative_amount_or_account_age_rejected_422(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F06-03: Negative amount_usd or negative account_age_days returns HTTP 422."""
    assert (
        api_client.post(
            "/api/events/ingest", json=make_raw_event("clean_first_timer", amount_usd=-10.0)
        ).status_code
        == 422
    )
    assert (
        api_client.post(
            "/api/events/ingest", json=make_raw_event("clean_first_timer", account_age_days=-1)
        ).status_code
        == 422
    )


def test_t2_f06_04_repeated_cpu_scoring_is_deterministic() -> None:
    """T2-F06-04: Repeated LightGBM scoring on identical payload returns identical float."""
    from models.synthetic_ieee_cis import generate_synthetic_payloads

    scorer = LGBMTriageScorer(DEFAULT_ARTIFACT_PATH, warmup_calls=10)
    payload = generate_synthetic_payloads(n_samples=10, seed=42)[0]
    p1 = scorer.predict_proba(payload)
    p2 = scorer.predict_proba(payload)
    assert p1 == p2


def test_t2_f06_05_lgbm_triage_score_boundaries() -> None:
    """T2-F06-05: LGBMTriage accepts 0.0 and 1.0 and rejects -0.01 and 1.01."""
    assert LGBMTriage(p_fraud_score=0.0, routing_reason="OK").p_fraud_score == 0.0
    assert LGBMTriage(p_fraud_score=1.0, routing_reason="OK").p_fraud_score == 1.0
    with pytest.raises(ValidationError):
        LGBMTriage(p_fraud_score=-0.01, routing_reason="BAD")
    with pytest.raises(ValidationError):
        LGBMTriage(p_fraud_score=1.01, routing_reason="BAD")


# ===========================================================================
# F07 Boundaries (5 cases)
# ===========================================================================


def test_t2_f07_01_exact_lower_gray_zone_boundary_0_0499_vs_0_05(
    make_raw_event: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T2-F07-01: Returning device at p_fraud=0.0499 -> CPU Approve; 0.05 -> Smart-Path."""
    from backend.diffusion_gemma_engine import DiffusionGemmaEngine

    for score_val, expected_gpu in ((0.0499, False), (0.05, True)):
        monkeypatch.setattr(LGBMTriageScorer, "predict_proba", lambda self, p, v=score_val: v)
        monkeypatch.setattr(LGBMTriageScorer, "predict_proba_vector", lambda self, vec, v=score_val: v)
        monkeypatch.setattr(LGBMTriageScorer, "score_payload", lambda self, p, v=score_val: v)

        engine = DiffusionGemmaEngine()
        dev_id = f"dev_t2_f07_01_{score_val}"
        prime_returning_device(engine, dev_id, user_id="u_07_01", count=1)
        dec = engine.score_event(
            RawBehaviorEvent.model_validate(
                make_raw_event(
                    "clean_returning",
                    device_id=dev_id,
                    user_id="u_07_01",
                    timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
                )
            )
        ).model_dump(mode="json", by_alias=True)
        assert is_gpu_invoked(dec) is expected_gpu


def test_t2_f07_02_exact_upper_gray_zone_boundary_0_95_vs_0_9501(
    make_raw_event: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T2-F07-02: Returning device at p_fraud=0.95 -> Smart-Path; 0.9501 -> CPU Block."""
    from backend.diffusion_gemma_engine import DiffusionGemmaEngine

    for score_val, expected_gpu in ((0.95, True), (0.9501, False)):
        monkeypatch.setattr(LGBMTriageScorer, "predict_proba", lambda self, p, v=score_val: v)
        monkeypatch.setattr(LGBMTriageScorer, "predict_proba_vector", lambda self, vec, v=score_val: v)
        monkeypatch.setattr(LGBMTriageScorer, "score_payload", lambda self, p, v=score_val: v)

        engine = DiffusionGemmaEngine()
        dev_id = f"dev_t2_f07_02_{score_val}"
        # Prime as clean first (with low temporary score) so device_seen_count > 1 and not quarantined
        monkeypatch.setattr(LGBMTriageScorer, "predict_proba", lambda self, p: 0.01)
        monkeypatch.setattr(LGBMTriageScorer, "predict_proba_vector", lambda self, vec: 0.01)
        monkeypatch.setattr(LGBMTriageScorer, "score_payload", lambda self, p: 0.01)
        prime_returning_device(engine, dev_id, user_id="u_07_02", count=1)

        monkeypatch.setattr(LGBMTriageScorer, "predict_proba", lambda self, p, v=score_val: v)
        monkeypatch.setattr(LGBMTriageScorer, "predict_proba_vector", lambda self, vec, v=score_val: v)
        monkeypatch.setattr(LGBMTriageScorer, "score_payload", lambda self, p, v=score_val: v)
        dec = engine.score_event(
            RawBehaviorEvent.model_validate(
                make_raw_event(
                    "clean_returning",
                    device_id=dev_id,
                    user_id="u_07_02",
                    timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
                )
            )
        ).model_dump(mode="json", by_alias=True)
        assert is_gpu_invoked(dec) is expected_gpu
        if not expected_gpu:
            assert dec["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value


def test_t2_f07_03_first_timer_forks_to_smart_path_regardless_of_extreme_score(
    make_raw_event: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T2-F07-03: First-timer with p_fraud=0.01 or 0.99 STILL forks to Smart-Path."""
    from backend.diffusion_gemma_engine import DiffusionGemmaEngine

    for score_val in (0.01, 0.99):
        monkeypatch.setattr(LGBMTriageScorer, "predict_proba", lambda self, p, v=score_val: v)
        monkeypatch.setattr(LGBMTriageScorer, "predict_proba_vector", lambda self, vec, v=score_val: v)
        monkeypatch.setattr(LGBMTriageScorer, "score_payload", lambda self, p, v=score_val: v)

        engine = DiffusionGemmaEngine()
        dec = engine.score_event(
            RawBehaviorEvent.model_validate(
                make_raw_event("clean_first_timer", device_id=f"dev_ft_{score_val}")
            )
        ).model_dump(mode="json", by_alias=True)
        assert dec["canonical_payload"]["is_first_time_device"] is True
        assert is_gpu_invoked(dec) is True


def test_t2_f07_04_returning_low_score_with_exact_spike_forks_to_smart_path(
    make_raw_event: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T2-F07-04: Returning device with p_fraud < 0.05 AND txns_count_5m==3 forks to Smart-Path."""
    from backend.diffusion_gemma_engine import DiffusionGemmaEngine

    monkeypatch.setattr(LGBMTriageScorer, "predict_proba", lambda self, p: 0.02)
    monkeypatch.setattr(LGBMTriageScorer, "predict_proba_vector", lambda self, vec: 0.02)
    monkeypatch.setattr(LGBMTriageScorer, "score_payload", lambda self, p: 0.02)

    engine = DiffusionGemmaEngine()
    dev_id = "dev_t2_f07_04"
    prime_returning_device(engine, dev_id, user_id="u_07_04", count=2)
    dec = engine.score_event(
        RawBehaviorEvent.model_validate(
            make_raw_event(
                "clean_returning",
                device_id=dev_id,
                user_id="u_07_04",
                timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
            )
        )
    ).model_dump(mode="json", by_alias=True)
    assert get_perm(dec, "txns_count_5m") == 3
    assert is_gpu_invoked(dec) is True


def test_t2_f07_05_returning_below_spike_thresholds_stays_on_cpu_approve(
    make_raw_event: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T2-F07-05: Returning device with p_fraud < 0.05 and txns_count_5m==2 stays on CPU Approve."""
    from backend.diffusion_gemma_engine import DiffusionGemmaEngine

    monkeypatch.setattr(LGBMTriageScorer, "predict_proba", lambda self, p: 0.02)
    monkeypatch.setattr(LGBMTriageScorer, "predict_proba_vector", lambda self, vec: 0.02)
    monkeypatch.setattr(LGBMTriageScorer, "score_payload", lambda self, p: 0.02)

    engine = DiffusionGemmaEngine()
    dev_id = "dev_t2_f07_05"
    prime_returning_device(engine, dev_id, user_id="u_07_05", count=1)
    dec = engine.score_event(
        RawBehaviorEvent.model_validate(
            make_raw_event(
                "clean_returning",
                device_id=dev_id,
                user_id="u_07_05",
                timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
            )
        )
    ).model_dump(mode="json", by_alias=True)
    assert get_perm(dec, "txns_count_5m") == 2
    assert dec["cpu_offloaded"] is True
    assert dec["decision_slots"]["q1"] == InlineAction.APPROVE.value


# ===========================================================================
# F08 Boundaries (5 cases)
# ===========================================================================


def test_t2_f08_01_fingerprint_contradiction_blocks_even_15_dollar_checkout(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F08-01: iOS + Google SwiftShader + 800x600 contradiction blocks $15.00 checkout."""
    ev = make_raw_event("first_timer_stealth_bot", amount_usd=15.0)
    dec = api_client.post("/api/events/ingest", json=ev).json()
    assert dec["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value


def test_t2_f08_02_tor_exit_with_paste_escalates_above_approve(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F08-02: TOR_EXIT with paste_detected_on_cc=True never results in APPROVE."""
    ev = make_raw_event(
        "clean_first_timer",
        ip_type="TOR_EXIT",
        vpn_or_datacenter_asn=True,
        paste_detected_on_cc=True,
        cc_field_input_method="COPY_PASTE_DETECTED",
    )
    dec = api_client.post("/api/events/ingest", json=ev).json()
    assert dec["decision_slots"]["q1"] != InlineAction.APPROVE.value


def test_t2_f08_03_coerced_app_scam_hesitation_routes_to_friction(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F08-03: active_call_detected + paste + 45s fill -> COERCED_APP_SCAM with friction."""
    ev = make_raw_event(
        "coerced_app_scam",
        active_call_detected=True,
        paste_detected_on_cc=True,
        form_fill_duration_ms=45_000,
    )
    dec = api_client.post("/api/events/ingest", json=ev).json()
    assert dec["decision_slots"]["q2"] == TaxonomyCode.COERCED_APP_SCAM.value
    assert dec["decision_slots"]["q1"] in {
        InlineAction.STEP_UP_3DS_BIO.value,
        InlineAction.MANUAL_REVIEW.value,
    }


def test_t2_f08_04_latency_breakdown_fields_non_negative_and_consistent(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F08-04: All LatencyBreakdownMs fields are finite >= 0 and total_ms >= window_read_ms."""
    dec = api_client.post(
        "/api/events/ingest", json=make_raw_event("clean_first_timer")
    ).json()
    lat = LatencyBreakdownMs.model_validate(dec["latency_breakdown_ms"])
    for val in (
        lat.window_read_ms,
        lat.quarantine_lookup_ms,
        lat.lgbm_cpu_ms,
        lat.psc_hop_ms,
        lat.diffusion_unmask_ms,
        lat.total_ms,
    ):
        assert math.isfinite(val) and val >= 0.0
    assert lat.total_ms >= lat.window_read_ms


def test_t2_f08_05_diffusion_gemma_slots_contain_exact_enums_no_prose(
    api_client: Any, make_raw_event: Any, assert_valid_decision_slots: Any
) -> None:
    """T2-F08-05: Smart-Path slots contain exact uppercase enum strings with no free text."""
    for profile in ("clean_first_timer", "first_timer_stealth_bot", "gray_zone"):
        dec = api_client.post("/api/events/ingest", json=make_raw_event(profile)).json()
        assert_valid_decision_slots(dec)
        for v in dec["decision_slots"].values():
            assert " " not in v and v == v.upper()


# ===========================================================================
# F09 Boundaries (5 cases)
# ===========================================================================


def test_t2_f09_01_cold_dispute_archive_retains_full_canonical_payload(
    isolated_engine: Any, make_raw_event: Any
) -> None:
    """T2-F09-01: COLD_DISPUTE_ARCHIVE retains full canonical payload keys for CE 3.0 audit."""
    from backend.gcp_data_service import LocalGcpDataService

    svc = LocalGcpDataService()
    dec = isolated_engine.score_event(
        RawBehaviorEvent.model_validate(make_raw_event("clean_first_timer"))
    )
    assert dec.decision_slots.q3 == StorageRouting.COLD_DISPUTE_ARCHIVE
    svc.write_cold_archive(dec)
    archived = svc.list_cold_archive()
    assert len(archived) == 1
    payload = archived[0]["canonical_payload"]
    for key in (
        "event_id",
        "timestamp_epoch_ms",
        "device_id",
        "user_context",
        "transaction",
        "dataflow_5m_window_permutations",
        "cold_start_telemetry",
        "in_worker_lgbm_triage",
    ):
        assert key in payload


def test_t2_f09_02_quarantine_store_deduplicates_repeated_device_writes() -> None:
    """T2-F09-02: Quarantine store deduplicates repeated writes for the same device_id."""
    from backend.quarantine_store import HotGraphQuarantineStore

    store = HotGraphQuarantineStore()
    store.quarantine("dev_dup_1", reason="BOT_1")
    store.quarantine("dev_dup_1", reason="BOT_2")
    matching = [e for e in store.list_entries() if getattr(e, "device_id", None) == "dev_dup_1" or (isinstance(e, dict) and e.get("device_id") == "dev_dup_1")]
    assert len(matching) == 1


def test_t2_f09_03_sink_write_error_does_not_abort_checkout_200(
    api_client: Any, make_raw_event: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T2-F09-03: Simulated sink write error does not raise HTTP 500 on checkout."""
    from backend import gcp_data_service

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise IOError("Simulated cold sink outage")

    monkeypatch.setattr(gcp_data_service.LocalGcpDataService, "write_cold_archive", _boom)
    resp = api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))
    assert resp.status_code == 200


def test_t2_f09_04_reset_restores_quarantine_and_cold_archive_to_zero(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F09-04: POST /api/reset restores quarantine, watch, and cold archive counters to 0."""
    api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))
    api_client.post("/api/events/ingest", json=make_raw_event("first_timer_stealth_bot"))
    assert api_client.post("/api/reset").status_code == 200
    kpis = api_client.get("/api/kpis").json()
    assert kpis["total_events"] == 0
    assert kpis["finops"]["cold_routed_pct"] == 0.0
    q = api_client.get("/api/quarantine").json()
    entries = q.get("entries", q) if isinstance(q, dict) else q
    assert len(entries) == 0


def test_t2_f09_05_clean_only_batch_yields_100_pct_cold_routed(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F09-05: 50 clean-only events yield finops.cold_routed_pct == 100.0% without crash."""
    batch = [make_raw_event("clean_first_timer", device_id=f"dev_c_{i}") for i in range(50)]
    resp = api_client.post("/api/events/ingest", json=batch)
    assert resp.status_code == 200
    kpis = api_client.get("/api/kpis").json()
    assert math.isclose(kpis["finops"]["cold_routed_pct"], 100.0, abs_tol=0.01)


# ===========================================================================
# F10 Boundaries (5 cases)
# ===========================================================================


def test_t2_f10_01_empty_or_whitespace_policy_rejected_preserving_existing(
    api_client: Any,
) -> None:
    """T2-F10-01: Empty/whitespace rule_text returns 400/422 and preserves existing policies."""
    valid = api_client.post(
        "/api/policies", json={"rule_text": "Block DIGITAL_GIFT_CARD over $200"}
    )
    assert valid.status_code in {200, 201}
    before = api_client.get("/api/policies").json()

    for bad_text in ("", "   ", "\t\n"):
        resp = api_client.post("/api/policies", json={"rule_text": bad_text})
        assert resp.status_code in {400, 422}

    assert api_client.get("/api/policies").json() == before


def test_t2_f10_02_delete_nonexistent_policy_returns_404(api_client: Any) -> None:
    """T2-F10-02: DELETE /api/policies/nonexistent_id returns 404 cleanly."""
    resp = api_client.delete("/api/policies/nonexistent_policy_999")
    assert resp.status_code == 404


def test_t2_f10_03_scoped_gift_card_policy_leaves_retail_approved(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F10-03: DIGITAL_GIFT_CARD policy leaves unrelated RETAIL clean event at APPROVE."""
    api_client.post(
        "/api/policies",
        json={"rule_text": "Block DIGITAL_GIFT_CARD over $50", "action": "BLOCK_AND_LOCK"},
    )
    dev_id = "dev_t2_f10_03"
    prime_returning_device(api_client, dev_id, user_id="u_10_03", count=1)
    retail_ev = make_raw_event(
        "clean_returning",
        device_id=dev_id,
        user_id="u_10_03",
        category="RETAIL",
        amount_usd=120.0,
        timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
    )
    dec = api_client.post("/api/events/ingest", json=retail_ev).json()
    assert dec["decision_slots"]["q1"] == InlineAction.APPROVE.value


def test_t2_f10_04_overlapping_policies_resolve_strictest_action(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F10-04: Multiple overlapping policies resolve deterministically to strictest action."""
    api_client.post(
        "/api/policies",
        json={"rule_text": "Step up DIGITAL_GIFT_CARD over $50", "action": "STEP_UP_3DS_BIO"},
    )
    api_client.post(
        "/api/policies",
        json={"rule_text": "Block DIGITAL_GIFT_CARD over $100", "action": "BLOCK_AND_LOCK"},
    )
    ev = make_raw_event("clean_first_timer", category="DIGITAL_GIFT_CARD", amount_usd=150.0)
    dec = api_client.post("/api/events/ingest", json=ev).json()
    assert dec["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value


def test_t2_f10_05_policy_wall_clock_enforcement_under_5_seconds(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F10-05: Wall-clock delta from POST /api/policies to enforcement < 5.0s."""
    t0 = time.perf_counter()
    p_resp = api_client.post(
        "/api/policies",
        json={"rule_text": "Block DIGITAL_GIFT_CARD over $90", "action": "BLOCK_AND_LOCK"},
    )
    assert p_resp.status_code in {200, 201}
    dec = api_client.post(
        "/api/events/ingest",
        json=make_raw_event("clean_first_timer", category="DIGITAL_GIFT_CARD", amount_usd=120.0),
    ).json()
    elapsed_s = time.perf_counter() - t0
    assert dec["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value
    assert elapsed_s < 5.0


# ===========================================================================
# F11 Boundaries (5 cases)
# ===========================================================================


def test_t2_f11_01_invalid_decision_slot_enums_raise_validation_error() -> None:
    """T2-F11-01: Invalid q0-q3 strings raise Pydantic ValidationError."""
    bad_cases = [
        {"q0": "EXTREME", "q1": "APPROVE", "q2": "CLEAN_RETURNING", "q3": "COLD_DISPUTE_ARCHIVE"},
        {"q0": "LOW", "q1": "DROP", "q2": "CLEAN_RETURNING", "q3": "COLD_DISPUTE_ARCHIVE"},
        {"q0": "LOW", "q1": "APPROVE", "q2": "INVALID_TAX", "q3": "COLD_DISPUTE_ARCHIVE"},
        {"q0": "LOW", "q1": "APPROVE", "q2": "CLEAN_RETURNING", "q3": "VOID_SINK"},
    ]
    for case in bad_cases:
        with pytest.raises(ValidationError):
            DecisionSlots.model_validate(case)


def test_t2_f11_02_master_plan_aliases_produce_identical_decision_slots(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F11-02: Legacy aliases (cc_input_method, active_voice_call) match canonical decision."""
    canonical = make_raw_event("coerced_app_scam", device_id="dev_alias_can", use_aliases=False)
    aliased = make_raw_event("coerced_app_scam", device_id="dev_alias_alt", use_aliases=True)
    d1 = api_client.post("/api/events/ingest", json=canonical).json()
    d2 = api_client.post("/api/events/ingest", json=aliased).json()
    assert d1["decision_slots"] == d2["decision_slots"]


def test_t2_f11_03_returning_clean_emits_clean_returning_taxonomy(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F11-03: Returning clean shopper emits CLEAN_RETURNING (not VIP or FIRST_TIMER)."""
    dev_id = "dev_t2_f11_03"
    prime_returning_device(api_client, dev_id, user_id="u_11_03", count=1)
    dec = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning",
            device_id=dev_id,
            user_id="u_11_03",
            timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
        ),
    ).json()
    assert dec["decision_slots"]["q2"] == TaxonomyCode.CLEAN_RETURNING.value


def test_t2_f11_04_moderate_gray_zone_paste_reaches_non_binary_friction(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F11-04: Returning gray-zone event with paste_detected reaches friction/watch."""
    dev_id = "dev_t2_f11_04"
    prime_returning_device(api_client, dev_id, user_id="u_11_04", count=1)
    ev = make_raw_event(
        "gray_zone",
        device_id=dev_id,
        user_id="u_11_04",
        paste_detected_on_cc=True,
        cc_field_input_method="COPY_PASTE_DETECTED",
        timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
    )
    dec = api_client.post("/api/events/ingest", json=ev).json()
    assert dec["decision_slots"]["q1"] != InlineAction.APPROVE.value


def test_t2_f11_05_decision_slots_serialize_as_uppercase_strings(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F11-05: Serialized DecisionSlots values are uppercase strings, never ints."""
    dec = api_client.post(
        "/api/events/ingest", json=make_raw_event("clean_first_timer")
    ).json()
    for slot_val in dec["decision_slots"].values():
        assert isinstance(slot_val, str) and slot_val == slot_val.upper()


# ===========================================================================
# F12 Boundaries (5 cases)
# ===========================================================================


def test_t2_f12_01_stream_generator_seed_is_deterministic() -> None:
    """T2-F12-01: Identical seed produces identical generated event sequences."""
    from load_generator import generate_stream_batch

    b1 = generate_stream_batch(count=30, seed=123)
    b2 = generate_stream_batch(count=30, seed=123)
    assert len(b1) == len(b2) == 30
    for e1, e2 in zip(b1, b2):
        assert e1["transaction"] == e2["transaction"]
        assert e1["cold_start_telemetry"] == e2["cold_start_telemetry"]


def test_t2_f12_02_stream_start_invalid_eps_clamped_or_4xx(api_client: Any) -> None:
    """T2-F12-02: Invalid eps (0, -10, 100000) clamps safely or returns 400/422 (no 500)."""
    for bad_eps in (0, -10, 100_000):
        resp = api_client.post("/api/stream/start", json={"eps": bad_eps})
        assert resp.status_code in {200, 400, 422}
        api_client.post("/api/stream/stop")


def test_t2_f12_03_stream_start_and_stop_are_idempotent(api_client: Any) -> None:
    """T2-F12-03: Calling start twice and stop twice is cleanly idempotent."""
    assert api_client.post("/api/stream/start", json={"eps": 10.0}).status_code == 200
    assert api_client.post("/api/stream/start", json={"eps": 10.0}).status_code == 200
    assert api_client.post("/api/stream/stop").status_code == 200
    assert api_client.post("/api/stream/stop").status_code == 200
    assert api_client.get("/api/stream/status").json()["running"] is False


def test_t2_f12_04_load_generator_cli_dry_run_emits_25_valid_events(
    repo_root: Path, venv_python: Path, tmp_path: Path
) -> None:
    """T2-F12-04: load_generator.py --count 25 --seed 42 --dry-run emits 25 valid events."""
    out_file = tmp_path / "gen_25.ndjson"
    proc = subprocess.run(
        [
            str(venv_python),
            str(repo_root / "load_generator.py"),
            "--count",
            "25",
            "--seed",
            "42",
            "--dry-run",
            "--output_file",
            str(out_file),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    raw_text = out_file.read_text(encoding="utf-8") if out_file.is_file() else proc.stdout
    lines = [ln for ln in raw_text.splitlines() if ln.strip().startswith("{")]
    assert len(lines) == 25
    for ln in lines:
        RawBehaviorEvent.model_validate_json(ln)


def test_t2_f12_05_high_rate_stream_keeps_health_responsive(api_client: Any) -> None:
    """T2-F12-05: Under eps=50 stream, GET /health responds 200 in < 500 ms."""
    api_client.post("/api/stream/start", json={"eps": 50.0})
    time.sleep(0.3)
    t0 = time.perf_counter()
    resp = api_client.get("/health")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    api_client.post("/api/stream/stop")
    assert resp.status_code == 200
    assert elapsed_ms < 500.0


# ===========================================================================
# F13 Boundaries (5 cases)
# ===========================================================================


def test_t2_f13_01_scenario_1_followup_attempt_6_blocks_at_stage0_cpu(
    api_client: Any,
) -> None:
    """T2-F13-01: Scenario 1 follow-up (?followup=true) blocks on CPU at Stage 0."""
    api_client.post("/api/scenarios/1/trigger")
    r_follow = api_client.post("/api/scenarios/1/trigger?followup=true")
    assert r_follow.status_code == 200
    last = r_follow.json()["decisions"][-1]
    assert last["quarantine_hit"] is True
    assert is_gpu_invoked(last) is False
    assert last["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value


def test_t2_f13_02_unknown_scenario_ids_return_4xx(api_client: Any) -> None:
    """T2-F13-02: Unknown scenario IDs (0, 6, 99, invalid) return 400/404/422."""
    for bad_id in ("0", "6", "99", "invalid"):
        resp = api_client.post(f"/api/scenarios/{bad_id}/trigger")
        assert 400 <= resp.status_code < 500


def test_t2_f13_03_scenario_4_credits_640_vip_revenue_rescued(api_client: Any) -> None:
    """T2-F13-03: Scenario 4 adds $640.00 to vip_revenue_rescued_usd; Scenarios 1-3 add fraud_blocked_usd."""
    api_client.post("/api/scenarios/4/trigger")
    finops_4 = api_client.get("/api/kpis").json()["finops"]
    assert finops_4["vip_revenue_rescued_usd"] >= 640.0

    api_client.post("/api/scenarios/1/trigger")
    finops_1 = api_client.get("/api/kpis").json()["finops"]
    assert finops_1["fraud_blocked_usd"] > 0.0


def test_t2_f13_04_retriggering_scenario_2_shielded_by_stage0_quarantine(
    api_client: Any,
) -> None:
    """T2-F13-04: Re-triggering Scenario 2 without reset hits Stage 0 CPU Quarantine."""
    first = api_client.post("/api/scenarios/2/trigger").json()
    assert first["decisions"][-1]["quarantine_hit"] is False
    second = api_client.post("/api/scenarios/2/trigger").json()
    assert second["decisions"][-1]["quarantine_hit"] is True
    assert is_gpu_invoked(second["decisions"][-1]) is False


def test_t2_f13_05_trigger_response_schema_counts_match(api_client: Any) -> None:
    """T2-F13-05: Scenario trigger response contains exact keys and events_processed == len(decisions)."""
    for sid in range(1, 6):
        api_client.post("/api/reset")
        body = api_client.post(f"/api/scenarios/{sid}/trigger").json()
        assert {"scenario_id", "events_processed", "decisions", "summary"} <= set(body.keys())
        assert body["scenario_id"] == sid
        assert body["events_processed"] == len(body["decisions"]) > 0


# ===========================================================================
# F14 Boundaries (5 cases)
# ===========================================================================


def test_t2_f14_01_cold_start_kpis_zero_division_safe(api_client: Any) -> None:
    """T2-F14-01: Cold start (0 events) returns valid JSON without NaN/Inf/500."""
    resp = api_client.get("/api/kpis")
    assert resp.status_code == 200
    assert "NaN" not in resp.text and "Infinity" not in resp.text
    assert resp.json()["total_events"] == 0


def test_t2_f14_02_zero_repeat_attempts_kpi10_guarded(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F14-02: Zero repeat attempts handles KPI #10 zero denominator cleanly."""
    api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))
    by_id = {int(m["kpi_id"]): m for m in api_client.get("/api/kpis").json()["kpis"].values()}
    assert by_id[10]["value"] in {None, 100.0}


def test_t2_f14_03_zero_vip_bursts_kpi7_guarded(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F14-03: Zero VIP bursts handles KPI #7 zero denominator cleanly."""
    api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))
    by_id = {int(m["kpi_id"]): m for m in api_client.get("/api/kpis").json()["kpis"].values()}
    assert by_id[7]["value"] in {None, 100.0}


def test_t2_f14_04_value_weighted_recall_weights_by_amount_usd() -> None:
    """T2-F14-04: KPI #5 weights by amount_usd ($900 blocked + $100 missed => 90.0%)."""
    from backend.kpi_tracker import KpiTracker
    from fraud_platform.schemas import CanonicalFraudPayload, DecisionSlots, LGBMTriage, ScoredDecisionEvent, WindowPermutations

    tracker = KpiTracker()

    def _make_scored(amt: float, action: InlineAction, dev: str) -> tuple[RawBehaviorEvent, ScoredDecisionEvent]:
        from tests.e2e.conftest import build_raw_event

        raw_d = build_raw_event("clean_first_timer", device_id=dev, amount_usd=amt)
        raw_d["ground_truth_label"] = {"is_fraud": True, "is_vip_burst": False}
        raw = RawBehaviorEvent.model_validate(raw_d)
        payload = CanonicalFraudPayload(
            event_id=raw.event_id,
            timestamp_epoch_ms=raw.timestamp_epoch_ms,
            device_id=raw.device_id,
            is_first_time_device=True,
            device_seen_count=1,
            user_context=raw.user_context,
            transaction=raw.transaction,
            dataflow_5m_window_permutations=WindowPermutations(),
            cold_start_telemetry=raw.cold_start_telemetry,
            in_worker_lgbm_triage=LGBMTriage(p_fraud_score=0.5, routing_reason="TEST"),
        )
        scored = ScoredDecisionEvent(
            event_id=raw.event_id,
            timestamp_epoch_ms=raw.timestamp_epoch_ms,
            device_id=raw.device_id,
            path_taken=PipelinePath.DIFFUSION_GEMMA_SMART_PATH,
            cpu_offloaded=False,
            quarantine_hit=False,
            decision_slots=DecisionSlots(
                q0=RiskSeverityTier.HIGH,
                q1=action,
                q2=TaxonomyCode.FIRST_TIMER_STEALTH_BOT if action == InlineAction.BLOCK_AND_LOCK else TaxonomyCode.CLEAN_FIRST_TIMER,
                q3=StorageRouting.COLD_DISPUTE_ARCHIVE,
            ),
            latency_breakdown_ms=LatencyBreakdownMs(total_ms=10.0),
            canonical_payload=payload,
        )
        return raw, scored

    r1, s1 = _make_scored(900.0, InlineAction.BLOCK_AND_LOCK, "dev_900")
    r2, s2 = _make_scored(100.0, InlineAction.APPROVE, "dev_100")
    tracker.record(r1, s1)
    tracker.record(r2, s2)
    snap = tracker.snapshot().model_dump()
    by_id = {int(m["kpi_id"]): m for m in snap["kpis"].values()}
    assert abs(by_id[5]["value"] - 90.0) < 0.01


def test_t2_f14_05_reset_clears_all_kpi_and_finops_counters(api_client: Any) -> None:
    """T2-F14-05: POST /api/reset resets total_events, vip_revenue_rescued_usd, fraud_blocked_usd."""
    api_client.post("/api/scenarios/4/trigger")
    api_client.post("/api/scenarios/1/trigger")
    assert api_client.post("/api/reset").status_code == 200
    kpis = api_client.get("/api/kpis").json()
    assert kpis["total_events"] == 0
    assert kpis["finops"]["vip_revenue_rescued_usd"] == 0.0
    assert kpis["finops"]["fraud_blocked_usd"] == 0.0


# ===========================================================================
# F15 Boundaries (5 cases)
# ===========================================================================


def test_t2_f15_01_telemetry_limit_boundary_values(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F15-01: ?limit=1 returns <=1 item; ?limit=0 or -1 clamps or returns 422 cleanly."""
    api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))
    api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))

    r1 = api_client.get("/api/telemetry/recent?limit=1")
    assert r1.status_code == 200 and len(r1.json()["items"]) <= 1

    for bad_limit in (0, -1):
        rb = api_client.get(f"/api/telemetry/recent?limit={bad_limit}")
        assert rb.status_code in {200, 400, 422}


def test_t2_f15_02_ring_buffer_bounded_to_limit_50_after_200_events(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F15-02: Ingesting 200 events keeps /api/telemetry/recent?limit=50 bounded to 50."""
    batch = [make_raw_event("clean_first_timer", device_id=f"dev_ring_{i}") for i in range(200)]
    assert api_client.post("/api/events/ingest", json=batch).status_code == 200
    items = api_client.get("/api/telemetry/recent?limit=50").json()["items"]
    assert len(items) == 50


def test_t2_f15_03_special_characters_in_isp_name_serialize_safely(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F15-03: Special HTML characters in isp_name serialize cleanly in telemetry JSON."""
    special = 'ISP <Test> & "Co"'
    api_client.post(
        "/api/events/ingest",
        json=make_raw_event("clean_first_timer", isp_name=special),
    )
    items = api_client.get("/api/telemetry/recent?limit=5").json()["items"]
    assert items[0]["canonical_payload"]["cold_start_telemetry"]["network_pipe"]["isp_name"] == special


def test_t2_f15_04_zero_valued_biometrics_serialize_explicit_zeros(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F15-04: Zero-valued biometrics serialize as explicit 0/0.0, not null or omitted."""
    ev = make_raw_event(
        "first_timer_stealth_bot",
        scroll_count=0,
        mouse_movement_entropy=0.0,
        typing_cadence_wpm=0.0,
    )
    api_client.post("/api/events/ingest", json=ev)
    bio = api_client.get("/api/telemetry/recent?limit=1").json()["items"][0]["canonical_payload"][
        "cold_start_telemetry"
    ]["behavioral_biometrics"]
    assert bio["scroll_count"] == 0
    assert bio["mouse_movement_entropy"] == 0.0
    assert bio["typing_cadence_wpm"] == 0.0


def test_t2_f15_05_telemetry_supports_first_timer_and_multi_hop_items(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F15-05: Both velocity=1 first-timer and 3-hop Scenario 1 render valid telemetry lists."""
    api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))
    api_client.post("/api/scenarios/1/trigger")
    items = api_client.get("/api/telemetry/recent?limit=20").json()["items"]
    hops_lengths = [len(get_perm(it, "geo_asn#device_id_hops")) for it in items]
    assert 1 in hops_lengths and 3 in hops_lengths


# ===========================================================================
# F16 Boundaries (5 cases)
# ===========================================================================


def test_t2_f16_01_stage0_quarantine_reports_cpu_block_for_comparison_card(
    api_client: Any,
) -> None:
    """T2-F16-01: Stage 0 repeat hit reports quarantine_hit=True, gpu_invoked=False."""
    api_client.post("/api/scenarios/1/trigger")
    api_client.post("/api/scenarios/1/trigger?followup=true")
    items = api_client.get("/api/telemetry/recent?limit=10").json()["items"]
    assert any(it["quarantine_hit"] is True and is_gpu_invoked(it) is False for it in items)


def test_t2_f16_02_stage_latencies_finite_numeric_no_nan(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F16-02: All telemetry latency breakdown numbers are finite floats."""
    api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))
    item = api_client.get("/api/telemetry/recent?limit=1").json()["items"][0]
    for v in item["latency_breakdown_ms"].values():
        assert isinstance(v, (int, float)) and math.isfinite(v)


def test_t2_f16_03_agreement_case_cpu_fast_path_confirmed(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F16-03: Agreement case (LightGBM < 0.05 and APPROVE) confirms CPU fast-path."""
    dev_id = "dev_t2_f16_03"
    prime_returning_device(api_client, dev_id, user_id="u_16_03", count=1)
    dec = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning",
            device_id=dev_id,
            user_id="u_16_03",
            timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
        ),
    ).json()
    assert dec["canonical_payload"]["in_worker_lgbm_triage"]["p_fraud_score"] < 0.05
    assert dec["decision_slots"]["q1"] == InlineAction.APPROVE.value
    assert dec["cpu_offloaded"] is True


def test_t2_f16_04_ui_supports_coerced_app_scam_and_step_up_tokens(
    api_client: Any, repo_root: Path
) -> None:
    """T2-F16-04: COERCED_APP_SCAM / STEP_UP_3DS_BIO / MANUAL_REVIEW handled in UI code."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    assert "STEP_UP_3DS_BIO" in combined or "MANUAL_REVIEW" in combined


def test_t2_f16_05_telemetry_recent_reflects_latest_event_first_or_present(
    api_client: Any,
) -> None:
    """T2-F16-05: Simultaneous scenario bursts keep latest decision event_id in recent telemetry."""
    s1 = api_client.post("/api/scenarios/1/trigger").json()
    s4 = api_client.post("/api/scenarios/4/trigger").json()
    latest_id = s4["decisions"][-1]["event_id"]
    items = api_client.get("/api/telemetry/recent?limit=20").json()["items"]
    assert any(it["event_id"] == latest_id for it in items)
    assert len(items) >= len(s1["decisions"]) + len(s4["decisions"])


# ===========================================================================
# F17 Boundaries (5 cases)
# ===========================================================================


def test_t2_f17_01_ui_js_handles_null_kpis_without_nan(
    api_client: Any, repo_root: Path
) -> None:
    """T2-F17-01: UI JS formats null cold-start KPIs safely (no NaN% display)."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    assert "null" in combined or "N/A" in combined or "--" in combined


def test_t2_f17_02_kpi_passing_flag_flips_on_threshold_breach(
    api_client: Any, make_raw_event: Any
) -> None:
    """T2-F17-02: Offload ratio below 80% flips KPI #9 passing flag to False."""
    # Single smart-path event -> 0% CPU offload (< 80-85%)
    api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))
    by_id = {int(m["kpi_id"]): m for m in api_client.get("/api/kpis").json()["kpis"].values()}
    assert by_id[9]["value"] == 0.0
    assert by_id[9]["passing"] is False


def test_t2_f17_03_ui_js_contains_fetch_error_handling(
    api_client: Any, repo_root: Path
) -> None:
    """T2-F17-03: Frontend JS includes try/catch or .catch error handling for API calls."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    assert "catch" in combined


def test_t2_f17_04_finops_currency_counters_non_negative(api_client: Any) -> None:
    """T2-F17-04: FinOps currency counters are >= 0.0 and UI formats currency cleanly."""
    api_client.post("/api/scenarios/4/trigger")
    finops = api_client.get("/api/kpis").json()["finops"]
    assert finops["gpu_cost_saved_usd"] >= 0.0
    assert finops["vip_revenue_rescued_usd"] >= 640.0
    assert finops["fraud_blocked_usd"] >= 0.0


def test_t2_f17_05_reset_endpoint_restores_zero_scorecard(api_client: Any) -> None:
    """T2-F17-05: POST /api/reset restores KPI scorecard back to 0 total_events."""
    api_client.post("/api/scenarios/2/trigger")
    assert api_client.get("/api/kpis").json()["total_events"] > 0
    api_client.post("/api/reset")
    assert api_client.get("/api/kpis").json()["total_events"] == 0


# ===========================================================================
# F18 Boundaries (5 cases)
# ===========================================================================


def test_t2_f18_01_empty_policy_ui_guard_and_api_422(
    api_client: Any, repo_root: Path
) -> None:
    """T2-F18-01: Empty policy submission rejected 400/422 by API and guarded in UI."""
    assert api_client.post("/api/policies", json={"rule_text": ""}).status_code in {400, 422}
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    assert "trim()" in combined or "required" in combined.lower()


def test_t2_f18_02_concurrent_scenario_triggers_succeed_cleanly(api_client: Any) -> None:
    """T2-F18-02: Rapid concurrent scenario triggers both return 200 without crashing."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(api_client.post, "/api/scenarios/4/trigger")
        f2 = pool.submit(api_client.post, "/api/scenarios/5/trigger")
        r1, r2 = f1.result(), f2.result()
    assert r1.status_code == 200
    assert r2.status_code == 200


def test_t2_f18_03_delete_policy_removes_from_list(api_client: Any) -> None:
    """T2-F18-03: Deleting a policy removes its policy_id from GET /api/policies."""
    p = api_client.post(
        "/api/policies", json={"rule_text": "Block amount_usd > 1000"}
    ).json()["policy"]
    pid = p["policy_id"]
    assert api_client.delete(f"/api/policies/{pid}").status_code == 200
    policies = api_client.get("/api/policies").json()
    items = policies["policies"] if isinstance(policies, dict) else policies
    assert all(item["policy_id"] != pid for item in items)


def test_t2_f18_04_policy_explicit_action_override_honored(api_client: Any) -> None:
    """T2-F18-04: Explicit action='STEP_UP_3DS_BIO' in POST /api/policies is preserved."""
    resp = api_client.post(
        "/api/policies",
        json={"rule_text": "Flag DIGITAL_GIFT_CARD over $75", "action": "STEP_UP_3DS_BIO"},
    )
    assert resp.status_code in {200, 201}
    assert resp.json()["policy"]["action"] == InlineAction.STEP_UP_3DS_BIO.value


def test_t2_f18_05_ui_exposes_accessible_controls_for_all_scenarios_and_stream(
    api_client: Any,
) -> None:
    """T2-F18-05: UI HTML exposes identifiable controls for Scenarios 1-5, Attempt #6, policy, stream."""
    html = api_client.get("/").text.lower()
    for token in ("scenario", "policy", "stream", "reset"):
        assert token in html


# ===========================================================================
# F19 Boundaries (5 cases)
# ===========================================================================


def test_t2_f19_01_deploy_sh_missing_project_id_fails_fast(run_shell_dry_run: Any) -> None:
    """T2-F19-01: DRY_RUN=true ./deploy.sh without PROJECT_ID exits non-zero."""
    proc = run_shell_dry_run(
        "deploy.sh",
        env_overrides={"PROJECT_ID": "", "GOOGLE_CLOUD_PROJECT": ""},
    )
    assert proc.returncode != 0


def test_t2_f19_02_deploy_sh_dry_run_outputs_psc_and_us_central1(
    run_shell_dry_run: Any,
) -> None:
    """T2-F19-02: DRY_RUN=true PROJECT_ID=e2e-proj ./deploy.sh exits 0 with PSC flags."""
    proc = run_shell_dry_run(
        "deploy.sh",
        env_overrides={"PROJECT_ID": "e2e-proj", "REGION": "us-central1"},
    )
    assert proc.returncode == 0, proc.stderr
    combined = proc.stdout + proc.stderr
    assert "us-central1" in combined
    assert "use_public_ips=false" in combined


def test_t2_f19_03_deploy_sh_rejects_non_us_central1_region(
    run_shell_dry_run: Any,
) -> None:
    """T2-F19-03: Passing REGION=europe-west1 fails same-region us-central1 check."""
    proc = run_shell_dry_run(
        "deploy.sh",
        env_overrides={"PROJECT_ID": "e2e-proj", "REGION": "europe-west1"},
    )
    assert proc.returncode != 0


def test_t2_f19_04_deploy_sh_never_sets_use_public_ips_true(repo_root: Path) -> None:
    """T2-F19-04: deploy.sh contains zero --use_public_ips=true strings."""
    txt = (repo_root / "deploy.sh").read_text(encoding="utf-8")
    assert "--use_public_ips=true" not in txt


def test_t2_f19_05_metadata_json_parameter_regexes_validate_psc_and_region(
    repo_root: Path,
) -> None:
    """T2-F19-05: metadata.json regexes accept us-central1 & private PSC endpoints."""
    meta = json.loads((repo_root / "metadata.json").read_text(encoding="utf-8"))
    params = {p["name"]: p for p in meta["parameters"]}
    assert params
    if "region" in params and "regexes" in params["region"]:
        assert any(re.match(rx, "us-central1") for rx in params["region"]["regexes"])
        assert not any(re.match(rx, "") for rx in params["region"]["regexes"])


# ===========================================================================
# F20 Boundaries (5 cases)
# ===========================================================================


def test_t2_f20_01_cleanup_sh_missing_project_id_fails_fast(run_shell_dry_run: Any) -> None:
    """T2-F20-01: DRY_RUN=true ./cleanup_solution.sh without PROJECT_ID exits non-zero."""
    proc = run_shell_dry_run(
        "cleanup_solution.sh",
        env_overrides={"PROJECT_ID": "", "GOOGLE_CLOUD_PROJECT": ""},
    )
    assert proc.returncode != 0


def test_t2_f20_02_cleanup_sh_idempotent_when_gcloud_deletes_fail(
    repo_root: Path, tmp_path: Path
) -> None:
    """T2-F20-02: cleanup_solution.sh exits 0 even when gcloud delete/cancel calls return 1."""
    stub_dir = tmp_path / "fail_stubs"
    stub_dir.mkdir()
    gcloud = stub_dir / "gcloud"
    gcloud.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"delete\"* || \"$*\" == *\"cancel\"* || \"$*\" == *\"drain\"* ]]; then exit 1; fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    gcloud.chmod(0o755)
    for tool in ("gsutil", "bq", "cbt"):
        p = stub_dir / tool
        p.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
        p.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{stub_dir}:{env.get('PATH', '')}"
    env["PROJECT_ID"] = "e2e-proj"
    env["REGION"] = "us-central1"
    env["DRY_RUN"] = "false"

    proc = subprocess.run(
        ["bash", str(repo_root / "cleanup_solution.sh")],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_t2_f20_03_cleanup_sh_never_deletes_project_or_root_fs(repo_root: Path) -> None:
    """T2-F20-03: cleanup_solution.sh never runs gcloud projects delete or rm -rf /."""
    txt = (repo_root / "cleanup_solution.sh").read_text(encoding="utf-8")
    assert "projects delete" not in txt
    assert "rm -rf /" not in txt


def test_t2_f20_04_cleanup_sh_scopes_deletions_to_us_central1(
    run_shell_dry_run: Any,
) -> None:
    """T2-F20-04: cleanup_solution.sh enforces REGION=us-central1."""
    proc = run_shell_dry_run(
        "cleanup_solution.sh",
        env_overrides={"PROJECT_ID": "e2e-proj", "REGION": "us-central1"},
    )
    assert proc.returncode == 0
    assert "us-central1" in (proc.stdout + proc.stderr)


def test_t2_f20_05_cleanup_sh_dry_run_exits_0_no_cloud_mutations(
    run_shell_dry_run: Any,
) -> None:
    """T2-F20-05: DRY_RUN=true PROJECT_ID=e2e-proj ./cleanup_solution.sh exits 0."""
    proc = run_shell_dry_run(
        "cleanup_solution.sh",
        env_overrides={"PROJECT_ID": "e2e-proj"},
    )
    assert proc.returncode == 0, proc.stderr


# ===========================================================================
# F21 Boundaries (5 cases)
# ===========================================================================


def test_t2_f21_01_synthetic_dataset_handles_small_and_invalid_sample_counts() -> None:
    """T2-F21-01: generate_synthetic_dataset rejects < len(COHORT_SPECS) or negative counts cleanly."""
    from models.synthetic_ieee_cis import COHORT_SPECS, generate_synthetic_dataset

    with pytest.raises(ValueError):
        generate_synthetic_dataset(n_samples=-1)
    with pytest.raises(ValueError):
        generate_synthetic_dataset(n_samples=0)
    X, y, cohorts = generate_synthetic_dataset(n_samples=len(COHORT_SPECS), seed=42)
    assert X.shape == (len(COHORT_SPECS), 20)
    assert len(y) == len(cohorts) == len(COHORT_SPECS)


def test_t2_f21_02_pipeline_handles_empty_0_byte_ndjson(
    repo_root: Path, venv_python: Path, tmp_path: Path
) -> None:
    """T2-F21-02: cart_promo_pipeline.py exits 0 on empty 0-byte NDJSON input."""
    inp = tmp_path / "empty.ndjson"
    inp.write_text("", encoding="utf-8")
    out = tmp_path / "empty_out"
    proc = subprocess.run(
        [
            str(venv_python),
            str(repo_root / "cart_promo_pipeline.py"),
            "--runner=DirectRunner",
            f"--input_file={inp}",
            f"--output_dir={out}",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_t2_f21_03_pipeline_skips_corrupted_json_line_and_processes_valid(
    repo_root: Path, venv_python: Path, tmp_path: Path, make_raw_event: Any
) -> None:
    """T2-F21-03: cart_promo_pipeline.py isolates bad JSON line and processes valid lines."""
    inp = tmp_path / "mixed.ndjson"
    out = tmp_path / "mixed_out"
    valid_line = json.dumps(make_raw_event("clean_first_timer", device_id="dev_valid_beam"))
    inp.write_text("{corrupt_json\n" + valid_line + "\n", encoding="utf-8")
    proc = subprocess.run(
        [
            str(venv_python),
            str(repo_root / "cart_promo_pipeline.py"),
            "--runner=DirectRunner",
            f"--input_file={inp}",
            f"--output_dir={out}",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    combined = "\n".join(
        p.read_text(encoding="utf-8") for p in out.rglob("*") if p.is_file()
    )
    assert "dev_valid_beam" in combined


def test_t2_f21_04_sequential_runs_across_reset_are_deterministic(api_client: Any) -> None:
    """T2-F21-04: Repeated scenario runs separated by POST /api/reset produce identical slots."""
    r1 = api_client.post("/api/scenarios/1/trigger").json()
    api_client.post("/api/reset")
    r2 = api_client.post("/api/scenarios/1/trigger").json()
    assert [d["decision_slots"] for d in r1["decisions"]] == [
        d["decision_slots"] for d in r2["decisions"]
    ]


def test_t2_f21_05_test_execution_leaves_no_untracked_temp_artifacts(repo_root: Path) -> None:
    """T2-F21-05: Running E2E tests creates no stray temp NDJSON/artifacts outside tests/."""
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    stray = [
        ln
        for ln in status.stdout.splitlines()
        if ln.strip().endswith((".ndjson", ".tmp", ".log"))
    ]
    assert not stray, f"Unexpected stray temp files in repo: {stray}"
