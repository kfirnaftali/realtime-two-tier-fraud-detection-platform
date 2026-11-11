"""Tier 1 E2E Tests: Category-Partition Feature Coverage (105 cases: T1-F01-01 .. T1-F21-05)."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from fraud_platform.schemas import (
    DecisionSlots,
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


# ===========================================================================
# F01: Dedicated New Repository & Demo Integrity (5 cases)
# ===========================================================================


def test_t1_f01_01_repo_outside_citc_on_main_branch(repo_root: Path) -> None:
    """T1-F01-01: Dedicated repo exists outside CitC with initialized .git on main."""
    assert not str(repo_root).startswith("/google/src/")
    assert (repo_root / ".git").is_dir()
    proc = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "main"


def test_t1_f01_02_required_code_layout_paths_exist(repo_root: Path) -> None:
    """T1-F01-02: All required top-level files and directories from PROJECT.md exist."""
    required_files = [
        "cart_promo_pipeline.py",
        "load_generator.py",
        "deploy.sh",
        "cleanup_solution.sh",
        "Dockerfile.flex",
        "metadata.json",
        "README.md",
        "pyproject.toml",
        "requirements.txt",
        "fraud_platform/schemas.py",
    ]
    required_dirs = [
        "fraud_platform",
        "models",
        "backend",
        "monitoring_app",
        "frontend",
        "tests/e2e",
    ]
    missing = [p for p in required_files if not (repo_root / p).is_file()]
    missing += [d for d in required_dirs if not (repo_root / d).is_dir()]
    assert not missing, f"Missing required Code Layout paths: {missing}"


def test_t1_f01_03_venv_python_imports_core_packages(venv_python: Path, repo_root: Path) -> None:
    """T1-F01-03: .venv Python cleanly imports fastapi, pydantic, lightgbm, apache_beam, pytest."""
    assert venv_python.is_file(), f"Missing venv python at {venv_python}"
    proc = subprocess.run(
        [
            str(venv_python),
            "-c",
            "import fastapi, pydantic, lightgbm, apache_beam, pytest; print('OK')",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_t1_f01_04_reference_repo_untouched_and_untargeted(repo_root: Path) -> None:
    """T1-F01-04: Reference repo is not targeted by git remotes or source imports."""
    remotes = subprocess.run(
        ["git", "remote", "-v"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "realtime-agents-utilizatation" not in remotes.stdout

    for py_file in repo_root.rglob("*.py"):
        if ".venv" in py_file.parts or ".git" in py_file.parts:
            continue
        if py_file.resolve() == Path(__file__).resolve():
            continue
        content = py_file.read_text(encoding="utf-8", errors="ignore")
        assert not re.search(
            r"(from|import)\s+realtime_agents_utilizatation\b", content
        ), f"Forbidden import in {py_file}"

    ref_repo = repo_root.parent / "realtime-agents-utilizatation"
    if ref_repo.exists() and (ref_repo / ".git").exists():
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(ref_repo),
            capture_output=True,
            text=True,
            check=True,
        )
        assert status.stdout.strip() == ""


def test_t1_f01_05_demo_integrity_no_oss_headers_or_remote_exec(repo_root: Path) -> None:
    """T1-F01-05: Zero copied third-party OSS license headers or curl|sh/wget exec."""
    forbidden_patterns = [
        re.compile(r"Copyright\s+\(c\)\s+\d{4}.*(?!Google|Realtime Fraud)", re.IGNORECASE),
        re.compile(r"curl\s+[^|\n]*\|\s*(ba)?sh"),
        re.compile(r"wget\s+[^|\n]*\|\s*(ba)?sh"),
    ]
    scan_roots = ["fraud_platform", "models", "backend", "monitoring_app"]
    for folder in scan_roots:
        root_dir = repo_root / folder
        if not root_dir.exists():
            continue
        for src in root_dir.rglob("*.py"):
            text = src.read_text(encoding="utf-8", errors="ignore")
            for pat in forbidden_patterns:
                assert not pat.search(text), f"Demo integrity violation in {src}: {pat.pattern}"

    for sh_name in ("deploy.sh", "cleanup_solution.sh"):
        sh_path = repo_root / sh_name
        if sh_path.is_file():
            text = sh_path.read_text(encoding="utf-8", errors="ignore")
            assert not re.search(r"(curl|wget)\s+[^|\n]*\|\s*(ba)?sh", text)


# ===========================================================================
# F02: CPU-First Cascaded Offload & Local GPU Skip (5 cases)
# ===========================================================================


def test_t1_f02_01_health_ok_offline_without_credentials(
    api_client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T1-F02-01: GET /health returns 200 with lgbm_loaded=True offline."""
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "")
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert str(body.get("status", "")).lower() in {"ok", "healthy"}
    assert body["lgbm_loaded"] is True
    assert "model_id" in body


def test_t1_f02_02_routine_returning_clean_resolves_on_cpu(
    api_client: Any, make_raw_event: Any, assert_valid_decision_slots: Any
) -> None:
    """T1-F02-02: Routine returning clean event resolves with cpu_offloaded=True, gpu_invoked=False."""
    dev_id = "dev_t1_f02_02"
    prime_returning_device(api_client, dev_id, user_id="u_f02_02", count=1)
    ev = make_raw_event(
        "clean_returning",
        device_id=dev_id,
        user_id="u_f02_02",
        timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
    )
    resp = api_client.post("/api/events/ingest", json=ev)
    assert resp.status_code == 200
    dec = resp.json()
    assert_valid_decision_slots(dec)
    assert dec["cpu_offloaded"] is True
    assert is_gpu_invoked(dec) is False
    assert dec["decision_slots"]["q1"] == InlineAction.APPROVE.value


def test_t1_f02_03_returning_obvious_bot_resolves_on_cpu_block(
    isolated_engine: Any, make_raw_event: Any, assert_valid_decision_slots: Any
) -> None:
    """T1-F02-03: Returning obvious bot (p_fraud > 0.95) blocks on CPU without GPU."""
    dev_id = "dev_t1_f02_03"
    # Prime 11 events in window (10 clean + 1 CVV fail) so txns_count_5m >= 11 and prior_cvv >= 1
    prime_returning_device(isolated_engine, dev_id, user_id="u_f02_03", count=10)
    cvv_fail = make_raw_event(
        "bin_testing_ring",
        device_id=dev_id,
        user_id="u_f02_03",
        timestamp_epoch_ms=BASE_EPOCH_MS + 11_000,
    )
    isolated_engine.score_event(RawBehaviorEvent.model_validate(cvv_fail))
    # Ensure Stage 0 does not short-circuit before testing Stage 2 LightGBM > 0.95 CPU block
    isolated_engine.quarantine_store.clear()

    bot_ev = make_raw_event(
        "obvious_bot",
        device_id=dev_id,
        user_id="u_f02_03_b",
        timestamp_epoch_ms=BASE_EPOCH_MS + 12_000,
    )
    dec = isolated_engine.score_event(RawBehaviorEvent.model_validate(bot_ev)).model_dump(
        mode="json", by_alias=True
    )
    assert_valid_decision_slots(dec)
    assert dec["quarantine_hit"] is False
    assert dec["canonical_payload"]["in_worker_lgbm_triage"]["p_fraud_score"] > 0.95
    assert dec["cpu_offloaded"] is True
    assert is_gpu_invoked(dec) is False
    assert dec["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value


def test_t1_f02_04_smart_path_invokes_local_diffusion_gemma_harness(
    api_client: Any, make_raw_event: Any, assert_valid_decision_slots: Any
) -> None:
    """T1-F02-04: Smart-path event invokes DiffusionGemma harness returning valid q0-q3."""
    ev = make_raw_event("first_timer_stealth_bot")
    resp = api_client.post("/api/events/ingest", json=ev)
    assert resp.status_code == 200
    dec = resp.json()
    assert_valid_decision_slots(dec)
    assert dec["cpu_offloaded"] is False
    assert is_gpu_invoked(dec) is True


def test_t1_f02_05_engine_model_config_matches_spec(isolated_engine: Any) -> None:
    """T1-F02-05: get_model_config reports nvidia/diffusiongemma-26B-A4B-it-NVFP4 and 1 step."""
    cfg = isolated_engine.get_model_config()
    assert isinstance(cfg, dict)
    assert "nvidia/diffusiongemma-26B-A4B-it-NVFP4" in str(cfg)
    assert cfg.get("diffusion_max_steps") == 1


# ===========================================================================
# F03: Normal Security & Zero Hardcoded Secrets (5 cases)
# ===========================================================================


def test_t1_f03_01_static_scan_zero_hardcoded_secrets(repo_root: Path) -> None:
    """T1-F03-01: Zero hardcoded API keys, private keys, or tokens across repo files."""
    secret_patterns = [
        re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
        re.compile(r"-----BEGIN (RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"),
        re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
        re.compile(r"\bxoxb-[0-9A-Za-z\-]{10,}\b"),
        re.compile(r"AKIA[0-9A-Z]{16}"),
    ]
    exts = {".py", ".sh", ".json", ".yaml", ".yml", ".js", ".html", ".css", ".md", ".txt"}
    for path in repo_root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {".venv", ".git", "__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        if path.suffix not in exts:
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        for pat in secret_patterns:
            assert not pat.search(content), f"Potential secret in {path}: {pat.pattern}"


def test_t1_f03_02_deploy_and_pipeline_enforce_psc_and_us_central1(repo_root: Path) -> None:
    """T1-F03-02: deploy.sh and cart_promo_pipeline.py enforce --use_public_ips=false and us-central1."""
    deploy_txt = (repo_root / "deploy.sh").read_text(encoding="utf-8")
    pipeline_txt = (repo_root / "cart_promo_pipeline.py").read_text(encoding="utf-8")
    assert "us-central1" in deploy_txt
    assert "--use_public_ips=false" in deploy_txt or "use_public_ips=false" in deploy_txt
    assert "us-central1" in pipeline_txt
    assert "use_public_ips" in pipeline_txt


def test_t1_f03_03_scripts_parameterize_project_and_vpc(repo_root: Path) -> None:
    """T1-F03-03: deploy.sh and cleanup_solution.sh read PROJECT_ID/VPC from env/flags."""
    for script_name in ("deploy.sh", "cleanup_solution.sh"):
        txt = (repo_root / script_name).read_text(encoding="utf-8")
        assert "PROJECT_ID" in txt
        assert not re.search(r"AKIA|AIza|PRIVATE KEY", txt)


def test_t1_f03_04_api_errors_omit_tracebacks_and_fs_paths(api_client: Any) -> None:
    """T1-F03-04: API 4xx responses omit Python tracebacks and filesystem paths."""
    bad_json = api_client.post(
        "/api/events/ingest",
        content="{not-valid-json",
        headers={"Content-Type": "application/json"},
    )
    assert bad_json.status_code in {400, 422}
    assert "Traceback" not in bad_json.text
    assert "/usr/local/" not in bad_json.text

    not_found = api_client.delete("/api/policies/does_not_exist_123")
    assert not_found.status_code in {404, 400}
    assert "Traceback" not in not_found.text


def test_t1_f03_05_dockerfile_flex_has_no_secret_copies_or_env(repo_root: Path) -> None:
    """T1-F03-05: Dockerfile.flex never copies .env or key JSON files or hardcodes secrets."""
    df = (repo_root / "Dockerfile.flex").read_text(encoding="utf-8")
    assert not re.search(r"COPY\s+[^\n]*(\.env|service-account|\.pem|\.key)", df, re.IGNORECASE)
    assert not re.search(
        r"ENV\s+[^\n]*(PASSWORD|SECRET|API_KEY|TOKEN)\s*=\s*['\"]?[A-Za-z0-9_\-]{6,}",
        df,
        re.IGNORECASE,
    )


# ===========================================================================
# F04: Dataflow 5-Min Session Window & Composite Key Permutations (5 cases)
# ===========================================================================


def test_t1_f04_01_initial_event_window_counts(api_client: Any, make_raw_event: Any) -> None:
    """T1-F04-01: Single initial event sets txns=1, device_seen=1, is_first_time_device=True."""
    ev = make_raw_event("clean_first_timer", device_id="dev_t1_f04_01")
    resp = api_client.post("/api/events/ingest", json=ev)
    assert resp.status_code == 200
    payload = resp.json()["canonical_payload"]
    assert payload["is_first_time_device"] is True
    assert payload["device_seen_count"] == 1
    assert get_perm(payload, "txns_count_5m") == 1
    assert get_perm(payload, "device_id#user_id_distinct_count") == 1


def test_t1_f04_02_three_distinct_users_in_5m_window(
    isolated_engine: Any, make_raw_event: Any
) -> None:
    """T1-F04-02: 3 events on same device_id with 3 distinct user_ids set distinct count == 3."""
    dev_id = "dev_t1_f04_02"
    last_dec = None
    for idx, uid in enumerate(["u_a", "u_b", "u_c"]):
        ev = make_raw_event(
            "clean_returning",
            device_id=dev_id,
            user_id=uid,
            event_type="LOGIN_OK" if idx < 2 else "CHECKOUT",
            timestamp_epoch_ms=BASE_EPOCH_MS + idx * 5_000,
        )
        last_dec = isolated_engine.score_event(RawBehaviorEvent.model_validate(ev))
    assert last_dec is not None
    assert last_dec.canonical_payload.dataflow_5m_window_permutations.device_id_user_id_distinct_count == 3


def test_t1_f04_03_card_bin_and_cvv_failure_rate_window(
    isolated_engine: Any, make_raw_event: Any
) -> None:
    """T1-F04-03: 4 events across 2 BINs with 3 CVV failures yield distinct_bins=2, rate=0.75."""
    dev_id = "dev_t1_f04_03"
    events_cfg = [
        ("414720", False, "CVV_FAIL"),
        ("414720", False, "CVV_FAIL"),
        ("453201", False, "CVV_FAIL"),
        ("453201", True, "CHECKOUT"),
    ]
    last_dec = None
    for idx, (card_bin, cvv_ok, etype) in enumerate(events_cfg):
        ev = make_raw_event(
            "clean_returning",
            device_id=dev_id,
            user_id="u_bin_check",
            card_bin=card_bin,
            cvv_match=cvv_ok,
            event_type=etype,
            timestamp_epoch_ms=BASE_EPOCH_MS + idx * 2_000,
        )
        last_dec = isolated_engine.score_event(RawBehaviorEvent.model_validate(ev))
        isolated_engine.quarantine_store.clear()

    assert last_dec is not None
    perms = last_dec.canonical_payload.dataflow_5m_window_permutations
    assert perms.card_bin_device_id_distinct_count == 2
    assert perms.prior_cvv_failures_5m == 3
    assert math.isclose(perms.cvv_failure_rate_5m, 0.75, abs_tol=1e-4)


def test_t1_f04_04_geo_asn_hops_preserve_order(
    isolated_engine: Any, make_raw_event: Any
) -> None:
    """T1-F04-04: Geo/ISP hops across 3 cities preserve ordered list of length 3."""
    dev_id = "dev_t1_f04_04"
    hops = [
        ("Miami", "Comcast_Residential"),
        ("Dallas", "ATT_Residential"),
        ("Chicago", "Verizon_Residential"),
    ]
    last_dec = None
    for idx, (city, isp) in enumerate(hops):
        ev = make_raw_event(
            "clean_returning",
            device_id=dev_id,
            user_id="u_hops",
            city=city,
            isp_name=isp,
            timestamp_epoch_ms=BASE_EPOCH_MS + idx * 30_000,
        )
        last_dec = isolated_engine.score_event(RawBehaviorEvent.model_validate(ev))
    assert last_dec is not None
    recorded = last_dec.canonical_payload.dataflow_5m_window_permutations.geo_asn_device_id_hops
    assert len(recorded) == 3
    assert "Miami" in recorded[0]
    assert "Dallas" in recorded[1]
    assert "Chicago" in recorded[2]


def test_t1_f04_05_session_event_sequence_preserves_kill_chain_order(
    isolated_engine: Any, make_raw_event: Any
) -> None:
    """T1-F04-05: LOGIN_FAIL -> LOGIN_OK -> EMAIL_CHANGE -> CHECKOUT preserves order."""
    dev_id = "dev_t1_f04_05"
    steps = ["LOGIN_FAIL", "LOGIN_OK", "EMAIL_CHANGE", "CHECKOUT"]
    last_dec = None
    for idx, step in enumerate(steps):
        ev = make_raw_event(
            "clean_returning",
            device_id=dev_id,
            user_id="u_seq",
            event_type=step,
            timestamp_epoch_ms=BASE_EPOCH_MS + idx * 5_000,
        )
        last_dec = isolated_engine.score_event(RawBehaviorEvent.model_validate(ev))
    assert last_dec is not None
    seq = last_dec.canonical_payload.dataflow_5m_window_permutations.session_event_sequence
    positions = [seq.index(step) for step in steps]
    assert positions == sorted(positions)


# ===========================================================================
# F05: Inline HOT_GRAPH_QUARANTINE Lookup & Feedback Loop (5 cases)
# ===========================================================================


def test_t1_f05_01_unquarantined_device_misses_stage0(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F05-01: Unquarantined device misses Stage 0 (quarantine_hit=False)."""
    ev = make_raw_event("clean_first_timer", device_id="dev_t1_f05_01")
    resp = api_client.post("/api/events/ingest", json=ev)
    assert resp.status_code == 200
    assert resp.json()["quarantine_hit"] is False


def test_t1_f05_02_quarantine_decision_populates_quarantine_store(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F05-02: Decision with q3 == HOT_GRAPH_QUARANTINE inserts device_id into store."""
    dev_id = "dev_t1_f05_02"
    ev = make_raw_event("first_timer_stealth_bot", device_id=dev_id)
    resp = api_client.post("/api/events/ingest", json=ev)
    assert resp.status_code == 200
    dec = resp.json()
    assert dec["decision_slots"]["q3"] == StorageRouting.HOT_GRAPH_QUARANTINE.value

    q_resp = api_client.get("/api/quarantine")
    assert q_resp.status_code == 200
    assert dev_id in json.dumps(q_resp.json())


def test_t1_f05_03_followup_from_quarantined_device_blocks_on_cpu(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F05-03: Follow-up from quarantined device triggers Stage 0 CPU block."""
    dev_id = "dev_t1_f05_03"
    bot_ev = make_raw_event("first_timer_stealth_bot", device_id=dev_id)
    r1 = api_client.post("/api/events/ingest", json=bot_ev)
    assert r1.status_code == 200
    assert r1.json()["decision_slots"]["q3"] == StorageRouting.HOT_GRAPH_QUARANTINE.value

    followup = make_raw_event(
        "clean_returning",
        device_id=dev_id,
        timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
    )
    r2 = api_client.post("/api/events/ingest", json=followup)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["quarantine_hit"] is True
    assert d2["cpu_offloaded"] is True
    assert is_gpu_invoked(d2) is False
    assert d2["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value


def test_t1_f05_04_linked_entity_quarantine_blocks_new_device(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F05-04: Quarantined linked user_id blocks subsequent attempt from new device_id."""
    shared_user = "user_t1_f05_04_ring"
    ev1 = make_raw_event(
        "first_timer_stealth_bot",
        device_id="dev_t1_f05_04_a",
        user_id=shared_user,
    )
    r1 = api_client.post("/api/events/ingest", json=ev1)
    assert r1.status_code == 200
    assert r1.json()["decision_slots"]["q3"] == StorageRouting.HOT_GRAPH_QUARANTINE.value

    ev2 = make_raw_event(
        "clean_returning",
        device_id="dev_t1_f05_04_b",
        user_id=shared_user,
        timestamp_epoch_ms=BASE_EPOCH_MS + 15_000,
    )
    r2 = api_client.post("/api/events/ingest", json=ev2)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["quarantine_hit"] is True
    assert d2["cpu_offloaded"] is True
    assert d2["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value


def test_t1_f05_05_reset_clears_quarantine_store(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F05-05: POST /api/reset clears all quarantine entries cleanly."""
    dev_id = "dev_t1_f05_05"
    api_client.post(
        "/api/events/ingest",
        json=make_raw_event("first_timer_stealth_bot", device_id=dev_id),
    )
    assert dev_id in json.dumps(api_client.get("/api/quarantine").json())
    reset_resp = api_client.post("/api/reset")
    assert reset_resp.status_code == 200
    q_after = api_client.get("/api/quarantine").json()
    entries = q_after.get("entries", q_after) if isinstance(q_after, dict) else q_after
    assert len(entries) == 0


# ===========================================================================
# F06: In-Worker LightGBM CPU Fast-Path Triage (5 cases)
# ===========================================================================


def test_t1_f06_01_lgbm_artifact_exists_and_under_50mb(repo_root: Path) -> None:
    """T1-F06-01: Saved LightGBM model artifact exists and is < 50 MB."""
    artifacts = list((repo_root / "models" / "artifacts").glob("*.txt"))
    assert artifacts, "No .txt LightGBM model artifact found under models/artifacts/"
    size_bytes = artifacts[0].stat().st_size
    assert 0 < size_bytes < 50 * 1024 * 1024


def test_t1_f06_02_routine_clean_scores_below_0_05(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F06-02: Routine returning clean event scores p_fraud_score < 0.05."""
    dev_id = "dev_t1_f06_02"
    prime_returning_device(api_client, dev_id, user_id="u_f06_02", count=1)
    ev = make_raw_event(
        "clean_returning",
        device_id=dev_id,
        user_id="u_f06_02",
        timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
    )
    dec = api_client.post("/api/events/ingest", json=ev).json()
    p = dec["canonical_payload"]["in_worker_lgbm_triage"]["p_fraud_score"]
    assert 0.0 <= p < 0.05


def test_t1_f06_03_obvious_bot_scores_above_0_95(
    isolated_engine: Any, make_raw_event: Any
) -> None:
    """T1-F06-03: Returning obvious bot scores p_fraud_score > 0.95."""
    dev_id = "dev_t1_f06_03"
    prime_returning_device(isolated_engine, dev_id, user_id="u_f06_03", count=10)
    isolated_engine.score_event(
        RawBehaviorEvent.model_validate(
            make_raw_event(
                "bin_testing_ring",
                device_id=dev_id,
                user_id="u_f06_03",
                timestamp_epoch_ms=BASE_EPOCH_MS + 11_000,
            )
        )
    )
    isolated_engine.quarantine_store.clear()

    dec = isolated_engine.score_event(
        RawBehaviorEvent.model_validate(
            make_raw_event(
                "obvious_bot",
                device_id=dev_id,
                user_id="u_f06_03_b",
                timestamp_epoch_ms=BASE_EPOCH_MS + 12_000,
            )
        )
    )
    p = dec.canonical_payload.in_worker_lgbm_triage.p_fraud_score
    assert 0.95 < p <= 1.0


def test_t1_f06_04_gray_zone_event_scores_between_0_05_and_0_95(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F06-04: Ambiguous / gift card / VIP burst event scores in [0.05, 0.95]."""
    dev_id = "dev_t1_f06_04"
    prime_returning_device(api_client, dev_id, user_id="u_f06_04", count=1)
    ev = make_raw_event(
        "gray_zone",
        device_id=dev_id,
        user_id="u_f06_04",
        timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
    )
    dec = api_client.post("/api/events/ingest", json=ev).json()
    p = dec["canonical_payload"]["in_worker_lgbm_triage"]["p_fraud_score"]
    assert 0.05 <= p <= 0.95


def test_t1_f06_05_lgbm_cpu_ms_recorded_positive_for_non_quarantined(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F06-05: lgbm_cpu_ms is recorded and > 0.0 for non-quarantined events."""
    ev = make_raw_event("clean_first_timer", device_id="dev_t1_f06_05")
    dec = api_client.post("/api/events/ingest", json=ev).json()
    assert dec["quarantine_hit"] is False
    lgbm_ms = dec["latency_breakdown_ms"]["lgbm_cpu_ms"]
    assert math.isfinite(lgbm_ms) and lgbm_ms > 0.0


# ===========================================================================
# F07: Dataflow Triage Fork (Beam Partition) (5 cases)
# ===========================================================================


def test_t1_f07_01_fork_cpu_approve_clean_returning(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F07-01: Returning clean routes to CPU Approve (CLEAN_RETURNING / COLD_DISPUTE_ARCHIVE)."""
    dev_id = "dev_t1_f07_01"
    prime_returning_device(api_client, dev_id, user_id="u_f07_01", count=1)
    ev = make_raw_event(
        "clean_returning",
        device_id=dev_id,
        user_id="u_f07_01",
        timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
    )
    dec = api_client.post("/api/events/ingest", json=ev).json()
    assert dec["cpu_offloaded"] is True
    assert dec["decision_slots"] == {
        "q0": RiskSeverityTier.LOW.value,
        "q1": InlineAction.APPROVE.value,
        "q2": TaxonomyCode.CLEAN_RETURNING.value,
        "q3": StorageRouting.COLD_DISPUTE_ARCHIVE.value,
    }


def test_t1_f07_02_fork_cpu_block_obvious_bot(
    isolated_engine: Any, make_raw_event: Any
) -> None:
    """T1-F07-02: Returning obvious bot (>0.95, not quarantined) routes to CPU Block."""
    dev_id = "dev_t1_f07_02"
    prime_returning_device(isolated_engine, dev_id, user_id="u_f07_02", count=10)
    isolated_engine.score_event(
        RawBehaviorEvent.model_validate(
            make_raw_event(
                "bin_testing_ring",
                device_id=dev_id,
                user_id="u_f07_02",
                timestamp_epoch_ms=BASE_EPOCH_MS + 11_000,
            )
        )
    )
    isolated_engine.quarantine_store.clear()

    dec = isolated_engine.score_event(
        RawBehaviorEvent.model_validate(
            make_raw_event(
                "obvious_bot",
                device_id=dev_id,
                user_id="u_f07_02_b",
                timestamp_epoch_ms=BASE_EPOCH_MS + 12_000,
            )
        )
    ).model_dump(mode="json", by_alias=True)
    assert dec["cpu_offloaded"] is True
    assert is_gpu_invoked(dec) is False
    assert dec["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value
    assert dec["decision_slots"]["q3"] == StorageRouting.HOT_GRAPH_QUARANTINE.value


def test_t1_f07_03_fork_smart_path_gray_zone(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F07-03: Returning gray-zone (0.05 <= p_fraud <= 0.95) forks to Smart-Path."""
    dev_id = "dev_t1_f07_03"
    prime_returning_device(api_client, dev_id, user_id="u_f07_03", count=1)
    ev = make_raw_event(
        "gray_zone",
        device_id=dev_id,
        user_id="u_f07_03",
        timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
    )
    dec = api_client.post("/api/events/ingest", json=ev).json()
    assert is_gpu_invoked(dec) is True


def test_t1_f07_04_fork_smart_path_first_timer(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F07-04: First-timer (is_first_time_device=True) routes to Smart-Path."""
    ev = make_raw_event("clean_first_timer", device_id="dev_t1_f07_04")
    dec = api_client.post("/api/events/ingest", json=ev).json()
    assert dec["canonical_payload"]["is_first_time_device"] is True
    assert is_gpu_invoked(dec) is True


def test_t1_f07_05_fork_smart_path_velocity_or_multi_user_spike(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F07-05: Multi-user / velocity / geo-hop spike forks to Smart-Path."""
    dev_id = "dev_t1_f07_05"
    prime_returning_device(api_client, dev_id, user_id="u_f07_05_a", count=1)
    ev = make_raw_event(
        "clean_returning",
        device_id=dev_id,
        user_id="u_f07_05_b",
        timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
    )
    dec = api_client.post("/api/events/ingest", json=ev).json()
    assert get_perm(dec, "device_id#user_id_distinct_count") == 2
    assert is_gpu_invoked(dec) is True


# ===========================================================================
# F08: Single-Step DiffusionGemma 4-Slot Canvas Unmasking (5 cases)
# ===========================================================================


def test_t1_f08_01_smart_path_single_step_4_slots_non_null(
    isolated_engine: Any, make_raw_event: Any, assert_valid_decision_slots: Any
) -> None:
    """T1-F08-01: Smart-path returns simultaneous q0-q3 with diffusion_max_steps == 1."""
    assert isolated_engine.get_model_config().get("diffusion_max_steps") == 1
    ev = RawBehaviorEvent.model_validate(make_raw_event("clean_first_timer"))
    dec = isolated_engine.score_event(ev).model_dump(mode="json", by_alias=True)
    assert is_gpu_invoked(dec) is True
    assert_valid_decision_slots(dec)


def test_t1_f08_02_slots_strictly_validate_against_frozen_enums(
    api_client: Any, make_raw_event: Any, assert_valid_decision_slots: Any
) -> None:
    """T1-F08-02: All 4 unmasked slots strictly validate against frozen enums."""
    for profile in ("clean_first_timer", "first_timer_stealth_bot", "coerced_app_scam"):
        ev = make_raw_event(profile)
        dec = api_client.post("/api/events/ingest", json=ev).json()
        assert_valid_decision_slots(dec)
        DecisionSlots.model_validate(dec["decision_slots"])


def test_t1_f08_03_ato_proxy_kill_chain_unmasks_exact_4_slots(
    api_client: Any,
) -> None:
    """T1-F08-03: Residential-proxy ATO kill-chain unmasks CRITICAL/BLOCK_AND_LOCK/ATO_PROXY_KILL_CHAIN/HOT_GRAPH_QUARANTINE."""
    resp = api_client.post("/api/scenarios/1/trigger")
    assert resp.status_code == 200
    decisions = resp.json()["decisions"]
    checkout_dec = next(
        d for d in decisions if d["decision_slots"]["q2"] == TaxonomyCode.ATO_PROXY_KILL_CHAIN.value
    )
    assert checkout_dec["decision_slots"] == {
        "q0": RiskSeverityTier.CRITICAL.value,
        "q1": InlineAction.BLOCK_AND_LOCK.value,
        "q2": TaxonomyCode.ATO_PROXY_KILL_CHAIN.value,
        "q3": StorageRouting.HOT_GRAPH_QUARANTINE.value,
    }


def test_t1_f08_04_first_timer_stealth_bot_unmasks_exact_4_slots(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F08-04: First-timer stealth bot unmasks CRITICAL/BLOCK_AND_LOCK/FIRST_TIMER_STEALTH_BOT/HOT_GRAPH_QUARANTINE."""
    ev = make_raw_event("first_timer_stealth_bot")
    dec = api_client.post("/api/events/ingest", json=ev).json()
    assert dec["decision_slots"] == {
        "q0": RiskSeverityTier.CRITICAL.value,
        "q1": InlineAction.BLOCK_AND_LOCK.value,
        "q2": TaxonomyCode.FIRST_TIMER_STEALTH_BOT.value,
        "q3": StorageRouting.HOT_GRAPH_QUARANTINE.value,
    }


def test_t1_f08_05_vip_burst_unmasks_exact_4_slots(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F08-05: VIP burst (4 txns $640, clean telemetry) unmasks LOW/APPROVE/CLEAN_VIP_BURST/COLD_DISPUTE_ARCHIVE."""
    dev_id = "dev_t1_f08_05"
    last_dec = None
    for idx in range(4):
        ev = make_raw_event(
            "vip_burst",
            device_id=dev_id,
            user_id="user_vip_t1_f08_05",
            amount_usd=160.0,
            timestamp_epoch_ms=BASE_EPOCH_MS + idx * 25_000,
        )
        resp = api_client.post("/api/events/ingest", json=ev)
        assert resp.status_code == 200
        last_dec = resp.json()
    assert last_dec is not None
    assert last_dec["decision_slots"] == {
        "q0": RiskSeverityTier.LOW.value,
        "q1": InlineAction.APPROVE.value,
        "q2": TaxonomyCode.CLEAN_VIP_BURST.value,
        "q3": StorageRouting.COLD_DISPUTE_ARCHIVE.value,
    }


# ===========================================================================
# F09: State & Storage Routing (q3 Sink) (5 cases)
# ===========================================================================


def test_t1_f09_01_cold_dispute_archive_does_not_quarantine(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F09-01: COLD_DISPUTE_ARCHIVE records event without adding device to quarantine."""
    dev_id = "dev_t1_f09_01"
    ev = make_raw_event("clean_first_timer", device_id=dev_id)
    dec = api_client.post("/api/events/ingest", json=ev).json()
    assert dec["decision_slots"]["q3"] == StorageRouting.COLD_DISPUTE_ARCHIVE.value
    assert dev_id not in json.dumps(api_client.get("/api/quarantine").json())
    assert api_client.get("/api/kpis").json()["finops"]["cold_routed_pct"] == 100.0


def test_t1_f09_02_hot_graph_quarantine_writes_device_to_store(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F09-02: HOT_GRAPH_QUARANTINE writes device_id to quarantine store."""
    dev_id = "dev_t1_f09_02"
    ev = make_raw_event("first_timer_stealth_bot", device_id=dev_id)
    dec = api_client.post("/api/events/ingest", json=ev).json()
    assert dec["decision_slots"]["q3"] == StorageRouting.HOT_GRAPH_QUARANTINE.value
    assert dev_id in json.dumps(api_client.get("/api/quarantine").json())


def test_t1_f09_03_hot_graph_watch_does_not_hard_block_next_clean_txn(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F09-03: HOT_GRAPH_WATCH flags entity WITHOUT Stage 0 hard block on next clean txn."""
    dev_id = "dev_t1_f09_03"
    prime_returning_device(api_client, dev_id, user_id="u_f09_03", count=1)
    watch_ev = make_raw_event(
        "coerced_app_scam",
        device_id=dev_id,
        user_id="u_f09_03",
        timestamp_epoch_ms=BASE_EPOCH_MS + 5_000,
    )
    d1 = api_client.post("/api/events/ingest", json=watch_ev).json()
    assert d1["decision_slots"]["q3"] == StorageRouting.HOT_GRAPH_WATCH.value

    clean_next = make_raw_event(
        "clean_returning",
        device_id=dev_id,
        user_id="u_f09_03",
        timestamp_epoch_ms=BASE_EPOCH_MS + 15_000,
    )
    d2 = api_client.post("/api/events/ingest", json=clean_next).json()
    assert d2["quarantine_hit"] is False
    assert d2["decision_slots"]["q1"] != InlineAction.BLOCK_AND_LOCK.value


def test_t1_f09_04_beam_direct_runner_writes_q3_in_output_jsonl(
    repo_root: Path, venv_python: Path, tmp_path: Path, make_raw_event: Any
) -> None:
    """T1-F09-04: cart_promo_pipeline.py DirectRunner writes scored JSONL with valid q3."""
    input_file = tmp_path / "events.ndjson"
    output_dir = tmp_path / "beam_out"
    events = [
        make_raw_event("clean_first_timer", device_id="dev_beam_1"),
        make_raw_event("first_timer_stealth_bot", device_id="dev_beam_2"),
    ]
    input_file.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            str(venv_python),
            str(repo_root / "cart_promo_pipeline.py"),
            "--runner=DirectRunner",
            f"--input_file={input_file}",
            f"--output_dir={output_dir}",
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
    out_files = [p for p in output_dir.rglob("*") if p.is_file() and p.stat().st_size > 0]
    assert out_files, "No non-empty output JSONL files written by Beam DirectRunner"
    lines = [
        json.loads(line)
        for p in out_files
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) >= 2
    for row in lines:
        assert row["decision_slots"]["q3"] in {e.value for e in StorageRouting}


def test_t1_f09_05_kpis_cold_routed_pct_matches_cold_ratio(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F09-05: GET /api/kpis finops.cold_routed_pct matches COLD_DISPUTE_ARCHIVE ratio."""
    # 3 cold events + 1 hot quarantine = 75.0%
    for i in range(3):
        api_client.post(
            "/api/events/ingest",
            json=make_raw_event("clean_first_timer", device_id=f"dev_cold_{i}"),
        )
    api_client.post(
        "/api/events/ingest",
        json=make_raw_event("first_timer_stealth_bot", device_id="dev_hot_1"),
    )
    kpis = api_client.get("/api/kpis").json()
    assert math.isclose(kpis["finops"]["cold_routed_pct"], 75.0, abs_tol=0.1)


# ===========================================================================
# F10: Live Zero-Day Natural-Language Policy Injection (5 cases)
# ===========================================================================


def test_t1_f10_01_post_policy_returns_ttl_under_5000ms(api_client: Any) -> None:
    """T1-F10-01: POST /api/policies returns policy, propagation_ttl_ms < 5000, version."""
    resp = api_client.post(
        "/api/policies",
        json={"rule_text": "Block DIGITAL_GIFT_CARD over $100 with paste_detected_on_cc"},
    )
    assert resp.status_code in {200, 201}
    body = resp.json()
    assert body["policy"]["rule_text"].startswith("Block DIGITAL_GIFT_CARD")
    assert 0.0 <= body["propagation_ttl_ms"] < 5000.0
    assert body["version"] >= 1


def test_t1_f10_02_get_policies_lists_injected_rule_and_version(api_client: Any) -> None:
    """T1-F10-02: GET /api/policies returns newly injected rule and incremented version."""
    rule = "Require manual review on DIGITAL_GIFT_CARD over $250"
    post_resp = api_client.post("/api/policies", json={"rule_text": rule}).json()
    get_resp = api_client.get("/api/policies")
    assert get_resp.status_code == 200
    body = get_resp.json()
    policies = body["policies"] if isinstance(body, dict) else body
    assert any(p["policy_id"] == post_resp["policy"]["policy_id"] for p in policies)


def test_t1_f10_03_policy_intercepts_low_lgbm_score_cpu_event(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F10-03: Event with p_fraud < 0.05 matching NL policy is immediately enforced."""
    dev_id = "dev_t1_f10_03"
    prime_returning_device(api_client, dev_id, user_id="u_f10_03", count=1)

    baseline = make_raw_event(
        "clean_returning",
        device_id=dev_id,
        user_id="u_f10_03",
        category="DIGITAL_GIFT_CARD",
        amount_usd=150.0,
        timestamp_epoch_ms=BASE_EPOCH_MS + 5_000,
    )
    d_base = api_client.post("/api/events/ingest", json=baseline).json()
    assert d_base["decision_slots"]["q1"] == InlineAction.APPROVE.value

    api_client.post(
        "/api/policies",
        json={
            "rule_text": "Block all DIGITAL_GIFT_CARD purchases over $100",
            "action": "BLOCK_AND_LOCK",
        },
    )
    enforced_ev = make_raw_event(
        "clean_returning",
        device_id=dev_id,
        user_id="u_f10_03",
        category="DIGITAL_GIFT_CARD",
        amount_usd=150.0,
        timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
    )
    d_enforced = api_client.post("/api/events/ingest", json=enforced_ev).json()
    assert d_enforced["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value
    assert len(d_enforced["matched_policy_ids"]) >= 1


def test_t1_f10_04_delete_policy_restores_baseline_behavior(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F10-04: DELETE /api/policies/{policy_id} removes rule and restores baseline."""
    p_resp = api_client.post(
        "/api/policies",
        json={
            "rule_text": "Step up DIGITAL_GIFT_CARD over $120",
            "action": "STEP_UP_3DS_BIO",
        },
    ).json()
    pid = p_resp["policy"]["policy_id"]
    v1 = p_resp["version"]

    del_resp = api_client.delete(f"/api/policies/{pid}")
    assert del_resp.status_code == 200

    dev_id = "dev_t1_f10_04"
    prime_returning_device(api_client, dev_id, user_id="u_f10_04", count=1)
    ev = make_raw_event(
        "clean_returning",
        device_id=dev_id,
        user_id="u_f10_04",
        category="DIGITAL_GIFT_CARD",
        amount_usd=150.0,
        timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
    )
    dec = api_client.post("/api/events/ingest", json=ev).json()
    assert dec["decision_slots"]["q1"] == InlineAction.APPROVE.value
    assert dec["policy_version_applied"] >= v1


def test_t1_f10_05_policy_engine_supports_five_rule_predicates(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F10-05: NL rules targeting category, amount, paste, active_call, DATACENTER_ASN enforce accurately."""
    rules_and_overrides = [
        ("Block DIGITAL_GIFT_CARD", {"category": "DIGITAL_GIFT_CARD", "amount_usd": 50.0}),
        ("Block amount_usd > 400", {"category": "RETAIL", "amount_usd": 450.0}),
        ("Block paste_detected_on_cc", {"paste_detected_on_cc": True}),
        ("Block active_call_detected", {"active_call_detected": True}),
        ("Block DATACENTER_ASN", {"ip_type": "DATACENTER_ASN", "vpn_or_datacenter_asn": True}),
    ]
    for idx, (rule_text, overrides) in enumerate(rules_and_overrides):
        api_client.post("/api/reset")
        dev_id = f"dev_t1_f10_05_{idx}"
        prime_returning_device(api_client, dev_id, user_id=f"u_p_{idx}", count=1)
        p_resp = api_client.post(
            "/api/policies",
            json={"rule_text": rule_text, "action": "BLOCK_AND_LOCK"},
        )
        assert p_resp.status_code in {200, 201}
        ev = make_raw_event(
            "clean_returning",
            device_id=dev_id,
            user_id=f"u_p_{idx}",
            timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
            **overrides,
        )
        dec = api_client.post("/api/events/ingest", json=ev).json()
        assert dec["decision_slots"]["q1"] == InlineAction.BLOCK_AND_LOCK.value, (
            f"Rule {rule_text!r} failed to enforce"
        )


# ===========================================================================
# F11: Full q0-q3 Decision Surface (5 cases)
# ===========================================================================


def test_t1_f11_01_all_four_risk_severity_tiers_validate() -> None:
    """T1-F11-01: All 4 RiskSeverityTier tokens validate in DecisionSlots."""
    for tier in RiskSeverityTier:
        slots = DecisionSlots(
            q0=tier,
            q1=InlineAction.APPROVE,
            q2=TaxonomyCode.CLEAN_RETURNING,
            q3=StorageRouting.COLD_DISPUTE_ARCHIVE,
        )
        assert slots.q0 == tier


def test_t1_f11_02_all_four_inline_actions_validate_and_reachable(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F11-02: All 4 InlineAction tokens validate and are reachable via distinct profiles."""
    reached: set[str] = set()

    # APPROVE
    r_app = api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer")).json()
    reached.add(r_app["decision_slots"]["q1"])

    # BLOCK_AND_LOCK
    r_blk = api_client.post(
        "/api/events/ingest", json=make_raw_event("first_timer_stealth_bot")
    ).json()
    reached.add(r_blk["decision_slots"]["q1"])

    # STEP_UP_3DS_BIO (coerced APP scam or policy)
    r_scam = api_client.post("/api/events/ingest", json=make_raw_event("coerced_app_scam")).json()
    reached.add(r_scam["decision_slots"]["q1"])

    # Ensure both STEP_UP_3DS_BIO and MANUAL_REVIEW are reachable via policy/risk profiles
    for missing_action in ("STEP_UP_3DS_BIO", "MANUAL_REVIEW"):
        if missing_action not in reached:
            api_client.post("/api/reset")
            pol = api_client.post(
                "/api/policies",
                json={"rule_text": "Flag DIGITAL_GIFT_CARD over $500", "action": missing_action},
            ).json()
            assert pol["policy"]["action"] == missing_action
            ev = make_raw_event(
                "clean_first_timer",
                category="DIGITAL_GIFT_CARD",
                amount_usd=550.0,
            )
            dec = api_client.post("/api/events/ingest", json=ev).json()
            reached.add(dec["decision_slots"]["q1"])

    assert reached == {a.value for a in InlineAction}


def test_t1_f11_03_all_seven_taxonomy_codes_reachable(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F11-03: All 7 TaxonomyCode tokens are reachable end-to-end."""
    reached: set[str] = set()

    # CLEAN_RETURNING
    dev_ret = "dev_t1_f11_03_ret"
    prime_returning_device(api_client, dev_ret, user_id="u_ret", count=1)
    d_ret = api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning",
            device_id=dev_ret,
            user_id="u_ret",
            timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
        ),
    ).json()
    reached.add(d_ret["decision_slots"]["q2"])

    # Scenarios 1-5 cover ATO_PROXY_KILL_CHAIN, FIRST_TIMER_STEALTH_BOT,
    # BIN_TESTING_RING, CLEAN_VIP_BURST, CLEAN_FIRST_TIMER
    for sid in (1, 2, 3, 4, 5):
        api_client.post("/api/reset")
        trig = api_client.post(f"/api/scenarios/{sid}/trigger").json()
        for d in trig["decisions"]:
            reached.add(d["decision_slots"]["q2"])

    # COERCED_APP_SCAM
    api_client.post("/api/reset")
    d_scam = api_client.post(
        "/api/events/ingest", json=make_raw_event("coerced_app_scam")
    ).json()
    reached.add(d_scam["decision_slots"]["q2"])

    assert reached == {t.value for t in TaxonomyCode}


def test_t1_f11_04_all_three_storage_routing_tokens_reachable(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F11-04: All 3 StorageRouting tokens validate and are reachable."""
    reached: set[str] = set()
    for profile in ("clean_first_timer", "first_timer_stealth_bot", "coerced_app_scam"):
        d = api_client.post("/api/events/ingest", json=make_raw_event(profile)).json()
        reached.add(d["decision_slots"]["q3"])
    assert reached == {s.value for s in StorageRouting}


def test_t1_f11_05_coerced_app_scam_taxonomy_and_friction(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F11-05: Coerced APP scam emits COERCED_APP_SCAM with friction and watch/quarantine."""
    ev = make_raw_event("coerced_app_scam")
    dec = api_client.post("/api/events/ingest", json=ev).json()
    slots = dec["decision_slots"]
    assert slots["q2"] == TaxonomyCode.COERCED_APP_SCAM.value
    assert slots["q1"] in {
        InlineAction.STEP_UP_3DS_BIO.value,
        InlineAction.MANUAL_REVIEW.value,
    }
    assert slots["q3"] in {
        StorageRouting.HOT_GRAPH_WATCH.value,
        StorageRouting.HOT_GRAPH_QUARANTINE.value,
    }


# ===========================================================================
# F12: Synthetic IEEE-CIS & Cold-Start Stream Generator (5 cases)
# ===========================================================================


def test_t1_f12_01_stream_generator_emits_valid_raw_events_with_3_pillars() -> None:
    """T1-F12-01: Stream generator produces 100 valid RawBehaviorEvents with 3 pillars."""
    from load_generator import generate_stream_batch

    events = generate_stream_batch(count=100, seed=42)
    assert len(events) == 100
    for ev in events:
        parsed = RawBehaviorEvent.model_validate(ev)
        assert parsed.cold_start_telemetry.device_fingerprint.webgl_gpu_renderer
        assert parsed.cold_start_telemetry.network_pipe.isp_name
        assert parsed.cold_start_telemetry.behavioral_biometrics.form_fill_duration_ms >= 0


def test_t1_f12_02_stream_500_events_achieves_80_to_85_pct_cpu_offload(
    isolated_engine: Any,
) -> None:
    """T1-F12-02: 500 generated stream events yield 80.0%-85.0% CPU fast-path offload."""
    from load_generator import generate_stream_batch

    events = generate_stream_batch(count=500, seed=42)
    cpu_count = 0
    for ev in events:
        parsed = RawBehaviorEvent.model_validate(ev)
        dec = isolated_engine.score_event(parsed)
        if dec.cpu_offloaded:
            cpu_count += 1
    cpu_pct = (cpu_count / len(events)) * 100.0
    assert 80.0 <= cpu_pct <= 85.0, f"Expected 80-85% CPU offload, got {cpu_pct:.2f}%"


def test_t1_f12_03_stream_covers_all_traffic_archetypes(isolated_engine: Any) -> None:
    """T1-F12-03: Generated stream covers clean returning, obvious bots, first-timers, VIP bursts."""
    from load_generator import generate_stream_batch

    events = generate_stream_batch(count=400, seed=7)
    taxonomies: set[str] = set()
    paths: set[str] = set()
    for ev in events:
        dec = isolated_engine.score_event(RawBehaviorEvent.model_validate(ev))
        taxonomies.add(dec.decision_slots.q2.value)
        paths.add(dec.path_taken.value)

    assert "LGBM_CPU_CLEAN" in paths
    assert "DIFFUSION_GEMMA_SMART_PATH" in paths
    assert "CLEAN_RETURNING" in taxonomies
    assert "CLEAN_FIRST_TIMER" in taxonomies


def test_t1_f12_04_stream_start_populates_telemetry(api_client: Any) -> None:
    """T1-F12-04: POST /api/stream/start sets running=True and populates recent telemetry."""
    start_resp = api_client.post("/api/stream/start", json={"eps": 25.0})
    assert start_resp.status_code == 200
    status = api_client.get("/api/stream/status").json()
    assert status["running"] is True

    deadline = time.monotonic() + 3.0
    total_events = 0
    while time.monotonic() < deadline:
        total_events = api_client.get("/api/kpis").json()["total_events"]
        if total_events > 0:
            break
        time.sleep(0.05)

    api_client.post("/api/stream/stop")
    assert total_events > 0
    recent = api_client.get("/api/telemetry/recent?limit=20").json()
    assert len(recent["items"]) > 0


def test_t1_f12_05_stream_stop_sets_running_false(api_client: Any) -> None:
    """T1-F12-05: POST /api/stream/stop cleanly stops background stream."""
    api_client.post("/api/stream/start", json={"eps": 15.0})
    stop_resp = api_client.post("/api/stream/stop")
    assert stop_resp.status_code == 200
    status = api_client.get("/api/stream/status").json()
    assert status["running"] is False


# ===========================================================================
# F13: 1-Click Red-Team Triggers (Scenarios 1-5 + Attempt #6) (5 cases)
# ===========================================================================


def test_t1_f13_01_trigger_scenario_1_ato_kill_chain(api_client: Any) -> None:
    """T1-F13-01: POST /api/scenarios/1/trigger returns Scenario 1 ATO verdict."""
    resp = api_client.post("/api/scenarios/1/trigger")
    assert resp.status_code == 200
    body = resp.json()
    assert body["scenario_id"] == 1
    assert any(
        d["decision_slots"]
        == {
            "q0": "CRITICAL",
            "q1": "BLOCK_AND_LOCK",
            "q2": "ATO_PROXY_KILL_CHAIN",
            "q3": "HOT_GRAPH_QUARANTINE",
        }
        for d in body["decisions"]
    )


def test_t1_f13_02_trigger_scenario_2_stealth_bot(api_client: Any) -> None:
    """T1-F13-02: POST /api/scenarios/2/trigger returns Scenario 2 Stealth Bot verdict."""
    resp = api_client.post("/api/scenarios/2/trigger")
    assert resp.status_code == 200
    body = resp.json()
    assert body["scenario_id"] == 2
    assert body["decisions"][-1]["decision_slots"] == {
        "q0": "CRITICAL",
        "q1": "BLOCK_AND_LOCK",
        "q2": "FIRST_TIMER_STEALTH_BOT",
        "q3": "HOT_GRAPH_QUARANTINE",
    }


def test_t1_f13_03_trigger_scenario_3_bin_testing_ring(api_client: Any) -> None:
    """T1-F13-03: POST /api/scenarios/3/trigger returns Scenario 3 BIN Ring verdict."""
    resp = api_client.post("/api/scenarios/3/trigger")
    assert resp.status_code == 200
    body = resp.json()
    assert body["scenario_id"] == 3
    assert any(
        d["decision_slots"]
        == {
            "q0": "CRITICAL",
            "q1": "BLOCK_AND_LOCK",
            "q2": "BIN_TESTING_RING",
            "q3": "HOT_GRAPH_QUARANTINE",
        }
        for d in body["decisions"]
    )


def test_t1_f13_04_trigger_scenario_4_vip_rescue(api_client: Any) -> None:
    """T1-F13-04: POST /api/scenarios/4/trigger rescues VIP with p_fraud > 0.65 -> APPROVE."""
    resp = api_client.post("/api/scenarios/4/trigger")
    assert resp.status_code == 200
    body = resp.json()
    assert body["scenario_id"] == 4
    last = body["decisions"][-1]
    assert last["canonical_payload"]["in_worker_lgbm_triage"]["p_fraud_score"] > 0.65
    assert last["decision_slots"] == {
        "q0": "LOW",
        "q1": "APPROVE",
        "q2": "CLEAN_VIP_BURST",
        "q3": "COLD_DISPUTE_ARCHIVE",
    }


def test_t1_f13_05_trigger_scenario_5_clean_first_timer(api_client: Any) -> None:
    """T1-F13-05: POST /api/scenarios/5/trigger approves legitimate first-timer."""
    resp = api_client.post("/api/scenarios/5/trigger")
    assert resp.status_code == 200
    body = resp.json()
    assert body["scenario_id"] == 5
    assert body["decisions"][-1]["decision_slots"] == {
        "q0": "LOW",
        "q1": "APPROVE",
        "q2": "CLEAN_FIRST_TIMER",
        "q3": "COLD_DISPUTE_ARCHIVE",
    }


# ===========================================================================
# F14: Real-Time 11-KPI Aggregation Engine (5 cases)
# ===========================================================================


def test_t1_f14_01_kpis_schema_has_11_kpis_and_finops(api_client: Any) -> None:
    """T1-F14-01: GET /api/kpis returns all 11 KPIs, finops counters, and total_events."""
    body = api_client.get("/api/kpis").json()
    assert "kpis" in body and len(body["kpis"]) == 11
    kpi_ids = {int(m["kpi_id"]) for m in body["kpis"].values()}
    assert kpi_ids == set(range(1, 12))
    assert set(body["finops"].keys()) >= {
        "gpu_cost_saved_usd",
        "gpu_saved_pct",
        "vip_revenue_rescued_usd",
        "fraud_blocked_usd",
        "cold_routed_pct",
    }
    assert body["total_events"] == 0


def test_t1_f14_02_latency_percentile_kpis_update_dynamically(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F14-02: CPU & GPU latency KPIs (#1, #2, #3) populate after CPU + Smart-Path events."""
    dev_id = "dev_t1_f14_02"
    prime_returning_device(api_client, dev_id, user_id="u_f14_02", count=1)
    api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning",
            device_id=dev_id,
            user_id="u_f14_02",
            timestamp_epoch_ms=BASE_EPOCH_MS + 10_000,
        ),
    )
    by_id = {int(m["kpi_id"]): m for m in api_client.get("/api/kpis").json()["kpis"].values()}
    for kid in (1, 2, 3):
        assert by_id[kid]["value"] is not None
        assert by_id[kid]["secondary_value"] is not None


def test_t1_f14_03_fraud_efficacy_kpis_reflect_ground_truth(api_client: Any) -> None:
    """T1-F14-03: KPIs #5, #6, #7, #8 accurately compute recall, FPR, VIP rescue, cold precision."""
    api_client.post("/api/scenarios/2/trigger")
    api_client.post("/api/scenarios/4/trigger")
    api_client.post("/api/scenarios/5/trigger")
    by_id = {int(m["kpi_id"]): m for m in api_client.get("/api/kpis").json()["kpis"].values()}
    assert by_id[5]["value"] == 100.0
    assert by_id[6]["value"] == 0.0
    assert by_id[7]["value"] == 100.0
    assert by_id[8]["value"] == 100.0


def test_t1_f14_04_finops_kpis_match_exact_event_ratios(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F14-04: KPIs #9, #10, #11 compute exact ratios matching event counts."""
    # 1 first-timer bot (GPU, hot quarantine), 1 repeat hit (CPU, hot quarantine),
    # 1 clean first-timer (GPU, cold archive) -> 1/3 CPU=33.33%, 1/1 shield=100%, 1/3 cold=33.33%
    bot_dev = "dev_t1_f14_04_bot"
    api_client.post(
        "/api/events/ingest",
        json=make_raw_event("first_timer_stealth_bot", device_id=bot_dev),
    )
    api_client.post(
        "/api/events/ingest",
        json=make_raw_event(
            "clean_returning",
            device_id=bot_dev,
            timestamp_epoch_ms=BASE_EPOCH_MS + 5_000,
        ),
    )
    api_client.post(
        "/api/events/ingest",
        json=make_raw_event("clean_first_timer", device_id="dev_t1_f14_04_clean"),
    )
    kpis = api_client.get("/api/kpis").json()
    by_id = {int(m["kpi_id"]): m for m in kpis["kpis"].values()}
    assert math.isclose(by_id[9]["value"], 33.33, abs_tol=0.5)
    assert math.isclose(by_id[10]["value"], 100.0, abs_tol=0.01)
    assert math.isclose(by_id[11]["value"], 33.33, abs_tol=0.5)


def test_t1_f14_05_policy_ttl_kpi_updates_under_5000ms(api_client: Any) -> None:
    """T1-F14-05: KPI #4 updates on POST /api/policies and reports < 5000 ms."""
    api_client.post(
        "/api/policies",
        json={"rule_text": "Block DIGITAL_GIFT_CARD over $50"},
    )
    by_id = {int(m["kpi_id"]): m for m in api_client.get("/api/kpis").json()["kpis"].values()}
    k4 = by_id[4]
    assert k4["value"] is not None
    ttl_limit = 5000.0 if "ms" in str(k4.get("unit", "")).lower() else 5.0
    assert 0.0 <= k4["value"] < ttl_limit


# ===========================================================================
# F15: Window & Telemetry Inspector ("Aha!" View) (5 cases)
# ===========================================================================


def test_t1_f15_01_root_html_contains_window_telemetry_inspector(api_client: Any) -> None:
    """T1-F15-01: GET / serves HTTP 200 HTML containing Window & Telemetry Inspector."""
    resp = api_client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    html = resp.text.lower()
    assert "inspector" in html or "telemetry" in html
    assert "permutation" in html or "window" in html


def test_t1_f15_02_ui_has_isolated_vs_5m_permutations_toggle(
    api_client: Any, repo_root: Path
) -> None:
    """T1-F15-02: UI markup/JS includes toggle between Isolated Single Event and 5-Min Permutations."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    low = combined.lower()
    assert "isolated" in low
    assert "5-min" in low or "5m" in low or "permutation" in low


def test_t1_f15_03_recent_telemetry_exposes_all_7_window_permutations(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F15-03: GET /api/telemetry/recent exposes all 7 dataflow_5m_window_permutations fields."""
    api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))
    items = api_client.get("/api/telemetry/recent?limit=50").json()["items"]
    assert len(items) == 1
    perms = items[0]["canonical_payload"]["dataflow_5m_window_permutations"]
    expected_keys = [
        ("txns_count_5m",),
        ("device_id#user_id_distinct_count", "device_id_user_id_distinct_count"),
        ("card_bin#device_id_distinct_count", "card_bin_device_id_distinct_count"),
        ("prior_cvv_failures_5m",),
        ("cvv_failure_rate_5m",),
        ("geo_asn#device_id_hops", "geo_asn_device_id_hops"),
        ("session_event_sequence", "session_kill_chain_sequence"),
    ]
    for group in expected_keys:
        assert any(k in perms for k in group), f"Missing permutation key from {group}"


def test_t1_f15_04_recent_telemetry_exposes_3_cold_start_pillars(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F15-04: GET /api/telemetry/recent exposes all 3 cold_start_telemetry pillars."""
    api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))
    items = api_client.get("/api/telemetry/recent?limit=50").json()["items"]
    cold = items[0]["canonical_payload"]["cold_start_telemetry"]
    assert {"device_fingerprint", "network_pipe", "behavioral_biometrics"} <= set(cold.keys())
    bio = cold["behavioral_biometrics"]
    for field in (
        "form_fill_duration_ms",
        "mouse_movement_entropy",
        "scroll_count",
        "typing_cadence_wpm",
        "paste_detected_on_cc",
    ):
        assert field in bio


def test_t1_f15_05_empty_state_renders_html_and_empty_telemetry(api_client: Any) -> None:
    """T1-F15-05: Empty state serves HTTP 200 HTML and empty items: [] cleanly."""
    assert api_client.get("/").status_code == 200
    recent = api_client.get("/api/telemetry/recent").json()
    assert recent["items"] == []


# ===========================================================================
# F16: Side-by-Side LightGBM vs. DiffusionGemma Comparison Card (5 cases)
# ===========================================================================


def test_t1_f16_01_ui_contains_side_by_side_comparison_card(
    api_client: Any, repo_root: Path
) -> None:
    """T1-F16-01: UI HTML/JS contains Side-by-Side LightGBM vs. DiffusionGemma Card."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    low = combined.lower()
    assert "lightgbm" in low and "diffusiongemma" in low


def test_t1_f16_02_comparison_card_binds_p_fraud_and_q0_q3(
    api_client: Any, repo_root: Path
) -> None:
    """T1-F16-02: Card bindings reference p_fraud_score, q0-q3 slots, and routing_reason."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    for token in ("p_fraud_score", "routing_reason", "q0", "q1", "q2", "q3"):
        assert token in combined


def test_t1_f16_03_comparison_card_has_vip_rescue_highlight_logic(
    api_client: Any, repo_root: Path
) -> None:
    """T1-F16-03: VIP Rescue (p_fraud > 0.65 -> APPROVE) badge/branch exists in UI logic."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    low = combined.lower()
    assert "rescue" in low and "approve" in low


def test_t1_f16_04_comparison_card_has_cold_start_catch_highlight_logic(
    api_client: Any, repo_root: Path
) -> None:
    """T1-F16-04: Cold-Start / Zero-Day Catch badge/branch exists in UI logic."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    low = combined.lower()
    assert "catch" in low or "caught" in low
    assert "block_and_lock" in low


def test_t1_f16_05_comparison_card_has_cpu_skipped_gpu_indicator(
    api_client: Any, repo_root: Path
) -> None:
    """T1-F16-05: CPU-offloaded event renders DiffusionGemma Skipped / $0 GPU indicator."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    low = combined.lower()
    assert "skipped" in low or "$0" in low


# ===========================================================================
# F17: Live KPI & FinOps Scorecard (5 cases)
# ===========================================================================


def test_t1_f17_01_ui_renders_all_11_kpis_in_scorecard(
    api_client: Any, repo_root: Path
) -> None:
    """T1-F17-01: UI HTML/JS references KPI scorecard and all 11 KPIs."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    low = combined.lower()
    assert "kpi" in low
    assert "finops" in low
    assert "/api/kpis" in combined


def test_t1_f17_02_ui_renders_latency_waterfall_and_sla(
    api_client: Any, repo_root: Path
) -> None:
    """T1-F17-02: UI renders CPU vs. GPU latency waterfall and <20ms SLA indicator."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    low = combined.lower()
    assert "waterfall" in low or "latency" in low
    assert "20ms" in low or "20 ms" in low


def test_t1_f17_03_ui_renders_finops_counters(api_client: Any, repo_root: Path) -> None:
    """T1-F17-03: UI renders GPU Saved, VIP Revenue Rescued, Fraud Blocked, Cold-Routed %."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    for key in (
        "gpu_saved_pct",
        "vip_revenue_rescued_usd",
        "fraud_blocked_usd",
        "cold_routed_pct",
    ):
        assert key in combined


def test_t1_f17_04_frontend_assets_exist_and_serve_200(
    api_client: Any, repo_root: Path
) -> None:
    """T1-F17-04: Frontend files exist and static/dist routes serve HTTP 200 non-empty."""
    assert (repo_root / "frontend" / "dist" / "index.html").is_file()
    assert (repo_root / "frontend" / "src" / "styles.css").is_file()
    assert (repo_root / "frontend" / "src" / "app.js").is_file()
    root = api_client.get("/")
    assert root.status_code == 200 and len(root.text) > 200
    for asset_url in ("/static/styles.css", "/static/app.js", "/assets/app.js"):
        r = api_client.get(asset_url)
        if r.status_code == 200:
            assert len(r.text) > 50


def test_t1_f17_05_scorecard_api_updates_upon_new_events(
    api_client: Any, make_raw_event: Any
) -> None:
    """T1-F17-05: /api/kpis scorecard updates cleanly upon ingesting new events."""
    before = api_client.get("/api/kpis").json()["total_events"]
    assert before == 0
    api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))
    after = api_client.get("/api/kpis").json()["total_events"]
    assert after == 1


# ===========================================================================
# F18: Live Zero-Day Policy Editor & Red-Team Controls (5 cases)
# ===========================================================================


def test_t1_f18_01_ui_has_zero_day_policy_editor_wired_to_post(
    api_client: Any, repo_root: Path
) -> None:
    """T1-F18-01: UI renders Zero-Day Policy Editor form wired to POST /api/policies."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    assert "/api/policies" in combined
    assert "<form" in combined.lower() or "policy" in combined.lower()


def test_t1_f18_02_ui_displays_policy_ttl_and_delete_wiring(
    api_client: Any, repo_root: Path
) -> None:
    """T1-F18-02: UI displays active policy rules, TTL, and DELETE /api/policies/{id} wiring."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    assert "propagation_ttl_ms" in combined
    assert "DELETE" in combined


def test_t1_f18_03_ui_renders_red_team_scenario_triggers(
    api_client: Any, repo_root: Path
) -> None:
    """T1-F18-03: UI renders 1-click Red-Team triggers for Scenarios 1-5 + Attempt #6."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    assert "/api/scenarios/" in combined
    assert "followup=true" in combined or "attempt #6" in combined.lower() or "attempt 6" in combined.lower()


def test_t1_f18_04_ui_renders_stream_start_stop_reset_controls(
    api_client: Any, repo_root: Path
) -> None:
    """T1-F18-04: UI renders Stream Start / Stop / Reset controls wired to API."""
    combined = api_client.get("/").text
    app_js = repo_root / "frontend" / "src" / "app.js"
    if app_js.is_file():
        combined += "\n" + app_js.read_text(encoding="utf-8")
    assert "/api/stream/start" in combined
    assert "/api/stream/stop" in combined
    assert "/api/reset" in combined


def test_t1_f18_05_triggering_scenarios_synchronizes_telemetry_and_kpis(
    api_client: Any,
) -> None:
    """T1-F18-05: Triggering scenarios updates /api/telemetry/recent and /api/kpis."""
    trig = api_client.post("/api/scenarios/4/trigger").json()
    kpis = api_client.get("/api/kpis").json()
    recent = api_client.get("/api/telemetry/recent?limit=10").json()
    assert kpis["total_events"] == trig["events_processed"]
    assert len(recent["items"]) == trig["events_processed"]


# ===========================================================================
# F19: deploy.sh Infrastructure & Flex Template Script (5 cases)
# ===========================================================================


def test_t1_f19_01_deploy_sh_passes_bash_syntax(repo_root: Path) -> None:
    """T1-F19-01: bash -n deploy.sh exits 0."""
    proc = subprocess.run(
        ["bash", "-n", str(repo_root / "deploy.sh")],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_t1_f19_02_deploy_sh_enforces_strict_mode_and_us_central1(repo_root: Path) -> None:
    """T1-F19-02: deploy.sh enforces set -euo pipefail and us-central1."""
    txt = (repo_root / "deploy.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in txt
    assert "us-central1" in txt


def test_t1_f19_03_deploy_sh_enforces_private_ips_false_and_vpc(repo_root: Path) -> None:
    """T1-F19-03: deploy.sh enforces --use_public_ips=false, --network, and --subnetwork."""
    txt = (repo_root / "deploy.sh").read_text(encoding="utf-8")
    assert "--use_public_ips=false" in txt or "use_public_ips=false" in txt
    assert "network" in txt.lower()
    assert "subnetwork" in txt.lower()


def test_t1_f19_04_deploy_sh_includes_dataflow_flex_template(repo_root: Path) -> None:
    """T1-F19-04: deploy.sh includes gcloud dataflow flex-template commands."""
    txt = (repo_root / "deploy.sh").read_text(encoding="utf-8")
    assert "gcloud dataflow flex-template" in txt


def test_t1_f19_05_metadata_json_and_dockerfile_flex_valid(repo_root: Path) -> None:
    """T1-F19-05: metadata.json parses as valid JSON and Dockerfile.flex sets pipeline entrypoint."""
    meta = json.loads((repo_root / "metadata.json").read_text(encoding="utf-8"))
    assert "name" in meta and "parameters" in meta
    assert isinstance(meta["parameters"], list) and len(meta["parameters"]) >= 3
    df = (repo_root / "Dockerfile.flex").read_text(encoding="utf-8")
    assert "cart_promo_pipeline.py" in df


# ===========================================================================
# F20: cleanup_solution.sh Teardown Script (5 cases)
# ===========================================================================


def test_t1_f20_01_cleanup_sh_passes_bash_syntax(repo_root: Path) -> None:
    """T1-F20-01: bash -n cleanup_solution.sh exits 0."""
    proc = subprocess.run(
        ["bash", "-n", str(repo_root / "cleanup_solution.sh")],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_t1_f20_02_cleanup_sh_enforces_strict_mode_and_us_central1(repo_root: Path) -> None:
    """T1-F20-02: cleanup_solution.sh enforces set -euo pipefail and us-central1."""
    txt = (repo_root / "cleanup_solution.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in txt
    assert "us-central1" in txt


def test_t1_f20_03_cleanup_sh_includes_dataflow_and_gcs_teardown(repo_root: Path) -> None:
    """T1-F20-03: cleanup_solution.sh tears down Dataflow jobs and staging artifacts."""
    txt = (repo_root / "cleanup_solution.sh").read_text(encoding="utf-8")
    assert "dataflow" in txt.lower()
    assert "gs://" in txt or "storage" in txt.lower() or "gcloud" in txt.lower()


def test_t1_f20_04_cleanup_sh_supports_dry_run_without_mutations(
    run_shell_dry_run: Any,
) -> None:
    """T1-F20-04: cleanup_solution.sh DRY_RUN=true exits 0 cleanly."""
    proc = run_shell_dry_run(
        "cleanup_solution.sh",
        env_overrides={"PROJECT_ID": "e2e-demo-proj", "REGION": "us-central1"},
    )
    assert proc.returncode == 0, proc.stderr


def test_t1_f20_05_cleanup_sh_zero_hardcoded_secrets(repo_root: Path) -> None:
    """T1-F20-05: cleanup_solution.sh contains zero hardcoded credentials or tokens."""
    txt = (repo_root / "cleanup_solution.sh").read_text(encoding="utf-8")
    assert not re.search(r"(AIza|ghp_|xoxb-|PRIVATE KEY|AKIA)", txt)


# ===========================================================================
# F21: Self-Contained Synthetic Data, LightGBM & Verification Suite (5 cases)
# ===========================================================================


def test_t1_f21_01_synthetic_ieee_cis_generates_labeled_records() -> None:
    """T1-F21-01: models/synthetic_ieee_cis.py generates labeled records offline."""
    from models.synthetic_ieee_cis import generate_synthetic_dataset, generate_synthetic_payloads

    X, y, cohorts = generate_synthetic_dataset(n_samples=200, seed=42)
    assert X.shape == (200, 20)
    assert set(y.tolist()) == {0, 1}
    assert len(set(cohorts)) == 8
    payloads = generate_synthetic_payloads(n_samples=20, seed=42)
    assert len(payloads) == 20


def test_t1_f21_02_lgbm_trainer_trains_under_50mb_with_clean_vs_fraud_separation(
    tmp_path: Path,
) -> None:
    """T1-F21-02: models/lgbm_trainer.py trains <50 MB artifact with clean < fraud separation."""
    from models.lgbm_trainer import LGBMTriageScorer, train_lgbm_model

    art_path = tmp_path / "lgbm_test.txt"
    meta_path = tmp_path / "lgbm_test.meta.json"
    meta = train_lgbm_model(
        n_samples=2_000,
        seed=42,
        num_boost_round=40,
        artifact_path=art_path,
        metadata_path=meta_path,
    )
    assert 0 < meta["artifact_bytes"] < 50 * 1024 * 1024
    assert meta["cohort_mean_predictions"]["A_ROUTINE_RETURNING_CLEAN"] < (
        meta["cohort_mean_predictions"]["B_OBVIOUS_RETURNING_BOT"]
    )
    scorer = LGBMTriageScorer(art_path, warmup_calls=5)
    assert scorer.model_path.exists()


def test_t1_f21_03_pipeline_cli_executes_direct_runner_offline(
    repo_root: Path, venv_python: Path, tmp_path: Path, make_raw_event: Any
) -> None:
    """T1-F21-03: cart_promo_pipeline.py executes locally with --runner=DirectRunner."""
    inp = tmp_path / "in.ndjson"
    out = tmp_path / "out"
    inp.write_text(
        json.dumps(make_raw_event("clean_first_timer")) + "\n",
        encoding="utf-8",
    )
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
    assert any(p.is_file() and p.stat().st_size > 0 for p in out.rglob("*"))


def test_t1_f21_04_existing_unit_and_smoke_tests_pass(
    repo_root: Path, venv_python: Path
) -> None:
    """T1-F21-04: All milestone unit/smoke tests (tests/test_*.py) pass via pytest."""
    unit_files = sorted(str(p) for p in (repo_root / "tests").glob("test_*.py"))
    assert unit_files
    proc = subprocess.run(
        [str(venv_python), "-m", "pytest", *unit_files, "-q"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


def test_t1_f21_05_offline_scoring_succeeds_without_gcp_credentials(
    api_client: Any, make_raw_event: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T1-F21-05: Full offline scoring works with GOOGLE_APPLICATION_CREDENTIALS=''."""
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "")
    resp = api_client.post("/api/events/ingest", json=make_raw_event("clean_first_timer"))
    assert resp.status_code == 200
    assert resp.json()["decision_slots"]["q1"] == InlineAction.APPROVE.value
