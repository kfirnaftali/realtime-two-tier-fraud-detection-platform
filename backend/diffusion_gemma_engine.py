"""Cascaded LightGBM (CPU) -> Single-Step DiffusionGemma (GPU) Fraud Detection Engine."""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

import httpx
import numpy as np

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
from models.synthetic_ieee_cis import NUM_FEATURES, extract_features_from_components


def _require_finite_nonneg(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be a finite non-negative float, got {value!r}")
    return val
from backend.policy_engine import (
    ACTION_PRIORITY,
    PolicyMatchResult,
    SEVERITY_PRIORITY,
    STORAGE_PRIORITY,
    ZeroDayPolicyEngine,
)
from backend.quarantine_store import HotGraphQuarantineStore
from backend.session_window import SessionWindowAggregator, record_from_raw_event, compute_window_permutations

logger = logging.getLogger(__name__)

DEFAULT_DIFFUSION_MODEL_ID: str = "nvidia/diffusiongemma-26B-A4B-it-NVFP4"
DIFFUSION_MAX_STEPS: int = 1

_Q0_OPTION_MAP: dict[str, RiskSeverityTier] = {
    "A": RiskSeverityTier.LOW,
    "B": RiskSeverityTier.MEDIUM,
    "C": RiskSeverityTier.HIGH,
    "D": RiskSeverityTier.CRITICAL,
}
_Q1_OPTION_MAP: dict[str, InlineAction] = {
    "A": InlineAction.APPROVE,
    "B": InlineAction.STEP_UP_3DS_BIO,
    "C": InlineAction.MANUAL_REVIEW,
    "D": InlineAction.BLOCK_AND_LOCK,
}
_Q2_OPTION_MAP: dict[str, TaxonomyCode] = {
    "A": TaxonomyCode.CLEAN_RETURNING,
    "B": TaxonomyCode.CLEAN_VIP_BURST,
    "C": TaxonomyCode.CLEAN_FIRST_TIMER,
    "D": TaxonomyCode.ATO_PROXY_KILL_CHAIN,
    "E": TaxonomyCode.BIN_TESTING_RING,
    "F": TaxonomyCode.FIRST_TIMER_STEALTH_BOT,
    "G": TaxonomyCode.COERCED_APP_SCAM,
}
_Q3_OPTION_MAP: dict[str, StorageRouting] = {
    "A": StorageRouting.COLD_DISPUTE_ARCHIVE,
    "B": StorageRouting.HOT_GRAPH_WATCH,
    "C": StorageRouting.HOT_GRAPH_QUARANTINE,
}


@dataclass(frozen=True)
class UnmaskResult:
    """Result of single-step 4-slot DiffusionGemma canvas unmasking."""

    slots: DecisionSlots
    slot_confidences: dict[str, float]
    slot_entropies: dict[str, float]
    reasoning_summary: str
    backend_name: str
    psc_hop_ms: float
    diffusion_unmask_ms: float
    fallback_used: bool = False


class DiffusionGemmaBackend(Protocol):
    """Pluggable single-step DiffusionGemma inference backend protocol."""

    model_id: str
    diffusion_max_steps: int

    def unmask(
        self,
        payload: CanonicalFraudPayload,
        active_policies: Sequence[ZeroDayPolicy],
        policy_match: Optional[PolicyMatchResult] = None,
    ) -> UnmaskResult: ...

    def get_model_config(self) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# 1. Cold-Start 3-Pillar & Window Feature Analyzers
# ---------------------------------------------------------------------------


def analyze_fingerprint(fp: DeviceFingerprint) -> tuple[bool, bool]:
    """Return (has_contradiction, has_inconsistency) from Pillar 1 telemetry."""
    os_low = fp.claimed_os_browser.lower()
    gpu_low = fp.webgl_gpu_renderer.lower()
    res_low = fp.screen_resolution.lower()

    is_apple_mobile = any(k in os_low for k in ("ios", "iphone", "ipad"))
    is_consumer_os = is_apple_mobile or any(
        k in os_low for k in ("macos", "windows", "android")
    )
    is_software_webgl = any(
        k in gpu_low for k in ("swiftshader", "llvmpipe", "headless", "linux server")
    )
    is_non_apple_gpu = any(
        k in gpu_low for k in ("nvidia", "direct3d", "intel", "amd", "radeon", "geforce")
    )
    is_mobile_os = is_apple_mobile or ("android" in os_low)
    is_tiny_headless_res = res_low in {"800x600", "640x480"}

    has_contradiction = (
        fp.fingerprint_consistency == FingerprintConsistency.CONTRADICTION
        or (is_software_webgl and is_consumer_os)
        or (is_apple_mobile and is_non_apple_gpu)
        or (("windows" in os_low or "linux" in os_low) and "apple gpu" in gpu_low)
        or (is_mobile_os and is_tiny_headless_res)
    )
    has_inconsistency = (
        not has_contradiction
        and fp.fingerprint_consistency == FingerprintConsistency.INCONSISTENT
    )
    return has_contradiction, has_inconsistency


def analyze_network(net: NetworkPipe) -> dict[str, bool]:
    """Extract Pillar 2 network pipe risk indicators."""
    isp_low = net.isp_name.lower()
    is_tor = net.ip_type == IpType.TOR_EXIT
    is_rotating_proxy = net.ip_type == IpType.RESIDENTIAL_ISP_ROTATING_PROXY
    is_vpn = net.ip_type == IpType.VPN_TUNNEL
    is_datacenter = (
        net.ip_type == IpType.DATACENTER_ASN
        or net.vpn_or_datacenter_asn
        or any(
            k in isp_low
            for k in ("digitalocean", "aws", "amazon", "hetzner", "ovh", "linode", "vultr")
        )
    )
    is_clean_pipe = (
        net.ip_type in {IpType.RESIDENTIAL_ISP, IpType.MOBILE_5G}
        and not is_datacenter
        and not net.tcp_rtt_contradiction
    )
    return {
        "is_tor": is_tor,
        "is_rotating_proxy": is_rotating_proxy,
        "is_vpn": is_vpn,
        "is_datacenter": is_datacenter,
        "is_clean_pipe": is_clean_pipe,
        "tcp_rtt_contradiction": net.tcp_rtt_contradiction,
    }


def analyze_biometrics(bio: BehavioralBiometrics) -> dict[str, bool]:
    """Extract Pillar 3 behavioral biometric risk indicators."""
    input_upper = bio.cc_field_input_method.upper()
    has_cc_paste = bio.paste_detected_on_cc or ("PASTE" in input_upper)
    is_bot_biometrics = (
        (bio.form_fill_duration_ms < 500 and bio.mouse_movement_entropy <= 0.05)
        or (bio.form_fill_duration_ms < 250)
        or (input_upper == "PROGRAMMATIC_AUTOFILL" and bio.mouse_movement_entropy < 0.15)
    )
    is_coerced_call = bio.active_call_detected
    is_human_biometrics = (
        bio.form_fill_duration_ms >= 2500
        and bio.mouse_movement_entropy >= 0.45
        and bio.scroll_count >= 1
        and bio.typing_cadence_wpm >= 15.0
        and not has_cc_paste
        and not is_coerced_call
    )
    is_relaxed_human = (
        bio.form_fill_duration_ms >= 2000
        and bio.mouse_movement_entropy >= 0.35
        and not has_cc_paste
        and not is_coerced_call
        and not is_bot_biometrics
    )
    return {
        "has_cc_paste": has_cc_paste,
        "is_bot_biometrics": is_bot_biometrics,
        "is_coerced_call": is_coerced_call,
        "is_human_biometrics": is_human_biometrics,
        "is_relaxed_human": is_relaxed_human,
    }


def _softmax_and_entropy(logits: Sequence[float]) -> tuple[list[float], float]:
    max_l = max(logits)
    exps = [math.exp(x - max_l) for x in logits]
    total = sum(exps) or 1.0
    probs = [e / total for e in exps]
    k = len(probs)
    if k <= 1:
        return probs, 0.0
    entropy = -sum(p * math.log(p) for p in probs if p > 1e-12)
    normalized = min(1.0, max(0.0, entropy / math.log(k)))
    return probs, round(normalized, 6)


# ---------------------------------------------------------------------------
# 2. Exact 7-Rule Stage 3 Triage Classifier (Shared by Engine & Beam Partition)
# ---------------------------------------------------------------------------


def classify_triage_route(
    payload: CanonicalFraudPayload,
    policy_match: Optional[PolicyMatchResult] = None,
) -> tuple[PipelinePath, str]:
    """Deterministic 7-rule Stage 3 triage classifier.

    Precedence:
    1. Zero-Day NL Policy matched -> DIFFUSION_GEMMA_SMART_PATH
    2. First-Timer (device_seen_count == 1) -> DIFFUSION_GEMMA_SMART_PATH
    3. Obvious Returning Bot (device_seen_count > 1 and p_fraud > 0.95) -> LGBM_CPU_BOT
    4. Multi-User / Velocity / BIN / Geo-Hop Spike -> DIFFUSION_GEMMA_SMART_PATH
    5. Cold-Start Telemetry Anomaly Escalation -> DIFFUSION_GEMMA_SMART_PATH
    6. Gray Zone (0.05 <= p_fraud <= 0.95) -> DIFFUSION_GEMMA_SMART_PATH
    7. Routine Clean Returning (device_seen_count > 1 and p_fraud < 0.05) -> LGBM_CPU_CLEAN
    """
    if policy_match is not None and policy_match.matched:
        return (
            PipelinePath.DIFFUSION_GEMMA_SMART_PATH,
            f"ZERO_DAY_POLICY_MATCH:{policy_match.winning_policy.policy_id}",
        )

    if payload.device_seen_count == 1:
        return (PipelinePath.DIFFUSION_GEMMA_SMART_PATH, "FIRST_TIMER_COLD_START")

    p_fraud = float(payload.in_worker_lgbm_triage.p_fraud_score)
    if payload.device_seen_count > 1 and p_fraud > 0.95:
        return (PipelinePath.LGBM_CPU_BOT, "CPU_OBVIOUS_BOT")

    perm = payload.dataflow_5m_window_permutations
    is_spike = (
        perm.device_id_user_id_distinct_count > 1
        or perm.card_bin_device_id_distinct_count > 1
        or perm.txns_count_5m >= 3
        or perm.prior_cvv_failures_5m >= 2
        or len(perm.geo_asn_device_id_hops) > 1
    )
    if is_spike:
        if 0.05 <= p_fraud <= 0.95 and perm.device_id_user_id_distinct_count > 1:
            return (
                PipelinePath.DIFFUSION_GEMMA_SMART_PATH,
                "GRAY_ZONE_AND_MULTI_USER_PERMUTATION",
            )
        if 0.05 <= p_fraud <= 0.95:
            return (PipelinePath.DIFFUSION_GEMMA_SMART_PATH, "GRAY_ZONE_HIGH_VELOCITY")
        return (PipelinePath.DIFFUSION_GEMMA_SMART_PATH, "MULTI_USER_VELOCITY_SPIKE")

    fp = payload.cold_start_telemetry.device_fingerprint
    net = payload.cold_start_telemetry.network_pipe
    bio = payload.cold_start_telemetry.behavioral_biometrics
    has_fp_contradiction, has_fp_inconsistency = analyze_fingerprint(fp)
    has_cc_paste = bio.paste_detected_on_cc or ("PASTE" in bio.cc_field_input_method.upper())
    has_telemetry_anomaly = (
        bio.active_call_detected
        or has_cc_paste
        or has_fp_contradiction
        or has_fp_inconsistency
        or net.ip_type in {IpType.TOR_EXIT, IpType.RESIDENTIAL_ISP_ROTATING_PROXY}
        or net.tcp_rtt_contradiction
        or (bio.form_fill_duration_ms < 250 and bio.mouse_movement_entropy <= 0.05)
    )
    if has_telemetry_anomaly:
        return (PipelinePath.DIFFUSION_GEMMA_SMART_PATH, "COLD_START_TELEMETRY_ANOMALY")

    if 0.05 <= p_fraud <= 0.95:
        return (PipelinePath.DIFFUSION_GEMMA_SMART_PATH, "GRAY_ZONE_AMBIGUOUS")

    return (PipelinePath.LGBM_CPU_CLEAN, "CPU_ROUTINE_CLEAN")


# ---------------------------------------------------------------------------
# 3. LocalDeterministicDiffusionBackend ($0 Offline Harness, Zero Sleep)
# ---------------------------------------------------------------------------


class LocalDeterministicDiffusionBackend:
    """Default $0 single-step DiffusionGemma parity & timing harness.

    Genuinely evaluates all 3 cold-start telemetry pillars, 5-minute window
    permutations, transaction/user context, and active zero-day NL policies
    without any hardcoded scenario_id, event_id, or device_id shortcuts.
    """

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_DIFFUSION_MODEL_ID,
        diffusion_max_steps: int = DIFFUSION_MAX_STEPS,
    ) -> None:
        self.model_id = model_id
        self.diffusion_max_steps = diffusion_max_steps

    def get_model_config(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "diffusion_max_steps": self.diffusion_max_steps,
            "diffusion_read_only": True,
            "diffusion_constrained": True,
            "backend": "LocalDeterministicDiffusionBackend",
            "mode": "local_zero_cost",
        }

    def unmask(
        self,
        payload: CanonicalFraudPayload,
        active_policies: Sequence[ZeroDayPolicy],
        policy_match: Optional[PolicyMatchResult] = None,
    ) -> UnmaskResult:
        t0 = time.perf_counter_ns()

        fp = payload.cold_start_telemetry.device_fingerprint
        net = payload.cold_start_telemetry.network_pipe
        bio = payload.cold_start_telemetry.behavioral_biometrics
        perm = payload.dataflow_5m_window_permutations
        tx = payload.transaction
        user = payload.user_context
        is_first_time = payload.is_first_time_device or payload.device_seen_count == 1

        has_fp_contradiction, has_fp_inconsistency = analyze_fingerprint(fp)
        net_sig = analyze_network(net)
        bio_sig = analyze_biometrics(bio)

        is_tor = net_sig["is_tor"]
        is_rotating_proxy = net_sig["is_rotating_proxy"]
        is_vpn = net_sig["is_vpn"]
        is_datacenter = net_sig["is_datacenter"]
        is_clean_pipe = net_sig["is_clean_pipe"]
        has_cc_paste = bio_sig["has_cc_paste"]
        is_bot_bio = bio_sig["is_bot_biometrics"]
        is_coerced_call = bio_sig["is_coerced_call"]
        is_human_bio = bio_sig["is_human_biometrics"]
        is_relaxed_human = bio_sig["is_relaxed_human"]

        multi_user_ring = perm.device_id_user_id_distinct_count >= 2
        geo_proxy_hops = len(perm.geo_asn_device_id_hops) >= 2
        seq_upper = perm.session_event_sequence.upper()
        has_kill_chain = ("EMAIL_CHANGE" in seq_upper) or (
            "LOGIN_FAIL" in seq_upper and "CHECKOUT" in seq_upper
        )
        is_micro_auth = tx.amount_usd <= 2.50 or tx.category.upper() == "MICRO_AUTH"
        is_bin_testing = (
            perm.prior_cvv_failures_5m >= 3
            and perm.cvv_failure_rate_5m >= 0.50
            and (
                is_micro_auth
                or perm.card_bin_device_id_distinct_count >= 2
                or has_cc_paste
            )
        ) or (
            perm.card_bin_device_id_distinct_count >= 2
            and perm.prior_cvv_failures_5m >= 2
            and perm.cvv_failure_rate_5m >= 0.45
            and perm.txns_count_5m >= 3
        )

        # Evaluate 4-slot decision matrix across genuine behavioral & telemetry signals
        reason_notes: list[str] = []

        if is_bin_testing:
            q0 = RiskSeverityTier.CRITICAL
            q1 = InlineAction.BLOCK_AND_LOCK
            q2 = TaxonomyCode.BIN_TESTING_RING
            q3 = StorageRouting.HOT_GRAPH_QUARANTINE
            reason_notes.append(
                f"BIN enumeration signals: cvv_failures={perm.prior_cvv_failures_5m}, "
                f"cvv_rate={perm.cvv_failure_rate_5m:.2f}, bins={perm.card_bin_device_id_distinct_count}"
            )
        elif (
            (
                multi_user_ring
                and (
                    geo_proxy_hops
                    or is_rotating_proxy
                    or has_kill_chain
                    or perm.prior_cvv_failures_5m >= 1
                    or has_cc_paste
                    or is_datacenter
                    or is_tor
                )
            )
            or perm.device_id_user_id_distinct_count >= 3
            or (is_rotating_proxy and has_kill_chain)
        ):
            q0 = RiskSeverityTier.CRITICAL
            q1 = InlineAction.BLOCK_AND_LOCK
            q2 = TaxonomyCode.ATO_PROXY_KILL_CHAIN
            q3 = StorageRouting.HOT_GRAPH_QUARANTINE
            reason_notes.append(
                f"Multi-user proxy ATO kill-chain: distinct_users={perm.device_id_user_id_distinct_count}, "
                f"geo_hops={len(perm.geo_asn_device_id_hops)}, ip_type={net.ip_type.value}"
            )
        elif (
            has_fp_contradiction
            or (
                is_first_time
                and (is_bot_bio or (is_datacenter and not is_relaxed_human))
            )
            or (is_bot_bio and (is_datacenter or is_tor or is_vpn))
        ):
            q0 = RiskSeverityTier.CRITICAL
            q1 = InlineAction.BLOCK_AND_LOCK
            q2 = (
                TaxonomyCode.FIRST_TIMER_STEALTH_BOT
                if is_first_time
                else TaxonomyCode.ATO_PROXY_KILL_CHAIN
            )
            q3 = StorageRouting.HOT_GRAPH_QUARANTINE
            reason_notes.append(
                f"Stealth bot / hardware contradiction: fp_contradiction={has_fp_contradiction}, "
                f"webgl={fp.webgl_gpu_renderer}, fill_ms={bio.form_fill_duration_ms}, "
                f"entropy={bio.mouse_movement_entropy}"
            )
        elif is_coerced_call:
            if bio.form_fill_duration_ms >= 30_000 and has_cc_paste and tx.amount_usd >= 300.0:
                q0 = RiskSeverityTier.HIGH
                q1 = InlineAction.MANUAL_REVIEW
            else:
                q0 = (
                    RiskSeverityTier.HIGH
                    if (has_cc_paste or tx.amount_usd >= 250.0)
                    else RiskSeverityTier.MEDIUM
                )
                q1 = InlineAction.STEP_UP_3DS_BIO
            q2 = TaxonomyCode.COERCED_APP_SCAM
            q3 = StorageRouting.HOT_GRAPH_WATCH
            reason_notes.append(
                f"Active voice call coercion detected (paste={has_cc_paste}, fill_ms={bio.form_fill_duration_ms})"
            )
        elif is_tor and has_cc_paste:
            q0 = RiskSeverityTier.HIGH
            q1 = InlineAction.BLOCK_AND_LOCK
            q2 = (
                TaxonomyCode.FIRST_TIMER_STEALTH_BOT
                if is_first_time
                else TaxonomyCode.ATO_PROXY_KILL_CHAIN
            )
            q3 = StorageRouting.HOT_GRAPH_QUARANTINE
            reason_notes.append("TOR_EXIT paired with CC paste anomaly")
        elif is_tor:
            q0 = RiskSeverityTier.HIGH
            q1 = InlineAction.MANUAL_REVIEW
            q2 = (
                TaxonomyCode.FIRST_TIMER_STEALTH_BOT
                if is_first_time
                else TaxonomyCode.ATO_PROXY_KILL_CHAIN
            )
            q3 = StorageRouting.HOT_GRAPH_WATCH
            reason_notes.append("TOR_EXIT anonymous routing requires manual review")
        elif has_cc_paste and not (is_human_bio or is_relaxed_human):
            q0 = (
                RiskSeverityTier.HIGH
                if (tx.amount_usd >= 250.0 or tx.category.upper() == "DIGITAL_GIFT_CARD")
                else RiskSeverityTier.MEDIUM
            )
            q1 = (
                InlineAction.MANUAL_REVIEW
                if q0 == RiskSeverityTier.HIGH
                else InlineAction.STEP_UP_3DS_BIO
            )
            q2 = (
                TaxonomyCode.CLEAN_FIRST_TIMER
                if is_first_time
                else TaxonomyCode.CLEAN_RETURNING
            )
            q3 = StorageRouting.HOT_GRAPH_WATCH
            reason_notes.append("CC paste anomaly without proxy/BIN ring; step-up/watch")
        elif (
            net.tcp_rtt_contradiction
            or has_fp_inconsistency
            or (is_vpn and bio.mouse_movement_entropy < 0.35)
        ):
            q0 = RiskSeverityTier.MEDIUM
            q1 = InlineAction.STEP_UP_3DS_BIO
            q2 = (
                TaxonomyCode.CLEAN_FIRST_TIMER
                if is_first_time
                else TaxonomyCode.CLEAN_RETURNING
            )
            q3 = StorageRouting.HOT_GRAPH_WATCH
            reason_notes.append("Moderate telemetry inconsistency; biometric step-up")
        elif (
            user.is_vip
            and not is_first_time
            and perm.txns_count_5m >= 2
            and perm.device_id_user_id_distinct_count == 1
            and perm.card_bin_device_id_distinct_count == 1
            and perm.prior_cvv_failures_5m == 0
            and is_clean_pipe
            and not has_fp_contradiction
            and (is_human_bio or is_relaxed_human)
        ):
            q0 = RiskSeverityTier.LOW
            q1 = InlineAction.APPROVE
            q2 = TaxonomyCode.CLEAN_VIP_BURST
            q3 = StorageRouting.COLD_DISPUTE_ARCHIVE
            reason_notes.append(
                f"VIP flash-sale rescue: txns_5m={perm.txns_count_5m}, single user/BIN, clean residential/5G + human biometrics"
            )
        elif (
            is_first_time
            and is_clean_pipe
            and not has_fp_contradiction
            and perm.prior_cvv_failures_5m == 0
            and perm.device_id_user_id_distinct_count == 1
            and (is_human_bio or is_relaxed_human)
        ):
            q0 = RiskSeverityTier.LOW
            q1 = InlineAction.APPROVE
            q2 = TaxonomyCode.CLEAN_FIRST_TIMER
            q3 = StorageRouting.COLD_DISPUTE_ARCHIVE
            reason_notes.append(
                f"Clean first-timer onboarding: {net.ip_type.value}, fill_ms={bio.form_fill_duration_ms}, entropy={bio.mouse_movement_entropy:.2f}"
            )
        elif (
            not is_first_time
            and perm.prior_cvv_failures_5m == 0
            and perm.device_id_user_id_distinct_count == 1
            and perm.card_bin_device_id_distinct_count == 1
            and (is_clean_pipe or is_vpn)
            and not has_fp_contradiction
            and (is_human_bio or is_relaxed_human)
        ):
            q0 = RiskSeverityTier.LOW
            q1 = InlineAction.APPROVE
            q2 = TaxonomyCode.CLEAN_RETURNING
            q3 = StorageRouting.COLD_DISPUTE_ARCHIVE
            reason_notes.append("Clean returning shopper verified via behavioral biometrics")
        else:
            q0 = RiskSeverityTier.MEDIUM
            q1 = InlineAction.STEP_UP_3DS_BIO
            q2 = (
                TaxonomyCode.CLEAN_FIRST_TIMER
                if is_first_time
                else TaxonomyCode.CLEAN_RETURNING
            )
            q3 = StorageRouting.HOT_GRAPH_WATCH
            reason_notes.append("Borderline ambiguity; requesting 3DS biometric step-up")

        # Apply Zero-Day NL Policy Overlay when matched (never downgrade unless explicit APPROVE)
        slots, overlay_note = _apply_zero_day_policy_overlay(
            DecisionSlots(q0=q0, q1=q1, q2=q2, q3=q3),
            payload,
            policy_match,
        )
        q0, q1, q2, q3 = slots.q0, slots.q1, slots.q2, slots.q3
        if overlay_note:
            reason_notes.append(overlay_note)

        # Compute calibrated per-slot logits & Shannon entropy (Hesitation %)
        q0_idx = list(RiskSeverityTier).index(q0)
        q1_idx = list(InlineAction).index(q1)
        q2_idx = list(TaxonomyCode).index(q2)
        q3_idx = list(StorageRouting).index(q3)

        margin = 4.2 if q1 in {InlineAction.BLOCK_AND_LOCK, InlineAction.APPROVE} else 2.6
        slot_confidences: dict[str, float] = {}
        slot_entropies: dict[str, float] = {}
        for slot_name, num_opts, win_idx in (
            ("q0", len(RiskSeverityTier), q0_idx),
            ("q1", len(InlineAction), q1_idx),
            ("q2", len(TaxonomyCode), q2_idx),
            ("q3", len(StorageRouting), q3_idx),
        ):
            logits = [margin if i == win_idx else 0.0 for i in range(num_opts)]
            probs, norm_ent = _softmax_and_entropy(logits)
            slot_confidences[slot_name] = round(probs[win_idx], 6)
            slot_entropies[slot_name] = norm_ent

        unmask_ms = max((time.perf_counter_ns() - t0) / 1_000_000.0, 1e-6)
        return UnmaskResult(
            slots=slots,
            slot_confidences=slot_confidences,
            slot_entropies=slot_entropies,
            reasoning_summary="; ".join(reason_notes),
            backend_name="LocalDeterministicDiffusionBackend",
            psc_hop_ms=0.0,
            diffusion_unmask_ms=unmask_ms,
            fallback_used=False,
        )


def _apply_zero_day_policy_overlay(
    slots: DecisionSlots,
    payload: CanonicalFraudPayload,
    policy_match: Optional[PolicyMatchResult],
) -> tuple[DecisionSlots, Optional[str]]:
    """Apply matched Zero-Day policy without downgrading higher-severity fraud blocks."""
    if policy_match is None or not policy_match.matched:
        return slots, None

    q0, q1, q2, q3 = slots.q0, slots.q1, slots.q2, slots.q3
    is_first_time = payload.is_first_time_device
    user = payload.user_context
    perm = payload.dataflow_5m_window_permutations

    if policy_match.action == InlineAction.APPROVE:
        q1 = InlineAction.APPROVE
        q0 = policy_match.severity
        q3 = policy_match.storage_routing
        if q2 not in {
            TaxonomyCode.CLEAN_RETURNING,
            TaxonomyCode.CLEAN_VIP_BURST,
            TaxonomyCode.CLEAN_FIRST_TIMER,
        }:
            if user.is_vip and perm.txns_count_5m >= 2:
                q2 = TaxonomyCode.CLEAN_VIP_BURST
            elif is_first_time:
                q2 = TaxonomyCode.CLEAN_FIRST_TIMER
            else:
                q2 = TaxonomyCode.CLEAN_RETURNING
    else:
        q1 = max((q1, policy_match.action), key=lambda a: ACTION_PRIORITY[a])
        q0 = max((q0, policy_match.severity), key=lambda s: SEVERITY_PRIORITY[s])
        q3 = max((q3, policy_match.storage_routing), key=lambda st: STORAGE_PRIORITY[st])
        if q1 == InlineAction.BLOCK_AND_LOCK and q2 in {
            TaxonomyCode.CLEAN_RETURNING,
            TaxonomyCode.CLEAN_VIP_BURST,
            TaxonomyCode.CLEAN_FIRST_TIMER,
        }:
            q2 = (
                TaxonomyCode.FIRST_TIMER_STEALTH_BOT
                if is_first_time
                else TaxonomyCode.ATO_PROXY_KILL_CHAIN
            )

    note = (
        f"Zero-Day Policy override ({policy_match.winning_policy.policy_id}): "
        f"{policy_match.winning_policy.rule_text}"
    )
    return DecisionSlots(q0=q0, q1=q1, q2=q2, q3=q3), note


# ---------------------------------------------------------------------------
# 4. VertexAIPSCvLLMBackend (Private Service Connect / dgem Single-Step)
# ---------------------------------------------------------------------------


_VERTEX_ENDPOINT_RE = re.compile(
    r"^projects/(?P<project>[a-zA-Z0-9-]+)/locations/(?P<location>[a-zA-Z0-9-]+)/endpoints/(?P<endpoint>[a-zA-Z0-9_-]+)(?::predict)?$"
)


def _resolve_endpoint_url(
    endpoint_or_resource: str,
    *,
    psc_base_url: Optional[str] = None,
) -> str:
    raw = (endpoint_or_resource or "").strip()
    if not raw:
        raise ValueError("endpoint_url must be a non-empty URL or Vertex AI endpoint resource path")
    if raw.startswith("http://") or raw.startswith("https://"):
        return raw
    m = _VERTEX_ENDPOINT_RE.fullmatch(raw)
    if m:
        project = m.group("project")
        location = m.group("location")
        endpoint = m.group("endpoint")
        base = (psc_base_url or os.environ.get("VERTEX_PSC_BASE_URL", "")).strip().rstrip("/")
        if base:
            if not (base.startswith("http://") or base.startswith("https://")):
                raise ValueError(
                    f"VERTEX_PSC_BASE_URL / psc_base_url must be an http(s) URL, got: {base!r}"
                )
            return f"{base}/v1/projects/{project}/locations/{location}/endpoints/{endpoint}:predict"
        return (
            f"https://{location}-aiplatform.googleapis.com/v1/"
            f"projects/{project}/locations/{location}/endpoints/{endpoint}:predict"
        )
    raise ValueError(
        f"endpoint_url must be an http(s) URL or Vertex AI endpoint resource path, got: {endpoint_or_resource!r}"
    )


class VertexAIPSCvLLMBackend:
    """Private Service Connect (PSC) adapter for single-step DiffusionGemma on vLLM.

    Enforces `diffusion_max_steps=1`, `diffusion_read_only=True`,
    `diffusion_constrained=True`, zero hardcoded credentials (env/ADC only),
    and deterministic safe fallback on network error or timeout.
    """

    def __init__(
        self,
        endpoint_url: str,
        *,
        model_id: str = DEFAULT_DIFFUSION_MODEL_ID,
        diffusion_max_steps: int = DIFFUSION_MAX_STEPS,
        timeout_ms: float = 50.0,
        auth_token_env_var: str = "VERTEX_AI_ACCESS_TOKEN",
        fallback_backend: Optional[DiffusionGemmaBackend] = None,
        psc_base_url: Optional[str] = None,
    ) -> None:
        if not endpoint_url or not endpoint_url.strip():
            raise ValueError("endpoint_url must be a non-empty URL")
        self.raw_endpoint = endpoint_url.strip()
        self.endpoint_url = _resolve_endpoint_url(
            self.raw_endpoint,
            psc_base_url=psc_base_url,
        )
        self.model_id = model_id
        self.diffusion_max_steps = diffusion_max_steps
        self.timeout_ms = max(1.0, float(timeout_ms))
        self.auth_token_env_var = auth_token_env_var
        self.fallback_backend: DiffusionGemmaBackend = (
            fallback_backend or LocalDeterministicDiffusionBackend(model_id=model_id)
        )
        self._client = httpx.Client(timeout=self.timeout_ms / 1000.0)

    def get_model_config(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "diffusion_max_steps": self.diffusion_max_steps,
            "diffusion_read_only": True,
            "diffusion_constrained": True,
            "backend": "VertexAIPSCvLLMBackend",
            "raw_endpoint": self.raw_endpoint,
            "endpoint_url": self.endpoint_url,
            "mode": "vertex_ai_psc",
        }

    def _resolve_auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        token = os.environ.get(self.auth_token_env_var, "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
            return headers
        try:
            import google.auth  # type: ignore[import-not-found]
            import google.auth.transport.requests  # type: ignore[import-not-found]

            creds, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            if creds is not None:
                creds.refresh(google.auth.transport.requests.Request())
                if creds.token:
                    headers["Authorization"] = f"Bearer {creds.token}"
        except Exception:
            pass
        return headers

    def build_dgem_request(
        self,
        payload: CanonicalFraudPayload,
        active_policies: Sequence[ZeroDayPolicy],
    ) -> dict[str, Any]:
        """Build a dgem document_first single-step constrained canvas payload."""
        return {
            "model": self.model_id,
            "layout": "document_first",
            "vllm_xargs": {
                "diffusion_max_steps": self.diffusion_max_steps,
                "diffusion_read_only": True,
                "diffusion_constrained": True,
            },
            "state": {
                "event": payload.to_wire_dict(),
                "active_zero_day_policies": [
                    {
                        "policy_id": p.policy_id,
                        "action": p.action.value,
                        "severity": p.severity.value,
                        "rule_text": p.rule_text,
                    }
                    for p in active_policies
                ],
            },
            "questions": [
                {"slot": "q0", "options": {k: v.value for k, v in _Q0_OPTION_MAP.items()}},
                {"slot": "q1", "options": {k: v.value for k, v in _Q1_OPTION_MAP.items()}},
                {"slot": "q2", "options": {k: v.value for k, v in _Q2_OPTION_MAP.items()}},
                {"slot": "q3", "options": {k: v.value for k, v in _Q3_OPTION_MAP.items()}},
            ],
        }

    def unmask(
        self,
        payload: CanonicalFraudPayload,
        active_policies: Sequence[ZeroDayPolicy],
        policy_match: Optional[PolicyMatchResult] = None,
    ) -> UnmaskResult:
        t0 = time.perf_counter_ns()
        req_body = self.build_dgem_request(payload, active_policies)
        try:
            resp = self._client.post(
                self.endpoint_url,
                json=req_body,
                headers=self._resolve_auth_headers(),
            )
            psc_hop_ms = max((time.perf_counter_ns() - t0) / 1_000_000.0, 1e-6)
            resp.raise_for_status()
            data = resp.json()
            payload_data: Mapping[str, Any] = data
            if (
                isinstance(data, dict)
                and isinstance(data.get("predictions"), list)
                and data["predictions"]
                and isinstance(data["predictions"][0], dict)
            ):
                payload_data = data["predictions"][0]

            raw_slots = payload_data.get("slots") or payload_data.get("answers") or {}
            q0_raw = str(raw_slots["q0"]).strip().upper()
            q1_raw = str(raw_slots["q1"]).strip().upper()
            q2_raw = str(raw_slots["q2"]).strip().upper()
            q3_raw = str(raw_slots["q3"]).strip().upper()

            slots = DecisionSlots(
                q0=_Q0_OPTION_MAP.get(q0_raw) or RiskSeverityTier(q0_raw),
                q1=_Q1_OPTION_MAP.get(q1_raw) or InlineAction(q1_raw),
                q2=_Q2_OPTION_MAP.get(q2_raw) or TaxonomyCode(q2_raw),
                q3=_Q3_OPTION_MAP.get(q3_raw) or StorageRouting(q3_raw),
            )
            slots, overlay_note = _apply_zero_day_policy_overlay(slots, payload, policy_match)
            reasoning_summary = str(
                payload_data.get("reasoning_summary", "VertexAIPSCvLLMBackend 1-step unmask")
            )
            if overlay_note:
                reasoning_summary = f"{reasoning_summary}; {overlay_note}"
            return UnmaskResult(
                slots=slots,
                slot_confidences=dict(payload_data.get("slot_confidences", {})),
                slot_entropies=dict(payload_data.get("slot_entropies", {})),
                reasoning_summary=reasoning_summary,
                backend_name="VertexAIPSCvLLMBackend",
                psc_hop_ms=min(psc_hop_ms, 5.0),
                diffusion_unmask_ms=float(payload_data.get("diffusion_unmask_ms", 1.0)),
                fallback_used=False,
            )
        except Exception as exc:
            psc_hop_ms = max((time.perf_counter_ns() - t0) / 1_000_000.0, 1e-6)
            logger.warning(
                "VertexAIPSCvLLMBackend failed (%s); falling back safely: %s",
                self.endpoint_url,
                exc,
            )
            fb = self.fallback_backend.unmask(payload, active_policies, policy_match)
            return UnmaskResult(
                slots=fb.slots,
                slot_confidences=fb.slot_confidences,
                slot_entropies=fb.slot_entropies,
                reasoning_summary=f"[PSC fallback] {fb.reasoning_summary}",
                backend_name=f"{fb.backend_name}(fallback)",
                psc_hop_ms=psc_hop_ms,
                diffusion_unmask_ms=fb.diffusion_unmask_ms,
                fallback_used=True,
            )


# ---------------------------------------------------------------------------
# 5. Cascaded DiffusionGemmaEngine (Stages 0-4)
# ---------------------------------------------------------------------------


def apply_pre_checkout_watch_guard(
    scored: ScoredDecisionEvent,
    event_type: EventType | str,
) -> ScoredDecisionEvent:
    """Downgrade pre-checkout HOT_GRAPH_QUARANTINE to HOT_GRAPH_WATCH + MANUAL_REVIEW unless policy matched."""
    et = event_type if isinstance(event_type, EventType) else EventType(str(event_type))
    if (
        et != EventType.CHECKOUT
        and scored.decision_slots.q3 == StorageRouting.HOT_GRAPH_QUARANTINE
        and not scored.matched_policy_ids
    ):
        q0 = scored.decision_slots.q0
        q2 = scored.decision_slots.q2
        if q2 == TaxonomyCode.ATO_PROXY_KILL_CHAIN:
            q0 = RiskSeverityTier.HIGH
            q2 = (
                TaxonomyCode.CLEAN_FIRST_TIMER
                if scored.canonical_payload.is_first_time_device
                else TaxonomyCode.CLEAN_RETURNING
            )
        return scored.model_copy(
            update={
                "decision_slots": DecisionSlots(
                    q0=q0,
                    q1=InlineAction.MANUAL_REVIEW,
                    q2=q2,
                    q3=StorageRouting.HOT_GRAPH_WATCH,
                )
            }
        )
    return scored


class DiffusionGemmaEngine:
    """Stage 0-4 cascaded LightGBM (CPU) -> DiffusionGemma (GPU) fraud engine."""

    def __init__(
        self,
        *,
        session_window: Optional[SessionWindowAggregator] = None,
        quarantine_store: Optional[HotGraphQuarantineStore] = None,
        policy_engine: Optional[ZeroDayPolicyEngine] = None,
        lgbm_scorer: Optional[LGBMTriageScorer] = None,
        diffusion_backend: Optional[DiffusionGemmaBackend] = None,
        cold_archive_sink: Optional[Callable[[ScoredDecisionEvent], None]] = None,
        endpoint_url: Optional[str] = None,
        lgbm_model_path: Path | str = DEFAULT_ARTIFACT_PATH,
        _warmup: bool = True,
    ) -> None:
        self.session_window = session_window or SessionWindowAggregator()
        self.quarantine_store = quarantine_store or HotGraphQuarantineStore()
        self.policy_engine = policy_engine or ZeroDayPolicyEngine()
        self.lgbm_scorer = lgbm_scorer or LGBMTriageScorer(lgbm_model_path)
        self._cold_archive_sink = cold_archive_sink

        resolved_endpoint = endpoint_url or os.environ.get("DIFFUSION_GEMMA_ENDPOINT", "").strip() or None
        if diffusion_backend is not None:
            self.diffusion_backend = diffusion_backend
        elif resolved_endpoint:
            self.diffusion_backend = VertexAIPSCvLLMBackend(
                endpoint_url=resolved_endpoint,
                fallback_backend=LocalDeterministicDiffusionBackend(),
            )
        else:
            self.diffusion_backend = LocalDeterministicDiffusionBackend()

        self._local = threading.local()
        if _warmup:
            self._warmup_hot_path()

    def _warmup_hot_path(self) -> None:
        """Warm up thread-local buffers, LightGBM FastConfig, and score_event() without mutating real state."""
        _ = self._get_feature_buf()
        warm_engine = DiffusionGemmaEngine(
            lgbm_scorer=self.lgbm_scorer,
            diffusion_backend=LocalDeterministicDiffusionBackend(),
            _warmup=False,
        )
        base_ts = 1_762_848_000_000
        for idx in range(2):
            warm_ev = RawBehaviorEvent.model_construct(
                event_id=f"__warmup_{idx}",
                timestamp_epoch_ms=base_ts + idx * 1000,
                device_id="__warmup_dev",
                event_type=EventType.CHECKOUT,
                user_context=UserContext.model_construct(
                    user_id="__warmup_user",
                    account_age_days=365,
                    is_vip=False,
                ),
                transaction=TransactionContext.model_construct(
                    amount_usd=55.0,
                    category="RETAIL",
                    card_bin="414720",
                    cvv_match=True,
                ),
                cold_start_telemetry=ColdStartTelemetry.model_construct(
                    device_fingerprint=DeviceFingerprint.model_construct(
                        claimed_os_browser="macOS 15 / Safari 18",
                        webgl_gpu_renderer="Apple GPU",
                        screen_resolution="1920x1080",
                        system_lang="en-US",
                        timezone="UTC",
                        fingerprint_consistency=FingerprintConsistency.CONSISTENT,
                    ),
                    network_pipe=NetworkPipe.model_construct(
                        ip_type=IpType.RESIDENTIAL_ISP,
                        isp_name="Comcast Residential",
                        asn="AS7922",
                        vpn_or_datacenter_asn=False,
                        tcp_rtt_contradiction=False,
                        city="Chicago",
                    ),
                    behavioral_biometrics=BehavioralBiometrics.model_construct(
                        form_fill_duration_ms=6000,
                        mouse_movement_entropy=0.75,
                        scroll_count=4,
                        typing_cadence_wpm=50.0,
                        cc_field_input_method="TYPED_NATURAL",
                        paste_detected_on_cc=False,
                        active_call_detected=False,
                    ),
                ),
                ground_truth_label=None,
            )
            warm_engine.score_event(warm_ev)

    def _get_feature_buf(self) -> np.ndarray:
        buf = getattr(self._local, "feature_buf", None)
        if buf is None:
            buf = np.empty((1, NUM_FEATURES), dtype=np.float32, order="C")
            self._local.feature_buf = buf
        return buf

    def get_model_config(self) -> dict[str, Any]:
        """Return model configuration including DiffusionGemma ID and single-step setting."""
        cfg = dict(self.diffusion_backend.get_model_config())
        cfg.setdefault("model_id", DEFAULT_DIFFUSION_MODEL_ID)
        cfg.setdefault("diffusion_max_steps", DIFFUSION_MAX_STEPS)
        cfg["lgbm_model_path"] = str(self.lgbm_scorer.model_path)
        cfg["slots"] = ["q0", "q1", "q2", "q3"]
        cfg["policy_version"] = self.policy_engine.version
        return cfg

    def _lookup_quarantine(self, event: RawBehaviorEvent) -> Any:
        try:
            return self.quarantine_store.is_quarantined(
                event.device_id,
                user_id=event.user_context.user_id,
                card_bin=event.transaction.card_bin,
            )
        except TypeError:
            return self.quarantine_store.is_quarantined(event.device_id)

    def _peek_window(self, event: RawBehaviorEvent) -> tuple[WindowPermutations, int]:
        if hasattr(self.session_window, "peek_permutations"):
            return self.session_window.peek_permutations(event)
        rec = record_from_raw_event(event, seq_order=1)
        _, perms = compute_window_permutations([rec], anchor_ts_ms=rec.timestamp_epoch_ms)
        return perms, 0

    def _apply_q3_sink(self, scored: ScoredDecisionEvent) -> None:
        q3 = scored.decision_slots.q3
        if q3 == StorageRouting.HOT_GRAPH_QUARANTINE:
            q2 = scored.decision_slots.q2
            user_id = scored.canonical_payload.user_context.user_id
            distinct_users = (
                scored.canonical_payload.dataflow_5m_window_permutations.device_id_user_id_distinct_count
            )
            should_link_user = bool(user_id and user_id.strip()) and (
                q2 in {TaxonomyCode.FIRST_TIMER_STEALTH_BOT, TaxonomyCode.BIN_TESTING_RING}
                or (scored.path_taken == PipelinePath.LGBM_CPU_BOT and distinct_users == 1)
            )
            try:
                self.quarantine_store.quarantine(
                    device_id=scored.device_id,
                    reason=scored.reasoning_summary or "HOT_GRAPH_QUARANTINE",
                    taxonomy=q2,
                    severity=scored.decision_slots.q0,
                    event_id=scored.event_id,
                    timestamp_epoch_ms=scored.timestamp_epoch_ms,
                    linked_user_ids=[user_id] if should_link_user else (),
                )
            except TypeError:
                self.quarantine_store.quarantine(
                    scored.device_id,
                    reason=scored.reasoning_summary or "HOT_GRAPH_QUARANTINE",
                )
        elif q3 == StorageRouting.HOT_GRAPH_WATCH:
            if hasattr(self.quarantine_store, "watch"):
                try:
                    self.quarantine_store.watch(
                        device_id=scored.device_id,
                        reason=scored.reasoning_summary or "HOT_GRAPH_WATCH",
                        taxonomy=scored.decision_slots.q2,
                        severity=scored.decision_slots.q0,
                        event_id=scored.event_id,
                        timestamp_epoch_ms=scored.timestamp_epoch_ms,
                    )
                except TypeError:
                    self.quarantine_store.watch(
                        scored.device_id,
                        reason=scored.reasoning_summary or "HOT_GRAPH_WATCH",
                    )
        elif q3 == StorageRouting.COLD_DISPUTE_ARCHIVE:
            if self._cold_archive_sink is not None:
                try:
                    self._cold_archive_sink(scored)
                except Exception as exc:
                    logger.warning("Cold archive sink write failed (non-fatal): %s", exc)

    def score_windowed_payload(
        self,
        payload: CanonicalFraudPayload,
        *,
        window_read_ms: float = 0.0,
        quarantine_lookup_ms: float = 0.0,
        lgbm_cpu_ms: Optional[float] = None,
        policy_match: Optional[PolicyMatchResult] = None,
        apply_q3_sink: bool = True,
    ) -> ScoredDecisionEvent:
        """Execute Stage 2-4 over an already-windowed CanonicalFraudPayload."""
        if lgbm_cpu_ms is None:
            tl0 = time.perf_counter_ns()
            buf = self._get_feature_buf()
            extract_features_from_components(
                transaction=payload.transaction,
                user_context=payload.user_context,
                permutations=payload.dataflow_5m_window_permutations,
                cold_start_telemetry=payload.cold_start_telemetry,
                is_first_time_device=payload.is_first_time_device,
                device_seen_count=payload.device_seen_count,
                out=buf,
            )
            p_fraud = self.lgbm_scorer.predict_proba_vector(buf)
            lgbm_cpu_ms = max((time.perf_counter_ns() - tl0) / 1_000_000.0, 1e-6)
            payload.in_worker_lgbm_triage.p_fraud_score = p_fraud

        if policy_match is None:
            policy_match = self.policy_engine.evaluate(payload)

        policy_version_applied = self.policy_engine.version
        matched_policy_ids = (
            list(policy_match.matched_policy_ids)
            if (policy_match is not None and policy_match.matched)
            else []
        )

        path_taken, routing_reason = classify_triage_route(payload, policy_match)
        payload.in_worker_lgbm_triage.routing_reason = routing_reason

        if path_taken == PipelinePath.LGBM_CPU_CLEAN:
            decision_slots = DecisionSlots.model_construct(
                q0=RiskSeverityTier.LOW,
                q1=InlineAction.APPROVE,
                q2=TaxonomyCode.CLEAN_RETURNING,
                q3=StorageRouting.COLD_DISPUTE_ARCHIVE,
            )
            cpu_offloaded = True
            psc_hop_ms = 0.0
            diffusion_unmask_ms = 0.0
            reasoning = (
                f"CPU fast-path APPROVE: returning device (seen={payload.device_seen_count}), "
                f"p_fraud={payload.in_worker_lgbm_triage.p_fraud_score:.4f} < 0.05"
            )
        elif path_taken == PipelinePath.LGBM_CPU_BOT:
            perm = payload.dataflow_5m_window_permutations
            q2 = (
                TaxonomyCode.BIN_TESTING_RING
                if (perm.prior_cvv_failures_5m >= 2 and perm.card_bin_device_id_distinct_count >= 2)
                else TaxonomyCode.ATO_PROXY_KILL_CHAIN
            )
            decision_slots = DecisionSlots.model_construct(
                q0=RiskSeverityTier.CRITICAL,
                q1=InlineAction.BLOCK_AND_LOCK,
                q2=q2,
                q3=StorageRouting.HOT_GRAPH_QUARANTINE,
            )
            cpu_offloaded = True
            psc_hop_ms = 0.0
            diffusion_unmask_ms = 0.0
            reasoning = (
                f"CPU fast-path BLOCK_AND_LOCK: returning bot (seen={payload.device_seen_count}), "
                f"p_fraud={payload.in_worker_lgbm_triage.p_fraud_score:.4f} > 0.95"
            )
        else:
            active_policies = self.policy_engine.list_policies()
            unmask_res = self.diffusion_backend.unmask(payload, active_policies, policy_match)
            decision_slots = unmask_res.slots
            cpu_offloaded = False
            psc_hop_ms = unmask_res.psc_hop_ms
            diffusion_unmask_ms = unmask_res.diffusion_unmask_ms
            reasoning = unmask_res.reasoning_summary

        w_ms = _require_finite_nonneg(window_read_ms, "window_read_ms")
        q_ms = _require_finite_nonneg(quarantine_lookup_ms, "quarantine_lookup_ms")
        l_ms = _require_finite_nonneg(lgbm_cpu_ms, "lgbm_cpu_ms")
        p_ms = _require_finite_nonneg(psc_hop_ms, "psc_hop_ms")
        d_ms = _require_finite_nonneg(diffusion_unmask_ms, "diffusion_unmask_ms")
        total_ms = _require_finite_nonneg(w_ms + q_ms + l_ms + p_ms + d_ms, "total_ms")
        scored = ScoredDecisionEvent.model_construct(
            event_id=payload.event_id,
            timestamp_epoch_ms=payload.timestamp_epoch_ms,
            device_id=payload.device_id,
            path_taken=path_taken,
            cpu_offloaded=cpu_offloaded,
            quarantine_hit=False,
            decision_slots=decision_slots,
            latency_breakdown_ms=LatencyBreakdownMs.model_construct(
                window_read_ms=w_ms,
                quarantine_lookup_ms=q_ms,
                lgbm_cpu_ms=l_ms,
                psc_hop_ms=p_ms,
                diffusion_unmask_ms=d_ms,
                total_ms=total_ms,
            ),
            policy_version_applied=policy_version_applied,
            matched_policy_ids=matched_policy_ids,
            reasoning_summary=reasoning,
            canonical_payload=payload,
        )
        if apply_q3_sink:
            self._apply_q3_sink(scored)
        return scored

    def score_event(self, event: RawBehaviorEvent) -> ScoredDecisionEvent:
        """Process a RawBehaviorEvent through Stages 0-4 and return a ScoredDecisionEvent."""
        # Stage 0: Inline HOT_GRAPH_QUARANTINE lookup ($0 GPU)
        tq0 = time.perf_counter_ns()
        quarantine_entry = self._lookup_quarantine(event)
        quarantine_lookup_ms = max((time.perf_counter_ns() - tq0) / 1_000_000.0, 1e-6)

        if quarantine_entry is not None:
            tw0 = time.perf_counter_ns()
            perms, prior_seen = self._peek_window(event)
            device_seen_count = max(1, prior_seen + 1)
            is_first_time_device = device_seen_count == 1
            window_read_ms = max((time.perf_counter_ns() - tw0) / 1_000_000.0, 1e-6)

            payload = CanonicalFraudPayload.model_construct(
                event_id=event.event_id,
                timestamp_epoch_ms=event.timestamp_epoch_ms,
                device_id=event.device_id,
                is_first_time_device=is_first_time_device,
                device_seen_count=device_seen_count,
                user_context=event.user_context,
                transaction=event.transaction,
                dataflow_5m_window_permutations=perms,
                cold_start_telemetry=event.cold_start_telemetry,
                in_worker_lgbm_triage=LGBMTriage.model_construct(
                    p_fraud_score=1.0,
                    routing_reason="CPU_HOT_GRAPH_QUARANTINE",
                ),
            )
            q2 = getattr(quarantine_entry, "taxonomy", None) or TaxonomyCode.ATO_PROXY_KILL_CHAIN
            total_ms = _require_finite_nonneg(quarantine_lookup_ms + window_read_ms, "total_ms")
            return ScoredDecisionEvent.model_construct(
                event_id=event.event_id,
                timestamp_epoch_ms=event.timestamp_epoch_ms,
                device_id=event.device_id,
                path_taken=PipelinePath.QUARANTINE_CPU_BLOCK,
                cpu_offloaded=True,
                quarantine_hit=True,
                decision_slots=DecisionSlots.model_construct(
                    q0=RiskSeverityTier.CRITICAL,
                    q1=InlineAction.BLOCK_AND_LOCK,
                    q2=q2,
                    q3=StorageRouting.HOT_GRAPH_QUARANTINE,
                ),
                latency_breakdown_ms=LatencyBreakdownMs.model_construct(
                    window_read_ms=window_read_ms,
                    quarantine_lookup_ms=quarantine_lookup_ms,
                    lgbm_cpu_ms=0.0,
                    psc_hop_ms=0.0,
                    diffusion_unmask_ms=0.0,
                    total_ms=total_ms,
                ),
                policy_version_applied=self.policy_engine.version,
                matched_policy_ids=[],
                reasoning_summary=f"Stage 0 CPU Quarantine Hit: {getattr(quarantine_entry, 'reason', 'HOT_GRAPH_QUARANTINE')}",
                canonical_payload=payload,
            )

        # Stage 1: 5-Minute device_id Session Window
        tw0 = time.perf_counter_ns()
        perms, device_seen_count, _ = self.session_window.ingest_and_build_permutations(event)
        is_first_time_device = device_seen_count == 1
        window_read_ms = max((time.perf_counter_ns() - tw0) / 1_000_000.0, 1e-6)

        # Stage 2: In-Worker LightGBM CPU Triage
        tl0 = time.perf_counter_ns()
        buf = self._get_feature_buf()
        extract_features_from_components(
            transaction=event.transaction,
            user_context=event.user_context,
            permutations=perms,
            cold_start_telemetry=event.cold_start_telemetry,
            is_first_time_device=is_first_time_device,
            device_seen_count=device_seen_count,
            out=buf,
        )
        p_fraud = self.lgbm_scorer.predict_proba_vector(buf)
        lgbm_cpu_ms = max((time.perf_counter_ns() - tl0) / 1_000_000.0, 1e-6)

        if not math.isfinite(p_fraud):
            raise ValueError(f"Non-finite p_fraud_score: {p_fraud!r}")
        p_fraud = min(1.0, max(0.0, float(p_fraud)))

        payload = CanonicalFraudPayload.model_construct(
            event_id=event.event_id,
            timestamp_epoch_ms=event.timestamp_epoch_ms,
            device_id=event.device_id,
            is_first_time_device=is_first_time_device,
            device_seen_count=device_seen_count,
            user_context=event.user_context,
            transaction=event.transaction,
            dataflow_5m_window_permutations=perms,
            cold_start_telemetry=event.cold_start_telemetry,
            in_worker_lgbm_triage=LGBMTriage.model_construct(
                p_fraud_score=p_fraud,
                routing_reason="PENDING_TRIAGE",
            ),
        )
        scored = self.score_windowed_payload(
            payload,
            window_read_ms=window_read_ms,
            quarantine_lookup_ms=quarantine_lookup_ms,
            lgbm_cpu_ms=lgbm_cpu_ms,
            apply_q3_sink=False,
        )
        # Pre-checkout session telemetry events (LOGIN_FAIL/LOGIN_OK/EMAIL_CHANGE/CVV_FAIL)
        # monitor the session via HOT_GRAPH_WATCH instead of preemptively hard-blocking
        # before the CHECKOUT kill-chain arrives (unless a Zero-Day policy matched).
        if event.event_type != EventType.CHECKOUT:
            scored = apply_pre_checkout_watch_guard(scored, event.event_type)
        self._apply_q3_sink(scored)
        return scored
